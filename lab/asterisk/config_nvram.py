"""A modem's non-volatile memory (&W, &Z, &Y, ATZ) kept in its block of el-modem.toml (plan 12.1, 12.3, 12.8).

&Wn keeps Hayes snapshot semantics: the whole running configuration is saved into profile n. Other writers (setup,
the config command, another modem's &W) may have changed the file since this modem read it, so each save is a
three-way merge per destination profile, under the file lock:

  base    profile n as this modem runs with it: as it last loaded it, or its own values when it last saved
  ours    the running configuration, as profile values
  theirs  profile n in the file now

A key ours left at base takes theirs (a setup edit survives a stale &W, and every further one); a key theirs left at
base takes ours; a key both changed to different values is a conflict, and &W answers ERROR with the file untouched.
A value from the file that waits for the call to end or for a restart counts as taken up: it is no change of ours.
A key this version does not know stays.

What is compared is what a key says, never what the file calls it: an account is compared by its details, not by its
name, and a password by the password, not by its reference. A name in the file stays as long as it says the same.

The network settings (server, user, password and the rest) are one setting: they are taken from the file, kept or
refused together, so that a password never ends up beside a server it was not given for.

Passwords: a changed one is written under a new versioned reference (journalled) before the file names it. If the file
commit fails the new secret is an orphan the journal reconciles; if a later step fails after the commit, the save
stands (&W answers OK).
"""
import time
from pathlib import Path

import tomlkit

import config_file
import config_schema
from config_file import Profile
from config_migrate import ALWAYS_WRITTEN
from secret_store import Journal, SecretError

MODULATION, MAX_RATE = 'modem.modulation', 'modem.max_rate'
ACCOUNT = '@account'                                   # the details of the profile's account, merged as one key
MISSING = object()


class SaveConflict(ValueError):
    pass


def _fresh():
    from modem_dce import AtDce
    return AtDce()


class TomlNvram:
    def __init__(self, path, modem_id, store, table=None):
        self.path = Path(path)
        self.modem_id = modem_id
        self.store = store
        self.table = table or config_schema.keys()
        self.journal = Journal(self.path.parent / 'secrets.journal.json')
        self.factory = _fresh                          # attach_nvram: a modem object at factory settings, on our port
        self.defaults = {}                             # [defaults] as last loaded
        self.references = {}                           # profile number -> {key: reference of the password we run with}
        self.bases = {}                                # profile number -> {key: value} incl. ACCOUNT; see above
        self.numbers_base = {}
        self.power_up_base = 0
        self.revision = ''
        # Live reload (S2c): the power-up profile as saved when this modem last adopted the file, saved values held
        # back behind the modem's own unsaved AT changes, restart-class changes, and what waits for idle or a restart:
        # key -> (the value the modem still runs with, the file's).
        self.saved = None
        self.pending_saved = set()
        self.waiting = {}
        self.waiting_beside = {}                       # the network settings the modem had when a change began to wait
        self.pending_restart = set()
        self._unsaved_cache = (0.0, False)

    def _running(self, snapshot):
        dce = self.factory()
        dce.profiles = {0: snapshot}
        dce._load_profile(0)
        return dce

    # ---- loading ---------------------------------------------------------------------------------------------------

    def _modem(self, config):
        for modem in config.modems:
            if modem.id == self.modem_id:
                return modem
        raise ValueError(f'{self.modem_id} is not in {self.path.name}')

    def load(self):
        """(profiles, numbers, power_up_profile) for the DCE; remembers them as the base for later merges."""
        config = config_file.load(self.path, self.table)
        modem = self._modem(config)
        if config.defaults:                            # they hold for a profile that was never saved, too
            modem.profiles.setdefault(1, Profile())
        profiles = {}
        for number, profile in modem.profiles.items():
            if number == 0 and not self._has_settings(profile) and not config.defaults:
                continue                               # nothing in the file: the worker keeps its power-up defaults
            try:
                profiles[number] = config_file.profile_snapshot(config, modem, number, self.store, self.table,
                                                                 self.factory)
            except SecretError as exc:                 # a locked keyring: ATZ and a reload keep what is in memory
                raise ValueError(str(exc)) from None
        self.bases, self.references = {}, {}
        for number, profile in modem.profiles.items():
            read = self._values(profiles.get(number))      # with the passwords, already read from the store
            self.bases[number] = self._as_merge(config, profile, lambda name, ref: read[name])
            self.references[number] = self._named(profile.values)
        self.defaults = dict(config.defaults)
        self.numbers_base = dict(modem.numbers)
        self.power_up_base = modem.power_up_profile
        self.revision = config.revision
        self.saved = profiles.get(modem.power_up_profile)
        # ATZ (and a reload) adopt the saved values: nothing is held back any more until recomputed.
        self.pending_saved.clear()
        self.waiting = {}
        self._unsaved_cache = (0.0, False)
        return profiles, dict(modem.numbers), modem.power_up_profile

    def _has_settings(self, profile):
        own = set(config_file.SPEC_KEYS)
        return bool(profile.account) or any(k not in own for k in profile.values)

    def _named(self, values):
        """The passwords among a profile's values."""
        return {name: value for name, value in values.items() if self.table[name].secret}

    def _details(self, values):
        """An account by what it says: without the factory values it may spell out."""
        factory = self.factory()
        return {n: v for n, v in values.items() if v != config_schema.read(factory, n, self.table)}

    def _as_merge(self, config, profile, password):
        """A profile of the file for merging. ``password`` gives the password a key's reference stands for."""
        values = {}
        for name, value in profile.values.items():
            if self.table[name].secret:
                value = password(name, value) if value else MISSING
            if value is not MISSING:
                values[name] = value
        details = self._details(config.accounts.get(profile.account, {}))
        if details:
            values[ACCOUNT] = details
        return values

    # ---- turning the running configuration into profile values -----------------------------------------------------

    def _adopted(self, snapshot):
        """A running snapshot with what waits for idle or a restart taken up."""
        if not self.waiting:
            return snapshot
        ready = self._taken_up(self._values(snapshot))
        if not ready:
            return snapshot
        dce = self._running(snapshot)
        for name, value in ready.items():
            if value is MISSING:
                dce.extended_settings.pop(name, None)
            else:
                config_file._set(dce, self.table[name], value)
        return dce._profile_snapshot()

    def _taken_up(self, running):
        """What waits for idle or a restart and was not changed by AT commands since: key -> the file's value."""
        network = self._network(running, {}) == self.waiting_beside
        return {name: new for name, (old, new) in self.waiting.items()
                if (network if self._is_network(name) else running.get(name, MISSING) == old)}

    def _is_network(self, name):
        return name == ACCOUNT or self.table[name].apply == 'idle'

    def _inherited(self, defaults):
        """What a profile has where it says nothing, with these [defaults]. A highest rate depends on its standard, so
        the +MS values are taken as written."""
        inherited = {**self._values(None), **self._program_defaults(), **defaults}
        return {name: value for name, value in inherited.items() if name not in ALWAYS_WRITTEN}

    def _network(self, values, inherited):
        """The network settings of a profile, those it inherits included."""
        out = {}
        for name in (ACCOUNT, *filter(self._is_network, self.table)):
            value = values.get(name, MISSING)
            out[name] = inherited.get(name, MISSING) if value is MISSING else value
        return out

    def _program_defaults(self):
        """What the program settings are while nothing sets them; the ports and the name are the supervisor's."""
        return {name: self.table[name].parse(default) for name, (_, default, _) in config_schema.modem_settings.ENV.items()
                if name not in config_file.SPEC_KEYS}

    def _ours(self, running, base):
        """Profile values for the running ones: keys that differ from what the profile would inherit, keys the profile
        already overrode (an override stays explicit) and the account details. What it would inherit is what it did
        when this modem read the file: another default written since is no change of ours."""
        table, factory, inherited = self.table, self._values(None), self.factory()
        config_file.apply_layer(inherited, self.defaults, table)

        def own(name):
            return name in base or running[name] != config_schema.read(inherited, name, table)
        ours, details, standard = {}, {}, self._program_defaults()
        if own(MODULATION):
            ours[MODULATION] = running[MODULATION]
        if MODULATION in base:                             # a highest rate not given follows the standard that is
            config_file.apply_layer(inherited, {MODULATION: base[MODULATION]}, table)
        for name, value in running.items():
            key = table[name]
            if key.scope == 'account':
                if value != factory[name]:
                    details[name] = value
            elif key.secret:
                if value:
                    ours[name] = value
            elif name in config_schema.modem_settings.ENV:
                if value is not MISSING:
                    value = key.parse(value)
                    if name in base or name in config_file.SPEC_KEYS or value != self.defaults.get(name, MISSING):
                        ours[name] = value
                elif name in config_file.SPEC_KEYS and name in base:
                    # The modem's own port and name belong to the supervisor; &W changes one only when the modem
                    # set it (AT+CFG), never removes one it simply never loaded.
                    ours[name] = base[name]
                elif name in self.defaults and name in standard and standard[name] != self.defaults[name]:
                    ours[name] = standard[name]            # AT&F: not what [defaults] gives, which takes saying so
            elif name != MODULATION and own(name):
                ours[name] = value
        if details:
            ours[ACCOUNT] = details
        return ours

    def _spelled_out(self, running, base, result, defaults):
        """The +MS values nobody gave, for a profile about to be written: the factory ones depend on the process that
        reads the file (config_migrate.ALWAYS_WRITTEN). What [defaults] gives stays inherited, and what another
        program took out stays out. The highest rate goes with its standard: written with one we changed, never beside
        one that is another's."""
        given = {*base, *result, *defaults, *self.defaults}
        out = {name: running[name] for name in ALWAYS_WRITTEN if name not in given}
        standard = result.get(MODULATION, out.get(MODULATION))
        if standard != running[MODULATION]:
            out.pop(MAX_RATE, None)
        elif MODULATION in result and standard != base.get(MODULATION) and MAX_RATE not in {*base, *result}:
            out[MAX_RATE] = running[MAX_RATE]
        return out

    def _account_name(self, doc, config, details, current):
        """The account that says this: the profile's own, else any other, else a new one."""
        if self._details(config.accounts.get(current, {})) == details:
            return current
        if not details:
            return ''
        for name, values in config.accounts.items():
            if self._details(values) == details:
                return name
        n = 1
        while (name := 'pbx' if n == 1 else f'pbx-{n}') in config.accounts:
            n += 1
        self._write_account(doc, name, details)
        return name

    # ---- merging and writing ---------------------------------------------------------------------------------------

    @staticmethod
    def merge(base, ours, theirs, had=None, has=None):
        """Three-way merge of flat dicts. Returns (result, conflicting keys). A key that is not there stands for what
        is inherited: ``had`` for base and ours, ``has`` for theirs."""
        result, conflicts, had, has = {}, [], had or {}, has or {}
        for key in {*base, *ours, *theirs}:
            before, after = had.get(key, MISSING), has.get(key, MISSING)
            b, o, t = base.get(key, before), ours.get(key, before), theirs.get(key, after)
            if o == b:
                value = theirs.get(key, MISSING)
            elif t == b or key not in base and key not in theirs:       # another default alone does not undo ours
                value = ours.get(key, MISSING if before == after else before)
            elif t == o:
                value = theirs.get(key, MISSING)
            else:
                conflicts.append(key)
                continue
            if value is not MISSING:
                result[key] = value
        return result, sorted(conflicts)

    def save(self, profiles, numbers, power_up, changed):
        kind = changed[0]
        staged = {}
        outcome = {}

        def change(doc):
            config, _ = config_file.parse(tomlkit.dumps(doc), self.table)
            modem = self._modem(config)
            block = next(b for b in doc['modem'] if b.get('id') == self.modem_id)
            if kind == 'profile':
                number = changed[1]
                base, in_file = self.bases.get(number, {}), modem.profiles.get(number, Profile())
                adopted = self._adopted(profiles[number])
                running = self._values(adopted)
                ours = self._ours(running, base)
                held, known = {}, self.references.get(number, {})

                def password(name, ref):
                    held[name] = self.store.get(ref)
                    if held[name] is None and ref != known.get(name):
                        held[name] = ref                   # another's change that cannot be read: never ours to undo
                    # The one we loaded, lost since, is nobody's change, and ours restores it.
                    return base.get(name, MISSING) if held[name] is None else held[name]
                theirs = self._as_merge(config, in_file, password)
                had, has = self._inherited(self.defaults), self._inherited(config.defaults)
                was, mine, other = self._network(base, had), self._network(ours, had), self._network(theirs, has)
                if other != was:                           # a lost password does not go beside other settings
                    for name in [n for n, v in held.items() if v is None]:
                        held[name] = theirs[name] = other[name] = in_file.values[name]
                result, conflicts = self.merge(base, ours, theirs, had, has)
                if was != mine != other != was:
                    conflicts = sorted({*conflicts, *(n for n in was if not was[n] == mine[n] == other[n])})
                if conflicts:
                    raise SaveConflict('changed elsewhere since this modem read it: ' + ', '.join(conflicts))
                account = self._account_name(doc, config, result.pop(ACCOUNT, {}), in_file.account)
                spelled_out = self._spelled_out(running, base, result, config.defaults)
                result.update(spelled_out)
                references = {}
                for name, value in self._named(result).items():
                    if value == held.get(name):
                        result[name] = in_file.values[name]
                    else:
                        result[name] = config_file.new_reference(config, self.modem_id, number, name)
                        staged[result[name]] = value
                    if value == ours.get(name):
                        references[name] = result[name]
                if staged:                             # journal, then write, before the file names them
                    txn = f'{self.modem_id}-aw{number}-{time.time_ns()}'
                    self.journal.begin(txn, staged)
                    for ref, value in staged.items():
                        self.store.put(ref, value)
                    outcome['txn'] = txn
                self._write_profile(block, number, in_file.values, result, account)
                gone = set(self._named(in_file.values).values()) - set(self._named(result).values()) - {''}
                # Another's +MS value kept beside a standard of ours is not what we run with: note what is.
                running_with = {**ours, **{name: running[name] for name in ALWAYS_WRITTEN if name in result}}
                outcome.update(base=(number, running_with, references, adopted),
                               secrets=bool(staged or gone))
            elif kind == 'numbers':
                result, conflicts = self.merge({str(k): v for k, v in self.numbers_base.items()},
                                               {str(k): v for k, v in numbers.items()},
                                               {str(k): v for k, v in modem.numbers.items()})
                if conflicts:
                    raise SaveConflict('stored numbers changed elsewhere: ' + ', '.join(conflicts))
                block.pop('numbers', None)
                if result:
                    table = tomlkit.table()
                    for slot in sorted(result, key=int):
                        table[slot] = result[slot]
                    block['numbers'] = table
                outcome['numbers'] = dict(numbers)
            elif kind == 'power_up':
                if modem.power_up_profile != self.power_up_base and modem.power_up_profile != power_up:
                    raise SaveConflict('power-up profile changed elsewhere')
                if power_up:
                    block['power_up_profile'] = power_up
                else:
                    block.pop('power_up_profile', None)
                outcome['power_up'] = power_up

        try:
            self.revision = config_file.update(self.path, change)
        except SecretError as exc:
            raise ValueError(str(exc)) from None
        if 'base' in outcome:
            number, base, references, adopted = outcome['base']
            self.bases[number], self.references[number] = base, references
            if number == power_up:
                still = self._taken_up(self._values(profiles[number]))
                self.waiting = {n: v for n, v in self.waiting.items() if n in still}
                self.saved = adopted
                self.pending_saved.clear()
                self._unsaved_cache = (0.0, False)
            profiles[number] = adopted
        if 'numbers' in outcome:
            self.numbers_base = outcome['numbers']
        if 'power_up' in outcome:
            self.power_up_base = outcome['power_up']
            self.saved = profiles.get(power_up)        # what the modem would power up with now
            self._unsaved_cache = (0.0, False)
        if outcome.get('secrets'):                     # the file is committed: from here on the save stands
            try:
                config_file.settle_secrets(self.path, self.store, outcome.get('txn'), self.table)
            except (OSError, ValueError, SecretError):
                pass

    @staticmethod
    def _write_account(doc, name, values):
        if 'account' not in doc:
            doc['account'] = tomlkit.table(is_super_table=True)
        entry = tomlkit.table()
        for key in sorted(values):
            config_file.set_nested(entry, key, values[key])
        doc['account'][name] = entry

    @staticmethod
    def _write_profile(block, number, before, result, account):
        """``before``: the profile's values in the file, as understood; a key this version does not know stays."""
        if number == 1:
            if 'profile_1' not in block:
                block['profile_1'] = tomlkit.table()
            target = block['profile_1']
            reserved = ('account',)
        else:
            target = block
            reserved = config_file.MODEM_META + config_file.MODEM_TABLES
        current = {k: v for k, v in config_file.flatten({k: v for k, v in target.items() if k not in reserved}).items()}
        for name in before:
            if name not in result:
                config_file.remove_nested(target, name)
        for name, value in result.items():
            if current.get(name, MISSING) != value:
                config_file.set_nested(target, name, value)    # in place when the key exists, keeping its line
        if account:
            target['account'] = account
        else:
            target.pop('account', None)


    # ---- live reload (S2c, plan 12.2 and 12.8) -------------------------------------------------------------------

    def _values(self, snapshot):
        """Every key's value in a snapshot (or the worker's power-up defaults when there is none)."""
        running = self._running(snapshot) if snapshot is not None else self.factory()
        out = {}
        for name, key in self.table.items():
            if key.scope == 'display':
                continue
            if name in config_schema.modem_settings.ENV:
                out[name] = (snapshot or {}).get('extended_settings', {}).get(name, MISSING)
            else:
                out[name] = config_schema.read(running, name, self.table)
        return out

    @staticmethod
    def _busy(dce):
        return bool(dce.online or dce.outgoing_pending or dce.incoming_ringing or dce._answering)

    def reload_live(self, dce):
        """The file changed: adopt what changed in the power-up profile, by apply class, without touching a value the
        modem's own AT commands changed since it was loaded (that one is held as pending until ATZ or &W).
        Returns this modem's configuration status."""
        old_values = self._values(self.saved)
        waiting, pending = self.waiting, set(self.pending_saved)
        old_values.update({name: old for name, (old, _) in waiting.items()})     # not taken up yet
        running = self._values(dce._profile_snapshot())
        profiles, numbers, power_up = self.load()          # new bases, revision and saved profile
        new_values = self._values(self.saved)
        dce.profiles, dce.stored_numbers, dce.power_up_profile = profiles, numbers, power_up
        self.waiting_beside = self._network(running, {})
        network = self.waiting_beside == self._network(old_values, {})         # no AT command changed any of it
        for name, new in new_values.items():
            old = old_values.get(name, MISSING)
            if new == old:
                if name in waiting:                         # the file is back at what the modem runs with
                    self.pending_restart.discard(name)
                if name in pending and running.get(name, MISSING) != new:
                    self.pending_saved.add(name)
                continue
            if not (network if self._is_network(name) else running.get(name, MISSING) == old):
                self.pending_saved.add(name)                # the modem changed it itself: keep its value
                continue
            key = self.table[name]
            if key.apply in ('restart', 'idle'):
                self.waiting[name] = (old, new)
                if key.apply == 'restart':
                    self.pending_restart.add(name)
            elif new is not MISSING:
                config_file._set(dce, key, new)
        self.apply_idle(dce)
        return self.status(dce)

    def apply_idle(self, dce):
        """Network changes wait for the modem to be idle, then re-register once."""
        waiting = self._waiting_idle()
        if not waiting or self._busy(dce):
            return False
        ready = self._taken_up(self._values(dce._profile_snapshot()))
        for name in waiting:
            del self.waiting[name]
            if name in ready:
                config_file._set(dce, self.table[name], ready[name])
            else:
                self.pending_saved.add(name)                # an AT command changed it while it waited: keep that
        dce._net_changed()
        return True

    def _waiting_idle(self):
        return sorted(name for name in self.waiting if self.table[name].apply == 'idle')

    def unsaved(self, dce, now=None):
        """True when the running configuration differs from the saved power-up profile (AT changes not &W'd).
        Measured at most once a second."""
        import time as _time
        now = _time.monotonic() if now is None else now
        at, value = self._unsaved_cache
        if now - at < 1.0:
            return value
        from config_migrate import comparable
        mine = comparable(self._adopted(dce._profile_snapshot()), 1)
        saved = comparable(self.saved if self.saved is not None else self.factory()._profile_snapshot(), 1)
        value = mine != saved
        self._unsaved_cache = (now, value)
        return value

    def status(self, dce, now=None):
        return dict(revision=self.revision, pending_restart=sorted(self.pending_restart),
                    pending_saved=sorted(self.pending_saved), waiting_idle=self._waiting_idle(),
                    unsaved=self.unsaved(dce, now))
