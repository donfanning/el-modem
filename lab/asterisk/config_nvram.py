"""A modem's non-volatile memory (&W, &Z, &Y, ATZ) kept in its block of el-modem.toml (plan 12.1, 12.3, 12.8).

&Wn keeps Hayes snapshot semantics: the whole running configuration is saved into profile n. Other writers (setup,
the config command, another modem's &W) may have changed the file since this modem read it, so each save is a
three-way merge per destination profile, under the file lock:

  base    profile n as this modem last loaded or saved it
  ours    the running configuration, as profile values
  theirs  profile n in the file now

A key ours left at base takes theirs (a setup edit survives a stale &W); a key theirs left at base takes ours; a key
both changed to different values is a conflict, and &W answers ERROR with the file untouched.

Passwords: the running password is compared with what the base reference holds; a changed one is written under a new
versioned reference (journalled) before the file names it. If the file commit fails the new secret is an orphan the
journal reconciles; if a later step fails after the commit, the save stands (&W answers OK).
"""
import time
from pathlib import Path

import tomlkit

import config_file
import config_schema
from config_file import Profile
from config_migrate import ALWAYS_WRITTEN
from secret_store import Journal, SecretError, is_reference, reference

ACCOUNT = '@account'                                   # the profile's account name, merged like any key
MISSING = object()


class SaveConflict(ValueError):
    pass


def _fresh():
    from modem_dce import AtDce
    return AtDce()


def _running(snapshot):
    dce = _fresh()
    dce.profiles = {0: snapshot}
    dce._load_profile(0)
    return dce


class TomlNvram:
    def __init__(self, path, modem_id, store, table=None):
        self.path = Path(path)
        self.modem_id = modem_id
        self.store = store
        self.table = table or config_schema.keys()
        self.journal = Journal(self.path.parent / 'secrets.journal.json')
        self.bases = {}                                # profile number -> {key: value} incl. ACCOUNT
        self.numbers_base = {}
        self.power_up_base = 0
        self.revision = ''
        # Live reload (S2c): the power-up profile as saved when this modem last adopted the file, saved values held
        # back behind the modem's own unsaved AT changes, network changes waiting for idle, restart-class changes.
        self.saved = None
        self.pending_saved = set()
        self.waiting_idle = {}
        self.pending_restart = set()
        self._unsaved_cache = (0.0, False)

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
        profiles = {}
        for number, profile in modem.profiles.items():
            if number == 0 and not self._has_settings(profile):
                continue                               # nothing saved yet: the worker keeps its power-up defaults
            profiles[number] = config_file.profile_snapshot(config, modem, number, self.store, self.table)
        self.bases = {n: self._as_merge(p) for n, p in modem.profiles.items()}
        self.numbers_base = dict(modem.numbers)
        self.power_up_base = modem.power_up_profile
        self.revision = config.revision
        self.saved = profiles.get(modem.power_up_profile)
        # ATZ (and a reload) adopt the saved values: nothing is held back any more until recomputed.
        self.pending_saved.clear()
        self.waiting_idle.clear()
        self._unsaved_cache = (0.0, False)
        return profiles, dict(modem.numbers), modem.power_up_profile

    def _has_settings(self, profile):
        own = set(config_file.SPEC_KEYS)
        return bool(profile.account) or any(k not in own for k in profile.values)

    @staticmethod
    def _as_merge(profile):
        values = dict(profile.values)
        if profile.account:
            values[ACCOUNT] = profile.account
        return values

    # ---- turning the running configuration into profile values -----------------------------------------------------

    def _ours(self, config, snapshot, number, base):
        """Profile values for a running snapshot: keys that differ from what the profile would inherit, keys the
        profile already overrode (an override stays explicit), +MS always, and the account whose server details
        match. Passwords become references (new versioned ones when the password changed)."""
        table = self.table
        running = _running(snapshot)
        account_values = {}
        for name, key in table.items():
            if key.scope == 'account':
                value = config_schema.read(running, name, table)
                if value != config_schema.read(_fresh(), name, table):
                    account_values[name] = value
        account = ''
        if account_values:
            preferred = [base.get(ACCOUNT)] if base.get(ACCOUNT) else []
            for name in preferred + list(config.accounts):
                if config.accounts.get(name) == account_values:
                    account = name
                    break
            else:
                account = self._new_account_name(config)
                config.accounts[account] = account_values
        inherited = _fresh()
        for layer in (config.defaults, config.accounts.get(account, {})):
            for name, value in layer.items():
                if not table[name].secret:
                    config_file._set(inherited, table[name], value)
        ours = {ACCOUNT: account} if account else {}
        new_secrets = {}
        extended = snapshot.get('extended_settings', {})
        for name, key in table.items():
            if key.scope in ('display', 'account'):
                continue
            if name in config_schema.modem_settings.ENV:
                if name in extended:
                    value = key.parse(extended[name])
                    if name in base or name in config_file.SPEC_KEYS or value != config.defaults.get(name, MISSING):
                        ours[name] = value
                elif name in config_file.SPEC_KEYS and name in base:
                    # The modem's own port and name belong to the supervisor; &W changes one only when the modem
                    # set it (AT+CFG), never removes one it simply never loaded.
                    ours[name] = base[name]
                continue
            value = config_schema.read(running, name, table)
            if key.secret:
                if value:
                    old = base.get(name)
                    if old and is_reference(old) and self.store.get(old) == value:
                        ours[name] = old
                    else:
                        ref = self._next_reference(config, number, name, old)
                        new_secrets[ref] = value
                        ours[name] = ref
                continue
            if name in base or name in ALWAYS_WRITTEN or value != config_schema.read(inherited, name, table):
                ours[name] = value
        return ours, new_secrets

    def _new_account_name(self, config):
        n = 1
        while (name := 'pbx' if n == 1 else f'pbx-{n}') in config.accounts:
            n += 1
        return name

    def _next_reference(self, config, number, name, old):
        versions = [0]
        for modem in config.modems:
            for profile in modem.profiles.values():
                for value in profile.values.values():
                    prefix = reference(self.modem_id, number, name, '')
                    if isinstance(value, str) and value.startswith(prefix) and value[len(prefix):].isdigit():
                        versions.append(int(value[len(prefix):]))
        prefix = reference(self.modem_id, number, name, '')
        if old and old.startswith(prefix) and old[len(prefix):].isdigit():
            versions.append(int(old[len(prefix):]))
        return reference(self.modem_id, number, name, max(versions) + 1)

    # ---- merging and writing ---------------------------------------------------------------------------------------

    @staticmethod
    def merge(base, ours, theirs):
        """Three-way merge of flat dicts. Returns (result, conflicting keys)."""
        result, conflicts = {}, []
        for key in set(base) | set(ours) | set(theirs):
            b, o, t = base.get(key, MISSING), ours.get(key, MISSING), theirs.get(key, MISSING)
            if o == b:
                value = t
            elif t == b or t == o:
                value = o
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
                base = self.bases.get(number, {})
                accounts_before = dict(config.accounts)
                ours, secrets = self._ours(config, profiles[number], number, base)
                theirs = self._as_merge(modem.profiles.get(number, Profile()))
                result, conflicts = self.merge(base, ours, theirs)
                if conflicts:
                    raise SaveConflict('changed elsewhere since this modem read it: ' + ', '.join(conflicts))
                for name, values in config.accounts.items():
                    if name not in accounts_before:
                        self._write_account(doc, name, values)
                staged.update({ref: value for ref, value in secrets.items() if ref in result.values()})
                if staged:                             # journal, then write, before the file names them
                    txn = f'{self.modem_id}-aw{number}-{time.time_ns()}'
                    self.journal.begin(txn, staged)
                    for ref, value in staged.items():
                        self.store.put(ref, value)
                    outcome['txn'] = txn
                self._write_profile(block, number, result)
                outcome['base'] = (number, result)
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
                outcome['numbers'] = {int(k): v for k, v in result.items()}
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
            number, result = outcome['base']
            self.bases[number] = result
            if number == power_up:
                self.saved = profiles.get(number)
                self.pending_saved.clear()
                self._unsaved_cache = (0.0, False)
        if 'numbers' in outcome:
            self.numbers_base = outcome['numbers']
        if 'power_up' in outcome:
            self.power_up_base = outcome['power_up']
        if 'txn' in outcome:                           # the file is committed: from here on the save stands
            try:
                self.journal.commit(outcome['txn'])
                self.reconcile()
            except (OSError, SecretError):
                pass

    def reconcile(self):
        """Delete journalled secrets the file no longer names (never a pending transaction's)."""
        config = config_file.load(self.path, self.table)
        return self.journal.reconcile(self.store, config_file.secret_references(config))

    @staticmethod
    def _write_account(doc, name, values):
        if 'account' not in doc:
            doc['account'] = tomlkit.table(is_super_table=True)
        entry = tomlkit.table()
        for key in sorted(values):
            config_file.set_nested(entry, key, values[key])
        doc['account'][name] = entry

    @staticmethod
    def _write_profile(block, number, result):
        if number == 1:
            if 'profile_1' not in block:
                block['profile_1'] = tomlkit.table()
            target = block['profile_1']
            reserved = ('account',)
        else:
            target = block
            reserved = config_file.MODEM_META + config_file.MODEM_TABLES
        current = {k: v for k, v in config_file.flatten({k: v for k, v in target.items() if k not in reserved}).items()}
        for name in current:
            if name not in result:
                config_file.remove_nested(target, name)
        for name, value in result.items():
            if name == ACCOUNT:
                continue
            if current.get(name, MISSING) != value:
                config_file.set_nested(target, name, value)    # in place when the key exists, keeping its line
        if result.get(ACCOUNT):
            target['account'] = result[ACCOUNT]
        else:
            target.pop('account', None)


    # ---- live reload (S2c, plan 12.2 and 12.8) -------------------------------------------------------------------

    def _values(self, snapshot):
        """Every key's value in a snapshot (or the worker's power-up defaults when there is none)."""
        running = _running(snapshot) if snapshot is not None else _fresh()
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
        before = self.saved
        old_values = self._values(before)
        running = self._values(dce._profile_snapshot())
        profiles, numbers, power_up = self.load()          # new bases, revision and saved profile
        new_values = self._values(self.saved)
        dce.profiles, dce.stored_numbers, dce.power_up_profile = profiles, numbers, power_up
        self.pending_saved.clear()
        for name, new in new_values.items():
            old = old_values.get(name, MISSING)
            if new == old:
                continue
            if running.get(name, MISSING) != old:
                self.pending_saved.add(name)                # the modem changed it itself: keep its value
                continue
            key = self.table[name]
            if key.apply == 'restart':
                self.pending_restart.add(name)
            elif key.apply == 'idle':
                self.waiting_idle[name] = new
            elif new is not MISSING:
                config_file._set(dce, key, new)
        self.apply_idle(dce)
        return self.status(dce)

    def apply_idle(self, dce):
        """Network changes wait for the modem to be idle, then re-register once."""
        if not self.waiting_idle or self._busy(dce):
            return False
        for name, value in self.waiting_idle.items():
            if value is not MISSING:
                config_file._set(dce, self.table[name], value)
        self.waiting_idle.clear()
        dce._net_changed()
        return True

    def unsaved(self, dce, now=None):
        """True when the running configuration differs from the saved power-up profile (AT changes not &W'd).
        Measured at most once a second."""
        import time as _time
        now = _time.monotonic() if now is None else now
        at, value = self._unsaved_cache
        if now - at < 1.0:
            return value
        from config_migrate import comparable
        mine = comparable(dce._profile_snapshot(), 1)
        saved = comparable(self.saved, 1) if self.saved is not None else comparable(_fresh()._profile_snapshot(), 1)
        value = mine != saved
        self._unsaved_cache = (now, value)
        return value

    def status(self, dce, now=None):
        return dict(revision=self.revision, pending_restart=sorted(self.pending_restart),
                    pending_saved=sorted(self.pending_saved), waiting_idle=sorted(self.waiting_idle),
                    unsaved=self.unsaved(dce, now))
