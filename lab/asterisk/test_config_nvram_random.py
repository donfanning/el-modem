"""Random file edits, AT changes, reloads and saves against the rule of config_nvram: AT&W saves what this modem
changed, keeps what others changed, and answers ERROR with the file untouched when both changed the same key.

    python3 test_config_nvram_random.py 500 [first seed]    many more sequences than the suite runs"""
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tomlkit

import config_file
import config_schema
from config_file import remove_nested, set_nested, update
from config_nvram import MAX_RATE, MISSING, MODULATION, TomlNvram
from modem_dce import AtDce
from secret_store import FileStore, reference

TABLE = config_schema.keys()
VALUES = {'s7': (40, 50, 70), 's8': (2, 3, 9), 'modem.auto_rate': (0, 1, 2), 'modem.result_mode': (1, 3, 4),
          MODULATION: ('V34', 'V92', 'V32B', 'V22B'), MAX_RATE: (2400, 9600, 14400, 33600, 56000),
          'modem.min_rate': (300, 1200), 'modem.automatic': (0, 1), 'modem.icf': ('3,3', '3,1'),
          'recording.enabled': ('0', '1'), 'dsp.eq_span': (32, 40, 48),
          'sip.server': ('a.example', 'b.example', 'local'), 'sip.port': ('5060', '5070'),
          'sip.registrar': ('r.example', 's.example'), 'sip.user': ('u1', 'u2'),
          'sip.password': ('p1', 'p2', 'p3')}
SCOPE = {scope: [n for n in VALUES if TABLE[n].scope == scope] for scope in ('account', 'modem', 'defaults')}
MS = (MODULATION, 'modem.automatic', 'modem.min_rate', MAX_RATE)
ENV, NETWORK = config_schema.modem_settings.ENV, config_schema.modem_settings.NETWORK
FACTORY = {n: config_schema.read(AtDce(), n, TABLE) for n in VALUES if n not in ENV and not TABLE[n].secret}


def power_up(path, store):
    dce = AtDce()
    dce.attach_nvram(TomlNvram(path, 'modem-1', store))
    return dce


def values(dce):
    return {n: read(n, dce.extended_settings) if n in ENV else config_schema.read(dce, n, TABLE) for n in VALUES}


def read(name, values):
    """A setting by its value; a program setting nothing sets is at the product's default."""
    value = values.get(name, MISSING)
    return str(ENV[name][1] if value is MISSING else value) if name in ENV else value


class Sequence:
    """One random history of a settings file and the modem that uses it."""

    def __init__(self, seed, root):
        self.rng = random.Random(seed)
        self.path, self.store = Path(root) / 'el-modem.toml', FileStore(Path(root) / 'secrets.json')
        self.path.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
        self.log = []
        self.names = self.rng.sample(sorted(VALUES), self.rng.randrange(2, len(VALUES) + 1))   # few: both change the same
        self.home = 0                                          # the profile the modem powers up with and runs
        self.read = self.limits = None                         # what the file said when the modem last read it

    def note(self, what):
        self.log.append(f'{what}\n{self.path.read_text()}')

    def edit(self, count):
        """Another program's changes."""
        update(self.path, lambda doc: [self.edit_one(doc) for _ in range(count)])
        self.note(f'{count} edits')

    def edit_one(self, doc):
        rng, block = self.rng, doc['modem'][0]
        kind = rng.choice(('defaults', 'account', 'modem', 'modem', 'profile_1', 'rename', 'link', 'unknown'))
        accounts = doc.get('account') or {}
        if kind == 'account':
            if 'account' not in doc:
                doc['account'] = accounts = tomlkit.table(is_super_table=True)
            name = rng.choice(('pbx', 'office'))
            if name not in accounts:
                accounts[name] = tomlkit.table()
            self.put(accounts[name], SCOPE['account'], 0)
        elif kind == 'link' and accounts:
            block['account'] = rng.choice(list(accounts))
        elif kind == 'rename' and block.get('account', '') in accounts and block['account'] + 'x' not in accounts:
            old, new = block['account'], block['account'] + 'x'
            details = config_file.flatten(accounts[old])
            accounts[new] = tomlkit.table()
            for name, value in details.items():
                set_nested(accounts[new], name, value)
            block['account'] = new
            if block.get('profile_1', {}).get('account') != old:
                accounts.pop(old)
        elif kind == 'unknown':
            block['future'] = rng.randrange(9)
        elif kind in ('defaults', 'profile_1'):
            parent = doc if kind == 'defaults' else block
            if kind not in parent:
                parent[kind] = tomlkit.table()
            names = SCOPE['defaults'] if kind == 'defaults' else SCOPE['defaults'] + SCOPE['modem']
            self.put(parent[kind], names, int(kind == 'profile_1'))
        elif kind == 'modem':
            self.put(block, SCOPE['defaults'] + SCOPE['modem'], 0)

    def put(self, table, names, number):
        name = self.rng.choice([n for n in names if n in self.names] or names)
        if self.rng.random() < .3:
            remove_nested(table, name)
            return
        value = self.rng.choice(VALUES[name])
        if name in FACTORY and self.rng.random() < .2:          # written out, it says no more than nothing does
            value = FACTORY[name]
        if TABLE[name].secret:
            ref = reference('modem-1', number, name, self.rng.randrange(100, 10**9))
            self.store.put(ref, value)
            value = ref
        if not number and self.rng.random() < .1:              # TOML's other way to write the same key
            remove_nested(table, name)
            table[name] = value
        else:
            set_nested(table, name, value)

    def at_changes(self, dce):
        rng = self.rng
        if rng.random() < .1:
            dce.feed(b'AT&F\r')
        for name in rng.sample(self.names, rng.randrange(0, min(4, len(self.names) + 1))):
            if name in MS:
                chosen = [str(rng.choice(VALUES[n])) for n in MS]
                dce.feed(f'AT+MS={",".join(chosen if rng.random() < .5 else chosen[:1])}\r'.encode())
            elif name in NETWORK:
                dce.net[NETWORK[name]] = rng.choice(VALUES[name] + ('',))
            elif not dce.online:
                config_schema.apply(dce, name, rng.choice(VALUES[name]), TABLE)

    def fresh(self, number=None):
        dce = power_up(self.path, self.store)
        if number is not None:
            dce.feed(f'ATZ{number}\r'.encode())
        return values(dce)

    def written(self):
        """The +MS values as the profile in use has them: a limit written beside a standard counts as a change."""
        profile = config_file.load(self.path).modems[0].profiles.get(self.home)
        return {n: v for n, v in profile.values.items() if n in MS} if profile else {}

    def own(self):
        """The profile in use as written: what it says itself."""
        profile = config_file.load(self.path).modems[0].profiles.get(self.home)
        return dict(profile.values) if profile else {}

    def has_read(self, values):
        self.read, self.limits, self.said = values, self.written(), self.own()

    def run(self, reloads):
        """What went wrong, or None."""
        rng = self.rng
        self.edit(rng.randrange(0, 12))
        dce = power_up(self.path, self.store)
        self.has_read(self.fresh())
        for _ in range(rng.randrange(1, 6)):
            if rng.random() < .7:
                self.edit(rng.randrange(1, 4))
            if reloads and rng.random() < .7:
                problem = self.reload(dce)
                if problem:
                    return problem
            if rng.random() < .5:
                dce.online = False
                dce.nvram.apply_idle(dce)
            was, given = values(dce), dict(dce.extended_settings)
            self.at_changes(dce)
            now = values(dce)
            changed = {n: now[n] for n in VALUES if now[n] != was[n]}
            # A program setting set to the value it had anyway: whether that is a change is not for this test to say.
            self.repeated = {n for n in VALUES if n in ENV and n not in changed
                             and given.get(n, MISSING) != dce.extended_settings.get(n, MISSING)}
            if rng.random() < .15:
                dce.feed(f'AT&Y{rng.randrange(2)}\r'.encode())
            elif reloads and rng.random() < .3:              # the file changes behind unsaved AT changes
                self.edit(rng.randrange(1, 4))
                dce.nvram.reload_live(dce)
                self.has_read(self.fresh())
                self.note(f'changed {changed}, reload online={dce.online}')
                now = values(dce)
                if any(now[n] != value for n, value in changed.items()):
                    return 'the reload undid an AT command'
            problem = self.save(dce, changed, now)
            if problem:
                return problem
            if dce.power_up_profile != self.home:
                self.home, dce.online = dce.power_up_profile, False
                dce.feed(b'ATZ\r')
                self.has_read(self.fresh())
        return None

    def reload(self, dce):
        for again in range(self.rng.randrange(1, 3)):
            if again:
                self.edit(1)
            dce.online = self.rng.random() < .5
            status = dce.nvram.reload_live(dce)
            self.note(f'reload online={dce.online}')
        if status['pending_saved']:
            return f'{status["pending_saved"]} pending, but no AT command changed it'
        running, fresh = values(dce), self.fresh()
        self.has_read(fresh)
        late = [n for n in VALUES if running[n] != fresh[n] and n not in dce.nvram.waiting]
        return late and f'the reload did not take up {late}'

    def save(self, dce, changed, now):
        other = self.rng.random() < .25                        # into the profile the modem does not run
        number = 1 - self.home if other else self.home
        before, theirs, limits, own = self.path.read_text(), self.fresh(self.home), self.written(), self.own()
        captured = dce.nvram._values(dce.profiles.get(number)) # the profile as this modem knows it
        answer = dce.feed(f'AT&W{number}\r'.encode())
        self.note(f'changed {changed}, AT&W{number} {answer}')
        after, fresh = self.path.read_text(), self.fresh(self.home)
        if b'ERROR' in answer:
            if not other and (theirs, limits) == (self.read, self.limits):
                return 'refused, but nobody else changed anything'
            return self.refused(dce, before, after, changed or self.repeated or other)
        dce.feed(f'AT&W{number}\r'.encode())
        if self.path.read_text() != after:
            return 'a second AT&W changed the file'
        config = config_file.load(self.path)
        if config.unknown != config_file.parse(before)[0].unknown:
            return 'a key this version does not know is lost'
        if any(self.store.get(ref) is None for ref in config.references):
            return 'a password is lost'
        if other:
            if fresh != theirs:
                return 'saving one profile changed the other'
            dce.online = False
            running = self.fresh(number)
            lost = [n for n, value in changed.items() if value not in (running[n], read(n, captured))]
            dce.feed(b'ATZ\r')
            self.has_read(self.fresh())
            return lost and f'AT&W{number} did not save {lost}'
        both = [n for n in changed if self.said.get(n) != own.get(n) and theirs[n] not in (self.read[n], now[n])]
        if both:
            return f'{both} changed here and elsewhere, and no ERROR'
        for name in VALUES:
            if name in NETWORK and any(n in NETWORK for n in changed):     # one setting: all as the modem runs with it
                right = {now[name]}
            else:
                right = {changed.get(name, theirs[name])}
            if name in self.repeated:
                right.add(now[name])
            if name == MAX_RATE and MODULATION in changed and MAX_RATE not in changed:     # it goes with its standard
                right |= {now[name], theirs[name]}
                if MAX_RATE not in own:                        # another took the limit out: none beside our standard
                    plain = AtDce()
                    plain.feed(f'AT+MS={now[MODULATION]}\r'.encode())
                    right.add(config_schema.read(plain, name, TABLE))
            if fresh[name] not in right:
                return f'{name}: {now[name]} here ({name in changed}), {theirs[name]} in the file, saved {fresh[name]}'
        self.has_read(now)
        return None

    def refused(self, dce, before, after, ours):
        if after != before:
            return 'refused, but the file changed'
        if not ours:
            return 'refused, but no AT command changed anything'
        dce.online, fresh = False, self.fresh()
        dce.feed(b'ATZ\r')
        if values(dce) != fresh:
            return 'ATZ is not what the file says'
        if b'ERROR' in dce.feed(f'AT&W{dce.power_up_profile}\r'.encode()) or self.fresh() != fresh:
            return 'AT&W after ATZ is refused or changes something'
        self.has_read(fresh)
        return None


def check(seed, native, reloads):
    with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {'EL_MODEM_FACTORY_NATIVE': native}):
        sequence = Sequence(seed, root)
        problem = sequence.run(reloads)
        where = f'seed {seed} native={native} reloads={reloads}'
        return problem and f'{where}: {problem}\n' + '\n---\n'.join(sequence.log[-4:])


class RandomTests(unittest.TestCase):
    SEEDS = range(int(os.environ.get('EL_MODEM_RANDOM_SEEDS', '25')))

    def test_aw_saves_ours_and_keeps_theirs(self):
        for native in ('0', '1'):
            for reloads in (False, True):
                for seed in self.SEEDS:
                    self.assertFalse(check(seed, native, reloads))


if __name__ == '__main__':
    count, first = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
    bad = [problem for native in ('0', '1') for reloads in (False, True) for seed in range(first, first + count)
           if (problem := check(seed, native, reloads))]
    print('\n\n'.join(bad[:5]))
    print(f'{4 * count} sequences, {len(bad)} wrong')
    sys.exit(bool(bad))
