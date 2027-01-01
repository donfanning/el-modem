"""Move today's configuration (the supervisor's config.json and each modem's instances/<id>/profiles.json) into
el-modem.toml and the secret store, and prove nothing changed.

Order (plan 12.4 and 12.8):
  1. Read the old files; build the new text with passwords replaced by references.
  2. Verify on the text, before anything is written: every modem's effective settings (Supervisor.effective, which
     overlays profile 0's boot settings) and both profiles' snapshots, rebuilt from the new text, equal the old ones
     key for key; stored numbers and display options too.
  3. Back up the old files (user-only permissions), journal the secrets, write them, verify again with the real store.
  4. Replace el-modem.toml; commit the journal; mark the backup verified.

A crash at any step leaves the old files working and at most some journalled secrets, which the next run reuses or
reconciles. A second run finds el-modem.toml and changes nothing. The old files stay in place: until phase S2 moves
the supervisor and AT&W onto el-modem.toml they are still what the modems run from (and still hold the plaintext
passwords, as the backups do).
"""
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import tomlkit

import config_file
import config_schema
from config_file import SPEC_KEYS, set_nested
from secret_store import Journal, open_store, reference

BACKUP_MODE, BACKUP_DIR_MODE = 0o600, 0o700


class MigrationError(Exception):
    pass


class MemoryStore:
    """Holds secrets for a dry run; nothing leaves the process."""
    name, plaintext = 'memory', False

    def __init__(self):
        self.data = {}

    def get(self, ref):
        return self.data.get(ref)

    def put(self, ref, value):
        self.data[ref] = value

    def delete(self, ref):
        self.data.pop(ref, None)


def _legacy_profiles(path):
    """profiles.json in either layout -> ({number: snapshot}, {slot: number}, power-up profile)."""
    if not path.exists():
        return {}, {}, 0
    data = json.loads(path.read_text(encoding='utf-8'))
    if 'profiles' in data:
        return ({int(k): v for k, v in data['profiles'].items()},
                {int(k): v for k, v in (data.get('numbers') or {}).items()},
                1 if data.get('power_up') == 1 else 0)
    return {int(k): v for k, v in data.items()}, {}, 0            # the first layout: profiles only


def normalized(snapshot, backend):
    """A snapshot as the DCE itself would hold it after loading (lists become tuples, bad values are reset)."""
    dce = config_schema.factory_modem(backend)
    dce.profiles = {0: snapshot}
    dce._load_profile(0)
    return dce._profile_snapshot()


def comparable(snapshot, profile_number):
    snap = json.loads(json.dumps(snapshot))                       # tuples -> lists, int keys -> str, a deep copy
    snap.get('registers', {}).pop('1', None)                       # S1 counts rings; it is not a setting
    if profile_number == 0:                                       # boot settings are the modem's own (ModemSpec)
        for name in SPEC_KEYS:
            snap.get('extended_settings', {}).pop(name, None)
    snap['extended_settings'] = {k: str(v) for k, v in snap.get('extended_settings', {}).items()}
    return snap


# The +MS factory values depend on the process (a worker powers up V.34/33600, anything else V.32bis/14400), so a
# saved profile always records them: omitting them would change modulation depending on who reads the file.
ALWAYS_WRITTEN = frozenset(config_schema.modem_settings.MS)


def snapshot_values(snapshot, table, backend):
    """The keys of one saved profile that differ from the factory values, in file form."""
    dce, factory = config_schema.factory_modem(backend), config_schema.factory_modem(backend)
    dce.profiles = {0: snapshot}
    dce._load_profile(0)
    out = {}
    for name, key in table.items():
        if key.scope == 'display' or name in config_schema.modem_settings.ENV:
            continue
        value, default = config_schema.read(dce, name, table), config_schema.read(factory, name, table)
        if value != default or name in ALWAYS_WRITTEN:
            out[name] = value
    for name, value in snapshot.get('extended_settings', {}).items():
        key = table.get(name)
        if key is None:
            raise MigrationError(f'profile setting {name} is not known to this version')
        out[name] = key.parse(value)
    return out


def build(legacy_path, table=None):
    """The new file's text and the secrets it references, from the old files. Nothing is written."""
    from modem_supervisor import Supervisor
    table = table or config_schema.keys()
    legacy_path = Path(legacy_path)
    supervisor = Supervisor(legacy_path, legacy=True)
    doc = tomlkit.document()
    doc.add(tomlkit.comment('El-Modem configuration. Edit with "el-modem setup" or by hand; AT&W writes here too.'))
    doc.add(tomlkit.comment(f'Migrated from {legacy_path.name} and instances/*/profiles.json on '
                            f'{time.strftime("%Y-%m-%d %H:%M")}; the old files are backed up under backups/.'))
    doc['schema'] = config_file.SCHEMA
    display = tomlkit.table()
    for name, value in supervisor.display.items():
        display[name] = value
    doc['display'] = display
    defaults = tomlkit.table()
    defaults.add(tomlkit.comment('Settings shared by every modem; a modem block overrides any of them.'))
    doc['defaults'] = defaults
    accounts, secrets, expected = {}, {}, {}
    modems = tomlkit.aot()

    def account_for(values):
        mine = {k: values.pop(k) for k in list(values) if table[k].scope == 'account'}
        if not mine:
            return ''
        for name, existing in accounts.items():
            if existing == mine:
                return name
        name = 'pbx' if not accounts else f'pbx-{len(accounts) + 1}'
        accounts[name] = mine
        return name

    for spec in supervisor.specs:
        effective = supervisor.effective(spec)
        profiles, numbers, power_up = _legacy_profiles(supervisor.root / spec.id / 'profiles.json')
        block = tomlkit.table()
        block['id'] = spec.id
        if not spec.enabled:
            block['enabled'] = False
        if power_up:
            block['power_up_profile'] = power_up
        block_profiles = {}
        for number in (0, 1):
            if number not in profiles and number != 0:
                continue
            # A modem that never saved a profile has none: its worker keeps its own power-up defaults.
            values = snapshot_values(profiles[number], table, effective.serial) if number in profiles else {}
            if number == 0:                                       # the modem's own settings, always written
                for name, attribute in SPEC_KEYS.items():
                    value = getattr(effective, attribute)
                    values[name] = value
            for name in [n for n in values if table[n].secret]:
                if values[name]:
                    ref = reference(spec.id, number, name, 1)
                    secrets[ref] = values[name]
                    values[name] = ref
                else:
                    del values[name]
            block_profiles[number] = (account_for(values), values)
        account, values = block_profiles[0]
        if account:
            block['account'] = account
        for name in sorted(values, key=_order):
            set_nested(block, name, values[name])
        if numbers:
            table_numbers = tomlkit.table()
            for slot in sorted(numbers):
                table_numbers[str(slot)] = numbers[slot]
            block['numbers'] = table_numbers
        if 1 in block_profiles:
            account1, values1 = block_profiles[1]
            profile_1 = tomlkit.table()
            if account1:
                profile_1['account'] = account1
            for name in sorted(values1, key=_order):
                set_nested(profile_1, name, values1[name])
            block['profile_1'] = profile_1
        modems.append(block)
        expected[spec.id] = dict(spec=asdict(effective), numbers=numbers, power_up=power_up,
                                 profiles={n: comparable(normalized(s, effective.serial), n)
                                           for n, s in profiles.items() if n in (0, 1)})
    if accounts:
        account_table = tomlkit.table(is_super_table=True)
        for name, values in accounts.items():
            entry = tomlkit.table()
            for key in sorted(values, key=_order):
                set_nested(entry, key, values[key])
            account_table[name] = entry
        doc['account'] = account_table
    doc['modem'] = modems
    return tomlkit.dumps(doc), secrets, dict(display=dict(supervisor.display), modems=expected)


def _order(name):
    """Keep the file readable: identity and port first, then modem behaviour, network, then the rest."""
    groups = ('instance.', 'serial.', 'sip.', 'iax.', 'network.', 'modem.', 'bell212.', 'v23.', 's', 'dsp.')
    for index, prefix in enumerate(groups):
        if name.startswith(prefix):
            return index, name
    return len(groups), name


def verify(text, store, expected, table=None):
    """Every difference between the new text (with secrets from ``store``) and the old configuration."""
    table = table or config_schema.keys()
    config, _ = config_file.parse(text, table)
    problems = []
    if config.display != expected['display']:
        problems.append(f'display: {config.display} != {expected["display"]}')
    by_id = {m.id: m for m in config.modems}
    if set(by_id) != set(expected['modems']):
        problems.append(f'modems: {sorted(by_id)} != {sorted(expected["modems"])}')
    for ident, old in expected['modems'].items():
        modem = by_id.get(ident)
        if modem is None:
            continue
        spec = config_file.modem_spec_values(modem)
        for attribute, value in old['spec'].items():
            if spec.get(attribute, value if attribute == 'enabled' else None) != value:
                problems.append(f'{ident}: {attribute} {spec.get(attribute)!r} != {value!r}')
        if modem.numbers != old['numbers']:
            problems.append(f'{ident}: stored numbers differ')
        if modem.power_up_profile != old['power_up']:
            problems.append(f'{ident}: power-up profile {modem.power_up_profile} != {old["power_up"]}')
        for number in (0, 1):
            new = config_file.profile_snapshot(config, modem, number, store, table,
                                               lambda: config_schema.factory_modem(old['spec']['serial']))
            if number not in old['profiles']:
                if number == 1 and new is not None:
                    problems.append(f'{ident}: profile 1 appeared')
                continue
            new = comparable(new, number)
            want = old['profiles'][number]
            for part in sorted(set(want) | set(new)):
                if want.get(part) != new.get(part):
                    if isinstance(want.get(part), dict) and isinstance(new.get(part), dict):
                        for k in sorted(set(want[part]) | set(new[part])):
                            if want[part].get(k) != new[part].get(k):
                                shown = 'differs' if (part == 'net' and k in ('103', '113')) else \
                                    f'{want[part].get(k)!r} -> {new[part].get(k)!r}'
                                problems.append(f'{ident} profile {number}: {part}[{k}] {shown}')
                    else:
                        problems.append(f'{ident} profile {number}: {part} {want.get(part)!r} -> '
                                        f'{new.get(part)!r}')
    return problems


def _backup(legacy_path, directory, stamp):
    """Copy the old files under backups/<stamp>/, user-only. Returns the backup directory."""
    root = Path(legacy_path).parent
    base = Path(directory) / 'backups'
    base.mkdir(parents=True, exist_ok=True, mode=BACKUP_DIR_MODE)
    target, suffix = base / stamp, 1
    while True:                                                   # a retry in the same second gets its own folder
        try:
            target.mkdir(mode=BACKUP_DIR_MODE)
            break
        except FileExistsError:
            suffix += 1
            target = base / f'{stamp}-{suffix}'
    os.chmod(target.parent, BACKUP_DIR_MODE)
    files = [Path(legacy_path)] + sorted((root / 'instances').glob('*/profiles.json'))
    copied = []
    for source in files:
        relative = source.relative_to(root)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True, mode=BACKUP_DIR_MODE)
        shutil.copyfile(source, destination)
        os.chmod(destination, BACKUP_MODE)
        copied.append(relative.as_posix())                       # the same on every platform
    manifest = dict(created=stamp, verified=False, files=copied,
                    note='These copies hold the old plaintext passwords. "el-modem config rollback" restores them.')
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    os.chmod(target / 'manifest.json', BACKUP_MODE)
    return target


def retire(report, legacy_path):
    """After a verified migration, remove the old files the modems no longer read (they hold plaintext passwords);
    the verified backup keeps copies for rollback. Returns the files removed."""
    if report.get('status') != 'migrated':
        return []
    manifest = json.loads((Path(report['backup']) / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('verified'):
        return []
    root, removed = Path(legacy_path).parent, []
    for relative in manifest['files']:
        path = root / relative
        if (Path(report['backup']) / relative).read_bytes() != path.read_bytes():
            continue                                              # changed since the backup: leave it alone
        path.unlink()
        removed.append(relative)
    return removed


def on_start(config_path, store=None):
    """What el-modem does before starting the supervisor: migrate once, retire the old files. A failure leaves the
    old files in place and the supervisor runs from them, as before. Returns a line for the user, or ''."""
    config_path = Path(config_path)
    if config_path.suffix != '.json' or not config_path.exists():
        return ''
    toml_path = config_path.with_name('el-modem.toml')
    if toml_path.exists():
        return ''
    try:
        report = migrate(config_path, toml_path, store=store)
    except (MigrationError, OSError, ValueError) as exc:
        return f'configuration not migrated, still using {config_path.name}: {exc}'
    removed = retire(report, config_path)
    where = 'a protected file' if report.get('store_plaintext') else report.get('store')
    return (f"configuration moved to {toml_path} ({report['modems']} modems, {report['secrets']} passwords in "
            f"{where}); old files backed up in {report['backup']}" + ('' if removed else
                                                                     '; old files left in place'))


def migrate(legacy_path, toml_path=None, store=None, dry_run=False, table=None):
    """Migrate once. Returns a report dict; raises MigrationError (nothing committed) if verification fails."""
    table = table or config_schema.keys()
    legacy_path = Path(legacy_path)
    toml_path = Path(toml_path) if toml_path else legacy_path.parent / 'el-modem.toml'
    if toml_path.exists():
        return dict(status='already migrated', toml=str(toml_path))
    if not legacy_path.exists():
        return dict(status='nothing to migrate', toml=str(toml_path))
    text, secrets, expected = build(legacy_path, table)
    rehearsal = MemoryStore()
    for ref, value in secrets.items():
        rehearsal.put(ref, value)
    problems = verify(text, rehearsal, expected, table)
    if problems:
        raise MigrationError('the new file would change these settings: ' + '; '.join(problems))
    report = dict(status='dry run' if dry_run else 'migrated', toml=str(toml_path), modems=len(expected['modems']),
                  secrets=len(secrets), legacy_left_in_place=True)
    if dry_run:
        report['text'] = text
        return report
    store = store or open_store(toml_path.parent)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    backup = _backup(legacy_path, toml_path.parent, stamp)
    journal = Journal(toml_path.parent / 'secrets.journal.json')
    txn = f'migrate-{stamp}'
    journal.begin(txn, secrets)
    for ref, value in secrets.items():
        store.put(ref, value)
    problems = verify(text, store, expected, table)                # again, with the real store
    if problems:
        raise MigrationError('the secret store did not return what was written: ' + '; '.join(problems))
    with config_file.locked(toml_path):
        if toml_path.exists():                                    # another migration won the race
            return dict(status='already migrated', toml=str(toml_path))
        report['revision'] = config_file.write_text(toml_path, text)
    journal.commit(txn)
    manifest_path = backup / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest.update(verified=True, toml_revision=report['revision'])
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    report.update(backup=str(backup), store=store.name, store_plaintext=bool(getattr(store, 'plaintext', False)))
    return report
