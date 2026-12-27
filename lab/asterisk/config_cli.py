"""el-modem config: read and change el-modem.toml from a script or a shell, with the same writer, lock and secret store
as setup and AT&W. Needs no terminal. Phase S3 of plans/el-modem-setup-plan.md.

    el-modem config path
    el-modem config list     [--modem modem-1 [--profile 1] | --account pbx | --defaults]
    el-modem config get KEY  [--modem modem-1 [--profile 1] | --account pbx]
    el-modem config set KEY VALUE [scope]       a password is read from stdin, never from the command line
    el-modem config unset KEY [scope]           remove an override: the value is inherited again
    el-modem config validate [FILE]
    el-modem config export   [--output FILE]    secrets left out
    el-modem config backups  [--remove NAME]
    el-modem config rollback [NAME]             back to the files a migration replaced (El-Modem must be stopped)
    el-modem config migrate  [--dry-run]

Passwords always print as "set" or "not set". Running modems take up a change by its apply class (S2c).
"""
import argparse
import getpass
import json
import os
import shutil
import sys
import time
from pathlib import Path

import config_file
import config_schema
from secret_store import Journal, SecretError, is_reference, open_store, reference

EXIT_OK, EXIT_USAGE, EXIT_INVALID, EXIT_BUSY = 0, 2, 3, 4


def _out(text=''):
    print(text, flush=True)


def _err(text):
    print(f'el-modem config: {text}', file=sys.stderr, flush=True)


def _paths(args):
    toml = Path(args.config).expanduser() if args.config else config_file.default_path()
    if toml.suffix != '.toml':
        toml = toml.with_name('el-modem.toml')
    return toml, toml.parent


def _shown(key, value):
    if key.secret:
        return 'set' if value else 'not set'
    return json.dumps(value) if isinstance(value, str) else str(value)


def _scope_of(args, key):
    """Where KEY is read or written for these options: ('defaults'|'display'|'account'|'modem', name, profile)."""
    if key.scope == 'display':
        return 'display', None, 0
    if key.scope == 'account':
        if not args.account:
            raise ValueError(f'{key.name} is a server detail: name the account with --account')
        return 'account', args.account, 0
    if args.modem:
        return 'modem', args.modem, args.profile
    if key.scope == 'modem':
        raise ValueError(f'{key.name} belongs to one modem: name it with --modem')
    return 'defaults', None, 0


def _target(doc, where, name, profile, create=False):
    """The tomlkit table a scope writes to."""
    import tomlkit
    if where == 'display':
        if 'display' not in doc:
            doc['display'] = tomlkit.table()
        return doc['display']
    if where == 'defaults':
        if 'defaults' not in doc:
            doc['defaults'] = tomlkit.table()
        return doc['defaults']
    if where == 'account':
        accounts = doc.get('account')
        if accounts is None or name not in accounts:
            if not create:
                raise ValueError(f'no account "{name}"')
            if accounts is None:
                doc['account'] = accounts = tomlkit.table(is_super_table=True)
            accounts[name] = tomlkit.table()
        return doc['account'][name]
    block = next((b for b in doc.get('modem') or [] if b.get('id') == name), None)
    if block is None:
        raise ValueError(f'no modem "{name}"')
    if profile == 1:
        if 'profile_1' not in block:
            if not create:
                raise ValueError(f'{name} has no profile 1 (AT&W1 creates it)')
            block['profile_1'] = tomlkit.table()
        return block['profile_1']
    return block


def _flat(table, where):
    reserved = () if where in ('defaults', 'display', 'account') else config_file.MODEM_META + config_file.MODEM_TABLES
    return config_file.flatten({k: v for k, v in table.items() if k not in reserved})


# ---- commands ------------------------------------------------------------------------------------------------------

def cmd_path(args, table):
    toml, directory = _paths(args)
    store = open_store(directory)
    _out(f'file     {toml}{"" if toml.exists() else "  (not created yet)"}')
    _out(f'secrets  {store.name}' + ('  (a file only you can read; plaintext at rest)'
                                     if getattr(store, 'plaintext', False) else ''))
    return EXIT_OK


def cmd_list(args, table):
    toml, _ = _paths(args)
    config = config_file.load(toml, table)
    if args.modem:
        modem = next((m for m in config.modems if m.id == args.modem), None)
        if modem is None:
            raise ValueError(f'no modem "{args.modem}"')
        profile = modem.profiles.get(args.profile)
        if profile is None:
            raise ValueError(f'{args.modem} has no profile {args.profile}')
        account = config.accounts.get(profile.account, {})
        _out(f'# {args.modem} profile {args.profile}' + (f', account {profile.account}' if profile.account else ''))
        merged = {}
        for source, values in (('defaults', config.defaults), (f'account {profile.account}', account),
                               ('this modem', profile.values)):
            for name, value in values.items():
                merged[name] = (value, source)
        for name in sorted(merged):
            value, source = merged[name]
            _out(f'{name:<24} {_shown(table[name], value):<28} {source}')
        return EXIT_OK
    if args.account:
        values = config.accounts.get(args.account)
        if values is None:
            raise ValueError(f'no account "{args.account}"')
        for name in sorted(values):
            _out(f'{name:<24} {_shown(table[name], values[name])}')
        return EXIT_OK
    if args.defaults:
        for name in sorted(config.defaults):
            _out(f'{name:<24} {_shown(table[name], config.defaults[name])}')
        return EXIT_OK
    _out(f'# {toml}')
    for name, value in sorted(config.display.items()):
        _out(f'display.{name:<16} {json.dumps(value)}')
    _out(f'defaults: {len(config.defaults)} set;  accounts: {", ".join(config.accounts) or "none"}')
    for modem in config.modems:
        state = ' (removed)' if modem.removed else '' if modem.enabled else ' (disabled)'
        own = modem.profiles.get(0, config_file.Profile()).values
        _out(f'{modem.id}{state}: {own.get("instance.name", "")!s}  port {own.get("serial.backend", "?")} '
             f'{own.get("serial.device") or own.get("serial.tcp_port") or ""}  profiles {sorted(modem.profiles)}')
    if config.unknown:
        _out('not known to this version: ' + ', '.join(config.unknown))
    return EXIT_OK


def cmd_get(args, table):
    key = table.get(args.key)
    if key is None:
        raise ValueError(f'unknown setting {args.key}')
    toml, _ = _paths(args)
    config = config_file.load(toml, table)
    where, name, profile = _scope_of(args, key)
    if where == 'display':
        value = config.display.get(args.key.split('.', 1)[1])
    elif where == 'defaults':
        value = config.defaults.get(args.key)
    elif where == 'account':
        value = config.accounts.get(name, {}).get(args.key)
    else:
        modem = next((m for m in config.modems if m.id == name), None)
        if modem is None:
            raise ValueError(f'no modem "{name}"')
        p = modem.profiles.get(profile, config_file.Profile())
        value = p.values.get(args.key)
        if value is None and key.scope != 'modem':     # inherited
            value = config.accounts.get(p.account, {}).get(args.key, config.defaults.get(args.key))
    _out('(not set)' if value is None and not key.secret else _shown(key, value))
    return EXIT_OK


def _read_secret(name):
    if sys.stdin.isatty():
        first = getpass.getpass(f'{name}: ')
        if getpass.getpass(f'{name} again: ') != first:
            raise ValueError('the two entries differ')
        return first
    line = sys.stdin.readline()
    return line.rstrip('\r\n')


APPLIES = {'now': 'now', 'next_call': 'from the next call', 'idle': 'when the modem is idle',
           'restart': 'when the modem restarts', 'stored': 'stored (not used by El-Modem yet)'}


def _follow_standard(doc, target, where, standard):
    """The highest rate follows the standard when only the standard is changed, unless it is a lower limit the user
    set: V.34's 33600 left beside V92 would switch 56k off. Written out, so setup shows the rate a call will use."""
    current = {'modem.modulation': 'V34', 'modem.max_rate': 33600}              # the factory settings
    current.update(_flat(doc.get('defaults') or {}, 'defaults'))
    current.update(_flat(target, where))
    old, highest = str(current['modem.modulation']), int(current['modem.max_rate'])
    if old == standard:
        return
    follows = config_file._max_rate_after(standard, old, highest)
    if follows != highest:
        config_file.set_nested(target, 'modem.max_rate', follows)


def write_settings(toml, table, changes, also=None):
    """Write several settings in one locked update (all or none). ``changes``: (key, where, name, profile, value)
    tuples; value None removes the setting so it is inherited again. ``also(doc)`` runs in the same update (the
    wizard sets a modem's account link with it). A password value is the password itself: it
    goes to the secret store under a new versioned reference (journalled) before the file names it. Shared by
    `el-modem config`, the setup editor and the first-run wizard."""
    toml = Path(toml)
    directory = toml.parent
    prepared = []
    for key, where, name, profile, value in changes:
        if key.secret and where != 'modem' and value is not None:
            raise ValueError(f'{key.name} is per modem')
        if value is not None and not key.secret:
            value = key.check(value)
        prepared.append((key, where, name, profile, value))
    journal = Journal(directory / 'secrets.journal.json')
    staged = {'refs': {}}
    with_max = {(where, name, profile) for key, where, name, profile, _ in changes if key.name == 'modem.max_rate'}

    def change(doc):
        staged['refs'].clear()
        if also is not None:
            also(doc)
        for key, where, name, profile, value in prepared:
            target = _target(doc, where, name, profile, create=value is not None)
            dotted = key.name.split('.', 1)[1] if where == 'display' else key.name
            if value is None:
                config_file.remove_nested(target, dotted)
                continue
            if key.secret:
                old = _flat(target, where).get(key.name, '')
                version = 1
                prefix = reference(name, profile, key.name, '')
                if is_reference(old) and old.startswith(prefix) and old[len(prefix):].isdigit():
                    version = int(old[len(prefix):]) + 1
                ref = reference(name, profile, key.name, version)
                staged['refs'][ref] = value
                config_file.set_nested(target, dotted, ref)
                continue
            if key.name == 'modem.modulation' and (where, name, profile) not in with_max:
                _follow_standard(doc, target, where, value)
            config_file.set_nested(target, dotted, value)
        check_modems(doc, table, {name for _, where, name, _, _ in prepared if where == 'modem'})
        if staged['refs']:                             # journal, then the store, then the file names them
            staged['store'] = staged.get('store') or open_store(directory)
            staged['txn'] = f'config-set-{time.time_ns()}'
            journal.begin(staged['txn'], list(staged['refs']))
            for ref, secret in staged['refs'].items():
                staged['store'].put(ref, secret)

    config_file.update(toml, change)
    if staged.get('txn'):
        try:
            journal.commit(staged['txn'])
            journal.reconcile(staged['store'], config_file.secret_references(config_file.load(toml, table)))
        except (OSError, SecretError):
            pass                                        # the file is committed: the next start reconciles


def check_modems(doc, table, idents):
    """Refuse a write that leaves one of these modems unable to start: its block must still make a ModemSpec that
    validates (a COM port named COMn, a pipe name, a baud in range, ports, bind addresses), as the supervisor checks
    when it loads the file. Checked before anything is written or stored."""
    if not idents:
        return
    import tomlkit
    from modem_supervisor import ModemSpec
    config, _ = config_file.parse(tomlkit.dumps(doc), table)
    for modem in config.modems:
        if modem.id not in idents or modem.removed:
            continue
        values = config_file.modem_spec_values(modem)
        values.setdefault('name', f"Modem {modem.id.split('-')[1]}")
        try:
            ModemSpec(**values).validate()
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{modem.id}: {exc}') from None


def write_setting(toml, table, key, where, name, profile, value):
    """One setting; returns when it applies."""
    write_settings(toml, table, [(key, where, name, profile, value)])
    return APPLIES[key.apply]


def cmd_set(args, table, unset=False):
    key = table.get(args.key)
    if key is None:
        raise ValueError(f'unknown setting {args.key}')
    toml, _ = _paths(args)
    where, name, profile = _scope_of(args, key)
    if key.secret and where != 'modem':
        raise ValueError(f'{key.name} is per modem: name it with --modem')
    if unset:
        value = None
    elif key.secret:
        if args.value is not None:
            raise ValueError('a password is never given on the command line: it is read from stdin')
        plain = _read_secret(args.key)
        value = None if plain == '' else plain
    else:
        if args.value is None:
            raise ValueError('a value is needed')
        value = args.value
    applies = write_setting(toml, table, key, where, name, profile, value)
    _out(f'{args.key} {"removed" if unset else "set"}' + ('' if where == 'display' else f'; applies {applies}'))
    return EXIT_OK


def cmd_validate(args, table):
    path = Path(args.file) if args.file else _paths(args)[0]
    try:
        config, _ = config_file.parse(path.read_text(encoding='utf-8'), table)
    except config_file.ConfigError as exc:
        for problem in exc.problems:
            _out(f'invalid: {problem}')
        return EXIT_INVALID
    _out(f'valid: {len(config.modems)} modems, {len(config.accounts)} accounts')
    for item in config.unknown:
        _out(f'not known to this version (kept, ignored): {item}')
    return EXIT_OK


def cmd_export(args, table):
    import tomlkit
    toml, _ = _paths(args)
    _, doc = config_file.parse(toml.read_text(encoding='utf-8'), table)

    def scrub(item):
        for k in list(item.keys()):
            v = item[k]
            if hasattr(v, 'items'):
                scrub(v)
            elif isinstance(v, str) and is_reference(v):
                item[k] = ''
        return item
    scrub(doc)
    for block in doc.get('modem') or []:
        scrub(block)
    text = '# Exported from El-Modem; passwords are not included.\n' + tomlkit.dumps(doc)
    if args.output:
        Path(args.output).write_text(text, encoding='utf-8')
        _out(f'exported to {args.output} (passwords not included)')
    else:
        sys.stdout.write(text)
    return EXIT_OK


def _backups(directory):
    root = directory / 'backups'
    out = []
    for path in sorted(root.glob('*/manifest.json')) if root.exists() else []:
        try:
            manifest = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            manifest = {}
        out.append((path.parent, manifest))
    return out


def cmd_backups(args, table):
    _, directory = _paths(args)
    backups = _backups(directory)
    if args.remove:
        match = [b for b in backups if b[0].name == args.remove]
        if not match:
            raise ValueError(f'no backup "{args.remove}"')
        folder, manifest = match[0]
        verified = [b for b in backups if b[1].get('verified')]
        if not manifest.get('verified') or verified == [match[0]]:
            raise ValueError('refusing: it is unverified or the only verified copy to roll back to')
        shutil.rmtree(folder)
        _out(f'removed backup {args.remove}')
        return EXIT_OK
    if not backups:
        _out('no backups')
    for folder, manifest in backups:
        age = ''
        try:
            days = (time.time() - folder.stat().st_mtime) / 86400
            age = f'{days:.0f} days old'
        except OSError:
            pass
        _out(f'{folder.name}  {"verified" if manifest.get("verified") else "UNVERIFIED"}  {age}  '
             f'{len(manifest.get("files", []))} files  (hold the old plaintext passwords)')
    return EXIT_OK


def _supervisor_running(toml):
    """True when a supervisor holds its lifetime lock beside this configuration (config.json.lock or
    el-modem.toml.lock, whichever --config it was started with)."""
    for lock in (toml.with_name('config.json.lock'), Path(str(toml) + '.lock')):
        if not lock.exists():
            continue
        try:
            handle = open(lock, 'a+b')
        except OSError:
            return True
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    return True
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except BlockingIOError:
                    return True
        finally:
            handle.close()
    return False


def cmd_rollback(args, table):
    toml, directory = _paths(args)
    backups = [b for b in _backups(directory) if b[1].get('verified')]
    if args.name:
        backups = [b for b in backups if b[0].name == args.name]
    if not backups:
        raise ValueError('no verified backup to roll back to')
    if _supervisor_running(toml):
        _err('El-Modem is running: stop it first')
        return EXIT_BUSY
    folder, manifest = backups[-1]
    stamp = time.strftime('%Y%m%d-%H%M%S')
    if toml.exists():
        kept = toml.with_name(f'el-modem.toml.rolled-back-{stamp}')
        os.replace(toml, kept)
        _out(f'el-modem.toml kept as {kept.name}')
    for relative in manifest.get('files', []):
        source, target = folder / relative, directory / relative
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        shutil.copyfile(source, target)
        if hasattr(os, 'chmod'):
            os.chmod(target, 0o600)
    _out(f'restored {len(manifest.get("files", []))} files from backup {folder.name}; the next start migrates again '
         'unless you start the older El-Modem')
    return EXIT_OK


def cmd_migrate(args, table):
    import config_migrate
    toml, directory = _paths(args)
    legacy = directory / 'config.json'
    if args.dry_run:
        report = config_migrate.migrate(legacy, toml, dry_run=True, table=table)
        _out(f'{report["status"]}: {report.get("modems", 0)} modems, {report.get("secrets", 0)} passwords; '
             'nothing written')
        return EXIT_OK
    message = config_migrate.on_start(legacy)
    _out(message or 'nothing to migrate')
    return EXIT_OK


def parser():
    p = argparse.ArgumentParser(prog='el-modem config', description='Read and change el-modem.toml.')
    p.add_argument('--config', help='the configuration file (default: ~/.config/el-modem/el-modem.toml)')
    sub = p.add_subparsers(dest='command', required=True)

    def scoped(q, profile=True):
        q.add_argument('--modem')
        q.add_argument('--account')
        if profile:
            q.add_argument('--profile', type=int, choices=(0, 1), default=0)
        return q
    sub.add_parser('path')
    q = scoped(sub.add_parser('list'))
    q.add_argument('--defaults', action='store_true')
    q = scoped(sub.add_parser('get'))
    q.add_argument('key')
    q = scoped(sub.add_parser('set'))
    q.add_argument('key')
    q.add_argument('value', nargs='?')
    q = scoped(sub.add_parser('unset'))
    q.add_argument('key')
    q = sub.add_parser('validate')
    q.add_argument('file', nargs='?')
    q = sub.add_parser('export')
    q.add_argument('--output')
    q = sub.add_parser('backups')
    q.add_argument('--remove')
    q = sub.add_parser('rollback')
    q.add_argument('name', nargs='?')
    q = sub.add_parser('migrate')
    q.add_argument('--dry-run', action='store_true')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    table = config_schema.keys()
    commands = dict(path=cmd_path, list=cmd_list, get=cmd_get, set=cmd_set, validate=cmd_validate,
                    export=cmd_export, backups=cmd_backups, rollback=cmd_rollback, migrate=cmd_migrate,
                    unset=lambda a, t: cmd_set(a, t, unset=True))
    try:
        return commands[args.command](args, table)
    except config_file.ConfigError as exc:
        for problem in exc.problems:
            _err(problem)
        return EXIT_INVALID
    except (ValueError, SecretError, TimeoutError, config_file.Conflict) as exc:
        _err(str(exc))
        return EXIT_USAGE
    except FileNotFoundError as exc:
        _err(f'{exc.filename}: not found')
        return EXIT_USAGE


if __name__ == '__main__':
    raise SystemExit(main())
