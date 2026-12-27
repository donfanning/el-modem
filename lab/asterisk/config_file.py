"""el-modem.toml: the one configuration file. Reading, validation, format-preserving writes, and turning a modem's
block back into the running state the supervisor and the DCE use today.

Layout (keys are config_schema's dotted names; TOML dotted keys nest, and are flattened again on read):

    schema = 1
    [display]          lamps = "classic"
    [defaults]         modem.echo = 0 ...        shared by every modem unless one overrides it
    [account.pbx]      sip.server = "..." ...     server details, shared; never credentials
    [[modem]]          id, enabled, power_up_profile, account, then profile 0's overrides and the modem's own
                       settings (serial port, SIP bind, credentials; passwords are secret: references)
    [modem.numbers]    "0" = "5551212"           stored numbers (AT&Zn)
    [modem.profile_1]  account, then profile 1's overrides (AT&W1), independent of profile 0

A profile holds what differs from the factory values after [defaults] and its account are applied.

Writes take an OS lock on el-modem.toml.writelock, reread the file, apply the change, validate, write a temporary file
in the same directory, fsync and replace (retrying a Windows sharing violation). Every write returns the new
revision (a hash of the bytes) so a writer can tell whether the file changed since it read it.

Phase S1 of plans/el-modem-setup-plan.md.
"""
import contextlib
import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import tomlkit

import config_schema
import modem_settings
from secret_store import SecretError, is_reference

SCHEMA = 1
MODEM_META = ('id', 'enabled', 'removed', 'power_up_profile', 'account')
MODEM_TABLES = ('numbers', 'profile_1')
# The modem's own settings; they are the supervisor's ModemSpec (Supervisor.BOOT), so they live in profile 0 only.
SPEC_KEYS = {
    'instance.name': 'name', 'serial.backend': 'serial', 'serial.tcp_port': 'serial_port',
    'serial.device': 'serial_device', 'serial.baud': 'serial_baud', 'sip.bind_host': 'sip_host',
    'sip.bind_port': 'sip_port', 'sip.media_host': 'media_host', 'sip.media_port': 'media_port'}


class ConfigError(ValueError):
    """The file is not valid. ``problems`` lists each one as 'where: what'."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__('; '.join(self.problems))


def default_directory():
    return Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')) / 'el-modem'


def default_path():
    """Beside the supervisor's config.json and instances/ (the folder El-Modem has always used)."""
    return default_directory() / 'el-modem.toml'


def revision(data: bytes):
    return hashlib.sha256(data).hexdigest()[:16]


def flatten(table, prefix=''):
    out = {}
    for key, value in table.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            out.update(flatten(value, name + '.'))
        else:
            out[name] = value.unwrap() if hasattr(value, 'unwrap') else value
    return out


@dataclass
class Profile:
    account: str = ''
    values: dict = field(default_factory=dict)          # flat key -> value, as written


@dataclass
class ModemBlock:
    id: str
    enabled: bool = True
    power_up_profile: int = 0
    removed: bool = False                               # removed from the dashboard; kept for recovery
    profiles: dict = field(default_factory=dict)        # 0 / 1 -> Profile
    numbers: dict = field(default_factory=dict)         # int -> str


@dataclass
class Config:
    display: dict
    defaults: dict
    accounts: dict                                      # name -> flat values
    modems: list
    unknown: list                                       # 'where: key' for keys this version does not know
    revision: str = ''


def _value(key, value, where, problems):
    """Validate one value against the table; returns it in the form the file stores."""
    if key.secret:
        if value in ('', None) or is_reference(value):
            return value or ''
        problems.append(f'{where}: {key.name} must be a secret: reference, not a password')
        return None
    try:
        if key.field in config_schema.TUPLE_FIELDS:
            parts = str(value).split(',')
            if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
                raise ValueError(f'{key.name}: two numbers required, for example "3,3"')
            return ','.join(p.strip() for p in parts)
        if key.kind == 'text' and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)                              # a port written as a number in a text key
        return key.parse(value)
    except ValueError as exc:
        problems.append(f'{where}: {exc}')
        return None


def _check_values(flat, allowed_scopes, where, table, problems, unknown):
    out = {}
    for name, value in flat.items():
        key = table.get(name)
        if key is None:
            unknown.append(f'{where}: {name}')
            continue
        if key.scope not in allowed_scopes:
            problems.append(f'{where}: {name} belongs in a {key.scope} section')
            continue
        parsed = _value(key, value, where, problems)
        if parsed is not None:
            out[name] = parsed
    return out


def parse(text, table=None):
    """Validate the text of an el-modem.toml. Unknown keys are tolerated (listed in ``unknown``); a newer schema,
    a misplaced key or a bad value is refused."""
    table = table or config_schema.keys()
    problems, unknown = [], []
    try:
        doc = tomlkit.parse(text)
    except Exception as exc:                            # tomlkit raises its own ParseError subclasses
        raise ConfigError([f'not valid TOML: {exc}']) from None
    schema = doc.get('schema')
    if schema != SCHEMA:
        raise ConfigError([f'schema {schema!r} is not supported by this version (expected {SCHEMA})'])
    display = {name[len('display.'):]: value for name, value in
               _check_values(flatten(doc.get('display', {}), 'display.'), ('display',), 'display', table, problems,
                             unknown).items()}                # the supervisor's names: {'lamps': 'classic'}
    defaults = _check_values(flatten(doc.get('defaults', {})), ('defaults',), 'defaults', table, problems, unknown)
    accounts = {}
    for name, values in (doc.get('account') or {}).items():
        accounts[name] = _check_values(flatten(values), ('account',), f'account.{name}', table, problems, unknown)
    modems, ids = [], set()
    for index, block in enumerate(doc.get('modem') or []):
        where = f'modem[{index + 1}]'
        ident = block.get('id')
        if not isinstance(ident, str) or not ident.startswith('modem-') or not ident[6:].isdigit():
            problems.append(f'{where}: id must look like "modem-1"')
            continue
        if ident in ids:
            problems.append(f'{where}: duplicate id {ident}')
        ids.add(ident)
        where = ident
        modem = ModemBlock(ident, bool(block.get('enabled', True)), int(block.get('power_up_profile', 0)),
                           bool(block.get('removed', False)))
        if modem.power_up_profile not in (0, 1):
            problems.append(f'{where}: power_up_profile must be 0 or 1')
        for number, tables in ((0, block), (1, block.get('profile_1'))):
            if tables is None:
                continue
            flat = {k: v for k, v in flatten({k: v for k, v in tables.items()
                                               if k not in MODEM_META + MODEM_TABLES}).items()}
            scopes = ('defaults', 'modem')
            values = _check_values(flat, scopes, where if number == 0 else f'{where}.profile_1', table, problems,
                                   unknown)
            account = str(tables.get('account', ''))
            if account and account not in accounts:
                problems.append(f'{where}: account "{account}" is not defined')
            modem.profiles[number] = Profile(account, values)
        for slot, number in (block.get('numbers') or {}).items():
            if not str(slot).isdigit() or not isinstance(number, str):
                problems.append(f'{where}: numbers must map "0".."9" to text')
                continue
            modem.numbers[int(slot)] = str(number)
        modems.append(modem)
    if problems:
        raise ConfigError(problems)
    return Config(display, defaults, accounts, modems, unknown, revision(text.encode('utf-8'))), doc


def power_up_value(path, modem_id, name):
    """One setting as a modem powers up with it, or None: read without the key table, which loads the DCE."""
    doc = tomlkit.parse(Path(path).read_text(encoding='utf-8'))
    for block in doc.get('modem') or []:
        if block.get('id') == modem_id:
            profile = block.get('profile_1') or {} if block.get('power_up_profile') == 1 else block
            return flatten(profile).get(name, flatten(doc.get('defaults') or {}).get(name))
    return None


def load(path, table=None):
    data = Path(path).read_bytes()
    config, _ = parse(data.decode('utf-8'), table)
    return config


def secret_references(config):
    """Every secret reference the file names (profile 0 and 1 of every modem)."""
    refs = set()
    for modem in config.modems:
        for profile in modem.profiles.values():
            refs.update(v for v in profile.values.values() if is_reference(v))
    return refs


# ---- turning a modem block into today's running state ------------------------------------------------------------

def _fresh_dce():
    from modem_dce import AtDce
    return AtDce()


def _set(dce, key, value):
    """Store a saved value into a DCE directly, as _load_profile does (not through the AT parser: a stored framing
    the current port cannot offer is still the saved value)."""
    name = key.name
    if key.field:
        if key.field in config_schema.TUPLE_FIELDS:
            setattr(dce, key.field, tuple(int(p) for p in str(value).split(',')))
        elif key.field in config_schema.BOOL_FIELDS:
            setattr(dce, key.field, bool(int(value)))
        else:
            setattr(dce, key.field, value)
    elif name in modem_settings.FIELDS:
        setattr(dce, modem_settings.FIELDS[name], int(value))
    elif name in modem_settings.NETWORK:
        dce.net[modem_settings.NETWORK[name]] = str(value)
    elif name in modem_settings.MS:
        dce.ms[modem_settings.MS[name]] = value if name == 'modem.modulation' else int(value)
    elif name in modem_settings.ENV:
        dce.extended_settings[name] = str(value)
    else:
        dce.registers[int(name[1:])] = int(value)


def _max_rate_after(standard, old_standard, old_max):
    """The highest rate once the standard changes and none is given with it (modem_dce.ms_max_for)."""
    from modem_dce import MS_TOP_RATE, ms_max_for
    if standard not in MS_TOP_RATE:
        return old_max
    return ms_max_for(standard, {'mod': old_standard, 'max': old_max})


def profile_snapshot(config, modem, number, store, table=None):
    """Profile ``number`` of ``modem`` in the DCE's own snapshot form (what profiles.json holds), with secrets
    resolved through ``store``. Raises SecretError if a referenced secret is missing."""
    table = table or config_schema.keys()
    profile = modem.profiles.get(number)
    if profile is None:
        return None
    dce = _fresh_dce()
    layers = [config.defaults, config.accounts.get(profile.account, {}), profile.values]
    for layer in layers:
        if 'modem.modulation' in layer and 'modem.max_rate' not in layer:
            dce.ms['max'] = _max_rate_after(layer['modem.modulation'], dce.ms['mod'], dce.ms['max'])
        for name, value in layer.items():
            key = table[name]
            if key.scope == 'display':
                continue
            if key.secret and value:
                secret = store.get(value)
                if secret is None:
                    raise SecretError(f'{modem.id}: {name} names a secret the store does not have')
                value = secret
            _set(dce, key, value)
    dce._normalize_stored_settings()
    return dce._profile_snapshot()


def modem_spec_values(modem):
    """The ModemSpec fields (Supervisor's config.json) for this modem block."""
    values = {'id': modem.id, 'enabled': modem.enabled}
    for name, attribute in SPEC_KEYS.items():
        if name in modem.profiles.get(0, Profile()).values:
            value = modem.profiles[0].values[name]
            values[attribute] = int(value) if attribute.endswith(('port', 'baud')) else value
    return values


# ---- writing -------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def locked(path, timeout=10.0):
    """An OS-level lock on ``<file>.writelock``, held across read-merge-write by every writer (supervisor, AT&W, setup,
    the config command)."""
    # Not '<file>.lock': that is the supervisor's lifetime lock when --config names el-modem.toml itself.
    lock_path = Path(str(path) + '.writelock')
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle = open(lock_path, 'a+b')
    deadline = time.monotonic() + timeout
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('configuration file is locked by another writer') from None
                    time.sleep(0.05)
        else:
            import fcntl
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('configuration file is locked by another writer') from None
                    time.sleep(0.05)
        yield
    finally:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            handle.close()


def _replace(temporary, path, attempts=20):
    """os.replace, retrying while Windows reports a sharing violation (an editor or antivirus has the file open)."""
    for attempt in range(attempts):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_text(path, text):
    """Validate, then atomically replace ``path`` (same-directory temporary, fsync, replace). Caller holds the lock."""
    parse(text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = text.encode('utf-8')
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        if hasattr(os, 'fchmod'):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'wb') as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        _replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if hasattr(os, 'O_DIRECTORY'):
        with contextlib.suppress(OSError):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    return revision(data)


class Conflict(Exception):
    """The file changed since ``base`` and the change touches what the caller is about to write."""


def update(path, change, base=None):
    """Read-modify-write under the lock. ``change(doc)`` edits the tomlkit document in place (comments and order
    survive). With ``base``, refuses if the file's revision moved since the caller read it; S2's three-way merge
    builds on this. Returns the new revision."""
    path = Path(path)
    with locked(path):
        text = path.read_text(encoding='utf-8') if path.exists() else f'schema = {SCHEMA}\n'
        if base is not None and revision(text.encode('utf-8')) != base:
            raise Conflict('the configuration file changed since it was read')
        _, doc = parse(text)
        change(doc)
        return write_text(path, tomlkit.dumps(doc))


def set_nested(table, dotted, value):
    """Set ``a.b.c = value`` in a tomlkit table, as a dotted key (the form the file uses), reusing tables that exist."""
    parts = dotted.split('.')
    for index, part in enumerate(parts[:-1]):
        if part in table and hasattr(table[part], 'items'):
            table = table[part]
            continue
        rest = parts[index:]
        table.add(tomlkit.key(rest), value)
        return
    table[parts[-1]] = value


def remove_nested(table, dotted):
    parts = dotted.split('.')
    chain = [table]
    for part in parts[:-1]:
        if part not in chain[-1]:
            return
        chain.append(chain[-1][part])
    chain[-1].pop(parts[-1], None)
    for depth in range(len(parts) - 1, 0, -1):          # drop tables the removal left empty
        if not chain[depth]:
            chain[depth - 1].pop(parts[depth - 1], None)
