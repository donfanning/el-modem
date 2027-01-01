"""Every user setting El-Modem has, in one table: the key the configuration file uses, its native AT command, when a
change takes effect, where it lives (shared defaults, one modem, an account, the dashboard), and how to validate it.

This is phase S0 of plans/el-modem-setup-plan.md. The table is built on modem_settings.registry(), which the AT+CFG
command and today's settings screen already use, and adds the profile fields that registry never listed. Apply classes
are audited against where modem_dce.py actually reads each setting (see plans/el-modem-setup-s0-audit.md); the audit
test re-checks them against the source so the table cannot quietly go stale.

Apply classes:
  now        the modem reads it on every pass or when the event happens (a ring, a DTR drop, a result code)
  next_call  read when a call starts (start_online_session) or connects; a change waits for the next call
  idle       network settings: re-registration happens when the modem is idle
  restart    environment switches: read when the worker starts
  stored     kept for compatibility (it round-trips through ATSn? and &W) but nothing reads it yet
"""
from dataclasses import dataclass

import modem_settings

APPLY_CLASSES = ('now', 'next_call', 'idle', 'restart', 'stored')
SCOPES = ('defaults', 'modem', 'account', 'display')


@dataclass(frozen=True)
class Key:
    name: str
    apply: str
    scope: str
    kind: str = 'int'                   # 'int' or 'text'
    at: str = ''                        # the native AT command, or '' when there is none
    cfg: bool = True                    # reachable with AT+CFG="name",value
    secret: bool = False
    choices: tuple = ()
    minimum: int = 0
    maximum: int = 65535
    field: str = ''                     # a DCE attribute this key reads and writes directly (keys outside the registry)
    note: str = ''

    def parse(self, value):
        if self.kind == 'int':
            if isinstance(value, bool) or str(value).strip() == '':
                raise ValueError(f'{self.name}: integer required')
            value = int(str(value))
            if not self.minimum <= value <= self.maximum:
                raise ValueError(f'{self.name}: expected {self.minimum}..{self.maximum}')
        else:
            value = str(value)
            if len(value) > 512 or any(ord(c) < 32 for c in value):
                raise ValueError(f'{self.name}: invalid text')
        if self.choices and value not in self.choices:
            raise ValueError(f'{self.name}: expected one of {self.choices}')
        return value

    def check(self, value):
        """parse() plus the stricter checks a value must pass to be written (setup, the config command): a file
        that loads today keeps loading, but nothing new gets in that a modem cannot use."""
        value = self.parse(value)
        check = TEXT_CHECKS.get(self.name)
        if check and value != '':
            check(self.name, value)
        return value


# The registry's own fields: native AT command and the audited apply class (the registry says 'immediate' for all).
FIELD_AT = {'modem.echo': 'E', 'modem.quiet': 'Q', 'modem.verbose': 'V', 'modem.dtr': '&D', 'modem.carrier': '&C',
            'modem.flow_control': '&K', 'modem.error_control': '\\N', 'modem.compression': '%C',
            'modem.auto_rate': '%E', 'modem.result_mode': 'X'}
FIELD_APPLY = {'modem.error_control': 'next_call', 'modem.compression': 'next_call'}   # read in start_online_session

# Network keys: which ones belong to the shared account and which to each modem (plan 12.3: credentials per modem).
ACCOUNT_KEYS = {'sip.server', 'sip.port', 'sip.registrar', 'sip.contact_host', 'iax.server', 'iax.port',
                'iax.register', 'network.trunk'}

# S-registers the DCE reads, and when. Every other S-register is stored only (round-trips, no effect yet).
REGISTER_APPLY = {0: 'now', 2: 'now', 3: 'now', 4: 'now', 5: 'now', 7: 'next_call', 12: 'now'}
REGISTER_NOTES = {0: 'rings before auto-answer', 2: 'escape character', 3: 'carriage return character',
                  4: 'line feed character', 5: 'backspace character', 12: 'escape guard time (1/50 s)',
                  7: 'seconds a call may take to connect; 0 for no limit', 10: 'carrier loss delay: not honoured yet'}

# Profile fields the registry does not list: (key, DCE attribute, native AT, apply class, kind, choices, min, max, note)
EXTRA = (
    ('modem.result_codes', 'arq_results', '&A', 'now', 'int', (), 0, 3, 'USR CONNECT detail; 3 is the USR default'),
    ('modem.caller_id', 'cid_mode', '#CID', 'now', 'int', (), 0, 3, 'USR caller ID after the first RING'),
    ('modem.clip', 'clip_enabled', '+CLIP', 'now', 'int', (), 0, 1, 'V.250 caller identity'),
    ('modem.dsr', 'dsr_mode', '&S', 'now', 'int', (), 0, 1, ''),
    ('modem.break', 'break_control', '\\K', 'now', 'int', (), 0, 5, ''),
    ('modem.guard_tone', 'guard_tone', '&G', 'next_call', 'int', (), 0, 2, 'V.22 guard tone'),
    ('modem.xid_fallback', 'v42_xid_fallback', '+XID', 'next_call', 'int', (), 0, 1, ''),
    ('bell212.char_bits', 'bell212_char_bits', '+BDF', 'next_call', 'int', (), 9, 12, ''),
    ('bell212.parity', 'bell212_parity', '+BPAR', 'next_call', 'text', ('E', 'O', 'M', 'S'), 0, 0, ''),
    ('bell212.line_type', 'bell212_line_type', '&L', 'next_call', 'int', (), 0, 1, ''),
    ('v23.backward_channel', 'v23_backward_channel', '+V23BC', 'next_call', 'int', (), 0, 1, ''),
    ('v23.loop_role', 'v23_software_loop_role', '+V23DIR', 'next_call', 'int', (), 0, 1, ''),
)
# DCE attributes held as tuples or bools; the file stores plain values.
TUPLE_FIELDS = ('ifc', 'icf')
BOOL_FIELDS = ('clip_enabled', 'v42_xid_fallback', 'v23_backward_channel')
EXTRA_TUPLES = (
    ('modem.ifc', 'ifc', '+IFC', 'now', 'DTE/DCE flow control: two numbers, "2,2"'),
    ('modem.icf', 'icf', '+ICF', 'now', 'character framing: two numbers, "3,3"'),
)
DISPLAY = (Key('display.lamps', 'now', 'display', 'text', at='', cfg=False, choices=('classic', 'grouped'),
               note='dashboard lamp order'),)


def _dce():
    from modem_dce import AtDce
    return AtDce()


def factory_modem(backend):
    """A modem object at the factory settings one on this kind of port has, for setup and the move from the old files:
    they work without the modem, and only that knows its port. What the port turns out not to offer, it drops."""
    from modem_dce import AtDce
    if backend == 'tcp':
        return AtDce()
    return AtDce(supports_hardware_flow_control=backend != 'pty', dte_character_formats=(1, 2, 3, 4, 5, 6),
                 dte_parity_values=(0, 1, 2, 3))


def keys(dce=None):
    """name -> Key for every setting, in a stable order."""
    dce = dce or _dce()
    out = {}
    for name, spec in modem_settings.registry(dce).items():
        if name in modem_settings.FIELDS:
            key = Key(name, FIELD_APPLY.get(name, 'now'), 'defaults', 'int', at=FIELD_AT.get(name, ''),
                      minimum=spec.minimum, maximum=spec.maximum)
        elif name in modem_settings.NETWORK:
            register = modem_settings.NETWORK[name]
            key = Key(name, 'idle', 'account' if name in ACCOUNT_KEYS else 'modem', 'text', at=f'S{register}',
                      secret=spec.secret, choices=spec.choices)
        elif name in modem_settings.MS:
            if name == 'modem.modulation':
                key = Key(name, 'next_call', 'defaults', 'text', at='+MS')
            else:                                          # +MS automatic flag and rate limits are numbers
                key = Key(name, 'next_call', 'defaults', 'int', at='+MS', maximum=1 if name == 'modem.automatic'
                          else 65535)
        elif name in modem_settings.ENV:
            scope = 'modem' if name.startswith(('serial.', 'sip.bind', 'sip.media', 'instance.')) else 'defaults'
            choices = spec.choices
            if name == 'serial.backend':
                # Every backend is a valid file value; whether this machine can use it is checked at start.
                choices = modem_settings.ENV['serial.backend'][2]
            key = Key(name, 'restart', scope, spec.kind, at='', choices=choices, minimum=spec.minimum,
                      maximum=spec.maximum)
        else:                                              # an S-register
            register = int(name[1:])
            key = Key(name, REGISTER_APPLY.get(register, 'stored'), 'defaults', 'int', at=f'S{register}',
                      maximum=255, note=REGISTER_NOTES.get(register, ''))
        out[name] = key
    for name, field, at, apply, kind, choices, lo, hi, note in EXTRA:
        if not hasattr(dce, field):
            continue                        # a field this branch's DCE does not have (dynamic has no &S DSR)
        out[name] = Key(name, apply, 'defaults', kind, at=at, cfg=False, choices=choices, minimum=lo, maximum=hi,
                        field=field, note=note)
    for name, field, at, apply, note in EXTRA_TUPLES:
        out[name] = Key(name, apply, 'defaults', 'text', at=at, cfg=False, field=field, note=note)
    for key in DISPLAY:
        out[key.name] = key
    return out


def read(dce, name, table=None):
    """The running value of a setting, as the configuration file stores it."""
    key = (table or keys(dce))[name]
    if key.scope == 'display':
        raise ValueError(f'{name} is a dashboard preference, not a modem setting')
    if key.field:
        value = getattr(dce, key.field)
        if key.field in TUPLE_FIELDS:
            return ','.join(str(v) for v in value)
        if key.field in BOOL_FIELDS:
            return int(bool(value))
        return value
    return modem_settings.read(dce, name)


def apply(dce, name, value, table=None):
    """Set a setting on a running modem; returns its apply class. Validation is the table's, then the registry's."""
    key = (table or keys(dce))[name]
    if key.scope == 'display':
        raise ValueError(f'{name} is a dashboard preference, not a modem setting')
    if key.field:
        parsed = value if key.field in TUPLE_FIELDS else key.parse(value)
        command = at_command(name, parsed, table)
        if command is None:
            raise ValueError(f'{name} has no native command')
        # The Hayes parser is the authoritative validator (as modem_settings does for +MS): a value it refuses at the
        # prompt is refused here too, so the table and AT cannot disagree.
        quiet, verbose = dce.quiet, dce.verbose
        dce.quiet, dce.verbose = False, True
        try:
            response = dce._execute(command)
        finally:
            dce.quiet, dce.verbose = quiet, verbose
        if b'ERROR' in response:
            raise ValueError(f'{name}: the modem refuses {command}')
        return key.apply
    modem_settings.set_value(dce, name, value)
    return key.apply


def at_command(name, value, table=None):
    """The AT command that sets this value natively, or None when the key has no native command."""
    key = (table or keys())[name]
    if not key.at:
        return None
    if key.at.startswith('S') and key.at[1:].isdigit():
        return f'AT{key.at}={value}'
    if key.at == '+MS':
        return None                                        # +MS takes all four values at once
    if key.at.startswith('+') or key.at.startswith('#'):
        return f'AT{key.at}={value}'
    return f'AT{key.at}{value}'


def table_rows(table=None):
    """The table as plain rows, for documentation and setup's 'AT equivalent' column."""
    table = table or keys()
    return [dict(key=k.name, at=k.at or '-', cfg=k.cfg, apply=k.apply, scope=k.scope, secret=k.secret,
                 kind=k.kind, choices=list(k.choices), note=k.note) for k in table.values()]


# ---- what each fixed value means, and checks for free text ---------------------------------------------------------
# Labels are what modem_dce.py does with the value (not what another vendor's manual says); test_config_schema checks
# every labelled key's values against the key's own range so a label cannot name a value the modem refuses.

MODULATIONS = ('V92', 'V90', 'V34', 'V32B', 'V32', 'V22B', 'V22', 'V23', 'V21', 'B212', 'B103')   # = modem_dce's +MS

_OFF_ON = {'0': 'off', '1': 'on'}
VALUE_LABELS = {
    'modem.modulation': {
        'V92': 'V.92 56k calling out (falls back); answers as V.34',
        'V90': 'V.90 56k calling out (falls back); answers as V.34',
        'V34': 'V.34, up to 33600', 'V32B': 'V.32bis, up to 14400', 'V32': 'V.32, up to 9600',
        'V22B': 'V.22bis, 2400', 'V22': 'V.22, 1200', 'V23': 'V.23, 1200/75', 'V21': 'V.21, 300',
        'B212': 'Bell 212A, 1200', 'B103': 'Bell 103, 300'},
    'modem.automatic': {'0': 'only the standard chosen', '1': 'negotiate down to slower standards'},
    'modem.error_control': {'0': 'none', '1': 'El-Modem lab ARQ (El-Modem to El-Modem only)', '2': 'MNP 2-4',
                            '3': 'V.42 (LAPM) if the far end has it, else none'},
    'modem.compression': {'0': 'off', '1': 'V.42bis offered (needs error control 3)'},
    'modem.xid_fallback': {'0': 'off', '1': 'keep V.42 going when the far end ignores XID'},
    'modem.break': {'0': 'kept local (online command mode)', '1': 'sent at once, buffered data discarded',
                    '2': 'kept local (online command mode)', '3': 'sent at once, buffered data kept',
                    '4': 'kept local (online command mode)', '5': 'sent in order with the data'},
    'modem.auto_rate': {'0': 'off', '1': 'retrain when the line gets bad',
                        '2': 'retrain, and change rate down or back up'},
    'modem.result_mode': {'0': 'CONNECT only; no BUSY, no NO DIALTONE', '1': 'CONNECT with speed; no BUSY or NO DIALTONE',
                          '2': 'with speed and NO DIALTONE; no BUSY', '3': 'with speed and BUSY; no NO DIALTONE',
                          '4': 'with speed, BUSY and NO DIALTONE'},
    'modem.result_codes': {'0': 'CONNECT 26400', '1': 'CONNECT 26400/ARQ', '2': 'CONNECT 26400/ARQ/V34',
                           '3': 'CONNECT 26400/ARQ/V34/LAPM'},
    'modem.caller_id': {'0': 'off', '1': 'formatted', '2': 'unformatted', '3': 'formatted, without the name'},
    'modem.clip': _OFF_ON,
    'modem.echo': {'0': 'commands not echoed', '1': 'commands echoed'},
    'modem.quiet': {'0': 'result codes shown', '1': 'result codes not shown'},
    'modem.verbose': {'0': 'numbers (0 OK, 1 CONNECT...)', '1': 'words (OK, CONNECT...)'},
    'modem.dtr': {'0': 'ignore DTR', '1': 'DTR drop: command mode, call stays up', '2': 'DTR drop: hang up',
                  '3': 'DTR drop: hang up and reset'},
    'modem.carrier': {'0': 'DCD always on', '1': 'DCD on while there is a carrier'},
    'modem.dsr': {'0': 'DSR always on', '1': 'DSR on only during a call'},
    'modem.flow_control': {'0': 'none', '1': 'RTS/CTS', '2': 'XON/XOFF', '3': 'RTS/CTS', '4': 'XON/XOFF',
                           '5': 'XON/XOFF (transparent)', '6': 'XON/XOFF (transparent)'},
    'modem.guard_tone': {'0': 'none', '1': '550 Hz', '2': '1800 Hz'},
    'bell212.parity': {'E': 'even', 'O': 'odd', 'M': 'mark', 'S': 'space'},
    'bell212.line_type': {'0': 'dial-up', '1': 'leased line'},
    'v23.backward_channel': _OFF_ON,
    'v23.loop_role': {'0': 'caller', '1': 'answerer'},
    'network.trunk': {'0': 'SIP', '1': 'IAX2'},
    'iax.register': {'0': 'no', '1': 'yes'},
    'recording.enabled': _OFF_ON,
    'dsp.input_power_guard': {'off': 'off', 'fade': 'fade'},
    'serial.backend': {'tcp': 'TCP port (terminal program connects to it)',
                       'rfc2217': 'network serial port with its signals (RFC 2217)',
                       'pipe': 'El-Modem COM port (El-Modem driver)',
                       'com': 'another serial port (not an El-Modem port)',
                       'driver': 'El-Modem tty (Linux driver)', 'pty': 'pseudo-terminal',
                       'device': 'a serial device (/dev/tty...)'},
    'serial.tcp_host': {'127.0.0.1': 'this computer only',
                        '0.0.0.0': 'any network: whoever reaches it can use your line'},
    'display.lamps': {'classic': 'classic order', 'grouped': 'grouped by function'},
}
# Line rates by standard, fastest first: V.90/V.92 downstream steps of 8000/6 from 28000, V.34 steps of 2400.
PCM_RATES = tuple(str(round(28000 + k * 8000 / 6)) for k in range(21, -1, -1))
V34_RATES = tuple(str(r) for r in range(33600, 2399, -2400))
STANDARD_RATES = {'V92': PCM_RATES + V34_RATES, 'V90': PCM_RATES + V34_RATES, 'V34': V34_RATES,
                  'V32B': ('14400', '12000', '9600', '7200', '4800'), 'V32': ('9600', '4800'),
                  'V22B': ('2400', '1200'), 'V22': ('1200',), 'B212': ('1200',), 'V23': ('1200',),
                  'V21': ('300',), 'B103': ('300',)}
ALL_RATES = tuple(sorted({r for rates in STANDARD_RATES.values() for r in rates}, key=int, reverse=True))
PICK_VALUES = {'modem.modulation': MODULATIONS, 'modem.max_rate': ALL_RATES, 'modem.min_rate': ALL_RATES}
PICK_RANGE = 16          # an integer key with at most this many values is picked from a list, not typed


def pick_list(key):
    """[(value, meaning)] when the key takes one of a few fixed values; None for free text and wide numbers."""
    labels = VALUE_LABELS.get(key.name, {})
    if key.choices or key.name in PICK_VALUES:
        values = list(key.choices or PICK_VALUES[key.name])
    elif key.kind == 'int' and not key.secret and key.maximum - key.minimum < PICK_RANGE:
        values = [str(v) for v in range(key.minimum, key.maximum + 1)]
    else:
        return None
    return [(v, labels.get(v, _OFF_ON.get(v, '') if values == ['0', '1'] else '')) for v in values]


def _host(name, value):
    import ipaddress
    import re
    text = value[1:-1] if value.startswith('[') and value.endswith(']') else value
    try:
        ipaddress.ip_address(text)
        return
    except ValueError:
        pass
    if len(value) > 253 or not re.fullmatch(r'(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.(?!-)[A-Za-z0-9-]{1,63}(?<!-))*\.?',
                                            value):
        raise ValueError(f'{name}: not a host name or address')


def _host_port(name, value):
    """host, host:port or sip:host[:port] (a registrar)."""
    text = value[4:] if value.lower().startswith('sip:') else value
    host, port = text, None
    if text.startswith('['):
        host, _, rest = text.partition(']')
        host += ']'
        port = rest[1:] if rest.startswith(':') else (None if not rest else '')
    elif text.count(':') == 1:
        host, port = text.split(':')
    _host(name, host)
    if port is not None:
        _port(name, port)


def _port(name, value):
    if not str(value).isdigit() or not 1 <= int(value) <= 65535:
        raise ValueError(f'{name}: expected a port number 1..65535')


def _ipv4(name, value):
    import socket
    try:
        socket.inet_aton(value)
    except OSError:
        raise ValueError(f'{name}: expected an IPv4 address like 127.0.0.1') from None
    if value.count('.') != 3:
        raise ValueError(f'{name}: expected an IPv4 address like 127.0.0.1')


def _user(name, value):
    import re
    if not re.fullmatch(r"[A-Za-z0-9._~!$&'()*+,;=?/-]{1,64}", value):
        raise ValueError(f'{name}: letters, digits and . _ - + only (no spaces), at most 64')


def _number(name, value):
    import re
    if not re.fullmatch(r'\+?[0-9*#]{1,32}', value):
        raise ValueError(f'{name}: digits only (a leading + and * # allowed)')


def _pair(name, value):
    import re
    if not re.fullmatch(r'[0-9],[0-9]', value):
        raise ValueError(f'{name}: two numbers, like "2,2"')


def _modulation(name, value):
    if value not in MODULATIONS:
        raise ValueError(f'{name}: expected one of {", ".join(MODULATIONS)}')


def _name(name, value):
    if len(value) > 80:
        raise ValueError(f'{name}: at most 80 characters')


TEXT_CHECKS = {
    'sip.server': _host, 'iax.server': _host, 'sip.contact_host': _host, 'sip.registrar': _host_port,
    'sip.port': _port, 'iax.port': _port, 'sip.user': _user, 'iax.user': _user,
    'sip.caller_number': _number, 'iax.caller_number': _number,
    'sip.bind_host': _ipv4, 'sip.media_host': _ipv4, 'modem.ifc': _pair, 'modem.modulation': _modulation, 'modem.icf': _pair, 'instance.name': _name,
}
