"""el-modem setup: the settings editor (phase S4a of plans/el-modem-setup-plan.md).

Configuration lives in el-modem.toml; this screen edits it with the same writer as `el-modem config` and AT&W, so a
running modem takes a change up by its apply class (S2c) and the dashboard shows RESTART or UNSAVED. Settings are
grouped by what a person wants to do, each row with its plain label, value, AT equivalent and when it applies. The
scope cycles between All modems (the shared defaults) and one modem; a modem's own overrides are amber.

The page is drawn on the dashboard's cell grid (render_editor is a pure function of EditorState), so it looks the
same and is checked at 80x25 and 120x34 without a terminal.
"""
import sys
from dataclasses import dataclass, field
from datetime import datetime

import config_file
import config_schema
import modem_serial
from modem_dashboard import (AMBER, DIM, LIT, RED, TEXT, Grid, ascii_mode, cell_len, clip, frame_rows, glyphs,
                             keybar, status_line, title)

# Groups in the order a person looks for them. Engineering takes everything not placed elsewhere.
GROUPS = (
    ('Phone line', ('network.trunk', 'sip.server', 'sip.port', 'sip.registrar', 'sip.contact_host', 'sip.user',
                    'sip.password', 'sip.caller_number', 'iax.server', 'iax.port', 'iax.register', 'iax.user',
                    'iax.password', 'iax.caller_number')),
    ('Dialing', ('s6', 's7', 's8', 's10', 's11', 'modem.result_mode')),
    ('Answering', ('s0', 'modem.caller_id', 'modem.clip')),
    ('Speed & standards', ('modem.modulation', 'modem.automatic', 'modem.min_rate', 'modem.max_rate',
                           'modem.auto_rate')),
    ('Error control', ('modem.error_control', 'modem.compression', 'modem.xid_fallback', 'modem.break',
                       'v42.cerror_recovery')),
    ('Serial port', ('instance.name', 'serial.backend', 'serial.device', 'serial.tcp_port', 'serial.tcp_host', 'serial.baud',
                     'modem.dtr', 'modem.carrier', 'modem.dsr', 'modem.flow_control', 'modem.ifc', 'modem.icf')),
    ('Responses', ('modem.result_codes', 'modem.verbose', 'modem.quiet', 'modem.echo')),
    ('Speaker & recording', ('recording.enabled', 'recording.seconds')),
    ('Display', ('display.lamps',)),
    ('Engineering', None),
)

LABELS = {
    'network.trunk': 'Line type (0 SIP, 1 IAX2)', 'sip.server': 'SIP server', 'sip.port': 'SIP server port',
    'sip.registrar': 'Registrar', 'sip.contact_host': 'Contact host', 'sip.user': 'Extension',
    'sip.password': 'Password', 'sip.caller_number': 'Caller ID number', 'iax.server': 'IAX2 server',
    'iax.port': 'IAX2 port', 'iax.register': 'Register (IAX2)', 'iax.user': 'IAX2 user',
    'iax.password': 'IAX2 password', 'iax.caller_number': 'IAX2 caller ID',
    's6': 'Wait for dial tone (s)', 's7': 'Wait for carrier (s)', 's8': 'Comma pause (s)',
    's10': 'Carrier loss delay (1/10 s)', 's11': 'Tone dialing speed (ms)', 'modem.result_mode': 'Result set (X)',
    's0': 'Rings before answer (0 = off)', 'modem.caller_id': 'Caller ID (#CID)', 'modem.clip': 'Caller ID (+CLIP)',
    'modem.modulation': 'Standard (+MS)', 'modem.automatic': 'Automode', 'modem.min_rate': 'Lowest rate',
    'modem.max_rate': 'Highest rate', 'modem.auto_rate': 'Rate renegotiation (%E)',
    'modem.error_control': 'Error control (\\N)', 'modem.compression': 'Compression (%C)',
    'modem.xid_fallback': 'XID fallback', 'modem.break': 'Break handling (\\K)',
    'v42.cerror_recovery': 'V.42 C-error recovery', 'instance.name': 'Modem name', 'serial.backend': 'Port type',
    'serial.device': 'COM port or device', 'serial.tcp_port': 'TCP port', 'serial.tcp_host': 'TCP address (0.0.0.0 opens it to the network)', 'serial.baud': 'Port speed (bps)',
    'modem.dtr': 'DTR drop (&D)', 'modem.carrier': 'DCD follows carrier (&C)', 'modem.dsr': 'DSR (&S)',
    'modem.flow_control': 'Flow control (&K)', 'modem.ifc': 'Flow control (+IFC)',
    'modem.icf': 'Character framing (+ICF)', 'modem.result_codes': 'CONNECT detail (&A)',
    'modem.verbose': 'Words, not numbers (V)', 'modem.quiet': 'Quiet (Q)', 'modem.echo': 'Echo commands (E)',
    'recording.enabled': 'Record calls', 'recording.seconds': 'Record at most (s)',
    'display.lamps': 'Lamp order (classic or grouped)',
}

SOURCE_COLOUR = {'modem': AMBER, 'account': TEXT, 'defaults': TEXT, 'factory': DIM, 'display': TEXT}


def label(name):
    if name in LABELS:
        return LABELS[name]
    if name.startswith('s') and name[1:].isdigit():
        return f'S{name[1:]}'
    return name.split('.', 1)[-1].replace('_', ' ').capitalize()


def groups(table):
    placed = set()
    out = []
    for title_text, names in GROUPS:
        if names is None:
            rest = tuple(n for n in table if n not in placed)
            out.append((title_text, rest))
        else:
            present = tuple(n for n in names if n in table)
            placed.update(present)
            out.append((title_text, present))
    return out


_FACTORY = {}


def factory_value(name, table, backend):
    """What a modem on this kind of port uses when nothing sets this key (shown dim)."""
    if (name, backend) not in _FACTORY:
        key = table[name]
        if key.scope == 'display':
            value = key.choices[0] if key.choices else ''
        elif name in config_schema.modem_settings.ENV:
            value = config_schema.modem_settings.ENV[name][1]
        else:
            value = config_schema.read(config_schema.factory_modem(backend), name, table)
        _FACTORY[name, backend] = value
    return _FACTORY[name, backend]


def backend_options(backends):
    labels = dict(config_schema.VALUE_LABELS['serial.backend'])
    if not modem_serial.driver_available():
        labels['driver'] += ', not available here: ' + modem_serial.driver_problem()[0]
    return [(b, labels.get(b, '')) for b in backends]


def device_options(config, modem_id, backend, current='', **probe):
    """(options, why-empty) for a modem's port: what this machine has, minus what other modems use."""
    import modem_ports
    others = [m for m in config.modems if m.id != modem_id and not m.removed]
    used = set()
    for m in others:
        values = m.profiles.get(0, config_file.Profile()).values
        if values.get('serial.backend') == backend and values.get('serial.device'):
            device = str(values['serial.device'])
            used.add(modem_ports._norm(device) if backend == 'pipe' else device.casefold())
    options = modem_ports.port_choices(backend, used=used, current=current, **probe)
    empty = {'pipe': 'No free El-Modem port. Esc, then add one with: el-modem setup add',
             'com': 'No other serial port found on this machine.',
             'device': 'No serial device found (/dev/ttyUSB*, ttyACM*, ttyS*).'}.get(backend, '')
    return options, empty


def edit_options(config, scope, name, table, **probe):
    """(options, why-empty) for the editor's dialog: None means the table's own list (or typing)."""
    if name == 'serial.backend':
        from modem_tui import serial_backend_choices
        return backend_options(serial_backend_choices()), ''
    if name == 'serial.device' and scope:
        modem = next((m for m in config.modems if m.id == scope), None)
        values = modem.profiles.get(0, config_file.Profile()).values if modem else {}
        backend = str(values.get('serial.backend') or '')
        if backend in ('pipe', 'com', 'device'):
            return device_options(config, scope, backend, str(values.get('serial.device') or ''), **probe)
    return None, ''


@dataclass
class Row:
    name: str
    label: str
    value: str
    source: str              # modem, account, defaults, factory, display
    at: str
    applies: str
    editable: bool = True
    why: str = ''            # when not editable here: which scope to pick


def rows_for(config, table, scope, names):
    """One group's rows. ``scope`` None is All modems (the shared defaults); otherwise a modem id (profile 0)."""
    modem = next((m for m in config.modems if m.id == scope), None) if scope else None
    profile = modem.profiles.get(0, config_file.Profile()) if modem else None
    account = config.accounts.get(profile.account, {}) if profile else {}
    backends = [config_file.modem_spec_values(m).get('serial', 'driver') for m in ([modem] if modem else config.modems)]
    backend = next((b for b in backends if b not in ('tcp', 'pty')), 'tcp' if backends else 'driver')
    out = []
    for name in names:
        key = table[name]
        at = key.at or '-'
        applies = {'now': 'now', 'next_call': 'next call', 'idle': 'when idle', 'restart': 'restart',
                   'stored': 'not used yet'}[key.apply]
        editable, why = True, ''
        if key.scope == 'display':
            value, source = config.display.get(name.split('.', 1)[1], factory_value(name, table, backend)), 'display'
            applies = 'now'
        elif scope is None:
            if key.scope in ('modem', 'account'):
                value, source, editable = '', 'factory', False
                why = 'per modem: pick the modem (S)' if key.scope == 'modem' else 'the modem\'s account: pick the modem'
            elif name in config.defaults:
                value, source = config.defaults[name], 'defaults'
            else:
                value, source = factory_value(name, table, backend), 'factory'
        else:
            if key.scope == 'account':
                if not profile.account:
                    value, source = factory_value(name, table, backend), 'factory'
                    editable, why = False, 'no account yet: set the SIP server in setup\'s first run'
                elif name in account:
                    value, source = account[name], 'account'
                else:
                    value, source = factory_value(name, table, backend), 'factory'
            elif name in profile.values:
                value, source = profile.values[name], 'modem'
            elif name in config.defaults:
                value, source = config.defaults[name], 'defaults'
            else:
                value, source = factory_value(name, table, backend), 'factory'
        if key.secret:
            text = 'set' if value else 'not set'
        else:
            text = '' if value is None else str(value)
        out.append(Row(name, label(name), text, source, at, applies, editable, why))
    return out


@dataclass
class EditorState:
    config: object
    table: dict
    scope: str | None = None             # None = All modems
    group: int = 0
    row: int = 0
    message: str = ''
    message_colour: str = TEXT
    groups: list = field(default_factory=list)

    def __post_init__(self):
        self.groups = groups(self.table)

    def scopes(self):
        return [None] + [m.id for m in self.config.modems if not m.removed]

    def scope_name(self, scope=None):
        scope = self.scope if scope is None else scope
        if scope is None:
            return 'All modems'
        modem = next((m for m in self.config.modems if m.id == scope), None)
        name = modem.profiles.get(0, config_file.Profile()).values.get('instance.name', '') if modem else ''
        return f'{scope} {name}'.strip()

    def rows(self):
        return rows_for(self.config, self.table, self.scope, self.groups[self.group][1])

    def current(self):
        rows = self.rows()
        return rows[min(self.row, len(rows) - 1)] if rows else None

    def cycle_scope(self, step=1):
        options = self.scopes()
        self.scope = options[(options.index(self.scope) + step) % len(options)] if self.scope in options else None
        self.row = 0

    def move_group(self, step):
        self.group = (self.group + step) % len(self.groups)
        self.row = 0

    def move_row(self, step):
        n = len(self.rows())
        if n:
            self.row = max(0, min(n - 1, self.row + step))


SETUP_KEYS = ('Help', 'Test', '', '', '', '', 'Remove', 'Scope', 'PBX', 'Back')


def render_editor(state, w, h, now=None):
    """The editor page: title, a double frame with the group tabs, the rows of one group, the selected row's
    detail, a status line and the key bar."""
    g, gl = Grid(w, h), glyphs()
    title(g, f'SETUP   {state.scope_name()}', now or datetime.now())
    frame_rows(g, 1, h - 3, dividers=(3, h - 6))
    # group tabs on row 2: the current one bright, as many as fit around it
    x = 2
    names = [t for t, _ in state.groups]
    start = max(0, min(state.group - 2, len(names) - 1))
    if start:
        x = g.put(2, x, '< ' if ascii_mode() else '◄ ', DIM)
    for i in range(start, len(names)):
        text = names[i]
        if x + len(text) + 2 > w - 4:
            g.put(2, w - 4, '>' if ascii_mode() else '►', DIM)
            break
        x = g.put(2, x, text, AMBER if i == state.group else DIM) + 3
    # column layout
    wide = w >= 110
    c_label, c_value = 2, (36 if wide else 31)
    c_at = w - (32 if wide else 24)
    c_applies = w - (16 if wide else 13)
    g.put(4, c_label, 'SETTING', DIM)
    g.put(4, c_value, 'VALUE', DIM)
    g.put(4, c_at, 'AT', DIM)
    g.put(4, c_applies, 'APPLIES', DIM)
    rows = state.rows()
    top, bottom = 5, h - 7
    visible = bottom - top + 1
    first = max(0, min(state.row - visible + 1, len(rows) - visible)) if len(rows) > visible else 0
    for i, row in enumerate(rows[first:first + visible]):
        r = top + i
        index = first + i
        colour = TEXT if row.editable else DIM
        g.put(r, c_label, row.label, colour, limit=c_value - 2)
        if row.editable:
            g.put(r, c_value, clip(row.value, c_at - c_value - 2), SOURCE_COLOUR.get(row.source, TEXT),
                  limit=c_at - 2)
        else:
            # A reason that does not fit shows its gist (the part before the colon); Enter shows all of it.
            why = row.why if cell_len(row.why) <= c_at - c_value - 2 else row.why.split(':', 1)[0]
            g.put(r, c_value, clip(why, c_at - c_value - 2), DIM, limit=c_at - 2)
        g.put(r, c_at, row.at, DIM, limit=c_applies - 2)
        g.put(r, c_applies, row.applies, DIM, limit=w - 2)
        if index == state.row:
            g.select(r, gl.get('dark', ''))
    if first:
        g.put(top, w - 2, '^' if ascii_mode() else '▲', DIM)
    if first + visible < len(rows):
        g.put(bottom, w - 2, 'v' if ascii_mode() else '▼', DIM)
    # detail of the selected row
    row = state.current()
    if row:
        where = {'modem': 'set for this modem (U removes it)', 'account': 'from the modem\'s account',
                 'defaults': 'from All modems', 'factory': 'built-in value', 'display': 'dashboard preference'}
        g.put(h - 5, 2, f'{row.name}', AMBER, limit=w - 2)
        g.put(h - 5, 2 + len(row.name) + 3, where.get(row.source, ''), DIM, limit=w - 2)
        g.put(h - 4, 2, state.message or 'Enter edits   U inherits again   Left/Right group   S scope',
              state.message_colour if state.message else DIM, limit=w - 2)
    status_line(g, [(1, [('scope ', DIM), (state.scope_name(), TEXT)]),
                    (max(30, w // 2), [('amber ', DIM), ('= this modem\'s own value', AMBER)])], gl)
    keybar(g, {1, 2, 8, 9, 10} | ({7} if state.scope else set()), SETUP_KEYS)
    return g.text()


# ---- Textual -------------------------------------------------------------------------------------------------------

def _deliver(app, function, *args):
    """Hand a test-call update from its thread to the screen; dropped when the screen or the app has gone (the
    person left setup while the call was still running)."""
    try:
        app.call_from_thread(function, *args)
    except Exception:                                  # noqa: BLE001 -- NoActiveAppError, a closed loop
        pass


def _textual():
    from textual.app import App
    from textual.binding import Binding
    from textual.containers import Vertical
    from textual.screen import ModalScreen, Screen
    from textual.widgets import Input, OptionList, Static
    return App, Binding, Vertical, ModalScreen, Screen, Input, OptionList, Static


App, Binding, Vertical, ModalScreen, Screen, Input, OptionList, Static = _textual()


def pick_label(value, meaning, width=60):
    return clip(f'{value:<6} {meaning}' if meaning else str(value), width)


class EditDialog(ModalScreen):
    """One value. A setting with a few fixed values (or a port this machine has) is picked from a list, so nothing
    else can be entered; anything else is typed (a password is masked and never shown) and checked by the table
    before the writer sees it. ``options``: [(value, meaning)] overriding the table's own list (ports, rates)."""
    BINDINGS = [Binding('escape', 'cancel', 'Cancel')]
    DEFAULT_CSS = '''
    EditDialog { align: center middle; background: #000000 75%; }
    #edit-window { width: 70; height: auto; padding: 1 2; border: ascii #f3c969; background: #101810; }
    #edit-title { height: 1; color: #f3c969; }
    #edit-help { height: auto; color: #6f8262; }
    #edit-value { height: 3; }
    #edit-list, #edit-list:focus { height: auto; max-height: 14; background: #101810; border: none; }
    #edit-error { height: 1; color: #f08070; }
    '''

    def __init__(self, row, key, callback, options=None, empty=''):
        super().__init__()
        self.row, self.key, self.callback = row, key, callback
        self.options = options if options is not None else config_schema.pick_list(key)
        if self.options is not None and self.row.value and all(v != self.row.value for v, _ in self.options):
            self.options = [(self.row.value, 'the current value')] + list(self.options)
        self.empty = empty                              # shown when a list has nothing to pick

    def compose(self):
        with Vertical(id='edit-window'):
            yield Static(f'{self.row.label}', id='edit-title')
            hints = [f'AT {self.row.at}' if self.row.at != '-' else 'no AT command', f'applies {self.row.applies}']
            if self.options is None and self.key.kind == 'int':
                hints.append(f'{self.key.minimum}..{self.key.maximum}')
            if self.key.secret:
                hints.append('kept in the secret store, never in the file')
            if self.options is not None:
                hints.append('Enter picks, Esc cancels')
            yield Static('   '.join(hints), id='edit-help')
            if self.options is None:
                yield Input(value='' if self.key.secret else self.row.value, password=self.key.secret,
                            id='edit-value')
            elif self.options:
                yield OptionList(*[pick_label(v, m) for v, m in self.options], id='edit-list')
            else:
                yield Static(self.empty or 'nothing to pick from', id='edit-help')
            yield Static('', id='edit-error')

    def on_mount(self):
        if self.options:
            pick = self.query_one('#edit-list', OptionList)
            values = [v for v, _ in self.options]
            pick.highlighted = values.index(self.row.value) if self.row.value in values else 0
            pick.focus()

    def on_option_list_option_selected(self, event):
        self.submit(self.options[event.option_index][0])

    def on_input_submitted(self, event):
        self.submit(event.value)

    def submit(self, value):
        try:
            if not self.key.secret:
                self.key.check(value)
        except ValueError as exc:
            self.query_one('#edit-error', Static).update(str(exc))
            return
        self.dismiss()
        self.callback(value)

    def action_cancel(self):
        self.dismiss()


class SetupScreen(Screen):
    BINDINGS = [Binding('escape,f10', 'close', 'Back'), Binding('up,k', 'row(-1)', show=False),
                Binding('down,j', 'row(1)', show=False), Binding('pageup', 'row(-10)', show=False),
                Binding('pagedown', 'row(10)', show=False), Binding('left', 'group(-1)', show=False),
                Binding('right,tab', 'group(1)', show=False), Binding('f8,s', 'scope', 'Scope'),
                Binding('enter', 'edit', 'Edit'), Binding('u,delete', 'unset', 'Inherit'),
                Binding('f9,p', 'pbx', 'PBX'), Binding('f7,r', 'remove', 'Remove'), Binding('f2,t', 'test', 'Test'),
                Binding('f1,question_mark', 'help', 'Help')]
    DEFAULT_CSS = 'SetupScreen { background: #080d08; } #setup-view { width: 1fr; height: 1fr; }'

    def __init__(self, toml, scope=None, pbx=None, remove=None):
        super().__init__()
        self.toml = toml
        self.pbx = pbx                                  # opens PBX provisioning for a modem (dashboard only)
        self.remove_modem = remove                      # removes a modem, asking first (dashboard only); not
                                                        # self.remove, which is Textual's own Widget.remove()
        self.table = config_schema.keys()
        self.state = EditorState(self._load(), self.table, scope)

    def _load(self):
        if not self.toml.exists():
            config_file.update(self.toml, lambda doc: None)
        return config_file.load(self.toml, self.table)

    def compose(self):
        yield Static(id='setup-view')

    def on_mount(self):
        self.redraw()

    def on_resize(self, event):
        self.redraw()

    def redraw(self):
        size = self.app.size
        self.query_one('#setup-view', Static).update(render_editor(self.state, max(60, size.width),
                                                                   max(20, size.height)))

    def say(self, text, colour=TEXT):
        self.state.message, self.state.message_colour = text, colour
        self.redraw()

    def reload(self):
        self.state.config = self._load()

    def action_row(self, step):
        self.state.move_row(step)
        self.state.message = ''
        self.redraw()

    def action_group(self, step):
        self.state.move_group(step)
        self.state.message = ''
        self.redraw()

    def action_scope(self):
        self.reload()
        self.state.cycle_scope()
        self.state.message = ''
        self.redraw()

    def _where(self, row):
        key = self.table[row.name]
        if key.scope == 'display':
            return 'display', None, 0
        if self.state.scope is None:
            return 'defaults', None, 0
        if key.scope == 'account':
            modem = next(m for m in self.state.config.modems if m.id == self.state.scope)
            return 'account', modem.profiles[0].account, 0
        return 'modem', self.state.scope, 0

    def _write(self, row, value):
        from config_cli import write_setting
        where, name, profile = self._where(row)
        try:
            applies = write_setting(self.toml, self.table, self.table[row.name], where, name, profile, value)
        except (ValueError, config_file.Conflict, TimeoutError) as exc:
            self.say(str(exc), RED)
            return
        self.reload()
        shared = ''
        if where == 'account':
            users = [m.id for m in self.state.config.modems if m.profiles.get(0) and m.profiles[0].account == name]
            if len(users) > 1:
                shared = f'  (account {name}: also {", ".join(u for u in users if u != self.state.scope)})'
        self.say(f'{row.label}: {"inherited again" if value is None else "saved"}, applies {applies}{shared}', LIT)

    def action_edit(self):
        row = self.state.current()
        if row is None:
            return
        if not row.editable:
            self.say(row.why, AMBER)
            return
        options, empty = edit_options(self.state.config, self.state.scope, row.name, self.table)
        self.app.push_screen(EditDialog(row, self.table[row.name], lambda value: self._write(row, value),
                                        options=options, empty=empty))

    def action_unset(self):
        row = self.state.current()
        if row is None or not row.editable:
            return
        if row.source not in ('modem', 'defaults', 'account', 'display'):
            self.say('nothing set here to remove', DIM)
            return
        self._write(row, None)

    def action_pbx(self):
        if self.pbx is None or self.state.scope is None:
            self.say('PBX provisioning: open setup from the dashboard (F8) with a modem selected', AMBER)
            return
        self.pbx(self.state.scope)

    def action_test(self):
        """F2: the test call (two temporary modems, local SIP and RTP, payload both ways); progress on the message
        line."""
        if getattr(self, '_testing', False):
            return
        self._testing = True
        self.say('test call: starting two temporary modems...', AMBER)

        app = self.app

        def progress(line):
            _deliver(app, self.say, f'test call: {line}',
                     RED if 'FAILED' in line else LIT if 'passed' in line else AMBER)

        def work():
            import modem_loopback
            try:
                modem_loopback.run(progress=progress)
            finally:
                self._testing = False
        self.app.run_worker(work, thread=True, exclusive=True, group='test-call')

    def action_remove(self):
        if self.remove_modem is None or self.state.scope is None:
            self.say('pick a modem (S), from the dashboard, to remove it', AMBER)
            return
        ident = self.state.scope

        def done():
            self.reload()
            self.state.scope = None
            self.say(f'{ident} removed; its settings and call history are kept', LIT)
        self.remove_modem(ident, done)

    def action_help(self):
        self.say('Left/Right group  Up/Down setting  Enter edit  U inherit  S scope  P PBX  Esc back', DIM)

    def action_close(self):
        if isinstance(self.app, SetupApp):
            self.app.exit()
        else:
            self.app.pop_screen()


class SetupApp(App):
    """`el-modem setup` on its own (no dashboard)."""
    CSS = 'Screen { background: #080d08; color: #c4d7b2; }'

    def __init__(self, toml, scope=None):
        super().__init__()
        self.toml, self.scope = toml, scope

    def on_mount(self):
        """With no modem yet, add one (ports chosen as the dashboard chooses them) and run the first run on it."""
        self.push_screen(SetupScreen(self.toml, self.scope))
        config = config_file.load(self.toml) if self.toml.exists() else None
        modems = [m.id for m in config.modems if not m.removed] if config else []
        if not modems:
            from modem_supervisor import Supervisor
            spec = Supervisor(self.toml).add()
            modems = [spec.id]
            config = config_file.load(self.toml)
        target = self.scope or modems[0]
        if needs_first_run(config, target):
            self.push_screen(WizardScreen(self.toml, target, on_done=self._after_wizard))

    def _after_wizard(self, ident, saved):
        if saved and isinstance(self.screen, SetupScreen):
            self.screen.reload()
            self.screen.state.scope = ident
            self.screen.say(f'{ident} set up; switch it on in the dashboard (el-modem --tui)', LIT)


def manage(argv):
    """el-modem setup add [--like modem-1] | remove MODEM [--port]: no terminal needed."""
    import argparse
    from pathlib import Path
    from modem_supervisor import Supervisor
    p = argparse.ArgumentParser(prog='el-modem setup')
    p.add_argument('--config')
    # --config before or after the action: `setup --config F add` and `setup add --config F` both work.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--config', default=argparse.SUPPRESS)
    sub = p.add_subparsers(dest='action', required=True)
    q = sub.add_parser('add', parents=[common], help='add a modem (on Windows with its own COM port, created if needed)')
    q.add_argument('--like', help='set it up like this modem (next extension, its own password to set)')
    q = sub.add_parser('remove', parents=[common], help='remove a modem; its settings and history are kept')
    q.add_argument('modem')
    q.add_argument('--port', action='store_true', help='also remove its driver COM port (Windows prompt)')
    a = p.parse_args(argv)
    toml = Path(a.config).expanduser() if a.config else config_file.default_path()
    if toml.suffix != '.toml':
        toml = toml.with_name('el-modem.toml')
    import modem_ports
    try:
        supervisor = Supervisor(toml)
        if a.action == 'add':
            like = a.like or next((s.id for s in supervisor.specs), None)
            source = next((s for s in supervisor.specs if s.id == like), None)
            if a.like and source is None:
                raise ValueError(f'no modem {a.like}')
            if sys.platform == 'win32' and (source is None or source.serial == 'pipe'):
                spec, notes = modem_ports.add_modem(supervisor, like=like)
            elif source is not None and source.serial in ('com', 'device'):
                # A serial port serves one modem: the new one gets the next free port of the same kind.
                used = {s.serial_device.casefold() for s in supervisor.specs if s.serial == source.serial}
                free = modem_ports.port_choices(source.serial, used=used) or []
                if not free:
                    raise ValueError(f'no free serial port for a modem like {like} ({source.serial_device} is '
                                     f'{like}\'s); add one on a TCP or El-Modem port in setup instead')
                spec, notes = supervisor.add_like(like, device=free[0][0])
                notes = list(notes) + [f'port {free[0][0]}']
            elif like:
                spec, notes = supervisor.add_like(like)
            else:
                spec, notes = supervisor.add(), []
            print(f'{spec.id} added' + (': ' + ', '.join(notes) if notes else ''), flush=True)
            return 0
        if a.modem not in {s.id for s in supervisor.specs}:
            print(f'no modem {a.modem}', file=sys.stderr)
            return 2
        reboot = modem_ports.remove_port_of(supervisor, a.modem) if a.port else False
        supervisor.remove(a.modem)
        print(f'{a.modem} removed; its settings and call history are kept'
              + ('; its COM port was removed' if a.port else '')
              + ('; Windows asks for a restart' if reboot else ''), flush=True)
        return 0
    except (modem_ports.PortError, ValueError, OSError, TimeoutError) as exc:
        print(f'el-modem setup: {exc}', file=sys.stderr)
        return 1


def main(argv=None):
    import argparse
    from pathlib import Path
    argv = list(sys.argv[1:] if argv is None else argv)
    first = next((x for i, x in enumerate(argv) if not x.startswith('-') and (i == 0 or argv[i - 1] != '--config')), None)
    if first in ('add', 'remove'):
        return manage(argv)
    p = argparse.ArgumentParser(prog='el-modem setup', description='Edit el-modem.toml.')
    p.add_argument('--config', help='the configuration file (default: ~/.config/el-modem/el-modem.toml)')
    p.add_argument('--modem', help='open on this modem instead of All modems')
    p.add_argument('--test', action='store_true', help='run the test call only, print each step, exit 0 if it passed')
    p.add_argument('--keep', action='store_true', help='with --test: keep the temporary modems\' folder')
    p.add_argument('--standard', default='V22B', choices=('V22B', 'V32B', 'V34'),
                   help='with --test: the standard the two modems train (default V22B)')
    a = p.parse_args(argv)
    if a.test:
        import modem_loopback
        result = modem_loopback.run(progress=lambda line: print(line, flush=True), keep=a.keep,
                                    standard=a.standard)
        if a.keep:
            print(f'kept {result["folder"]}', flush=True)
        if not result['ok']:
            for ident, log in (result.get('logs') or {}).items():
                print(f'--- {ident} worker log (end)\n{log}', flush=True)
        return 0 if result['ok'] else 1
    toml = Path(a.config).expanduser() if a.config else config_file.default_path()
    if toml.suffix != '.toml':
        toml = toml.with_name('el-modem.toml')
    SetupApp(toml, a.modem).run()
    return 0


# ---- first run (S4b) -----------------------------------------------------------------------------------------------

WIZARD_STEPS = ('Line', 'Account', 'Port', 'Modem', 'Test', 'Save')
TEST_STEP = WIZARD_STEPS.index('Test')
LINE_CHOICES = ('SIP', 'IAX2')
# The wizard offers the error control a real line can use; \N1 (El-Modem's lab ARQ) is in the full editor only.
WIZARD_ERROR_CONTROL = ('3', '2', '0')
BAUDS = ('115200', '57600', '38400', '19200', '9600', '4800', '2400', '1200', '300', '230400', '460800', '921600')


def needs_first_run(config, modem_id):
    """A modem nobody has set up yet: no account and nothing in its block but its own port and name."""
    modem = next((m for m in config.modems if m.id == modem_id and not m.removed), None)
    if modem is None:
        return False
    profile = modem.profiles.get(0, config_file.Profile())
    return not profile.account and not [k for k in profile.values if k not in config_file.SPEC_KEYS]


@dataclass
class WizardField:
    name: str
    label: str
    help: str = ''
    choices: tuple = ()
    secret: bool = False
    required: bool = False


class WizardState:
    """The answers of a first run for one modem, step by step; ``changes`` turns them into one write."""

    def __init__(self, config, table, modem_id, backends=None):
        self.config, self.table, self.modem_id = config, table, modem_id
        self.step = self.row = 0
        self.message, self.message_colour = '', TEXT
        self.test_lines, self.test_result, self.testing = [], None, False
        modem = next(m for m in config.modems if m.id == modem_id)
        own = modem.profiles.get(0, config_file.Profile()).values
        if backends is None:
            from modem_tui import serial_backend_choices
            first = modem_serial.new_backend()
            if sys.platform == 'win32':
                import modem_ports                       # the driver is installed: its COM ports come first
                if modem_ports.Driver().available():
                    first = 'pipe'
            backends = sorted(serial_backend_choices(), key=lambda b: (b != first, b == 'driver'))
        self.backends = tuple(backends)
        saved = str(own.get('serial.backend') or '')
        if saved == 'driver' and not modem_serial.driver_available():
            saved = ''                                   # chosen by an earlier version, not by anyone: it cannot start
        self.answers = {
            'line': 'SIP', 'server': '', 'port': '', 'user': '', 'password': '',
            'serial.backend': saved or self.backends[0],
            'serial.device': str(own.get('serial.device') or ''), 'serial.baud': str(own.get('serial.baud') or 115200),
            'serial.tcp_host': str(own.get('serial.tcp_host') or '127.0.0.1'),
            'modem.modulation': 'V34', 'modem.max_rate': '33600', 'modem.error_control': '3', 's0': '1',
        }

    def fields(self, step=None):
        step = self.step if step is None else step
        line = self.answers['line']
        if step == 0:
            return [WizardField('line', 'Line type', 'SIP for Asterisk, FreeSWITCH and most PBXes; IAX2 for Asterisk '
                                'IAX trunks', LINE_CHOICES, required=True)]
        if step == 1:
            port_default = '5060' if line == 'SIP' else '4569'
            return [WizardField('server', 'PBX server', 'host name or address of the PBX', required=True),
                    WizardField('port', 'Server port', f'blank for {port_default}'),
                    WizardField('user', 'Extension', 'this modem\'s own extension (one per modem)', required=True),
                    WizardField('password', 'Password', 'kept in the secret store, never in the file', secret=True)]
        if step == 2:
            backend = self.answers['serial.backend']
            out = [WizardField('serial.backend', 'Port type', 'how terminal programs reach the modem; the list explains each',
                               self.backends, required=True)]
            if backend in ('com', 'pipe', 'device'):
                out.append(WizardField('serial.device', 'Port', 'picked from the ports this machine has',
                                       required=True))
            if backend == 'rfc2217':
                out.append(WizardField('serial.tcp_host', 'Open to', 'no password: open it to the network only behind a firewall, VPN or SSH',
                                       ('127.0.0.1', '0.0.0.0'), required=True))
            out.append(WizardField('serial.baud', 'Port speed (bps)', 'what your terminal program uses', BAUDS))
            return out
        if step == 3:
            standard = self.answers['modem.modulation']
            return [WizardField('modem.modulation', 'Fastest standard', 'V34 is the default; V92 (56k) is experimental and '
                                'falls back to V.34', ('V34', 'V92', 'V90', 'V32B'),
                                required=True),
                    WizardField('modem.max_rate', 'Highest rate (bps)', 'calls start here and step down',
                                config_schema.STANDARD_RATES.get(standard, ())),
                    WizardField('modem.error_control', 'Error control', '3 (V.42) for almost every line; 2 if the far '
                                'end has only MNP', WIZARD_ERROR_CONTROL, required=True),
                    WizardField('s0', 'Rings before answer', '0 never answers; the PBX pool rings the modem')]
        return []

    def shown(self, field):
        value = self.answers.get(field.name, '')
        if field.secret:
            return 'set' if value else 'not set'
        meaning = self.meaning(field.name, value)
        if meaning:
            return f'{value}  {meaning}'
        if field.name == 'port' and not value:
            return '5060' if self.answers['line'] == 'SIP' else '4569'
        return value

    @staticmethod
    def meaning(name, value):
        if name == 'line':
            return ''
        return config_schema.VALUE_LABELS.get(name, {}).get(str(value), '')

    def options(self, field, **probe):
        """(options, why-empty) for a field picked from a list; (None, '') for a typed one."""
        if field.name == 'serial.device':
            return device_options(self.config, self.modem_id, self.answers['serial.backend'],
                                  self.answers.get('serial.device', ''), **probe)
        if field.name == 'serial.backend':
            return backend_options(field.choices), ''
        if field.choices:
            return [(v, self.meaning(field.name, v)) for v in field.choices], ''
        return None, ''

    def answer(self, name, value):
        """Record an answer, and reset the answers that depend on it."""
        old = self.answers.get(name)
        self.answers[name] = value
        if name == 'line':
            self.answers['port'] = ''
        elif name == 'serial.backend' and value != old:
            self.answers['serial.device'] = ''         # a COM port is not a pipe name
        elif name == 'modem.modulation' and value != old:
            self.answers['modem.max_rate'] = config_schema.STANDARD_RATES[value][0]
        self.message = ''

    def key_for(self, field):
        """A table Key that validates this field (the line type and account fields are checked as text)."""
        mapping = {'server': 'sip.server', 'port': 'sip.port', 'user': 'sip.user', 'password': 'sip.password'}
        name = mapping.get(field.name, field.name)
        if field.name == 'line' or name not in self.table:
            return config_schema.Key(field.name, 'now', 'modem', 'text', choices=field.choices)
        key = self.table[name]
        if field.choices and not key.choices and key.kind == 'text':
            from dataclasses import replace
            key = replace(key, choices=field.choices)
        return key

    def problems(self, step=None):
        out = []
        for field in self.fields(step):
            value = self.answers.get(field.name, '')
            if field.required and not str(value).strip():
                out.append(f'{field.label} is needed')
                continue
            if value and not field.secret:
                try:
                    self.key_for(field).check(value)
                except ValueError as exc:
                    out.append(str(exc))
        if not out and (self.step if step is None else step) == WIZARD_STEPS.index('Port'):
            out += self.port_problems()
        return out

    def port_problems(self):
        """The check the supervisor makes when it starts this modem, made now: a port it could not open is refused
        here, not found later when the modem fails to start (or `setup add --like` copies it)."""
        from modem_supervisor import ModemSpec
        a = self.answers
        if a['serial.backend'] == 'driver' and not modem_serial.driver_available():
            return [f'driver: {modem_serial.driver_problem()[0]}; until then pick tcp or pty']
        try:
            ModemSpec(id=self.modem_id, name='check', serial=a['serial.backend'],
                      serial_device=a.get('serial.device', '') if a['serial.backend'] in ('com', 'pipe', 'device')
                      else '', serial_baud=int(a['serial.baud'])).validate()
        except (TypeError, ValueError) as exc:
            return [str(exc)]
        return []

    def next(self):
        problems = self.problems()
        if problems:
            self.message, self.message_colour = problems[0], RED
            return False
        self.step = min(self.step + 1, len(WIZARD_STEPS) - 1)
        self.row, self.message = 0, ''
        return True

    def back(self):
        self.step = max(0, self.step - 1)
        self.row, self.message = 0, ''

    def changes(self):
        """(key, where, name, profile, value) for the writer, and the account this modem is linked to."""
        t, a, m = self.table, self.answers, self.modem_id
        prefix = 'sip' if a['line'] == 'SIP' else 'iax'
        port = a['port'] or ('5060' if prefix == 'sip' else '4569')
        wanted = {f'{prefix}.server': a['server'], f'{prefix}.port': port}
        if prefix == 'iax':
            wanted['iax.register'] = '1'
            wanted['network.trunk'] = '1'
        account = next((name for name, values in self.config.accounts.items()
                        if all(str(values.get(k)) == str(v) for k, v in wanted.items())), None)
        new_account = account is None
        if new_account:
            n = 1
            while (account := 'pbx' if n == 1 else f'pbx-{n}') in self.config.accounts:
                n += 1
        out = []
        if new_account:
            out += [(t[k], 'account', account, 0, v) for k, v in wanted.items()]
        out.append((t[f'{prefix}.user'], 'modem', m, 0, a['user']))
        if a['password']:
            out.append((t[f'{prefix}.password'], 'modem', m, 0, a['password']))
        out.append((t['serial.backend'], 'modem', m, 0, a['serial.backend']))
        if a['serial.backend'] in ('com', 'pipe', 'device'):
            out.append((t['serial.device'], 'modem', m, 0, a['serial.device']))
        if a['serial.backend'] == 'rfc2217':
            out.append((t['serial.tcp_host'], 'modem', m, 0, a['serial.tcp_host']))
        out.append((t['serial.baud'], 'modem', m, 0, a['serial.baud']))
        standard, top = a['modem.modulation'], a['modem.max_rate']
        if standard not in ('V90', 'V92') and int(top) > 33600:
            top = '33600' if standard == 'V34' else '14400'
        out.append((t['modem.modulation'], 'modem', m, 0, standard))
        out.append((t['modem.max_rate'], 'modem', m, 0, top))
        out.append((t['modem.error_control'], 'modem', m, 0, a['modem.error_control']))
        out.append((t['s0'], 'modem', m, 0, a['s0']))
        return out, account

    def save(self, toml):
        from config_cli import write_settings
        changes, account = self.changes()

        def link(doc):
            block = next(b for b in doc['modem'] if b.get('id') == self.modem_id)
            block['account'] = account
        write_settings(toml, self.table, changes, also=link)


WIZARD_KEYS = ('Help', 'Back', 'Next', '', '', '', '', '', '', 'Exit')


def render_wizard(state, w, h, now=None):
    g, gl = Grid(w, h), glyphs()
    title(g, f'SETUP   first run   {state.modem_id}', now or datetime.now())
    frame_rows(g, 1, h - 3, dividers=(3, h - 6))
    x = 2
    for i, name in enumerate(WIZARD_STEPS):
        x = g.put(2, x, f'{i + 1} {name}', AMBER if i == state.step else (TEXT if i < state.step else DIM)) + 3
    r = 5
    if state.step == TEST_STEP:
        g.put(r, 2, 'A test call between two temporary modems on this machine: local SIP and RTP, a payload', TEXT,
              limit=w - 2)
        g.put(r + 1, 2, 'both ways checked byte for byte. It checks this installation; your PBX is not involved.',
              TEXT, limit=w - 2)
        r += 3
        for line in state.test_lines[-(h - 13):]:
            colour = RED if 'FAILED' in line else LIT if ('passed' in line or 'CONNECT' in line) else TEXT
            g.put(r, 4, clip(line, w - 7), colour, limit=w - 2)
            r += 1
        hint = ('running...' if state.testing else 'Enter runs the test call (about a minute); F3 skips it'
                if state.test_result is None else 'passed: F3 to save' if state.test_result.get('ok')
                else 'failed: Enter runs it again; F3 saves anyway')
        g.put(h - 5, 2, hint, AMBER, limit=w - 2)
    elif state.step < len(WIZARD_STEPS) - 1:
        fields = state.fields()
        for i, field in enumerate(fields):
            g.put(r, 2, field.label, TEXT, limit=26)
            g.put(r, 28, clip(state.shown(field) or '-', w - 31), AMBER if state.answers.get(field.name) else DIM,
                  limit=w - 2)
            if i == state.row:
                g.select(r, gl.get('dark', ''))
                g.put(h - 5, 2, clip(field.help, w - 4), DIM, limit=w - 2)
            r += 2
    else:
        g.put(r, 2, 'Ready to save:', TEXT)
        r += 2
        for step in range(len(WIZARD_STEPS) - 1):
            for field in state.fields(step):
                if r >= h - 7:
                    break
                g.put(r, 4, field.label, DIM, limit=28)
                g.put(r, 30, clip(state.shown(field) or '-', w - 33), TEXT, limit=w - 2)
                r += 1
        g.put(h - 5, 2, 'Enter saves to el-modem.toml (the password goes to the secret store)', AMBER, limit=w - 2)
    g.put(h - 4, 2, state.message or 'Up/Down field   Enter change   F3 next   F2 back',
          state.message_colour if state.message else DIM, limit=w - 2)
    status_line(g, [(1, [('step ', DIM), (f'{state.step + 1} of {len(WIZARD_STEPS)}', TEXT)])], gl)
    keybar(g, {1, 3, 10} | ({2} if state.step else set()), WIZARD_KEYS)
    return g.text()


class WizardScreen(Screen):
    BINDINGS = [Binding('escape,f10', 'cancel', 'Cancel'), Binding('up,k', 'row(-1)', show=False),
                Binding('down,j', 'row(1)', show=False), Binding('f3,pagedown', 'next', 'Next'),
                Binding('f2,pageup', 'back', 'Back'), Binding('enter', 'enter', 'Change'),
                Binding('f1,question_mark', 'help', 'Help')]
    DEFAULT_CSS = 'WizardScreen { background: #080d08; } #wizard-view { width: 1fr; height: 1fr; }'

    def __init__(self, toml, modem_id, on_done=None, backends=None):
        super().__init__()
        self.toml, self.modem_id, self.on_done = toml, modem_id, on_done
        self.table = config_schema.keys()
        self.state = WizardState(config_file.load(toml, self.table), self.table, modem_id, backends)

    def compose(self):
        yield Static(id='wizard-view')

    def on_mount(self):
        self.redraw()

    def on_resize(self, event):
        self.redraw()

    def redraw(self):
        size = self.app.size
        self.query_one('#wizard-view', Static).update(render_wizard(self.state, max(60, size.width),
                                                                    max(20, size.height)))

    def action_row(self, step):
        n = len(self.state.fields())
        if n:
            self.state.row = max(0, min(n - 1, self.state.row + step))
        self.redraw()

    def action_next(self):
        if self.state.testing:
            return                                  # the test call is still running
        self.state.next()
        self.redraw()

    def action_back(self):
        self.state.back()
        self.redraw()

    def action_enter(self):
        if self.state.step == len(WIZARD_STEPS) - 1:
            self.save()
            return
        if self.state.step == TEST_STEP:
            self.run_test()
            return
        fields = self.state.fields()
        if not fields:
            return
        field = fields[self.state.row]
        key = self.state.key_for(field)
        row = Row(field.name, field.label, '' if field.secret else str(self.state.answers.get(field.name, '')),
                  'modem', key.at or '-', 'when saved')

        def done(value):
            self.state.answer(field.name, value)
            self.redraw()
        options, empty = self.state.options(field)
        self.app.push_screen(EditDialog(row, key, done, options=options, empty=empty))

    def run_test(self):
        if self.state.testing:
            return
        self.state.testing, self.state.test_lines, self.state.test_result = True, [], None
        self.redraw()

        app = self.app

        def progress(line):
            _deliver(app, self._test_line, line)

        def work():
            import modem_loopback
            result = modem_loopback.run(progress=progress)
            _deliver(app, self._test_done, result)
        self.app.run_worker(work, thread=True, exclusive=True, group='test-call')

    def _test_line(self, line):
        self.state.test_lines.append(line)
        self.redraw()

    def _test_done(self, result):
        self.state.testing, self.state.test_result = False, result
        self.redraw()

    def save(self):
        try:
            self.state.save(self.toml)
        except (ValueError, config_file.Conflict, TimeoutError) as exc:
            self.state.message, self.state.message_colour = str(exc), RED
            self.redraw()
            return
        self.dismiss_wizard(saved=True)

    def action_cancel(self):
        self.dismiss_wizard(saved=False)

    def dismiss_wizard(self, saved):
        if isinstance(self.app, SetupApp):
            self.app.pop_screen()
            if not saved:
                self.app.exit()
        else:
            self.app.pop_screen()
        if self.on_done:
            self.on_done(self.modem_id, saved)

    def action_help(self):
        self.state.message = 'Up/Down field  Enter change  F3/PgDn next  F2/PgUp back  Esc cancel (nothing saved)'
        self.redraw()
