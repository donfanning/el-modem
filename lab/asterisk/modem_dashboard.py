"""What the dashboard draws: one modem's front panel, or a rack of nodes when there are several.

The number of modems decides the layout. With one modem the front panel is the home screen; with two or more
the rack is, and opening a node shows the same front panel. Drawing only: it takes plain values (``Node``) and
returns Rich ``Text`` on an exact cell grid, so it can be tested without a terminal.

The look is a 1990s DOS modem monitor on a green VGA palette, drawing a classic external modem's front panel
(~/modem/tui/e-review): one frame per screen, labels that never move, values at fixed columns, dim structure,
colour only for state, no bold. Columns 0-79 are the same at 80 and at 120 columns; a wider screen only adds.
"""
import os
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime

from rich.cells import cell_len, get_character_cell_size
from rich.text import Text

# Palette roles. DIM is only ever drawn on the plain background (4.71:1 there; it fails on any bar). LIT only
# for lit lamps, ONLINE and REG. AMBER for titles, the live result code, RING, amber lamps and the cursor. RED
# only for a failure: never BUSY or NO ANSWER, never a lamp.
BG, TEXT, DIM, LIT, AMBER, RED, SEL = '#080d08', '#c4d7b2', '#6f8262', '#8fe388', '#f3c969', '#f08070', '#1a2e1a'

CLASSIC = ('HS', 'AA', 'CD', 'OH', 'RD', 'SD', 'TR', 'MR', 'DC', 'CS', 'EC', 'ARQ')
GROUPS = (('DTE', ('MR', 'TR', 'CS')), ('DATA', ('RD', 'SD')), ('LINE', ('AA', 'OH', 'CD')),
          ('LINK', ('HS', 'EC', 'ARQ', 'DC')))
LAMPS = CLASSIC
LAMP_HELP = {'HS': 'high speed (9600 and up)', 'AA': 'auto answer', 'CD': 'carrier detect',
             'OH': 'off hook', 'RD': 'receive data', 'SD': 'send data', 'TR': 'terminal ready (DTR)',
             'MR': 'modem ready (power)', 'DC': 'data compression', 'CS': 'clear to send (CTS)',
             'EC': 'error control', 'ARQ': 'error control active'}
LAMP_SOURCE = {'CS': 'CTS'}          # the worker reports CTS under its RS-232 name
KEYS = ('Help', 'Dial', 'Answer', 'Busy', 'Term', 'Calls', 'Log', 'Setup', 'Hangup', 'Quit')
ACTIVE = ('dialing', 'ringing', 'connected')
ORDINARY = {'BUSY', 'NO ANSWER', 'NO DIALTONE', 'NO DIAL TONE', 'DELAYED', 'BLACKLISTED'}
# Why a call ended, in the spirit of the Courier's ATI6 "Disconnect Reason".
END_WORDS = {'local-hangup': 'local hangup', 'remote-hangup': 'remote hangup', 'link-lost': 'lost carrier'}
OWNER = {'external': 'held by terminal', 'dashboard': 'held here', 'none': 'not open', 'unknown': ''}


def ascii_mode():
    """Plain-ASCII frames and lamps for consoles without line and block glyphs: EL_MODEM_ASCII=1."""
    return os.environ.get('EL_MODEM_ASCII', '') not in ('', '0')


def glyphs():
    if ascii_mode():
        return dict(tl='+', tr='+', bl='+', br='+', h='-', v='|', lj='+', rj='+', lit='*', dark='.', sep='|')
    return dict(tl='┌', tr='┐', bl='└', br='┘', h='─', v='│', lj='├', rj='┤', lit='■', dark='·', sep='│')


@dataclass
class Node:
    """One modem as the dashboard sees it, built from the supervisor's spec, live state and history."""
    num: int
    ident: str
    name: str
    port: str = ''
    running: bool = False
    state: str = 'stopped'
    lights: dict = dataclass_field(default_factory=dict)
    owner: str = 'none'
    registration: str = ''
    error: str = ''
    call: dict = dataclass_field(default_factory=dict)
    caller: dict | None = None
    line: dict | None = None
    last_call: dict | None = None
    auto_answer: int = 0
    baud: int | None = None
    badge: str = ''                                     # configuration: RESTART, STALE, PENDING, UNSAVED
    history: list = dataclass_field(default_factory=list)

    STATES = ('stopped', 'starting', 'failed', 'idle', 'busy', 'dialing', 'ringing', 'connected')

    @classmethod
    def from_supervisor(cls, num, spec, state, running, history=()):
        state = state or {}
        word = state.get('state') or ('starting' if running else 'stopped')
        if word not in cls.STATES:
            word = 'idle' if running else 'stopped'
        return cls(num=num, ident=spec.id, name=spec.name, port=state.get('port') or state.get('serial') or '',
                   running=running, state=word, lights=dict(state.get('lights') or {}),
                   owner=state.get('owner') or 'none', registration=state.get('registration') or '',
                   error=state.get('error') or '', call=dict(state.get('call') or {}), caller=state.get('caller'),
                   line=state.get('line') if isinstance(state.get('line'), dict) else None,
                   last_call=state.get('last_call'), auto_answer=int(state.get('auto_answer') or 0),
                   baud=getattr(spec, 'serial_baud', None), badge=str(state.get('config_badge') or ''),
                   history=list(history))

    def lamp(self, name):
        """Lit or dark. MR is the power lamp: a modem whose worker is not running has a dark panel, the way a
        switched-off modem looks. A signal the port cannot report is dark, not a third state."""
        if not self.running or self.state in ('stopped', 'failed', 'starting'):
            return False
        return self.lights.get(LAMP_SOURCE.get(name, name)) is True

    def lamp_colour(self, name):
        if not self.lamp(name):
            return None
        if name == 'AA' and self.state == 'ringing':
            return AMBER
        if name == 'ARQ' and self.lights.get('ARQ_FLASH'):
            return AMBER                    # a LAPM retransmission just happened
        return LIT

    def shown(self):
        """Everything a page can show of this modem, to compare: the call's length counts in whole seconds."""
        return {**vars(self), 'call': {**self.call, 'elapsed': int(self.call.get('elapsed') or 0)}}

    @property
    def link(self):
        """The connect string the terminal received, after CONNECT (26400/LAPM). The worker sends the exact text;
        speed and suffix are only the fallback for a worker that does not."""
        text = self.call.get('result_text')
        if isinstance(text, str) and text.startswith('CONNECT'):
            return text[len('CONNECT'):].strip()
        speed = self.call.get('speed')
        return f"{speed}{self.call.get('suffix', '')}" if speed else ''

    @property
    def elapsed(self):
        return self.call.get('elapsed') if self.state == 'connected' else None

    @property
    def number(self):
        if self.state == 'ringing':
            caller = self.caller or {}
            return 'withheld' if caller.get('restricted') else caller.get('number') or 'unknown'
        return self.call.get('number', '')

    @property
    def direction(self):
        return 'IN' if self.state == 'ringing' or self.call.get('direction') == 'answer' else 'OUT'


# --------------------------------------------------------------------------- the cell grid
class Grid:
    """A w x h page of cells. Every cell carries its own colour, so columns never drift."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ch = [[' '] * w for _ in range(h)]
        self.fg = [[TEXT] * w for _ in range(h)]
        self.bg = [[BG] * w for _ in range(h)]

    def put(self, r, c, s, fg=TEXT, limit=None):
        """Write s at row r from column c, never at or past ``limit`` or the screen edge, by terminal cell width:
        a wide character takes two cells (the second holds ''), a combining mark joins the cell before it, and a
        wide character that would straddle the limit is not drawn. Returns the column after the text."""
        s = str(s)
        end = min(self.w, self.w if limit is None else limit)
        x = c
        for ch in s:
            width = get_character_cell_size(ch)
            if width == 0:
                if 0 <= r < self.h and 0 < x <= end and x - 1 < self.w:
                    self.ch[r][x - 1] += ch
                continue
            if 0 <= r < self.h and x >= 0 and x + width <= end:
                self.ch[r][x], self.fg[r][x] = ch, fg
                if width == 2:
                    self.ch[r][x + 1], self.fg[r][x + 1] = '', fg
            x += width
        return x

    def rput(self, r, c_end, s, fg=TEXT):
        """Right-align s so its last cell is c_end."""
        self.put(r, c_end - cell_len(str(s)) + 1, s, fg)

    def hline(self, r, left, right, g):
        self.put(r, 0, left + g['h'] * (self.w - 2) + right, DIM)

    def sides(self, r0, r1, g):
        for r in range(r0, r1 + 1):
            self.put(r, 0, g['v'], DIM)
            self.put(r, self.w - 1, g['v'], DIM)

    def select(self, r, dark):
        """The selected row: a tinted surface; dim text on it is promoted (dim fails 4.5:1 on the bar)."""
        for x in range(1, self.w - 1):
            self.bg[r][x] = SEL
            if self.fg[r][x] == DIM and self.ch[r][x] != dark:
                self.fg[r][x] = TEXT

    def line(self, r):
        t, run, style = Text(), '', None
        for c, f, b in zip(self.ch[r], self.fg[r], self.bg[r]):
            st = f if b == BG else f'{f} on {b}'
            if st != style and run:
                t.append(run, style=style)
                run = ''
            run, style = run + c, st
        if run:
            t.append(run, style=style)
        return t

    def text(self):
        return Text('\n').join(self.line(r) for r in range(self.h))

    def changed(self, old):
        """The rows that do not look as they did in ``old``: every one if that has another size, or is None."""
        if old is None or (old.w, old.h) != (self.w, self.h):
            return list(range(self.h))
        return [r for r in range(self.h)
                if self.ch[r] != old.ch[r] or self.fg[r] != old.fg[r] or self.bg[r] != old.bg[r]]


# --------------------------------------------------------------------------- small helpers
def clip(text, cells):
    """Fit text into ``cells`` terminal cells, ending with an ellipsis when it was cut."""
    text = str(text)
    if cell_len(text) <= cells:
        return text
    mark = '...' if ascii_mode() else '\u2026'
    out = ''
    for ch in text:
        if cell_len(out + ch) > cells - len(mark):
            break
        out += ch
    return out + mark


def hms(sec):
    if sec is None:
        return '--:--:--'
    sec = int(sec)
    return f'{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}'


def kb(n):
    n = n or 0
    if n >= 1_000_000:
        return f'{n / 1e6:.1f}M'
    if n >= 1000:
        return f'{n / 1000:.1f}K'
    return str(int(n))


def when(wall, now):
    if not wall:
        return '-'
    at = datetime.fromtimestamp(wall)
    if at.date() == now.date():
        return at.strftime('%H:%M')
    return at.strftime('%a') if (now - at).days < 7 else at.strftime('%d-%b')


def failed(call):
    """Answered (or should have been) but never connected: the only calls marked red."""
    return not call.get('connected') and str(call.get('result') or '').upper() not in ORDINARY


def why_ended(call):
    if call.get('end_cause'):
        return call['end_cause']
    reason = call.get('end_reason') or ''
    if reason:
        return END_WORDS.get(reason, reason.replace('-', ' '))
    return ''


def usr_token(modulation):
    """The USR modulation token (V32, V34, V90, V92), or '' where USR had none (V.22bis, FSK)."""
    upper = (modulation or '').upper().replace('.', '').replace(' ', '')
    for token in ('V92', 'V90', 'V34'):
        if token in upper:
            return token
    return 'V32' if upper.startswith('V32') else ''


def short_link(call):
    """A finished call's link in USR tokens without /ARQ, for lists: 26400/V34/LAPM."""
    if not call.get('connected'):
        return ''
    parts = [str(call.get('speed') or '')]
    token = usr_token(call.get('modulation'))
    if token:
        parts.append(token)
    parts += [p for p in str(call.get('suffix') or '').split('/') if p]
    return '/'.join(p for p in parts if p)


def fit_link(link, cells):
    """A connect string for a narrow column: drop /ARQ first (it repeats the protocol), then cut."""
    if cell_len(link) > cells:
        link = link.replace('/ARQ', '')
    return clip(link, cells)


def registration_part(reg):
    word = {'registered': 'REG', 'pending': 'pending', 'disabled': 'off'}.get(reg, reg or '--')
    return word, LIT if reg == 'registered' else DIM if reg in ('pending', 'disabled', '') else RED


def title(g, what, now, counts=()):
    """EL-MODEM at column 2, the subject three cells after it, the clock right-aligned to w-3. The subject and the
    counts are clipped before they can reach the clock."""
    clock = now.strftime('%a %d-%b-%Y  %H:%M:%S' if g.w >= 100 else '%H:%M:%S')
    limit = g.w - 3 - len(clock) - 2
    g.put(0, 2, 'EL-MODEM', AMBER)
    x = g.put(0, 13, what, TEXT, limit=limit) + 3 if what else 13
    for s, colour in counts:
        if x + len(s) > limit:
            break
        x = g.put(0, x, s, colour, limit=limit) + 3
    g.rput(0, g.w - 3, clock, DIM)


def keybar(g, active, labels=None):
    """Ten fixed slots on the last row. A key that does nothing now keeps its slot, dimmed."""
    names = list(labels or KEYS)
    slot = g.w // 10
    wide = g.w >= 100
    for i, name in enumerate(names):
        number = f'F{i + 1}' if wide else str(i + 1)
        x = i * slot
        g.put(g.h - 1, x, number, DIM)
        g.put(g.h - 1, x + len(number), name, TEXT if (i + 1) in active else DIM, limit=x + slot - 1)


def badge_field(node, col):
    """The configuration badge as a status-line field, or nothing. RESTART and STALE are amber and red: the
    modem is not running what the file says. PENDING and UNSAVED are amber and dim: AT changes not saved."""
    if not node.badge:
        return []
    colour = {'RESTART': AMBER, 'STALE': RED, 'PENDING': AMBER}.get(node.badge, DIM)
    return [(col, [(node.badge, colour)])]


def status_line(g, fields, gl):
    """Fixed fields on row h-2; each after the first is preceded by a dim bar two columns to its left."""
    r = g.h - 2
    for i, (col, parts) in enumerate(fields):
        if col >= g.w - 3:
            continue
        if i:
            g.put(r, col - 2, gl['sep'], DIM)
        x = col
        for s, colour in parts:
            x = g.put(r, x, s, colour, limit=g.w - 2)


def rule(g, r, c0, c1, name, hint=''):
    """A section heading drawn into a single line: '─ NAME ─────── hint ─' from c0 to c1 inclusive."""
    gl = glyphs()
    g.put(r, c0, gl['h'] * (c1 - c0 + 1), DIM)
    g.put(r, c0 + 2, f' {name} ', AMBER)
    if hint:
        g.put(r, c1 - len(hint) - 3, f' {hint} ', DIM)


def field(g, r, label_col, value_col, label, value, colour=TEXT, limit=None):
    """A dim label and its value at fixed columns. A value the modem cannot report yet is a dim --."""
    g.put(r, label_col, label, DIM, limit=value_col - 1)
    if value in (None, ''):
        g.put(r, value_col, '--', DIM)
    else:
        g.put(r, value_col, value, colour, limit=limit)


def active_keys(node):
    keys = {1, 6, 7, 8, 10}
    if node.running and node.state != 'starting':
        keys.add(5)
    if node.state == 'ringing':
        keys.add(3)
    if node.state in ACTIVE:
        keys.add(9)
    if node.state == 'idle' and node.owner not in ('external', 'dashboard'):
        keys.add(2)                         # dial from here only while no terminal program holds the port
    if node.state in ('idle', 'busy'):
        keys.add(4)
    return keys


def key_labels(nested):
    labels = list(KEYS)
    labels[9] = 'Back' if nested else 'Quit'
    return labels


def notable(log, ident=None, skip_connect=False):
    """Outcomes and failures; housekeeping ('info') stays in the full log."""
    out = []
    for entry in log:
        wall, who, text, kind = (tuple(entry) + ('info',))[:4]
        if kind in ('info', 'detail') or (ident is not None and who != ident):
            continue
        if skip_connect and text.startswith('CONNECT'):
            continue
        out.append((wall, who, text, kind))
    return out


def double_frame():
    if ascii_mode():
        return dict(tl='+', tr='+', bl='+', br='+', h='=', v='|', lj='+', rj='+', sh='-')
    return dict(tl='╔', tr='╗', bl='╚', br='╝', h='═', v='║', lj='╟', rj='╢', sh='─')


def frame_rows(g, top, bottom, dividers=()):
    """The one double-line frame on a screen, from row top to row bottom, with single-line dividers."""
    f = double_frame()
    g.put(top, 0, f['tl'] + f['h'] * (g.w - 2) + f['tr'], DIM)
    for r in range(top + 1, bottom):
        if r in dividers:
            g.put(r, 0, f['lj'] + f['sh'] * (g.w - 2) + f['rj'], DIM)
        else:
            g.put(r, 0, f['v'], DIM)
            g.put(r, g.w - 1, f['v'], DIM)
    g.put(bottom, 0, f['bl'] + f['h'] * (g.w - 2) + f['br'], DIM)


# --------------------------------------------------------------------------- front panel
def panel_lamp_columns(w, layout):
    """Centre column of each lamp: the legend is centred over it and the glyph sits on it. The pitch grows with
    the window (5 to 9 cells); the grouped layout adds a gap after each group."""
    inner = w - 4
    if layout == 'grouped':
        order, gaps = [n for _, group in GROUPS for n in group], 3
        pitch = max(5, min(9, (inner - gaps * 3) // 12))
    else:
        order, gaps = list(CLASSIC), 0
        pitch = max(5, min(9, inner // 12))
    span = pitch * 12 + gaps * 3
    x = 2 + max(0, (inner - span) // 2) + pitch // 2
    cols = {}
    for name in order:
        cols[name] = x
        x += pitch
        if layout == 'grouped' and any(name == group[-1] for _, group in GROUPS[:-1]):
            x += 3
    return cols


def panel_face(g, node, layout, top=1):
    """Rows top..top+5: frame, legends, lamps, divider, the headline, frame bottom."""
    gl = glyphs()
    frame_rows(g, top, top + 5, dividers=(top + 3,))
    cols = panel_lamp_columns(g.w, layout)
    if layout == 'grouped':
        for gname, group in GROUPS:
            g.put(top, cols[group[0]] - 2, f' {gname} ', DIM)
    plain = ascii_mode()
    for name, c in cols.items():
        g.put(top + 1, c - (len(name) - 1) // 2, name, DIM)
        colour = node.lamp_colour(name)
        if plain:
            g.put(top + 2, c - 1, '(*)' if colour else '( )', colour or DIM)
        else:
            g.put(top + 2, c, gl['lit'] if colour else gl['dark'], colour or DIM)
    headline(g, node, top + 4)


def headline(g, node, r):
    """The result code is the state, on one row inside the frame; the state word and timer end at w-4."""
    right = g.w - 4
    word = {'connected': 'ONLINE', 'ringing': 'RINGING', 'dialing': 'DIALING', 'idle': 'READY', 'busy': 'BUSY',
            'starting': 'STARTING', 'failed': 'FAILED', 'stopped': 'OFF'}[node.state]
    colour = {'connected': LIT, 'ringing': AMBER, 'dialing': AMBER, 'failed': RED, 'starting': AMBER,
              'busy': AMBER}.get(node.state, DIM)
    timer = hms(node.elapsed) if node.state == 'connected' else ''
    g.rput(r, right, timer, TEXT)
    g.rput(r, right - (len(timer) + 2 if timer else 0), word, colour)
    limit = right - len(timer) - len(word) - 4
    if node.state == 'connected':
        g.put(r, 3, f'CONNECT {node.link}'.rstrip(), AMBER, limit=limit)
    elif node.state == 'ringing':
        caller = node.caller or {}
        x = g.put(r, 3, f"RING {caller.get('rings') or ''}".rstrip(), AMBER, limit=limit)
        x = g.put(r, x + 2, f'from {node.number}', TEXT, limit=limit)
        if caller.get('name'):
            g.put(r, x + 2, caller['name'], TEXT, limit=limit)
    elif node.state == 'dialing':
        g.put(r, 3, f'ATDT{node.number}', AMBER, limit=limit)
    elif node.state == 'busy':
        g.put(r, 3, 'off hook (ATH1): callers get busy; F4 releases', AMBER, limit=limit)
    elif node.state == 'idle':
        g.put(r, 3, 'OK', TEXT)
        g.put(r, 7, f'auto-answer on ring {node.auto_answer}' if node.auto_answer else 'auto-answer off', DIM,
              limit=limit)
    elif node.state == 'starting':
        g.put(r, 3, 'starting the modem', AMBER, limit=limit)
    elif node.state == 'failed':
        g.put(r, 3, node.error or 'the modem stopped unexpectedly', RED, limit=limit)
    else:
        g.put(r, 3, 'switched off; P switches it on', DIM, limit=limit)


FIELD_COLUMNS = (2, 42, 82)          # each column is a label at c and a value at c+9, 36 cells wide
FIELD_WIDTH = 36


def panel_fields(g, node, now, r):
    """Three rows of label and value, one more 40-cell column for every 40 cells of width. Labels never change;
    a value the modem cannot report yet is a dim --."""
    columns = [c for c in FIELD_COLUMNS if c + FIELD_WIDTH <= g.w - 2]
    connected = node.state == 'connected'
    suffix = node.call.get('suffix', '') if connected else ''
    since = (datetime.fromtimestamp(now.timestamp() - (node.elapsed or 0)).strftime('%H:%M:%S')
             if connected else '')
    word, colour = registration_part(node.registration)
    line = (node.line or {}) if connected else {}
    rates = (f"{node.call.get('modulation', '')}  tx {line['tx_rate']:.0f}  rx {line['rx_rate']:.0f}".strip()
             if line.get('tx_rate') and line.get('rx_rate') else node.call.get('modulation', '') if connected else '')
    path = ''
    if line.get('rtt_ms') is not None:
        path = f"RTT {line['rtt_ms']:.0f} ms" + (f"  jitter {line['jitter_ms']:.1f} ms"
                                                if line.get('jitter_ms') is not None else '')
    sets = [
        [('Call', f'{node.direction} {node.number}' if node.state in ACTIVE and node.number else '', TEXT),
         ('Data', f"in {kb(node.call.get('chars_received'))}  out {kb(node.call.get('chars_sent'))}"
          if connected else '', TEXT),
         ('Since', since, TEXT)],
        [('Line', rates, TEXT),
         ('V.42', ('LAPM' if 'LAPM' in suffix else 'none') if connected else '', TEXT),
         ('Retrain', str(line['retrains']) if line.get('retrains') is not None else '', TEXT)],
        [('Path', path, TEXT), ('PBX', word, colour), ('Port', OWNER.get(node.owner, node.owner), TEXT)],
    ]
    for c, rows in zip(columns, sets):
        for i, (label, value, colour) in enumerate(rows):
            field(g, r + i, c, c + 9, label, value, colour, limit=c + FIELD_WIDTH)


# Recent calls: (key, heading, column, width). Columns are dropped from the right as the region narrows; WHY
# takes whatever is left.
CALLS_WIDTH = 84
CALL_LAYOUT = (('time', 'TIME', 2, 6), ('dir', 'DIR', 9, 3), ('num', 'NUMBER', 14, 13), ('res', 'RESULT', 29, 10),
               ('link', 'LINK', 41, 15), ('len', 'LENGTH', 58, 8), ('why', 'WHY IT ENDED', 68, 0))


def recent_calls(g, calls, now, r0, r1, right):
    """Headings on r0, finished calls newest first on r0+1..r1, within columns 0..right. A failure gets a red ! in
    column 0 and a red reason."""
    layout = [(k, head, c, w) for k, head, c, w in CALL_LAYOUT if c + max(w, 6) <= right]
    for key, head, c, w in layout:
        if c + len(head) > right:      # 'WHY IT ENDED' becomes 'WHY' at 80 columns
            head = head.split()[0]
        g.put(r0, c, head, DIM, limit=right)
    for i, call in enumerate(reversed(calls)):
        r = r0 + 1 + i
        if r > r1:
            break
        bad = failed(call)
        if bad:
            g.put(r, 0, '!', RED)
        link = short_link(call)
        values = dict(time=(when(call.get('wall'), now), DIM),
                      dir=('IN' if call.get('direction') == 'answer' else 'OUT', DIM),
                      num=(call.get('number') or '-', TEXT), res=(call.get('result') or '-', TEXT),
                      link=(link or '-', TEXT if link else DIM),
                      len=(hms(call.get('duration')) if call.get('connected') else '-',
                           TEXT if call.get('connected') else DIM),
                      why=(why_ended(call), RED if bad else DIM))
        for key, _, c, w in layout:
            text, colour = values[key]
            g.put(r, c, text, colour, limit=min(right, c + w) if w else right)


def handshake_rows(log, node, limit):
    """The events of the current or last call on this modem, with seconds from its start. Only events the
    supervisor saw (topic 'call'); the detailed phases need a feed from the worker and appear when it exists.

    The call starts at its dial, or at the first ring of a run of rings; it ends at its first end event. When the
    rows do not fit, the start is kept and the newest rows fill the rest."""
    events = []
    for entry in log:
        wall, who, text, kind, topic = (tuple(entry) + ('info', ''))[:5]
        if who == node.ident and topic == 'call':
            events.append((wall, text, kind))
    starts = [i for i, (_, text, _) in enumerate(events) if text.startswith(('dialing', 'RING'))]
    if not starts:
        return []
    start = starts[-1]
    while start > 0 and events[start][1].startswith('RING') and events[start - 1][1].startswith('RING'):
        start -= 1
    call = []
    for wall, text, kind in events[start:]:
        call.append((wall, text, kind))
        if kind != 'detail' and not text.startswith(('dialing', 'RING', 'CONNECT')):
            break                                   # the call's end; engine detail never ends it
    t0 = call[0][0]
    rows = [(wall - t0, text, kind) for wall, text, kind in call]
    if len(rows) > limit > 1:
        rows = rows[:1] + rows[-(limit - 1):]
    return rows[:max(0, limit)]


def draw_panel(node, log, now, w, h, of=None, layout='classic'):
    """The front panel for one modem. ``of`` is the node count when it was opened from the rack."""
    g, gl = Grid(w, h), glyphs()
    title(g, f'Node {node.num} of {of}   {node.port}   {node.name}' if of else node.name, now)
    panel_face(g, node, layout, top=1)
    # A short window keeps the face, then the fields, then the lists, as rows allow; nothing may reach the status
    # and key rows.
    if h >= 14:
        panel_fields(g, node, now, 8)
    lower, last = 12, h - 3
    if last < lower + 2:
        lower = last + 1                         # no room for the lists
    # The calls list keeps its full width (CALLS_WIDTH); the handshake pane takes what is left, when that is
    # enough to be useful. A narrower window drops the pane first (F7 still shows the log).
    pane = w - CALLS_WIDTH - 1 if w - CALLS_WIDTH - 1 >= 30 else 0
    left_end = w - 1 - pane - (1 if pane else 0)
    if lower <= last:
        rule(g, lower, 0, left_end, 'RECENT CALLS', 'F6 all')
        recent_calls(g, node.history, now, lower + 1, last, left_end - 1)
    if pane and lower <= last:
        x = left_end + 1
        rule(g, lower, x, w - 1, 'HANDSHAKE', 'F7 log')
        for r in range(lower + 1, last + 1):
            g.put(r, x, gl['v'], DIM)
        g.put(lower + 1, x + 2, '     s  EVENT', DIM)
        for i, (sec, text, kind) in enumerate(handshake_rows(log, node, last - lower - 1)):
            r = lower + 2 + i
            g.rput(r, x + 7, f'{sec:.1f}', DIM)
            g.put(r, x + 10, clip(text, w - 1 - (x + 10)),
                  RED if kind == 'fail' else AMBER if text.startswith('CONNECT') else DIM if kind == 'detail' else TEXT,
                  limit=w - 1)
    word, colour = registration_part(node.registration)
    status_line(g, [(1, [(node.port or '--', TEXT), ('  ' + OWNER.get(node.owner, node.owner), TEXT)]),
                    (31, [(f'{node.baud} 8N1' if node.baud else '--', TEXT)]),
                    (47, [('PBX ', DIM), (word, colour)]),
                    (62, [(f'S0={node.auto_answer}', TEXT)])] + badge_field(node, 70), gl)
    keybar(g, active_keys(node), key_labels(bool(of)))
    return g


def render_panel(*args, **kwargs):
    return draw_panel(*args, **kwargs).text()


# --------------------------------------------------------------------------- rack
def rack_lamp_columns(layout, x0):
    """The same pitch at every width: the rack never stretches."""
    order = [n for _, group in GROUPS for n in group] if layout == 'grouped' else list(CLASSIC)
    cols, x = {}, x0
    for n in order:
        cols[n] = x
        x += 4 if n == 'ARQ' else 3
        if layout == 'grouped' and any(n == group[-1] for _, group in GROUPS[:-1]):
            x += 1
    return cols, x


# Idle is READY, the word the single-modem panel uses; the rack said "waiting" (demo finding 9).
STATE_WORD = {'connected': ('ONLINE', LIT), 'idle': ('READY', DIM), 'busy': ('BUSY', AMBER), 'dialing': ('DIALING', AMBER),
              'ringing': ('RING', AMBER), 'failed': ('FAILED', RED), 'starting': ('start', AMBER),
              'stopped': ('off', DIM)}


def rack_counts(nodes):
    count = {}
    for n in nodes:
        count[n.state] = count.get(n.state, 0) + 1
    out = []
    for state, label, colour in (('connected', 'online', TEXT), ('ringing', 'ringing', AMBER),
                                 ('dialing', 'dialing', AMBER), ('busy', 'busy', AMBER), ('failed', 'failed', RED),
                                 ('idle', 'ready', DIM),
                                 ('stopped', 'off', DIM)):
        if count.get(state):
            out.append((f'{count[state]} {label}', colour))
    return out


def rack_columns(w, layout):
    """Column positions for this width: NAME and NUMBER appear when there is room."""
    x = 5
    cols = {}
    if w >= 100:
        cols['name'] = x
        x += 10
    cols['port'] = x
    x += 7
    cols['lamps'], x = rack_lamp_columns(layout, x)
    x += 1
    cols['state'] = x
    x += 10 if w >= 100 else 9
    cols['link'] = x
    x += 21 if w >= 100 else 11
    if w >= 100:
        cols['number'] = x
        x += 14
    cols['time'] = x
    return cols


def short_port(port, width=6):
    """The rack's PORT column is six wide: tcp://127.0.0.1:9100 shows :9100, \\\\.\\pipe\\ElModemSerial2
    shows pipe2, /dev/ttyUSB0 shows USB0; COM3 and anything short stay as they are."""
    port = str(port or '')
    if len(port) <= width:
        return port
    if port.startswith(('tcp://', 'rfc2217://')) and ':' in port.split('//', 1)[1]:
        return (':' + port.rsplit(':', 1)[1])[:width]
    low = port.lower()
    if low.startswith('\\\\.\\pipe\\'):
        name = port[9:]
        digits = len(name) - len(name.rstrip('0123456789'))
        return ('pipe' + name[len(name) - digits:])[:width] if digits or name.lower().startswith('elmodem') else name[-width:]
    if port.startswith('/dev/'):
        name = port[5:]
        for prefix in ('tty', 'cu.'):
            if name.startswith(prefix) and len(name) > width:
                name = name[len(prefix):]
        return name[-width:]
    return port[:width]


def rack_row(g, r, node, cols, now, gl):
    off = node.state == 'stopped'
    base = DIM if off else TEXT
    g.rput(r, 3, str(node.num), base)
    if 'name' in cols:
        g.put(r, cols['name'], node.name, base, limit=cols['port'] - 2)
    g.put(r, cols['port'], short_port(node.port) or '--', base, limit=cols['port'] + 6)
    for name, c in cols['lamps'].items():
        colour = node.lamp_colour(name)
        g.put(r, c, gl['lit'] if colour else gl['dark'], colour or DIM)
    word, colour = STATE_WORD[node.state]
    if node.state == 'ringing' and (node.caller or {}).get('rings'):
        word = f"RING {node.caller['rings']}"
    g.put(r, cols['state'], word, colour, limit=cols['link'] - 1)
    link_end = cols.get('number', cols['time']) - 1
    last = node.history[-1] if node.history else None
    number = ''
    if node.state == 'connected':
        g.put(r, cols['link'], fit_link(node.link, link_end - cols['link']), TEXT, limit=link_end)
        number = node.number
        g.put(r, cols['time'], hms(node.elapsed), TEXT, limit=g.w - 2)
    elif node.state in ('ringing', 'dialing'):
        number = node.number
        if 'number' not in cols:
            g.put(r, cols['link'], number, TEXT, limit=link_end)
    elif node.state == 'failed':
        g.put(r, cols['link'], node.error, RED, limit=g.w - 2)
    elif node.state == 'idle' and last:
        # An idle node has no number, so its last call may run on to the TIME column.
        g.put(r, cols['link'], f"last {when(last.get('wall'), now)}  {last.get('result') or ''}",
              RED if failed(last) else DIM, limit=cols['time'] - 1)
    if number and 'number' in cols:
        g.put(r, cols['number'], number, TEXT, limit=cols['time'] - 2)


def draw_rack(nodes, selected, log, now, w, h, layout='classic'):
    """Every node in fixed order inside one double frame, the selected node's details below a divider, then the
    activity list (outcomes only), the status line and the keys."""
    g, gl = Grid(w, h), glyphs()
    title(g, f'{len(nodes)} nodes', now, rack_counts(nodes))
    cols = rack_columns(w, layout)
    detail = 3 if h >= 22 else 0
    # Rows: title 0, frame 1, heading 2, divider 3, nodes, divider, details, frame bottom, activity rule, at least
    # three activity rows, status h-2, keys h-1.
    room = h - (4 + 1 + detail + 1 + 1 + 3 + 2)
    visible = max(1, min(len(nodes), room))
    first = min(max(0, selected - visible + 1), len(nodes) - visible)
    shown = nodes[first:first + visible]
    top, head = 1, 2
    div = head + 2 + len(shown)
    bottom = div + detail + 1 if detail else div
    frame_rows(g, top, bottom, dividers=(head + 1, div) if detail else (head + 1,))
    g.rput(head, 3, '#', DIM)
    if 'name' in cols:
        g.put(head, cols['name'], 'NAME', DIM)
    g.put(head, cols['port'], 'PORT', DIM)
    for name, c in cols['lamps'].items():
        g.put(head, c, name, DIM)
    g.put(head, cols['state'], 'STATE', DIM)
    g.put(head, cols['link'], 'LINK', DIM)
    if 'number' in cols:
        g.put(head, cols['number'], 'NUMBER', DIM)
    g.put(head, cols['time'], 'TIME', DIM, limit=w - 2)
    if first:
        g.put(head + 1, 4, f' {first} more above ', DIM)
    if first + visible < len(nodes):
        g.put(div, 4, f' {len(nodes) - first - visible} more below ', DIM)
    for i, node in enumerate(shown):
        r = head + 2 + i
        rack_row(g, r, node, cols, now, gl)
        if first + i == selected:
            g.put(r, 1, '>', AMBER)
            g.select(r, gl['dark'])
    # The selected node's details, on the front panel's field columns.
    node = nodes[selected]
    word, colour = registration_part(node.registration)
    call = ''
    if node.state in ACTIVE and node.number:
        call = f'{node.direction} {node.number}'
        if node.state == 'connected':
            call += f"  {kb(node.call.get('chars_received'))}/{kb(node.call.get('chars_sent'))}"
    rows = [[('Node', f"{node.num}  {node.port or '--'}  {OWNER.get(node.owner, node.owner)}", TEXT),
             ('Call', call, TEXT), ('PBX', word, colour)],
            [('Line', f'CONNECT {node.link}' if node.state == 'connected' else '', TEXT),
             ('Since', '', TEXT), ('Open', 'Enter opens the front panel', DIM)]]
    for c, column in zip([c for c in FIELD_COLUMNS[:2] if c + FIELD_WIDTH <= w - 2] if detail else [], rows):
        for i, (label, value, colour) in enumerate(column):
            field(g, div + 1 + i, c, c + 9, label, value, colour, limit=c + FIELD_WIDTH)
    # Activity: outcomes only, newest at the bottom.
    ar = bottom + 1
    if ar <= h - 4:
        rule(g, ar, 0, w - 1, 'ACTIVITY', 'F7 full log')
    numbers = {n.ident: n.num for n in nodes}
    space = max(0, (h - 3) - ar) if ar <= h - 4 else 0
    for i, (wall, who, text, kind) in enumerate(notable(log)[-space:] if space else []):
        r = ar + 1 + i
        if kind == 'fail':
            g.put(r, 0, '!', RED)
        g.put(r, 2, datetime.fromtimestamp(wall).strftime('%H:%M:%S'), DIM)
        g.rput(r, 13, str(numbers.get(who, '?')), TEXT)
        g.put(r, 16, text, RED if kind == 'fail' else AMBER if text.startswith('RING') else TEXT, limit=w - 2)
    registered = sum(1 for n in nodes if n.registration == 'registered')
    answering = sum(1 for n in nodes if n.lamp('AA'))
    status_line(g, [(1, [('PBX ', DIM), (f'{registered}/{len(nodes)} REG', TEXT)]),
                    (24, [('answering ', DIM), (str(answering), TEXT)]),
                    (40, [('Enter ', DIM), (f'opens node {node.num}', TEXT)])] + badge_field(node, 62), gl)
    keybar(g, active_keys(node), key_labels(False))
    return g


def render_rack(*args, **kwargs):
    return draw_rack(*args, **kwargs).text()


# --------------------------------------------------------------------------- lists, help, dialogs
def call_rows(calls, now, number=None):
    """Full-screen call history rows, newest first. ``number`` prefixes each row with its node."""
    rows = []
    for c in reversed(calls):
        bad = failed(c)
        t = Text()
        t.append('! ' if bad else '  ', style=RED)
        if number is not None:
            t.append(f'{number(c)!s:>2} ', style=TEXT)
        t.append(f"{when(c.get('wall'), now):<7}{'IN' if c.get('direction') == 'answer' else 'OUT':<4}", style=DIM)
        t.append(f"{(c.get('number') or '-')[:14]:<15}{(c.get('result') or '-')[:12]:<13}", style=TEXT)
        # 33600/V34/LAPM and 56000/V92/LAPM are 14 cells; [:12] cut them to .../LA (demo finding 7).
        t.append(f"{(short_link(c) or '-')[:16]:<17}", style=TEXT if c.get('connected') else DIM)
        t.append(f"{hms(c.get('duration')) if c.get('connected') else '-':<10}", style=TEXT)
        t.append(why_ended(c), style=RED if bad else DIM)
        rows.append(t)
    return rows


def log_rows(entries, numbers=None):
    """The full event log, oldest first, every kind; housekeeping is dim, failures red with a !."""
    rows = []
    for entry in entries:
        wall, who, text, kind = (tuple(entry) + ('info',))[:4]
        t = Text()
        t.append('! ' if kind == 'fail' else '  ', style=RED)
        t.append(datetime.fromtimestamp(wall).strftime('%H:%M:%S '), style=DIM)
        if numbers is not None:
            t.append(f"{numbers.get(who, '?')!s:>2} ", style=TEXT)
        t.append(text, style=RED if kind == 'fail' else DIM if kind == 'info' else TEXT)
        rows.append(t)
    return rows


def render_list(title_text, rows, now, w, h):
    """F6 call history and F7 event log, full screen; the newest rows that fit."""
    g = Grid(w, h)
    title(g, title_text, now)
    keybar(g, {1, 10}, key_labels(True))
    lines = [g.line(0), Text('')]
    for row in rows[-(h - 3):] if h > 3 else []:
        row = row.copy()
        row.truncate(w, overflow='crop')
        lines.append(row)
    lines += [Text('')] * max(0, h - 1 - len(lines))
    return Text('\n').join(lines[:h - 1] + [g.line(h - 1)])


def help_rows():
    rows = [Text('KEYS', style=AMBER)]
    for key, label, what in (('F1  ?', 'Help', ''), ('F2  D', 'Dial', 'a call from an idle modem nobody holds'),
                             ('F3  A', 'Answer', 'pick up a ringing line now'),
                             ('F4  B', 'Busy', 'busy-out (ATH1): callers get busy; again releases'),
                             ('F5  T', 'Term', 'type AT commands to this modem'),
                             ('F6  C', 'Calls', 'call history'), ('F7  L', 'Log', 'event log'),
                             ('F8  S', 'Setup', 'settings, connection, telephony, display'),
                             ('F9  H', 'Hangup', 'asks first'), ('F10 Esc', 'Quit', 'or back to the rack'),
                             ('P', 'Power', 'switch the modem on or off'), ('N', 'New', 'add a modem'),
                             ('Up Dn 1-9', 'Select', 'a node in the rack'),
                             ('Enter', 'Open', "the node's front panel"), ('Left Right', 'Flip', 'previous or next node')):
        rows.append(Text.assemble((f'{key:<11}', AMBER), (f'{label:<8}', TEXT), (what, DIM)))
    rows.append(Text(''))
    rows.append(Text('LAMPS', style=AMBER))
    for a, b in zip(CLASSIC[:6], CLASSIC[6:]):
        rows.append(Text.assemble((f'{a:<4}', TEXT), (f'{LAMP_HELP[a]:<30}', DIM), (f'{b:<4}', TEXT),
                                  (LAMP_HELP[b], DIM)))
    rows.append(Text('A modem that is switched off has a dark panel.', style=DIM))
    rows.append(Text(''))
    rows.append(Text('BADGES (bottom line)', style=AMBER))
    for word, what in (('RESTART', 'a setting that only takes effect when the modem restarts (P twice) has changed'),
                       ('STALE', 'the modem has not taken up the latest el-modem.toml yet'),
                       ('PENDING', 'a saved value waits behind your own AT change: ATZ takes it, AT&W keeps yours'),
                       ('UNSAVED', 'AT changes not saved with AT&W; a restart or ATZ undoes them')):
        rows.append(Text.assemble((f'{word:<11}', AMBER), (what, DIM)))
    return rows


def frame(title_text, rows, width):
    """A dialog's double-line frame (plain ASCII in the fallback)."""
    if ascii_mode():
        tl, tr, bl, br, h, v = '+', '+', '+', '+', '=', '|'
    else:
        tl, tr, bl, br, h, v = '╔', '╗', '╚', '╝', '═', '║'
    inner = width - 4
    top = Text.assemble((tl + h + ' ', DIM), (title_text, AMBER), (' ', DIM))
    top.append(h * max(0, width - 1 - top.cell_len) + tr, style=DIM)
    out = [top]
    for row in rows:
        row = row.copy() if isinstance(row, Text) else Text(str(row), style=TEXT)
        row.truncate(inner, overflow='crop')
        row.pad_right(inner - row.cell_len)
        out.append(Text.assemble((v + ' ', DIM)) + row + Text.assemble((' ' + v, DIM)))
    out.append(Text(bl + h * (width - 2) + br, style=DIM))
    return Text('\n').join(out)


def draw_welcome(now, w, h):
    """No modem yet: one line of instruction, the same title and key bar as every other screen."""
    g = Grid(w, h)
    title(g, '', now)
    g.put(3, 2, 'No modem yet.', TEXT)
    g.put(5, 2, 'Press N to add one.', AMBER)
    g.put(6, 2, 'It gets the next free serial port and its own extension.', DIM, limit=w - 2)
    keybar(g, {1, 10})
    return g


def render_welcome(now, w, h):
    return draw_welcome(now, w, h).text()
