"""The modem's serial port over the network, with its signals: Telnet with the COM port option (RFC 2217).

``Rfc2217Serial`` listens on a TCP port and one client at a time is the terminal, as with ``TcpSerial``. The one
connection carries the data, the speed and character format, DTR, RTS and BREAK from the terminal, and DCD, RI, DSR,
CTS and BREAK to it. A plain Telnet client works too; it has DTR and RTS on for as long as it is connected.

The interface is that of the other backends with modem control (``DriverSerial``, ``PipeSerial``). ``TelnetPort`` is
the protocol alone, without a socket: bytes in, data and replies out.

A client that disconnects is a cable pulled: DTR drops. One that vanishes without a word (a crash, a lost network)
is noticed too; how long that takes follows the round trip measured on the connection (see ``GIVE_UP_TIMEOUTS``).

RFC 2217 has no password and no encryption. Whoever reaches the port has the modem and its phone line, so it
listens on this computer only unless the settings say otherwise.
"""
from collections import deque
from itertools import islice
import math
import select
import socket
import struct
import sys
import time

from serial_port import SERIAL_TCP_BUFFER, TcpSerial, small_buffers

IAC, DONT, DO, WONT, WILL, SB, SE = 255, 254, 253, 252, 251, 250, 240
DM, BRK, AYT = 242, 243, 246
BINARY, ECHO, SGA, TIMING_MARK, COM_PORT = 0, 1, 3, 6, 44

(SIGNATURE, BAUDRATE, DATASIZE, PARITY, STOPSIZE, CONTROL, LINESTATE, MODEMSTATE, SUSPEND, RESUME,
 LINESTATE_MASK, MODEMSTATE_MASK, PURGE) = range(13)
FROM_SERVER = 100                       # what the modem's side adds to every COM port command it sends
LINE_BREAK = 0x10                       # NOTIFY-LINESTATE: BREAK detected
CTS_LINE, DSR_LINE, RI_LINE, DCD_LINE = 0x10, 0x20, 0x40, 0x80      # NOTIFY-MODEMSTATE; the low four bits are changes

NO_PARITY = 1
_PARITY = {0: 2, 1: 3, 2: 4, 3: 5}      # V.250 +ICF odd, even, mark, space -> RFC 2217
_FORMATS = {1: (8, 2, False), 2: (8, 1, True), 3: (8, 1, False),
            4: (7, 2, False), 5: (7, 1, True), 6: (7, 1, False)}    # V.250 +ICF: data bits, stop bits, parity

MAX_SUBOPTION = 1024                    # the longest real one is a program's signature
OUTPUT_LIMIT = 65536                    # as the other serial backends
CTS_BACKLOG_BITS = 40960                # as the other serial backends
DROP, BREAK, END = 'DTR off', 'BREAK', 'end of what came before a DTR drop'       # in line with the data they follow


class TelnetPort:
    """One client's Telnet and COM port state. ``feed()`` takes what the socket brought and hands the data in it to
    ``port.client_data()``, in order with what else the client asks for; the answers collect in ``replies``."""

    def __init__(self, port):
        self.port = port                # the modem's side: see the methods Rfc2217Serial has for it
        self.replies = bytearray()
        self.spoke_telnet = False       # a raw TCP client never does
        self.mark_answered = False
        self.synch = False              # urgent data is on its way: data before its mark is not wanted (RFC 854)
        self.modemstate_mask, self.linestate_mask = 255, 0          # RFC 2217 defaults
        self.sent_lines = None
        self._state = 'data'
        self._command = 0
        self.marks = 0                                              # asked for and not answered yet
        self._sub = bytearray()
        self._after_cr = False
        self._us, self._him = set(), set()                          # options in force on each side
        # What the modem's side wants, offered at once: a character-at-a-time terminal the modem echoes for.
        self._asked_us, self._asked_him = {BINARY, SGA, ECHO}, {BINARY, SGA, COM_PORT}
        for option in sorted(self._asked_us):
            self.replies += bytes((IAC, WILL, option))
        for option in sorted(self._asked_him):
            self.replies += bytes((IAC, DO, option))

    @property
    def com_port(self):
        return COM_PORT in self._him or COM_PORT in self._us

    def encode(self, data):
        """Data as it goes to the client: 255 doubled, and a bare CR marked as one unless the client takes binary."""
        data = bytes(data).replace(b"\xff", b"\xff\xff")
        if BINARY not in self._us and b"\r" in data:
            data = data.replace(b"\r", b"\r\0").replace(b"\r\0\n", b"\r\n")
        return data

    def sent_of(self, data, octets):
        """How many bytes of ``data`` the first ``octets`` of its encoding hold, a half-sent one counted, and what
        is left of that one."""
        for i, byte in enumerate(data):
            if octets <= 0:
                return i, b""
            pair = byte == IAC or byte == 13 and BINARY not in self._us and data[i + 1:i + 2] != b"\n"
            if pair and octets == 1:
                return i + 1, b"\xff" if byte == IAC else b"\0"
            octets -= 1 + pair
        return len(data), b""

    def ask_mark(self):
        """Every Telnet program answers this, with yes or with no, when it has sent all it sent before (RFC 860)."""
        self.marks += 1
        self.replies += bytes((IAC, DO, TIMING_MARK))

    def notify_lines(self, lines):
        """Tell the client about DCD, RI, DSR and CTS (bits as in NOTIFY-MODEMSTATE) when one it asked for changed."""
        if not self.com_port or lines == self.sent_lines:
            return
        first = self.sent_lines is None
        changed = 0xF0 if first else lines ^ self.sent_lines
        # The low bits say what changed. For RI that is strictly the end of a ring, but ser2net passes on only what
        # has one of these bits, and its users would never see a ring begin.
        deltas = 0 if first else changed >> 4
        self.sent_lines = lines
        if (changed | deltas) & self.modemstate_mask:
            self._com(MODEMSTATE, bytes(((lines | deltas) & self.modemstate_mask,)))

    def notify_break(self):
        """False when the client did not ask to be told of BREAK."""
        if not (self.com_port and self.linestate_mask & LINE_BREAK):
            return False
        self._com(LINESTATE, bytes((LINE_BREAK,)))
        return True

    def ask_pause(self, pause):
        if self.com_port:
            self._com(SUSPEND if pause else RESUME)

    def _com(self, command, value=b""):
        self.replies += (bytes((IAC, SB, COM_PORT, command + FROM_SERVER)) + bytes(value).replace(b"\xff", b"\xff\xff")
                         + bytes((IAC, SE)))

    # ----- from the client -----

    def feed(self, chunk):
        i, size = 0, len(chunk)
        while i < size:
            if self._state == 'data':
                stop = chunk.find(IAC, i)
                stop = size if stop < 0 else stop
                self._take_data(chunk[i:stop])
                i = stop + 1
                if stop < size:
                    self._state = 'iac'
                continue
            byte = chunk[i]
            i += 1
            if self._state == 'iac':
                self._take_command(byte)
            elif self._state == 'option':
                self._state = 'data'
                self._negotiate(self._command, byte)
            elif self._state == 'sub':
                if byte == IAC:
                    self._state = 'sub-iac'
                elif len(self._sub) <= MAX_SUBOPTION:
                    self._sub.append(byte)
            else:                                                   # sub-iac
                if byte == IAC:
                    self._state = 'sub'
                    if len(self._sub) <= MAX_SUBOPTION:
                        self._sub.append(IAC)
                elif byte == SE:
                    self._state = 'data'
                    if len(self._sub) <= MAX_SUBOPTION:
                        self._suboption(bytes(self._sub))
                else:                                               # never ended: this is the next command
                    self._take_command(byte)

    def _take_data(self, piece):
        if not piece:
            return
        if BINARY in self._him:
            self._after_cr = False
        else:
            if self._after_cr and piece[0] == 0:
                piece = piece[1:]
                self._after_cr = False
                if not piece:
                    return
            self._after_cr = piece[-1] == 13
            piece = piece.replace(b"\r\0", b"\r")
        if not self.synch:
            self.port.client_data(piece)

    def _take_command(self, byte):
        self._state = 'data'
        if byte == IAC:
            self._after_cr = False
            if not self.synch:
                self.port.client_data(b"\xff")
            return
        self.spoke_telnet = True
        if byte in (WILL, WONT, DO, DONT):
            self._command, self._state = byte, 'option'
        elif byte == SB:
            self._sub.clear()
            self._state = 'sub'
        elif byte == DM:
            self.synch = False
        elif byte == BRK:
            self.port.client_break()
        elif byte == AYT:
            self.replies += b"\r\n[EL-MODEM]\r\n"

    def _negotiate(self, command, option):
        """RFC 854/1143: answer a request that changes something, never an answer or a repeat."""
        ours = command in (DO, DONT)
        wanted = command in (DO, WILL)
        if option == TIMING_MARK:
            if ours:
                if wanted:
                    self.replies += bytes((IAC, WILL, TIMING_MARK))
            else:
                self.mark_answered = True
                self.marks = max(0, self.marks - 1)
                self.port.client_mark()
            return
        active, asked = (self._us, self._asked_us) if ours else (self._him, self._asked_him)
        yes, no = (WILL, WONT) if ours else (DO, DONT)
        answers_us = option in asked
        asked.discard(option)
        had_com_port = self.com_port
        if wanted:
            if option not in ((BINARY, SGA, ECHO, COM_PORT) if ours else (BINARY, SGA, COM_PORT)):
                self.replies += bytes((IAC, no, option))
                return
            if option not in active:
                active.add(option)
                if not answers_us:
                    self.replies += bytes((IAC, yes, option))
        elif option in active:
            active.discard(option)
            self.replies += bytes((IAC, no, option))
        if self.com_port and not had_com_port:
            self.port.client_has_com_port()
        elif had_com_port and not self.com_port:
            self.sent_lines = None
            self.modemstate_mask, self.linestate_mask = 255, 0
            self.port.client_without_com_port()

    def _suboption(self, sub):
        if len(sub) < 2 or sub[0] != COM_PORT or not self.com_port:
            return
        command, value = sub[1], sub[2:]
        if command == SIGNATURE:
            if not value:
                self._com(SIGNATURE, b"EL-MODEM")
        elif command == BAUDRATE:
            if len(value) == 4:
                self._com(BAUDRATE, struct.pack('>I', self.port.client_baud(struct.unpack('>I', value)[0])))
        elif command == SUSPEND:
            self.port.client_pause(True)
        elif command == RESUME:
            self.port.client_pause(False)
        elif len(value) != 1:
            return
        elif command in (DATASIZE, PARITY, STOPSIZE):
            self._com(command, bytes((self.port.client_format(command, value[0]),)))
        elif command == CONTROL:
            answer = self.port.client_control(value[0])
            if answer is not None:
                self._com(CONTROL, bytes((answer,)))
        elif command == LINESTATE_MASK:
            self.linestate_mask = value[0]
            self._com(LINESTATE_MASK, value)
        elif command == MODEMSTATE_MASK:
            self.modemstate_mask = value[0]
            self._com(MODEMSTATE_MASK, value)
            self.sent_lines = None                                  # what it asks for now, it gets now
        elif command == PURGE:
            if value[0] in (1, 2, 3):
                self.port.client_purge(received=bool(value[0] & 1), sent=bool(value[0] & 2))
                self._com(PURGE, value)


class RoundTrip:
    """RFC 6298: how long an answer on this connection can take, from the ones measured on it."""
    FLOOR = 1.0                         # RFC 6298 (2.4); also its value before the first measurement (2.1)

    def __init__(self):
        self.mean = self.spread = None

    def measured(self, seconds):
        if self.mean is None:
            self.mean, self.spread = seconds, seconds / 2
        else:
            self.spread += (abs(self.mean - seconds) - self.spread) / 4
            self.mean += (seconds - self.mean) / 8

    def timeout(self):
        return self.FLOOR if self.mean is None else max(self.FLOOR, self.mean + 4 * self.spread)


# TCP repeats what is not acknowledged after 1, 2, 4 ... timeouts and RFC 1122 (4.2.3.5) has it go on for at least 100
# seconds before the connection counts as lost: seven tries, 127 timeouts. The timeout is the connection's own.
GIVE_UP_TIMEOUTS = 2 ** 7 - 1
KEEPALIVE_PROBES = 7


def _keep_alive(sock, seconds):
    """Have the system end a connection whose other end answers nothing at all for about this long. A program that is
    only stopped, or does not read, is left alone: its system still answers."""
    step = max(1, math.ceil(seconds / (KEEPALIVE_PROBES + 1)))
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
               (socket.IPPROTO_TCP, getattr(socket, 'TCP_KEEPIDLE', getattr(socket, 'TCP_KEEPALIVE', None)), step),
               (socket.IPPROTO_TCP, getattr(socket, 'TCP_KEEPINTVL', None), step),
               (socket.IPPROTO_TCP, getattr(socket, 'TCP_KEEPCNT', None), KEEPALIVE_PROBES)]
    if sys.platform == 'darwin':
        options.append((socket.IPPROTO_TCP, 0x80, math.ceil(seconds)))      # TCP_RXT_CONNDROPTIME: with data on its way
    for level, option, value in options:
        if option is not None:
            try:
                sock.setsockopt(level, option, value)
            except OSError:
                pass


def _unanswered_for(sock):
    """Linux: seconds since the other system acknowledged anything while it owes that, else 0. Keepalive says nothing
    while data waits for its acknowledgement, and Linux goes on repeating that for a quarter of an hour."""
    if not sys.platform.startswith('linux'):
        return 0.0
    try:
        info = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 60)
    except OSError:
        return 0.0
    if len(info) < 60 or not info[2] or not struct.unpack_from('=I', info, 24)[0]:     # retransmits, unacked
        return 0.0
    return struct.unpack_from('=I', info, 56)[0] / 1000                                # last_ack_recv, ms


class Rfc2217Serial:
    supports_modem_control = True
    terminal_kind = "TCP"
    signals_in_line = True              # service() gives DTR and BREAK their place among the data
    terminal_is_internal = True         # the dashboard's own terminal goes through terminal_read/terminal_write

    def __init__(self, host="127.0.0.1", port=9100, baud=115200):
        self.name = f"rfc2217://{host}:{port}"
        self._srv = small_buffers(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        try:
            self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._srv.bind((host, port))
            self._srv.listen(1)
            self._srv.setblocking(False)
        except BaseException:
            self._srv.close()
            raise
        self._conn = self._telnet = None
        self._own_baud = self._baud = int(baud)
        self._own_format = self._format = (8, NO_PARITY, 1)         # data bits, parity, stop bits
        self._lines = 0
        self._ready = False
        self._gate_rts = False
        self._hold_input = self._sent_as_data = False
        self._ends_data = (DROP,)
        self._terminal_discarded = False
        self._terminal = None                                       # (input, output) while the dashboard has the port
        self._breaks = 0
        self._reset_client()

    def _reset_client(self):
        """What belongs to one client: the next one finds the port as the modem has it."""
        self._in = deque()              # data, DROP, BREAK and END in the order they came
        self._out, self._wire = bytearray(), bytearray()        # data; what goes before any more of it
        self._told_hold = False
        self._dtr = self._rts = True
        self._paused = self._break_on = False
        self._flow = {False: 1, True: 14}                           # SET-CONTROL flow values: both ways, inbound
        self._baud, self._format = self._own_baud, self._own_format
        self._trip = RoundTrip()
        self._mark_sent = None
        # Of a call that ended: how much output goes out before the client is asked for a mark (None: asked, or no need),
        # and the answers still to come. Until then what it sends is that call's data.
        self._told = False              # the modem has said what it had to say about that
        self._mark_at, self._stale_marks = None, 0
        self._heard = self._checked = time.monotonic()

    def address(self):
        return self._srv.getsockname()

    # ----- what the client asks for (TelnetPort calls these) -----

    def client_data(self, data):
        if self._stale_marks or self._mark_at is not None:
            return
        if self._in and isinstance(self._in[-1], bytearray):
            self._in[-1].extend(self._bits(data))
        else:
            self._in.append(bytearray(self._bits(data)))

    def _in_size(self):
        """What the client has sent that the modem has not taken, a signal counted as the bytes that carried it."""
        return sum(len(item) if isinstance(item, bytearray) else 7 for item in self._in)

    def client_has_com_port(self):
        self._told_hold = False
        self._tell_state()

    def client_without_com_port(self):
        """A plain Telnet client from now on: it has no way left to raise a line or to end a pause."""
        self._dtr = self._rts = True
        self._paused = self._break_on = False

    def client_mark(self):
        self._stale_marks = max(0, self._stale_marks - 1)

    def _signal(self, signal):
        self._in.append(signal)
        if signal in self._ends_data:                               # what follows was sent as commands
            self._mark_at, self._stale_marks = None, 0

    def client_break(self):
        self._signal(BREAK)

    def client_baud(self, baud):
        if baud in TcpSerial._DTE_BAUD_RATES:
            self._baud = baud
        return self._baud

    def client_format(self, command, value):
        """One part of the character format; an unknown one, or 0, only asks."""
        part = {DATASIZE: 0, PARITY: 1, STOPSIZE: 2}[command]
        if value in {DATASIZE: (7, 8), PARITY: (1, 2, 3, 4, 5), STOPSIZE: (1, 2)}[command]:
            chosen = list(self._format)
            chosen[part] = value
            self._format = tuple(chosen)
        return self._format[part]

    def client_control(self, value):
        if value in (1, 2, 3):
            self._flow = {False: value, True: value + 13}
        elif value in (14, 15, 16):
            self._flow[True] = value
        elif value in (5, 6):
            if value == 5 and not self._break_on:
                self.client_break()
            self._break_on = value == 5
        elif value in (8, 9):
            if self._dtr and value == 9:
                self._signal(DROP)
            self._dtr = value == 8
        elif value in (11, 12):
            self._rts = value == 11
        elif value not in (0, 4, 7, 10, 13, 17, 18, 19):
            return None
        if value in (0, 1, 2, 3, 17, 19):
            return self._flow[False]
        if value in (13, 14, 15, 16, 18):
            return self._flow[True]
        if value in (4, 5, 6):
            return 5 if self._break_on else 6
        if value in (7, 8, 9):
            return 8 if self._dtr else 9
        return 11 if self._rts else 12

    def client_pause(self, paused):
        self._paused = paused
        self._mark_sent = None                                      # its answer would measure the pause

    def client_purge(self, received, sent):
        if received:
            self._out.clear()
        if sent:                                                    # the data, not the signals among it
            self._in = deque(item for item in self._in if not isinstance(item, bytearray))

    # ----- the port's lines -----

    def client_present(self):
        """The terminal holds DTR."""
        return self._terminal is not None or bool(self._conn and self._dtr)

    def terminal_present(self):
        return self._conn is not None

    def signals(self):
        inside = self._terminal is not None
        return dict(TR=self.client_present(), RTS=inside or bool(self._conn and self._rts),
                    CTS=bool(self._lines & CTS_LINE))

    def update_lines(self, carrier, ring, ready, hardware, backlog=0, *, rts_flow=None, cts_flow=None, dsr=None):
        self._gate_rts = bool(hardware or rts_flow)
        cts = ready and (not (hardware or cts_flow) or backlog < CTS_BACKLOG_BITS)
        self._lines = ((DCD_LINE if carrier else 0) | (RI_LINE if ring else 0) | (CTS_LINE if cts else 0)
                       | (DSR_LINE if (ready if dsr is None else dsr) else 0))
        self._flush()

    def _tell_state(self):
        """The lines, and whether to pause, as they are now. A client that does not take what it was told already gets
        the latest state when it does, not every change in between."""
        if self._wire or self._telnet.replies:
            return
        lines = self._lines
        if self._mark_at is not None and not (self._told and self._out and not self._may_send()):
            # DCD off tells of the end too, and a program can act on it: not before the mark. Only where RTS holds the
            # mark up with the words it goes with, DCD does not wait: who takes no answer sends no command.
            lines |= (self._telnet.sent_lines or 0) & DCD_LINE
        self._telnet.notify_lines(lines)
        if self._hold_input != self._told_hold and self._telnet.com_port:
            self._told_hold = self._hold_input
            self._telnet.ask_pause(self._hold_input)

    def hold_input(self, hold, data_mode=True, *, dtr_ends_it=True, break_ends_it=False, call_up=False):
        """Make the terminal wait. Programs on a network port often do not look at CTS, so the client is also asked to
        pause, and what it sends anyway stays here up to one small buffer; then its own writes block. DTR and
        RTS that arrive meanwhile count at once; BREAK keeps its place behind the data. ``dtr_ends_it`` and
        ``break_ends_it``: such a signal leads to command mode, as the modem is set now."""
        if not data_mode:
            self.data_mode_over(call_up)
        self._sent_as_data = data_mode
        if data_mode:                                               # when the call has ended it is too late to ask
            self._ends_data = (DROP,) * dtr_ends_it + (BREAK,) * break_ends_it
            self._mark_at, self._stale_marks = None, 0              # a next call takes data
        if hold != self._hold_input:
            self._hold_input = hold
            self._flush()

    def data_mode_over(self, call_up=False):
        """What was sent as data must not be read as commands. When the call ended, call this before the client is
        told: what it sent before it could know is still on its way, and here everything ahead of its answer to a
        timing mark counts as that. The mark leaves together with what tells it, also when RTS or a pause holds that
        up. After an escape (``call_up``) commands can follow at once."""
        if not self._sent_as_data:
            return
        self._sent_as_data = False
        if self._drop_data(self._ends_data):
            return
        if self._terminal is not None:
            self._terminal[0].clear()
            self._terminal_discarded = True
        if call_up or self._conn is None:
            return
        if self._trip.mean is not None:                             # it answers marks
            self._mark_at, self._told = len(self._out), False
            return
        self._stale_marks = 1                                       # for others, at least what is here already
        room = self._conn.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        while self._stale_marks and self._conn is not None and room > 0:
            if not select.select([self._conn], [], [], 0)[0]:
                break
            room -= 4096
            self._receive()
        self._stale_marks = 0

    def client_told(self):
        """The modem has written what it says about the end of a call, or it is set to say nothing (ATQ1)."""
        if self._mark_at is not None:
            self._told = True
            self._flush()

    def _drop_data(self, ends):
        """Drop what waits as data, up to one of the signals ``ends``: what follows that was sent as commands. True
        when there is one."""
        waiting, self._in = self._in, deque()
        while waiting and waiting[0] not in ends:
            item = waiting.popleft()
            if not isinstance(item, bytearray):
                self._in.append(item)
        ended = bool(waiting)
        if ended and waiting[0] == END:
            waiting.popleft()
        self._in += waiting
        return ended

    def discard_input(self):
        """DTR dropped and took the call or its data mode with it. What the client sent before that and the modem had
        no room for was data; now it would be read as commands."""
        if END in self._in:
            self._drop_data((END,))
        self.expect_commands()

    def expect_commands(self):
        """A signal from the terminal led to command mode: what the terminal sent after it was meant for that."""
        self._sent_as_data = False

    def take_break_events(self):
        count, self._breaks = self._breaks, 0
        return count

    def send_break(self, duration_ms=250):
        """The protocol says that there was a BREAK, not how long. False when the client did not ask to be told."""
        if self._telnet is None or len(self._wire) >= OUTPUT_LIMIT or not self._telnet.notify_break():
            return False
        self._flush()
        return True

    # ----- speed and character format -----

    def supported_dte_baud_rates(self):
        return TcpSerial._DTE_BAUD_RATES

    def get_dte_baud(self):
        return self._baud

    def set_dte_baud(self, baud):
        if isinstance(baud, bool) or baud not in TcpSerial._DTE_BAUD_RATES:
            return False
        self._own_baud = self._baud = int(baud)
        return True

    def supported_dte_character_formats(self):
        return (1, 2, 3, 4, 5, 6), (0, 1, 2, 3)

    def get_dte_character_format(self):
        bits, parity, stops = self._format
        code = next((c for c, f in _FORMATS.items() if f == (bits, stops, parity != NO_PARITY)), None)
        if code is None:
            return None
        return code, next((p for p, value in _PARITY.items() if value == parity), 1)

    def set_dte_character_format(self, format_code, parity_code):
        if format_code not in _FORMATS or parity_code not in _PARITY:
            return False
        bits, stops, parity = _FORMATS[format_code]
        self._own_format = self._format = (bits, _PARITY[parity_code] if parity else NO_PARITY, stops)
        return True

    def _bits(self, data):
        """Seven data bits carry seven: the eighth is lost, as on a cable."""
        return data if self._format[0] == 8 else bytes(b & 0x7F for b in data)

    # ----- the event loop's side -----

    def changes_wake(self):
        return not self._in and self._terminal is None      # what has come is handed on one thing a pass

    def fds(self):
        if self._conn is None or self._in_size() >= SERIAL_TCP_BUFFER or len(self._wire) >= OUTPUT_LIMIT:
            return [self._srv]
        return [self._srv, self._conn]

    def write_fds(self):
        """RFC 2217: a client that asked for a pause gets nothing at all, neither data nor commands."""
        return [self._conn] if self._conn is not None and not self._paused and (self._wire or self._may_send()) else []

    def _may_send(self):
        return bool(self._out) and (self._rts or not self._gate_rts)

    def service(self, readable, writable=()):
        if self._srv in readable and (self._conn is not None or not self._in):      # the last client's data first
            self._accept()
        elif self._conn is not None and self._conn in readable:
            self._receive()
        if self._conn is not None:
            self._watch_connection()
        if self._conn is not None:
            self._flush()
        if self._terminal is not None and not self._in:             # an earlier program's input and DTR drop first
            if self._hold_input:
                return b"", False
            data = bytes(self._terminal[0][:4096])
            del self._terminal[0][:4096]
            return data, False
        # The modem acts on a signal before it looks at the data that comes with it, so the two never come together:
        # what came before the signal goes in this pass, the signal in a later one.
        hold = self._hold_input
        if hold and DROP in self._in:                               # but a held-up sender can always hang up
            drop = self._in.index(DROP)
            if self._sent_as_data and not any(item in self._ends_data for item in islice(self._in, drop)):
                self._in[drop] = END
                return b"", True
            hold = False                    # commands before it can change what it does; it is one buffer at most
        while self._in and self._in[0] == END:
            self._in.popleft()
        if not self._in:
            return b"", False
        if self._in[0] == DROP:
            self._in.popleft()
            return b"", True
        if hold and self._conn is not None:
            return b"", False
        if self._in[0] == BREAK:
            self._in.popleft()
            self._breaks += 1
            return b"", False
        return bytes(self._in.popleft()), False

    def _accept(self):
        try:
            conn, _ = self._srv.accept()
        except OSError:
            return
        if self._conn is not None or self._terminal is not None:    # the port is in use
            conn.close()
            return
        try:
            small_buffers(conn)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_OOBINLINE, 1)      # a Telnet Synch ends in urgent data
            conn.setblocking(False)
        except OSError:                                             # gone again already
            conn.close()
            return
        self._reset_client()
        self._conn, self._telnet = conn, TelnetPort(self)
        _keep_alive(conn, self.give_up_after())

    def _receive(self):
        try:
            # Not on Windows, which says nothing about urgent data that stays in line.
            self._telnet.synch = self._telnet.synch or bool(select.select([], [], [self._conn], 0)[2])
            chunk = self._conn.recv(4096)
        except BlockingIOError:
            return
        except OSError:
            chunk = b""
        if not chunk:
            self._close_conn()
            return
        self._heard = time.monotonic()
        self._telnet.feed(chunk)

    def give_up_after(self):
        """Seconds without any sign of the client's system after which the connection counts as lost."""
        return self._trip.timeout() * GIVE_UP_TIMEOUTS

    def _watch_connection(self):
        telnet, now = self._telnet, time.monotonic()
        if telnet.mark_answered:
            telnet.mark_answered = False
            if self._mark_sent is not None:
                self._trip.measured(now - self._mark_sent)
                self._mark_sent = None
                _keep_alive(self._conn, self.give_up_after())
        quiet = self.give_up_after() / (KEEPALIVE_PROBES + 1)
        due = self._trip.mean is None or now - self._heard >= quiet
        if due and telnet.spoke_telnet and not self._paused and self._mark_sent is None and not telnet.marks:
            self._mark_sent = self._heard = now
            telnet.ask_mark()
        if now - self._checked >= self._trip.timeout():
            self._checked = now
            if _unanswered_for(self._conn) >= self.give_up_after():
                self._close_conn()

    def _flush(self):
        """What waits as data stays data until the socket takes it, so a purge can still drop it and a BREAK still
        pass it."""
        while self._conn is not None:
            self._tell_state()
            self._wire += self._telnet.replies
            self._telnet.replies.clear()
            if self._paused:
                if len(self._wire) >= OUTPUT_LIMIT:                 # it asks and asks and wants no answer
                    self._close_conn()
                return
            if self._mark_at is not None:
                self._mark_at = min(self._mark_at, len(self._out))          # some may have been purged
                if self._mark_at == 0 and (self._may_send() or self._told and not self._out):
                    self._mark_at = None
                    self._telnet.ask_mark()
                    self._stale_marks = self._telnet.marks
                    continue
            size = 4096 if self._mark_at is None else min(4096, self._mark_at)
            data = b"" if self._wire or not self._may_send() else self._bits(bytes(self._out[:size]))
            if not self._wire and not data:
                return
            try:
                sent = self._conn.send(self._wire or self._telnet.encode(data))
            except BlockingIOError:
                return
            except OSError:
                self._close_conn()
                return
            if data:
                taken, rest = self._telnet.sent_of(data, sent)
                del self._out[:taken]
                if self._mark_at is not None:
                    self._mark_at -= taken
                self._wire += rest
            else:
                del self._wire[:sent]

    def _close_conn(self):
        try:
            self._conn.close()
        except OSError:
            pass
        self._conn = self._telnet = None
        arrived, dtr = self._in, self._dtr
        self._reset_client()
        self._in = arrived                                          # it came before the end: the modem still gets it
        if dtr:
            self._in.append(DROP)

    def write(self, data):
        if self._terminal is not None:
            if len(self._terminal[1]) + len(data) > OUTPUT_LIMIT:
                raise BufferError("terminal output queue exhausted")
            self._terminal[1].extend(data)
            return
        if self._conn is None:
            return
        if len(self._out) + len(data) > OUTPUT_LIMIT:
            raise BufferError("serial transmit queue exhausted")
        self._out += data
        self._flush()

    def output_pending(self):
        return len(self._out)

    def discard_output(self):
        self._out.clear()
        return True

    def place_break_before_pending_output(self):
        """``send_break`` goes out ahead of the data still here."""
        return True

    # ----- the dashboard's terminal -----

    def open_terminal(self):
        if self._conn is not None:
            raise ValueError("serial port is owned by an external application")
        if self._terminal is not None:
            raise ValueError("terminal already open")
        self._terminal = (bytearray(), bytearray())
        self._terminal_discarded = False
        return self

    def terminal_write(self, data):
        if self._terminal is None:
            raise ValueError("terminal does not own modem")
        if len(self._terminal[0]) + len(data) > OUTPUT_LIMIT:
            raise BufferError("terminal input queue full")
        self._terminal[0].extend(data)

    def take_terminal_discard(self):
        """True once after a call ended with terminal input still waiting: what waits elsewhere goes as well."""
        discarded, self._terminal_discarded = self._terminal_discarded, False
        return discarded

    def terminal_read(self, limit=4096):
        if self._terminal is None:
            return b""
        data = bytes(self._terminal[1][:limit])
        del self._terminal[1][:limit]
        return data

    def release_terminal(self, _handle=None):
        if self._terminal is not None:                              # a program closed the port: DTR falls
            self._in.extend((bytearray(self._terminal[0]), DROP))
            self._terminal = None

    def close(self):
        if self._conn is not None:
            self._lines = 0                                         # as a modem switched off
            self._flush()
            if self._conn is not None:
                self._close_conn()
        self._srv.close()
