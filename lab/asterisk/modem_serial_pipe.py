"""Named-pipe serial backend for the El-Modem virtual-COM driver.

``PipeSerial`` is the counterpart to ``ComSerial`` when El-Modem is reached
through our own UMDF2 virtual-COM driver instead of a physical modem or a
third-party virtual COM pair. Terminals (PuTTY, ZOC, SyncTerm, TTerm,
Terminate) open the COM port the driver presents; the driver brokers between
that port and this pipe. El-Modem creates the pipe as the **server** and the
driver connects as a **client**.

The pipe speaks protocol version 2 (packaging/windows-driver/PROTOCOL.md): a
message-mode pipe whose messages carry data *and* the full RS-232 interface of
an external modem, in both directions:

* DTE -> modem: DTR, RTS, BREAK, the line settings, and whether an
  application has the port open. A DTR drop is reported by ``service()`` as
  ``dropped``, exactly like ``ComSerial``, so ``&D0..&D3`` act on it.
* Modem -> DTE: DCD, DSR, CTS, RI from ``update_lines()``, and BREAK from
  ``send_break()``. ``&K3`` works as on hardware: output is held while the
  terminal's RTS is low, and CTS drops while the transmit backlog is high.

Nothing is reported that the link did not carry: before the driver connects
and completes HELLO, DTR/RTS read low and the terminal is unknown.

Security: the driver runs inside ``WUDFHost.exe`` (LOCAL SERVICE) while
El-Modem runs unprivileged in the interactive session, so the pipe is created
with an explicit DACL granting read/write to Authenticated Users.

Reconnection: the driver retries ``CreateFile`` every 100 ms, so the server
recreates its instance each time the client goes away. A fresh instance per
cycle avoids reusing an instance whose overlapped ``ConnectNamedPipe`` was
cancelled. The driver going away is a cable pulled: DTR drops.

Interface matches ``modem_serial_com.ComSerial``: ``fds()``/``write_fds()``
return the socket-pair wake end (a pipe handle cannot be watched by
``select()``), ``service(readable, writable)`` returns ``(data, dropped)``,
``write(data)`` queues output.
"""
import ctypes
import os
import queue
import re
import socket
import struct
import sys
import threading
import time
from ctypes import wintypes

# Defined here rather than imported. These were taken from modem_serial_com,
# which is not part of this tree, so the public preview exported a module that
# could not be imported at all. modem_supervisor reuses them from here.
BAUD_MINIMUM = 300
BAUD_MAXIMUM = 921600


def check_baud(baud):
    """Validate a serial baud rate. Accepts ints and digit strings."""
    if isinstance(baud, bool):
        raise ValueError("invalid serial baud (expected %d..%d)" % (BAUD_MINIMUM, BAUD_MAXIMUM))
    if isinstance(baud, str):
        if not baud.strip().isdigit():
            raise ValueError("invalid serial baud (expected %d..%d)" % (BAUD_MINIMUM, BAUD_MAXIMUM))
        baud = int(baud.strip())
    if not isinstance(baud, int) or not BAUD_MINIMUM <= baud <= BAUD_MAXIMUM:
        raise ValueError("invalid serial baud (expected %d..%d)" % (BAUD_MINIMUM, BAUD_MAXIMUM))
    return baud


DEFAULT_PIPE_NAME = "\\\\.\\pipe\\ElModemSerial"
PIPE_NAME_PATTERN = re.compile(r"^\\\\\.\\pipe\\([A-Za-z0-9_.\-]{1,64})$")
# Gating threshold in transmitter backlog bits, same units and value as
# DriverSerial and ComSerial so &K1/3 read alike across backends.
PIPE_CTS_BACKLOG_BITS = 40960
# EL_MODEM_PIPE_TRACE=1: log each DTR/RTS/OPEN message from the driver to stderr (the worker log).
PIPE_TRACE = os.environ.get("EL_MODEM_PIPE_TRACE") == "1"
PENDING_LIMIT = 65536
PIPE_BUFFER = 65536

PIPE_ACCESS_DUPLEX = 0x00000003
FILE_FLAG_OVERLAPPED = 0x40000000
PIPE_TYPE_MESSAGE = 0x00000004
PIPE_READMODE_MESSAGE = 0x00000002
PIPE_WAIT = 0x00000000

SDDL_REVISION_1 = 1
ERROR_FILE_NOT_FOUND = 2
ERROR_BROKEN_PIPE = 109
ERROR_NO_DATA = 232
ERROR_PIPE_BUSY = 231
ERROR_PIPE_NOT_CONNECTED = 233
ERROR_OPERATION_ABORTED = 995
ERROR_IO_PENDING = 997
ERROR_PIPE_CONNECTED = 535
ERROR_MORE_DATA = 234
DISCONNECT_ERRORS = (ERROR_BROKEN_PIPE, ERROR_PIPE_NOT_CONNECTED, ERROR_NO_DATA)
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
CANCEL_GRACE_MS = 2000

ACCEPT_POLL_S = 0.2
READ_POLL_S = 0.15
WRITE_TIMEOUT_S = 0.25

# Protected DACL (no inheritance) granting read/write to authenticated users.
# Create-instance is deliberately absent: the driver only ever opens the pipe
# that already exists.
PIPE_SDDL = "D:P(A;;GRGW;;;AU)"


class PipeDisconnected(OSError):
    """The peer closed the pipe; the server should re-arm a fresh instance."""


class ProtocolError(OSError):
    """The peer broke protocol version 2; drop this connection and re-arm."""


# ----- protocol version 2 (packaging/windows-driver/PROTOCOL.md) -----

PROTOCOL_VERSION = 2
HELLO_MAGIC = b"ELVC"
MSG_HELLO = 0x01
MSG_DATA = 0x02
MSG_CONTROL = 0x10      # driver -> modem: DTR / RTS / OPEN
MSG_LINE = 0x11         # driver -> modem: baud, data bits, parity, stop bits
MSG_BREAK_IN = 0x12     # driver -> modem: BREAK asserted / released by the DTE
MSG_STATUS = 0x20       # modem -> driver: CTS / DSR / RI / DCD
MSG_BREAK_OUT = 0x21    # modem -> driver: send a BREAK of N ms to the DTE
CONTROL_DTR = 0x01
CONTROL_RTS = 0x02
CONTROL_OPEN = 0x04
STATUS_CTS = 0x10       # the Win32 MS_*_ON bits
STATUS_DSR = 0x20
STATUS_RI = 0x40
STATUS_DCD = 0x80
MAX_DATA = 4096
MAX_MESSAGE = 1 + MAX_DATA
READ_SIZE = MAX_MESSAGE + 64
HELLO_TIMEOUT_S = 2.0
PARITY_NAMES = ("N", "O", "E", "M", "S")
STOP_NAMES = ("1", "1.5", "2")


def encode_hello(version=PROTOCOL_VERSION):
    return bytes([MSG_HELLO]) + HELLO_MAGIC + struct.pack("<HH", version, 0)


def encode_data(chunk):
    if not 1 <= len(chunk) <= MAX_DATA:
        raise ValueError("DATA carries 1..%d bytes" % MAX_DATA)
    return bytes([MSG_DATA]) + bytes(chunk)


def encode_status(bits):
    return bytes([MSG_STATUS, bits & 0xF0])


def encode_break_out(duration_ms):
    return bytes([MSG_BREAK_OUT]) + struct.pack("<H", max(1, min(0xFFFF, int(duration_ms))))


def encode_control(bits):
    return bytes([MSG_CONTROL, bits & 0x07])


def encode_line(baud, data_bits=8, parity=0, stop_bits=0):
    return bytes([MSG_LINE]) + struct.pack("<IBBB", baud, data_bits, parity, stop_bits)


def encode_break_in(on):
    return bytes([MSG_BREAK_IN, 1 if on else 0])


def decode(message):
    """One pipe message -> ``(kind, value)``. Unknown types decode as
    ``("unknown", type)`` and are ignored by the caller; anything malformed
    raises ``ProtocolError``."""
    if not message:
        raise ProtocolError("empty message")
    if len(message) > MAX_MESSAGE:
        raise ProtocolError("message of %d bytes exceeds %d" % (len(message), MAX_MESSAGE))
    kind, body = message[0], bytes(message[1:])
    if kind == MSG_HELLO:
        if len(body) != 8 or body[:4] != HELLO_MAGIC:
            raise ProtocolError("malformed HELLO")
        version, _flags = struct.unpack("<HH", body[4:])
        if version != PROTOCOL_VERSION:
            raise ProtocolError("driver speaks protocol %d, El-Modem speaks %d"
                                % (version, PROTOCOL_VERSION))
        return "hello", version
    if kind == MSG_DATA:
        if not body:
            raise ProtocolError("empty DATA")
        return "data", body
    if kind == MSG_CONTROL:
        if len(body) != 1:
            raise ProtocolError("malformed CONTROL")
        return "control", body[0]
    if kind == MSG_LINE:
        if len(body) != 7:
            raise ProtocolError("malformed LINE")
        baud, data_bits, parity, stop_bits = struct.unpack("<IBBB", body)
        if not 5 <= data_bits <= 8 or parity > 4 or stop_bits > 2:
            raise ProtocolError("LINE out of range")
        return "line", dict(baud=baud, data_bits=data_bits, parity=PARITY_NAMES[parity],
                            stop_bits=STOP_NAMES[stop_bits])
    if kind == MSG_BREAK_IN:
        if len(body) != 1:
            raise ProtocolError("malformed BREAK")
        return "break", bool(body[0])
    return "unknown", kind


def normalize_pipe_name(name):
    """Return a full pipe path. Accepts a bare name (``ElModemSerial``) or
    ``\\\\.\\pipe\\ElModemSerial``. Empty means the driver's default."""
    if name is None:
        return DEFAULT_PIPE_NAME
    if not isinstance(name, str):
        raise ValueError("invalid pipe name (expected \\\\.\\pipe\\ElModemSerial)")
    text = name.strip()
    if not text:
        return DEFAULT_PIPE_NAME
    if "\\" not in text:
        text = "\\\\.\\pipe\\" + text
    if not PIPE_NAME_PATTERN.match(text):
        raise ValueError("invalid pipe name (expected \\\\.\\pipe\\ElModemSerial)")
    return text


class _SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", wintypes.LPVOID),
        ("bInheritHandle", wintypes.BOOL),
    ]


class _OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


class _PipeKernel:
    """Thin ctypes binding over kernel32/advapi32. Windows only."""

    def __init__(self):
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        a32 = ctypes.WinDLL("advapi32", use_last_error=True)
        k32.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                          wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                          wintypes.DWORD, ctypes.POINTER(_SECURITY_ATTRIBUTES)]
        k32.CreateNamedPipeW.restype = wintypes.HANDLE
        k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
        k32.ConnectNamedPipe.restype = wintypes.BOOL
        k32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
        k32.DisconnectNamedPipe.restype = wintypes.BOOL
        k32.SetNamedPipeHandleState.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
                                                ctypes.POINTER(wintypes.DWORD),
                                                ctypes.POINTER(wintypes.DWORD)]
        k32.SetNamedPipeHandleState.restype = wintypes.BOOL
        k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                                 ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_OVERLAPPED)]
        k32.ReadFile.restype = wintypes.BOOL
        k32.WriteFile.argtypes = [wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
                                  ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_OVERLAPPED)]
        k32.WriteFile.restype = wintypes.BOOL
        k32.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED),
                                            ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]
        k32.GetOverlappedResult.restype = wintypes.BOOL
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
        k32.CancelIoEx.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.LocalFree.argtypes = [wintypes.HLOCAL]
        k32.LocalFree.restype = wintypes.HLOCAL
        a32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.ULONG)]
        a32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
        self._k32 = k32
        self._a32 = a32
        self._invalid = wintypes.HANDLE(-1).value
        self._descriptor = None

    def _security_attributes(self):
        if self._descriptor is None:
            descriptor = wintypes.LPVOID()
            if not self._a32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    PIPE_SDDL, SDDL_REVISION_1, ctypes.byref(descriptor), None):
                raise ctypes.WinError(ctypes.get_last_error(),
                                      "ConvertStringSecurityDescriptorToSecurityDescriptor")
            self._descriptor = descriptor
        attributes = _SECURITY_ATTRIBUTES()
        attributes.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
        attributes.lpSecurityDescriptor = self._descriptor
        attributes.bInheritHandle = False
        return attributes

    def _event(self):
        event = self._k32.CreateEventW(None, True, False, None)
        if event == self._invalid or not event:
            raise ctypes.WinError(ctypes.get_last_error(), "CreateEventW")
        return event

    def create_pipe(self, name, size=PIPE_BUFFER):
        attributes = self._security_attributes()
        handle = self._k32.CreateNamedPipeW(
            name,
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT,
            1, size, size, 0, ctypes.byref(attributes))
        if handle == self._invalid or not handle:
            error = ctypes.get_last_error()
            if error == ERROR_PIPE_BUSY:
                raise OSError("pipe %s is already served by another process" % name)
            raise OSError("cannot create pipe %s: %s" % (name, ctypes.WinError(error)))
        # Message mode on our end: one ReadFile returns exactly one protocol
        # message, which is what keeps binary DATA apart from control.
        mode = wintypes.DWORD(PIPE_READMODE_MESSAGE)
        if not self._k32.SetNamedPipeHandleState(handle, ctypes.byref(mode), None, None):
            self._k32.CloseHandle(handle)
            raise OSError("cannot set message mode on %s: %s"
                          % (name, ctypes.WinError(ctypes.get_last_error())))
        return handle

    def connect(self, handle, timeout_s):
        """Wait up to ``timeout_s`` for a client.

        Returns True when a client attached, False on timeout. On timeout the
        connect is cancelled and waited out before returning: the kernel writes
        its completion into ``overlapped`` and signals ``event``, so neither may
        be freed while it is pending. (Leaving it pending, as this once did, let
        the close of the discarded instance complete it into freed memory five
        times a second while no driver was attached; the worker died with an
        access violation in python312.dll within seconds.) The instance itself
        is discarded by the caller either way.
        """
        event = self._event()
        overlapped = _OVERLAPPED()
        overlapped.hEvent = event
        try:
            ok = self._k32.ConnectNamedPipe(handle, ctypes.byref(overlapped))
            error = 0 if ok else ctypes.get_last_error()
            if ok or error == ERROR_PIPE_CONNECTED:
                return True
            if error != ERROR_IO_PENDING:
                raise OSError("ConnectNamedPipe failed: %s" % ctypes.WinError(error))
            waited = self._k32.WaitForSingleObject(event, max(0, int(timeout_s * 1000)))
            if waited == WAIT_TIMEOUT:
                self._k32.CancelIoEx(handle, ctypes.byref(overlapped))
                done = wintypes.DWORD()
                # Settled: True if a client attached just before the cancel landed.
                return bool(self._k32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                                          ctypes.byref(done), True))
            if waited != WAIT_OBJECT_0:
                raise OSError("ConnectNamedPipe wait failed: %s"
                              % ctypes.WinError(ctypes.get_last_error()))
            return True
        finally:
            self._k32.CloseHandle(event)

    def read(self, handle, size, timeout_s):
        buf = ctypes.create_string_buffer(size)
        overlapped = _OVERLAPPED()
        overlapped.hEvent = self._event()
        try:
            done = wintypes.DWORD()
            if not self._k32.ReadFile(handle, buf, size, None, ctypes.byref(overlapped)):
                error = ctypes.get_last_error()
                if error == ERROR_MORE_DATA:
                    raise ProtocolError("pipe message larger than %d bytes" % size)
                if error in DISCONNECT_ERRORS:
                    raise PipeDisconnected("pipe peer closed the connection")
                if error != ERROR_IO_PENDING:
                    raise OSError("ReadFile failed: %s" % ctypes.WinError(error))
                waited = self._k32.WaitForSingleObject(overlapped.hEvent,
                                                       max(0, int(timeout_s * 1000)))
                if waited == WAIT_TIMEOUT:
                    self._k32.CancelIoEx(handle, ctypes.byref(overlapped))
                    # The read may have completed between the timeout and the cancel. A message
                    # pipe has then already handed the message over, and returning nothing loses
                    # it for good: a terminal's RTS rise vanished this way and &K3 output stayed
                    # held for the rest of the call. Wait for the I/O to settle (the buffer and
                    # OVERLAPPED must outlive it anyway) and keep what it read.
                    if self._k32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                                     ctypes.byref(done), True):
                        if done.value == 0:
                            raise PipeDisconnected("pipe peer closed the connection")
                        return bytes(buf.raw[:done.value])
                    error = ctypes.get_last_error()
                    if error == ERROR_OPERATION_ABORTED:
                        return b""
                    if error == ERROR_MORE_DATA:
                        raise ProtocolError("pipe message larger than %d bytes" % size)
                    if error in DISCONNECT_ERRORS:
                        raise PipeDisconnected("pipe peer closed the connection")
                    raise OSError("GetOverlappedResult failed: %s" % ctypes.WinError(error))
                if waited != WAIT_OBJECT_0:
                    raise OSError("ReadFile wait failed: %s"
                                  % ctypes.WinError(ctypes.get_last_error()))
            if not self._k32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                                  ctypes.byref(done), False):
                error = ctypes.get_last_error()
                if error == ERROR_MORE_DATA:
                    raise ProtocolError("pipe message larger than %d bytes" % size)
                if error in DISCONNECT_ERRORS:
                    raise PipeDisconnected("pipe peer closed the connection")
                raise OSError("GetOverlappedResult failed: %s" % ctypes.WinError(error))
            # The protocol never sends an empty message, so completing with
            # zero bytes means the writer side went away.
            if done.value == 0:
                raise PipeDisconnected("pipe peer closed the connection")
            return bytes(buf.raw[:done.value])
        finally:
            self._k32.CloseHandle(overlapped.hEvent)

    def write(self, handle, data, timeout_s):
        overlapped = _OVERLAPPED()
        overlapped.hEvent = self._event()
        try:
            done = wintypes.DWORD()
            if not self._k32.WriteFile(handle, data, len(data), None, ctypes.byref(overlapped)):
                error = ctypes.get_last_error()
                if error in DISCONNECT_ERRORS:
                    raise PipeDisconnected("pipe peer closed the connection")
                if error != ERROR_IO_PENDING:
                    raise OSError("WriteFile failed: %s" % ctypes.WinError(error))
                waited = self._k32.WaitForSingleObject(overlapped.hEvent,
                                                       max(0, int(timeout_s * 1000)))
                if waited == WAIT_TIMEOUT:
                    self._k32.CancelIoEx(handle, ctypes.byref(overlapped))
                    # Settle before answering: a write still in flight that reported 0 would be
                    # sent again by the caller (a duplicate message) after its buffer was freed.
                    if not self._k32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                                         ctypes.byref(done), True):
                        error = ctypes.get_last_error()
                        if error in DISCONNECT_ERRORS:
                            raise PipeDisconnected("pipe peer closed the connection")
                        if error != ERROR_OPERATION_ABORTED:
                            raise OSError("GetOverlappedResult failed: %s" % ctypes.WinError(error))
                        return 0
                    return done.value
                if waited != WAIT_OBJECT_0:
                    raise OSError("WriteFile wait failed: %s"
                                  % ctypes.WinError(ctypes.get_last_error()))
            if not self._k32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                                  ctypes.byref(done), False):
                error = ctypes.get_last_error()
                if error in DISCONNECT_ERRORS:
                    raise PipeDisconnected("pipe peer closed the connection")
                raise OSError("GetOverlappedResult failed: %s" % ctypes.WinError(error))
            return done.value
        finally:
            self._k32.CloseHandle(overlapped.hEvent)

    def disconnect(self, handle):
        if handle is None:
            return
        # Best effort: a never-connected instance reports ERROR_PIPE_NOT_CONNECTED.
        self._k32.DisconnectNamedPipe(handle)

    def cancel(self, handle):
        if handle is None:
            return
        try:
            self._k32.CancelIoEx(handle, None)
        except OSError:
            pass

    def close(self, handle):
        if handle is None:
            return
        # Cancel first: closing a handle with I/O still outstanding risks the
        # handle number being recycled under the pending operation.
        self.cancel(handle)
        if not self._k32.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error(), "CloseHandle")


def probe_device(device):
    """Validate a pipe name for the supervisor. Deliberately does not create
    the pipe: the driver may attach seconds later, so refusing to start would
    be wrong. Returns the normalized name."""
    return normalize_pipe_name(device)


def presented_port():
    r"""The COM port a terminal should be pointed at, or None.

    This backend's own name is the pipe -- \\.\pipe\ElModemSerial -- which is
    the modem's internal link to the driver and nothing a terminal can open.
    The driver is what presents a COM port, and it publishes that port name
    in the device instance it installs:

        HKLM\SYSTEM\CurrentControlSet\Enum\ROOT\PORTS\<instance>
            Device Parameters\PortName = COM3

    Measured on this machine: ROOT\PORTS\0000 carries
    ``FriendlyName = El-Modem Virtual COM Port (COM3)`` and
    ``PortName = COM3``, so the lookup needs no driver change.

    The installer does not record which pipe serves which port, so with more
    than one port installed this cannot tell them apart and returns None
    rather than guessing. Saying so beats naming the wrong one.
    """
    if os.name != "nt":
        return None
    try:
        import winreg
    except ImportError:
        return None
    root = r"SYSTEM\CurrentControlSet\Enum\ROOT\PORTS"
    found = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as base:
            index = 0
            while True:
                try:
                    instance = winreg.EnumKey(base, index)
                except OSError:
                    break
                index += 1
                path = root + "\\" + instance + "\\Device Parameters"
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                        port, _ = winreg.QueryValueEx(key, "PortName")
                except OSError:
                    continue
                if isinstance(port, str) and port.upper().startswith("COM"):
                    found.append(port)
    except OSError:
        return None
    return found[0] if len(found) == 1 else None


class PipeSerial:
    """Virtual-COM endpoint speaking pipe protocol 2. See module docstring."""

    supports_modem_control = True
    # Terminals genuinely attach over a COM port, so ATI4 should report COM.
    terminal_kind = "COM"

    def __init__(self, device=DEFAULT_PIPE_NAME, baud=115200, _kernel=None):
        name = normalize_pipe_name(device)
        baud = check_baud(baud)
        if _kernel is None:
            if os.name != "nt":
                raise ValueError("pipe serial backend requires Windows; choose PTY/TCP")
            kernel = _PipeKernel()
        else:
            kernel = _kernel
        self._kernel = kernel
        self._handle = None
        self._present = False
        self._dead = False
        self._broken = False
        # Guards the handle and every line the reader thread publishes, and
        # serializes writes: the main loop and the reader both write messages.
        self._lock = threading.RLock()
        self.hardware = False
        self.hardware_rts = False
        self.hardware_cts = False
        self._ring = False
        self._cts_out = False
        self._status_want = 0
        self._status_sent = None
        # DTE lines as last reported by the driver.
        self._dtr = False
        self._rts = False
        self._open = False
        self._dtr_dropped = False
        self.line = None
        self.protocol_error = None
        self._breaks = queue.Queue()
        self.name = name
        self.device = name
        self.baud = baud
        self.pending = bytearray()
        self._rx = queue.Queue()
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._pump, name="pipeserial", daemon=True)
        self._reader.start()

    # ----- presence and modem-control lines -----

    def presented_port(self):
        """The COM port a terminal opens. The dashboard shows this, not the
        pipe name: the pipe is the modem's internal link to the driver."""
        return presented_port()

    def driver_present(self):
        """The driver is attached and has completed the protocol handshake."""
        return bool(self._present)

    def client_present(self):
        """The terminal holds DTR, as with ``ComSerial``."""
        with self._lock:
            return bool(self._present and self._dtr)

    def terminal_present(self):
        """Whether an application has the COM port open; None with no driver."""
        with self._lock:
            return bool(self._open) if self._present else None

    def signals(self):
        """TR = the terminal's DTR, RTS = its RTS, CTS = what we drive."""
        with self._lock:
            present = self._present
            return dict(TR=bool(present and self._dtr), RTS=bool(present and self._rts),
                        CTS=bool(self._cts_out))

    def update_lines(self, carrier, ring, ready, hardware, backlog=0, *, rts_flow=None,
                     cts_flow=None, dsr=None):
        """Drive DCD=carrier, RI=ring, DSR=dsr (default: ready), CTS=flow state.

        ``hardware`` (``&K3``) gates both directions as on a physical modem:
        output to the terminal waits for its RTS, and CTS drops while the
        transmit backlog is over the threshold.
        """
        self.hardware_rts = bool(hardware if rts_flow is None else (hardware or rts_flow))
        self.hardware_cts = bool(hardware if cts_flow is None else (hardware or cts_flow))
        self.hardware = self.hardware_rts or self.hardware_cts
        self._ring = bool(ring)
        cts_out = bool(ready) and (not self.hardware_cts or backlog < PIPE_CTS_BACKLOG_BITS)
        dsr_out = bool(ready) if dsr is None else bool(dsr)
        bits = ((STATUS_DCD if carrier else 0) | (STATUS_RI if ring else 0)
                | (STATUS_DSR if dsr_out else 0) | (STATUS_CTS if cts_out else 0))
        with self._lock:
            self._cts_out = cts_out
            self._status_want = bits
        self._sync_status()

    def _sync_status(self):
        with self._lock:
            handle = self._handle
            if handle is None or self._dead or self._broken or self._status_sent == self._status_want:
                return
            want = self._status_want
            try:
                if self._send(handle, encode_status(want)):
                    self._status_sent = want
            except PipeDisconnected:
                pass
            except OSError:
                self._dead = True

    # ----- message I/O -----

    def _send(self, handle, message):
        """Write one whole message. True when sent, False when the pipe had no
        room within the timeout (nothing was written; try again later)."""
        with self._lock:
            sent = self._kernel.write(handle, message, WRITE_TIMEOUT_S)
        if sent == len(message):
            return True
        if sent == 0:
            return False
        # A message pipe never writes part of a message; if it did, the stream
        # can no longer be trusted. Drop the connection and let it re-arm.
        self._broken = True
        self._signal_wakeup()
        raise PipeDisconnected("partial message write (%d of %d bytes)" % (sent, len(message)))

    def _signal_wakeup(self):
        try:
            self._wake_w.send(b"\0")
        except (BlockingIOError, OSError):
            pass

    def _drain_wakeup(self):
        try:
            while self._wake_r.recv(65536):
                pass
        except (BlockingIOError, OSError):
            pass

    def _handshake(self, handle):
        """Driver says HELLO first; we answer HELLO and our current STATUS."""
        deadline = time.monotonic() + HELLO_TIMEOUT_S
        while not self._stop.is_set() and time.monotonic() < deadline:
            message = self._kernel.read(handle, READ_SIZE, READ_POLL_S)
            if not message:
                continue
            kind, _ = decode(message)
            if kind != "hello":
                raise ProtocolError("first message was %s, not HELLO" % kind)
            with self._lock:
                want = self._status_want
                if not (self._send(handle, encode_hello()) and self._send(handle, encode_status(want))):
                    raise ProtocolError("could not answer HELLO")
                self._status_sent = want
            return True
        return False

    def _pump(self):
        handle = None
        try:
            while not self._stop.is_set():
                # A fresh instance per connection cycle: the driver's retry
                # loop finds it within ~100 ms of us going away.
                handle = self._kernel.create_pipe(self.name, PIPE_BUFFER)
                try:
                    if self._kernel.connect(handle, ACCEPT_POLL_S):
                        try:
                            if self._handshake(handle):
                                # Publish the handle only after the handshake, so
                                # nothing is written to a peer that has not agreed
                                # on the protocol.
                                with self._lock:
                                    self._handle = handle
                                    self._present = True
                                    self._broken = False
                                    self.protocol_error = None
                                self._signal_wakeup()
                                self._serve(handle)
                        except ProtocolError as exc:
                            self.protocol_error = str(exc)
                        except PipeDisconnected:
                            pass
                finally:
                    self._withdraw()
                    self._kernel.disconnect(handle)
                    self._kernel.close(handle)
                    handle = None
                    self._signal_wakeup()
        except OSError:
            self._dead = True
            self._signal_wakeup()
        finally:
            self._withdraw()
            if handle is not None:
                try:
                    self._kernel.disconnect(handle)
                    self._kernel.close(handle)
                except OSError:
                    pass
            self._signal_wakeup()

    def _withdraw(self):
        """The driver went away: the cable is pulled, so DTR drops."""
        with self._lock:
            if self._present and self._dtr:
                self._dtr_dropped = True
            self._handle = None
            self._present = False
            self._dtr = self._rts = self._open = False
            self._status_sent = None

    def _serve(self, handle):
        while not self._stop.is_set() and not self._broken:
            try:
                message = self._kernel.read(handle, READ_SIZE, READ_POLL_S)
            except PipeDisconnected:
                return
            except ProtocolError:
                raise
            except OSError:
                self._dead = True
                self._signal_wakeup()
                return
            if not message:
                continue
            kind, value = decode(message)
            if kind == "data":
                self._rx.put(value)
            elif kind == "control":
                with self._lock:
                    dtr = bool(value & CONTROL_DTR)
                    if self._dtr and not dtr:
                        self._dtr_dropped = True
                    self._dtr = dtr
                    self._rts = bool(value & CONTROL_RTS)
                    opened = bool(value & CONTROL_OPEN)
                    if self._open and not opened and self.pending:
                        # The terminal closed the port with output still held
                        # (&K3 and its RTS low). A serial port does not keep
                        # bytes for whoever opens it next: that program would
                        # read the old replies as answers to its own commands.
                        if PIPE_TRACE:
                            print("[pipe] %s closed: %d held bytes discarded"
                                  % (self.name, len(self.pending)), file=sys.stderr, flush=True)
                        self.pending.clear()
                    self._open = opened
                    pending = len(self.pending)
                if PIPE_TRACE:
                    print("[pipe] %s control dtr=%d rts=%d open=%d pending=%d hardware_rts=%d"
                          % (self.name, bool(value & CONTROL_DTR), bool(value & CONTROL_RTS),
                             bool(value & CONTROL_OPEN), pending, self.hardware_rts),
                          file=sys.stderr, flush=True)
            elif kind == "line":
                self.line = value
            elif kind == "break":
                if value:
                    self._breaks.put(1)
            elif kind == "hello":
                raise ProtocolError("HELLO repeated mid-session")
            else:
                continue    # unknown types are ignored (PROTOCOL.md)
            self._signal_wakeup()

    def _may_send(self):
        if self._dead or self._broken or self._handle is None:
            return False
        return not self.hardware_rts or self._rts

    def _flush(self):
        if not self.pending or not self._may_send():
            return
        with self._lock:
            handle = self._handle
            if handle is None:
                return
            try:
                while self.pending and self._may_send():
                    chunk = bytes(self.pending[:MAX_DATA])
                    if not self._send(handle, encode_data(chunk)):
                        return
                    del self.pending[:len(chunk)]
            except PipeDisconnected:
                return
            except OSError:
                self._dead = True
                raise

    # ----- DriverSerial-compatible interface -----

    def changes_wake(self):
        return True                     # the reader thread wakes the loop for every frame of the driver

    def fds(self):
        return [self._wake_r]

    def write_fds(self):
        return [self._wake_r] if self.pending and self._may_send() else []

    def service(self, readable, writable=()):
        if self._wake_r in writable or self._wake_r in readable:
            try:
                self._flush()
            except OSError:
                pass
        self._sync_status()
        data = b""
        if self._wake_r in readable:
            self._drain_wakeup()
            while True:
                try:
                    data += self._rx.get_nowait()
                except queue.Empty:
                    break
        with self._lock:
            dropped, self._dtr_dropped = self._dtr_dropped, False
        return data, dropped

    def take_break_events(self):
        count = 0
        while True:
            try:
                count += self._breaks.get_nowait()
            except queue.Empty:
                return count

    def send_break(self, duration_ms=250):
        """Send a BREAK of ``duration_ms`` to the terminal (EV_BREAK / CE_BREAK)."""
        with self._lock:
            handle = self._handle
            if handle is None or self._dead or self._broken:
                return False
            try:
                return self._send(handle, encode_break_out(duration_ms))
            except PipeDisconnected:
                return False
            except OSError:
                self._dead = True
                return False

    def output_pending(self):
        """Output not yet handed to the driver."""
        return len(self.pending)

    def discard_output(self):
        """Discard output not yet delivered to the DTE (V.42 destructive break)."""
        self.pending.clear()
        return True

    def place_break_before_pending_output(self):
        """Undelivered output is still ours, and ``send_break`` goes out ahead
        of it, so the BREAK already precedes it."""
        return True

    def write(self, data):
        if self._dead:
            raise OSError("pipe is no longer usable: %s" % self.name)
        if len(self.pending) + len(data) > PENDING_LIMIT:
            raise BufferError("serial receive queue exhausted")
        self.pending.extend(data)
        self._flush()

    def open_terminal(self):
        raise ValueError("pipe backend cannot host the dashboard terminal: attach a terminal"
                         " program to the COM port presented by the virtual-COM driver")

    def close(self):
        # Drop DCD/DSR/CTS/RI first, as a modem being switched off would.
        try:
            with self._lock:
                self._status_want = 0
                self._cts_out = False
            self._sync_status()
        except OSError:
            pass
        self._stop.set()
        self._signal_wakeup()
        # Deliberately no CancelIoEx here. Every pump wait is already bounded
        # (READ_POLL_S, ACCEPT_POLL_S), so the thread notices the stop flag
        # within ~200ms and closes the instance it created itself.
        self._reader.join(timeout=3)
        for sock in (self._wake_r, self._wake_w):
            try:
                sock.close()
            except OSError:
                pass
