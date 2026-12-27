"""Pipe backend tests (protocol version 2, packaging/windows-driver/PROTOCOL.md).

The mocked cases run everywhere. A fake kernel plays the driver: it says
HELLO, then drives DTR/RTS/OPEN/LINE/BREAK and DATA, and records every
message El-Modem writes, so each RS-232 line is checked in both directions.
The Win32 cases prove a real message-mode client can connect to the pipe
El-Modem creates, complete the handshake, move data both ways, and that the
server re-arms after the client goes away.
"""
import os
import socket
import sys
import time
import unittest
from unittest.mock import patch

import ctypes
from ctypes import wintypes

from modem_serial_pipe import (
    CONTROL_DTR,
    CONTROL_OPEN,
    CONTROL_RTS,
    DEFAULT_PIPE_NAME,
    HELLO_TIMEOUT_S,
    MAX_DATA,
    MSG_BREAK_OUT,
    MSG_DATA,
    MSG_HELLO,
    MSG_STATUS,
    PENDING_LIMIT,
    PIPE_CTS_BACKLOG_BITS,
    PIPE_SDDL,
    STATUS_CTS,
    STATUS_DCD,
    STATUS_DSR,
    STATUS_RI,
    PipeDisconnected,
    PipeSerial,
    ProtocolError,
    decode,
    encode_break_in,
    encode_control,
    encode_data,
    encode_hello,
    encode_line,
    encode_status,
    normalize_pipe_name,
    probe_device,
)

POLL_S = 0.01
POLL_TIMEOUT_S = 3.0

_name_counter = [0]


def _next_name():
    _name_counter[0] += 1
    return _name_counter[0]


class _OVERLAPPED(ctypes.Structure):
    """Local copy so the client side does not depend on the module's internals."""
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


def wait_for(predicate, timeout=POLL_TIMEOUT_S):
    """Poll until ``predicate()`` is true. Returns whether it became true.

    The backend moves state between threads, so tests assert on convergence
    rather than on an exact interleaving.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(POLL_S)
    return bool(predicate())


class FakePipeKernel:
    """Scripts connection, reads and writes without touching Windows."""

    def __init__(self):
        self.created = []
        self.closed = []
        self.cancelled = []
        self.disconnected = []
        self.written = []
        self.connect_calls = 0
        self.auto_connect = False
        self.read_chunks = []
        self.write_partial = None
        self.fail_write = False
        self.fail_create = False
        self._next_handle = 1

    def create_pipe(self, name, size=65536):
        if self.fail_create:
            raise OSError("cannot create pipe")
        self.created.append(name)
        handle = self._next_handle
        self._next_handle += 1
        return handle

    def connect(self, handle, timeout_s):
        self.connect_calls += 1
        if self.auto_connect:
            return True
        time.sleep(min(timeout_s, 0.01))
        return False

    def read(self, handle, size, timeout_s):
        if self.read_chunks:
            item = self.read_chunks.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        time.sleep(min(timeout_s, 0.01))
        return b""

    def write(self, handle, data, timeout_s):
        if self.fail_write:
            raise OSError("WriteFile failed")
        if self.write_partial is not None:
            part = self.write_partial
            self.write_partial = None
            if part:
                self.written.append(bytes(data[:part]))
            return part
        self.written.append(bytes(data))
        return len(data)

    def disconnect(self, handle):
        self.disconnected.append(handle)

    def cancel(self, handle):
        self.cancelled.append(handle)

    def close(self, handle):
        self.closed.append(handle)


def make_ser(kernel=None, **kwargs):
    kernel = kernel or FakePipeKernel()
    ser = PipeSerial(_kernel=kernel, **kwargs)
    return ser, kernel


class NameValidationTests(unittest.TestCase):
    def test_defaults_to_the_driver_name(self):
        self.assertEqual(normalize_pipe_name(""), DEFAULT_PIPE_NAME)
        self.assertEqual(normalize_pipe_name(None), DEFAULT_PIPE_NAME)
        self.assertEqual(normalize_pipe_name("   "), DEFAULT_PIPE_NAME)
        self.assertEqual(probe_device(""), DEFAULT_PIPE_NAME)

    def test_accepts_bare_and_full(self):
        self.assertEqual(normalize_pipe_name("ElModemSerial"), DEFAULT_PIPE_NAME)
        self.assertEqual(normalize_pipe_name("  Other  "), "\\\\.\\pipe\\Other")
        self.assertEqual(normalize_pipe_name("\\\\.\\pipe\\Abc-1_2.3"), "\\\\.\\pipe\\Abc-1_2.3")

    def test_rejects(self):
        for bad in ("\\\\.\\pipe\\", "\\\\.\\mailslot\\x", "bad name", "\\\\.\\pipe\\a\\b",
                    "\\\\.\\pipe\\" + "x" * 65, 42, b"ElModemSerial"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                normalize_pipe_name(bad)


class ConstructionTests(unittest.TestCase):
    def test_validates_before_creating_anything(self):
        kernel = FakePipeKernel()
        with self.assertRaises(ValueError):
            PipeSerial(device="bad name", _kernel=kernel)
        with self.assertRaises(ValueError):
            PipeSerial(baud=7, _kernel=kernel)
        self.assertEqual(kernel.created, [])

    def test_requires_windows_without_injected_kernel(self):
        with patch.object(os, "name", "posix"):
            with self.assertRaises(ValueError):
                PipeSerial()

    def test_sddl_is_protected_and_authenticated_users_only(self):
        self.assertTrue(PIPE_SDDL.startswith("D:P"), PIPE_SDDL)
        self.assertIn("(A;;GRGW;;;AU)", PIPE_SDDL)

    def test_reports_com_to_the_dce(self):
        ser, _ = make_ser()
        try:
            self.assertEqual(ser.terminal_kind, "COM")
            self.assertTrue(ser.supports_modem_control)
            self.assertEqual(ser.name, DEFAULT_PIPE_NAME)
            self.assertEqual(ser.baud, 115200)
        finally:
            ser.close()


def attach(ser, kernel, hello=True):
    """Play the driver connecting: it says HELLO first."""
    if hello:
        kernel.read_chunks.append(encode_hello())
    kernel.auto_connect = True
    if not wait_for(ser.driver_present):
        raise AssertionError("driver never completed the handshake")
    kernel.auto_connect = False


def sent(kernel, kind):
    return [m for m in kernel.written if m and m[0] == kind]


def drive(ser, kernel, *messages):
    """The driver sends messages; wait until the reader has consumed them all."""
    kernel.read_chunks.extend(messages)
    if not wait_for(lambda: not kernel.read_chunks):
        raise AssertionError("reader never consumed the driver's messages")
    time.sleep(0.02)


class CodecTests(unittest.TestCase):
    def test_hello_round_trip_and_version_check(self):
        self.assertEqual(decode(encode_hello()), ("hello", 2))
        with self.assertRaises(ProtocolError):
            decode(encode_hello(version=1))
        with self.assertRaises(ProtocolError):
            decode(bytes([MSG_HELLO]) + b"XXXX" + b"\x02\x00\x00\x00")

    def test_every_driver_message_decodes(self):
        self.assertEqual(decode(encode_data(b"\x00\xff+++")), ("data", b"\x00\xff+++"))
        self.assertEqual(decode(encode_control(CONTROL_DTR | CONTROL_OPEN)), ("control", 5))
        self.assertEqual(decode(encode_line(9600, 7, 2, 2)),
                         ("line", dict(baud=9600, data_bits=7, parity="E", stop_bits="2")))
        self.assertEqual(decode(encode_break_in(True)), ("break", True))
        self.assertEqual(decode(encode_break_in(False)), ("break", False))

    def test_malformed_and_oversized_are_errors_unknown_is_ignored(self):
        for bad in (b"", bytes([MSG_DATA]), bytes([0x10]), bytes([0x10, 1, 2]),
                    bytes([0x11]) + b"\x00" * 6, encode_line(9600, 9, 0, 0),
                    bytes([MSG_DATA]) + b"x" * (MAX_DATA + 1)):
            with self.assertRaises(ProtocolError, msg=repr(bad[:8])):
                decode(bad)
        self.assertEqual(decode(bytes([0x7E, 1, 2, 3])), ("unknown", 0x7E))
        with self.assertRaises(ValueError):
            encode_data(b"x" * (MAX_DATA + 1))


class HandshakeTests(unittest.TestCase):
    def test_absent_until_hello_then_answers_hello_and_status(self):
        ser, kernel = make_ser()
        try:
            self.assertFalse(ser.driver_present())
            ser.update_lines(False, False, True, False)
            attach(ser, kernel)
            self.assertEqual(kernel.written[0], encode_hello())
            self.assertEqual(kernel.written[1], encode_status(STATUS_DSR | STATUS_CTS))
        finally:
            ser.close()

    def test_no_hello_means_no_driver(self):
        kernel = FakePipeKernel()
        kernel.auto_connect = True           # connected from the first instance on
        started = time.monotonic()
        ser, _ = make_ser(kernel)
        try:
            # Connected, but silent: never present, and the instance is
            # recycled only once the HELLO timeout has run out.
            self.assertTrue(wait_for(lambda: len(kernel.created) > 1, timeout=HELLO_TIMEOUT_S + 2))
            self.assertGreaterEqual(time.monotonic() - started, HELLO_TIMEOUT_S - 0.1)
            self.assertFalse(ser.driver_present())
            self.assertEqual(sent(kernel, MSG_HELLO), [])
        finally:
            ser.close()

    def test_wrong_first_message_or_version_is_refused(self):
        for first in (encode_data(b"AT\r"), encode_hello(version=1)):
            ser, kernel = make_ser()
            try:
                kernel.read_chunks.append(first)
                kernel.auto_connect = True
                self.assertTrue(wait_for(lambda: ser.protocol_error is not None), repr(first))
                self.assertFalse(ser.driver_present())
                self.assertEqual(sent(kernel, MSG_HELLO), [])
            finally:
                ser.close()


class DteLineTests(unittest.TestCase):
    """DTE -> modem: DTR, RTS, OPEN, LINE, BREAK."""

    def test_dtr_presence_and_drop(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            self.assertFalse(ser.client_present())
            self.assertEqual(ser.signals()["TR"], False)
            drive(ser, kernel, encode_control(CONTROL_DTR | CONTROL_RTS | CONTROL_OPEN))
            self.assertTrue(ser.client_present())
            self.assertTrue(ser.terminal_present())
            self.assertEqual(ser.signals(), dict(TR=True, RTS=True, CTS=False))
            self.assertEqual(ser.service([ser._wake_r], [])[1], False)
            drive(ser, kernel, encode_control(CONTROL_RTS | CONTROL_OPEN))
            self.assertEqual(ser.service([ser._wake_r], [])[1], True, "DTR drop not reported")
            self.assertEqual(ser.service([ser._wake_r], [])[1], False, "drop reported twice")
            self.assertFalse(ser.client_present())
        finally:
            ser.close()

    def test_driver_going_away_drops_dtr(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, encode_control(CONTROL_DTR))
            kernel.read_chunks.append(PipeDisconnected("WUDFHost went away"))
            self.assertTrue(wait_for(lambda: not ser.driver_present()))
            self.assertTrue(ser.service([ser._wake_r], [])[1])
            self.assertIsNone(ser.terminal_present())
            self.assertTrue(wait_for(lambda: len(kernel.created) > 1), "server never re-armed")
        finally:
            ser.close()

    def test_open_without_dtr_is_a_terminal_but_not_a_client(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            self.assertFalse(ser.terminal_present())
            drive(ser, kernel, encode_control(CONTROL_OPEN))
            self.assertTrue(ser.terminal_present())
            self.assertFalse(ser.client_present())
        finally:
            ser.close()

    def test_line_settings_and_break_from_the_terminal(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, encode_line(2400, 7, 1, 0), encode_break_in(True),
                  encode_break_in(False), encode_break_in(True))
            self.assertEqual(ser.line, dict(baud=2400, data_bits=7, parity="O", stop_bits="1"))
            self.assertEqual(ser.take_break_events(), 2)
            self.assertEqual(ser.take_break_events(), 0)
        finally:
            ser.close()

    def test_unknown_message_is_ignored_and_session_continues(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, bytes([0x7E, 9]), encode_data(b"ok"))
            self.assertTrue(ser.driver_present())
            self.assertEqual(ser.service([ser._wake_r], [])[0], b"ok")
        finally:
            ser.close()

    def test_malformed_message_drops_the_connection(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            kernel.read_chunks.append(bytes([0x10, 1, 2]))
            self.assertTrue(wait_for(lambda: not ser.driver_present()))
            self.assertIn("CONTROL", ser.protocol_error)
        finally:
            ser.close()


class ModemLineTests(unittest.TestCase):
    """Modem -> DTE: DCD, DSR, CTS, RI, BREAK."""

    def test_status_follows_update_lines_and_is_sent_only_on_change(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            base = len(sent(kernel, MSG_STATUS))
            ser.update_lines(True, False, True, False)
            ser.update_lines(True, False, True, False)
            ser.update_lines(True, True, True, False)
            ser.update_lines(False, False, True, False, dsr=False)
            self.assertEqual(sent(kernel, MSG_STATUS)[base:], [
                encode_status(STATUS_DCD | STATUS_DSR | STATUS_CTS),
                encode_status(STATUS_DCD | STATUS_RI | STATUS_DSR | STATUS_CTS),
                encode_status(STATUS_CTS)])
        finally:
            ser.close()

    def test_status_set_before_the_driver_arrives_is_sent_in_the_handshake(self):
        ser, kernel = make_ser()
        try:
            ser.update_lines(True, False, True, False, dsr=True)
            attach(ser, kernel)
            self.assertEqual(sent(kernel, MSG_STATUS), [encode_status(STATUS_DCD | STATUS_DSR | STATUS_CTS)])
        finally:
            ser.close()

    def test_k3_drops_cts_on_backlog_and_holds_output_on_rts(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, encode_control(CONTROL_DTR))      # RTS low
            ser.update_lines(True, False, True, True, backlog=PIPE_CTS_BACKLOG_BITS)
            self.assertEqual(sent(kernel, MSG_STATUS)[-1], encode_status(STATUS_DCD | STATUS_DSR))
            self.assertFalse(ser.signals()["CTS"])
            ser.write(b"held")
            self.assertEqual(sent(kernel, MSG_DATA), [], "output sent while the terminal's RTS was low")
            self.assertEqual(ser.write_fds(), [], "busy-loop: write_fds offered while held")
            drive(ser, kernel, encode_control(CONTROL_DTR | CONTROL_RTS))
            ser.service([ser._wake_r], [])
            self.assertEqual(sent(kernel, MSG_DATA), [encode_data(b"held")])
            ser.update_lines(True, False, True, True, backlog=0)
            self.assertEqual(sent(kernel, MSG_STATUS)[-1], encode_status(STATUS_DCD | STATUS_DSR | STATUS_CTS))
        finally:
            ser.close()

    def test_output_held_for_a_closed_terminal_is_not_given_to_the_next(self):
        # SyncTERM with flow control "None" opens the port with RTS low, so &K3
        # holds the replies to its ATZ; it then gives up and closes the port.
        # The next program to open the port must not read those old replies.
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, encode_control(CONTROL_DTR | CONTROL_OPEN))     # RTS low
            ser.update_lines(False, False, True, True)
            ser.write(b"ATZ\r\r\nOK\r\n")
            self.assertEqual(sent(kernel, MSG_DATA), [])
            drive(ser, kernel, encode_control(0))                              # closed
            drive(ser, kernel, encode_control(CONTROL_DTR | CONTROL_RTS | CONTROL_OPEN))
            ser.service([ser._wake_r], [])
            self.assertEqual(sent(kernel, MSG_DATA), [], "old output reached the next terminal")
            ser.write(b"fresh")
            self.assertEqual(sent(kernel, MSG_DATA), [encode_data(b"fresh")])
        finally:
            ser.close()

    def test_without_k3_rts_low_does_not_hold_output(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, encode_control(CONTROL_DTR))
            ser.update_lines(True, False, True, False)
            ser.write(b"free")
            self.assertEqual(sent(kernel, MSG_DATA), [encode_data(b"free")])
        finally:
            ser.close()

    def test_send_break_to_the_terminal(self):
        ser, kernel = make_ser()
        try:
            self.assertFalse(ser.send_break(300), "BREAK claimed with no driver")
            attach(ser, kernel)
            self.assertTrue(ser.send_break(300))
            self.assertEqual(sent(kernel, MSG_BREAK_OUT), [bytes([MSG_BREAK_OUT, 0x2C, 0x01])])
            self.assertTrue(ser.place_break_before_pending_output())
        finally:
            ser.close()

    def test_close_drops_every_modem_line(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            ser.update_lines(True, True, True, False)
        finally:
            ser.close()
        self.assertEqual(sent(kernel, MSG_STATUS)[-1], encode_status(0))


class DataPathTests(unittest.TestCase):
    def test_service_delivers_bytes_from_the_driver(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            drive(ser, kernel, encode_data(b"AT"), encode_data(b"\r\n"))
            data, dropped = ser.service([ser._wake_r], [])
            self.assertEqual(data, b"AT\r\n")
            self.assertFalse(dropped)
        finally:
            ser.close()

    def test_binary_that_looks_like_control_stays_data(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            tricky = encode_control(CONTROL_DTR) + encode_hello() + bytes(range(256))
            drive(ser, kernel, encode_data(tricky))
            self.assertEqual(ser.service([ser._wake_r], [])[0], tricky)
            self.assertFalse(ser.client_present())
        finally:
            ser.close()

    def test_write_is_framed_in_data_messages_of_at_most_4096(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            payload = bytes(i & 0xFF for i in range(MAX_DATA * 2 + 5))
            ser.write(payload)
            frames = sent(kernel, MSG_DATA)
            self.assertEqual([len(f) - 1 for f in frames], [MAX_DATA, MAX_DATA, 5])
            self.assertEqual(b"".join(f[1:] for f in frames), payload)
            self.assertEqual(ser.write_fds(), [])
        finally:
            ser.close()

    def test_full_pipe_keeps_the_backlog(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            kernel.write_partial = 0             # no room: nothing written
            ser.write(b"ABCDE")
            self.assertEqual(bytes(ser.pending), b"ABCDE")
            ser.service([], [ser._wake_r])
            self.assertEqual(sent(kernel, MSG_DATA)[-1], encode_data(b"ABCDE"))
            self.assertEqual(ser.output_pending(), 0)
        finally:
            ser.close()

    def test_partial_message_write_drops_the_connection(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            kernel.write_partial = 2
            ser.write(b"ABCDE")
            self.assertTrue(wait_for(lambda: not ser.driver_present()), "corrupt stream kept")
            self.assertEqual(bytes(ser.pending), b"ABCDE", "bytes lost with the connection")
        finally:
            ser.close()

    def test_backlog_is_held_while_the_driver_is_away(self):
        ser, kernel = make_ser()
        try:
            ser.write(b"HELD")
            self.assertEqual(bytes(ser.pending), b"HELD")
            self.assertEqual(ser.write_fds(), [], "busy-loop while the driver is away")
            attach(ser, kernel)
            ser.service([ser._wake_r], [])
            self.assertEqual(sent(kernel, MSG_DATA), [encode_data(b"HELD")])
        finally:
            ser.close()

    def test_discard_output(self):
        ser, _ = make_ser()
        try:
            ser.write(b"drop me")
            self.assertEqual(ser.output_pending(), 7)
            self.assertTrue(ser.discard_output())
            self.assertEqual(ser.output_pending(), 0)
        finally:
            ser.close()

    def test_write_overflow(self):
        ser, _ = make_ser()
        try:
            with self.assertRaises(BufferError):
                ser.write(b"x" * (PENDING_LIMIT + 1))
        finally:
            ser.close()

    def test_dead_pipe(self):
        ser, kernel = make_ser()
        try:
            attach(ser, kernel)
            kernel.fail_write = True
            with self.assertRaises(OSError):
                ser.write(b"AT\r")
            with self.assertRaises(OSError):
                ser.write(b"AT\r")
        finally:
            ser.close()

    def test_open_terminal_refuses(self):
        ser, _ = make_ser()
        try:
            with self.assertRaises(ValueError):
                ser.open_terminal()
        finally:
            ser.close()

    def test_close_stops_the_reader_and_closes_the_wake_sockets(self):
        kernel = FakePipeKernel()
        ser, _ = make_ser(kernel)
        attach(ser, kernel)
        wake_r, wake_w = ser._wake_r, ser._wake_w
        ser.close()
        self.assertTrue(kernel.closed, "no pipe instance was closed")
        self.assertEqual(wake_r.fileno(), -1)
        self.assertEqual(wake_w.fileno(), -1)
        self.assertFalse(ser._reader.is_alive())


@unittest.skipUnless(sys.platform == "win32", "ctypes.set_last_error is Windows only")
class KernelCancelRaceTests(unittest.TestCase):
    """The poll timeout and a message's arrival can cross: the wait times out, the read completes,
    then CancelIoEx finds nothing to cancel. The message was already taken from the pipe."""

    class FakeKernel32:
        WAIT_TIMEOUT = 258

        def __init__(self, message, cancelled=False):
            self.message, self.cancelled, self.buffer = message, cancelled, None

        def CreateEventW(self, *args):
            return 1

        def CloseHandle(self, handle):
            return 1

        def ReadFile(self, handle, buf, size, read, overlapped):
            self.buffer = buf
            ctypes.set_last_error(997)              # ERROR_IO_PENDING
            return 0

        def WriteFile(self, handle, data, size, written, overlapped):
            ctypes.set_last_error(997)
            return 0

        def WaitForSingleObject(self, handle, ms):
            return self.WAIT_TIMEOUT

        def CancelIoEx(self, handle, overlapped):
            return 0                                # nothing left to cancel: it completed

        def GetOverlappedResult(self, handle, overlapped, done, wait):
            if self.cancelled:
                ctypes.set_last_error(995)          # ERROR_OPERATION_ABORTED
                return 0
            if self.buffer is not None:
                ctypes.memmove(self.buffer, self.message, len(self.message))
            done._obj.value = len(self.message)
            return 1

    def kernel(self, fake):
        from modem_serial_pipe import _PipeKernel
        k = _PipeKernel.__new__(_PipeKernel)
        k._k32 = fake
        k._invalid = -1
        return k

    def test_message_completed_at_the_timeout_is_returned_not_dropped(self):
        rts_up = bytes((0x10, 0x07))                # CONTROL: DTR | RTS | OPEN
        self.assertEqual(self.kernel(self.FakeKernel32(rts_up)).read(1, 4096, 0.01), rts_up)

    def test_cancelled_read_returns_nothing(self):
        self.assertEqual(self.kernel(self.FakeKernel32(b"x", cancelled=True)).read(1, 4096, 0.01), b"")

    def test_write_completed_at_the_timeout_counts_as_sent(self):
        self.assertEqual(self.kernel(self.FakeKernel32(b"abc")).write(1, b"abc", 0.01), 3)

    def test_cancelled_write_reports_nothing_sent(self):
        self.assertEqual(self.kernel(self.FakeKernel32(b"abc", cancelled=True)).write(1, b"abc", 0.01), 0)

    class ConnectKernel32(FakeKernel32):
        """Records the order of calls around a ConnectNamedPipe that times out."""

        def __init__(self, cancelled=True):
            super().__init__(b"", cancelled)
            self.calls = []

        def ConnectNamedPipe(self, handle, overlapped):
            self.calls.append("connect")
            ctypes.set_last_error(997)              # ERROR_IO_PENDING
            return 0

        def CancelIoEx(self, handle, overlapped):
            self.calls.append("cancel")
            return 1

        def GetOverlappedResult(self, handle, overlapped, done, wait):
            self.calls.append("settle" if wait else "peek")
            return super().GetOverlappedResult(handle, overlapped, done, wait)

        def CloseHandle(self, handle):
            self.calls.append("close-event")
            return 1

    def test_a_connect_that_times_out_is_cancelled_and_settled_before_its_memory_goes(self):
        """The kernel completes a cancelled connect into its OVERLAPPED and signals its event. Freeing
        them first (as the accept loop did five times a second with no driver) corrupted the heap:
        workers died in python312.dll within seconds of a port being removed."""
        fake = self.ConnectKernel32(cancelled=True)
        self.assertFalse(self.kernel(fake).connect(1, 0.01))
        self.assertEqual(fake.calls, ["connect", "cancel", "settle", "close-event"])

    def test_a_client_that_attaches_as_the_connect_is_cancelled_is_kept(self):
        fake = self.ConnectKernel32(cancelled=False)
        self.assertTrue(self.kernel(fake).connect(1, 0.01))
        self.assertEqual(fake.calls, ["connect", "cancel", "settle", "close-event"])


@unittest.skipUnless(sys.platform == "win32", "requires Windows named pipes")
class Win32IntegrationTests(unittest.TestCase):
    """Exercises the real kernel32 path: a genuine client connects to the
    pipe El-Modem creates, bytes cross both ways, and the server re-arms."""

    # A byte-stream pipe blocks indefinitely on a synchronous read, so the
    # client is opened overlapped and every transfer is bounded. A test that
    # hangs is far less useful than one that fails.
    GENERIC_READ_WRITE = 0xC0000000
    OPEN_EXISTING = 3
    FILE_FLAG_OVERLAPPED = 0x40000000
    ERROR_IO_PENDING = 997
    WAIT_OBJECT_0 = 0

    def setUp(self):
        # A unique name per test: the server is a single-instance pipe, so a
        # leftover instance from a previous test would make CreateNamedPipe
        # fail with ERROR_PIPE_BUSY.
        self.NAME = "\\\\.\\pipe\\ElModemTest%d_%d" % (os.getpid(), _next_name())
        self.ser = PipeSerial(device=self.NAME)
        self.addCleanup(self.ser.close)
        self.ctypes, self.wintypes, self.k32 = self._bind()

    @staticmethod
    def _bind():
        """Fully typed kernel32 handles.

        Without argtypes ctypes marshals a Python str as char*, which a W
        function misreads; every name below would come out as garbage.
        """
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        k32.WaitNamedPipeW.restype = wintypes.BOOL
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.HANDLE]
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_char_p, wintypes.DWORD,
                                 ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_OVERLAPPED)]
        k32.ReadFile.restype = wintypes.BOOL
        k32.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_char_p, wintypes.DWORD,
                                  ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_OVERLAPPED)]
        k32.WriteFile.restype = wintypes.BOOL
        k32.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED),
                                            ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]
        k32.GetOverlappedResult.restype = wintypes.BOOL
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
        k32.CancelIoEx.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.SetNamedPipeHandleState.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
                                                ctypes.POINTER(wintypes.DWORD),
                                                ctypes.POINTER(wintypes.DWORD)]
        k32.SetNamedPipeHandleState.restype = wintypes.BOOL
        return ctypes, wintypes, k32

    def _overlapped(self):
        event = self.k32.CreateEventW(None, True, False, None)
        overlapped = _OVERLAPPED()
        overlapped.hEvent = event
        return overlapped, event

    def _await(self, overlapped, event, done, handle, what, timeout_s=10.0):
        ctypes, wintypes, k32 = self.ctypes, self.wintypes, self.k32
        waited = k32.WaitForSingleObject(event, int(timeout_s * 1000))
        if waited != self.WAIT_OBJECT_0:
            k32.CancelIoEx(handle, ctypes.byref(overlapped))
            self.fail("%s timed out after %ss" % (what, timeout_s))
        if not k32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                       ctypes.byref(done), False):
            self.fail("%s failed: %s" % (what, ctypes.WinError(ctypes.get_last_error())))

    def _client(self, timeout_s=10.0):
        ctypes, wintypes, k32 = self.ctypes, self.wintypes, self.k32
        # WaitNamedPipeW returns immediately with FILE_NOT_FOUND when the name
        # does not exist yet, so its timeout argument cannot cover the server's
        # startup. Poll instead, the same way the driver's own broker retries.
        deadline = time.monotonic() + timeout_s
        while True:
            if k32.WaitNamedPipeW(self.NAME, 200):
                handle = k32.CreateFileW(self.NAME, self.GENERIC_READ_WRITE, 0, None,
                                         self.OPEN_EXISTING, self.FILE_FLAG_OVERLAPPED, None)
                if handle != wintypes.HANDLE(-1).value and handle:
                    # The driver's side of protocol 2: message mode, HELLO first,
                    # then HELLO and STATUS come back.
                    mode = wintypes.DWORD(0x00000002)       # PIPE_READMODE_MESSAGE
                    if not k32.SetNamedPipeHandleState(handle, ctypes.byref(mode), None, None):
                        self.fail("client message mode: %s" % ctypes.WinError(ctypes.get_last_error()))
                    self._client_write(handle, encode_hello())
                    self.assertEqual(self._client_read(handle), encode_hello())
                    self.assertEqual(self._client_read(handle)[0], MSG_STATUS)
                    return handle
            if time.monotonic() >= deadline:
                self.fail("server never published %s (dead=%s): %s"
                          % (self.NAME, self.ser._dead, ctypes.WinError(ctypes.get_last_error())))
            time.sleep(POLL_S)

    def _client_read(self, handle, size=256, timeout_s=10.0):
        ctypes, wintypes, k32 = self.ctypes, self.wintypes, self.k32
        buffer = ctypes.create_string_buffer(size)
        overlapped, event = self._overlapped()
        done = wintypes.DWORD()
        try:
            if not k32.ReadFile(handle, buffer, size, ctypes.byref(done), ctypes.byref(overlapped)):
                if ctypes.get_last_error() != self.ERROR_IO_PENDING:
                    self.fail("client ReadFile failed: %s" % ctypes.WinError(ctypes.get_last_error()))
                self._await(overlapped, event, done, handle, "client read", timeout_s)
            return buffer.raw[:done.value]
        finally:
            k32.CloseHandle(event)

    def _client_write(self, handle, data, timeout_s=10.0):
        ctypes, wintypes, k32 = self.ctypes, self.wintypes, self.k32
        overlapped, event = self._overlapped()
        done = wintypes.DWORD()
        try:
            if not k32.WriteFile(handle, data, len(data), ctypes.byref(done), ctypes.byref(overlapped)):
                if ctypes.get_last_error() != self.ERROR_IO_PENDING:
                    self.fail("client WriteFile failed: %s" % ctypes.WinError(ctypes.get_last_error()))
                self._await(overlapped, event, done, handle, "client write", timeout_s)
            return done.value
        finally:
            k32.CloseHandle(event)

    def test_client_connects_and_data_flows_both_ways(self):
        handle = self._client()
        try:
            self.assertTrue(wait_for(self.ser.driver_present), "driver never seen as present")
            # Driver -> terminal
            self.ser.write(b"\r\nCONNECT 9600\r\n")
            self.assertEqual(self._client_read(handle), encode_data(b"\r\nCONNECT 9600\r\n"))
            # Terminal -> driver, with DTR raised first
            self._client_write(handle, encode_control(CONTROL_DTR | CONTROL_RTS | CONTROL_OPEN))
            self.assertTrue(wait_for(self.ser.client_present), "DTR never seen")
            self.assertEqual(self._client_write(handle, encode_data(b"ATD5551212\r\n")), 13)
            self.assertTrue(wait_for(lambda: not self.ser._rx.empty()),
                            "server never received the client's bytes")
            data, dropped = self.ser.service([self.ser._wake_r], [])
            self.assertEqual(data, b"ATD5551212\r\n")
            self.assertFalse(dropped)
        finally:
            self.k32.CloseHandle(handle)

    def test_server_rearms_after_the_client_leaves(self):
        handle = self._client()
        self.assertTrue(wait_for(self.ser.driver_present))
        self._client_write(handle, encode_control(CONTROL_DTR))
        self.assertTrue(wait_for(self.ser.client_present))
        self.k32.CloseHandle(handle)
        self.assertTrue(wait_for(lambda: not self.ser.driver_present()),
                        "presence never cleared after client exit")
        self.assertTrue(self.ser.service([self.ser._wake_r], [])[1], "lost driver is not a DTR drop")
        # A second client must be able to attach to the fresh instance.
        second = self._client()
        try:
            self.assertTrue(wait_for(self.ser.driver_present), "server did not re-arm")
            self.ser.write(b"OK\r\n")
            self.assertEqual(self._client_read(second), encode_data(b"OK\r\n"))
        finally:
            self.k32.CloseHandle(second)


class SupervisorValidationTests(unittest.TestCase):
    def test_pipe_spec_validation(self):
        from modem_supervisor import ModemSpec
        ModemSpec("modem-1", "M1", serial="pipe").validate()
        ModemSpec("modem-1", "M1", serial="pipe", serial_device="Other").validate()
        with self.assertRaises(ValueError):
            ModemSpec("modem-1", "M1", serial="pipe", serial_device="bad name").validate()
        with self.assertRaises(ValueError):
            ModemSpec("modem-1", "M1", serial="pipe", serial_baud=7).validate()
        with self.assertRaises(ValueError):
            ModemSpec("modem-1", "M1", serial="bogus").validate()

    def test_add_defaults_to_the_driver_pipe_name(self):
        import tempfile
        from pathlib import Path
        from modem_supervisor import Supervisor
        with tempfile.TemporaryDirectory() as folder:
            supervisor = Supervisor(Path(folder) / "modems.json")
            spec = supervisor.add(serial="pipe")
            self.assertEqual(spec.serial_device, "")
            with self.assertRaises(ValueError):
                supervisor.add(serial="pipe", device="bad name")


if __name__ == "__main__":
    unittest.main()