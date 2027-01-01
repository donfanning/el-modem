"""The network serial port with signals (RFC 2217)."""
import contextlib
import io
import random
import select
import socket
import struct
import sys
import time
import unittest
from unittest import mock

import modem_serial_rfc2217 as rfc
from modem_dce import DTE_BACKLOG_BITS, dte_read_fds, run_pty
from modem_serial_rfc2217 import (AYT, BINARY, BRK, COM_PORT, DO, DONT, ECHO, IAC, SB, SE, SGA, TIMING_MARK, WILL,
                                  WONT, Rfc2217Serial)

from serial_port import open_port_warning


def com(command, value=b""):
    return bytes((IAC, SB, COM_PORT, command)) + bytes(value).replace(b"\xff", b"\xff\xff") + bytes((IAC, SE))


HELLO = bytes((IAC, WILL, COM_PORT, IAC, WILL, BINARY, IAC, DO, BINARY, IAC, DO, SGA))


class PortCase(unittest.TestCase):
    def setUp(self):
        self.ser = Rfc2217Serial("127.0.0.1", 0)
        self.addCleanup(self.ser.close)
        self.address = self.ser._srv.getsockname()

    def client(self, hello=HELLO):
        c = socket.create_connection(self.address)
        self.addCleanup(c.close)
        c.settimeout(2)
        self.pump()
        if hello:
            c.sendall(hello)
            self.pump()
            c.sendall(bytes((IAC, WONT, TIMING_MARK)))
            self.pump()
        self.read(c)
        return c

    def pump(self, seconds=0.1):
        """What the modem's loop gets in that time; in five passes at least, as a busy machine can lose it in one."""
        out, dropped, passes, end = b"", False, 0, time.monotonic() + seconds
        while time.monotonic() < end or passes < 5:
            passes += 1
            r, w, _ = select.select(self.ser.fds(), self.ser.write_fds(), [], 0.02)
            data, drop = self.ser.service(r, w)
            out, dropped = out + data, dropped or drop
        return out, dropped

    def steps(self, count):
        """What each pass of the modem's loop gets: data, DTR off, BREAKs."""
        time.sleep(0.05)
        passes = []
        for _ in range(count):
            readable = select.select(self.ser.fds(), [], [], 0)[0]
            passes.append(self.ser.service(readable, []) + (self.ser.take_break_events(),))
        return passes

    def read(self, c):
        self.pump(0.05)
        out = b""
        c.setblocking(False)
        try:
            while True:
                piece = c.recv(65536)
                if not piece:
                    break
                out += piece
        except BlockingIOError:
            pass
        c.settimeout(2)
        return out

    def ask(self, c, command, value=b""):
        c.sendall(com(command, value))
        return self.read(c)


class TelnetTests(PortCase):
    def test_every_byte_crosses_both_ways(self):
        c = self.client()
        everything = bytes(range(256)) * 8 + b"\r\0\r\n\xff\xff\r"
        c.sendall(everything.replace(b"\xff", b"\xff\xff"))
        self.assertEqual(self.pump(), (everything, False))
        self.ser.write(everything)
        self.assertEqual(self.read(c), everything.replace(b"\xff", b"\xff\xff"))

    def test_a_split_anywhere_changes_nothing(self):
        stream = (HELLO + b"AT\xff\xffX" + com(1, struct.pack(">I", 57600)) + b"\xff\xf1one" + com(5, b"\x09") + b"two"
                  + com(5, b"\x08") + bytes((IAC, BRK)) + b"three")
        for step in (1, 2, 3, 5, 7):
            port = mock.Mock(client_baud=lambda baud: baud, client_control=lambda value: value)
            telnet = rfc.TelnetPort(port)
            for i in range(0, len(stream), step):
                telnet.feed(stream[i:i + step])
            data = b"".join(call.args[0] for call in port.client_data.call_args_list)
            self.assertEqual(data, b"AT\xffXonetwothree")
            port.client_break.assert_called_once_with()
            self.assertIn(com(101, struct.pack(">I", 57600)), bytes(telnet.replies))

    def test_garbage_never_breaks_it(self):
        dice = random.Random(2217)
        for _ in range(300):
            port = self.ser
            port._reset_client()
            port._telnet = telnet = rfc.TelnetPort(port)
            for _ in range(20):
                telnet.feed(bytes(dice.choice((IAC, IAC, SB, SE, WILL, DO, DONT, WONT, COM_PORT, dice.randrange(256)))
                                  for _ in range(dice.randrange(1, 60))))
            self.assertLessEqual(len(telnet._sub), rfc.MAX_SUBOPTION + 1)
        port._telnet = None
        port._reset_client()

    def test_a_plain_telnet_client(self):
        c = socket.create_connection(self.address)
        self.addCleanup(c.close)
        offer = self.read(c)
        self.assertIn(bytes((IAC, WILL, ECHO)), offer)
        self.assertEqual(self.ser.signals()["RTS"], True)
        self.assertTrue(self.ser.client_present())
        c.sendall(bytes((IAC, DO, ECHO, IAC, DO, SGA, IAC, WONT, COM_PORT, IAC, DONT, BINARY)) + b"ATZ\r\0AT\r\n")
        self.assertEqual(self.pump(), (b"ATZ\rAT\r\n", False))
        self.read(c)
        self.ser.write(b"\r\nOK\r\n\rx")
        self.assertEqual(self.read(c), b"\r\nOK\r\n\r\0x")
        self.assertFalse(self.ser.send_break())                      # nobody would hear of it

    def test_answers_do_not_loop(self):
        c = self.client()
        c.sendall(HELLO * 3 + bytes((IAC, WILL, SGA, IAC, WONT, 24)))
        self.assertEqual(self.read(c), b"")
        c.sendall(bytes((IAC, WILL, 24, IAC, DO, 24, IAC, DO, TIMING_MARK, IAC, AYT)))
        self.assertEqual(self.read(c), bytes((IAC, DONT, 24, IAC, WONT, 24, IAC, WILL, TIMING_MARK))
                         + b"\r\n[EL-MODEM]\r\n")

    def test_urgent_data_mark_stays_in_the_stream(self):
        c = self.client()
        c.sendall(b"unwanted" + com(5, b"\5") + bytes((IAC,)))
        c.send(bytes((242,)), socket.MSG_OOB)
        c.sendall(b"b")
        # Windows does not tell that data is urgent when it stays in line.
        self.assertEqual(self.pump(), (b"unwantedb" if sys.platform == "win32" else b"b", False))
        self.assertEqual(self.ser.take_break_events(), 1)            # commands still count


class ComPortTests(PortCase):
    def test_speed(self):
        c = self.client()
        self.assertEqual(self.ask(c, 1, bytes(4)), com(101, struct.pack(">I", 115200)))
        self.assertEqual(self.ask(c, 1, struct.pack(">I", 1200)), com(101, struct.pack(">I", 1200)))
        self.assertEqual(self.ser.get_dte_baud(), 1200)
        self.assertEqual(self.ask(c, 1, struct.pack(">I", 12345)), com(101, struct.pack(">I", 1200)))
        c.close()
        self.pump()
        self.assertEqual(self.ser.get_dte_baud(), 115200)            # the next client finds the modem's own

    def test_character_format(self):
        c = self.client()
        self.assertEqual(self.ser.get_dte_character_format(), (3, 1))
        self.assertEqual(self.ask(c, 2, b"\7"), com(102, b"\7"))
        self.assertEqual(self.ask(c, 3, b"\3"), com(103, b"\3"))
        self.assertEqual(self.ask(c, 4, b"\1"), com(104, b"\1"))
        self.assertEqual(self.ser.get_dte_character_format(), (5, 1))        # 7E1
        self.assertEqual(self.ask(c, 2, b"\5"), com(102, b"\7"))             # 5 bits: not on this modem
        c.sendall(b"\xc1\xd4")
        self.assertEqual(self.pump()[0], b"AT")
        self.assertTrue(self.ser.set_dte_character_format(1, 3))
        self.assertEqual(self.ask(c, 4, b"\0"), com(104, b"\2"))
        for code in range(1, 7):
            for parity in range(4):
                self.assertTrue(self.ser.set_dte_character_format(code, parity))
                self.assertEqual(self.ser.get_dte_character_format(), (code, parity if code in (2, 5) else 1))

    def test_dtr_drop_is_one_drop(self):
        c = self.client()
        c.sendall(com(5, b"\x08"))
        self.assertEqual(self.pump(), (b"", False))
        c.sendall(b"last" + com(5, b"\x09") + b"later")
        time.sleep(.05)
        passes = [self.ser.service([self.ser._conn], []), self.ser.service([], []), self.ser.service([], [])]
        self.assertEqual(passes, [(b"last", False), (b"", True), (b"later", False)])
        self.assertFalse(self.ser.client_present())
        self.assertTrue(self.ser.terminal_present())
        self.assertIn(com(105, b"\x09"), self.read(c))
        c.close()
        self.assertEqual(self.pump(), (b"", False))                  # it was down already

    def test_disconnect_is_a_drop_after_its_data(self):
        c = self.client()
        c.sendall(b"ATH")
        c.close()
        self.assertEqual(self.pump(), (b"ATH", True))
        self.ser.write(b"ignored")
        self.assertEqual(self.ser.output_pending(), 0)
        self.assertEqual(self.ser.signals()["RTS"], False)

    def test_rts_holds_the_output_only_with_rts_flow_control(self):
        c = self.client()
        self.ser.update_lines(False, False, True, True)
        self.assertIn(com(105, b"\x0c"), self.ask(c, 5, b"\x0c"))
        self.read(c)
        self.ser.write(b"wait")
        self.assertEqual(self.read(c), b"")
        self.assertEqual(self.ser.output_pending(), 4)
        self.assertEqual(self.ask(c, 5, b"\x0b"), com(105, b"\x0b") + b"wait")
        self.ask(c, 5, b"\x0c")
        self.ser.update_lines(False, False, True, False)
        self.ser.write(b"now")
        self.assertEqual(self.read(c), b"now")

    def test_client_pause_and_purge(self):
        c = self.client()
        c.sendall(com(8))
        self.pump()
        self.ser.write(b"old")
        self.assertEqual(self.read(c), b"")
        self.assertEqual(self.ask(c, 12, b"\1"), b"")                # nothing at all while it wants a pause
        self.ser.write(b"new")
        c.sendall(com(9))
        self.assertEqual(self.read(c), com(112, b"\1") + b"new")
        c.sendall(b"typed" + com(12, b"\2") + b"kept")
        self.assertEqual(self.pump()[0], b"kept")

    def test_modem_lines(self):
        c = self.client()
        self.ser.update_lines(False, False, True, True)
        self.assertEqual(self.read(c), com(107, b"\x33"))            # DSR and CTS came on
        self.ser.update_lines(False, True, True, True)
        self.assertEqual(self.read(c), com(107, b"\x74"))            # RI
        self.ser.update_lines(True, False, True, True)
        self.assertEqual(self.read(c), com(107, b"\xbc"))            # DCD on, the ring ended
        self.ser.update_lines(True, False, True, True)
        self.assertEqual(self.read(c), b"")
        self.ser.update_lines(True, False, True, True, backlog=DTE_BACKLOG_BITS)
        self.assertEqual(self.read(c), com(107, b"\xa1"))
        c.sendall(com(11, b"\x80"))
        self.pump()
        self.ser.update_lines(True, False, True, True, backlog=DTE_BACKLOG_BITS)
        self.assertEqual(self.read(c), com(111, b"\x80") + com(107, b"\x80"))      # what it asks for now, it gets now
        self.ser.update_lines(True, False, True, True)
        self.assertEqual(self.read(c), b"")                          # CTS: not asked for

    def test_break_both_ways(self):
        c = self.client()
        self.assertFalse(self.ser.send_break())                      # the client has to ask for it (RFC 2217: mask 0)
        self.assertEqual(self.ask(c, 10, b"\x10"), com(110, b"\x10"))
        self.assertTrue(self.ser.send_break(300))
        self.assertEqual(self.read(c), com(106, b"\x10"))
        c.sendall(b"x" + com(5, b"\5") + com(5, b"\5") + com(5, b"\6") + b"y" + bytes((IAC, BRK)))
        time.sleep(.05)
        self.assertEqual((self.ser.service([self.ser._conn], [])[0], self.ser.take_break_events()), (b"x", 0))
        self.assertEqual(self.pump()[0], b"y")
        self.assertEqual(self.ser.take_break_events(), 2)
        self.assertEqual(self.ser.take_break_events(), 0)

    def test_break_goes_ahead_of_waiting_data(self):
        c = self.client()
        self.ask(c, 10, b"\x10")
        c.sendall(com(8))
        self.pump()
        self.ser.write(b"after")
        self.assertTrue(self.ser.place_break_before_pending_output())
        self.assertTrue(self.ser.send_break())
        c.sendall(com(9))
        self.assertEqual(self.read(c), com(106, b"\x10") + b"after")

    def full(self, c):
        """The client stopped reading: the socket takes nothing more."""
        while not self.ser._out:
            self.ser.write(b"\xffold\r" * 800)
        self.ser.write(b"waiting")

    def test_nothing_unsent_is_beyond_a_purge(self):
        c = self.client()
        self.ask(c, 10, b"\x10")
        self.full(c)
        self.assertLessEqual(len(self.ser._wire), 1)                 # at most half of a doubled 255
        self.assertTrue(self.ser.send_break())
        self.assertTrue(self.ser.discard_output())
        self.ser.write(b"new")
        got = b""
        while not got.endswith(b"new"):
            got += self.read(c)
        self.assertNotIn(b"waiting", got)
        self.assertEqual(got[-len(com(106, b"\x10")) - 3:], com(106, b"\x10") + b"new")

    def test_a_partly_sent_piece_is_split_right(self):
        for binary in (True, False):
            telnet = rfc.TelnetPort(mock.Mock())
            if binary:
                telnet._us.add(BINARY)
            data = b"abc\r\nx\xffy\r\xff\r"
            code = telnet.encode(data)
            for octets in range(1, len(code) + 1):
                taken, rest = telnet.sent_of(data, octets)
                self.assertLessEqual(len(rest), 1)
                self.assertEqual(code[:octets] + rest + telnet.encode(data[taken:]), code)
        self.assertEqual(telnet.sent_of(b"abc\r\nxyz", 4), (4, b""))

    def test_a_slow_reader_gets_every_byte_once(self):
        for hello in (HELLO, bytes((IAC, DONT, BINARY))):
            c = self.client(hello)
            dice = random.Random(5)
            data = bytes(dice.choice((255, 13, 10, 0, 65)) for _ in range(60000))
            binary = BINARY in self.ser._telnet._us
            self.ser.write(data)
            got = b""
            while self.ser._out or self.ser._wire:
                got += c.recv(777)
                self.pump(0.001)
            got += self.read(c)
            got = got.replace(b"\xff\xff", b"\xff")
            if not binary:
                got = got.replace(b"\r\0", b"\r")
            self.assertEqual(got, data)
            c.close()
            self.pump()

    def test_flow_settings_are_kept_and_told(self):
        c = self.client()
        self.assertEqual(self.ask(c, 5, b"\0"), com(105, b"\1"))
        self.assertEqual(self.ask(c, 5, b"\3"), com(105, b"\3"))
        self.assertEqual(self.ask(c, 5, b"\x0d"), com(105, b"\x10"))
        self.assertEqual(self.ask(c, 5, b"\x11"), com(105, b"\3"))   # DCD flow control: not here
        self.assertEqual(self.ask(c, 5, b"\x63"), b"")
        self.assertEqual(self.ask(c, 0), com(100, b"EL-MODEM"))


class PortLifeTests(PortCase):
    def test_second_client_is_turned_away(self):
        first = self.client()
        second = socket.create_connection(self.address)
        self.addCleanup(second.close)
        self.pump()
        second.settimeout(1)
        self.assertEqual(second.recv(10), b"")
        first.sendall(b"AT")
        self.assertEqual(self.pump(), (b"AT", False))

    def test_a_sender_is_paused_and_dtr_still_counts(self):
        """A client that ignores CTS and the request to pause fills one small buffer; DTR behind that is not lost."""
        c = self.client()
        busy = [True]

        def readers():
            return dte_read_fds(self.ser, online=True, flow_control=3,
                                backlog_bits=lambda: DTE_BACKLOG_BITS if busy[0] else 0)
        readers()
        self.assertEqual(self.read(c), com(108))
        c.sendall(b"x" * 3000)
        self.assertEqual(self.pump(), (b"", False))
        self.assertIn(self.ser._conn, self.ser.fds())
        c.sendall(com(5, b"\x09"))
        self.assertEqual(self.pump(), (b"", True))
        self.ser.discard_input()                                     # as the modem does when that ended its data mode
        c.sendall(b"y" * 9000)
        self.pump()
        self.assertNotIn(self.ser._conn, self.ser.fds())             # now its writes block
        busy[0] = False
        readers()
        self.assertEqual(self.pump()[0], b"y" * 9000)
        self.assertIn(com(109), self.read(c))

    def test_a_port_open_to_the_network_is_warned_about(self):
        self.assertIsNone(open_port_warning(*self.ser.address()))
        with mock.patch.object(rfc, "Rfc2217Serial") as port, contextlib.redirect_stderr(io.StringIO()) as said:
            port.return_value.address.return_value = ("0.0.0.0", 9100)
            port.return_value.fds.side_effect = KeyboardInterrupt
            port.return_value.name = "test"
            port.return_value.supported_dte_baud_rates.return_value = ()
            port.return_value.supported_dte_character_formats.return_value = ((), ())
            run_pty(None, serial_rfc2217="0.0.0.0:9100")
        self.assertIn("open to the network (0.0.0.0:9100) without a password", said.getvalue())

    def test_output_is_bounded(self):
        c = self.client()
        c.sendall(com(8))
        self.pump()
        self.ser.write(b"z" * rfc.OUTPUT_LIMIT)
        with self.assertRaises(BufferError):
            self.ser.write(b"z")
        self.assertTrue(self.ser.discard_output())
        self.ser.write(b"z")

    def test_a_client_that_asks_and_never_reads_is_not_read_either(self):
        c = self.client()
        self.ser._wire += b"x" * rfc.OUTPUT_LIMIT
        self.assertNotIn(self.ser._conn, self.ser.fds())

    def test_a_client_that_never_reads_is_told_the_latest_only(self):
        c = self.client()
        self.ser._wire += b"x" * 10
        with mock.patch.object(self.ser, "_conn", wraps=self.ser._conn) as conn:
            conn.send = mock.Mock(side_effect=BlockingIOError)
            for ring in range(2001):
                self.ser.update_lines(False, bool(ring % 2), True, True)
                self.ser.hold_input(bool(ring % 2))
        self.assertLess(len(self.ser._wire), 50)
        self.ser.update_lines(True, False, True, True)
        self.assertEqual(self.read(c).count(com(107, b"\xbb")), 1)

    def test_a_paused_client_that_keeps_asking_is_dropped(self):
        c = self.client()
        c.sendall(com(8))
        self.pump()
        self.ser._wire += b"x" * rfc.OUTPUT_LIMIT
        self.assertEqual(self.pump(), (b"", True))

    def test_a_held_drop_keeps_what_the_modem_still_wants(self):
        """&D0: the call goes on, and so does the data."""
        c = self.client()
        self.ser.hold_input(True)
        c.sendall(b"file" + com(5, b"\x09") + b"more")
        self.assertEqual(self.pump(), (b"", True))
        self.ser.hold_input(False)
        self.assertEqual(self.pump(), (b"filemore", False))

    def test_held_data_is_not_read_as_commands_when_the_call_ends(self):
        c = self.client()
        self.ser.hold_input(True, True)
        c.sendall(b"ATZ\r" + bytes((IAC, BRK)))
        self.assertEqual(self.pump(), (b"", False))
        self.ser.hold_input(False, False)
        self.ser.client_told()
        c.sendall(bytes((IAC, WONT, TIMING_MARK)))
        c.sendall(b"ATDT1\r")
        self.assertEqual(self.pump(), (b"ATDT1\r", False))
        self.assertEqual(self.ser.take_break_events(), 1)
        self.ser.hold_input(True, True)                              # DTR ended the data mode: only what came before
        c.sendall(b"ATZ\r" + com(5, b"\x09") + com(5, b"\x08") + b"AT\r")
        self.assertEqual(self.pump(), (b"", True))
        self.ser.discard_input()
        self.ser.hold_input(True, False)
        self.ser.hold_input(False, False)
        self.assertEqual(self.pump(), (b"AT\r", False))

    def test_data_behind_a_break_is_not_read_as_commands_either(self):
        c = self.client()
        for ends_the_call in (True, False):
            self.ser.hold_input(True, True)
            c.sendall(b"file" + bytes((IAC, BRK)) + b"ATZ\r")
            self.pump()
            self.ser.hold_input(False, True)
            self.assertEqual(self.ser.service([], []), (b"file", False))
            self.ser.hold_input(False, True)
            self.assertEqual((self.ser.service([], []), self.ser.take_break_events()), ((b"", False), 1))
            if not ends_the_call:
                self.ser.expect_commands()                           # the BREAK led to command mode (AT\K)
            self.ser.hold_input(False, False)
            self.assertEqual(self.ser.service([], []), (b"" if ends_the_call else b"ATZ\r", False))

    def test_commands_behind_a_signal_that_ends_the_data_mode_outlive_the_call(self):
        c = self.client()
        drop, brk = com(5, b"\x09") + com(5, b"\x08"), bytes((IAC, BRK))
        for signal, dtr_ends_it, break_ends_it, kept in (
                (drop, True, False, b"AT\r"), (drop, False, True, b""),                  # &D2, &D0
                (brk, True, True, b"AT\r"), (brk, True, False, b"")):                    # \K0 with LAPM, \K5
            with self.subTest(signal=signal, dtr=dtr_ends_it, brk=break_ends_it):
                self.ser.hold_input(False, True, dtr_ends_it=dtr_ends_it, break_ends_it=break_ends_it)
                self.pump()
                c.sendall(b"file" + signal + b"AT\r")
                readable = select.select([self.ser._conn], [], [], 3)[0]
                self.assertEqual(self.ser.service(readable, []), (b"file", False))
                self.ser.hold_input(False, False)                    # the carrier went in that pass
                self.assertEqual(self.ser.service([], []), (b"", signal == drop))
                self.assertEqual(self.ser.take_break_events(), int(signal == brk))
                self.assertEqual(self.ser.service([], []), (kept, False))

    def test_data_on_its_way_when_the_call_ends_is_not_read_as_commands(self):
        c = self.client()
        self.ser.hold_input(True, True)
        c.setblocking(False)
        blocked = 0
        while blocked < 20:                                          # a file fills the port and every buffer before it
            try:
                c.send(b"file")
                blocked = 0
            except BlockingIOError:
                blocked += 1
                self.pump(0.01)
        self.read(c)
        self.ser.data_mode_over()
        self.ser.write(b"NO CARRIER")
        self.ser.hold_input(False, False)
        c.setblocking(True)
        self.assertEqual(self.pump(0.3), (b"", False))
        c.sendall(b"\rATZ\r" + bytes((IAC, BRK)))                    # sent before it could know
        told = self.read(c)
        self.assertLess(told.index(bytes((IAC, DO, TIMING_MARK))), told.index(b"NO CARRIER"))
        self.assertEqual(told.count(TIMING_MARK), 1)
        c.sendall(bytes((IAC, WONT, TIMING_MARK)) + b"ATDT1\r")
        self.assertEqual(self.pump(), (b"ATDT1\r", False))
        self.assertEqual(self.ser.take_break_events(), 1)

    def test_data_is_dropped_until_the_client_can_have_heard_of_the_end(self):
        """RTS off keeps NO CARRIER here, so a program goes on with its file."""
        for before in (b"last words", b""):
            with self.subTest(before=before):
                c = self.client()
                self.ser.hold_input(False, True)
                self.ser.update_lines(True, False, True, True)
                c.sendall(com(5, b"\x0c"))
                self.pump()
                self.ser.write(before)
                self.read(c)
                self.ser.hold_input(False, False)                    # a hang-up in signalling comes before the pass
                self.assertEqual(self.pump(), (b"", False))
                self.ser.write(b"NO CARRIER")
                self.ser.client_told()
                c.sendall(b"\rATI3\r")
                self.assertEqual(self.pump(), (b"", False))
                self.assertNotIn(TIMING_MARK, self.read(c))
                c.sendall(b"\rATI3\r" + com(5, b"\x0b") + b"\rATI3\r")
                told = self.read(c)
                self.assertTrue(told.endswith(before + bytes((IAC, DO, TIMING_MARK)) + b"NO CARRIER"), told)
                c.sendall(bytes((IAC, WONT, TIMING_MARK)) + b"AT\r")
                self.assertEqual(self.pump(), (b"AT\r", False))
                c.close()
                self.pump()

    def test_dcd_falls_behind_the_mark(self):
        mark, fallen = bytes((IAC, DO, TIMING_MARK)), com(107, b"\x38")
        for rts in (True, False):
            with self.subTest(rts=rts):
                c = self.client()
                self.ser.hold_input(False, True)
                self.ser.update_lines(True, False, True, True)
                c.sendall(com(5, b"\x0b" if rts else b"\x0c"))
                self.read(c)
                self.ser.data_mode_over()
                self.ser.update_lines(False, False, True, True)
                self.assertEqual(self.read(c), b"")
                self.ser.write(b"NO CARRIER")
                self.ser.client_told()
                if rts:
                    self.assertEqual(self.read(c), mark + fallen + b"NO CARRIER")
                else:                                                # held up by RTS: the text, and the mark with it
                    self.assertEqual(self.read(c), fallen)
                    c.sendall(com(5, b"\x0b"))
                    self.assertTrue(self.read(c).endswith(mark + b"NO CARRIER"))
                c.close()
                self.pump()

    def test_a_quiet_modem_asks_for_the_mark_as_well(self):
        """ATQ1: nothing tells the client."""
        c = self.client()
        self.ser.hold_input(False, True)
        self.ser.hold_input(False, False)
        self.assertEqual(self.read(c), b"")
        self.ser.client_told()
        self.assertEqual(self.read(c), bytes((IAC, DO, TIMING_MARK)))
        c.sendall(bytes((IAC, WONT, TIMING_MARK)) + b"AT\r")
        self.assertEqual(self.pump(), (b"AT\r", False))

    def test_a_drop_on_its_way_when_the_call_ends_still_makes_way_for_commands(self):
        c = self.client()
        self.ser.hold_input(False, True)
        self.ser.hold_input(False, False)
        c.sendall(b"file" + com(5, b"\x09") + com(5, b"\x08") + b"AT\r")
        self.assertEqual(self.pump(), (b"AT\r", True))
        c.sendall(bytes((IAC, WONT, TIMING_MARK)) + b"ATI\r")
        self.assertEqual(self.pump(), (b"ATI\r", False))

    def test_a_plain_client_loses_what_is_here_already_and_can_type_at_once(self):
        c = self.client(hello=None)
        self.ser.hold_input(True, True)
        c.sendall(b"file\rATZ\r")
        select.select([self.ser._conn], [], [], 3)
        self.ser.hold_input(False, False)
        c.sendall(b"AT\r")
        self.assertEqual(self.pump(), (b"AT\r", False))

    def test_after_an_escape_commands_need_no_mark(self):
        c = self.client()
        self.ser.hold_input(False, True)
        self.ser.hold_input(False, False, call_up=True)
        c.sendall(b"ATH\r")
        self.assertEqual(self.pump(), (b"ATH\r", False))

    def test_a_held_drop_waits_for_commands_behind_a_break(self):
        """\\K0 with LAPM and &D2: the BREAK had already ended the data mode for the terminal."""
        c = self.client()
        self.ser.hold_input(True, True, break_ends_it=True)
        c.sendall(b"file" + bytes((IAC, BRK)) + b"ATI\r" + com(5, b"\x09") + com(5, b"\x08") + b"AT\r")
        self.assertEqual(self.steps(2), [(b"file", False, 0), (b"", False, 1)])
        self.ser.expect_commands()                                   # as the modem does then
        self.ser.hold_input(True, False)                             # the line is still busy
        self.assertEqual(self.steps(3), [(b"ATI\r", False, 0), (b"", True, 0), (b"", False, 0)])
        self.ser.hold_input(False, False)
        self.assertEqual(self.steps(1), [(b"AT\r", False, 0)])

    def test_a_new_dashboard_terminal_keeps_its_commands_behind_the_last_ones_drop(self):
        for dtr_ends_it in (True, False):
            self.ser.open_terminal().terminal_write(b"file")
            self.ser.release_terminal()
            terminal = self.ser.open_terminal()
            terminal.terminal_write(b"AT\r")
            self.ser.hold_input(False, True, dtr_ends_it=dtr_ends_it)
            self.ser.hold_input(False, False)
            self.assertEqual(self.ser.service([], []), (b"", True))
            self.assertEqual(self.ser.service([], []), (b"AT\r" if dtr_ends_it else b"", False))
            self.assertEqual(terminal.take_terminal_discard(), not dtr_ends_it)
            self.ser.release_terminal()
            while self.ser._in:
                self.ser.service([], [])

    def test_the_dashboard_terminal_waits_and_forgets_as_well(self):
        terminal = self.ser.open_terminal()
        self.ser.hold_input(True, True)
        terminal.terminal_write(b"file" * 2000 + b"ATZ\r")
        self.assertEqual(self.ser.service([], []), (b"", False))
        self.ser.hold_input(False, False)
        self.assertEqual((terminal.take_terminal_discard(), terminal.take_terminal_discard()), (True, False))
        terminal.terminal_write(b"AT\r")
        self.assertEqual(self.ser.service([], []), (b"AT\r", False))

    def test_a_client_that_drops_the_option_is_not_stuck(self):
        c = self.client()
        self.ser.update_lines(False, False, True, True)
        self.ask(c, 5, b"\x0c")
        c.sendall(com(8) + bytes((IAC, WONT, COM_PORT)))
        self.assertEqual(self.pump(), (b"", False))
        self.ser.write(b"OK")
        self.assertTrue(self.read(c).endswith(bytes((IAC, DONT, COM_PORT)) + b"OK"))

    def test_dashboard_terminal(self):
        terminal = self.ser.open_terminal()
        terminal.terminal_write(b"AT\r")
        self.assertEqual(self.ser.service([], []), (b"AT\r", False))
        self.assertEqual((self.ser.signals()["TR"], self.ser.signals()["RTS"]), (True, True))
        self.ser.write(b"\xffOK")
        self.assertEqual(terminal.terminal_read(), b"\xffOK")
        late = socket.create_connection(self.address)
        self.addCleanup(late.close)
        self.pump()
        late.settimeout(1)
        self.assertEqual(late.recv(10), b"")
        terminal.terminal_write(b"typed")
        self.ser.release_terminal(terminal)
        self.assertEqual([self.ser.service([], []) for _ in range(3)],      # as when a program closes the port
                         [(b"typed", False), (b"", True), (b"", False)])
        self.client()
        with self.assertRaises(ValueError):
            self.ser.open_terminal()

    def test_dashboard_terminal_does_not_hide_a_disconnect(self):
        c = self.client()
        c.sendall(bytes((IAC, BRK)) + b"late")
        c.close()
        time.sleep(.05)
        self.ser.service([self.ser._conn], [])
        self.assertIsNotNone(self.ser._conn)
        self.ser._receive()                                          # the end, with "late" and the drop still to come
        self.assertTrue(self.ser.fds())                              # Windows cannot select() on nothing
        waiting = socket.create_connection(self.address)
        self.addCleanup(waiting.close)
        self.ser.open_terminal().terminal_write(b"AT")
        self.assertEqual([self.ser.service([], []) for _ in range(3)], [(b"late", False), (b"", True), (b"AT", False)])

    def test_closing_the_modem_drops_its_lines(self):
        c = self.client()
        self.ser.update_lines(True, False, True, False)
        self.read(c)
        self.ser.close()
        self.assertEqual(c.recv(100), com(107, b"\x0b"))


class LostClientTests(PortCase):
    def test_patience_follows_the_round_trip(self):
        trip = rfc.RoundTrip()
        self.assertEqual(trip.timeout(), 1.0)
        trip.measured(0.01)
        self.assertEqual(trip.timeout(), 1.0)                        # RFC 6298's floor
        slow = rfc.RoundTrip()
        for _ in range(20):
            slow.measured(3.0)
        self.assertGreater(slow.timeout(), 3.0)
        slow.measured(12.0)
        self.assertGreater(slow.timeout(), 10.0)

    def test_the_round_trip_is_measured_on_the_connection(self):
        c = self.client(hello=None)
        self.assertIsNone(self.ser._mark_sent)                       # a raw client is never asked
        c.sendall(HELLO)
        self.assertIn(bytes((IAC, DO, TIMING_MARK)), self.read(c))
        before = self.ser.give_up_after()
        self.ser._mark_sent -= 5.0
        c.sendall(bytes((IAC, WONT, TIMING_MARK)))
        self.pump()
        self.assertGreater(self.ser.give_up_after(), 5 * before)
        self.assertIsNone(self.ser._mark_sent)
        self.assertNotIn(TIMING_MARK, self.ser._telnet._him)

    def test_a_client_whose_system_answers_nothing_is_dropped(self):
        self.client()
        self.ser._checked -= 10
        with mock.patch.object(rfc, "_unanswered_for", return_value=self.ser.give_up_after() - 1):
            self.assertEqual(self.pump(0.02), (b"", False))
        self.ser._checked -= 10
        with mock.patch.object(rfc, "_unanswered_for", return_value=self.ser.give_up_after()):
            self.assertEqual(self.pump(0.02), (b"", True))
        self.client()                                                # and the port is free again


if __name__ == "__main__":
    unittest.main()
