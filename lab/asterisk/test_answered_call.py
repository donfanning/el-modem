"""An incoming call through the whole DCE loop: a real SIP server, a scripted caller, and a scripted modem session."""
import contextlib
import io
import os
import socket
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "audio-peer"))

from modem_dce import OnlineAudioSession, run_pty
from modem_serial_rfc2217 import Rfc2217Serial
from sip_uas import parse_message


class Serial:
    supports_modem_control = False
    terminal_kind = "TCP"

    def __init__(self):
        self.modem, self.dte = socket.socketpair()
        self.modem.setblocking(False)
        self.dte.settimeout(0.05)
        self.name, self.stop, self.out = "answered-call-test", threading.Event(), bytearray()

    def fds(self):
        return [self.modem.fileno()]

    def write_fds(self):
        return []

    def write(self, data):
        self.out.extend(data)

    def service(self, readable, writable=()):
        if self.stop.is_set():
            raise KeyboardInterrupt
        if self.modem.fileno() in readable:
            with contextlib.suppress(BlockingIOError):
                return self.modem.recv(4096), False
        return b"", False

    def close(self):
        self.modem.close()


class Session(OnlineAudioSession):
    """Trains at once. ``lost`` ends the link; ``released`` ends the LAPM release that ATH starts."""
    lost = False
    released = None                              # None: no LAPM link, so ATH hangs up at once
    speed = 28800
    sent = b""

    def feed_terminal_bytes(self, data):
        self.sent += data

    @property
    def line_speed(self):
        return self.speed

    trained = True

    @property
    def negotiation_complete(self):
        return self.trained

    @property
    def link_lost(self):
        return self.lost

    failed = False

    def failure_cause(self):
        return "test"

    def request_v42_release(self):
        return self.released is not None

    def v42_release_complete(self):
        return bool(self.released)

    def v42_release_timeout(self):
        return 30.0


def udp_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(3)
    return sock


def free_port():
    with udp_socket() as sock:
        return sock.getsockname()[1]


class AnsweredCallTests(unittest.TestCase):
    port = Serial

    def setUp(self):
        self.serial, self.caller, self.sessions = self.port(), udp_socket(), []
        self.sip_port, self.tag, self.call_id = free_port(), "caller1", f"{uuid.uuid4()}@test"
        self.release, self.trains = None, True

        def make_session(*args, **kwargs):
            session = Session(*args, **kwargs)
            session.released = self.release
            session.trained = self.trains
            self.sessions.append(session)
            return session
        self.patch = mock.patch("modem_dce.OnlineAudioSession", side_effect=make_session)
        self.patch.start()
        self.log = io.StringIO()
        self.modem = threading.Thread(target=run_pty, args=(None,), daemon=True, kwargs=dict(
            sip_host="127.0.0.1", sip_port=self.sip_port, media_host="127.0.0.1", media_port=free_port(),
            dial_host="127.0.0.1", line_mode="ms", negotiate=True, serial_backend=self.serial))
        self.modem.start()
        self.command("ATE0", "OK")
        self.command("AT+MS=V34,1,300,33600", "OK")
        self.serial.out.clear()

    def tearDown(self):
        self.serial.stop.set()
        self.modem.join(5)
        self.patch.stop()
        self.caller.close()
        self.serial.dte.close()
        self.assertFalse(self.modem.is_alive())

    def until(self, condition, what, timeout=3.0):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, f"{what}; terminal has {bytes(self.serial.out)!r}")
            time.sleep(0.01)

    def text(self):
        return self.serial.out.decode().split()

    def command(self, line, result, timeout=1.0):
        before = len(self.serial.out)
        self.serial.dte.sendall(line.encode() + b"\r")
        self.until(lambda: result.encode() in self.serial.out[before:], f"no {result} to {line}", timeout)

    def send(self, start, cseq, to, body=""):
        self.caller.sendto((
            f"{start} SIP/2.0\r\nVia: SIP/2.0/UDP 127.0.0.1:{self.caller.getsockname()[1]};branch=z9hG4bK{uuid.uuid4().hex}\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={self.tag}\r\nTo: {to}\r\nCall-ID: {self.call_id}\r\n"
            f"Contact: <sip:caller@127.0.0.1:{self.caller.getsockname()[1]}>\r\n"
            f"CSeq: {cseq}\r\nContent-Length: {len(body)}\r\n\r\n{body}").encode(), ("127.0.0.1", self.sip_port))

    def receive(self, start):
        while True:
            data, _ = self.caller.recvfrom(65535)
            line, headers, _ = parse_message(data)
            if line.startswith(start):
                return headers

    def ring_and_answer(self):
        self.send("INVITE sip:modem@127.0.0.1", "1 INVITE", "<sip:modem@127.0.0.1>",
                  "v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio 40000 RTP/AVP 0\r\n")
        self.until(lambda: b"RING" in self.serial.out, "no RING")
        self.serial.dte.sendall(b"ATA\r")
        return self.receive("SIP/2.0 200")["to"]

    def connect(self):
        to = self.ring_and_answer()
        self.send("ACK sip:modem@127.0.0.1", "1 ACK", to)
        self.until(lambda: b"CONNECT" in self.serial.out, "no CONNECT")
        self.serial.out.clear()
        return to

    def settle(self):
        """Long enough for a result that should not come."""
        time.sleep(0.5)
        return b" ".join(bytes(self.serial.out).split())

    def escape_and_hang_up(self):
        time.sleep(1.1)
        self.serial.dte.sendall(b"+++")
        self.until(lambda: b"OK" in self.serial.out, "no OK to +++", 3)
        self.serial.out.clear()
        self.serial.dte.sendall(b"ATH0\r")

    def test_the_terminal_works_while_the_ack_is_awaited(self):
        to = self.ring_and_answer()
        self.command("AT", "OK", timeout=0.6)
        self.assertEqual(self.sessions, [], "started before the caller's ACK")
        self.send("ACK sip:modem@127.0.0.1", "1 ACK", to)
        self.until(lambda: b"CONNECT" in self.serial.out, "no CONNECT")
        self.assertEqual(len(self.sessions), 1)

    def test_a_call_given_up_before_its_ack_never_starts(self):
        to = self.ring_and_answer()
        self.serial.out.clear()
        self.command("ATH", "OK")
        self.send("ACK sip:modem@127.0.0.1", "1 ACK", to)
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"OK")
        self.assertEqual(self.sessions, [])

    def test_ath_on_an_answered_call_says_ok_and_nothing_more(self):
        self.connect()
        self.escape_and_hang_up()
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"OK")

    def test_data_read_as_the_call_ends_is_not_a_command(self):
        # The carrier went in the very pass that read it: the file's next line was run as a command.
        self.connect()
        service = self.serial.service

        def last_pass(readable, writable=()):
            self.serial.service = service
            self.sessions[0].lost = True
            return b"ATI3\r", False
        self.serial.service = last_pass
        self.until(lambda: b"NO CARRIER" in self.serial.out, "no NO CARRIER")
        self.assertEqual(self.settle(), b"NO CARRIER")
        self.command("AT", "OK")

    def training(self, answer=b"ATA\r"):
        """An answered call whose session is up and still training."""
        self.trains = False
        self.send("INVITE sip:modem@127.0.0.1", "1 INVITE", "<sip:modem@127.0.0.1>",
                  "v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio 40000 RTP/AVP 0\r\n")
        if answer:
            self.until(lambda: b"RING" in self.serial.out, "no RING")
            self.serial.dte.sendall(answer)
        self.send("ACK sip:modem@127.0.0.1", "1 ACK", self.receive("SIP/2.0 200")["to"])
        self.until(lambda: self.sessions, "no session")

    def test_a_key_gives_up_a_call_that_is_still_training(self):
        # As for a dialled call (V.250 6.3.5). It was swallowed, ATH too, until training ended (2026-12-22).
        self.training()
        self.settle()
        self.serial.out.clear()
        self.serial.dte.sendall(b"\r")
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"NO CARRIER")
        self.command("AT", "OK")

    def test_what_follows_the_command_at_once_is_not_a_key_that_ends_the_call(self):
        # V.250 5.6.1: not in the first 125 ms. A terminal may end its line with CR and LF, or send more.
        self.training(b"ATA\r\n")
        self.assertNotIn(b"NO CARRIER", self.settle())
        self.serial.dte.sendall(b"\n")                          # later, a line feed is a key like any other
        self.receive("BYE ")
        self.assertIn(b"NO CARRIER", self.settle())

    def test_typing_does_not_end_a_call_that_was_answered_automatically(self):
        # S0 has no command that a key could abort. A program may poll while it waits for CONNECT.
        self.command("ATS0=1", "OK")
        self.training(answer=None)
        self.settle()
        self.serial.out.clear()
        self.command("AT", "OK")
        self.command("ATZ", "ERROR")                            # would leave the call half gone
        self.serial.dte.sendall(b"ATA\r\n x\r")
        self.assertNotIn(b"NO CARRIER", self.settle())
        self.assertEqual(self.sessions[0].sent, b"", "what is typed now is no data for the far end")
        self.serial.out.clear()
        self.serial.dte.sendall(b"ATH\r")                       # but this does
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"OK")

    def test_a_command_read_as_the_training_fails_is_still_answered(self):
        # Before CONNECT what the terminal sends is no data yet.
        self.command("ATS0=1", "OK")
        self.training(answer=None)
        self.settle()
        self.serial.out.clear()
        service = self.serial.service

        def last_pass(readable, writable=()):
            self.serial.service = service
            self.sessions[0].failed = True
            return b"ATS0?\r", False
        self.serial.service = last_pass
        self.until(lambda: b"NO CARRIER" in self.serial.out, "no NO CARRIER")
        self.assertEqual(self.settle(), b"NO CARRIER 1 OK")

    def test_no_setting_can_hide_the_connect_of_a_call_that_s0_answered(self):
        # ATQ1 was taken as harmless. The call then went into data mode without a CONNECT.
        lines = ("ATQ1", "ATE1", "ATV0", "ATX0", "ATS0?Q1", "ATI3V0", "AT&V Q1", "ATS0=0", "ATH0Q1")
        self.command("ATS0=1", "OK")
        self.trains = False
        self.send("INVITE sip:modem@127.0.0.1", "1 INVITE", "<sip:modem@127.0.0.1>",
                  "v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio 40000 RTP/AVP 0\r\n")
        to = self.receive("SIP/2.0 200")["to"]
        for line in lines:                                      # answered, and the caller has yet to confirm it
            self.command(line, "ERROR")
        self.send("ACK sip:modem@127.0.0.1", "1 ACK", to)
        self.until(lambda: self.sessions, "no session")
        self.settle()
        for line in lines:                                      # and training
            self.command(line, "ERROR")
        for line in ("AT", "ATI3S0?", "AT+MS?", "AT&V"):
            self.command(line, "OK")
        self.serial.out.clear()
        self.sessions[0].trained = True
        self.until(lambda: b"\r\nCONNECT" in self.serial.out, "no CONNECT")

    def test_an_automatically_answered_call_carries_data_after_connect(self):
        self.command("ATS0=1", "OK")
        self.training(answer=None)
        self.serial.dte.sendall(b"AT")                          # half a command when CONNECT comes
        self.settle()
        self.sessions[0].trained = True
        self.until(lambda: b"CONNECT" in self.serial.out, "no CONNECT")
        self.serial.dte.sendall(b"H\rhello")
        self.until(lambda: self.sessions[0].sent == b"H\rhello", "data lost")

    def test_a_lost_link_says_no_carrier_once(self):
        self.connect()
        self.sessions[0].lost = True
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"NO CARRIER")

    def test_the_callers_hangup_says_no_carrier_once(self):
        to = self.connect()
        self.send("BYE sip:modem@127.0.0.1", "2 BYE", to)
        self.receive("SIP/2.0 200")
        self.assertEqual(self.settle(), b"NO CARRIER")

    def test_commands_typed_with_ath_wait_for_the_release_too(self):
        # One write held all three, and only the first saw the state the ATH0 before it had made.
        self.release = False
        self.connect()
        time.sleep(1.1)
        self.serial.dte.sendall(b"+++")
        self.until(lambda: b"OK" in self.serial.out, "no OK to +++", 3)
        self.serial.out.clear()
        self.serial.dte.sendall(b"ATH0\rATS7=61\rATS7?\r")
        self.assertEqual(self.settle(), b"OK")
        self.sessions[0].released = True
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"OK OK 061 OK" if b"061" in self.serial.out else b"OK OK 61 OK")

    def test_held_input_that_overflows_leaves_nothing_behind(self):
        self.release = False
        self.connect()
        self.escape_and_hang_up()
        self.until(lambda: b"OK" in self.serial.out, "no OK to ATH0")
        self.serial.out.clear()
        self.serial.dte.sendall(b"ATS7=61\r")                   # typed, and waiting for its CR to count
        self.assertEqual(self.settle(), b"")
        self.serial.dte.sendall(b"AT" + b"X" * 2000 + b"\r")
        self.until(lambda: b"ERROR" in self.serial.out, "no ERROR")
        self.serial.dte.sendall(b"\r")                          # used to run the ATS7=61
        self.serial.dte.sendall(b"ATS7=62\r" + b"X" * 2000)
        time.sleep(0.1)
        self.serial.dte.sendall(b"ATS7=61\r")                   # still the line that was cut off
        self.settle()
        self.assertEqual(self.text(), ["ERROR", "ERROR"])
        self.sessions[0].released = True
        self.receive("BYE ")
        self.settle()
        self.serial.out.clear()
        self.serial.dte.sendall(b"\rATS7?\r")
        self.until(lambda: b"OK" in self.serial.out, "no answer")
        self.assertNotIn(b"6", self.serial.out.replace(b"060", b"").replace(b"60", b""))

    def test_ati4_names_the_kind_of_port(self):
        self.command("ATI4", "TERMINAL=TCP")

    def test_a_56k_call_below_the_minimum_does_not_connect(self):
        self.command("AT+MS=V90,1,33600,56000", "OK")
        to = self.ring_and_answer()
        self.send("ACK sip:modem@127.0.0.1", "1 ACK", to)
        self.receive("BYE ")
        self.assertNotIn(b"CONNECT", self.settle())
        self.assertEqual(self.text()[-2:], ["NO", "CARRIER"])
        self.assertEqual(self.text().count("CARRIER"), 1)

    def test_commands_are_answered_while_lapm_releases_the_link(self):
        # A far end that never answers DISC kept the modem silent for 17 s after ATH's OK (2026-12-22).
        self.release = False
        self.connect()
        self.escape_and_hang_up()
        self.until(lambda: b"OK" in self.serial.out, "no OK to ATH0")
        for line, result in (("AT", "OK"), ("ATI3", "OK"), ("ATS7?", "OK"), ("AT+MS?", "+MS:"), ("BOGUS", "ERROR")):
            self.command(line, result, timeout=0.6)
        self.assertEqual(len(self.sessions), 1)
        self.serial.out.clear()
        # What could disturb the call that is still releasing waits, and so does everything typed after it.
        self.serial.dte.sendall(b"ATS7=61\rATS7?\r")
        self.assertEqual(self.settle(), b"")
        self.sessions[0].released = True
        self.receive("BYE ")
        self.assertEqual(self.settle(), b"OK 061 OK" if b"061" in self.serial.out else b"OK 61 OK")


class NetworkSerial(Rfc2217Serial):
    """The RFC 2217 port with a client that answers timing marks as pyserial does, at once and whatever it is doing."""
    MARK, NO_MARK = bytes((255, 253, 6)), bytes((255, 252, 6))

    def __init__(self):
        super().__init__(port=0)
        self.out, self.told, self.stop, self.at_dcd_off = bytearray(), bytearray(), threading.Event(), b""
        self.dte = socket.create_connection(self.address())
        self.dte.sendall(bytes((255, 251, 44)))                     # WILL COM-PORT-OPTION
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        with contextlib.suppress(OSError):
            while piece := self.dte.recv(4096):
                self.told += piece
                self.dte.sendall(self.NO_MARK * piece.count(self.MARK))
                states = piece.split(bytes((255, 250, 44, 107)))[1:]
                if self.at_dcd_off and states and not states[-1][0] & 0x80:
                    self.dte.sendall(self.at_dcd_off)
                    self.at_dcd_off = b""

    def write(self, data):
        self.out += data
        super().write(data)

    def service(self, readable, writable=()):
        if self.stop.is_set():
            raise KeyboardInterrupt
        return super().service(readable, writable)


class NetworkPortTests(AnsweredCallTests):
    """The same calls through the RFC 2217 port."""
    port = NetworkSerial

    def test_a_program_that_acts_on_dcd_alone_is_heard(self):
        to = self.connect()
        self.settle()
        self.serial.at_dcd_off = b"ATS0?\r"
        self.serial.dte.sendall(b"\rATI3\r" * 100)
        self.send("BYE sip:modem@127.0.0.1", "2 BYE", to)
        self.until(lambda: b"OK" in self.serial.out, "no answer to the command")
        self.assertEqual(self.settle(), b"NO CARRIER 0 OK")

    def test_a_file_goes_on_until_no_carrier_can_be_heard(self):
        # The far end hangs up while RTS holds NO CARRIER: the client cannot know yet.
        self.command("AT&K3", "OK")
        to = self.connect()
        self.serial.dte.sendall(bytes((255, 250, 44, 5, 12, 255, 240)))         # RTS off
        self.settle()
        self.serial.told.clear()
        self.send("BYE sip:modem@127.0.0.1", "2 BYE", to)
        self.until(lambda: b"NO CARRIER" in self.serial.out, "no NO CARRIER")
        for _ in range(5):
            self.serial.dte.sendall(b"\rATI3\r")
            time.sleep(0.1)
        self.assertEqual(self.settle(), b"NO CARRIER")
        self.serial.dte.sendall(b"\rATI3\r" + bytes((255, 250, 44, 5, 11, 255, 240)) + b"\rATI3\r")
        self.until(lambda: b"NO CARRIER" in self.serial.told, "RTS on brings nothing")
        self.assertLess(self.serial.told.index(self.serial.MARK), self.serial.told.index(b"NO CARRIER"))
        self.assertEqual(self.settle(), b"NO CARRIER")
        self.command("AT", "OK")


if __name__ == "__main__":
    unittest.main()
