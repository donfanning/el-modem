"""TODO item 15 (Don, 2026-12-13): a V.34 start-up that fails to train ends with NO CARRIER after its one call; the
modem never redials (the terminal program does), and nothing carries between calls: every dial negotiates the best it
can from the full configured menu. The previous call's trailing media never reaches the next dial."""
import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "audio-peer"))

import modem_dce
from modem_dce import OnlineAudioSession, run_pty, v8_menu_names
from v8 import V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34

FULL = V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22
MENU = V8_MOD_V32 | V8_MOD_V22


class MenuNamesTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(v8_menu_names(MENU), ["V.32bis", "V.22bis"])


class CallRecordTests(unittest.TestCase):
    def dce(self):
        from modem_dce import AtDce
        dce = AtDce(dial=lambda number: None)
        dce.feed(b"ATE0\r")
        dce.feed(b"ATD1001\r")
        return dce

    def test_the_failed_calls_record_says_what_else_the_far_end_offered(self):
        dce = self.dce()
        dce.note_call_fallback(cause="ended without data mode", far_end_also_offered=["V.32bis", "V.22bis"])
        dce.notify_call_progress("NO CARRIER")
        self.assertEqual(dce.last_call["fallback"]["far_end_also_offered"], ["V.32bis", "V.22bis"])
        dce.feed(b"ATD1001\r")
        dce.notify_call_progress("NO CARRIER")
        self.assertNotIn("fallback", dce.last_call)              # each call its own record


class NextDialDceTests(unittest.TestCase):
    """run_pty with a scripted session per call: one call per ATD; what the next ATD's session is built with."""

    def run_dials(self, scripts, commands, *, seconds=20.0, stale_stream=False, answer_stream=False,
                  answer_delay=(0.0,), spray=0):
        shared = {"out": bytearray(), "dials": [], "sessions": [], "calls": []}
        reserve = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        reserve.bind(("127.0.0.1", 0))
        media_port = reserve.getsockname()[1]
        reserve.close()
        sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sink.bind(("127.0.0.1", 0))
        stop_streams = threading.Event()
        finals = (b"CONNECT", b"NO CARRIER", b"BUSY", b"VOICE", b"NO ANSWER")

        def results():
            out = bytes(shared["out"])
            return sum(out.count(r) for r in finals)

        def rtp_stream(ssrc, until, noise, sock=None):
            import math
            import random
            from g711 import linear_to_ulaw
            rnd = random.Random(ssrc)
            seq, ts = 0, 0
            out = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                while not stop_streams.is_set() and not until():
                    samples = ([int(rnd.gauss(0, 3000)) for _ in range(160)] if noise else
                               [int(3000 * math.sin(2 * math.pi * 440 * (ts + i) / 8000)) for i in range(160)])
                    payload = bytes(linear_to_ulaw(max(-32768, min(32767, v))) for v in samples)
                    header = bytes([0x80, 0]) + seq.to_bytes(2, "big") + ts.to_bytes(4, "big") + ssrc.to_bytes(4, "big")
                    out.sendto(header + payload, ("127.0.0.1", media_port))
                    seq, ts = (seq + 1) & 0xFFFF, ts + 160
                    time.sleep(0.02)
            finally:
                if sock is None:
                    out.close()

        class FakeSerial:
            def __init__(self):
                self.modem, self.dte = socket.socketpair()
                self.modem.setblocking(False)
                self.name = "next-dial-test"
                self.supports_modem_control = False
                self.closed = False
                self.started = time.monotonic()
                self.sent = 0
                self.last_result_at = None

            def fds(self):
                return [self.modem.fileno()]

            def write_fds(self):
                return []

            def write(self, data):
                shared["out"].extend(data)

            def service(self, readable, writable=()):
                now = time.monotonic()
                done = results()
                if done >= self.sent and self.sent < len(commands):
                    if self.last_result_at is None:
                        self.last_result_at = now
                    if now - self.last_result_at > 0.3:              # the terminal redials a moment later
                        self.sent += 1
                        self.last_result_at = None
                        return commands[self.sent - 1], False
                if done >= len(commands):
                    if self.last_result_at is None:
                        self.last_result_at = now
                    if now - self.last_result_at > 1.0:               # watch for any extra result
                        raise KeyboardInterrupt
                if now - self.started > seconds:
                    raise KeyboardInterrupt
                data = b""
                if self.modem.fileno() in readable:
                    try:
                        data = self.modem.recv(4096)
                    except BlockingIOError:
                        pass
                return data, False

            def close(self):
                self.closed = True
                self.modem.close()

        class FakeSipServer:
            negotiated_codec = "pcmu"

            def __init__(self, *args, **kwargs):
                pass

            def start(self):
                pass

            def hangup(self):
                pass

            def close(self):
                pass

        class FakeSipCall:
            def __init__(self, *args, **kwargs):
                self.on_connected = kwargs["on_connected"]
                self.on_failed = kwargs["on_failed"]
                self.on_hangup = kwargs["on_hangup"]
                self.audio_codec = "pcmu"
                self.cleared = threading.Event()
                shared["calls"].append(self)

            def dial(self, number, timeout=None):
                shared["dials"].append(number)
                shared.setdefault("ring_limits", []).append(timeout)
                attempt = len(shared["dials"])
                if spray and attempt == 1:
                    # More identities than one call may retire, then one past the cap that keeps sending into the next
                    # call's ringing and answered call (Codex review 1304).
                    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    for i in range(spray):
                        header = bytes([0x80, 0, 0, 1, 0, 0, 0, 0]) + (0x9000 + i).to_bytes(4, "big")
                        out.sendto(header + bytes(160), ("127.0.0.1", media_port))
                    out.close()

                    def omitted():
                        # From the very endpoint every call's SDP names, as a single remote modem reuses it.
                        time.sleep(0.1)
                        rtp_stream(0x7777, lambda: results() >= 3, True, sink)
                    threading.Thread(target=omitted, daemon=True).start()
                if stale_stream and attempt == 1:
                    for delay, ssrc in ((0.0, 0x1111), (0.1, 0x4444), (0.2, 0x5555)):
                        def later(delay=delay, ssrc=ssrc):
                            time.sleep(delay)
                            rtp_stream(ssrc, lambda: len(shared["dials"]) >= 2 and results() >= 2, True)
                        threading.Thread(target=later, daemon=True).start()
                delay = answer_delay[min(attempt - 1, len(answer_delay) - 1)]
                if delay:
                    time.sleep(delay)
                script = scripts[min(attempt - 1, len(scripts) - 1)]
                self.on_connected(sink.getsockname())
                if answer_stream and attempt == 2:
                    started = time.monotonic()
                    # From the address the answer's SDP named, as a real far end sends.
                    threading.Thread(target=rtp_stream, args=(0x3333, lambda: time.monotonic() - started > 0.6, False,
                                                              sink), daemon=True).start()
                if script[0] == "hangup":
                    def remote_bye():
                        self.cleared.set()
                        self.on_hangup()
                    threading.Timer(0.4, remote_bye).start()

            def hangup(self):
                self.cleared.set()

        class Scripted(OnlineAudioSession):
            @property
            def failed(self):
                if self._script[0] == "hangup":
                    return False
                return (self._script[0] == "fail" and time.monotonic() - self._created > 0.3) or super().failed

            @property
            def negotiation_complete(self):
                return self._script[0] == "connect" and time.monotonic() - self._created > 0.3

            def fallback_menu(self, remote_hangup=False):
                if self._script[0] == "hangup":
                    return self._script[1] if remote_hangup else None
                return self._script[1]

            def failure_cause(self):
                return "engine failed: training repeated without change (scripted)"

            def handle_rtp_datagram(self, source, packet, **kwargs):
                ssrc = int.from_bytes(packet[8:12], "big")
                self._rx_ssrcs[ssrc] = self._rx_ssrcs.get(ssrc, 0) + 1
                return super().handle_rtp_datagram(source, packet, **kwargs)

        def make_session(*args, **kwargs):
            index = len(shared["sessions"])
            shared["sessions"].append(dict(kwargs, at=time.monotonic()))
            session = Scripted(*args, **kwargs)
            session._script = scripts[min(index, len(scripts) - 1)]
            session._rx_ssrcs = {}
            shared["sessions"][-1]["rx_ssrcs"] = session._rx_ssrcs
            return session

        serial = FakeSerial()
        serial.dte.sendall(b"AT+MS=V34,1,300,33600\r")              # the product default (V.34 automode)
        try:
            with mock.patch("modem_dce.SipIncomingCallServer", FakeSipServer), \
                    mock.patch("modem_dce.SipOriginateCall", FakeSipCall), \
                    mock.patch("modem_dce.OnlineAudioSession", side_effect=make_session):
                run_pty(None, sip_host="127.0.0.1", media_host="127.0.0.1", media_port=media_port,
                        dial_host="127.0.0.1", line_mode="ms", negotiate=True, serial_backend=serial)
        finally:
            stop_streams.set()
            sink.close()
            serial.dte.close()
        shared["out"] = bytes(shared["out"])
        return shared

    def results(self, out):
        hits = []
        for line in out.split(b"\r\n"):
            for r in (b"CONNECT", b"NO CARRIER", b"BUSY", b"VOICE", b"NO ANSWER"):
                if line.startswith(r):
                    hits.append(r)
        return hits

    def test_one_call_per_atd_and_every_dial_negotiates_from_the_full_menu(self):
        """Don 2026-12-13: the modem never redials, and there is no memory of offerings between calls."""
        s = self.run_dials([("fail", MENU), ("fail", MENU), ("fail", None)],
                           [b"ATD1001\r", b"ATDL\r", b"ATD1001\r"])
        self.assertEqual(s["dials"], ["1001", "1001", "1001"])           # one call per ATD
        self.assertEqual(self.results(s["out"]), [b"NO CARRIER"] * 3, s["out"])
        allow = [x["chain"]["allow"] for x in s["sessions"]]
        self.assertTrue(allow[0] & V8_MOD_V34)
        self.assertEqual(allow, [allow[0]] * 3)                            # the same full menu every time

    def test_s7_bounds_the_ringing(self):
        s = self.run_dials([("fail", None), ("fail", None)], [b"ATD1001\r", b"ATS7=45D1001\r"])
        self.assertEqual(s["ring_limits"], [60.0, 45.0])

    def test_far_end_hanging_up_after_a_phase4_stall_is_one_call_and_no_carrier(self):
        s = self.run_dials([("hangup", MENU), ("connect", None)], [b"ATD1001\r", b"ATD1001\r"])
        allow = [x["chain"]["allow"] for x in s["sessions"]]
        self.assertEqual(s["dials"], ["1001", "1001"])
        self.assertEqual(allow[1], allow[0])
        self.assertEqual(self.results(s["out"]), [b"NO CARRIER", b"CONNECT"], s["out"])

    def test_the_previous_calls_trailing_media_never_reaches_the_next_dial(self):
        """Wizard's Rainbow, 2026-12-13: the failed call's far end kept sending after our BYE; with a quick redial
        those packets would be the next call's call progress (VOICE) or reach its receiver. Its own stream, a foreign
        stream and an SSRC restart all keep arriving through the next dial's ringing and answered call."""
        s = self.run_dials([("fail", MENU), ("connect", None)], [b"ATD1001\r", b"ATD1001\r"],
                           stale_stream=True, answer_stream=True, answer_delay=(0.0, 1.0))
        self.assertNotIn(b"VOICE", s["out"])
        self.assertEqual(self.results(s["out"]), [b"NO CARRIER", b"CONNECT"], s["out"])
        first, second = s["sessions"]
        for ssrc in (0x1111, 0x4444, 0x5555):
            with self.subTest(ssrc=hex(ssrc)):
                self.assertGreater(first["rx_ssrcs"].get(ssrc, 0), 0)
                self.assertEqual(second["rx_ssrcs"].get(ssrc, 0), 0)
        self.assertGreater(second["rx_ssrcs"].get(0x3333, 0), 0)

    def test_a_call_that_overflowed_refuses_the_next_dial_once(self):
        """Codex 1304/1306: a call past CALL_STREAMS_MAX cannot have all its streams retired, and an unrecorded one
        sent from the endpoint the next call's SDP names would reach that call. The next dial is refused (NO CARRIER,
        no INVITE); the dial after it proceeds and hears none of the old stream, only its own."""
        s = self.run_dials([("fail", MENU), ("connect", None)], [b"ATD1001\r", b"ATD1001\r", b"ATD1001\r"],
                           spray=modem_dce.CALL_STREAMS_MAX + 16, answer_stream=True, answer_delay=(0.0, 1.0))
        self.assertNotIn(b"VOICE", s["out"])
        self.assertEqual(self.results(s["out"]), [b"NO CARRIER", b"NO CARRIER", b"CONNECT"], s["out"])
        self.assertEqual(s["dials"], ["1001", "1001"])                   # the refused dial sent no INVITE
        first, second = s["sessions"]
        self.assertGreater(first["rx_ssrcs"].get(0x7777, 0), 0)
        self.assertEqual(second["rx_ssrcs"].get(0x7777, 0), 0)          # same endpoint, still retired
        self.assertGreater(second["rx_ssrcs"].get(0x3333, 0), 0)

    def test_each_dials_pre_answer_audio_is_captured(self):
        import glob
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MODEM_CAPTURE": f"{tmp}/caller.pcm"}):
            s = self.run_dials([("fail", MENU), ("connect", None)], [b"ATD1001\r", b"ATD1001\r"],
                               stale_stream=False, answer_delay=(0.0, 0.8))
            files = sorted(glob.glob(f"{tmp}/caller.pcm.preanswer.*.ulaw"))
        self.assertEqual(len(files), 2, files)
        self.assertEqual(self.results(s["out"]), [b"NO CARRIER", b"CONNECT"], s["out"])


if __name__ == "__main__":
    unittest.main()
