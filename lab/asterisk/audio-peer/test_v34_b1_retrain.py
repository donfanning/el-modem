"""A B1 the caller cannot qualify starts a retrain (V.34 11.5.1.1) instead of ending the call."""

from __future__ import annotations

import os
import struct
import unittest

import numpy as np


def silence() -> bytes:
    return np.zeros(160, dtype="<i2").tobytes()


class B1RetrainTests(unittest.TestCase):
    def modem(self, connected: bool = True):
        from v34_modem import V34Modem
        m = V34Modem(data_rate=4800, with_v8=False)
        if connected:
            m.state, m.bit_rate = "data", 4800
        return m

    def fail_b1(self, m, reason: str = "B1 receive qualification failed") -> None:
        m.caller.b1_failed = True
        m.caller.failed_reason = reason
        m.feed_pcm(silence())

    def test_a_failed_b1_swaps_in_a_fresh_caller_that_starts_a_retrain(self):
        m = self.modem(connected=False)
        old = m.caller
        self.fail_b1(m)
        self.assertNotEqual(m.state, "failed")
        self.assertIsNot(m.caller, old)
        self.assertTrue(m._retraining)
        self.assertEqual(m.caller.stage, "info0_ack")                  # 70 ms of silence, then tone B
        self.assertEqual(m.caller.bit_sink, m._bit_sink)
        self.assertEqual(m.retrain_stats["automatic_started"], 1)
        self.assertTrue(any("B1 receive qualification failed: retrain 1/2" in t and "before the first connect" in t
                            for _, t in m.events), m.events)

    def test_the_retrain_completing_before_the_first_connect_is_the_connect(self):
        m = self.modem(connected=False)
        self.fail_b1(m)
        m.caller._step = lambda: None
        m.caller.stage, m.caller._rx_state = "data", {}
        m.caller.data_rate, m.caller.rx_rate = 4800, 4800
        m.feed_pcm(silence())
        self.assertFalse(m._retraining)
        self.assertTrue(m.connected)
        self.assertEqual(m.bit_rate, 4800)

    def test_the_qualifier_exception_path_also_retrains(self):
        m = self.modem()
        self.fail_b1(m, reason="B1 reference has no usable symbols")
        self.assertTrue(m._retraining)
        self.assertTrue(m.connected)                                    # the V.42 link stays up

    def test_b1_retrains_share_the_budget_and_then_end_the_call(self):
        m = self.modem()
        for _ in range(2):
            self.fail_b1(m)
            m._retraining = False
        self.fail_b1(m)
        self.assertEqual(m.state, "failed")
        self.assertIn("B1 receive qualification failed (after 2 retrains)", m.failed_reason)

    def test_other_failures_still_end_the_call(self):
        m = self.modem()
        m.caller.failed_reason = "peer changed MP parameters after E"
        m.feed_pcm(silence())
        self.assertEqual(m.state, "failed")
        self.assertEqual(m._retrains, 0)

    def test_the_receiver_flags_an_unqualified_b1(self):
        import inspect
        import v34_receive
        src = inspect.getsource(v34_receive)
        self.assertEqual(src.count("engine.b1_failed=True"), 2)


class PairedB1RetrainTests(unittest.TestCase):
    def test_noise_over_the_first_b1_costs_one_retrain_not_the_call(self):
        """dialup.world 2026-11-23: MP agreed 33600, then the caller's B1 failed (122 errors) and it hung up. Spoil the first
        B1 on its way to the caller; the caller must retrain once and both directions must then carry LAPM data exactly.
        Each side starts V.42 at its own connect, as the DCE does, so the answerer's LAPM start-up runs through the retrain."""
        old = os.environ.get("V34_CALLER_RETRAIN")
        os.environ["V34_CALLER_RETRAIN"] = "1"
        self.addCleanup(lambda: os.environ.__setitem__("V34_CALLER_RETRAIN", old) if old is not None
                        else os.environ.pop("V34_CALLER_RETRAIN", None))
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        from v8 import V8_PROTOCOL_LAPM_V42

        caller = V34Modem(data_rate=33600, v8_protocols=V8_PROTOCOL_LAPM_V42)
        answerer = V34AnswerModem(data_rate=33600, v8_protocols=V8_PROTOCOL_LAPM_V42)
        first = caller.caller
        up = bytes((i * 73 + 19) & 0xFF for i in range(4096))
        down = bytes((i * 151 + 7) & 0xFF for i in range(4096))
        got_up, got_down = bytearray(), bytearray()
        rng = np.random.default_rng(7)
        hit, fed, started = 0, False, set()

        def pcm(x):
            return struct.pack("<160h", *np.clip(np.round(x), -32768, 32767).astype(int))

        for _ in range(60 * 50):
            ctx = np.array(caller.tx_samples(160), dtype=float)
            atx = np.array(answerer.tx_samples(160), dtype=float)
            # From our E until the first caller has judged B1: noise at -10 dB under the answerer's signal.
            if (caller.caller is first and getattr(first, "e_sent", False)
                    and not any(t.startswith("B1:") for _, t in first.events)):
                atx = atx + rng.normal(0, 0.3 * (np.std(atx) + 1), 160)
                hit += 1
            got_up.extend(answerer.feed_pcm(pcm(ctx)))
            got_down.extend(caller.feed_pcm(pcm(atx)))
            for name, m, calling in (("c", caller, True), ("a", answerer, False)):
                if m.connected and name not in started:
                    started.add(name)
                    m.start_v42(calling_party=calling, rate=m.bit_rate, frame_size=128, detect=False)
            if not fed and caller.v42_mode == answerer.v42_mode == "lapm":
                fed = True
                caller.feed_bytes(up)
                answerer.feed_bytes(down)
            if caller.state == "failed" or answerer.state == "failed":
                break
            if bytes(got_up) == up and bytes(got_down) == down:
                break
        ev = [t for _, t in caller.events]
        self.assertGreater(hit, 0)
        self.assertTrue(any("B1 receive qualification failed: retrain 1/2" in t for t in ev), ev[-15:])
        self.assertTrue(any("retrain complete: data mode again at 33600" in t for t in ev), ev[-15:])
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        self.assertEqual(bytes(got_up), up)
        self.assertEqual(bytes(got_down), down)


class GarbledB1OnACallTests(unittest.TestCase):
    """A far end that garbles the start of its B1, on whole calls. The receiver's way to start without the standard block
    takes several times as long as the comparison, so either side does it a stage per media tick, and then catches up with
    what arrived meanwhile a bounded number of symbols at a time (the answerer did both at once at first, 2026-12-26)."""

    def call(self, sender):
        import v34_receive
        from unittest.mock import patch
        from v34_answer_modem import V34AnswerModem
        from v34_call import V34_DATA_RX_SYMBOL_BUDGET
        from v34_modem import V34Modem
        caller, answerer = V34Modem(data_rate=28800), V34AnswerModem(data_rate=28800)
        far, near = (caller.caller, answerer) if sender == "call" else (answerer.answerer, caller)
        prepare = far._prepare_data_mode

        def garbled():
            prepare()
            far._b1_sy = np.concatenate([-far._b1_sy[:6], far._b1_sy[6:]])       # its first symbols: other points
        far._prepare_data_mode = garbled
        stages, original = [], v34_receive.initialize

        def initialize(engine, *a, **k):
            pending = getattr(engine, "_b1_qualification_task", None) is not None
            done = original(engine, *a, **k)
            if engine is not far:
                stages.append((pending, done))
            return done
        up, down = (bytes((i * k + 5) & 0xFF for i in range(512)) for k in (73, 151))
        got_up, got_down, moved, fed = bytearray(), bytearray(), [], False
        receiver = lambda: near.answerer if sender == "call" else near.caller
        # only the first symbols are other ones here: as if nothing could be told from the standard block
        with (patch.object(v34_receive, "initialize", initialize),
              patch.object(v34_receive.Receiver, "start_from_known", lambda *_: None)):
            for _ in range(20 * 50):
                ctx, atx = (struct.pack("<160h", *m.tx_samples(160)) for m in (caller, answerer))
                state = getattr(receiver(), "_rx_state", None)
                k = receiver()._p4rcv.eq.k if state is not None else None
                got_up.extend(answerer.feed_pcm(ctx))
                got_down.extend(caller.feed_pcm(atx))
                if k is not None:
                    moved.append(receiver()._p4rcv.eq.k - k)
                if caller.connected and answerer.connected and not fed:
                    fed = True
                    caller.feed_bytes(up)
                    answerer.feed_bytes(down)
                if bytes(got_up) == up and bytes(got_down) == down:
                    break
        self.assertEqual((bytes(got_up), bytes(got_down)), (up, down))
        self.assertEqual(receiver().rx_qualification["started_from"], "decisions")
        self.assertGreater(len(stages), 5)                              # one stage per tick
        self.assertEqual([done for _, done in stages].count(True), 1)
        self.assertLessEqual(max(moved), V34_DATA_RX_SYMBOL_BUDGET)     # and no tick decodes all that waited
        self.assertGreater(max(moved), 80)                              # though something did wait

    def test_the_answerer_starts_in_stages_and_catches_up(self):
        self.call("call")

    def test_the_caller_starts_in_stages_and_catches_up(self):
        self.call("answer")


class PacketLengthTests(unittest.TestCase):
    """The limit on the symbols decoded per receive call was for 20 ms packets: fed 30, 40 or 60 ms at a time, the caller
    fell further behind with every packet, for as long as the call lasted (found in review, 2026-12-26)."""

    def test_the_limits_follow_a_steady_packet_length(self):
        from v34_call import RxPace
        for lengths in ((80,), (160,), (240,), (320,), (480,), (800,), (160, 320), (160, 160, 160, 480)):
            with self.subTest(lengths=lengths):
                pace, waiting, most = RxPace(), 1000.0, 0.0                 # what arrived while B1 was checked
                for i in range(1500):
                    n = lengths[i % len(lengths)]
                    pace.arrived(n)
                    waiting += n * 24000 / 7 / 8000
                    waiting -= min(waiting, pace.symbols(96))
                    if i > 1400:
                        most = max(most, waiting)
                self.assertLess(most, 1)
        self.assertEqual(pace.symbols(0), 0)                               # no limit stays no limit

    def test_one_long_block_is_not_decoded_at_once(self):
        from v34_call import RxPace
        pace = RxPace()
        pace.arrived(8000)                                                 # a second of filling
        self.assertLessEqual(pace.symbols(96), 108)
        for _ in range(20):
            pace.arrived(160)
        self.assertEqual(pace.symbols(96), 96)

    def call(self, side, packet):
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        caller, answerer = V34Modem(data_rate=28800), V34AnswerModem(data_rate=28800)
        near = caller if side == "caller" else answerer
        up, down = (bytes((i * k + 5) & 0xFF for i in range(6000)) for k in (73, 151))
        got = {caller: bytearray(), answerer: bytearray()}
        held, fed, behind = b"", False, []
        for _ in range(20 * 50):
            for m, pcm in ((answerer, struct.pack("<160h", *caller.tx_samples(160))),
                           (caller, struct.pack("<160h", *answerer.tx_samples(160)))):
                if m is near:
                    held += pcm
                    if len(held) < 2 * packet:
                        continue
                    pcm, held = held, b""
                got[m].extend(m.feed_pcm(pcm))
                core = getattr(m, "caller", None) or getattr(m, "answerer", None)
                if m is near and getattr(core, "_rx_state", None) is not None:
                    behind.append(core._p4rcv.eq.available() - core._p4rcv.eq.k)
            if caller.connected and answerer.connected and not fed:
                fed = True
                caller.feed_bytes(up)
                answerer.feed_bytes(down)
            if len(got[caller]) >= len(down) and len(got[answerer]) >= len(up):
                break
        self.assertEqual((bytes(got[answerer]), bytes(got[caller])), (up, down))
        self.assertLess(behind[-1], 10)

    def test_the_caller_keeps_up_with_60_ms_packets(self):
        self.call("caller", 480)

    def test_the_answerer_keeps_up_with_60_ms_packets(self):
        self.call("answerer", 480)


if __name__ == "__main__":
    unittest.main()
