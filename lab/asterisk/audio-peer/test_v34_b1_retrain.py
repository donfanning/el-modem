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


if __name__ == "__main__":
    unittest.main()
