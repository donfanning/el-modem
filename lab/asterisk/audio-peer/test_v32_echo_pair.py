#!/usr/bin/env python3
"""V.32 pairs that hear their own echo (2026-12-14).

v32_loop's echo_db used to add no echo at all (its history was shorter than the delay it read from), so no paired test
had ever run with one. With it real, three faults showed:
- EchoCanceller.process normalised NLMS by the tap input's energy alone: an answerer silent between its two trainings
  divided the caller's full signal by near-zero input, its taps ran away, and its second training received our own
  estimate at ~2000 times the caller's level.
- The answerer had no round trip of its own, so its echo search stopped at the 312 ms near default and never found a
  far echo.
- The canceller kept adapting (mu 0.005) once the far end was transmitting: misadjustment noise left a caller's
  second TRN at -24 dB and its 14400 data corrupt under a -20 dB echo.
"""
import random
import unittest

import v32_loop
from v32_stream import EchoCanceller

CALLER, ANSWERER = b"caller says hello\r\n", b"answerer says hello\r\n"


def _clean(result):
    c, a, got_c, got_a, _ = result
    retrains = sum(c._retrain_counts[k] for k in ("local_started", "peer_started", "automatic_started"))
    return c.bit_rate, a.bit_rate, got_c == ANSWERER, got_a == CALLER, retrains


class EchoPairTests(unittest.TestCase):
    def test_far_echo_at_acts_delay_connects_at_14400_without_retraining(self):
        # NIST ACTS measured its echo of our signal ~455 ms back, 18 dB under its own signal
        result = v32_loop.run(rate=None, delay_ms=225, use_v8=False, seconds=40, echo_db=-18, ans_trn=1280)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))

    def test_answerer_finds_a_far_echo_from_its_own_round_trip(self):
        c, a, _, _, _ = v32_loop.run(rate=None, delay_ms=225, use_v8=False, seconds=40, echo_db=-18, ans_trn=1280)
        self.assertGreater(a._round_trip_samples(), 0)
        self.assertTrue(a.ec.enabled)
        self.assertGreater(a._echo_detected_delay / 4800, 0.4)          # T/2 samples: the 450 ms far echo, not none

    def test_near_echo_at_14400_keeps_both_payloads_exact(self):
        result = v32_loop.run(rate=14400, delay_ms=40, use_v8=False, seconds=40, echo_db=-20)
        self.assertEqual(_clean(result)[:4], (14400, 14400, True, True))


class AnswererClockTests(unittest.TestCase):
    def test_answerer_transmit_clock_ahead_keeps_mt_on_the_receive_clock(self):
        """MT feeds the answerer's echo search, V.42 timing and E budget, so it must be a receive-clock interval: a
        sender primed 200 ms before the first packet once made it 310 ms for a 510 ms round trip, the far echo went
        unfound and the pair retrained twice (the answerer counterpart of the caller's transmit-clock test)."""
        from unittest import mock
        from v32_answer import V32Answerer
        original = V32Answerer.__init__

        def primed(self, *args, **kwargs):
            original(self, *args, **kwargs)
            for _ in range(10):
                self.tx_samples(160)                      # 200 ms of our transmit before anything is received

        with mock.patch.object(V32Answerer, "__init__", primed):
            result = v32_loop.run(rate=None, delay_ms=225, use_v8=False, seconds=40, echo_db=-18, ans_trn=1280)
        a = result[1]
        self.assertAlmostEqual(a._mt / 2400, 0.51, delta=0.03)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))

    def test_a_negative_echo_jump_is_refused(self):
        with self.assertRaises(ValueError):
            v32_loop.run(rate=9600, seconds=1, echo_db=-20, echo_jump=(0.5, -9))


class StepDownCapTests(unittest.TestCase):
    def test_a_later_clean_training_lifts_an_earlier_step_down_cap(self):
        """One transient training steps the call down; the next measures a clean line. Its rates, not the transient's,
        decide (NIST ACTS 2026-12-14: capped at 4800 by a training right after a media gap, though the next one
        measured 0.004, good for 14400)."""
        from unittest import mock
        import v32_stream
        original = v32_stream.V32Modem._connect_after_e
        injected = []

        def transient(self, *args, **kwargs):
            if type(self) is v32_stream.V32Modem and not injected:
                injected.append(self._rate)               # stand-in for a training that read a transient error
                self._restart_line("transient training (test)", connected=self.connected, stepdown=4800)
                return None
            return original(self, *args, **kwargs)

        with mock.patch.object(v32_stream.V32Modem, "_connect_after_e", transient):
            result = v32_loop.run(rate=None, delay_ms=40, use_v8=False, seconds=60)
        c = result[0]
        self.assertEqual(injected, [14400])
        self.assertTrue(any("above the 4800 bps an earlier training's step-down set" in e for _, e in c.events),
                        [e for _, e in c.events if "retrain" in e])
        self.assertIsNone(c._rate_cap)
        self.assertEqual(_clean(result)[:4], (14400, 14400, True, True))


class RegularisedCancellerTests(unittest.TestCase):
    def test_taps_stay_bounded_when_our_signal_is_near_silent(self):
        """Train on our echo, then let a full-size far signal arrive while we send near silence: the taps must not
        grow (they grew past 500 against a trained size near 0.3)."""
        rng = random.Random(4)
        ec = EchoCanceller()
        delay = 400
        ec.configure(delay - ec.L // 2)
        path = [0.3, 0.6 + 0.2j, 0.1]
        tx = []
        for m in range(12000):
            loud = m < 6000
            s = complex(rng.choice((-3, -1, 1, 3)), rng.choice((-3, -1, 1, 3))) if loud else complex(
                rng.gauss(0, 0.01), rng.gauss(0, 0.01))
            tx.append(s)
            ec.push_tx(s)
            echo = sum(h * tx[m - delay - i] for i, h in enumerate(path) if m - delay - i >= 0)
            far = 0j if loud else complex(rng.gauss(0, 3), rng.gauss(0, 3))
            ec.process(echo + far, m, 0.1)
            if m == 5999:
                trained = max(abs(c) for c in ec.c)
        self.assertLess(max(abs(c) for c in ec.c), 2 * trained)


if __name__ == "__main__":
    unittest.main()
