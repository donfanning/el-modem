"""A call modem follows an answerer that goes back to ranging instead of answering its tone B (V.34 11.2.2.2.3).

Shurato's (a 1.6 s round trip) did that after its probe: tone A, a reversal, tone A held until it heard a B
reversal, then its second reversal and L1/L2 again. Its normal reversal here (11.2.1.2.6) has a 10 ms tail."""
import math
import unittest

import numpy as np

import v34_call as v
from v34_call import FS


def answerer_tone_a(n, reverse_at, tail, seed=1):
    """Silence, tone A from 50 ms before ``reverse_at``, reversed there, held ``tail`` samples, then silence."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    on = (t >= reverse_at - int(0.050 * FS)) & (t < reverse_at + tail)
    sign = np.where(t < reverse_at, 1.0, -1.0)
    return 1500 * on * sign * np.cos(2 * math.pi * 2400 * t / FS) + rng.normal(0, 10, n)


class AnswererRerangesTests(unittest.TestCase):
    def caller(self, x, emitted_rx):
        c = v.V34Caller()
        c._rx, c.rx_t = x, len(x)
        c._wins, c._w2400, c._coh, c._lvl, c.a_reversals = 0, [], [], [], []
        c._analyze()
        c.stage, c._toneb2_t0, c._n_rev0 = "toneB2", 0, 0
        c.probe_start, c.rtd_samples, c.l_started = 1000, 12800, True
        c.b2_reversal_t, c._b2_emitted = 777, (None, emitted_rx)
        return c

    def test_a_normal_reversal_with_its_10_ms_tail_is_answered_with_l1_l2(self):
        c = self.caller(answerer_tone_a(8000, 4000, int(0.010 * FS)), emitted_rx=4320)
        self.assertEqual(len(c.a_reversals), 1)
        self.assertFalse(c._answerer_reranged())
        self.assertEqual(c.stage, "toneB2")
        self.assertTrue(c.l_started)

    def test_a_smeared_reversal_is_heard_wherever_it_falls(self):
        """Some far ends' filters spread the reversal, mostly ahead of it. Where it fell in the 20-sample windows decided
        whether we heard it, and one call in 12 never got past ranging."""
        spread = np.zeros(28)
        spread[[0, 7, 18, 27]] = -.6, .3, -.6, .8
        guard = 700 * np.cos(2 * math.pi * 1800 * np.arange(8000) / FS)
        for at in range(4000, 4020):
            x = np.convolve(answerer_tone_a(8000, at, 8000) + guard, spread)[:8000]
            c = self.caller(x, 4320)
            self.assertEqual(len(c.a_reversals), 1, at)
            self.assertLess(abs(c.a_reversals[0] - at - 18), 12, at)

    def test_tone_a_held_after_its_reversal_and_our_b_reversal_after_it_waits_for_its_second(self):
        c = self.caller(answerer_tone_a(8000, 4000, 8000), emitted_rx=4048)
        self.assertTrue(c._answerer_reranged())
        self.assertEqual(c.stage, "b_done")
        self.assertIsInstance(c._src, v.Silence)
        self.assertEqual(c.a_reversals, [c.a_reversals[0]])
        self.assertLess(abs(c.a_reversals[0] - 4000), 6)
        self.assertEqual((c._b_reversal_rx, c.b_reversal_t), (4048, 777))
        self.assertFalse(c.l_started)
        self.assertIsNone(c.probe_start)
        self.assertEqual(c._actions, [])

    def test_its_reversal_after_ours_is_answered_with_tone_b_and_a_reversal(self):
        c = self.caller(answerer_tone_a(8000, 4000, 8000), emitted_rx=3600)
        self.assertTrue(c._answerer_reranged())
        self.assertEqual(c.stage, "info0_ack")
        self.assertIsInstance(c._src, v.ToneSrc)
        self.assertIsNone(c.b_reversal_t)

    def test_judged_only_once_40_ms_of_it_has_been_heard(self):
        x = answerer_tone_a(8000, 4000, 8000)
        c = self.caller(x[:4000 + int(0.035 * FS)], emitted_rx=4048)
        self.assertFalse(c._answerer_reranged())
        self.assertEqual(c.stage, "toneB2")

    def test_a_weaker_delayed_copy_of_tone_a_is_not_the_answerer_ranging(self):
        # Review: a replica 30-40 ms late at about -17 dB keeps tone A "steady" after a normal 10 ms tail.
        for d in (240, 280, 320):
            x = answerer_tone_a(4400, 4000, 80)
            x[d:] += 0.14 * x[:-d].copy()
            c = self.caller(x, 4320)
            self.assertEqual(len(c.a_reversals), 1, d)
            self.assertFalse(c._answerer_reranged(), d)
            self.assertEqual(c.stage, "toneB2", d)
        self.assertFalse(self.caller(answerer_tone_a(4400, 4000, 80), 4320)._answerer_reranged())

    def test_a_retrain_forgets_the_last_second_b_reversal(self):
        # Review repro: a stale emission point from before the retrain sent the next exchange to info0_ack and
        # dropped its freshly scheduled second B reversal.
        c = self.caller(answerer_tone_a(4400, 4000, 800), 1234)
        c._respond_to_retrain()
        self.assertIsNone(c._b2_emitted)
        c.stage, c.t, c.probe_start, c.rtd_samples = "toneB2", 4400, 1000, 0
        c._play(v.ToneSrc(1200.0, c.amp))
        c.a_reversals = []
        c._toneB2()
        c.a_reversals.append(4000.0)
        c._toneB2()
        self.assertEqual(c.stage, "toneB2")
        self.assertEqual(len(c._actions), 1)

    def test_restarting_the_ranging_gives_the_next_exchange_its_own_re_anchor_budget(self):
        c = v.V34Caller()
        c._probe_retries, c._b2_emitted, c._rerange_checked = 3, (None, 5), 4000.0
        c._send_info0 = lambda ack: None
        c._restart_ranging()
        self.assertEqual((c._probe_retries, c._b2_emitted, c._rerange_checked), (0, None, None))


if __name__ == "__main__":
    unittest.main()
