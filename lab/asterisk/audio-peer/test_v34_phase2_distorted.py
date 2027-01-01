"""Phase 2 detection on a distorted line (V.56bis 8a/7a): tone A reversal under guard/tone-B leakage, and L1 onset
whose power step is hidden by the channel (v34_call: _P2_NUISANCE, l1_onset_by_spectrum)."""
import math
import unittest

import numpy as np

import v34_call
from v34_ans import _comb_onset
from v34_call import FS, l1_onset_by_spectrum

L1_TONES = [150.0 * k for k in range(1, 26) if 150 * k not in (900, 1200, 1800, 2400)]


def tone(f, n, amp, phase=0.0, t0=0):
    t = np.arange(t0, t0 + n)
    return amp * np.cos(2 * math.pi * f * t / FS + phase)


class ReversalUnderLeakageTests(unittest.TestCase):
    def detect(self, reverse_at=None, guard=0.9, echo=0.6, n=8000, seed=1):
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        sign = np.ones(n) if reverse_at is None else np.where(t < reverse_at, 1.0, -1.0)
        x = (1000 * sign * np.cos(2 * math.pi * 2400 * t / FS)
             + 1000 * guard * np.cos(2 * math.pi * 1800 * t / FS + 0.7)
             + 1000 * echo * np.cos(2 * math.pi * 1200 * t / FS + 1.9)
             + rng.normal(0, 15, n))
        c = v34_call.V34Caller.__new__(v34_call.V34Caller)
        c._rx, c._wins, c._w2400, c._coh, c._lvl, c.a_reversals = x, 0, [], [], [], []
        c.events, c._ev = [], (lambda text: c.events.append(text))
        c._analyze()
        return c.a_reversals

    def test_a_reversal_is_found_through_strong_guard_and_echo(self):
        revs = self.detect(reverse_at=4003)
        self.assertEqual(len(revs), 1, revs)
        self.assertLess(abs(revs[0] - 4003), 6)

    def test_guard_and_echo_alone_do_not_make_a_reversal(self):
        self.assertEqual(self.detect(reverse_at=None), [])

    def test_a_clean_line_still_works(self):
        revs = self.detect(reverse_at=4003, guard=0.0, echo=0.0)
        self.assertEqual(len(revs), 1)


class L1OnsetBySpectrumTests(unittest.TestCase):
    def seg(self, l1_at=None, l1_gain=1.2, n=960, seed=2):
        rng = np.random.default_rng(seed)
        x = tone(2400, n, 1000) + tone(1800, n, 500, 0.3) + tone(1200, n, 400, 1.1) + rng.normal(0, 10, n)
        if l1_at is not None:
            per = 1000 * math.sqrt(l1_gain) / math.sqrt(len(L1_TONES))   # total L1 power ~ l1_gain x tone A's
            l1 = sum(tone(f, n - l1_at, per, 0.37 * i, l1_at) for i, f in enumerate(L1_TONES))
            x[:l1_at] = x[:l1_at]
            x[l1_at:] = l1 + rng.normal(0, 10, n - l1_at)                 # tone A ends, L1 takes over
        return x

    def test_a_hidden_power_step_is_found_by_spectrum(self):
        at = l1_onset_by_spectrum(self.seg(l1_at=96))
        self.assertIsNotNone(at)
        self.assertLess(abs(at - 96), 48)

    def test_the_answerer_finds_an_l1_that_is_weaker_than_tone_b(self):
        # A line that cuts the band's edges takes more from L1's 21 tones than from tone B in the middle: at
        # 0.7 of tone B's level L1 was missed, and the line was never measured.
        n = 1200
        x = np.random.default_rng(5).normal(0, 10, n)
        x[:80] += tone(1200, 80, 4000)
        for i, f in enumerate(L1_TONES):
            if 300 < f < 3300:
                x[80:] += tone(f, n - 80, 700, 0.37 * i * i, 80)
        at = _comb_onset(x)
        self.assertIsNotNone(at)
        self.assertLess(abs(at - 80), 48)

    def test_tone_a_with_guard_and_echo_is_not_l1(self):
        self.assertIsNone(l1_onset_by_spectrum(self.seg(l1_at=None)))

    def test_a_short_click_is_not_l1(self):
        x = self.seg(l1_at=None)
        x[300:310] += 3000
        self.assertIsNone(l1_onset_by_spectrum(x))

    def test_an_idle_line_after_tone_a_is_not_l1(self):
        # Shurato's retrain: tone A stopped and the line went idle (a DC offset of about +100, the echo of our
        # tone B and a little noise). That is broadband enough for the onset test; it does not repeat like L1.
        rng = np.random.default_rng(3)
        n = 960
        x = tone(1200, n, 120, 1.1) + 100 + rng.normal(0, 8, n)
        x[:52] += tone(2400, 52, 2800)
        self.assertIsNone(l1_onset_by_spectrum(x))

    def test_comfort_noise_after_tone_a_is_not_l1(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0, 400, 960)
        x[:96] = tone(2400, 96, 1000)
        self.assertIsNone(l1_onset_by_spectrum(x))

    def test_l1_on_a_line_with_a_dc_offset_is_still_found(self):
        at = l1_onset_by_spectrum(self.seg(l1_at=96) + 300)
        self.assertIsNotNone(at)
        self.assertLess(abs(at - 96), 48)


class L1RepeatsTests(unittest.TestCase):
    def test_l1_repeats_under_noise_and_noise_does_not(self):
        rng = np.random.default_rng(5)
        l1 = v34_call.probing_signal(0.08, 1000)
        for snr_db in (20, 6, 3):                       # 0 dB is the 0.5 boundary itself
            self.assertTrue(v34_call.l1_repeats(l1 + rng.normal(0, 1000 / 10 ** (snr_db / 20), len(l1))), snr_db)
        self.assertFalse(any(v34_call.l1_repeats(rng.normal(0, 300, 640) + 100) for _ in range(50)))

    def test_under_two_periods_is_not_judged(self):
        self.assertFalse(v34_call.l1_repeats(v34_call.probing_signal(0.035, 1000)))


if __name__ == "__main__":
    unittest.main()
