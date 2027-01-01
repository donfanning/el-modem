"""What the start of a V.34 call works out in one go is what it was symbol by symbol, sample by sample."""
import unittest

import numpy as np

import v34_call
import v34_data as vd
import v34_rx
import v34_trellis_native
from v34_viterbi import _trellis_geometry


class StartTables(unittest.TestCase):
    def test_sums_along_add_up_what_the_convolution_does(self):
        rng = np.random.default_rng(3)
        for size, count in ((1, 1), (9, 1), (10, 10), (11, 10), (500, 37), (4001, 1045), (2090, 1045), (2089, 1045)):
            power = rng.random(size)
            np.testing.assert_allclose(v34_rx.sums_along(power, count), np.convolve(power, np.ones(count), 'valid'),
                                       rtol=1e-13, atol=0)

    def test_what_is_faint_after_something_loud_is_not_lost(self):
        power = np.r_[np.full(300, 1e12), np.full(3000, 1e-9)]
        got = v34_rx.sums_along(power, 100)
        np.testing.assert_allclose(got[300:], 1e-7, rtol=1e-12)

    def test_the_probes_tones_from_one_summed_period(self):
        FS, block = v34_call.FS, v34_call.PROBE_OFFSET_BLOCK
        rng = np.random.default_rng(4)
        for n, moved in ((2160, 0.), (2160, 3.3), (2399, -12.), (480, 7.), (481, 0.), (400, 2.), (2160, 24.)):
            t = np.arange(n) / FS
            sent = sum(rng.uniform(50, 900) * np.cos(2 * np.pi * (f + moved) * t + rng.uniform(0, 6)) for f in v34_call.L_TONES)
            l2 = sent + rng.normal(0, 30, n)
            read = v34_call.analyze_probe(l2)
            slopes, weights = [], []                                        # tone by tone, as it was
            for f in v34_call.L_TONES if n >= 3 * block else ():
                k = np.arange(n // block * block)
                z = (l2[:len(k)] * np.exp(-2j * np.pi * f * k / FS)).reshape(-1, block).sum(axis=1)
                slopes.append(np.polyfit(np.arange(len(z)), np.unwrap(np.angle(z)), 1)[0] / (2 * np.pi * block / FS))
                weights.append(np.mean(np.abs(z)))
            order = np.argsort(slopes)
            total = np.cumsum(np.array(weights)[order]) if weights else None
            off = slopes[order[np.searchsorted(total, total[-1] / 2)]] if weights else 0.
            off = off if abs(off) <= v34_call.PROBE_OFFSET_MAX_HZ else 0.
            self.assertAlmostEqual(read['freq_offset_hz'], off, places=9)
            for f, amp in read['tone_amp'].items():
                z = (l2 * np.exp(-2j * np.pi * (f + off) * t)).sum() * 2 / n
                self.assertAlmostEqual(amp, abs(z), places=6)
                self.assertAlmostEqual(abs(read['tone_response'][f] - z * (-1 if v34_call.L_TONES[f] else 1)), 0, places=6)
            omitted = [abs((l2 * np.exp(-2j * np.pi * (f + off) * t)).sum() * 2 / n) for f in (900, 1200, 1800, 2400)]
            self.assertAlmostEqual(read['omitted_rms'], np.sqrt(np.mean(np.square(omitted)) / 2), places=6)

    def test_constellations_labels_and_transitions(self):
        for L in (4, 16, 48, 256, 960, 1664):
            points, labels, parity, classes, *_, = _trellis_geometry(L)
            next_states = _trellis_geometry(L)[9]
            expected = [vd.rotate_cw(vd.QUARTER[i], r) for i in range(L // 4) for r in range(4)]
            np.testing.assert_array_equal(points, expected)
            np.testing.assert_array_equal(labels, [vd.subset_label(p) for p in expected])
            np.testing.assert_array_equal(parity, [r & 1 for _ in range(L // 4) for r in range(4)])
            for re, im in ((0, 0), (3, 6), (7, 1)):
                np.testing.assert_array_equal(v34_trellis_native.layouts(points)[re, im],
                                              [vd.subset_label(p + complex(re, im)) for p in expected])
        for state in range(16):
            for s0 in range(8):
                for s1 in range(8):
                    coder = vd.ConvEncoder16()
                    coder.d = [state >> bit & 1 for bit in (3, 2, 1, 0)]
                    coder.step(vd.TABLE13[s0][s1])
                    self.assertEqual(next_states[state, s0, s1], int(''.join(map(str, coder.d)), 2))


if __name__ == '__main__':
    unittest.main()
