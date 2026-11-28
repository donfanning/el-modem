"""Carrier frequency offset: measured on the far end's L2, used by the probe analysis and the phase-3 receiver."""
import math
import unittest

import numpy as np

import v34_call
from v34_call import FS, L_TONES, analyze_probe, freq_offset_units, probe_frequency_offset, received_offset_hz


def shifted_l2(offset_hz, seconds=0.27, rms=1000.0, noise=0.0, seed=1):
    """L2 as a line with a carrier frequency offset delivers it: every tone moved by ``offset_hz``."""
    t = np.arange(int(round(seconds * FS))) / FS
    sig = sum(np.cos(2 * math.pi * (f + offset_hz) * t + math.radians(p)) for f, p in L_TONES.items())
    sig = sig * (rms / math.sqrt(np.mean(sig ** 2)))
    return sig + np.random.default_rng(seed).normal(0, noise, len(t))


class OffsetEstimateTests(unittest.TestCase):
    def test_it_reads_offsets_across_the_v56bis_range(self):
        for off in (-7.0, -3.0, -0.8, 0.0, 0.4, 1.5, 3.0, 7.0, 12.0):
            self.assertAlmostEqual(probe_frequency_offset(shifted_l2(off, noise=20.0)), off, delta=0.05, msg=off)

    def test_the_info1_field_is_in_hundredths_of_a_hertz_units_of_two(self):
        self.assertEqual(freq_offset_units(shifted_l2(2.98)), 149)
        self.assertEqual(freq_offset_units(None), 0)
        self.assertEqual(freq_offset_units(shifted_l2(0.0)[:200]), 0)        # too short to measure

    def test_it_reads_to_twenty_hertz(self):
        # one reading per 20 ms L2 period: unambiguous to +-25 Hz, believed to +-20 (V.56bis models a few Hz)
        self.assertAlmostEqual(probe_frequency_offset(shifted_l2(-19.5)), -19.5, delta=0.05)


class ProbeAnalysisTests(unittest.TestCase):
    def test_an_offset_does_not_read_as_noise(self):
        # linesim 3 Hz: the tones' energy leaked into the omitted bins and the probe SNR fell from 39 to 25 dB
        clean = analyze_probe(shifted_l2(0.0, noise=5.0))
        moved = analyze_probe(shifted_l2(3.0, noise=5.0))
        self.assertGreater(moved["snr_db"], clean["snr_db"] - 1.0)
        self.assertAlmostEqual(moved["freq_offset_hz"], 3.0, delta=0.05)
        self.assertAlmostEqual(received_offset_hz(moved), 3.0, delta=0.05)

    def test_no_probe_means_no_offset(self):
        self.assertEqual(received_offset_hz(None), 0.0)
        self.assertEqual(received_offset_hz({}), 0.0)


if __name__ == "__main__":
    unittest.main()
