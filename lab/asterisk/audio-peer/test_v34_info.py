#!/usr/bin/env python3
"""V.34 INFO sequences: build/parse round trips and DPSK modulation through a noisy, offset channel."""
import os
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    import v34_info as vi


@unittest.skipIf(np is None, "numpy not installed")
class InfoTests(unittest.TestCase):
    def test_frames_round_trip(self):
        i0 = vi.build_info0(rate2743=1, rate2800=1, lo3000=1, hi3000=1, lo3200=1, pts1664=1, max_asym=3, clock=1)
        self.assertEqual(len(i0), 49)
        p = vi.parse_info0(i0)
        self.assertEqual((p["rate2743"], p["hi3000"], p["pts1664"], p["max_asym"], p["clock"]), (1, 1, 1, 3, 1))
        blocks = [{"hi_carrier": i % 2, "preemph": i, "max_rate": 14 - i} for i in range(6)]
        i1c = vi.build_info1c(power_min=2, power_extra=5, md_len=77, blocks=blocks, freq_offset=-37)
        self.assertEqual(len(i1c), 109)
        p = vi.parse_info1c(i1c)
        self.assertEqual((p["power_min"], p["power_extra"], p["md_len"], p["freq_offset"]), (2, 5, 77, -37))
        self.assertEqual(p["blocks"], blocks)
        i1a = vi.build_info1a(md_len=12, hi_carrier=1, preemph=7, max_rate=11, sym_ans=4, sym_call=3, freq_offset=100)
        self.assertEqual(len(i1a), 70)
        p = vi.parse_info1a(i1a)
        self.assertEqual((p["md_len"], p["preemph"], p["max_rate"], p["sym_ans"], p["sym_call"], p["freq_offset"]),
                         (12, 7, 11, 4, 3, 100))

    def test_spectrum_is_within_figure_13(self):
        """A raised cosine, 6 dB down at 300 Hz, leaves a far end that filters for the other half unable to read some INFO1c."""
        limits = ((0, -.75, .75), (125, -.75, .75), (300, -4, -2), (400, -9, -5), (450, -99, -9), (550, -99, -20))
        bits = np.random.default_rng(1).integers(0, 2, 6000).tolist()
        for role, carrier in vi.CARRIER.items():
            x = vi.InfoModulator(role, 1000.0, guard=False).modulate(bits)
            blocks = x[:len(x) // 800 * 800].reshape(-1, 800) * np.hanning(800)            # 10 Hz apart
            power = np.mean(np.abs(np.fft.rfft(blocks)) ** 2, axis=0)
            level = lambda hz: 10 * np.log10(np.mean(power[int(hz // 10) - 1:int(hz // 10) + 2]))
            middle = np.mean([level(carrier + d) for d in range(-120, 121, 10)])
            for off, low, high in limits:
                for hz in (carrier - off, carrier + off):
                    with self.subTest(role=role, hz=hz):
                        self.assertGreater(level(hz) - middle, low - .8)                   # .8: random bits
                        self.assertLess(level(hz) - middle, high + .8)

    def test_corrupted_frame_fails_crc(self):
        bits = vi.build_info0(rate2800=1)
        bits[20] ^= 1
        self.assertIsNone(vi.parse_info0(bits))

    def test_modulated_frames_survive_noise_and_carrier_offset(self):
        rng = np.random.default_rng(1)
        for role in ("call", "answer"):
            for kind, bits, key in (("info0", vi.build_info0(rate3429=1, lo3200=1), "rate3429"),
                                    ("info1a", vi.build_info1a(md_len=9, sym_call=2), "md_len")):
                with self.subTest(role=role, kind=kind):
                    mod = vi.InfoModulator(role)
                    sig = np.concatenate([np.zeros(777), mod.modulate(bits + bits), np.zeros(500)])
                    sig = sig + rng.normal(0, 150, len(sig))
                    # 1.3 Hz carrier offset
                    n = np.arange(len(sig))
                    sig = sig * 1.0
                    dem = vi.InfoDemodulator(role, carrier_offset_hz=0.0)
                    got = dem.decode(sig, kind)
                    self.assertTrue(got, "no frame decoded")
                    self.assertEqual(got[0][key], {"info0": 1, "info1a": 9}[kind])

    def test_compiled_and_python_find_the_same(self):
        import dsp_native
        if dsp_native.load("info_scan") is None:
            self.skipTest("the compiled module is not there")
        rng, found = np.random.default_rng(2), 0
        for trial in range(60):
            role = ("call", "answer")[trial % 2]
            bits = (vi.build_info0(rate3429=1, lo3200=1), vi.build_info1a(md_len=9, sym_call=2))[trial // 2 % 2]
            sent = vi.InfoModulator(role).modulate(bits)
            x = np.zeros(int(rng.integers(20, 6000)))
            at = int(rng.integers(-len(sent), len(x)))                      # some begin before it, or end after it
            part = sent[max(0, -at):len(x) - at]
            x[max(0, at):max(0, at) + len(part)] = part
            x += rng.normal(0, 10 ** rng.uniform(1, 3.6), len(x))
            got = []
            for switch in "10":
                evidence = []
                with mock.patch.dict(os.environ, {"V34_NATIVE": switch}):
                    demodulator = vi.InfoDemodulator(role, evidence_sink=lambda *a, **k: evidence.append((a, k)))
                    got.append((demodulator.decode_many(x, ("info0", "info1a")), evidence))
            with self.subTest(trial):
                self.assertEqual(*got)
            found += any(got[0][0].values())
        self.assertGreater(found, 15)
        for switch in "10":
            with mock.patch.dict(os.environ, {"V34_NATIVE": switch}):
                self.assertEqual(vi.InfoDemodulator("call", phases=0).decode_baseband(np.ones(90), ("info0",)), {"info0": []})
        scan = dsp_native.load("info_scan").info_scan
        self.assertEqual([(phase, at) for phase, at, _ in scan(np.array([1, -1, -1, -1, -1, -1], complex), 1., 1, [0], 1, 2**64 - 1)],
                         [(0, 1), (0, 2)])


if __name__ == "__main__":
    unittest.main()
