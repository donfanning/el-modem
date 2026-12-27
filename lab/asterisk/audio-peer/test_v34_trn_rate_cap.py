"""The receive rate a modem offers in MP, measured on the peer's phase-4 TRN (v34_rate_select.rate_from_trn).

Calibration points are linesim V.56bis calls (2026-11-24/25): the TRN NMSE each caller measured before MP, and the
rate its receiver actually held through B1 on that line.
"""
import math
import unittest

import numpy as np

import v34_rate_select as rs
from v34_rx import Phase4Receiver

B3429, B3200 = 3428.5714285714284, 3200.0


class RateFromTrnTests(unittest.TestCase):
    def units(self, nmse, baud=B3429):
        return rs.rate_from_trn(nmse, baud)

    def test_an_ideal_line_is_not_capped(self):
        for nmse in (0.00068, 0.00092, 0.00102):          # answer side, caller side, early window
            self.assertIn(self.units(nmse), (0, 14))

    def test_impaired_lines_get_the_rate_they_held(self):
        self.assertEqual(self.units(0.0019), 11)           # 1c: 33600 and 28800 failed B1, 26400 held
        self.assertEqual(self.units(0.0024), 11)           # 1a: 28800 failed, 26400/24000 held
        self.assertLessEqual(self.units(0.0136), 6)        # 9a: 16800+ failed, 14400 held
        self.assertLessEqual(self.units(0.0163), 6)
        self.assertLessEqual(self.units(0.0072, B3200), 7) # 11a: 19200+ failed, 16800 held
        self.assertGreaterEqual(self.units(0.0072, B3200), 6)

    def test_no_estimate_means_no_cap(self):
        for nmse in (None, 0.0, -1.0, 0.5):
            self.assertEqual(self.units(nmse), 0)
        self.assertEqual(rs.rate_from_trn(0.002, None), 0)

    def test_the_cap_falls_monotonically_with_the_error(self):
        rates = [self.units(n) for n in (0.0012, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064)]
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertGreaterEqual(min(rates), 1)


class RateAfterB1Tests(unittest.TestCase):
    def test_a_spoiled_b1_costs_one_step_when_the_trn_measured_the_line_good(self):
        # offline 2026-11-25: noise over the first B1 only; its NMSE alone asked for 2400 bit/s at 3429 baud, which
        # is not a V.34 rate there, and the retrain failed with no common rate. The TRN measured 28800, so it offers that.
        self.assertEqual(rs.rate_after_b1(0.25, B3429, 33600, trn_nmse=0.0017), 28800)

    def test_a_line_worse_in_data_mode_still_steps_by_what_both_measures_allow(self):
        self.assertEqual(rs.rate_after_b1(0.0131, B3200, 19200, trn_nmse=0.0072), 16800)   # 11a

    def test_never_below_the_lowest_rate_at_the_symbol_rate(self):
        self.assertEqual(rs.rate_after_b1(0.5, B3429, 9600), 4800)
        self.assertIsNone(rs.rate_after_b1(0.5, B3429, 4800))
        self.assertEqual(rs.rate_after_b1(0.5, 2400.0, 4800), 2400)


class UnitsSupportedByB1Tests(unittest.TestCase):
    def test_a_clean_b1_supports_the_top_rate(self):
        self.assertEqual(rs.units_supported_by_b1(0.00037, B3429), 14)   # Astound after an exchange, held at 26400

    def test_it_matches_the_retrain_model(self):
        self.assertEqual(rs.units_supported_by_b1(0.015, B3429) * 2400,
                         rs.rate_after_b1(0.015, B3429, 33600))

    def test_unknown_is_zero(self):
        self.assertEqual(rs.units_supported_by_b1(None, B3429), 0)


class TrnWindowTests(unittest.TestCase):
    def receiver(self, n, end_est=None, trn_end=None):
        r = Phase4Receiver.__new__(Phase4Receiver)
        r.idx = [0] * n
        r._end_est, r.trn_end = end_est, trn_end
        return r

    def test_too_short_a_trn_gives_no_window(self):
        self.assertIsNone(self.receiver(600).trn_rate_window())

    def test_the_window_is_the_converged_half(self):
        self.assertEqual(self.receiver(800).trn_rate_window(), (384, 768))
        self.assertEqual(self.receiver(2000).trn_rate_window(), (984, 1968))

    def test_the_window_stops_short_of_the_peer_s_mp(self):
        lo, hi = self.receiver(1400, end_est=1000).trn_rate_window()
        self.assertEqual(hi, 1000 - Phase4Receiver.TRN_RATE_MARGIN)


class FittedTrnTests(unittest.TestCase):
    """trn_fitted_nmse: fixed least-squares taps on the TRN, error held out -- the line without the running
    equalizer's adaptation noise."""

    def receiver(self, n, taps=48, noise=0.01, seed=3, drift=0.0):
        rng = np.random.default_rng(seed)
        h = rng.normal(size=taps) + 1j * rng.normal(size=taps)
        h1 = drift * (rng.normal(size=taps) + 1j * rng.normal(size=taps))
        r = Phase4Receiver.__new__(Phase4Receiver)
        r.idx = [0] * n
        r._end_est, r.trn_end = None, None
        r.trn_errors = [(k, 0.0009) for k in range(n)]          # what a running equalizer reads on an ideal line
        r.trn_rows = []
        for k in range(n):
            w = rng.normal(size=taps) + 1j * rng.normal(size=taps)
            ref = complex(w @ (h + (k / n) * h1)) + noise * (rng.normal() + 1j * rng.normal()) * math.sqrt(taps)
            r.trn_rows.append((k, w, ref))
        return r

    def test_it_reads_the_line_and_not_the_adaptation(self):
        r = self.receiver(800)
        lo, hi = r.trn_rate_window()
        line = 2 * 0.01 ** 2 * 48 / (4 * 48)                          # noise power over reference power
        fitted = r.trn_fitted_nmse(lo, hi)
        self.assertLess(abs(fitted - line) / line, 0.5)
        self.assertLess(fitted, r.trn_nmse(lo, hi))

    def test_a_drifting_line_is_read_as_the_line(self):
        # a far-end clock offset: the taps the line needs move steadily through the TRN (dialup.world 2026-11-26)
        r = self.receiver(800, drift=0.2)
        line = 2 * 0.01 ** 2 * 48 / (4 * 48)
        self.assertLess(r.trn_fitted_nmse(*r.trn_rate_window()), 2 * line)

    def test_too_few_rows_per_tap_gives_no_estimate(self):
        r = self.receiver(800, taps=160)
        self.assertIsNone(r.trn_fitted_nmse(*r.trn_rate_window()))

    def misread(self, r, taps):
        """How far ``taps`` read fresh rows of the receiver's line from the truth, over the power of the truth."""
        k, windows, refs = zip(*r.trn_rows[-200:])
        refs = np.array(refs)
        return float(np.mean(abs(np.array(windows) @ taps - refs) ** 2) / np.mean(abs(refs) ** 2))

    def test_the_fitted_taps_read_the_line(self):
        r = self.receiver(1400)
        r._end_est = r.trn_end = 1200                                 # what is read below was not fitted to
        line = 2 * 0.01 ** 2 * 48 / (4 * 48)
        self.assertLess(self.misread(r, r.trn_fitted_taps()), 1.3 * line)

    def test_what_follows_the_trn_does_not_count(self):
        # rows are kept until the end is found, some 70 symbols late: MP, written down as if it were TRN
        r = self.receiver(1400)
        fitted = []
        for spoiled in (False, True):
            if spoiled:
                r.trn_rows[1200:1273] = [(k, w, -1j * ref) for k, w, ref in r.trn_rows[1200:1273]]
            r._end_est = r.trn_end = 1200
            fitted.append(r.trn_fitted_taps())
        np.testing.assert_array_equal(*fitted)

    def test_too_short_a_trn_gives_no_taps(self):
        self.assertIsNone(self.receiver(700).trn_fitted_taps())
        self.assertIsNone(self.receiver(800, taps=160).trn_fitted_taps())
        r = self.receiver(3000)
        del r.trn_rows[600:]                                          # room for no more of a long TRN
        self.assertIsNone(r.trn_fitted_taps())

    def test_silence_gives_no_taps(self):
        for value in (0.0, math.nan):
            r = self.receiver(1300)
            r.trn_rows = [(k, w * value, ref) for k, w, ref in r.trn_rows]
            self.assertIsNone(r.trn_fitted_taps())

    def test_the_estimate_prefers_the_fitted_measure(self):
        r = self.receiver(800)
        nmse, floor, gap, kind = rs.trn_estimate(r, "call")
        self.assertEqual((kind, floor, gap), ("fitted", rs.TRN_FITTED_FLOOR_NMSE, rs.TRN_FITTED_GAP_DB))
        self.assertEqual(rs.rate_from_trn(nmse, B3429, floor, gap), 14)

    def test_without_rows_it_falls_back_to_the_running_error_and_its_floor(self):
        r = self.receiver(800, taps=160)
        self.assertEqual(rs.trn_estimate(r, "call")[1:], (rs.TRN_FLOOR_NMSE, rs.TRN_GAP_DB, "running"))
        self.assertEqual(rs.trn_estimate(r, "answer")[1:], (rs.TRN_FLOOR_NMSE_CONTINUED, rs.TRN_GAP_DB, "running"))

    def test_the_calibration(self):
        # fitted TRN NMSE (linesim V.56bis and dialup.world, 2026-11-26) and the rate the line then held
        for nmse, baud, held in ((1.7e-05, B3429, 33600), (0.00081, B3429, 28800), (0.00098, B3429, 26400),
                                 (0.00055, B3429, 31200), (0.014, B3200, 14400), (0.0058, B3200, 16800),
                                 (0.00033, B3429, 33600)):
            self.assertEqual(rs.rate_from_trn(nmse, baud, rs.TRN_FITTED_FLOOR_NMSE, rs.TRN_FITTED_GAP_DB) * 2400,
                             held, nmse)

if __name__ == "__main__":
    unittest.main()
