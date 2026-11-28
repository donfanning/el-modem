"""Symbol rate and carrier follow what the line probe says each band can carry."""
import math
import unittest

import v34_rate_select as rs
from v34_call import L_TONES


def probe(f_db):
    return {"snr_db": 40.0, "tone_snr_db": {f: f_db(f) for f in L_TONES}}


class ProjectionTests(unittest.TestCase):
    def test_flat_line_prefers_the_widest_symbol_rate(self):
        blocks = rs.project(probe(lambda f: 40.0))
        rates = [b["max_rate"] for b in blocks]
        self.assertEqual(rates[-1], max(rates))
        self.assertEqual(rs.choose(blocks, blocks), 5)               # 3429

    def test_a_line_without_its_top_end_does_not_get_3429(self):
        # a codec / long-loop cut-off: tones above 3.4 kHz 30 dB down
        blocks = rs.project(probe(lambda f: 40.0 if f < 3400 else 10.0))
        rates = [b["max_rate"] for b in blocks]
        self.assertLess(rates[5], max(rates))
        self.assertNotEqual(rs.choose(blocks, blocks), 5)

    def test_disallowed_symbol_rates_are_unusable(self):
        blocks = rs.project(probe(lambda f: 40.0), allowed=[2400, 3000])
        self.assertEqual([i for i, b in enumerate(blocks) if b["max_rate"]], [0, 3])

    def test_without_per_tone_data_the_broadband_projection_is_kept(self):
        blocks = rs.project({"snr_db": 30.0})
        bits = math.floor(math.log2(1 + 10 ** ((30.0 - 7.8) / 10)))
        self.assertEqual([b["max_rate"] for b in blocks],
                         [max(0, min(14, int(bits * s / 2400))) for s in rs.NOMINAL])

    def test_choice_needs_both_directions(self):
        good = rs.project(probe(lambda f: 40.0))
        dead_top = [dict(b) for b in good]
        dead_top[5]["max_rate"] = 0                                   # the caller cannot receive 3429
        self.assertNotEqual(rs.choose(dead_top, good), 5)


class B1FallbackTests(unittest.TestCase):
    def test_measured_snr_sets_the_retrain_rate(self):
        # 18 dB on B1 at 3429 baud (the 1c caller): well below 31200, near what then worked
        r = rs.rate_after_b1(0.015, 3428.57, 31200)
        self.assertLessEqual(r, 21600)
        self.assertGreaterEqual(r, 14400)
        # a clean B1 that still failed: at least one step down
        self.assertEqual(rs.rate_after_b1(0.0006, 3428.57, 33600), 31200)
        self.assertEqual(rs.rate_after_b1(None, None, 28800), 26400)
        self.assertIsNone(rs.rate_after_b1(0.01, 2400, 2400))


class EchoTests(unittest.TestCase):
    def test_echo_lowers_the_projection_and_no_echo_changes_nothing(self):
        far = {"snr_db": 40.0, "tone_snr_db": {f: 40.0 for f in L_TONES}, "tone_amp": {f: 100.0 for f in L_TONES}}
        self.assertIs(rs.with_echo(far, None), far)
        quiet = rs.with_echo(far, {"tone_amp": {f: 0.01 for f in L_TONES}})            # 80 dB below: no effect
        self.assertEqual([b["max_rate"] for b in rs.project(quiet)], [b["max_rate"] for b in rs.project(far)])
        echoey = rs.with_echo(far, {"tone_amp": {f: 10.0 for f in L_TONES}})           # 20 dB signal-to-echo
        self.assertAlmostEqual(echoey["tone_snr_db"][1650], 20.0 - 10 * math.log10(1.01), places=1)
        self.assertLess(max(b["max_rate"] for b in rs.project(echoey)), max(b["max_rate"] for b in rs.project(far)))

    def test_a_stray_single_tone_is_not_echo(self):
        far = {"snr_db": 40.0, "tone_snr_db": {f: 40.0 for f in L_TONES}, "tone_amp": {f: 100.0 for f in L_TONES}}
        stray = {f: 0.01 for f in L_TONES}
        stray[1050] = stray[1350] = 5.0                        # tone B leaking into its neighbours only
        self.assertIs(rs.with_echo(far, {"tone_amp": stray}), far)


if __name__ == "__main__":
    unittest.main()
