import math
import unittest

import v90_constellation as c


class V90ConstellationTests(unittest.TestCase):
    def test_table1_linear_values(self):
        self.assertEqual([c.ucode_linear(u, "pcmu") for u in (40, 63, 104, 127)], [652, 1884, 12412, 32124])
        self.assertEqual([c.ucode_linear(u, "pcma") for u in (40, 63, 104, 127)], [784, 2016, 12544, 32256])

    def test_table15_limits(self):
        self.assertEqual(c.power_limit(0), 15124 ** 2)               # -0.5 dBm0
        self.assertEqual(c.power_limit(23), 4024 ** 2)               # -12 dBm0 (Patton 3120, 2026-11-22)
        self.assertEqual(c.power_limit(31), 2540 ** 2)               # -16 dBm0
        with self.assertRaises(ValueError):
            c.power_limit(32)

    def test_the_old_full_cpt_is_far_over_a_patton_limit(self):
        # The cause of the 2026-11-22 2600.network Phase 4 stall: 17 dB over.
        power = c.average_power([tuple(range(128))] * 6, 9, "pcmu")
        self.assertGreater(20 * math.log10(math.sqrt(power) / 4024), 17)

    def test_average_power_of_a_single_level_set_is_that_level(self):
        # K=0: one point per interval, every symbol at that level.
        self.assertAlmostEqual(c.average_power([(100,)] * 6, 0, "pcmu"), c.ucode_linear(100, "pcmu") ** 2)

    def test_designs_fit_the_limit_and_carry_k_bits(self):
        for law in ("pcmu", "pcma"):
            for code in (0, 11, 23, 31):
                limit = c.power_limit(code)
                for k in (6, 9, 15, 24, 30, 36):
                    with self.subTest(law=law, code=code, k=k):
                        design = c.design(k, limit, law)
                        if design is None:
                            continue
                        selectors, sets = design
                        per_interval = [sets[s] for s in selectors]
                        self.assertGreaterEqual(math.prod(len(s) for s in per_interval), 2 ** k)
                        self.assertLessEqual(c.average_power(per_interval, k, law), limit)
                        self.assertTrue(all(0 not in s for s in sets))
                        self.assertTrue(all(list(s) == sorted(set(s)) for s in sets))
        # At -12 dBm0 both the training and the 56k data sets must exist.
        self.assertIsNotNone(c.design(9, c.power_limit(23), "pcmu"))
        self.assertIsNotNone(c.design(36, c.power_limit(23), "pcmu"))

    def test_three_db_is_the_exact_ratio_and_alaw_keeps_ucode_zero(self):
        self.assertAlmostEqual(c.DATA_OVER_TRAINING, 1.9952623, places=6)   # 2 would allow 3.0103 dB
        self.assertEqual(c.TRAINING_K_RANGE, (6, 24))
        # A-law Ucode 0 is +-8, distinct; mu-law's +-0 is not (review #1001).
        _, sets = c.design(36, c.power_limit(23), "pcma")
        _, mu = c.design(36, c.power_limit(23), "pcmu")
        self.assertTrue(all(0 not in s for s in mu))
        self.assertEqual(c.ucode_linear(0, "pcma"), 8)

    def test_hand_worked_small_case_from_review(self):
        # Review #1001: K=3, sets [2,1] x3 and [1] x3 -> mu-law 112, A-law 832.
        sets = [(2, 1)] * 3 + [(1,)] * 3
        self.assertEqual(c.average_power(sets, 3, "pcmu"), 112)
        self.assertEqual(c.average_power(sets, 3, "pcma"), 832)

    def test_moduli_are_the_smallest_equal_split(self):
        self.assertEqual(c.moduli_for(9), [3] * 6)
        self.assertEqual(c.moduli_for(36), [64] * 6)
        self.assertGreaterEqual(math.prod(c.moduli_for(33)), 2 ** 33)


if __name__ == "__main__":
    unittest.main()
