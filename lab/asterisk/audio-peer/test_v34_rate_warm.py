#!/usr/bin/env python3
"""The background precoder-free power warm-up must not starve the media threads (2026-12-14).

Run flat out at data start it took about 1.2 s of pure-Python CPU and put the receiver 1.3-1.7 s behind while V.42
established on TuxedoCat and Empire calls; T401 then fired into a working exchange. It is now paced to a share of
one core by its own measured cost, and must still produce exactly the one-shot estimate."""
import os
import time
import unittest
from unittest import mock

import v34_rate_change as rc


class PacedWarmTests(unittest.TestCase):
    @mock.patch.dict(os.environ, {'V34_DATA_TX_POWER_ESTIMATE_FRAMES': '12'})
    def test_sliced_estimate_equals_the_one_shot_simulation(self):
        """Off the shipped table (non-default frame count) the sliced warm-up simulates frame by frame, pausing after
        each (N frames linear, 2N with non-linear), and gives exactly the one-shot simulation."""
        for rate, baud, shaping, nonlinear, trellis in ((24000, 3200.0, False, True, 2),
                                                        (33600, 3428.5714285714284, False, False, 0),
                                                        (21600, 2400.0, True, True, 1)):
            with self.subTest(rate=rate, trellis=trellis, nonlinear=nonlinear):
                pauses = []
                sliced = rc._sliced_zero_precoder_power(rate, baud, shaping, nonlinear, trellis, pauses.append)
                self.assertEqual(len(pauses), 12 * (2 if nonlinear else 1))
                one_shot = rc.zero_precoder_power(rate, baud, shaping, nonlinear, trellis)
                self.assertEqual(sliced, one_shot)

    def test_shipped_profiles_never_pause(self):
        pauses = []
        rc._sliced_zero_precoder_power(24000, 3200.0, False, True, 2, pauses.append)
        self.assertEqual(pauses, [])

    @mock.patch.dict(os.environ, {'V34_DATA_TX_POWER_ESTIMATE_FRAMES': '12'})
    def test_warm_thread_keeps_to_its_cpu_share(self):
        """At a 10 % share the warm-up takes about ten times its own work in wall time instead of running flat out.
        A non-default frame count keeps it off the shipped table, so it really simulates."""
        started = time.perf_counter()
        rc._sliced_zero_precoder_power(26400, 3200.0, False, True, 2, lambda work: None)
        cost = time.perf_counter() - started
        key = (26400, 3200.0, False, True, 2)
        rc._ZERO_POWER.pop(key, None)
        try:
            started = time.perf_counter()
            thread = rc.warm_zero_precoder_powers(3200.0, False, True, 2, [26400], share=0.1)
            thread.join(timeout=120)
            wall = time.perf_counter() - started
            self.assertFalse(thread.is_alive())
            self.assertIn(key, rc._ZERO_POWER)
            self.assertGreater(wall, 5 * cost, (wall, cost))      # margin for timer and scheduling coarseness
        finally:
            rc._ZERO_POWER.pop(key, None)

    def test_already_warm_profiles_are_skipped(self):
        key = (19200, 3200.0, False, False, 0)
        rc._remember(rc._ZERO_POWER, key, (1.0, 1.0))
        try:
            thread = rc.warm_zero_precoder_powers(3200.0, False, False, 0, [19200], share=0.1)
            thread.join(timeout=5)
            self.assertEqual(rc._ZERO_POWER[key], (1.0, 1.0))
        finally:
            rc._ZERO_POWER.pop(key, None)

    def test_share_must_be_a_fraction_of_a_core(self):
        for bad in (0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                rc.warm_zero_precoder_powers(3200.0, False, False, 0, [2400], share=bad)


if __name__ == "__main__":
    unittest.main()
