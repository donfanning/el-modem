#!/usr/bin/env python3
"""The shipped precoder-free power table equals the live simulation, covers every profile, and is used only for its
own inputs (2026-12-14: simulating these at data start starved the media threads)."""
import random
import unittest
from unittest import mock

import v34_data
import v34_negotiation
import v34_power_table as table

ZERO = (0j, 0j, 0j)
TYPES = tuple(type(v) for v in ZERO)
REL = 1e-12        # numpy versions differ in summation order: the non-linear average moves in the last bit (~1e-15)


def simulate(rate, baud, shaping, nonlinear, linear_power, trellis, frames=None):
    return v34_data.DataTx._estimate_power_cached(rate, baud, shaping, ZERO, nonlinear, linear_power, trellis, TYPES,
                                                  frames or table.FRAMES)


class ShippedPowerTests(unittest.TestCase):
    def assertPowersEqual(self, shipped, simulated):
        for a, b in zip(shipped, simulated):
            self.assertAlmostEqual(a, b, delta=REL * abs(b))

    def test_sampled_profiles_equal_the_live_simulation(self):
        rng = random.Random(7)
        keys = rng.sample(sorted(table.POWER), 12) + [(24000, 3200, False, 2), (33600, 3429, False, 0)]
        for rate, baud, shaping, trellis in keys:
            with self.subTest(rate=rate, baud=baud, shaping=shaping, trellis=trellis):
                lin = simulate(rate, baud, shaping, False, 1.0, trellis)
                avg = simulate(rate, baud, shaping, True, lin, trellis)
                self.assertPowersEqual(table.POWER[(rate, baud, shaping, trellis)], (lin, avg))

    def test_the_live_fractional_symbol_rate_reads_the_table(self):
        baud = 3428.5714285714284                      # what the call path passes for 3429
        lin = v34_data.DataTx._estimate_power(31200, baud, False, None, trellis=2)
        avg = v34_data.DataTx._estimate_power(31200, baud, False, None, nonlinear=True, linear_power=lin, trellis=2)
        self.assertEqual((lin, avg), table.POWER[(31200, 3429, False, 2)])
        self.assertAlmostEqual(lin, simulate(31200, baud, False, False, 1.0, 2), delta=REL * lin)

    def test_every_supported_profile_is_shipped(self):
        for baud in v34_data.FRAMING:
            for rate in range(2400, 33601, 2400):
                for shaping in (False, True):
                    if v34_negotiation.supported(rate, baud, shaping):
                        for trellis in (0, 1, 2):
                            self.assertIn((rate, baud, shaping, trellis), table.POWER)

    def test_other_inputs_are_still_simulated(self):
        key = (24000, 3200, False, 2)
        with mock.patch.object(v34_data.DataTx, '_estimate_power_cached', return_value=-1.0) as sim:
            # a precoder, another frame count, or a non-linear linear power that is not the table's own
            self.assertEqual(v34_data.DataTx._estimate_power(24000, 3200, False, (0.1 + 0j, 0j, 0j), trellis=2), -1.0)
            self.assertEqual(v34_data.DataTx._estimate_power(24000, 3200, False, None, trellis=2, estimate_frames=4),
                             -1.0)
            self.assertEqual(v34_data.DataTx._estimate_power(24000, 3200, False, None, nonlinear=True,
                                                             linear_power=table.POWER[key][0] * 1.01, trellis=2), -1.0)
            self.assertEqual(sim.call_count, 3)
            self.assertEqual(v34_data.DataTx._estimate_power(24000, 3200, False, None, trellis=2), table.POWER[key][0])
            self.assertEqual(sim.call_count, 3)

    def test_in_pieces_and_frame_by_frame(self):
        h = (0.01 + 0.02j, -0.03 + 0j, 0.004 - 0.01j)
        for rate, baud, expanded in ((4800, 2400, False), (31200, 3200, False), (33600, 3429, True)):
            for nonlinear in (False, True):
                with self.subTest(rate=rate, nonlinear=nonlinear):
                    drawn, sums, count = random.Random(1), 0., 0
                    tx = v34_data.DataTx(rate, baud, expanded, h, nonlinear, 0, (300., 310.))
                    tx.inv_offset = 0
                    for _ in range(40):
                        frame = tx.data_frame(v34_data._random_bits(drawn, tx.bits_per_data_frame))
                        sums, count = sums + sum(abs(x) ** 2 for x in frame), count + len(frame)
                    for pieces in ((40,), (1,) * 40, (0, 7, 33)):
                        job = v34_data._PowerEstimateAccumulator(rate, baud, expanded, h, nonlinear, 300., 0)
                        self.assertEqual([job.advance(piece) for piece in pieces], list(pieces))
                        self.assertAlmostEqual(job.power, sums / count, delta=REL * job.power)

    def test_data_tx_built_from_the_table_matches_a_simulated_one(self):
        shipped = v34_data.DataTx(26400, 3200, nonlinear=True, trellis=2)
        lin = simulate(26400, 3200, False, False, 1.0, 2)
        self.assertPowersEqual((shipped._linear_power, shipped.avg_power), (lin, simulate(26400, 3200, False, True, lin, 2)))


if __name__ == "__main__":
    unittest.main()
