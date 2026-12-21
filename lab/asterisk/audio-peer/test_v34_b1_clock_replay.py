"""The offline causal probe must establish baseline/operator identity first."""
import copy
import unittest

import numpy as np

from tools.b1_clock_replay import analyse, evaluate
from v34_negotiation import DirectionParameters
from v34_receive import Receiver
from v34_trn_clock import windows


class ClockReplayTests(unittest.TestCase):
    def fixture(self):
        profile = DirectionParameters(33600, 24000/7, 1959.1836734693877,
                                      0, False, False, (0,)*6)
        states = ((0,0,0,0), (0,1,0,0))
        linear = Receiver(profile, 'answer').linear
        count, taps = len(linear), np.zeros(48, dtype=complex)
        taps[0] = 1
        rng = np.random.default_rng(1125)
        source = rng.normal(size=(count, 80)).astype(complex)
        source[:, 10] = linear
        positions = np.tile(np.arange(10, 58), (count, 1))
        w = windows(source, positions, np.ones(count), np.zeros(count))
        baseline = evaluate(profile, w, taps, states)
        self.assertEqual(baseline['bit_errors'], 0)
        metadata = dict(truncated=False, errors=[], groups=[dict(id=1, role='answer', epoch=0)],
                        phases=dict(phase4=2, b1=3), epochs=[dict(
                            phase4=dict(b1_symbol=100), qualification=dict(
                                profile=dict(rate=profile.rate, baud=profile.baud, carrier=profile.carrier,
                                             trellis=0, shaping=False, nonlinear=False, precoder=[0]*6),
                                search_policy=dict(initial_states=[list(s) for s in states], boundary_offsets=[0]),
                                **baseline))])
        # A second execution of the same symbol numbers must not be appended.
        arrays = dict(eq1_phase=np.r_[2, np.full(2*count, 3)],
                      eq1_symbol=np.r_[96, np.arange(100,100+count), np.arange(100,100+count)],
                      eq1_window=np.vstack([w[:1], w, w*17]),
                      eq1_taps=np.tile(taps, (1+2*count,1)),
                      eq1_observed=np.r_[w[0]@taps, w@taps, w@taps*17],
                      eq1_source=np.vstack([source[:1],source,source*17]),
                      eq1_positions=np.vstack([positions[:1],positions,positions]),
                      eq1_rotation=np.ones(1+2*count, dtype=complex),
                      eq1_timing=np.zeros((1+2*count,5)))
        return metadata, arrays

    def test_replays_first_execution_and_labels_earlier_taps(self):
        metadata, arrays = self.fixture()
        result = analyse(metadata, arrays)
        self.assertEqual(result['conditions']['baseline']['bit_errors'], 0)
        self.assertEqual(result['conditions']['timing_rollback']['bit_errors'], 0)
        self.assertEqual(result['earlier_taps_gap_symbols'], 4)
        self.assertFalse(result['exact_pre_apply_state_retained'])

    def test_aborts_on_saved_observation_mismatch(self):
        metadata, arrays = self.fixture()
        arrays['eq1_observed'][1] += .01
        with self.assertRaisesRegex(ValueError, 'observations'):
            analyse(metadata, arrays)

    def test_aborts_on_interpolation_support_mismatch(self):
        metadata, arrays = self.fixture()
        arrays['eq1_source'][1,10] += .01
        with self.assertRaisesRegex(ValueError, 'interpolation support'):
            analyse(metadata, arrays)

    def test_aborts_on_production_baseline_mismatch(self):
        metadata, arrays = self.fixture()
        metadata['epochs'][0]['qualification']['bit_errors'] = 1
        with self.assertRaisesRegex(ValueError, 'baseline'):
            analyse(metadata, arrays)

    def test_rejects_incomplete_execution_and_truncated_capture(self):
        metadata, arrays = self.fixture()
        arrays['eq1_symbol'][8] += 1
        with self.assertRaisesRegex(ValueError, 'non-contiguous'):
            analyse(metadata, arrays)
        metadata = copy.deepcopy(metadata)
        metadata['truncated'] = True
        with self.assertRaisesRegex(ValueError, 'truncated'):
            analyse(metadata, arrays)


if __name__ == '__main__':
    unittest.main()
