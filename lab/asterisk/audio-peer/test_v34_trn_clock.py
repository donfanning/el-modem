"""Bounded per-call opt-in lifecycle and timing handoff safety."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import v34_tx
from v34_trn_clock import TrnClock, MAX_ROWS, fit_validation_ranges
from v34_receive_dsp import ReceiveDsp, configured


class TrnClockTests(unittest.TestCase):
    def test_short_trn_uses_disjoint_middle_fit_and_late_validation_windows(self):
        fit_start, fit_stop, hold_start, hold_stop = fit_validation_ranges(1549)
        self.assertEqual((fit_start, fit_stop), (199, 699))
        self.assertEqual((hold_start, hold_stop), (949, 1449))
        self.assertEqual(fit_stop-fit_start, 500)
        self.assertEqual(hold_stop-hold_start, 500)
        self.assertEqual(hold_start-fit_stop, 250)

    def test_shorter_trn_reduces_block_sizes_but_preserves_guards(self):
        fit_start, fit_stop, hold_start, hold_stop = fit_validation_ranges(1260)
        self.assertEqual((fit_start, fit_stop), (100, 555))
        self.assertEqual((hold_start, hold_stop), (705, 1160))
        self.assertEqual(hold_start-fit_stop, 150)
        self.assertEqual(fit_validation_ranges(950), (100, 400, 550, 850))

    def test_long_trn_keeps_the_qualified_window_layout(self):
        self.assertEqual(fit_validation_ranges(6000), (4400, 4900, 5400, 5900))

    def test_short_trn_requires_at_least_300_fit_and_validation_rows(self):
        with self.assertRaisesRegex(ValueError, 'insufficient guarded TRN'):
            fit_validation_ranges(949)

    def test_default_is_off_and_clock_only_retains_no_tx_history(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(configured(SimpleNamespace()))
        dsp = ReceiveDsp(SimpleNamespace(), trn_clock=True)
        for _ in range(1000):
            dsp.commit_tx(np.ones(160))
        self.assertEqual(dsp.length, 0)
        self.assertEqual(len(dsp.source), 1024)

    def test_models_are_isolated_and_rows_bounded(self):
        left, right = TrnClock(), TrnClock()
        for i in range(MAX_ROWS+100):
            left.rows.append(dict(index=i))
        self.assertEqual(len(left.rows), MAX_ROWS)
        self.assertEqual(len(right.rows), 0)

    def test_rejected_handoff_preserves_state_and_accepted_handoff_is_once(self):
        clock = TrnClock()
        eq = SimpleNamespace(k=8500, dt=2., vel=.01, h=np.ones(24), _grid='old')
        clock.model = dict(accepted=False)
        clock.apply(eq, 16)
        self.assertEqual(eq.dt, 2.)
        self.assertEqual(eq._grid, 'old')
        clock.model = dict(accepted=True, offset_samples=.7,
                           samples_per_symbol_correction=.0003, anchor_trn_symbol=4500)
        clock.taps = np.full(24, 2j)
        clock.apply(eq, 16)
        self.assertAlmostEqual(eq.dt, .7+.0003*(8500-16-4500))
        self.assertEqual(eq.vel, .0003)
        self.assertIsNone(eq._grid)
        clock.taps[0] = 19
        self.assertEqual(eq.h[0], 2j)
        eq.dt = 7.
        clock.apply(eq, 16)
        self.assertEqual(eq.dt, 7.)

    def _gate_eq(self, freq):
        # baud 3428.57, fc 1959.18, 2.3333 samples per symbol: velocity = -freq * 0.6499
        return SimpleNamespace(k=8500, dt=2., vel=.01, h=np.ones(24), _grid='old', freq=freq,
                               R=SimpleNamespace(baud=3428.5714285714284, fc=1959.1836734693877, spl=8000/3428.5714285714284))

    def _accepted_clock(self, velocity):
        clock = TrnClock()
        clock.model = dict(accepted=True, offset_samples=.7, samples_per_symbol_correction=velocity, anchor_trn_symbol=4500)
        clock.taps = np.full(24, 2j)
        return clock

    def test_gate_is_off_by_default(self):
        import os
        from unittest import mock
        eq = self._gate_eq(-4.9e-4)
        clock = self._accepted_clock(2.33e-4)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('V34_CLOCK_FIT_GATE', None)
            clock.apply(eq, 16)
        self.assertEqual(eq.vel, 2.33e-4)
        self.assertNotIn('gate', clock.model)

    def test_gate_replaces_an_implausible_fit_velocity(self):
        import os
        from unittest import mock
        eq = self._gate_eq(-4.9e-4)                      # carrier-derived velocity 3.18e-4
        clock = self._accepted_clock(2.33e-4)            # the dialup.world try1 fit, 27% low
        with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
            clock.apply(eq, 16)
        self.assertAlmostEqual(eq.vel, 3.18e-4, delta=.02e-4)
        self.assertEqual(clock.model['gate'], 'replaced')
        self.assertAlmostEqual(clock.model['gate_fitted_velocity'], 2.33e-4)
        self.assertAlmostEqual(eq.dt, .7+eq.vel*(8500-16-4500))

    def test_gate_keeps_a_plausible_fit_velocity(self):
        import os
        from unittest import mock
        for fitted in (3.0e-4, 3.3e-4, 2.9e-4):          # the 15 good dialup.world fits lie within about 10%
            eq = self._gate_eq(-4.9e-4)
            clock = self._accepted_clock(fitted)
            with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
                clock.apply(eq, 16)
            self.assertEqual(eq.vel, fitted)
            self.assertEqual(clock.model['gate'], 'passed')

    def test_gate_keeps_the_fit_when_it_validated_better_than_the_carrier_velocity(self):
        # linesim, far clock 100 ppm off: the fit (2.2e-4) is right and the carrier loop reads low (9e-5) because the
        # taps absorb part of the rotation; scored on the held-out TRN the fit wins
        import os
        from unittest import mock
        eq = self._gate_eq(-1.4e-4)                      # carrier-derived 9.1e-5
        clock = self._accepted_clock(2.2e-4)
        clock.model.update(carrier_velocity_at_fit=9.1e-5, validation_mse=1e-4, carrier_validation_mse=6e-4)
        clock.carrier_taps = np.full(24, 3j)
        with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
            clock.apply(eq, 16)
        self.assertEqual(eq.vel, 2.2e-4)
        self.assertEqual(eq.h[0], 2j)                    # the fit's own taps
        self.assertEqual(clock.model['gate'], 'kept')

    def test_gate_replaces_with_the_carrier_taps_when_the_carrier_velocity_validated_better(self):
        import os
        from unittest import mock
        eq = self._gate_eq(-4.9e-4)
        clock = self._accepted_clock(2.33e-4)
        clock.model.update(carrier_velocity_at_fit=3.18e-4, validation_mse=6e-4, carrier_validation_mse=2e-4)
        clock.carrier_taps = np.full(24, 3j)
        with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
            clock.apply(eq, 16)
        self.assertEqual(eq.vel, 3.18e-4)
        self.assertEqual(eq.h[0], 3j)                    # taps fitted for the velocity applied
        self.assertEqual(clock.model['gate'], 'replaced')

    def test_the_carrier_velocity_counts_the_offset_already_in_the_receive_carrier(self):
        # dialup.world 2026-11-26: the probe moved the receive carrier by -0.23 Hz (most of a 130 ppm clock's offset)
        # and the carrier loop then read only -1e-5 rad/symbol
        eq = self._gate_eq(-1.0e-5)
        eq.R.fc = 1959.1836734693877 - 0.23
        v = TrnClock.carrier_derived_velocity(eq)
        self.assertAlmostEqual(v, 0.23/1959.18*eq.R.spl + 1.0e-5*0.6499, delta=0.03e-4)
        self.assertGreater(v, 2.5e-4)

    def test_gate_uses_an_absolute_floor_when_the_carrier_offset_is_tiny(self):
        import os
        from unittest import mock
        eq = self._gate_eq(-1e-6)                        # Queens-like: ~1e-6 rad/symbol
        clock = self._accepted_clock(3e-5)               # differs by far more than 15% of 6.5e-7 but under the floor
        with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
            clock.apply(eq, 16)
        self.assertEqual(eq.vel, 3e-5)

    def _rejected_clock(self, velocity=2.945e-4):
        clock = TrnClock()
        clock.model = dict(accepted=False, offset_samples=.533, samples_per_symbol_correction=velocity, anchor_trn_symbol=4703.5)
        clock.taps = np.full(24, 2j)
        return clock

    def test_rejected_fit_stays_bypassed_without_the_gate(self):
        import os
        from unittest import mock
        eq = self._gate_eq(-4.9e-4)
        clock = self._rejected_clock()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('V34_CLOCK_FIT_GATE', None)
            clock.apply(eq, 16)
        self.assertEqual(eq.dt, 2.)
        self.assertEqual(eq._grid, 'old')

    def test_gate_applies_a_rejected_fit_with_the_carrier_velocity_when_they_agree(self):
        import os
        from unittest import mock
        eq = self._gate_eq(-4.9e-4)                      # carrier-derived 3.18e-4; fit 2.945e-4 is 7% below
        clock = self._rejected_clock()
        with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
            clock.apply(eq, 16)
        self.assertAlmostEqual(eq.vel, 3.18e-4, delta=.02e-4)
        self.assertAlmostEqual(eq.dt, .533+eq.vel*(8500-16-4703.5))
        self.assertEqual(clock.model['gate'], 'fallback')
        self.assertEqual(eq.h[0], 1)                     # taps of a rejected fit are not used
        self.assertIsNone(eq._grid)

    def test_gate_leaves_a_rejected_fit_alone_when_the_clock_error_is_small_or_disagrees(self):
        import os
        from unittest import mock
        for freq, fitted in ((-1e-6, 3e-7), (-4.9e-4, 1.0e-4)):    # Queens-like; fit far from the carrier value
            eq = self._gate_eq(freq)
            clock = self._rejected_clock(fitted)
            with mock.patch.dict(os.environ, {'V34_CLOCK_FIT_GATE': '1'}):
                clock.apply(eq, 16)
            self.assertEqual(eq.dt, 2.)
            self.assertNotIn('gate', clock.model)

    def test_missing_trn_rejects_and_releases_rows(self):
        clock = TrnClock(); clock.rows.append(dict(index=1))
        eq = self._gate_eq(0.)
        eq._clock_capture, eq._clock_grid_source = True, np.ones(100)
        clock.after_feed(SimpleNamespace(trn_end=6000, eq=eq, role='answer', c16=True))
        self.assertFalse(clock.model['accepted'])
        self.assertEqual(len(clock.rows), 0)
        self.assertFalse(eq._clock_capture)
        self.assertFalse(hasattr(eq, '_clock_grid_source'))

    def _captured(self, end=1300):
        """A clock with a TRN of ``end`` symbols captured, and its receiver."""
        from v34_trn_clock import windows
        rng = np.random.default_rng(1300)
        clock, eq = TrnClock(), self._gate_eq(-4.9e-4)
        positions, taps = 12.37+np.arange(24)*7/6, rng.normal(size=24)+0j
        for index in range(end):
            source = rng.normal(size=60)+1j*rng.normal(size=60)
            window = windows(source[None], positions[None], np.ones(1), np.zeros(1))[0]
            clock.rows.append(dict(index=index, source=source, positions=positions, origin=int(index*7/3),
                                   rotation=1+0j, dt=0., taps=taps, window=window))
        return clock, SimpleNamespace(trn_end=end, eq=eq, role='answer', c16=True,
                                      known_trn=lambda count: v34_tx.trn_symbols(count, 'answer', 16)[0])

    @staticmethod
    def _found(clock):
        return {k: v for k, v in clock.model.items() if k != 'fit_seconds'}, clock.taps, clock.carrier_taps

    def test_the_fit_is_spread_over_packets_and_finds_the_same(self):
        clock, receiver = self._captured()
        clock.after_feed(receiver)
        whole = self._found(clock)
        paced, receiver = self._captured()
        packets = 0
        while paced.model is None:
            paced.after_feed(receiver, .02, .1)         # the receiver took longer than the packet: one step at a time
            self.assertEqual(len(paced.rows), 0)
            receiver.eq.freq = 1.                       # the carrier loop goes on meanwhile
            packets += 1
        self.assertGreater(packets, 15)
        np.testing.assert_equal(self._found(paced), whole)

    def test_the_first_data_block_gets_the_whole_fit(self):
        clock, receiver = self._captured()
        clock.after_feed(receiver)
        paced, receiver = self._captured()
        paced.after_feed(receiver, .02, .1)
        self.assertIsNone(paced.model)
        paced.finish()                                  # apply() begins with it
        np.testing.assert_equal(self._found(paced), self._found(clock))

    def test_a_fit_that_does_not_read_the_training_is_none(self):
        # with sound lost in TRN: 1 % better than nothing, and taken for a slope
        for case in ('heard', 'lost its place', 'only the equalizer reads it'):
            with self.subTest(case), patch('v34_trn_clock.decide', return_value=(True, 'slope')):
                clock, receiver = self._captured()
                known = receiver.known_trn(1300)
                for i, row in enumerate(clock.rows):
                    wanted = known[i]*(1 if i % 2 else 1.1)                    # the equalizer has some noise too
                    if case == 'heard':
                        size = wanted/(row['window']@row['taps'])
                        row['source'], row['window'] = row['source']*size, row['window']*size
                    elif case != 'lost its place':
                        row['taps'] = row['window'].conj()*wanted/np.vdot(row['window'], row['window'])
                clock.after_feed(receiver)
                self.assertEqual((clock.model.get('reason'), clock.model['accepted']), (None, case == 'heard'))
                # The carrier loop agrees with its slope. That saves a fit that is only little better than none (above),
                # and not one that did not read the training: its offset means nothing.
                eq = receiver.eq
                clock.model['samples_per_symbol_correction'] = clock.carrier_derived_velocity(eq)
                with patch.dict('os.environ', {'V34_CLOCK_FIT_GATE': '1'}):
                    clock.apply(eq, 16)
                self.assertEqual((clock.applied, eq.dt != 2.), (case == 'heard',)*2)

    def test_a_short_trn_is_fitted_with_the_mp_after_it(self):
        # a phase 4 TRN can be as short as 768 symbols
        for noise, fitted in ((.05, True), (.6, False)):
            with self.subTest(noise=noise), patch('v34_trn_clock.decide', return_value=(True, 'slope')):
                clock, receiver = self._captured(3000)
                rng = np.random.default_rng(5)
                sent = np.array([complex(*v34_tx.C16[a])*v34_tx.ROT_CW[b] for a, b in rng.integers(0, 4, (3000, 2))])
                sent[:768] = receiver.known_trn(768)
                for row, wanted in zip(clock.rows, sent):
                    size = (wanted+noise*complex(*rng.normal(size=2)))/(row['window']@row['taps'])
                    row['source'], row['window'] = row['source']*size, row['window']*size
                receiver.trn_end = 768
                clock.after_feed(receiver)
                self.assertEqual(clock.model['accepted'], fitted)
                if fitted:
                    self.assertTrue(clock.model['uses_mp'])
                    self.assertEqual(clock.model['validation_symbols'], [2400, 2900])
                    self.assertLess(clock.model['running_mse'], .01)
                else:
                    self.assertIn('too noisy', clock.model['reason'])

    def test_a_fit_given_up_with_the_call_leaves_quietly(self):
        clock, receiver = self._captured()
        clock.after_feed(receiver, .02, .1)
        clock._work.steps.close()
        self.assertIsNone(clock.model)

    def test_old_domain_predictor_cannot_be_combined_with_clock(self):
        with self.assertRaisesRegex(ValueError, 'ordinary detection'):
            ReceiveDsp(SimpleNamespace(), trn_clock=True, predictive=True)


if __name__ == '__main__':
    unittest.main()


class VelocityOverrideTests(unittest.TestCase):
    """The test-only override replaces only the slope; the fitted offset and anchor are kept."""

    def _apply(self, env):
        clock = TrnClock()
        clock.model = dict(accepted=True, offset_samples=0.25, samples_per_symbol_correction=5.348e-4,
                           anchor_trn_symbol=4661.5)
        clock.taps = np.zeros(4)
        eq = SimpleNamespace(k=6973, dt=0.0, vel=0.0, h=None, _grid=object())
        with patch.dict(os.environ, env, clear=False):
            if not env:
                os.environ.pop('V34_CLOCK_VELOCITY_OVERRIDE', None)
            clock.apply(eq, 0)
        return clock, eq

    def test_unset_keeps_the_fitted_slope(self):
        clock, eq = self._apply({})
        self.assertEqual(eq.vel, 5.348e-4)
        self.assertNotIn('velocity_override', clock.model)

    def test_override_replaces_only_the_slope(self):
        clock, eq = self._apply({'V34_CLOCK_VELOCITY_OVERRIDE': '5.833e-4'})
        self.assertEqual(eq.vel, 5.833e-4)
        self.assertAlmostEqual(eq.dt, 0.25 + 5.833e-4 * (6973 - 4661.5))
        self.assertEqual(clock.model['velocity_override'], 5.833e-4)
