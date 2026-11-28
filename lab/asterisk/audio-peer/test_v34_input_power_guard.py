"""Input fades must not destroy trained feedback state or sample-clock accounting."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from v34_rx import InputPowerGuard,Phase3Receiver,Phase3Rx,Phase4Receiver,SymbolEq


class InputPowerGuardTests(unittest.TestCase):
    def test_fade_mode_holds_partial_power_and_keeps_silence_profile_unchanged(self):
        guard=InputPowerGuard('fade')
        for _ in range(64):guard.observe_training(100.)
        guard.arm()
        self.assertTrue(guard.hold(24.))
        for _ in range(20):self.assertTrue(guard.hold(49.))
        for _ in range(7):self.assertTrue(guard.hold(50.))
        self.assertFalse(guard.hold(50.))
        self.assertEqual(guard.report()['mode'],'fade')
        self.assertEqual(InputPowerGuard().ENTER_RATIO,1e-4)
        with self.assertRaises(ValueError):InputPowerGuard('unknown')
        eq=self.equalizer()
        with patch.dict('os.environ',{'V34_INPUT_POWER_GUARD':'fade'}):
            configured=SymbolEq(eq.R,0)
        self.assertEqual(configured._input_guard.mode,'fade')

    def trained(self):
        guard=InputPowerGuard()
        for _ in range(64):guard.observe_training(100.)
        guard.observe_training(1e20)
        guard.arm()
        return guard

    def test_training_reference_is_robust_and_short_training_bypasses(self):
        guard=self.trained();self.assertEqual(guard.reference,100.)
        guard.observe_training(1e-30);self.assertEqual(guard.reference,100.)
        short=InputPowerGuard()
        for _ in range(31):short.observe_training(100.)
        short.arm();self.assertFalse(short.hold(0.));self.assertFalse(short.report()['reference_available'])

    def test_return_requires_consecutive_power_above_hysteresis(self):
        guard=self.trained()
        self.assertTrue(guard.hold(0.))
        for _ in range(7):self.assertTrue(guard.hold(.05))
        self.assertTrue(guard.hold(.02))  # above entry, below exit: restart confirmation
        for _ in range(7):self.assertTrue(guard.hold(.05))
        self.assertFalse(guard.hold(.05))
        self.assertEqual(guard.report()['events'],1)
        self.assertEqual(guard.report()['power_returns'],1)
        self.assertFalse(guard.report()['feedback_held'])
        self.assertTrue(guard.hold(float('nan')))
        self.assertEqual(guard.report()['events'],2)

    def equalizer(self,native=False,mode='centroid'):
        R=Phase3Rx(3200,1800,'answer');R._span=12;R.lag=0;R.delay=0
        R.taps=np.zeros(24,complex);R.taps[12]=1;R._z=np.ones(2000,complex)
        with patch.dict('os.environ',{'V34_INPUT_POWER_GUARD':'1'}):eq=SymbolEq(R,0,timing_mode=mode)
        eq._native_feedback=native
        eq.window=lambda k:np.ones(24,complex)
        # Learn the reference through the actual pre-data step path.
        for _ in range(512):eq.step(decide=lambda y:y)
        eq.begin_data_tracking(False)
        self.assertTrue(eq._input_guard.report()['reference_available'])
        return eq

    def test_low_input_freezes_feedback_but_advances_both_oscillators(self):
        for native in (False,True):
            for mode in ('centroid','gradient'):
                with self.subTest(native=native,mode=mode):
                    eq=self.equalizer(native,mode)
                    eq.freq=.001;eq.vel=1e-5;eq.dt=.03;eq.phase=.4
                    eq.ktp=.02;eq.kti=.0001;eq.cf=.7
                    eq._gradient_rows=[('old-domain',)]
                    before=eq.h.copy();k=eq.k;n=eq._n
                    eq.window=lambda k:np.full(24,1e-6+0j)
                    for _ in range(240):eq.step(decide=lambda y:1+1j)
                    np.testing.assert_array_equal(eq.h,before)
                    self.assertEqual(eq.k,k+240);self.assertEqual(eq._n,n)
                    self.assertAlmostEqual(eq.dt,.03+240*1e-5)
                    self.assertAlmostEqual(eq.phase,.4+240*.001)
                    self.assertEqual(eq.freq,.001);self.assertEqual(eq.vel,1e-5)
                    self.assertEqual(eq.cf,.7);self.assertEqual(eq._gradient_rows,[])
                    self.assertEqual(eq._input_guard.held_symbols,240)
                    self.assertFalse(eq.timing_snapshot()['tap_adaptation'])
                    # On returning power, feedback cannot restart on the first window.
                    eq.window=lambda k:np.ones(24,complex)
                    for _ in range(7):eq.step(decide=lambda y:y)
                    self.assertTrue(eq._input_guard.holding)
                    eq.step(decide=lambda y:y)
                    self.assertFalse(eq._input_guard.holding)
                    self.assertEqual(eq._input_guard.power_returns,1)
                    self.assertEqual(eq.k,k+248)

    def test_default_remains_disabled_and_clean_power_has_exact_pcm_state_parity(self):
        eq=self.equalizer();plain=copy.deepcopy(eq);plain._input_guard=None
        for _ in range(100):
            self.assertEqual(eq.step(decide=lambda y:1+1j),plain.step(decide=lambda y:1+1j))
        np.testing.assert_array_equal(eq.h,plain.h)
        for key in ('dt','vel','phase','freq','slips'):self.assertEqual(getattr(eq,key),getattr(plain,key))
        self.assertEqual(eq._input_guard.events,0)
        with patch.dict('os.environ',{'V34_INPUT_POWER_GUARD':'0'}):
            default=SymbolEq(eq.R,0)
        self.assertIsNone(default._input_guard)

    def test_phase3_and_phase4_receivers_hold_on_silence_by_default(self):
        # A lost frame is played as silence; the normalised decision-directed update then blew up the phase-3 taps
        # and J never decoded (2 % packet loss, line-simulator sweep 2026-11-26). The training receivers hold on it
        # whatever V34_INPUT_POWER_GUARD says, as the V.90 upstream receiver does.
        R=Phase3Rx(3200,1800,'answer');R._span=12;R.lag=0;R.delay=0
        R.taps=np.zeros(24,complex);R.taps[12]=1;R._z=np.ones(2000,complex)
        with patch.dict('os.environ',{'V34_INPUT_POWER_GUARD':'0'}):
            p3=Phase3Receiver(R,0)
            p4=Phase4Receiver(R,0)
        for rcv in (p3,p4):
            self.assertIsNotNone(rcv.eq._input_guard)
            self.assertEqual(rcv.eq._input_guard.mode,'silence')
            self.assertFalse(rcv.eq._input_guard.armed)
        p3.eq.window=lambda k:np.ones(24,complex)
        p3.eq.available=lambda:InputPowerGuard.MIN_REFERENCE_SAMPLES+40
        p3.feed()
        guard=p3.eq._input_guard
        self.assertTrue(guard.armed)
        self.assertTrue(guard.report()['reference_available'])
        before=p3.eq.h.copy()
        p3.eq.window=lambda k:np.zeros(24,complex)
        p3.eq.available=lambda:InputPowerGuard.MIN_REFERENCE_SAMPLES+140
        p3.feed()
        self.assertTrue(guard.holding)
        np.testing.assert_array_equal(p3.eq.h,before)

    def test_phase3_guard_arms_with_a_reference_whatever_the_starting_symbol(self):
        # The equalizer starts at k_trn, not 0. Arming on a symbol count with a sparse power sample armed the guard
        # one sample short of its reference, so it could never hold (seed 6, 2 % loss toward the caller).
        for k_trn in (0,7,432):
            R=Phase3Rx(3200,1800,'answer');R._span=12;R.lag=0;R.delay=0
            R.taps=np.zeros(24,complex);R.taps[12]=1;R._z=np.ones(2000,complex)
            p3=Phase3Receiver(R,k_trn)
            p3.eq.window=lambda k:np.ones(24,complex)
            start=p3.eq.k
            p3.eq.available=lambda:start+InputPowerGuard.MIN_REFERENCE_SAMPLES+1
            p3.feed()
            guard=p3.eq._input_guard
            self.assertTrue(guard.armed,k_trn)
            self.assertTrue(guard.report()['reference_available'],k_trn)
            before=p3.eq.h.copy()
            p3.eq.window=lambda k:np.zeros(24,complex)
            more=p3.eq.k+100
            p3.eq.available=lambda:more
            p3.feed()
            self.assertTrue(guard.holding,k_trn)
            np.testing.assert_array_equal(p3.eq.h,before)

    def test_an_erasure_is_evidence_of_neither_sign(self):
        # review-11-27: counted as agreement, an erasure after the true TRN end made a later run
        # (true end 1000, hold [1050,1150) -> 1150). Excluded, the end is the last observed agreement.
        from v34_rx import TRN_ERASED, TrnEndTracker, trn_end_from_mismatch
        for hold_start, length, expect in [(960, 80, 960), (1050, 100, 1000), (200, 60, 1000)]:
            mismatch = [TRN_ERASED if hold_start <= k < hold_start + length else int(k >= 1000)
                        for k in range(1400)]
            tracker = TrnEndTracker()
            for m in mismatch:
                tracker.append(m)
            ends = {trn_end_from_mismatch(mismatch), trn_end_from_mismatch(mismatch, last=True)}
            if hold_start > 1000 or hold_start + length <= 1000:
                self.assertEqual(ends, {expect}, (hold_start, length))
            else:
                self.assertTrue(all(hold_start <= e <= 1000 for e in ends), ends)   # inside the hold: bracketed
            self.assertTrue(tracker.longest_end in (expect, 1000) or hold_start <= tracker.longest_end <= 1000)


    def edge_guard(self, training):
        guard=InputPowerGuard('silence'); guard.use_edge_band(14)
        for e in training: guard.observe_training(e)
        guard.arm(); return guard

    def test_a_dropout_during_reference_collection_does_not_set_the_band(self):
        clean=[1.0,0.97,1.03,0.96,1.05]*7
        guard=self.edge_guard(clean[:10]+[1e-6]*8+clean[10:])     # a lost frame among the reference samples
        self.assertAlmostEqual(guard.edge_floor,0.96/np.median(clean),places=2)
        self.assertGreater(guard.ENTER_RATIO,0.4)                  # still catches an edge window at 0.43
        self.assertTrue(guard.hold(0.3*guard.reference))

    def test_a_lasting_level_drop_re_references_instead_of_holding_for_good(self):
        guard=self.edge_guard([1.0,0.97,1.03,0.96,1.05]*7)
        self.assertTrue(guard.hold(0.25))                          # the line steps down 6 dB and stays there
        for _ in range(2*guard.RETURN_SYMBOLS):
            held=guard.hold(0.25)
        self.assertFalse(held)
        self.assertEqual(guard.rereferences,1)
        self.assertAlmostEqual(guard.reference,0.25)
        self.assertFalse(guard.hold(0.26))                         # tracking at the new level
        self.assertTrue(guard.hold(1e-7))                          # and a real loss still holds

    def test_a_lost_frame_does_not_re_reference(self):
        guard=self.edge_guard([1.0,0.97,1.03,0.96,1.05]*7)
        ref=guard.reference
        for e in [0.87,0.43,0.0045]+[1e-7]*60+[0.3,0.8]:           # edge in, silence, edge out
            guard.hold(e)
        self.assertEqual(guard.rereferences,0)
        self.assertEqual(guard.reference,ref)


if __name__=='__main__':unittest.main()
