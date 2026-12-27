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


class DataPowerTests(unittest.TestCase):
    """Training arrives at an even power, data does not: the band must not take the dips of normal data for a loss."""
    MINUTE=60*3429

    def guard(self,window):
        guard=InputPowerGuard('silence');guard.use_edge_band(window)
        for e in ([1.,.97,1.03,.98,1.02] if window<20 else [1.,.9,1.05,.95,1.03])*7:guard.observe_training(e*window)
        guard.arm();self.band=guard.ENTER_RATIO,guard.EXIT_RATIO;guard.begin_data()
        return guard

    def data(self,window,symbols,seed=1):
        """The power in the equalizer's window at each symbol, spread as in paired calls at 14400 to 33600: a variance
        of .30 for a symbol of the short window, .25 at most of the long one."""
        a=(3*(.30 if window<20 else .25))**.5
        return np.convolve(1+a*(2*np.random.default_rng(seed).random(symbols+window)-1),np.ones(window),'valid')[:symbols]

    def holds(self,guard,energies):
        before=guard.events
        for e in energies:guard.hold(float(e))
        return guard.events-before

    def test_normal_data_is_not_taken_for_a_loss(self):
        for window in (12,26):
            for seed in (1,2,3):
                with self.subTest(window=window,seed=seed):
                    guard=self.guard(window)
                    self.assertEqual((self.holds(guard,self.data(window,5*self.MINUTE,seed)),guard.rereferences),(0,0))

    def test_a_window_long_enough_keeps_the_band_of_the_training(self):
        guard=self.guard(26);self.assertEqual((guard.ENTER_RATIO,guard.EXIT_RATIO),self.band)
        self.holds(guard,self.data(26,self.MINUTE))
        self.assertEqual((guard.ENTER_RATIO,guard.EXIT_RATIO),self.band)

    def test_a_loss_in_data_is_held_until_the_window_is_full_again(self):
        for window in (12,26):
            with self.subTest(window=window):
                guard=self.guard(window);self.holds(guard,self.data(window,self.MINUTE));events=guard.events
                power=2*np.random.default_rng(7).random(900);power[400:469]=0.          # 20 ms
                held=[guard.hold(float(e)) for e in np.convolve(power,np.ones(window),'valid')]
                self.assertEqual((guard.events-events,guard.rereferences,held[-1]),(1,0,False))
                start,end=held.index(True),len(held)-held[::-1].index(True)
                self.assertLess(start,400)                                  # held[400] is the first of silence only
                self.assertGreaterEqual(end,469)                            # held[469] the first without any
                self.assertLess(end,469+3*window)

    def test_a_hold_ends_with_the_loss_not_with_a_run_of_loud_data(self):
        # with the level the training asks for, one gap in four passed for a new level as well
        for seed in range(20):
            guard=self.guard(12);self.holds(guard,self.data(12,20000,seed))
            for e in [1e-6]*70:guard.hold(e)
            x=iter(self.data(12,2000,seed+100));n=0                         # full windows from here on
            while guard.hold(float(next(x))):n+=1
            self.assertLessEqual(n,12);self.assertEqual(guard.rereferences,0)

    def test_a_new_level_is_learned_afresh(self):
        guard=self.guard(12);self.holds(guard,self.data(12,self.MINUTE))
        x=.15*self.data(12,self.MINUTE,2)
        self.holds(guard,x[:3429]);self.assertEqual(guard.rereferences,1)
        self.assertEqual(self.holds(guard,x[3429:3*3429]),0)
        self.assertGreater(guard.ENTER_RATIO,.1)                            # and not open to anything short of silence

    def test_the_band_follows_a_level_that_falls_slowly(self):
        guard=self.guard(12);x=self.data(12,2*self.MINUTE)
        x*=np.interp(np.arange(len(x)),[self.MINUTE/6,self.MINUTE],[1.,.3])
        self.assertEqual((self.holds(guard,x),guard.rereferences),(0,0))
        self.assertTrue(guard.hold(.02*12))

    def test_loud_clicks_do_not_open_the_band(self):
        guard=self.guard(12);x=self.data(12,self.MINUTE)
        for at in np.random.default_rng(3).integers(0,len(x),120):x[at:at+12]+=12*500.   # two a second
        self.holds(guard,x)
        self.assertGreater(guard.ENTER_RATIO,.1)

    def test_the_band_is_as_wide_as_the_data_needs_and_starts_afresh_with_each_data_phase(self):
        guard=self.guard(12);first=guard.ENTER_RATIO,guard.EXIT_RATIO
        self.assertLess(first[0],self.band[0])
        guard=self.guard(12);self.holds(guard,12+.5*(self.data(12,self.MINUTE)-12))     # half the spread
        self.assertGreater(guard.ENTER_RATIO,first[0]+.1);self.assertLessEqual(guard.ENTER_RATIO,self.band[0])
        guard.begin_data();self.assertEqual((guard.ENTER_RATIO,guard.EXIT_RATIO),first)

    def test_a_guard_without_the_band_is_left_alone(self):
        guard=InputPowerGuard('silence')
        for _ in range(64):guard.observe_training(12.)
        guard.arm();guard.begin_data()
        self.assertEqual((self.holds(guard,self.data(12,self.MINUTE)),guard.ENTER_RATIO,guard.EXIT_RATIO),(0,1e-4,4e-4))

    def test_the_receiver_learns_from_its_data(self):
        R=Phase3Rx(3200,1800,'answer');R._span=12;R.lag=0;R.delay=0
        R.taps=np.zeros(24,complex);R.taps[12]=1;R._z=np.ones(2000,complex)
        eq=SymbolEq(R,0);eq._input_guard=guard=InputPowerGuard('silence');guard.use_edge_band(12)
        eq.window=lambda k:np.ones(24,complex)
        for _ in range(1024):eq.step(decide=lambda y:y)
        eq.begin_data_tracking(False);first=guard.ENTER_RATIO;self.assertLess(first,.5*guard.edge_floor)
        x=self.data(12,3*3429);eq.window=lambda k:np.full(24,(x[k-1024]/12)**.5+0j)
        for _ in range(3*3429):eq.step(decide=lambda y:y)
        self.assertNotEqual(guard.ENTER_RATIO,first)


if __name__=='__main__':unittest.main()
