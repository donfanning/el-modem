"""Receive-domain and known-bit tests; expected samples include independent equations."""
import os
import random
import time
import unittest
from itertools import product
from unittest.mock import patch
import numpy as np
import v34_data as vd
import v34_datarx as dr
import v34_negotiation as vn
import v34_receive as rx

COEFF=(835,259,-842,-106,775,-157)

class ReceiveTests(unittest.TestCase):
    def test_clean_nonlinear_precoded_diagnostics_compare_mapper_domain(self):
        p=vn.DirectionParameters(33600,3429,1959,shaping=True,nonlinear=True,precoder=COEFF)
        r=rx.Receiver(p,'call')
        r.qualify(.7*np.exp(.2j)*rx.projection(r.linear,500),trace=True)
        self.assertTrue(r.diagnostics['qualified'])
        self.assertEqual(r.diagnostics['mapper_symbol_errors'],0)
        self.assertEqual(r.diagnostics['first_decoded_point_deltas'],[])
        self.assertIsNone(r.diagnostics['first_divergence'])
        replay=r.detector(trace=True)
        for a,b in (r.b1_gain*rx.projection(r.linear,500)/r.b1_gain).reshape(-1,2):
            replay.feed(a,b)
        replay.flush()
        self.assertEqual(replay.decided,r.b1_detector.decided)

    def test_error_indices_include_late_bits_beyond_symbol_count(self):
        p=vn.DirectionParameters(33600,3429,1959)
        r=rx.Receiver(p,'answer');wave=r.linear.copy();wave[len(wave)//2:]*=-1
        r.qualify(wave)
        expected=[i for i,(a,b) in enumerate(zip(r.bits,r.expected)) if a!=b]
        self.assertEqual(r.diagnostics['error_bit_indices'],expected)
        self.assertTrue(any(i>=len(wave) for i in expected))

    def test_search_axes_are_independent(self):
        self.assertEqual(rx.SearchPolicy(),rx.SearchPolicy('standard',False,((0,0,0,0),),(0,)))
        rate=rx.SearchPolicy.diagnostic('rate')
        self.assertTrue(rate.rate_search)
        self.assertEqual(rate.initial_states,((0,0,0,0),))
        self.assertEqual(rate.boundary_offsets,(0,))
        reset=rx.SearchPolicy.diagnostic('reset')
        self.assertFalse(reset.rate_search)
        self.assertEqual(len(reset.initial_states),16)
        self.assertEqual(reset.boundary_offsets,(0,))
        boundary=rx.SearchPolicy.diagnostic('boundary')
        self.assertFalse(boundary.rate_search)
        self.assertEqual(boundary.initial_states,((0,0,0,0),))
        self.assertEqual(boundary.boundary_offsets,tuple(range(-8,9)))
        wide=rx.SearchPolicy.diagnostic('combined',boundary_radius=128)
        self.assertEqual(wide.boundary_offsets,tuple(range(-128,129)))
        with self.assertRaises(ValueError):rx.SearchPolicy(rate_search=True)
        with self.assertRaises(ValueError):rx.SearchPolicy.diagnostic('unknown')
        with self.assertRaises(ValueError):rx.SearchPolicy.diagnostic(boundary_radius=129)
        with self.assertRaises(ValueError):rx.SearchPolicy('standard',False,((0,0,0,0),),(1,))

    def test_projection_inverse(self):
        # Independent scalar evaluation of 9-33..35 (not production forward code).
        for energy in (2.,100.,1000.):
            for z in (0j,1+3j,-31+7j,90-60j):
                t=.3125*(z.real*z.real+z.imag*z.imag)/energy
                wave=z*(1+t/6+t*t/120)
                self.assertAlmostEqual(abs(rx.inverse_projection(wave,energy)-z),0,places=9)
        for e in (0,-1,float('nan')):
            with self.assertRaises(ValueError):rx.inverse_projection(1j,e)

    def test_quantization_ties_and_modulo(self):
        for a,b in ((.5,0),(1.5,1),(-.5,0),(-1.5,-1)):
            self.assertEqual(vd._round_half_to_smaller(a,1),b)
        self.assertEqual(vd.modulo_bit(2+0j,0j),1)
        self.assertEqual(vd.modulo_bit(2+2j,0j),0)

    def test_independent_precoder_pair(self):
        # Hand-selected points and history: p0=.75+.5j,c0=0;
        # x0=.25+.5j. Then p1=.125+.25j,c1=0,x1=-1.125+.75j.
        det=__import__('v34_viterbi').TrellisDetector(16,8,12,precoder=[.5+0j,0j,0j],x_hist=[1.5+1j,0j,0j])
        u,c,_=det._unprecode(.25+.5j)
        self.assertEqual((u,c),(1+1j,0j))
        u,c,_=det._unprecode(-1.125+.75j)
        self.assertEqual((u,c),(-1+1j,0j))

    def test_profiles_b1_and_following_frames(self):
        for baud in (2400,2743,2800,3000,3200,3429):
            rate=9600 if baud!=3429 else 33600
            for shaping,nonlinear in product((False,True),repeat=2):
                for role in ('call','answer'):
                    with self.subTest(baud=baud,shaping=shaping,nonlinear=nonlinear,role=role):
                        p=vn.DirectionParameters(rate,baud,1800,shaping=shaping,nonlinear=nonlinear,precoder=COEFF)
                        r=rx.Receiver(p,role)
                        # Own TX is used for continuity; independent modem gates qualify interoperability.
                        tx=vd.DataTx(rate,baud,shaping,precoder=vd.precoder_from_mp(COEFF),nonlinear=nonlinear)
                        b1=np.array(tx.data_frame(r.expected))
                        gain=.65*np.exp(.24j)
                        got,_=r.qualify(gain*b1)
                        self.assertTrue(r.diagnostics['qualified'],r.diagnostics)
                        self.assertLess(r.diagnostics['held_out_nmse'],1e-12)
                        rng=random.Random(25)
                        bits=[];sy=[]
                        for _ in range(3):
                            b=[rng.randrange(2) for _ in range(tx.bits_per_data_frame)]
                            bits.extend(b);sy.extend(tx.data_frame(b))
                        for a,b in np.array(sy).reshape(-1,2):r.vit.feed(a,b)
                        r.vit.flush()
                        points=[x for pair in r.vit.decided for x in pair]
                        out=[]
                        for i in range(0,len(points),8):out.extend(r.drx.decode_frame(points[i:i+8])[0])
                        self.assertEqual(out,bits)

    def test_foreign_normalization_and_noisy_b1(self):
        for seed in range(3):
            for role in ('call','answer'):
                profile=vn.DirectionParameters(33600,3429,1959,shaping=True,nonlinear=True,precoder=COEFF)
                receiver=rx.Receiver(profile,role)
                # Choose a normalization distinct from our TX's estimated power.
                energy=receiver.tx._linear_power*1.8
                gain=.71*np.exp(-.32j)
                rng=np.random.default_rng(seed)
                y=gain*(rx.projection(receiver.linear,energy)+rng.normal(0,.06,len(receiver.linear))+1j*rng.normal(0,.06,len(receiver.linear)))
                receiver.qualify(y)
                self.assertTrue(receiver.diagnostics['qualified'],receiver.diagnostics)
                self.assertLess(abs(receiver.energy/energy-1),.08)

    def test_recorded_initial_state_is_explicit(self):
        profile=vn.DirectionParameters(24000,3429,1959,shaping=True,nonlinear=True,precoder=COEFF)
        receiver=rx.Receiver(profile,'call',(0,1,0,0))
        receiver.qualify(rx.projection(receiver.linear,receiver.tx._linear_power))
        self.assertTrue(receiver.diagnostics['qualified'])
        self.assertFalse(receiver.diagnostics['standard_initialization'])

    def test_recorded_equalized_b1_fixtures(self):
        # These are recorded samples after the frozen equalizer, not generated TX.
        # Raw-audio startup/control regressions remain in test_v34_reference.
        import json
        from pathlib import Path
        cases=json.loads((Path(__file__).parent/'fixtures/v34-reference/b1_receive.json').read_text())
        for case in cases:
            with self.subTest(recording=case['recording'],role=case['role']):
                profile=vn.DirectionParameters(**case['profile'])
                receiver=rx.Receiver(profile,'answer' if case['role']=='call' else 'call',case['initial_trellis_state'])
                observed=np.array([complex(a,b) for a,b in case['observed']])
                receiver.qualify(observed)
                self.assertEqual(receiver.diagnostics['qualified'],case['expected_qualified'])
                self.assertTrue(np.isfinite(receiver.diagnostics['held_out_nmse']))

    def test_held_out_errors_are_not_hidden_by_expected_b1(self):
        p=vn.DirectionParameters(9600,3200,1800)
        r=rx.Receiver(p,'answer')
        wave=r.linear.copy();wave[len(wave)//2:]*=-1
        r.qualify(wave)
        self.assertFalse(r.diagnostics['qualified'])
        self.assertGreater(r.diagnostics['bit_errors'],0)

    def test_unsupported_profile(self):
        with self.assertRaisesRegex(ValueError,'16-state'):
            rx.Receiver(vn.DirectionParameters(9600,3200,1800,trellis=2),'answer')


class B1TimingTests(unittest.TestCase):
    def fixture(self, offset, role='answer', nonlinear=False, L=60, sent=None):
        from types import SimpleNamespace as NS
        from v34_rx import SymbolEq
        profile=vn.DirectionParameters(28800,3429,1959,nonlinear=nonlinear)
        receiver=rx.Receiver(profile,role)
        x=receiver.linear if sent is None else sent
        if nonlinear:
            x=rx.projection(x,500.)
        # Independently synthesize a Nyquist waveform with a known clock
        # displacement, carrier and a baseband trimmed to a nonzero origin.
        spl=7/3
        n=len(x)
        centers=100+np.arange(n)*spl
        phase,freq=.3,.001
        z=np.sinc((np.arange(520)[:,None]-centers-offset)/spl)@(x*np.exp(1j*(phase+freq*np.arange(n))))
        h=np.zeros(L,complex)
        h[L//2]=1
        R=NS(_span=L//2,taps=h,spl=spl,fc=1959.,baud=24000/7,_z=z,
             _bb_origin=500,lag=600.,LEAD=0,delay=0)
        eq=SymbolEq(R,0)
        eq.phase,eq.freq=phase,freq
        engine=NS(negotiated=NS(rx=profile),_rx_b1=0,_p4_x0=0,rx_qualification={},
                  failed_reason=None,_ev=lambda m:None,_local_mp={'mask':0})
        return engine,eq,receiver,centers+500

    def test_wide_b1_corrects_once_at_the_first_data_symbol(self):
        for role,offset,budget in [('answer',.12,0),('call',-.10,19)]:
            with self.subTest(role=role):
                engine,eq,r,_=self.fixture(offset,role)
                for _ in range(25):
                    if rx.initialize(engine,eq,role,3429,capture_budget=budget,staged=bool(budget)):
                        break
                self.assertTrue(engine.rx_qualification.get('qualified'),engine.failed_reason)
                self.assertEqual(engine.rx_qualification['bit_errors'],0)
                self.assertAlmostEqual(eq.dt,offset,delta=.01)
                self.assertEqual(eq.dt,engine.rx_qualification['b1_timing_delta_samples'])
                self.assertEqual(eq.k,len(r.linear))
                self.assertAlmostEqual(eq.phase,.3+eq.k*.001)

    def test_shorter_equalizers_are_timed_as_well(self):
        # 48 taps can hide a wrong timing in the half they are fitted to, and only there (Level 29 2026-12-24)
        for L in (24,48,52):
            for role,offset in (('answer',.12),('call',-.10)):
                with self.subTest(L=L,role=role):
                    engine,eq,r,_=self.fixture(offset,role,L=L)
                    self.assertTrue(rx.initialize(engine,eq,role,3429,capture_budget=0,staged=False),engine.failed_reason)
                    self.assertAlmostEqual(engine.rx_qualification['b1_timing_delta_samples'],offset,delta=.01)
                    self.assertEqual(eq.dt,engine.rx_qualification['b1_timing_delta_samples'])
                    self.assertLess(engine.rx_qualification['held_out_nmse'],1e-4)

    def after_exchange(self, hit=(), noise=0., connected=True, first=0, seed=3, step=None, **kw):
        """B1 of a 11.6 exchange, received on an equalizer already in use; ``hit``: symbols a click lands on; ``step``:
        (symbol, baseband samples) from which on everything arrives later."""
        engine,eq,r,_=self.fixture(0.,**kw)
        engine._connected_rate_b1,engine._rx_b1=connected,first
        size=np.sqrt(np.mean(abs(r.linear)**2));spl=7/3
        for k in hit:
            eq.R._z[round(100+k*spl)]+=(-1)**k*1.5j*size
        if step is not None:
            at,n=round(100+step[0]*spl),round(step[1])
            z=eq.R._z
            eq.R._z=np.r_[z[:at],np.zeros(n),z[at:-n]] if n>0 else np.r_[z[:at],z[at-n:],np.zeros(-n)]
        rng=np.random.default_rng(seed)
        eq.R._z=eq.R._z+np.sqrt(noise/2)*(rng.standard_normal(len(eq.R._z))+1j*rng.standard_normal(len(eq.R._z)))
        done=rx.initialize(engine,eq,'answer',3429,capture_budget=0,staged=False)
        return done,engine,eq,r

    def test_a_click_on_b1_does_not_cost_the_receiver_of_an_exchange(self):
        for nonlinear in (False,True):
            done,clean,eq0,r=self.after_exchange(nonlinear=nonlinear)
            self.assertTrue(done and clean.rx_qualification['qualified'])
            self.assertNotIn('started_with_errors',clean.rx_qualification)
            for hit in (range(20,24),range(80,85),range(105,110)):
                with self.subTest(nonlinear=nonlinear,hit=hit):
                    done,engine,eq,_=self.after_exchange(hit,nonlinear=nonlinear)
                    q=engine.rx_qualification
                    self.assertTrue(done,engine.failed_reason)
                    self.assertGreater(q['bit_errors'],0)
                    self.assertFalse(q['qualified'] or q['standard_qualification'])      # told as it was read
                    self.assertTrue(q['started_with_errors'])
                    self.assertIsNone(engine.failed_reason)
                    self.assertFalse(getattr(engine,'b1_failed',False))
                    self.assertGreaterEqual(q['symbols_hit'],2)
                    self.assertLess(q['held_out_nmse'],1e-4)                             # the line, without the click
                    for name in ('m4','frame_pos'):
                        self.assertEqual(getattr(engine._rx_state['drx'],name),getattr(clean._rx_state['drx'],name))
                    self.assertEqual(engine._rx_state['drx'].conv.d,clean._rx_state['drx'].conv.d)
                    np.testing.assert_allclose(engine._rx_state['drx'].x_hist,clean._rx_state['drx'].x_hist)
                    self.assertEqual(engine._rx_state['hist'],clean._rx_state['hist'])
                    got,want=engine._rx_state['receiver'],clean._rx_state['receiver']
                    np.testing.assert_allclose(got.slicer_hist,want.slicer_hist)
                    np.testing.assert_array_equal(got.vit.metric,want.vit.metric)
                    np.testing.assert_allclose(got.vit.x_hist,want.vit.x_hist)
                    self.assertAlmostEqual(got.vit.energy/want.vit.energy,1,delta=.05)
                    self.assertEqual((got.vit.m4,engine._rx_state['vit']),(want.vit.m4,got.vit))
                    self.assertEqual((eq.k,eq.dt,eq.phase),(eq0.k,eq0.dt,eq0.phase))
                    self.assertLess(np.linalg.norm(eq.h-eq0.h),.01*np.linalg.norm(eq0.h))

    def test_a_delay_step_inside_b1_is_not_a_click(self):
        # From the step on every symbol is wrong, and so is all that follows; most of B1 can still read perfectly.
        # What hits the last symbols only cannot be told from it.
        for case in (dict(step=(75,16)),dict(step=(100,16)),dict(step=(108,-2)),dict(hit=range(117,120))):
            with self.subTest(**case):
                done,engine,_,_=self.after_exchange(**case)
                q=engine.rx_qualification
                self.assertGreater(q['bit_errors'],0)
                self.assertFalse(done or 'started_with_errors' in q)
                self.assertTrue(engine.b1_failed)
                self.assertEqual(engine.failed_reason,'B1 receive qualification failed')

    def test_too_much_noise_for_the_rate_starts_and_a_lost_place_does_not(self):
        done,engine,_,_=self.after_exchange(noise=.65,seed=1)                    # wrong decisions, but data mode can tell
        self.assertGreater(engine.rx_qualification['bit_errors'],0)
        self.assertTrue(done and engine.rx_qualification['started_with_errors'])
        for case in (dict(noise=2.),dict(first=1)):                       # noise fills the cells; not where B1 is
            with self.subTest(**case):
                done,engine,_,_=self.after_exchange(**case)
                self.assertFalse(done)
                self.assertTrue(engine.b1_failed)
                self.assertEqual(engine.failed_reason,'B1 receive qualification failed')

    def test_after_a_training_b1_still_has_to_be_right(self):
        done,engine,_,_=self.after_exchange(range(80,85),connected=False)
        self.assertFalse(done)
        self.assertTrue(engine.b1_failed)

    def garbled(self, role, wrong, state=(0,0,0,0), seed=7):
        """(symbols, bits, transmitter) of a B1 whose bits in the slice ``wrong`` are others; the scrambler starts from
        zero again where they end, as the real ones do (Basement, Magnum, Heights: 2026-12-26)."""
        tx=vd.DataTx(28800,3429);tx.conv.d=list(state)
        ones=rx.Receiver(vn.DirectionParameters(28800,3429,1959),role).expected
        bits=list(ones);gen=random.Random(seed)
        bits[wrong]=[gen.getrandbits(1) for _ in bits[wrong]]
        bits[wrong.stop:]=ones[:len(ones)-wrong.stop]
        return np.asarray(tx.data_frame(bits)),bits,tx

    def test_a_b1_garbled_at_its_start_is_as_good_as_a_standard_one(self):
        for role in ('answer','call'):
            for name,wrong,state in (('a frame of filler',slice(0,68),(0,0,0,0)),('a bad buffer',slice(65,256),(0,0,0,0)),
                                     ('another encoder state',slice(0,0),(1,0,1,1)),('all right',slice(0,0),(0,0,0,0))):
                for offset,staged in ((0.,False),(.09,True),(-.13,True)):
                    with self.subTest(role=role,what=name,offset=offset):
                        x,bits,tx=self.garbled(role,wrong,state)
                        engine,eq,r,_=self.fixture(offset,role,L=48,sent=x)
                        said=[];engine._ev=said.append
                        steps=next((k for k in range(40) if rx.initialize(engine,eq,role,3429,capture_budget=0,staged=staged)),None)
                        q=engine.rx_qualification
                        self.assertIsNotNone(steps,engine.failed_reason)
                        self.assertFalse(getattr(engine,'b1_failed',False))
                        if name=='all right':
                            self.assertTrue(q['qualified'] and 'started_from' not in q)
                            continue
                        self.assertFalse(q['qualified'] or q['standard_qualification'])            # told as it was read
                        self.assertEqual((q['started_with_errors'],q['started_from']),(True,'decisions'))
                        # the trellis finds an unknown state within some symbols, decided wrongly until then
                        self.assertLessEqual(q['right_from_bit'],wrong.stop+23+(128 if any(state) else 68))
                        self.assertLess(q['held_out_nmse'],1e-3 if any(state) else 1e-4)
                        self.assertIn('not the standard one',said[-1])
                        # and what follows is received: everything stands where the far end's transmitter does
                        state_=engine._rx_state;drx=state_['drx']
                        self.assertEqual(state_['hist'],bits[-23:])
                        self.assertEqual((drx.conv.d,drx.frame_pos,drx.m4,eq.k),(tx.conv.d,15,60,120))
                        more=[random.Random(k).getrandbits(1) for k in range(len(bits))]
                        y=np.asarray(tx.data_frame(more))
                        vit=state_['vit'];vit.feed_many(y.reshape(-1,2));vit.flush()
                        got=[];points=[u for pair in vit.decided for u in pair]
                        for i in range(0,len(points),8):
                            got.extend(drx.decode_frame(points[i:i+8])[0])
                        self.assertEqual(got,more)

    def test_the_time_of_the_start_from_decisions_is_counted(self):
        with patch.dict(os.environ,V34_EQ_STEP_PROFILE='1'):
            for sent in (self.garbled('answer',slice(0,68))[0],self.garbled('answer',slice(300,560))[0]):       # taken, refused
                engine,eq,_,_=self.fixture(.05,L=48,sent=sent)
                began=time.thread_time_ns()
                rx.initialize(engine,eq,'answer',3429,capture_budget=0,staged=False)
                took=time.thread_time_ns()-began
                spent=engine.rx_qualification['initialization_timing_cpu_ns']
                self.assertGreater(spent['decision_search_ns'],spent['qualification_ns'])
                self.assertGreater(spent['total_ns'],.75*took)

    def test_the_work_between_two_stages_is_not_counted(self):
        def burn(ns):
            until=time.thread_time_ns()+ns
            while time.thread_time_ns()<until: pass
        with patch.dict(os.environ,V34_EQ_STEP_PROFILE='1'):
            for between in (0,20_000_000):
                engine,eq,_,_=self.fixture(.05,L=48,sent=self.garbled('answer',slice(0,68))[0])
                spent=0
                for _ in range(40):
                    began=time.thread_time_ns()
                    done=rx.initialize(engine,eq,'answer',3429,capture_budget=0,staged=True)
                    spent+=time.thread_time_ns()-began
                    if done: break
                    burn(between)
                self.assertTrue(done)
                self.assertLess(engine.rx_qualification['initialization_timing_cpu_ns']['total_ns'],spent)

    def test_a_b1_wrong_in_its_second_half_or_a_tone_is_none(self):
        x,_,_=self.garbled('answer',slice(300,560))
        tone=np.full(120,1+1j)*np.sqrt(np.mean(abs(x)**2)/2)
        late=rx.Receiver(vn.DirectionParameters(28800,3429,1959),'answer').linear.copy()
        late[90:92]*=-1
        for name,sent in (('second half',x),('tone',tone),('late errors',late)):
            with self.subTest(what=name):
                engine,eq,_,_=self.fixture(.05,L=48,sent=sent)
                self.assertFalse(rx.initialize(engine,eq,'answer',3429,capture_budget=0,staged=False))
                self.assertTrue(engine.b1_failed)
                self.assertNotIn('started_with_errors',engine.rx_qualification)

    def test_wide_timing_does_not_rescue_a_wrong_symbol_boundary(self):
        engine,eq,_,_=self.fixture(.12)
        engine._rx_b1=1
        self.assertFalse(rx.initialize(engine,eq,'answer',3429,capture_budget=0,staged=False))
        self.assertTrue(engine.b1_failed)
        self.assertFalse(engine.rx_qualification['qualified'])

    def test_delay_fit_ignores_validation_and_rejects_large_or_unavailable_shifts(self):
        for offset in (.12,.45):
            _,eq,r,c=self.fixture(offset,nonlinear=True)
            W=np.array([eq.window(k)*np.exp(-1j*(eq.phase+k*eq.freq)) for k in range(len(c))])
            def fit():
                return rx._align_b1(eq,W,c,eq.phase,eq.freq,eq.h,r)[1]
            d=fit()
            if offset==.45:
                self.assertEqual(d,0.)
                continue
            self.assertAlmostEqual(d,offset,delta=.015)
            W[len(c)//2:]*=-1
            self.assertEqual(fit(),d)
            eq.R._bb_origin+=100
            self.assertEqual(fit(),0.)

if __name__=='__main__':unittest.main()
