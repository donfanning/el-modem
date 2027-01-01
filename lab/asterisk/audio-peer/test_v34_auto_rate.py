"""Policy decisions without channel labels; commands are physically tested elsewhere."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
import unittest.mock

from v34_auto_rate import AutomaticRate, RatePolicyConfig
from v34_negotiation import offer, resolve
from v34_rate_select import units_supported_by_b1
import numpy as np


class Owner:
    def __init__(self, role='call', tx=33600, rx=33600, baud=24000/7):
        original=offer(33600);active=offer(33600);peer=offer(33600)
        active['max_c2a'],active['max_a2c']=((tx//2400,rx//2400) if role=='call' else (rx//2400,tx//2400))
        p=resolve(active,peer,role,baud,baud)
        self.monitor=NS(windows=deque(maxlen=32),profile=dict(baud=baud,nonlinear=False,precoded=False),
                        invalid_batches=0,discarded_symbols=0)
        self.rx=NS(_rx_state={'quality':self.monitor},_local_mp=original,negotiated=p,
                   _connected_rate=NS(exchange=None),_p4rcv=NS(eq=NS(_input_guard=NS(holding=False))))
        setattr(self.rx,'mp_ans' if role=='call' else 'mp_call',peer)
        self.eng=NS(bit_rate=p.tx.rate,rx_bit_rate=p.rx.rate,connected=True,_retraining=False,
                    _v42=NS(stats=dict(hdlc_good=0,hdlc_bad=0)))
        self.pending=None;self.calls=[];self.done=None;self.accept=True

    def engine(self):return self.eng
    def core(self,engine):return self.rx
    def request(self,parameter,**kwargs):
        self.calls.append((parameter,kwargs))
        if self.accept:self.pending=(None,dict(origin='automatic'))
        return self.accept
    def poll(self):
        if self.done is None:return None
        result=self.done;self.done=None;self.pending=None
        return result
    def finish(self,tx,rx,status='rate-exchanged'):
        self.eng.bit_rate,self.eng.rx_bit_rate=tx,rx
        self.rx.negotiated=NS(asymmetric=self.rx.negotiated.asymmetric,
            tx=NS(rate=tx,baud=self.monitor.profile['baud'],shaping=False),
            rx=NS(rate=rx,baud=self.monitor.profile['baud'],shaping=False))
        self.monitor=NS(windows=deque(maxlen=32),profile=dict(self.monitor.profile),
                        invalid_batches=0,discarded_symbols=0)
        self.rx._rx_state={'quality':self.monitor}
        self.done=dict(status=status,tx_rate=tx,rx_rate=rx)


class AutomaticRateTests(unittest.TestCase):
    def test_symmetric_peer_requires_both_rates_to_rise_together(self):
        owner,policy=self.setup_policy(tx=31200,rx=31200)
        owner.rx.negotiated=replace(owner.rx.negotiated,asymmetric=False)
        for _ in range(8):self.observe(owner,policy,.1)
        self.assertEqual(owner.calls[-1],(5,dict(origin='automatic',rates=(33600,33600))))

    def test_upward_trial_respects_latest_peer_receive_direction(self):
        for role, attr, key in [('call','mp_ans','max_a2c'), ('answer','mp_call','max_c2a')]:
            with self.subTest(role=role):
                owner,policy=self.setup_policy(role=role,tx=24000,rx=31200)
                peer=getattr(owner.rx,attr)
                peer[key]=13
                for _ in range(12): self.observe(owner,policy,.1)
                self.assertEqual(owner.calls,[])
                setattr(owner.rx,attr,dict(peer,**{key:14}))
                self.observe(owner,policy,.1)
                self.assertEqual(owner.calls,[(5,dict(origin='automatic',rates=(24000,33600)))])

    def test_upward_trial_filters_peer_mask_and_symmetric_tx_limit(self):
        owner,policy=self.setup_policy(tx=28800,rx=28800)
        peer=owner.rx.mp_ans
        peer['mask'] &= ~(1<<12)  # no 31200
        peer['max_c2a']=12
        self.assertEqual(policy._next_rx(owner.rx,1),33600)
        owner.rx.negotiated=replace(owner.rx.negotiated,asymmetric=False)
        self.assertIsNone(policy._next_rx(owner.rx,1))
        peer['max_c2a']=13
        self.assertIsNone(policy._next_rx(owner.rx,1))
        peer['max_c2a']=14
        self.assertEqual(policy._next_rx(owner.rx,1),33600)

    def test_the_ladder_below_a_rate_above_the_training_cap(self):
        # the TRN capped our offer at 26400, the far end raised us to 33600 and we transmit at 24000: a line that drops
        # to 28800 takes a step there, not a full retrain
        for role,key in (('call','max_a2c'),('answer','max_c2a')):
            with self.subTest(role=role):
                owner,policy=self.setup_policy(role=role,tx=24000)
                owner.rx._local_mp[key]=11
                owner.rx._data_rate_initial,owner.rx.data_rate=33600,24000
                self.assertEqual(policy._next_rx(owner.rx,-1),31200)
                for i in range(1,5):
                    owner.monitor.windows.append(dict(end_interval=i,symbols=.25*owner.monitor.profile['baud'],
                        path_cost_per_symbol=0.,decision_nmse=.9*nmse_for(28800),decision_ceiling=1.))
                    policy.tick(active=True,now=.25*i)
                self.assertEqual(owner.calls,[(4,dict(origin='automatic',rates=(24000,28800)))])

    def test_a_rate_whose_b1_had_errors_is_not_waited_for(self):
        # B1 says that this rate may be too much: no pause before going back, one after an ordinary exchange
        for errors,calls in ((True,2),(False,1)):
            with self.subTest(errors=errors):
                owner,policy=self.setup_policy(tx=33600,rx=31200)
                policy.config=replace(policy.config,cooldown_seconds=5.,trial_timeout_seconds=30.)
                for _ in range(8):self.observe(owner,policy,.1)
                self.assertEqual(owner.calls,[(5,dict(origin='automatic',rates=(33600,33600)))])
                owner.finish(33600,33600)
                owner.done['qualification']=dict(started_with_errors=True) if errors else dict(qualified=True)
                for _ in range(8):self.observe(owner,policy,.6)
                self.assertEqual(len(owner.calls),calls)
                if errors:self.assertEqual(owner.calls[-1],(4,dict(origin='automatic',rates=(33600,31200))))

    def setup_policy(self,**kw):
        owner=Owner(**kw)
        cfg=RatePolicyConfig(bad_seconds=.5,up_seconds=2.,trial_seconds=1.,cooldown_seconds=.2,
                             up_backoff_seconds=5.)
        policy=AutomaticRate(owner,cfg)
        self.now=0.;self.interval=0
        policy.tick(active=True,loaded=True,now=0.)
        return owner,policy

    def observe(self,owner,policy,cost,seconds=.25,**kw):
        self.now+=seconds;self.interval+=1
        owner.monitor.windows.append(dict(end_interval=self.interval,
            symbols=seconds*owner.monitor.profile['baud'],path_cost_per_symbol=cost))
        return policy.tick(active=kw.pop('active',True),loaded=kw.pop('loaded',True),now=self.now,**kw)

    def test_persistent_loss_lowers_rx_only_in_either_asymmetric_role(self):
        for role in ('call','answer'):
            owner,policy=self.setup_policy(role=role,tx=24000)
            self.observe(owner,policy,.5)
            self.assertFalse(owner.calls)
            self.observe(owner,policy,.5)
            self.assertEqual(owner.calls,[(4,dict(origin='automatic',rates=(24000,31200)))])

    def test_transient_or_idle_clean_does_not_oscillate(self):
        owner,policy=self.setup_policy(rx=31200)
        self.observe(owner,policy,.5)
        self.observe(owner,policy,.1)
        for _ in range(20):self.observe(owner,policy,.1,loaded=False)
        self.assertFalse(owner.calls)
        for _ in range(8):self.observe(owner,policy,.1)
        self.assertEqual(owner.calls[-1][0],5)

    def test_bad_upward_trial_restores_exact_last_good_pair_and_backs_off(self):
        owner,policy=self.setup_policy(tx=24000,rx=31200)
        for _ in range(8):self.observe(owner,policy,.1)
        self.assertEqual(policy.trial_from,(24000,31200))
        owner.finish(24000,33600)
        policy.tick(active=True,loaded=True,now=self.now)
        policy.tick(active=True,loaded=True,now=self.now)
        for _ in range(3):self.observe(owner,policy,.5)
        self.assertEqual(owner.calls[-1],(4,dict(origin='automatic',rates=(24000,31200))))
        self.assertIsNone(policy.trial_from)
        self.assertGreater(policy.next_up,self.now)

    def test_peer_declines_up_no_repeat_until_backoff(self):
        owner,policy=self.setup_policy(rx=31200)
        for _ in range(8):self.observe(owner,policy,.1)
        owner.finish(33600,31200)
        policy.tick(active=True,loaded=True,now=self.now)
        policy.tick(active=True,loaded=True,now=self.now)
        for _ in range(12):self.observe(owner,policy,.1)
        self.assertEqual(len(owner.calls),1)
        self.assertIsNone(policy.trial_from)

    def test_a_transmit_offer_held_down_is_raised_again_by_itself_and_each_time_later(self):
        for role in ('call','answer'):                                                  # v34_rate_live.transmit_offer_after
            with self.subTest(role=role):
                owner,policy=self.setup_policy(role=role,tx=31200)
                owner.eng._tx_offer_limit=13
                while not owner.calls and self.now<20:self.observe(owner,policy,.1)
                self.assertEqual(owner.calls,[(5,dict(origin='automatic',rates=(33600,33600)))])
                self.assertGreaterEqual(self.now,5.)
                first=self.now
                owner.finish(31200,33600);owner.eng._tx_offer_limit=None                # the full offer ends the limit
                self.observe(owner,policy,.1)
                owner.eng._tx_offer_limit=13                                            # and its next late retrain sets it again
                while len(owner.calls)<2 and self.now<40:self.observe(owner,policy,.1)
                self.assertEqual(len(owner.calls),2)
                self.assertGreaterEqual(self.now-first,9.)
                owner.finish(33600,33600);owner.eng._tx_offer_limit=None
                for _ in range(200):self.observe(owner,policy,.1)
                self.assertEqual(len(owner.calls),2)

    def test_unloaded_upward_trial_expires_to_prior_rates(self):
        owner,policy=self.setup_policy(rx=31200)
        for _ in range(8):self.observe(owner,policy,.1)
        owner.finish(33600,33600)
        policy.tick(active=True,loaded=True,now=self.now)
        policy.tick(active=True,loaded=True,now=self.now)
        policy.tick(active=True,loaded=False,now=self.now+31.)
        self.assertEqual(owner.calls[-1],(4,dict(origin='automatic',rates=(33600,31200))))
        self.assertIsNone(policy.trial_from)

    def test_stable_upward_trial_becomes_last_good(self):
        owner,policy=self.setup_policy(rx=31200)
        for _ in range(8):self.observe(owner,policy,.1)
        owner.finish(33600,33600)
        policy.tick(active=True,loaded=True,now=self.now)
        policy.tick(active=True,loaded=True,now=self.now)
        for _ in range(6):self.observe(owner,policy,.1)
        self.assertEqual(policy.last_good,(33600,33600))
        self.assertIsNone(policy.trial_from)
        self.assertEqual(len(owner.calls),1)

    def test_holds_transport_and_host_mode_break_persistence(self):
        for obstruction in ('hold','transport','host','discard'):
            owner,policy=self.setup_policy()
            self.observe(owner,policy,.5)
            if obstruction=='hold':owner.rx._p4rcv.eq._input_guard.holding=True
            if obstruction=='discard':owner.monitor.discarded_symbols+=2
            self.observe(owner,policy,.5,active=obstruction!='host',transport_ok=obstruction!='transport')
            owner.rx._p4rcv.eq._input_guard.holding=False
            if obstruction=='discard':
                self.assertEqual(len(owner.calls),0)
            else:
                self.observe(owner,policy,.5)
                self.assertFalse(owner.calls,obstruction)

    def test_retrain_only_and_disabled_modes(self):
        owner,policy=self.setup_policy()
        for _ in range(5):self.observe(owner,policy,.5,mode=0)
        self.assertFalse(owner.calls)
        for _ in range(2):self.observe(owner,policy,.5,mode=1)
        self.assertEqual(owner.calls[-1][0],1)

    def test_crc_backstop_counts_control_frames_without_timer_inference(self):
        owner,policy=self.setup_policy()
        for _ in range(2):
            owner.eng._v42.stats['hdlc_good']+=3;owner.eng._v42.stats['hdlc_bad']+=1
            self.observe(owner,policy,.1)
        self.assertEqual(owner.calls[-1][0],4)

    def test_original_mask_and_baud_limit_constrain_upward_ladder(self):
        owner,policy=self.setup_policy(rx=31200)
        owner.rx._local_mp['mask'] &= ~(1 << 13)
        self.assertIsNone(policy._next_rx(owner.rx,1))
        self.assertEqual(policy._next_rx(owner.rx,-1),28800)

    def test_host_transaction_is_never_consumed_and_overrides_up_trial(self):
        owner,policy=self.setup_policy(rx=31200)
        policy.trial_from=(33600,31200)
        owner.pending=(None,dict(origin='host'));owner.done={'sentinel':True}
        policy.tick(active=True,loaded=True,now=0.)
        self.assertEqual(owner.done,{'sentinel':True})
        self.assertIsNone(policy.trial_from)

    def test_refusal_and_request_history_are_bounded(self):
        owner,policy=self.setup_policy();owner.accept=False
        for i in range(50):policy._request(float(i),4,'test',(33600,31200))
        self.assertEqual(len(owner.calls),8)
        self.assertLessEqual(len(policy.history),32)
        self.assertEqual(len(policy.requests),8)


class StepUpDuringV42SetupTests(unittest.TestCase):
    def test_no_step_up_while_v42_is_being_set_up(self):
        from types import SimpleNamespace
        policy = SimpleNamespace(up_supports=None, _retrain_left=lambda engine: True)
        for mode, expected in (('detect', False), ('lapm', True), ('failed', True), ('off', True)):
            self.assertEqual(AutomaticRate._may_step_up(policy, SimpleNamespace(v42_mode=mode, rx_bit_rate=28800)), expected)


class NothingNewTests(unittest.TestCase):
    """Most looks stop early, as nothing has changed since the last one. That must not change a single decision."""

    class Whole(AutomaticRate):
        def _nothing_new(self,*_):return False

    def pair(self):
        out=[]
        for kind in (AutomaticRate,self.Whole):
            owner=Owner(tx=28800,rx=28800)
            owner.rx.rtd_samples=800
            owner.eng._ladder=NS(retrain_left=True,record=lambda *a,**k:None)
            owner.eng.v42_verify_connection=lambda *a:None
            owner.monitor.restores=0
            policy=kind(owner,RatePolicyConfig(bad_seconds=.5,up_seconds=2.,trial_seconds=1.,cooldown_seconds=.5,
                                               up_backoff_seconds=5.))
            policy.short=0;known=policy._nothing_new
            def counted(*a,known=known,policy=policy):
                policy.short+=(yes:=known(*a));return yes
            policy._nothing_new=counted
            out.append((owner,policy))
        return out

    def state(self,owner,policy):
        """Everything the policy knows."""
        known={k:v for k,v in vars(policy).items()
               if k not in ('control','net','_settled','_held','_nothing_new','short','epoch','_broken')}
        return dict(known,broken=policy._broken is owner.monitor,net=dict(vars(policy.net)),calls=list(owner.calls),
                    measure=[(type(m).__name__,sorted(getattr(m,'__dict__',{}).items())) for m in (getattr(owner.rx,'_data_measure',None),)],
                    pending=owner.pending)

    def play(self,seed,ticks=3000):
        import random
        draw=random.Random(seed);pairs=self.pair();now=0.;line=26.;until=dict(guard=0,transport=0,active=0,retrain=0,exchange=0,spent=0,mode=0)
        end=0;symbols=0.;mode=0;finish_at=None
        def each(change):
            for owner,_ in pairs:change(owner)
        for n in range(ticks):
            now+=.02;what=draw.random();symbols+=.02
            if what<.003:line=draw.choice((14.,20.,26.,30.,34.,34.,38.))
            elif what<.006:until[draw.choice(('guard','transport','active','retrain','exchange'))]=n+draw.randrange(1,12)
            elif what<.007:each(lambda o:setattr(o.monitor,'discarded_symbols',o.monitor.discarded_symbols+64))
            elif what<.008:each(lambda o:setattr(o.monitor,'restores',o.monitor.restores+1))
            elif what<.009:mode=draw.choice((0,1));until['mode']=n+100
            elif what<.010:until['spent']=n+100
            elif what<.011:each(lambda o:setattr(o.eng,'_v42',NS(stats=dict(hdlc_good=0,hdlc_bad=0),_srtt=2880.,rate=28800)))
            elif what<.012:each(lambda o:setattr(o,'pending',o.pending or (None,dict(origin='host'))))
            elif what<.016:each(lambda o:o.pending and o.pending[-1]['origin']=='host' and setattr(o,'pending',None))
            if draw.random()<.3:each(lambda o:o.eng._v42.stats.update(hdlc_good=o.eng._v42.stats['hdlc_good']+1))
            if line<26. and draw.random()<.1:each(lambda o:o.eng._v42.stats.update(hdlc_bad=o.eng._v42.stats['hdlc_bad']+1))
            if .016<what<.018:each(lambda o:setattr(o.rx._p4rcv.eq,'_input_guard',NS(holding=False)))
            each(lambda o:setattr(o.rx._p4rcv.eq._input_guard,'holding',n<until['guard']))
            each(lambda o:setattr(o.eng,'_retraining',n<until['retrain']))
            each(lambda o:setattr(o.eng._ladder,'retrain_left',n>=until['spent']))
            each(lambda o:setattr(o.rx._connected_rate,'exchange',1 if n<until['exchange'] else None))
            if symbols>=.16:
                end+=1;row=dict(end_interval=end,symbols=symbols*24000/7,path_cost_per_symbol=.1,
                                decision_nmse=10**(-(line+draw.uniform(-1,1))/10),decision_ceiling=.05)
                symbols=0.;each(lambda o:o.monitor.windows.append(dict(row)))
            owner=pairs[0][0]
            if owner.pending and owner.pending[-1]['origin']=='automatic':
                finish_at=finish_at or n+draw.randrange(20,60)
                if n>=finish_at:
                    finish_at=None;asked=owner.calls[-1][1].get('rates') or (28800,28800)
                    each(lambda o:o.finish(*asked,status=draw_status))
                    each(lambda o:setattr(o.monitor,'restores',0))
            draw_status=draw.choice(('rate-exchanged','rate-exchanged','failed'))
            for o,p in pairs:
                p.tick(active=n>=until['active'],mode=mode if n<until['mode'] else 2,loaded=n%200<100,transport_ok=n>=until['transport'],now=now)
            self.assertEqual(self.state(*pairs[0]),self.state(*pairs[1]),f'seed {seed}, look {n}')
        self.assertEqual(pairs[1][1].short,0)
        return pairs[0][1].short/ticks,len(pairs[0][0].calls)

    def test_the_same_decisions_with_and_without(self):
        played=[self.play(seed) for seed in range(12)]
        self.assertGreater(sum(calls for _,calls in played),30,'rate changes were asked for')
        self.assertGreater(sum(short for short,_ in played)/len(played),.25,'and many looks were short')

    def test_an_engine_without_a_rate_to_look_after(self):
        engine=NS();core=[None]
        control=NS(engine=lambda:engine,core=lambda eng:core[0],pending=None)
        policy=AutomaticRate(control)
        with unittest.mock.patch.object(policy.net,'pause',wraps=policy.net.pause) as whole:
            for n in range(5):policy.tick(active=True,now=.02*n)
            self.assertEqual((whole.call_count,policy.reason),(1,'suspended'))
            engine=NS()                                        # automode has gone on to another
            policy.tick(active=True,now=.2)
            self.assertEqual(whole.call_count,2)


if __name__=='__main__':unittest.main()


def nmse_for(rate, baud=24000/7):
    """The largest decision NMSE that units_supported_by_b1 maps to exactly ``rate``."""
    lo, hi = 1e-7, 1.0
    for _ in range(80):
        mid = (lo * hi) ** .5
        if units_supported_by_b1(mid, baud) * 2400 >= rate: lo = mid
        else: hi = mid
    return lo


class MeasuredLadderTests(unittest.TestCase):
    """Rung 3 reads the line from the data-mode decision NMSE through B1's calibration (plan step 4)."""

    def setup(self, **kw):
        owner = Owner(**kw)
        cfg = RatePolicyConfig(bad_seconds=.5, up_seconds=2., trial_seconds=1., cooldown_seconds=.2,
                               up_backoff_seconds=5.)
        policy = AutomaticRate(owner, cfg)
        self.now, self.interval = 0., 0
        policy.tick(active=True, loaded=True, now=0.)
        return owner, policy

    def window(self, owner, policy, nmse, ceiling=1.0, seconds=.25):
        self.now += seconds; self.interval += 1
        owner.monitor.windows.append(dict(end_interval=self.interval, symbols=seconds * owner.monitor.profile['baud'],
                                          path_cost_per_symbol=0.0, decision_nmse=nmse, decision_ceiling=ceiling))
        return policy.tick(active=True, loaded=True, now=self.now)

    def test_a_measurable_drop_asks_once_for_the_rate_the_line_supports(self):
        # 33600 -> a line that carries 26400: one request for 26400, not 31200 then 28800 then ...
        owner, policy = self.setup()
        for _ in range(3): self.window(owner, policy, .9 * nmse_for(26400))
        self.assertEqual(owner.calls, [(4, dict(origin='automatic', rates=(33600, 26400)))])

    def test_a_drop_past_the_decision_ceiling_retrains(self):
        # 24-28 dB simulated at 33600: the decision NMSE sat at ~0.001 = its ceiling while B1 later read 0.002-0.004.
        # No target can be trusted; ask for the retrain that measures the line on TRN.
        owner, policy = self.setup()
        for _ in range(3): self.window(owner, policy, 0.001, ceiling=0.0011)
        self.assertEqual([c[0] for c in owner.calls], [1])

    def test_every_window_and_the_request_leave_evidence_and_unmeasurable_is_unknown(self):
        # Party Bowl Telnyx 2026-12-12: an "unmeasurable" retrain with no retained windows to explain it.
        owner, policy = self.setup()
        events = []
        owner.rx._v34_event_sink = events.append
        self.window(owner, policy, .5 * nmse_for(33600))
        for _ in range(3): self.window(owner, policy, 0.001, ceiling=0.0011)
        windows = [e['details'] for e in events if e['event'] == 'auto-rate-window']
        self.assertEqual(len(windows), 3)                # the request (after bad_seconds) ends the reading
        first, past = windows[0], windows[1]
        self.assertTrue(first['measurable'])
        self.assertGreaterEqual(first['supported_rate'], 33600)
        self.assertIsNone(first['raw_estimate_rate'])
        self.assertFalse(past['measurable'])
        self.assertIsNone(past['supported_rate'])                # unknown, not a measured zero
        self.assertIsNone(past['unfolded_nmse'])
        self.assertEqual(past['decision_nmse'], 0.001)
        self.assertEqual(past['decision_ceiling'], 0.0011)
        self.assertTrue(past['poor'])
        for key in ('now', 'mode', 'loaded', 'tx_rate', 'rx_rate', 'end_interval', 'symbols', 'path_cost_per_symbol',
                    'hdlc_good', 'hdlc_bad', 'crc_bad', 'bad_seconds', 'good_seconds', 'policy_supports'):
            self.assertIn(key, past)
        requests = [e['details'] for e in events if e['event'] == 'auto-rate-request']
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]['parameter'], 1)
        self.assertEqual(requests[0]['reason'], 'line worse than this constellation measures; retrain')
        self.assertTrue(requests[0]['accepted'])

    def test_a_clean_line_under_the_current_rate_asks_nothing(self):
        owner, policy = self.setup(rx=33600)
        for _ in range(12): self.window(owner, policy, nmse_for(33600) * .5)
        self.assertFalse(owner.calls)

    def test_nonlinear_profiles_are_covered_too(self):
        # the path cost had no threshold for nonlinear/precoded links; the decision NMSE needs none
        owner, policy = self.setup()
        owner.monitor.profile['nonlinear'] = True
        for _ in range(3): self.window(owner, policy, .9 * nmse_for(28800))
        self.assertEqual(owner.calls, [(4, dict(origin='automatic', rates=(33600, 28800)))])

    def test_unfolding_recovers_the_noise_until_decisions_stop_following_it(self):
        # nearest-point decisions on a spacing-2 grid fold the noise into the cell; unfolding gives it back
        # within 10 % while measurable, and says "unknown" (None) once the reading is only a floor
        from v34_quality import unfolded_nmse, MEASURABLE_FRACTION
        self.assertAlmostEqual(MEASURABLE_FRACTION, .77, delta=.03)
        rng = np.random.default_rng(1)
        grid = lambda v: 2 * np.floor(v / 2) + 1
        ceiling = 2 / 3                                      # unit signal energy: NMSE = error
        for sigma in (.2, .3, .4, .5, .55, .7, 1.2):
            x = 1 + rng.normal(0, sigma, (200000, 2))
            e = float(np.sum((x - grid(x)) ** 2, axis=1).mean())
            self.assertLess(e, ceiling + 1e-2)
            got = unfolded_nmse(e, ceiling)
            if sigma <= .5:
                self.assertIsNotNone(got, sigma)
            if got is not None:
                self.assertLess(abs(got / (2 * sigma ** 2) - 1), .1, sigma)
            if sigma >= .7:
                self.assertIsNone(got, sigma)

    def test_a_mild_drop_still_renegotiates_after_unfolding(self):
        # 32 dB simulated at 33600: decisions read 0.63 of the ceiling; unfolded that is a measurable line a
        # step down -- a 0.8 s rate exchange, not a 4.5 s retrain
        owner, policy = self.setup()
        ceiling = nmse_for(31200) / .75
        for _ in range(3): self.window(owner, policy, .63 * ceiling, ceiling=ceiling)
        self.assertEqual(owner.calls, [(4, dict(origin='automatic', rates=(33600, 31200)))])


class FrameLossTriggerTests(unittest.TestCase):
    """LAPM frame loss backs up the decision measure; its trigger is the loss one step down would cost."""

    def run_loss(self, rx, good, bad):
        owner = Owner(rx=rx)
        policy = AutomaticRate(owner, RatePolicyConfig(bad_seconds=.5, cooldown_seconds=.2))
        policy.tick(active=True, loaded=True, now=0.)
        now = 0.
        for i in range(4):
            now += .25
            owner.eng._v42.stats['hdlc_good'] += good; owner.eng._v42.stats['hdlc_bad'] += bad
            owner.monitor.windows.append(dict(end_interval=i + 1, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0.0))
            policy.tick(active=True, loaded=True, now=now)
        return owner.calls

    def test_losing_more_than_a_step_costs_steps_down(self):
        # at 33600 a step costs 2400/33600 = 7.1 %: 1 in 10 frames lost is worth it
        self.assertEqual([c[0] for c in self.run_loss(33600, 9, 1)], [4])

    def test_losing_less_than_a_step_costs_stays(self):
        # 1 in 20 (5 %) at 33600 is cheaper than the 7.1 % a step down gives away
        self.assertEqual(self.run_loss(33600, 19, 1), [])

    def test_the_break_even_scales_with_the_rate(self):
        # at 14400 a step costs 16.7 %: 1 in 10 is not worth a step there, 1 in 4 is
        self.assertEqual(self.run_loss(14400, 9, 1), [])
        self.assertEqual([c[0] for c in self.run_loss(14400, 3, 1)], [4])


class UpwardTrialEvidenceTests(unittest.TestCase):
    """A step up that fails costs a retrain, and the call if none is left: ask only for what the B1 can carry."""
    # What the eight windows before the last exchange of Level 29 read at 28800 (2026-12-24). It asked for 33600.
    LEVEL_29 = (.000629, .000613, .000549, .000596, .000568, .000653, .000621, .000530)

    def ask(self, windows, rx=28800, shortfall=1., retrain_left=True, bad=()):
        owner = Owner(tx=24000, rx=rx)
        owner.rx._b1_shortfall = shortfall
        owner.eng._ladder = NS(retrain_left=retrain_left, record=lambda *a, **k: None)
        policy = AutomaticRate(owner, RatePolicyConfig(bad_seconds=.5, cooldown_seconds=.2))
        policy.tick(active=True, now=0.)
        for i, nmse in enumerate(windows, 1):
            if i in bad:
                owner.eng._v42.stats['hdlc_bad'] += 1
            owner.monitor.windows.append(dict(end_interval=i, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0., decision_nmse=nmse, decision_ceiling=1.))
            policy.tick(active=True, now=.25 * i)
        return owner, [c[1]['rates'] for c in owner.calls]

    def test_the_worst_window_sets_the_rate(self):
        self.assertEqual(self.ask(self.LEVEL_29)[1], [(24000, 31200)])

    def test_what_an_exchange_taught_counts_against_the_next(self):
        self.assertEqual(self.ask(self.LEVEL_29 * 3, shortfall=1.5)[1], [])            # 31200 needs .00092
        self.assertEqual(self.ask(self.LEVEL_29, shortfall=1.3)[1], [(24000, 31200)])

    def test_no_trial_without_a_retrain_to_pay_for_its_failure(self):
        owner, calls = self.ask(self.LEVEL_29 * 3, retrain_left=False)
        self.assertEqual(calls, [])

    def test_a_line_that_gets_worse_still_steps_down_without_a_retrain_left(self):
        owner, calls = self.ask([1.2 * nmse_for(28800)] * 4, retrain_left=False)
        self.assertEqual(calls, [(24000, 26400)])

    def test_the_engine_is_told_what_the_last_windows_say(self):
        owner, _ = self.ask(self.LEVEL_29[:7])
        self.assertIsNone(owner.rx._data_measure)                       # not enough yet
        owner, _ = self.ask((.003,) + self.LEVEL_29[:7] + (.0004,))
        self.assertAlmostEqual(owner.rx._data_measure.nmse, .000653, delta=.00003)       # the worst; .003 is past
        self.assertFalse(owner.rx._data_measure.damaged)
        owner, _ = self.ask(self.LEVEL_29, bad=(3,))
        self.assertTrue(owner.rx._data_measure.damaged)

    def test_a_rate_the_far_end_lacks_is_not_made_up_for_with_a_higher_one(self):
        owner = Owner(tx=24000, rx=28800)
        owner.rx.mp_ans['mask'] &= ~(1 << 12)                           # no 31200, which is what the line carries
        policy = AutomaticRate(owner, RatePolicyConfig())
        self.assertIsNone(policy._next_rx(owner.rx, 1, 31200))
        self.assertEqual(policy._next_rx(owner.rx, 1, 33600), 33600)
        self.assertEqual(policy._next_rx(owner.rx, 1), 33600)           # nothing measured: the next one there is
        self.reads(owner, policy, [.00065] * 12)
        self.assertEqual(policy.up_supports, 31200)
        self.assertEqual(owner.calls, [])

    def reads(self, owner, policy, windows, **kw):
        """More windows of .25 s, one tick each."""
        for nmse in windows:
            self.now = getattr(self, 'now', 0.) + .25
            self.interval = getattr(self, 'interval', 0) + 1
            owner.monitor.windows.append(dict(end_interval=self.interval, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0., decision_nmse=nmse, decision_ceiling=1.))
            policy.tick(active=True, now=self.now, **kw)

    def break_off(self, owner, policy, how):
        """What ends a stretch of reading the line, and the tick that sees it."""
        guard, tick = owner.rx._p4rcv.eq._input_guard, dict(active=True)
        if how == 'lost audio': tick['transport_ok'] = False
        elif how == 'hold': guard.holding = True
        elif how == 'short hold': owner.monitor.discarded_symbols += 40
        elif how == 'restore': owner.monitor.restores = getattr(owner.monitor, 'restores', 0) + 1
        elif how == 'command mode': tick['active'] = False
        elif how == 'host': owner.pending = (None, dict(origin='host'))
        self.now += .01
        policy.tick(now=self.now, **tick)
        guard.holding, owner.pending = False, None

    def breakable(self):
        self.now = self.interval = 0
        owner = Owner(tx=24000, rx=28800)
        owner.eng.v42_verify_connection = lambda link, rate: None
        policy = AutomaticRate(owner, RatePolicyConfig(bad_seconds=.5, cooldown_seconds=.2))
        policy.tick(active=True, now=0.)
        return owner, policy

    BREAKS = 'lost audio', 'hold', 'short hold', 'restore', 'command mode', 'host'

    def test_windows_from_before_a_break_do_not_count(self):
        from v34_rate_live import NOT_MEASURED
        for how in self.BREAKS:
            with self.subTest(how=how):
                owner, policy = self.breakable()
                self.reads(owner, policy, [.0004] * 7)
                self.break_off(owner, policy, how)
                self.assertIs(owner.rx._data_measure, NOT_MEASURED)     # and the latest B1 is no better
                self.reads(owner, policy, [.0004] * 7)
                self.assertEqual(owner.calls, [])
                self.assertIs(owner.rx._data_measure, NOT_MEASURED)
                self.reads(owner, policy, [.0004] * 3)
                self.assertEqual([c[1]['rates'] for c in owner.calls], [(24000, 33600)])

    def test_the_far_end_gets_no_offer_from_before_a_break_either(self):
        for how in self.BREAKS:
            for mode in (1, 2):
                owner, policy = self.breakable()
                owner.monitor.profile['rate'] = 28800
                policy.next_up = 1e9                                    # no step up of our own in between
                self.reads(owner, policy, [.0004] * 8, mode=mode)
                self.assertEqual(owner.rx._data_measure.nmse, max(n for n, _ in policy._recent))
                self.break_off(owner, policy, how)
                self.assertEqual(owner.rx._data_measure.nmse, np.inf, how)

    def test_every_restore_counts_as_a_break(self):
        owner, policy = self.breakable()
        self.break_off(owner, policy, 'restore')                        # uses up the one fresh look
        self.reads(owner, policy, [.0004])
        self.assertFalse(policy._fresh_look)
        self.break_off(owner, policy, 'restore')
        self.assertEqual((len(policy._recent), policy.clean_windows), (0, 0))

    def on_trial(self):
        """A raise to 31200 that has begun, after a restore that used up the one fresh look."""
        owner, policy = self.breakable()
        self.reads(owner, policy, [.0008] * 12)
        owner.finish(24000, 31200)
        self.reads(owner, policy, [.0006] * 2)
        self.break_off(owner, policy, 'restore')
        self.reads(owner, policy, [.0006])
        self.assertEqual((policy.trial_from, policy._fresh_look), ((24000, 28800), False))
        return owner, policy

    def queue(self, owner, windows):
        for nmse in windows:
            self.interval += 1
            owner.monitor.windows.append(dict(end_interval=self.interval, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0., decision_nmse=nmse, decision_ceiling=1.))

    def test_a_trial_is_not_passed_on_what_was_read_before_a_restore(self):
        for again in (False, True):                                     # with and without the fresh look
            owner, policy = self.on_trial()
            policy._fresh_look = not again
            policy.trial_clean = 9.9
            self.queue(owner, [.0006] * 8)
            self.break_off(owner, policy, 'restore')
            self.assertEqual((policy.trial_clean, policy.trial_from), (0., (24000, 28800)), again)
            self.reads(owner, policy, [.0006] * 39)
            self.assertIsNotNone(policy.trial_from)
            self.reads(owner, policy, [.0006] * 2)                      # ten seconds of it
            self.assertIsNone(policy.trial_from)
            self.assertEqual(policy.last_good, (24000, 31200))

    def test_a_trial_still_fails_on_what_was_read_before_a_restore(self):
        owner, policy = self.on_trial()
        self.queue(owner, [.01] * 3)
        self.break_off(owner, policy, 'restore')
        self.assertEqual(owner.calls[-1], (4, dict(origin='automatic', rates=(24000, 28800))))

    def test_windows_queued_before_a_break_do_not_count_either(self):
        # finished before the break, but first looked at in the tick that sees it (the monitor keeps them)
        for how in self.BREAKS:
            for queued in (1, 8):
                with self.subTest(how=how, queued=queued):
                    owner, policy = self.breakable()
                    self.break_off(owner, policy, 'restore')            # so that the next restore gets no fresh look
                    self.reads(owner, policy, [.0004])
                    for _ in range(queued):
                        self.interval += 1
                        owner.monitor.windows.append(dict(
                            end_interval=self.interval, symbols=.25 * owner.monitor.profile['baud'],
                            path_cost_per_symbol=0., decision_nmse=.0004, decision_ceiling=1.))
                    self.break_off(owner, policy, how)
                    self.assertEqual((len(policy._recent), policy.clean_windows, owner.calls), (0, 0, []))
                    self.reads(owner, policy, [.0004] * 7)
                    self.assertEqual(owner.calls, [])
                    self.reads(owner, policy, [.0004] * 3)
                    self.assertEqual(len(owner.calls), 1)

    def test_poor_windows_queued_before_a_restore_still_count(self):
        # moves that mend nothing must not put a retrain off
        owner, policy = self.breakable()
        self.break_off(owner, policy, 'restore')
        for _ in range(3):
            self.interval += 1
            owner.monitor.windows.append(dict(end_interval=self.interval, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0., decision_nmse=1.2 * nmse_for(28800), decision_ceiling=1.))
            self.now += .25
            self.break_off(owner, policy, 'restore')
        self.assertEqual([c[0] for c in owner.calls], [4])

    def test_a_break_does_not_make_the_line_older(self):
        # bad for a second after connect, clean since; a gap much later must not ask for a minute of clean line
        owner, policy = self.breakable()
        policy.next_up = 1e9
        self.reads(owner, policy, [.0012] * 1 + [.0004] * 80)
        before = policy._up_dwell()
        self.break_off(owner, policy, 'lost audio')
        self.reads(owner, policy, [.0004] * 8)
        self.assertEqual(policy._up_dwell(), before)

    def test_the_first_b1_counts_until_the_line_is_interrupted(self):
        from v34_rate_live import NOT_MEASURED
        for how, after in (('command mode', None), ('lost audio', NOT_MEASURED), ('hold', NOT_MEASURED)):
            owner, policy = self.breakable()
            self.assertIsNone(owner.rx._data_measure)
            self.break_off(owner, policy, how)
            self.assertIs(owner.rx._data_measure, after, how)
            owner.finish(24000, 28800)                                  # an exchange: a new B1
            owner.poll()
            policy.tick(active=True, now=self.now)
            self.assertIsNone(owner.rx._data_measure)
            owner.finish(24000, 28800)                                  # and one interrupted before we looked at it
            owner.poll()
            self.break_off(owner, policy, how)
            policy.tick(active=True, now=self.now)
            self.assertIs(owner.rx._data_measure, after, how)

    def test_a_new_rate_is_measured_afresh(self):
        owner = Owner(rx=33600)
        policy = AutomaticRate(owner, RatePolicyConfig())
        policy.tick(active=True, now=0.)
        for i in range(1, 9):
            owner.monitor.windows.append(dict(end_interval=i, symbols=900., path_cost_per_symbol=0.,
                                              decision_nmse=.0003, decision_ceiling=1.))
        policy.tick(active=True, now=1.)
        self.assertIsNotNone(owner.rx._data_measure)
        owner.finish(31200, 31200)
        policy.tick(active=True, now=1.1)
        self.assertIsNone(owner.rx._data_measure)


class MeasuredRecoveryTests(unittest.TestCase):
    """A line that recovers climbs back: after as long clean as it was bad, straight to what it measures."""


    def call(self, bad_seconds, rx=26400, loaded=False):
        owner = Owner(rx=rx)
        policy = AutomaticRate(owner, RatePolicyConfig(bad_seconds=.5, cooldown_seconds=.2))
        now, i = 0., 0
        policy.tick(active=True, loaded=loaded, now=now)             # this rate's epoch begins
        def window(nmse):
            nonlocal now, i
            now += .25; i += 1
            owner.monitor.windows.append(dict(end_interval=i, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0., decision_nmse=nmse, decision_ceiling=1.))
            policy.tick(active=True, loaded=loaded, now=now)
        while now < bad_seconds:
            window(.9 * nmse_for(rx))                                # the line carries just this rate
        clean_from = now
        while not owner.calls and now < clean_from + 120:
            window(.5 * nmse_for(33600))                             # recovered: good for 33600
        return owner.calls, now - clean_from

    def test_climbs_back_after_as_long_clean_as_it_was_bad_without_traffic(self):
        calls, waited = self.call(bad_seconds=20.)
        self.assertEqual(calls, [(5, dict(origin='automatic', rates=(33600, 33600)))])   # straight to 33600
        self.assertAlmostEqual(waited, 20., delta=.6)

    def test_a_short_bad_spell_still_needs_evidence(self):
        calls, waited = self.call(bad_seconds=.5)
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(waited, 8 * .25 - 1e-9)

    def test_the_outer_limit_bounds_the_wait(self):
        calls, waited = self.call(bad_seconds=200.)
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(waited, RatePolicyConfig().up_seconds + .5)

    def test_an_upward_trial_to_the_top_rate_qualifies_while_it_holds(self):
        # at 33600 there is no step above, so "room for more" never comes; holding the rate is what qualifies
        owner = Owner(rx=26400)
        policy = AutomaticRate(owner, RatePolicyConfig(bad_seconds=.5, cooldown_seconds=.2, trial_seconds=2.))
        now, i = 0., 0
        policy.tick(active=True, loaded=False, now=now)
        def window(nmse):
            nonlocal now, i
            now += .25; i += 1
            owner.monitor.windows.append(dict(end_interval=i, symbols=.25 * owner.monitor.profile['baud'],
                                              path_cost_per_symbol=0., decision_nmse=nmse, decision_ceiling=1.))
            policy.tick(active=True, loaded=False, now=now)
        for _ in range(12): window(.5 * nmse_for(33600))
        self.assertEqual(owner.calls[-1][0], 5)
        owner.finish(33600, 33600)
        policy.tick(active=True, loaded=False, now=now)                 # completion
        for _ in range(4): window(.5 * nmse_for(33600))                  # new epoch
        for _ in range(12): window(.9 * nmse_for(33600))                 # holds 33600, no room above
        self.assertIn('upward trial qualified', [h['event'] for h in policy.history])
