"""Policy decisions without channel labels; commands are physically tested elsewhere."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest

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
