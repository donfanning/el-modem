"""Callback slices, measured checkpoints and hard deadline outcomes."""
import unittest
from unittest.mock import patch
import numpy as np
from v34_startup_work import SpareTime, StartupWork, CallbackBudget
from v34_call import V34Caller


class Clock:
    now=0.
    def __call__(self):return self.now


class WorkTests(unittest.TestCase):
    def test_spare_time_goes_on_after_every_packet_and_finishes_when_asked(self):
        clock=Clock()
        def steps():
            for _ in range(30):
                clock.now+=.001
                yield
            return 'found'
        with patch('v34_startup_work.time.perf_counter',clock):
            work=SpareTime(steps());taken=[]
            for service in (.002,.019,.025,.002,.002):
                before=clock.now;work.after(.02,service);taken.append(round(1000*(clock.now-before)))
            self.assertTrue(all(taken),taken)                          # at least one step, however late we are
            self.assertEqual(taken[1:3],[1,1])
            self.assertLess(max(t+s for t,s in zip(taken,(2,19,25,2,2)) if s<19),20)
            self.assertFalse(work.done)
            self.assertEqual(work.finish(),'found')
            self.assertTrue(work.done)
            self.assertEqual((work.after(.02,.002),work.finish()),(None,'found'))

    def budget_with_prediction(self,cost=.05):
        budget=CallbackBudget();budget.packet_seconds=.02
        for _ in range(20):budget.service.observe(.001)
        budget.progress(dict(prediction_count=3),0)
        budget.progress(dict(prediction_started=True),0)
        for _ in range(50):budget.progress(dict(step='work'),cost/50)
        budget.progress(dict(prediction_finished=True),0)
        return budget

    def test_deadline_slack_does_not_delay_an_available_response(self):
        budget=self.budget_with_prediction()
        relaxed=budget.allowance(2,.001,.001)
        urgent=budget.allowance(.2,.001,.001)
        self.assertEqual(urgent,relaxed)
        self.assertEqual(urgent,budget.last['headroom_seconds'])
        self.assertLessEqual(urgent,budget.last['headroom_seconds'])

    def test_service_variability_reduces_headroom(self):
        budget=self.budget_with_prediction()
        budget.allowance(.1,.001,.001);steady=budget.last['headroom_seconds']
        budget.service.observe(.008)
        budget.allowance(.1,.001,.001)
        self.assertLess(budget.last['headroom_seconds'],steady)
        self.assertGreater(budget.last['service_deviation_seconds'],0)

    def test_observed_tx_service_is_normalized_and_charged(self):
        budget=self.budget_with_prediction()
        budget.allowance(2,.001,.001);headroom=budget.last['headroom_seconds']
        # 2ms service per 40ms TX chunk means 1ms per 20ms RX interval.
        for _ in range(20):budget.tx_service.observe(.002/.04)
        budget.allowance(2,.001,.001)
        self.assertAlmostEqual(budget.last['tx_service_seconds'],.001)
        self.assertLess(budget.last['headroom_seconds'],headroom)

    def test_slower_work_changes_the_forecast_without_an_operating_delay(self):
        fast=self.budget_with_prediction(.02)
        slow=self.budget_with_prediction(.04)
        slow.allowance(2,.001,.001);fast.allowance(2,.001,.001)
        self.assertGreater(slow.last['remaining_work_seconds'],fast.last['remaining_work_seconds'])

    def test_atomic_variability_also_reserves_packet_headroom(self):
        budget=self.budget_with_prediction()
        for _ in range(20):budget.atomic.observe(.001)
        budget.allowance(2,.001,.001);steady=budget.last['headroom_seconds']
        budget.progress(dict(step='quota stall'),.006)
        budget.allowance(2,.001,.001)
        self.assertLess(budget.last['headroom_seconds'],steady)
        self.assertGreater(budget.last['atomic_reserve_seconds'],.001)

    def test_feedback_bootstraps_from_one_observed_step(self):
        clock=Clock()
        def steps():
            for _ in range(20):
                clock.now+=.001
                yield dict(step='measured')
        work=StartupWork(steps(),8000,0,clock=clock,dynamic=True)
        work.advance(0,packet_samples=160)
        self.assertEqual(work.steps_completed,1)
        work.record_callback(.001,.002,160,'test')
        work.advance(160,packet_samples=160)
        self.assertGreater(work.steps_completed,2)
        self.assertLessEqual(work.budget,.02)

    def test_unknown_prediction_cost_does_not_withhold_measured_headroom(self):
        budget=CallbackBudget();budget.packet_seconds=.02
        budget.progress(dict(step='first cost'),.001)
        allowance=budget.allowance(2,.001,0)
        self.assertGreater(allowance,0)
        self.assertEqual(allowance,budget.last['headroom_seconds'])
        self.assertIsNone(budget.last['remaining_work_seconds'])

    def test_feedback_finishes_with_slower_work_without_retuning(self):
        for scale in (1,2):
            with self.subTest(scale=scale):
                clock=Clock()
                def steps():
                    yield dict(prediction_count=10)
                    for _ in range(10):
                        yield dict(prediction_started=True)
                        for _ in range(10):
                            clock.now+=.001*scale
                            yield dict(step='fit')
                        yield dict(prediction_finished=True)
                    return [{'max_rate':14}]
                work=StartupWork(steps(),8000,0,clock=clock,dynamic=True)
                sample=0
                while not work.done:
                    before=work.total_seconds
                    work.advance(sample,packet_samples=160)
                    work.record_callback(work.total_seconds-before,
                                         work.total_seconds-before+.001,160,'test')
                    sample+=160;clock.now=max(clock.now,sample/8000)
                self.assertFalse(work.expired)
                self.assertEqual(work.feedback.completed_predictions,10)

    def test_transient_atomic_outlier_does_not_permanently_starve_work(self):
        clock=Clock()
        def steps():
            clock.now+=.03
            yield dict(step='cold outlier')
            for _ in range(100):
                clock.now+=.0001
                yield dict(step='warm work')
            return [{'max_rate':14}]
        work=StartupWork(steps(),8000,0,clock=clock,dynamic=True)
        sample=0
        while not work.done:
            before=work.total_seconds
            work.advance(sample,packet_samples=160)
            cost=work.total_seconds-before
            work.record_callback(cost,cost+.001,160,'test')
            sample+=160;clock.now=max(clock.now,sample/8000)
        self.assertFalse(work.expired)
        self.assertGreaterEqual(work.max_step_seconds,.03)
        self.assertLess(work.feedback.atomic.mean,.001)

    def replay(self,costs,service=.002,packet=.02,seconds=2.6):
        """Run steps of these costs, one callback a packet: (work, packets used, how late each callback ended)."""
        clock=Clock()
        def steps():
            for cost in costs:
                clock.now+=cost
                yield dict(step='work')
            return [{'max_rate':14}]
        work=StartupWork(steps(),int(seconds*8000),0,clock=clock,dynamic=True)
        late=[]
        while not work.done:
            due=len(late)*packet
            clock.now=begin=max(clock.now,due)
            before=work.total_seconds
            clock.now+=service
            work.advance(len(late)*160,packet_samples=160,callback_started=begin)
            work.record_callback(work.total_seconds-before,clock.now-begin,160,'test')
            late.append(max(0.,clock.now-due-packet))
        return work,len(late),late

    def test_one_slow_step_costs_its_own_time_and_little_more(self):
        # The reserve it left behind used to hold work to one step a packet: 22 packets after a first step of 30 ms.
        fast=[.0005]*600
        _,steady,late=self.replay(fast)
        self.assertEqual(max(late),0)
        for name,costs,stall in (('first',[.03]+fast,.03),('middle',fast[:300]+[.03]+fast[300:],.03),
                                 ('long',fast[:300]+[.1]+fast[300:],.1)):
            with self.subTest(name):
                work,packets,late=self.replay(costs)
                self.assertFalse(work.expired)
                self.assertLessEqual(packets,steady+stall/.02+3)
                self.assertLess(max(late),stall)

    def test_repeated_slow_steps_meet_the_deadline_without_a_growing_backlog(self):
        # Before: the last three expired, and the first ended 104 ms late, since no overrun was ever made up.
        for name,costs,stall in (('12 ms in 20',([.0005]*19+[.012])*30,.012),
                                 ('30 ms in 50',([.0005]*49+[.03])*12,.03),
                                 ('30 ms in 20',([.0005]*19+[.03])*30,.03),
                                 ('slow host',([.001]*49+[.03])*20,.03),
                                 ('slow host, uneven',([.001]*30+[.005]+[.001]*37+[.04])*14,.04)):
            with self.subTest(name):
                work,_,late=self.replay(costs)
                self.assertFalse(work.expired)
                self.assertEqual(work.steps_completed,len(costs))
                self.assertLess(max(late),stall)

    def test_an_overrun_is_made_up_before_more_work(self):
        budget=self.budget_with_prediction()
        budget.callback(.045,.02)
        self.assertAlmostEqual(budget.overrun,.025)
        self.assertEqual(budget.allowance(2,.001,.001),0)
        self.assertEqual(budget.last['service_capacity_seconds'],0)
        budget.callback(.001,.02);budget.callback(.001,.02)
        self.assertEqual(budget.overrun,0)
        self.assertGreater(budget.allowance(2,.001,.001),0)

    def test_time_without_packets_clears_an_overrun(self):
        clock=Clock();work=StartupWork(iter(()),80000,0,clock=clock,dynamic=True)
        def callback(starts,seconds):
            clock.now=starts+seconds
            work.record_callback(0.,seconds,160,'test')
        callback(0.,.1)
        self.assertAlmostEqual(work.feedback.overrun,.08)
        callback(.1,.005)                                       # at once: it was waiting
        self.assertAlmostEqual(work.feedback.overrun,.065)
        callback(.3,.002)                                       # nothing waited for 195 ms: nothing is owed
        self.assertEqual(work.feedback.overrun,0)
        callback(.302,.035)
        self.assertAlmostEqual(work.feedback.overrun,.015)

    def test_a_network_gap_and_its_burst_cost_no_more_than_the_gap(self):
        # The callbacks after a gap run back to back, so the work goes on at full speed while the queue waits. What is
        # left of the queue then drains at the cost of receiving alone.
        for costs in ([.0005]*1600,[.0005]*300+[.03]+[.0005]*1300,([.0005]*49+[.0156])*32):
            ends=[]
            for gap in ((0,0),(.3,.5),(.3,.8)):
                clock=Clock()
                def steps():
                    for cost in costs:
                        clock.now+=cost
                        yield dict(step='work')
                    return [{'max_rate':14}]
                work=StartupWork(steps(),int(2.6*8000),0,clock=clock,dynamic=True)
                packet=0
                while not work.done:
                    due=packet*.02
                    clock.now=begin=max(clock.now,gap[1] if gap[0]<=due<gap[1] else due)
                    before=work.total_seconds
                    clock.now+=.002
                    work.advance(packet*160,packet_samples=160,callback_started=begin)
                    work.record_callback(work.total_seconds-before,clock.now-begin,160,'test')
                    packet+=1
                self.assertFalse(work.expired)
                ends.append(clock.now-(gap[1]-gap[0]))
            self.assertLess(max(ends)-ends[0],.02,ends)

    def test_the_callback_that_starts_the_work_is_charged_for_it(self):
        # It ran the first step, often the slowest, and only its time outside the step was noted: next to nothing,
        # as the first measure of what receiving costs.
        c=V34Caller();c.stage='toneB2';clock=Clock()
        def steps():
            clock.now+=.03
            while True:
                yield dict(step='work')
        def begin():
            if c.stage=='toneB2':
                clock.now+=.004
                c._begin_info1c()
                c._info1c_work.clock=clock
        with patch('v34_call.time.perf_counter',clock),patch.object(c,'_info1c_steps',steps), \
                patch.object(c,'_analyze'),patch.object(c,'_toneB2',begin):
            c.rx(np.zeros(160))
        budget=c._info1c_work.feedback
        self.assertEqual(c.stage,'info1c_preparing')
        self.assertAlmostEqual(budget.overrun,.014)
        self.assertIsNone(budget.service.mean)

    def test_slices_return_to_receive_before_completion(self):
        clock=Clock()
        def steps():
            for _ in range(5):
                clock.now+=.002
                yield dict(step='work')
            return [{'max_rate':4}]
        work=StartupWork(steps(),100000,0,clock=clock)
        work.advance(0)
        self.assertFalse(work.done)
        self.assertEqual(work.steps_completed,2)
        work.advance(160);work.advance(320)
        self.assertTrue(work.done)
        self.assertEqual(work.result,[{'max_rate':4}])
        self.assertLessEqual(work.max_slice_seconds,.0041)

    def test_deadline_uses_completed_projection_and_closes_work(self):
        closed=[];blocks=[{'max_rate':3}]
        def steps():
            try:
                yield dict(blocks=blocks)
                yield dict(step='unfinished')
            finally:closed.append(True)
        clock=Clock();work=StartupWork(steps(),160,0,clock=clock)
        # Force one callback slice after its first checkpoint.
        work.budget=0;work.advance(0);work.advance(160)
        self.assertTrue(work.expired)
        self.assertEqual(work.result,blocks)
        self.assertTrue(closed)

    def test_no_measurement_at_deadline_returns_no_default(self):
        def steps():yield dict(step='not a measured profile')
        work=StartupWork(steps(),0,0)
        work.advance(0)
        self.assertTrue(work.expired)
        self.assertIsNone(work.result)

    def test_core_services_rx_while_waiting_then_publishes_profile(self):
        c=V34Caller();c.stage='toneB2';c._toneb2_t0=0
        c.rx_t=1000;c.t=1000
        clock=Clock()
        blocks=[dict(hi_carrier=0,preemph=0,max_rate=4)]*6
        def steps():
            for _ in range(4):
                clock.now+=.002
                yield dict(step='measured')
            return blocks
        with patch.object(c,'_info1c_steps',steps),patch.object(c,'_analyze'):
            c._begin_info1c()
            c._info1c_work.clock=clock
            c._info1c_work.budget=.003
            c.rx(np.zeros(160))
            self.assertEqual(c.stage,'info1c_preparing')
            self.assertEqual(c.rx_t,1160)
            c.rx(np.zeros(160));c.rx(np.zeros(160))
            self.assertEqual(c.stage,'info1c_sent')
            self.assertEqual(c._info1c_blocks,blocks)

    def test_core_deadline_without_result_fails_cleanly(self):
        c=V34Caller();c._toneb2_t0=0;c.rx_t=20000
        c._begin_info1c();c._info1c_work.deadline_sample=c.rx_t;c._advance_info1c()
        self.assertEqual(c.stage,'failed')
        self.assertIn('no completed usable projection',c.failed_reason)

    def test_wall_deadline_also_bounds_missing_media(self):
        clock=Clock()
        def steps():
            yield dict(blocks=[{'max_rate':2}])
            yield dict(step='unfinished')
        work=StartupWork(steps(),8000,0,clock=clock)
        work.budget=0;work.advance(0)
        clock.now=2.
        work.advance(0)
        self.assertTrue(work.expired)
        self.assertEqual(work.result,[{'max_rate':2}])

    def test_core_deadline_publishes_only_measured_checkpoint(self):
        c=V34Caller();blocks=[dict(hi_carrier=0,preemph=0,max_rate=0) for _ in range(6)]
        blocks[0]['max_rate']=2
        c._toneb2_t0=0;c.rx_t=1000
        def steps():
            yield dict(blocks=blocks)
            yield dict(step='not completed')
        with patch.object(c,'_info1c_steps',steps):
            c._begin_info1c();c._info1c_work.budget=0;c._advance_info1c()
            c.rx_t=c._info1c_work.deadline_sample;c._advance_info1c()
        self.assertEqual(c.stage,'info1c_sent')
        self.assertEqual(c._info1c_blocks,blocks)
        self.assertTrue(c._info1c_work_stats['expired'])

    def test_the_log_says_which_estimate_went_out_at_the_deadline(self):
        blocks=[dict(hi_carrier=0,preemph=0,max_rate=9) for _ in range(6)]
        said={'projection-plan':'no rate tried out','projection-widest':'only the widest band tried out',
              'prediction-finished':None,'projection-complete-rate':None}
        for step,words in said.items():
            with self.subTest(step):
                c=V34Caller();c._toneb2_t0=0;c.rx_t=1000
                def steps():
                    yield dict(step='projection-plan',blocks=blocks)
                    if step!='projection-plan':
                        yield dict(step=step,blocks=blocks)
                    while True:
                        yield dict(step='not completed')
                with patch.object(c,'_info1c_steps',steps):
                    c._begin_info1c();c._info1c_work.budget=0
                    for _ in range(3):c._advance_info1c()
                    c.rx_t=c._info1c_work.deadline_sample;c._advance_info1c()
                self.assertEqual(c.stage,'info1c_sent')
                deadline=[text for _,text in c.events if text.startswith('INFO1c preparation deadline')]
                self.assertEqual(len(deadline),1 if words else 0,deadline)
                if words:
                    self.assertIn(words,deadline[0])

    def test_recovered_attempt_is_not_expired_by_its_old_tone_b(self):
        c=V34Caller();c.rx_t=26400;c.t=26400
        c._toneb2_t0=8000;c.rtd_samples=400
        c._begin_info1c()
        self.assertGreater(c._info1c_work.deadline_sample,c.rx_t)

    def test_completed_zero_rate_measurement_is_sent_like_synchronous_path(self):
        c=V34Caller();c.rx_t=1000;c.t=1000
        blocks=[dict(hi_carrier=int(i==5),preemph=0,max_rate=0) for i in range(6)]
        def steps():
            yield dict(step='measured')
            return blocks
        with patch.object(c,'_info1c_steps',steps):
            c._begin_info1c()
            for _ in range(3):
                if c.stage=='info1c_preparing':c._advance_info1c(packet_samples=160)
        self.assertEqual(c.stage,'info1c_sent')
        self.assertEqual(c._info1c_blocks,blocks)
        self.assertIsNone(c.failed_reason)
        self.assertFalse(c._info1c_work_stats['expired'])

    def test_expired_zero_rate_partial_checkpoint_is_not_a_complete_measurement(self):
        c=V34Caller();c.rx_t=1000;c.t=1000
        blocks=[dict(hi_carrier=0,preemph=0,max_rate=0) for _ in range(6)]
        def steps():
            yield dict(blocks=blocks)
            yield dict(step='still measuring')
        with patch.object(c,'_info1c_steps',steps):
            c._begin_info1c();c._info1c_work.budget=0;c._advance_info1c()
            c.rx_t=c._info1c_work.deadline_sample;c._advance_info1c()
        self.assertEqual(c.stage,'failed')
        self.assertIn('deadline: no completed usable projection',c.failed_reason)

    def test_spent_callback_headroom_defers_without_consuming_work(self):
        clock=Clock();observed=[]
        def steps():
            observed.append(True)
            yield dict(step='work')
        work=StartupWork(steps(),8000,0,clock=clock)
        work.advance(0,stop_at=clock.now)
        self.assertEqual(observed,[])
        self.assertEqual(work.deferred_slices,1)
        self.assertFalse(work.expired)
        work.advance(160)
        self.assertEqual(observed,[True])

    def test_deadline_still_applies_when_callback_headroom_is_spent(self):
        def steps():yield dict(step='not completed')
        clock=Clock();work=StartupWork(steps(),160,0,clock=clock)
        work.advance(160,stop_at=clock.now)
        self.assertTrue(work.expired)

    def test_preparation_accounts_for_rx_analysis_time(self):
        c=V34Caller();c.rx_t=1000;c.t=1000;clock=Clock()
        def steps():
            for _ in range(100):
                clock.now+=.001
                yield dict(step='work')
        def analysis():clock.now+=.004
        with patch.object(c,'_info1c_steps',steps),patch.object(c,'_analyze',analysis):
            c._begin_info1c();c._info1c_work.clock=clock
            with patch('v34_call.time.perf_counter',clock):
                c.rx(np.zeros(160))
        self.assertEqual(c.stage,'info1c_preparing')
        self.assertLessEqual(c._info1c_work.steps_completed,3)
        self.assertLessEqual(clock.now,.0071)

    def test_full_workload_finishes_before_media_deadline_with_larger_allowance(self):
        outcomes=[]
        for budget in (.003,.006):
            clock=Clock()
            def steps():
                for i in range(500):
                    clock.now+=.001
                    yield dict(step='fit',blocks=[{'max_rate':i//100+1}])
                return [{'max_rate':14}]
            work=StartupWork(steps(),20800,0,budget_seconds=budget,clock=clock)
            sample=0
            while not work.done:
                work.advance(sample)
                sample+=160;clock.now=sample/8000
            outcomes.append(work)
        self.assertTrue(outcomes[0].expired)
        self.assertFalse(outcomes[1].expired)
        self.assertEqual(outcomes[1].result,[{'max_rate':14}])
        self.assertLess(outcomes[1].max_slice_seconds,.0071)

    def test_measured_frequency_field_is_reused_at_publication(self):
        c=V34Caller();c.probe_result=dict(freq_offset_hz=.62)
        blocks=[dict(hi_carrier=0,preemph=0,max_rate=4)]*6
        with patch('v34_call.freq_offset_units',side_effect=AssertionError('repeated frequency fit')):
            work=c._info1c_steps()
            self.assertEqual(next(work)['step'],'info1c-frequency-field')
            self.assertEqual(c._info1c_frequency,31)
            work.close()
            with patch('v34_call.vi.build_info1c',wraps=__import__('v34_info').build_info1c) as build:
                c._publish_info1c(blocks)
                self.assertEqual(build.call_args.kwargs['freq_offset'],31)

    def test_first_yield_does_not_move_the_echo_snapshot(self):
        from types import SimpleNamespace
        c=V34Caller();c.rx_t=1000;c.t=1000;c._rx=np.zeros(1000)
        c.probe_result=dict(freq_offset_hz=0);c.rtd_samples=10
        c._l2_start_rx=100;c.l2_start_t=120
        seen=[]
        def train(*args,**kwargs):
            seen.append((args,kwargs))
            yield dict(step='fit')
            return {}
        c._ec=SimpleNamespace(train_steps=train,enabled=False)
        work=c._info1c_steps()
        next(work)
        c.rx_t=2000;c.t=2000;c._rx=np.ones(2000)
        next(work)
        self.assertEqual(seen[0][0][1],600)
        self.assertEqual(seen[0][1]['tx_span'][1],1000)
        work.close()

    def test_callback_history_is_bounded_and_slack_is_measured(self):
        clock=Clock();work=StartupWork(iter(()),8000,0,clock=clock)
        for i in range(300):
            work.record_callback(.001,.002+i/1e6,160,'core-rx-before-summary')
        clock.now=.25
        report=work.report(1600)
        self.assertEqual(report['callback_count'],300)
        self.assertEqual(len(report['callbacks']),256)
        self.assertEqual(report['callback_rows_dropped'],44)
        self.assertAlmostEqual(report['sample_slack_seconds'],.8)
        self.assertAlmostEqual(report['wall_slack_seconds'],.75)
        self.assertAlmostEqual(report['max_callback_seconds'],.002299)

    def test_completion_evidence_includes_final_publication_callback(self):
        c=V34Caller();c.rx_t=1000;c.t=1000;clock=Clock();events=[]
        c._v34_event_sink=events.append
        blocks=[dict(hi_carrier=0,preemph=0,max_rate=4)]*6
        def steps():
            clock.now+=.001
            yield dict(step='work')
            return blocks
        def publication(_):
            clock.now+=.002
            c.stage='info1c_sent'
            c.info1c_sent_t=c.t+16000
        with patch.object(c,'_info1c_steps',steps),patch.object(c,'_analyze'),patch.object(c,'_publish_info1c',publication):
            c._begin_info1c();c._info1c_work.clock=clock;c._info1c_work.wall_deadline=1
            with patch('v34_call.time.perf_counter',clock):
                c.rx(np.zeros(160));c.rx(np.zeros(160))
        final=[r for r in events if r['event']=='info1c-preparation']
        self.assertEqual(len(final),1)
        self.assertEqual(final[0]['details']['status'],'complete')
        stats=final[0]['details']['statistics']
        self.assertLessEqual(stats['budget_seconds'],.02)
        self.assertEqual(stats['callback_count'],2)
        self.assertAlmostEqual(sum(r['preparation_seconds'] for r in stats['callbacks']),.001)
        self.assertAlmostEqual(stats['callbacks'][-1]['callback_seconds'],.002)
        self.assertAlmostEqual(stats['wall_slack_seconds'],.997)

    def test_deadline_evidence_also_has_callback_service_and_slack(self):
        c=V34Caller();c.rx_t=1000;c.t=1000;events=[];c._v34_event_sink=events.append
        c._begin_info1c();c._info1c_work.deadline_sample=1000
        with patch.object(c,'_analyze'):c.rx(np.zeros(160))
        final=next(r for r in events if r['event']=='info1c-preparation')
        self.assertEqual(final['details']['status'],'DEADLINE')
        stats=final['details']['statistics']
        self.assertEqual(stats['callback_count'],1)
        self.assertLess(stats['sample_slack_seconds'],0)
        self.assertEqual(stats['callbacks'][0]['scope'],'core-rx-before-summary')
