"""Callback slices, measured checkpoints and hard deadline outcomes."""
import unittest
from unittest.mock import patch
import numpy as np
from v34_startup_work import StartupWork, CallbackBudget
from v34_call import V34Caller


class Clock:
    now=0.
    def __call__(self):return self.now


class WorkTests(unittest.TestCase):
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
