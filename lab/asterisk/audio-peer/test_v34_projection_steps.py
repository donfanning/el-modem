"""Cooperative rate projection preserves completed results and yields in DSP."""
import unittest
from unittest.mock import patch
import numpy as np
import v34_call as call
import v34_rate_select as rates


class ProjectionStepsTests(unittest.TestCase):
    def drain(self, work):
        events=[]
        while True:
            try:events.append(next(work))
            except StopIteration as done:return events,done.value

    def test_no_response_projection_is_unchanged(self):
        for probe in (None,dict(snr_db=30)):
            _,result=self.drain(rates.project_steps(probe))
            self.assertEqual(result,rates.project(probe))

    def test_checkpoints_do_not_advertise_unmeasured_rates(self):
        probe=dict(tone_response={f:1+0j for f in call.L_TONES},
                   tone_snr_db={f:30 for f in call.L_TONES})
        def staged(*args,**kw):
            yield dict(step='fake-fit')
            return (.01,24)
        rates._EQ_CAP_CACHE.clear()
        with patch.object(call,'predicted_equalizer_mse_steps',staged):
            events,result=self.drain(rates.project_steps(probe))
        checkpoints=[e for e in events if e['step']=='projection-complete-rate']
        self.assertEqual(len(checkpoints),6)
        # 2400 baud is complete, and 3429 with it: the widest band's prediction, the first one, is both its carriers
        self.assertTrue(all(b['max_rate']==0 for b in checkpoints[0]['blocks'][1:5]))
        self.assertEqual([checkpoints[0]['blocks'][i] for i in (0,5)],[result[0],result[5]])
        self.assertGreater(result[5]['max_rate'],0)
        self.assertEqual(result,rates.project(probe))
        plan=next(e['prediction_count'] for e in events if e['step']=='projection-plan')
        self.assertEqual(plan,sum(e.get('prediction_finished',False) for e in events))
        rates._EQ_CAP_CACHE.clear()

    def test_what_the_tones_say_is_there_before_the_first_prediction(self):
        # A computer too slow for one prediction in 2 s had nothing to send, and the call ended.
        from v34_startup_work import StartupWork
        snr={f:30-12*(f>2700) for f in call.L_TONES}
        probe=dict(tone_response={f:1+0j for f in call.L_TONES},tone_snr_db=snr)
        rates._EQ_CAP_CACHE.clear()
        now=[0.]
        def slow(work):
            while True:
                try:event=next(work)
                except StopIteration as done:return done.value
                now[0]+=.5
                yield event
        work=StartupWork(slow(rates.project_steps(probe,(2400,3000,3200))),16000,0,clock=lambda:now[0],dynamic=True)
        for packet in range(100):
            if work.done:break
            work.advance(160*packet,packet_samples=160)
            work.record_callback(0,.001,160,'test')
        self.assertTrue(work.expired)
        self.assertEqual(work.feedback.completed_predictions,0)
        self.assertEqual(work.result,rates.project(probe,(2400,3000,3200),equalizer=False))
        self.assertEqual([b['max_rate']>0 for b in work.result],[True,False,False,True,True,False])
        self.assertGreater(work.result[3]['max_rate'],0)
        rates._EQ_CAP_CACHE.clear()

    def _stopped_after(self,predictions,probe,allowed=None):
        """The work of a computer whose deadline passes with the step that ends that many predictions, each of which
        finds the line dispersive."""
        from v34_startup_work import StartupWork
        now=[0.]
        def staged(*args,**kw):
            yield dict(step='fake-fit')
            return (.01,24)
        def watched(work):
            done=0
            while True:
                try:event=next(work)
                except StopIteration as end:return end.value
                done+=bool(event.get('prediction_finished'))
                if done==predictions:now[0]=10.         # no later step is reached
                yield event
        rates._EQ_CAP_CACHE.clear()
        self.addCleanup(rates._EQ_CAP_CACHE.clear)
        with patch.object(call,'predicted_equalizer_mse_steps',staged):
            work=StartupWork(watched(rates.project_steps(probe,allowed)),16000,0,clock=lambda:now[0],dynamic=True)
            for packet in range(1000):
                if work.done:break
                work.advance(0,packet_samples=160)
                work.record_callback(0,.001,160,'test')
            self.assertTrue(work.expired)
            self.assertEqual(work.feedback.completed_predictions,predictions)
            with patch.object(call,'predicted_equalizer_mse',lambda *a,**k:(.01,24)):
                return work,rates.project(probe,allowed,equalizer=False),rates.project(probe,allowed)

    def test_a_prediction_that_is_ready_limits_what_the_tones_say(self):
        # The widest band said: dispersive, and that is 3429 baud tried out. The deadline came before 2400 baud was
        # complete, and the tones' figure went out for all six rates, 3429 baud with them.
        probe=dict(tone_response={f:1+0j for f in call.L_TONES},tone_snr_db={f:35 for f in call.L_TONES})
        for predictions in (1,2):
            with self.subTest(predictions=predictions):
                work,tones,tried=self._stopped_after(predictions,probe)
                self.assertEqual(work.checkpoint_step,'projection-widest')
                self.assertEqual(work.result[:5],tones[:5])
                self.assertEqual(work.result[5],tried[5])
                self.assertLess(0,tried[5]['max_rate'])
                self.assertLess(tried[5]['max_rate'],tones[5]['max_rate'])

    def test_a_modem_without_3429_baud_gets_what_the_tones_say(self):
        probe=dict(tone_response={f:1+0j for f in call.L_TONES},tone_snr_db={f:35 for f in call.L_TONES})
        work,tones,_tried=self._stopped_after(1,probe,(2400,2800,3000,3200))
        self.assertEqual(work.result,tones)
        self.assertEqual(work.result[5]['max_rate'],0)

    def test_tried_rates_alone_from_the_first_complete_one_on(self):
        probe=dict(tone_response={f:1+0j for f in call.L_TONES},tone_snr_db={f:35 for f in call.L_TONES})
        work,_tones,tried=self._stopped_after(3,probe)                # the widest band, then both carriers of 2400 baud
        self.assertEqual([b['max_rate'] for b in work.result],[tried[0]['max_rate'],0,0,0,0,tried[5]['max_rate']])
        self.assertTrue(work.result[0]['max_rate'] and work.result[5]['max_rate'])

    def test_prediction_steps_match_public_synchronous_prediction(self):
        tone=call.probing_signal(.3,1000)
        probe=call.analyze_probe(tone)
        events,actual=self.drain(call.predicted_equalizer_mse_steps(probe,3200,1800))
        expected=call.predicted_equalizer_mse(probe,3200,1800)
        self.assertEqual(actual,expected)
        self.assertIn('prediction-waveform',[e['step'] for e in events])
        self.assertIn('prediction-fit',[e['step'] for e in events])

    def test_cooperative_fit_preserves_direct_normal_equation_solution(self):
        import copy
        import v34_rx as rx
        import v34_tx as tx
        known=np.r_[rx.pp_reference(),tx.trn_symbols(700,'answer')[0]]
        symbols=np.r_[tx.s_signal(128),tx.s_signal(16,True),known]
        x=tx.qam_modulate(symbols,3200,1800,1000)
        direct=rx.Phase3Rx(3200,1800,'answer')
        self.assertIsNotNone(direct.acquire(x))
        direct._z=direct.update_baseband(x)
        staged=copy.deepcopy(direct)
        expected=direct.train_known(known,144,span=24)
        _,actual=self.drain(staged.train_known_steps(known,144,span=24))
        self.assertAlmostEqual(actual,expected,places=10)
        np.testing.assert_allclose(staged.taps,direct.taps,rtol=1e-8,atol=1e-9)

    def test_normal_equations_of_rows_moved_on_by_two_samples(self):
        import v34_rx as rx
        rng=np.random.default_rng(3)
        for count,width in ((1,2),(5,24),(988,24),(988,150)):
            for quiet in (1,1e-6):                          # a faint end after a loud start keeps its share
                audio=rng.standard_normal(2*count+width)+1j*rng.standard_normal(2*count+width)
                audio[len(audio)//2:]*=quiet
                rows=np.lib.stride_tricks.sliding_window_view(audio,width)[:2*count:2].copy()
                wanted=rng.standard_normal(count)+1j*rng.standard_normal(count)
                normal,right=rx.normal_equations(rows,wanted)
                np.testing.assert_allclose(normal,rows.conj().T@rows,rtol=0,atol=1e-12*count)
                np.testing.assert_allclose(right,rows.conj().T@wanted,rtol=0,atol=1e-12*count)

    def test_correlation_finds_the_same_places_with_the_shorter_transform(self):
        import v34_rx as rx
        rng=np.random.default_rng(4)
        for size,length in ((3000,1400),(4096,1000),(4097,4000),(1500,1400)):
            audio=rng.standard_normal(size)+1j*rng.standard_normal(size)
            ref=rng.standard_normal(length+50)+1j*rng.standard_normal(length+50)
            nfft,spectrum,power=rx.Phase3Rx._heard(audio,length,{})
            got=np.fft.ifft(spectrum*np.conj(rx.Phase3Rx._spectrum(ref,length,nfft,None)))[:len(power)]
            np.testing.assert_allclose(got,np.correlate(audio,ref[:length],'valid'),rtol=0,atol=1e-9)

    def test_wider_fit_of_the_same_samples_reads_only_what_is_new(self):
        import v34_rx as rx
        import v34_tx as tx
        known=np.r_[rx.pp_reference(),tx.trn_symbols(700,'answer')[0]]
        x=tx.qam_modulate(np.r_[tx.s_signal(128),tx.s_signal(16,True),known],3200,1800,1000)
        receiver=rx.Phase3Rx(3200,1800,'answer')
        self.assertIsNotNone(receiver.acquire(x))
        for first,second in ((24,40),(24,76)):
            tiles={};self.drain(receiver.train_known_steps(known,144,span=first,tiles=tiles))
            before=set(tiles)
            events,shared=self.drain(receiver.train_known_steps(known,144,span=second,tiles=tiles))
            self.assertEqual(sum(e['step']=='prediction-samples' for e in events),len(set(tiles)-before))
            taps=receiver.taps
            self.assertAlmostEqual(receiver.train_known(known,144,span=second),shared,places=12)
            np.testing.assert_allclose(taps,receiver.taps,rtol=0,atol=1e-10)

    def test_prediction_waveform_tiles_preserve_original_samples(self):
        import v34_tx as tx
        symbols=np.r_[tx.s_signal(128),tx.pp_signal(),tx.trn_symbols(700,'call')[0]]
        for baud,fc in [(2400,1600),(24000/7,1959.1836734693877)]:
            with self.subTest(baud=baud):
                _,original=self.drain(tx.qam_modulate_steps(symbols,baud,fc,1000,block=256))
                _,actual=self.drain(tx.qam_modulate_steps(symbols,baud,fc,1000,block=512))
                np.testing.assert_array_equal(actual,original)


    def test_reference_reuse_is_exact_and_keys_all_waveform_inputs(self):
        import v34_rx as rx
        import v34_tx as tx
        seq=np.r_[tx.s_signal(128),tx.pp_signal()]
        cache={}
        first=rx.Phase3Rx(3200,1800,'call')
        second=rx.Phase3Rx(3200,1900,'call')
        _,expected=self.drain(first._acquisition_reference_steps(seq,.25,512,None))
        _,saved=self.drain(first._acquisition_reference_steps(seq,.25,512,cache))
        events,actual=self.drain(second._acquisition_reference_steps(seq.copy(),.25,512,cache))
        np.testing.assert_array_equal(actual,expected)
        self.assertIs(actual,saved)
        self.assertFalse(actual.flags.writeable)
        self.assertEqual([e['step'] for e in events],['prediction-reference-cache-hit'])
        for baud,delay,block,symbols in [(3000,.25,512,seq),(3200,.5,512,seq),
                                       (3200,.25,256,seq),(3200,.25,512,seq*1j)]:
            receiver=rx.Phase3Rx(baud,1800,'call')
            events,_=self.drain(receiver._acquisition_reference_steps(symbols,delay,block,cache))
            self.assertNotIn('prediction-reference-cache-hit',[e['step'] for e in events])
        self.assertEqual(len(cache),5)

    def test_shared_reference_projection_preserves_every_prediction(self):
        probe=call.analyze_probe(call.probing_signal(.3,1000))
        probe['tone_snr_db']={f:12.0 for f in call.L_TONES}
        original=call.predicted_equalizer_mse_steps
        def uncached(*args,**kwargs):
            kwargs.pop('reference_cache',None)
            return original(*args,**kwargs)
        rates._EQ_CAP_CACHE.clear()
        with patch.object(call,'predicted_equalizer_mse_steps',uncached):
            _,expected=self.drain(rates.project_steps(probe))
        key=(id(probe['tone_response']),id(probe['tone_snr_db']))
        predictions=dict(rates._EQ_CAP_CACHE[key])
        rates._EQ_CAP_CACHE.clear()
        events,actual=self.drain(rates.project_steps(probe))
        self.assertEqual(actual,expected)
        self.assertEqual(rates._EQ_CAP_CACHE[key],predictions)
        self.assertEqual(sum(e.get('prediction_finished',False) for e in events),11)
        self.assertTrue(any(e['step']=='prediction-reference-cache-hit' for e in events))
        rates._EQ_CAP_CACHE.clear()

    def test_snapshot_restores_latest_ranging_state_in_order(self):
        from tools.profile_info1c import snapshot_rtd_samples
        records=[{'details':{'text':text}} for text in (
            'round trip delay estimate 100.5 ms',
            'L1 confirmed ranging reversal at sample 2000; round trip delay corrected from 804 to 1204 samples',
        )]
        self.assertEqual(snapshot_rtd_samples(records),1204)
        records.append({'details':{'text':'round trip delay estimate 150.0 ms'}})
        self.assertEqual(snapshot_rtd_samples(records),1200)
        with self.assertRaisesRegex(ValueError,'no recorded ranging'):
            snapshot_rtd_samples([])

    def test_shaped_fallback_reuses_unshaped_reference_without_changing_fit(self):
        import v34_rx as rx
        import v34_tx as tx
        seq=np.r_[tx.s_signal(128),tx.s_signal(16,True),rx.pp_reference()]
        x=tx.qam_modulate(np.r_[seq,tx.trn_symbols(100,'call')[0]],3200,1800,1000)
        channel={float(f):1+0j for f in call.L_TONES}
        first=rx.Phase3Rx(3200,1800,'call')
        second=rx.Phase3Rx(3200,1800,'call')
        # Force both plain and shaped searches, even on this ideal signal.
        _,expected=self.drain(first.acquire_steps(x,seq=seq,min_metric=1.01,
                                                  channel=channel,block=512))
        cache={}
        events,actual=self.drain(second.acquire_steps(x,seq=seq,min_metric=1.01,
                                                      channel=channel,block=512,
                                                      reference_cache=cache))
        self.assertEqual(actual,expected)
        self.assertEqual(second.last_best,first.last_best)
        self.assertEqual(sum(e['step']=='prediction-shaped-correlation' for e in events),4)
        self.assertEqual(sum(e['step']=='prediction-reference-cache-hit' for e in events),4)
        self.assertEqual(len([v for v in cache.values() if v.flags.writeable is False]),4)
