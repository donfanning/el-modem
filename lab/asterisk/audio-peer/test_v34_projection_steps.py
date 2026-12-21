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
        self.assertTrue(all(b['max_rate']==0 for b in checkpoints[0]['blocks'][1:]))
        self.assertEqual(result,rates.project(probe))
        plan=next(e['prediction_count'] for e in events if e['step']=='projection-plan')
        self.assertEqual(plan,sum(e.get('prediction_finished',False) for e in events))
        rates._EQ_CAP_CACHE.clear()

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
        self.assertEqual(len(cache),4)
