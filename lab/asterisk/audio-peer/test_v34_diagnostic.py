import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from v34_diagnostic import DspCapture
from v34_negotiation import DirectionParameters
from v34_receive import Receiver
from v34_rx import Phase3Rx, SymbolEq
from verify_v34_dsp_capture import verify


class DiagnosticTests(unittest.TestCase):
    def test_owned_source_support_matches_clipped_operator_and_survives_revision(self):
        from v34_diagnostic import owned_support
        for length in (1,4,100):
            for stride in (1,2):
                for start in (-200,-1,0,1,length-1,length,length+2):
                    for width in (0,1,24,120):
                        with self.subTest(length=length,stride=stride,start=start,width=width):
                            source=np.arange(length*stride,dtype=float)[::stride].astype(complex)
                            if stride==2:source=np.repeat(source,2)[::2]
                            expected=source[np.clip(np.arange(start,start+width),0,length-1)].copy()
                            got=owned_support(source,start,width)
                            np.testing.assert_array_equal(got,expected)
                            self.assertFalse(np.shares_memory(got,source))
                            source[:]=99+7j
                            np.testing.assert_array_equal(got,expected)

    def test_single_window_observation_preserves_fractional_feedback_state(self):
        from unittest.mock import patch
        for adapting in (False,True):
            with self.subTest(adapting=adapting), tempfile.TemporaryDirectory() as directory:
                rng=np.random.default_rng(412)
                R=Phase3Rx(3200,1800,'answer')
                R._z=rng.normal(size=2400)+1j*rng.normal(size=2400)
                R._span=12;R.taps=np.zeros(24,complex);R.taps[12]=1
                R.lag=50;R.delay=0
                eq=SymbolEq(R,20);eq.phase=.12;eq.freq=.0003
                eq.dt=.175;eq.vel=.0001;eq.adapt=adapting;eq._traj=False
                plain=copy.deepcopy(eq)
                cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=
                    SimpleNamespace(_p3=R,info1c_sent_t=100,rx_t=1000,events=[]),events=[]))
                decisions=[]
                def decide(y):
                    decisions.append(y)
                    return 1+1j
                class Input:
                    def feed_pcm(self,pcm):
                        with cap.phase('phase3'):
                            return eq.step(decide=decide)
                with patch.object(eq,'window',wraps=eq.window) as window:
                    for _ in range(80):
                        expected=plain.step(decide=lambda y:1+1j)
                        self.assertEqual(cap.feed(b'',Input()),expected)
                        np.testing.assert_array_equal(eq.h,plain.h)
                        self.assertEqual(eq.timing_snapshot(),plain.timing_snapshot())
                    self.assertEqual(window.call_count,80)
                self.assertEqual(len(decisions),80)
                R._z+=33+7j
                cap.close()
                self.assertTrue(verify(cap.prefix)['valid'])

    def test_sampled_training_rows_preserve_live_trajectory_and_exact_evidence(self):
        from unittest.mock import patch
        R=Phase3Rx(3200,1800)
        R._z=np.random.default_rng(20261009).normal(size=4000).astype(complex)
        R._span=12;R.taps=np.zeros(24,complex);R.taps[12]=1
        R.lag=50;R.delay=0
        eq=SymbolEq(R,200);eq.dt=.175;eq.phase=.12;eq.freq=.0003
        eq._traj=False
        plain=copy.deepcopy(eq)
        with tempfile.TemporaryDirectory() as directory,patch.dict('os.environ',{'EL_MODEM_DSP_TRAINING_STRIDE':'4'}):
            cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=SimpleNamespace(rx_t=0,events=[]),events=[]))
            class Input:
                def feed_pcm(self,pcm):
                    with cap.phase('phase3'):
                        return eq.step(decide=lambda y:1+1j)
            for _ in range(80):
                expected=plain.step(decide=lambda y:1+1j)
                self.assertEqual(cap.feed(b'',Input()),expected)
                np.testing.assert_array_equal(eq.h,plain.h)
                self.assertEqual(eq.timing_snapshot(),plain.timing_snapshot())
            self.assertEqual(cap.row_count,20)
            self.assertEqual(cap.training_rows_skipped,60)
            cap.close()
            self.assertEqual(json.loads(Path(str(cap.prefix)+'.json').read_text())['training_stride'],4)
            self.assertTrue(verify(cap.prefix)['valid'])

    def test_epoch_profiles_own_negotiation_and_mp_before_core_is_replaced(self):
        old=SimpleNamespace(rx_t=320,events=[],stage='data',
            negotiated={'tx':{'rate':33600}},_local_mp={'mask':16383},mp_ans={'max_a2c':14})
        new=SimpleNamespace(rx_t=0,events=[],stage='phase3')
        engine=SimpleNamespace(caller=old,events=[])
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',engine)
            class Input:
                def feed_pcm(self,pcm):engine.caller=new
            cap.feed(b'',Input())
            old.negotiated['tx']['rate']=24000
            old._local_mp['mask']=255;old.mp_ans['max_a2c']=10
            self.assertEqual(cap.epochs[0]['negotiated']['tx']['rate'],33600)
            self.assertEqual(cap.epochs[0]['protocol']['_local_mp']['mask'],16383)
            self.assertEqual(cap.epochs[0]['protocol']['mp_ans']['max_a2c'],14)
            cap.close()

    def test_progress_uses_absolute_production_center_and_reports_buffered_b1(self):
        R=SimpleNamespace(lag=10.,LEAD=4,delay=2,spl=2.,role='answer')
        eq=SimpleNamespace(R=R,k=20,dt=.25,available=lambda:60)
        core=SimpleNamespace(rx_t=200,events=[],_p4R=R,_p4_x0=30,
            _p4rcv=SimpleNamespace(eq=eq,trn_end=40,b1_symbol=55))
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
            got=cap.progress()
            self.assertEqual(got['next_symbol_pcm_center'],92.25)
            self.assertEqual(got['received_minus_next_symbol_center_samples'],107.75)
            self.assertEqual(got['available_minus_b1_symbols'],5)
            cap.close()

    def test_retrain_core_replacement_clears_b1_and_rearms_bounded_data_capture(self):
        old=SimpleNamespace(rx_t=320,events=[],stage='data',rx_qualification={'bit_errors':0})
        new=SimpleNamespace(rx_t=0,events=[],stage='phase3',_p3={'x0':123})
        engine=SimpleNamespace(caller=old,events=[])
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',engine)
            cap.data_rows=1024
            cap.reference={'old':True};cap.b1_inputs={'old':True};cap.detector_trace={'old':True}
            class Input:
                def feed_pcm(self,pcm):
                    engine.caller=new
                    return 'retraining'
            self.assertEqual(cap.feed(bytes(320),Input()),'retraining')
            self.assertIs(cap.core,new)
            self.assertTrue(new._receive_trace)
            self.assertEqual(cap.epoch,1)
            self.assertEqual(cap.data_rows,0)
            self.assertTrue(cap.requires_exact_windows())
            self.assertEqual(cap.source_offset(object()),123)
            self.assertIsNone(cap.reference)
            self.assertIsNone(cap.b1_inputs)
            self.assertIsNone(cap.detector_trace)
            self.assertEqual(cap.epochs[0]['qualification'],{'bit_errors':0})
            self.assertEqual(cap.epochs[0]['initial_data_symbols'],1024)
            cap.close()
            meta=json.loads(Path(str(cap.prefix)+'.json').read_text())
            self.assertIsNone(meta['qualification'])
            self.assertEqual(meta['current_epoch'],1)
            self.assertEqual(len(meta['epochs']),2)

    def test_b1_and_clock_fit_capture_are_retained_per_epoch(self):
        old=SimpleNamespace(rx_t=320,events=[],stage='data',
            rx_qualification={'bit_errors':17})
        new=SimpleNamespace(rx_t=0,events=[],stage='data',
            rx_qualification={'bit_errors':0})
        engine=SimpleNamespace(caller=old,events=[])
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',engine)
            first_windows=np.arange(12,dtype=float).reshape(3,4).astype(complex)
            cap.capture_b1_inputs(dict(windows=first_windows,b1_symbol=1234))
            cap.capture_qualification(dict(projected_reference=np.array([1+2j,3+4j]),
                expected_bits=np.array([0,1],dtype=np.uint8)))
            cap.capture_clock_fit(SimpleNamespace(clock=SimpleNamespace(report=lambda:dict(
                applied=False,model=dict(validation_improvement=-.061,reason='gate rejected')))))
            engine.caller=new
            cap.adopt_core(new)
            cap.capture_b1_inputs(dict(windows=np.array([[9+0j,8+0j]]),b1_symbol=9876))
            cap.capture_qualification(dict(projected_reference=np.array([5+6j]),
                expected_bits=np.array([1],dtype=np.uint8)))
            cap.capture_clock_fit(None)
            cap.close()

            with np.load(str(cap.prefix)+'.npz') as saved:
                np.testing.assert_array_equal(saved['epoch0_b1_windows'],first_windows)
                np.testing.assert_array_equal(saved['epoch0_qualified_expected_bits'],[0,1])
                np.testing.assert_array_equal(saved['epoch1_b1_windows'],[[9+0j,8+0j]])
                np.testing.assert_array_equal(saved['epoch1_qualified_expected_bits'],[1])
                # Existing consumers continue to see the final epoch aliases.
                np.testing.assert_array_equal(saved['b1_windows'],[[9+0j,8+0j]])
                np.testing.assert_array_equal(saved['qualified_expected_bits'],[1])
            meta=json.loads(Path(str(cap.prefix)+'.json').read_text())
            epoch0,epoch1=meta['epochs']
            self.assertEqual(epoch0['qualification']['bit_errors'],17)
            self.assertEqual(epoch1['qualification']['bit_errors'],0)
            self.assertEqual(epoch0['b1_capture']['inputs']['metadata']['b1_symbol'],1234)
            self.assertEqual(epoch0['b1_capture']['inputs']['arrays']['windows'],
                'epoch0_b1_windows')
            self.assertEqual(epoch0['b1_capture']['clock_fit']['model']['reason'],
                'gate rejected')
            self.assertTrue(epoch0['b1_capture']['clock_fit']['enabled'])
            self.assertEqual(epoch1['b1_capture']['clock_fit'],
                {'enabled':False,'applied':False,'model':None})

    def test_stage_timing_keeps_epoch_cursor_and_exception_without_replacing_result(self):
        from unittest.mock import patch
        core=SimpleNamespace(rx_t=100,events=[],stage='phase4')
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
            with patch('v34_diagnostic.time.monotonic',side_effect=[10.,10.02]):
                with cap.measure('phase4_feed'):
                    core.rx_t=260
            with self.assertRaisesRegex(ValueError,'sentinel'):
                with patch('v34_diagnostic.time.monotonic',side_effect=[11.,11.01]):
                    with cap.measure('phase4_feed'):
                        raise ValueError('sentinel')
            record=cap.epochs[0]['timings']['phase4_feed']
            self.assertEqual(record['count'],2)
            self.assertAlmostEqual(record['total_seconds'],.03)
            self.assertEqual(record['worst']['core_rx_before'],100)
            self.assertEqual(record['worst']['core_rx_after'],260)
            self.assertFalse(record['worst']['failed'])
            cap.close()

    def test_default_data_capture_keeps_plain_symbol_path_and_state(self):
        from unittest.mock import patch
        for trajectory in (False, True):
            with self.subTest(trajectory=trajectory), tempfile.TemporaryDirectory() as directory, \
                    patch.dict('os.environ', {'EL_MODEM_DSP_INITIAL_DATA_SYMBOLS':'0'}):
                rng=np.random.default_rng(1231)
                R=Phase3Rx(3200,1800,'answer')
                R._z=rng.normal(size=4000)+1j*rng.normal(size=4000)
                R._span=12; R.taps=np.zeros(24,complex); R.taps[12]=1
                R.lag=50; R.delay=0
                eq=SymbolEq(R,20); eq.dt=.175; eq.vel=.0001; eq._traj=trajectory
                plain=copy.deepcopy(eq)
                core=SimpleNamespace(_rx_state={},rx_t=0,events=[])
                cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
                expected=[plain.step(decide=lambda y:1+1j) for _ in range(80)]
                observed_modes=[]
                original_window=eq.window
                def window(k):
                    observed_modes.append(eq._traj)
                    return original_window(k)
                class Input:
                    def feed_pcm(self,pcm):return [eq.step(decide=lambda y:1+1j) for _ in range(80)]
                with patch.object(eq,'window',side_effect=window), \
                        patch.object(cap,'before_symbol',side_effect=AssertionError('data collection')), \
                        patch('v34_diagnostic.owned_support',side_effect=AssertionError('data support copy')), \
                        patch.object(cap,'requires_exact_windows',wraps=cap.requires_exact_windows) as policy:
                    observed=cap.feed(b'',Input())
                self.assertEqual(policy.call_count,1)  # callback entry, never per symbol
                self.assertEqual(observed_modes,[trajectory]*80)
                np.testing.assert_array_equal(observed,expected)
                np.testing.assert_array_equal(eq.h,plain.h)
                self.assertEqual(eq.timing_snapshot(),plain.timing_snapshot())
                self.assertEqual(eq._g_traj,plain._g_traj)
                self.assertEqual(cap.row_count,0)
                cap.close()
                meta=json.loads(Path(str(cap.prefix)+'.json').read_text())
                self.assertEqual(meta['initial_data_capture_limit'],0)

    def test_training_and_b1_evidence_equal_with_initial_data_disabled_or_enabled(self):
        from unittest.mock import patch
        from v34_diagnostic import json_value
        saved=[]
        for limit in (0,1024):
            with tempfile.TemporaryDirectory() as directory, \
                    patch.dict('os.environ',{'EL_MODEM_DSP_INITIAL_DATA_SYMBOLS':str(limit)}):
                rng=np.random.default_rng(1232)
                R=Phase3Rx(3200,1800,'answer')
                R._z=rng.normal(size=2400)+1j*rng.normal(size=2400)
                R._span=12;R._L=24;R.taps=np.zeros(24,complex);R.taps[12]=1;R.lag=50;R.delay=0
                eq=SymbolEq(R,20);eq._traj=True
                core=SimpleNamespace(_p3=R,info1c_sent_t=100,rx_t=1000,events=[])
                cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
                receiver=Receiver(DirectionParameters(24000,24000/7,1959.183673469),'answer')
                class Input:
                    def feed_pcm(self,pcm):
                        cap.training(R,R._design(20,8)@R.taps,20,0.)
                        with cap.phase('phase3'):
                            for _ in range(4):eq.step(decide=lambda y:1+1j)
                        with cap.phase('phase4'):
                            for _ in range(4):eq.step(decide=lambda y:1+1j)
                        receiver.qualify(receiver.linear*(1.03+.04j))
                cap.feed(b'',Input());core.rx_qualification=receiver.diagnostics
                trace=json_value(cap.detector_trace)
                cap.close()
                with np.load(str(cap.prefix)+'.npz') as arrays:
                    values={k:arrays[k].copy() for k in arrays.files}
                meta=json.loads(Path(str(cap.prefix)+'.json').read_text())
                self.assertTrue(verify(cap.prefix)['valid'])
                saved.append((values,trace,{k:meta[k] for k in
                    ('groups','training_fits','domains','phase4','b1','qualification','qualification_remote_role')}))
        self.assertEqual(saved[0][0].keys(),saved[1][0].keys())
        for name in saved[0][0]:np.testing.assert_array_equal(saved[0][0][name],saved[1][0][name])
        self.assertEqual(saved[0][1:],saved[1][1:])

    def test_default_bypass_starts_in_same_callback_that_finishes_b1(self):
        from unittest.mock import patch
        import v34_diagnostic as diagnostic
        core=SimpleNamespace(_rx_state=None,rx_t=0,events=[])
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict('os.environ',{'EL_MODEM_DSP_INITIAL_DATA_SYMBOLS':'0'}):
            cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
            class Input:
                def feed_pcm(self,pcm):
                    with cap.phase('b1'):
                        self_test.assertIs(diagnostic._symbol_capture(),cap)
                        core._rx_state={}
                    self_test.assertIsNone(diagnostic._symbol_capture())
                    with cap.phase('phase3'):self_test.assertIs(diagnostic._symbol_capture(),cap)
                    self_test.assertIsNone(diagnostic._symbol_capture())
            self_test=self
            cap.feed(b'',Input());cap.close()
            self.assertIsNone(diagnostic._symbol_capture())

    def test_initial_data_option_is_bounded_and_validated_before_ready_file(self):
        from unittest.mock import patch
        for value in ('','bad','-1','1025'):
            with self.subTest(value=value),tempfile.TemporaryDirectory() as directory, \
                    patch.dict('os.environ',{'EL_MODEM_DSP_INITIAL_DATA_SYMBOLS':value}):
                prefix=Path(directory)/'capture'
                with self.assertRaisesRegex(ValueError,'EL_MODEM_DSP_INITIAL_DATA_SYMBOLS'):
                    DspCapture(prefix,SimpleNamespace(caller=SimpleNamespace(rx_t=0,events=[])))
                self.assertFalse(Path(str(prefix)+'.ready.json').exists())

    def test_trajectory_resumes_after_exact_data_capture_limit(self):
        from unittest.mock import patch
        rng = np.random.default_rng(93)
        R = Phase3Rx(3200, 1800, 'answer')
        R._z = rng.normal(size=2000)+1j*rng.normal(size=2000)
        R._span=12; R.taps=np.zeros(24, complex); R.taps[12]=1
        R.lag=50; R.delay=0
        eq=SymbolEq(R, 20); eq.vel=.001; eq.adapt=False; eq._traj=True
        core=SimpleNamespace(_rx_state=object(), rx_t=0, events=[])
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ', {'EL_MODEM_DSP_INITIAL_DATA_SYMBOLS':'2'}):
            cap=DspCapture(Path(directory)/'capture', SimpleNamespace(caller=core, events=[]))
            class Input:
                def feed_pcm(self, pcm):
                    return eq.step(decide=lambda y:y)
            cap.feed(b'', Input())
            self.assertFalse(eq._g_traj)
            self.assertTrue(eq._traj)
            cap.feed(b'', Input())
            self.assertFalse(eq._g_traj)
            cap.feed(b'', Input())
            self.assertTrue(eq._g_traj)
            self.assertEqual(cap.data_rows, 2)
            cap.close()
            self.assertTrue(verify(cap.prefix)['valid'])

    def test_cached_source_survives_revision_without_changing_dsp_or_callbacks(self):
        rng = np.random.default_rng(911)
        R = Phase3Rx(3200,1800,'answer')
        R._z = rng.normal(size=2000)+1j*rng.normal(size=2000)
        R._span=12; R.taps=np.zeros(24,complex); R.taps[12]=1
        R.lag=50; R.delay=0
        eq=SymbolEq(R,20); eq.phase=.12
        plain=copy.deepcopy(eq)
        control=[plain.step(decide=lambda y:1+1j) for _ in range(3)]
        callbacks=[]
        def decision(y):
            callbacks.append(y)
            return 1+1j
        # Caller phase-three state is a receiver object, unlike the answerer's dict.
        core=SimpleNamespace(_p3=R,info1c_sent_t=100,rx_t=1000,events=[])
        engine=SimpleNamespace(caller=core,events=[])
        with tempfile.TemporaryDirectory() as directory:
            prefix=Path(directory)/'capture'
            cap=DspCapture(prefix,engine)
            self.assertEqual(cap.source_offset(R),100)
            class Input:
                def feed_pcm(self, pcm):
                    with cap.phase('phase4'):
                        return [eq.step(decide=decision) for _ in range(3)]
            measured=cap.feed(bytes(320),Input())
            np.testing.assert_array_equal(measured,control)
            np.testing.assert_array_equal(eq.h,plain.h)
            self.assertEqual(eq.timing_snapshot(),plain.timing_snapshot())
            self.assertEqual(len(callbacks),3)
            # Change all live baseband values without invalidating its length.
            # Production still uses the batch built before this change.
            R._z+=17+3j
            cap.feed(bytes(320),Input())
            cap.close()
            report=verify(prefix)
            self.assertTrue(report['valid'],report)
            self.assertLess(report['groups'][0]['window_max_error'],1e-12)
            data=np.load(str(prefix)+'.npz')
            self.assertEqual(len(data['eq0_observed']),6)
            self.assertTrue(np.all(data['eq0_adaptation'][:,2]==False))

    def test_b1_is_qualified_once_and_replays_identically(self):
        profile=DirectionParameters(24000,24000/7,1959.183673469)
        control=Receiver(profile,'answer')
        observed=control.linear*(1.03+.04j)
        control.qualify(observed)
        core=SimpleNamespace(rx_t=0,events=[])
        engine=SimpleNamespace(caller=core,events=[])
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',engine)
            receiver=Receiver(profile,'answer')
            class Input:
                def feed_pcm(self, pcm):
                    return receiver.qualify(observed)
            cap.feed(b'',Input())
            self.assertEqual(receiver.bits,control.bits)
            self.assertEqual(len(cap.detector_trace['trace'])*2,len(observed))
            self.assertEqual(len(cap.detector_trace['snapshots'])*2,len(observed))
            core.rx_qualification = receiver.diagnostics
            cap.close()
            meta=json.loads(Path(str(cap.prefix)+'.json').read_text())
            self.assertTrue(meta['closed'])
            self.assertEqual(meta['qualification_remote_role'],'answer')
            # A qualifier can run without a tracking group; replay must use its
            # actual remote identity rather than infer it from a training loop.
            self.assertTrue(verify(cap.prefix)['valid'])

    def test_b1_snapshot_survives_detector_reuse_and_defers_json_conversion(self):
        from unittest.mock import patch
        from v34_diagnostic import json_value
        profile=DirectionParameters(24000,24000/7,1959.183673469)
        receiver=Receiver(profile,'answer')
        observed=receiver.linear*(1.03+.04j)
        core=SimpleNamespace(rx_t=0,events=[])
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
            class Input:
                def feed_pcm(self, pcm):
                    return receiver.qualify(observed)
            with patch('v34_diagnostic.json_value',side_effect=AssertionError('conversion in receive')):
                cap.feed(b'',Input())
            detector=receiver.b1_detector
            expected=json_value(dict(trace=detector.trace,snapshots=detector.snapshots,
                                     decided=detector.decided))
            # Simulate buffer reuse plus consumption/replacement of containers.
            def mutate(value):
                if isinstance(value,np.ndarray):value.fill(123)
                elif isinstance(value,dict):
                    for child in value.values():mutate(child)
                    value.clear()
                elif isinstance(value,(list,tuple)):
                    for child in value:mutate(child)
                    if isinstance(value,list):value.clear()
            mutate(detector.trace);mutate(detector.snapshots);mutate(detector.decided)
            self.assertEqual(json_value(cap.detector_trace),expected)
            core.rx_qualification=receiver.diagnostics
            cap.close()
            saved=json.loads(Path(str(cap.prefix)+'.detector.json').read_text())
            self.assertEqual(saved,expected)
            meta=json.loads(Path(str(cap.prefix)+'.json').read_text())
            self.assertEqual(meta['epochs'][0]['b1_capture']['reference']['arrays']['observed'],
                'epoch0_qualified_observed')
            with np.load(str(cap.prefix)+'.npz') as arrays:
                np.testing.assert_array_equal(arrays['epoch0_qualified_observed'],observed)
            self.assertTrue(verify(cap.prefix)['valid'])

    def test_direct_fractional_windows_include_baseband_origin(self):
        rng=np.random.default_rng(42)
        R=Phase3Rx(3200,1800,'answer')
        R._z=rng.normal(size=1000)+1j*rng.normal(size=1000)
        R._bb_origin=100; R._span=12; R.taps=np.ones(24)/24
        R.lag=100; R.delay=0
        eq=SymbolEq(R,30); eq.vel=.003; eq.adapt=False
        core=SimpleNamespace(_p4R=R,_p4_x0=20,rx_t=1000,events=[])
        with tempfile.TemporaryDirectory() as directory:
            cap=DspCapture(Path(directory)/'capture',SimpleNamespace(caller=core,events=[]))
            class Input:
                def feed_pcm(self, pcm):
                    with cap.phase('b1'):
                        return [eq.step(decide=lambda y:y) for _ in range(4)]
            cap.feed(bytes(320),Input());cap.close()
            self.assertTrue(verify(cap.prefix)['valid'])


if __name__=='__main__':
    unittest.main()
