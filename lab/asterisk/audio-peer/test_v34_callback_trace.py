"""Bounded callback evidence exposes interleaving without serializing DSP."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from v34_call import V34Caller
from v34_evidence import CallbackTrace, attach, validate_callback_serialization


def traced():
    c=V34Caller();c._callback_trace=CallbackTrace(c);c.records=[]
    c._v34_event_sink=c.records.append
    c._actions=[]
    return c


class CallbackTraceTests(unittest.TestCase):
    def test_barriers_prove_atomic_serialization_cannot_fit_overlap(self):
        c=traced();ready=threading.Event();release=threading.Event()
        def receive(x):
            ready.set();release.wait();c.rx_t+=len(x)
        c._rx_callback=receive
        thread=threading.Thread(target=lambda:c.rx(np.zeros(160)))
        thread.start();self.assertTrue(ready.wait(2))
        c.tx(160);release.set();thread.join(2)
        self.assertFalse(thread.is_alive())
        result=validate_callback_serialization(c.records)
        self.assertFalse(result['valid']);self.assertTrue(result['complete'])
        self.assertIn('opposite counter',result['reason'])
        rx=[r for r in c.records if r['event']=='callback' and r['direction']=='rx']
        self.assertEqual(rx[1]['tx_sample']-rx[0]['tx_sample'],160)

    def test_serial_control_and_record_shape(self):
        c=traced();c._rx_callback=lambda x:setattr(c,'rx_t',c.rx_t+len(x))
        c.tx(160);c.rx(np.zeros(160))
        self.assertTrue(validate_callback_serialization(c.records)['valid'])
        for r in c.records:
            if r['event']!='callback':continue
            self.assertEqual(r['details']['sample_stop']-r['details']['sample_start'],160)
            self.assertIn('monotonic',r['details'])
            self.assertIn('pending_actions',r['details'])
            self.assertIn('rx_media_anchor',r)

    def test_core_replacement_keeps_original_generation_on_end(self):
        c=traced();records=[];owner=SimpleNamespace(caller=c,_v34_event_sink=records.append,_t=0)
        attach(owner,c,'call')
        def replace(x):
            owner.caller=V34Caller();attach(owner,owner.caller,'call');c.rx_t+=len(x)
        c._rx_callback=replace;c.rx(np.zeros(160))
        rows=[r for r in records if r['event']=='callback']
        self.assertEqual([r['core_generation'] for r in rows],[0,0])
        self.assertEqual(rows[0]['details']['core_instance'],rows[1]['details']['core_instance'])

    def test_exception_records_incomplete_without_swallowing_error(self):
        c=traced()
        with patch.object(c,'_rx_callback',side_effect=ValueError('not written to trace')):
            with self.assertRaises(ValueError):c.rx(np.zeros(160))
        self.assertEqual(c.records[-1]['details']['error_type'],'ValueError')
        self.assertFalse(validate_callback_serialization(c.records)['complete'])
        self.assertNotIn('not written',json.dumps(c.records))

    def test_trace_overflow_is_bounded_and_explicit(self):
        c=traced();c._callback_trace=CallbackTrace(c,2)
        for _ in range(5):c.tx(160)
        callbacks=[r for r in c.records if r['event'].startswith('callback')]
        self.assertEqual(len(callbacks),3)
        self.assertEqual(callbacks[-1]['event'],'callback-trace-limit')
        self.assertFalse(validate_callback_serialization(c.records)['complete'])

    def test_deferred_dce_sink_reports_its_own_limit(self):
        from modem_dce import OnlineAudioSession
        c=traced()
        with tempfile.TemporaryDirectory() as directory:
            session=OnlineAudioSession.__new__(OnlineAudioSession)
            session._call_stem=str(Path(directory)/'capture')
            session.V34_EVIDENCE_MAX_RECORDS=1
            session._v22=SimpleNamespace(set_v34_event_sink=lambda sink:setattr(c,'_v34_event_sink',sink))
            session._install_v34_evidence();c.tx(160);session._write_v34_evidence()
            records=[json.loads(line) for line in Path(session._call_stem+'.v34events.jsonl').read_text().splitlines()]
            self.assertEqual(records[-1]['event'],'capture-limit')
            self.assertFalse(validate_callback_serialization(records)['complete'])

    def test_disabled_and_missing_endpoint(self):
        c=V34Caller();records=[];c._v34_event_sink=records.append
        c.tx(160)
        self.assertFalse(any(r['event']=='callback' for r in records))
        c=traced();c.tx(160)
        self.assertFalse(validate_callback_serialization(c.records[:-1])['complete'])
