"""Evidence preserves the rejected wire frame and survives core replacement."""
import json
import unittest
from types import SimpleNamespace

import numpy as np

import v34_mp
from v34_evidence import emit, mp
from v34_rx import Phase4Receiver


class EvidenceTests(unittest.TestCase):
    def test_rejected_zero_rate_frame_retained_before_validation(self):
        bits = v34_mp.build_mp(0)
        bits[20:24] = [0]*4
        from v34_info import crc16
        crc = crc16(bits[18:34]+bits[35:51]+bits[52:68])
        bits[69:85] = [(crc >> i) & 1 for i in range(16)]
        records=[]
        core=SimpleNamespace(_v34_event_sink=records.append)
        receiver=SimpleNamespace(bits=bits, pos=0, frames=[], mp_spans=[],
            eq=SimpleNamespace(k=200), trn_end=100, k_trn=16,
            evidence_sink=lambda event, **kw: emit(core,event,'rx',**kw))
        Phase4Receiver._parse(receiver,None)
        self.assertEqual(records[0]['details']['raw_bits'],bits)
        self.assertTrue(records[0]['details']['crc_ok'])
        self.assertEqual(records[0]['details']['fields']['max_c2a'],0)
        json.dumps(records)

    def test_corrupt_frame_is_retained_without_accepting_it(self):
        bits=v34_mp.build_mp(0);bits[69]^=1
        records=[];core=SimpleNamespace(_v34_event_sink=records.append)
        receiver=SimpleNamespace(bits=bits+[0]*120,pos=0,frames=[],mp_spans=[],
            eq=SimpleNamespace(k=200),trn_end=100,k_trn=16,
            evidence_sink=lambda event, **kw: emit(core,event,'rx',**kw))
        Phase4Receiver._parse(receiver,None)
        self.assertFalse(records[0]['details']['crc_ok'])
        self.assertEqual(receiver.frames,[])

    def test_a_record_does_not_change_afterwards(self):
        class Name(str):
            pass
        seen, name = [], Name("key")
        name.note = ["then"]
        rows = dict(list=[1, [2, {"a": [3]}]], tuple=([4],), array=np.arange(3), number=np.float64(5))
        core = SimpleNamespace(_v34_event_sink=seen.append)
        emit(core, "x", rows=rows, named={name: 1})
        rows["list"][1][1]["a"].append(9)
        rows["tuple"][0].append(9)
        rows["array"][0] = 9
        name.note.append("later")
        kept = seen[0]["details"]
        self.assertEqual(kept["rows"]["list"], [1, [2, {"a": [3]}]])
        self.assertEqual(kept["rows"]["tuple"], ([4],))
        self.assertEqual(kept["rows"]["array"].tolist(), [0, 1, 2])
        self.assertEqual(next(iter(kept["named"])).note, ["then"])

    def test_failing_sink_cannot_fail_modem(self):
        def bad(record):raise OSError('disk unavailable')
        core=SimpleNamespace(_v34_event_sink=bad)
        mp(core,v34_mp.build_mp(),'tx')
        self.assertEqual(core._v34_event_errors,1)

    def test_retrain_keeps_sink_and_increments_generation(self):
        from v34_modem import V34Modem
        m=V34Modem(data_rate=4800,with_v8=False)
        records=[];m.set_v34_event_sink(records.append)
        m.caller._ev('first')
        m.caller=m._new_caller()
        m.caller._ev('second')
        self.assertGreater(records[-1]['core_generation'],records[0]['core_generation'])
        m.set_v34_event_sink(None)
        n=len(records);m.caller._ev('off');self.assertEqual(len(records),n)

    def test_both_roles_expose_hook(self):
        from v34_answer_modem import V34AnswerModem
        m=V34AnswerModem(data_rate=4800,with_v8=False)
        records=[];m.set_v34_event_sink(records.append)
        m.answerer._ev('answer event')
        self.assertEqual(records[-1]['role'],'answer')

    def test_info_rejection_is_observed_without_changing_decode(self):
        from v34_info import InfoDemodulator, build_info0
        bits=build_info0()
        bits[29]^=1
        evidence=[]
        baseline=InfoDemodulator._scan(bits,'info0',0)
        def sink(**kw):evidence.append(kw)
        observed=InfoDemodulator._scan(bits,'info0',0,sink)
        self.assertEqual(observed,baseline)
        self.assertTrue(evidence)
        self.assertFalse(evidence[0]['crc_ok'])
