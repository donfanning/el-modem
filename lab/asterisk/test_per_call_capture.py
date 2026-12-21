"""Each call's DSP capture and metrics live beside its own PCM, not in one per-run file (TODO "Fix first" item 16)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'audio-peer'))
import modem_dce  # noqa: E402


class PerCallCapturePathTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ('EL_MODEM_DSP_CAPTURE', 'EL_MODEM_DSP_CAPTURE_RUN'):
            os.environ.pop(key, None)

    def test_each_call_gets_its_own_dsp_prefix_and_the_run_prefix_is_kept(self):
        os.environ['EL_MODEM_DSP_CAPTURE'] = '/run/call.dsp'
        first = modem_dce._per_call_capture_paths(SimpleNamespace(stem='/run/call.originate-chain.20261208T185611'))
        self.assertEqual(first, '/run/call.originate-chain.20261208T185611')
        self.assertEqual(os.environ['EL_MODEM_DSP_CAPTURE'], '/run/call.originate-chain.20261208T185611.dsp')
        self.assertEqual(os.environ['EL_MODEM_DSP_CAPTURE_RUN'], '/run/call.dsp')
        modem_dce._per_call_capture_paths(SimpleNamespace(stem='/run/call.originate-chain.20261208T185706'))
        self.assertEqual(os.environ['EL_MODEM_DSP_CAPTURE'], '/run/call.originate-chain.20261208T185706.dsp')
        self.assertEqual(os.environ['EL_MODEM_DSP_CAPTURE_RUN'], '/run/call.dsp')

    def test_without_dsp_capture_nothing_is_switched_on(self):
        stem = modem_dce._per_call_capture_paths(SimpleNamespace(stem='/run/call.originate-chain.x'))
        self.assertEqual(stem, '/run/call.originate-chain.x')
        self.assertNotIn('EL_MODEM_DSP_CAPTURE', os.environ)

    def test_a_call_without_pcm_keeps_the_run_paths(self):
        os.environ['EL_MODEM_DSP_CAPTURE'] = '/run/call.dsp'
        self.assertIsNone(modem_dce._per_call_capture_paths(None))
        self.assertEqual(os.environ['EL_MODEM_DSP_CAPTURE'], '/run/call.dsp')

    def test_the_diagnostic_capture_follows_the_per_call_prefix(self):
        import v34_diagnostic
        with tempfile.TemporaryDirectory() as root:
            os.environ['EL_MODEM_DSP_CAPTURE'] = root + '/call.dsp'
            modem_dce._per_call_capture_paths(SimpleNamespace(stem=root + '/call.originate-chain.T1'))
            with mock.patch.object(v34_diagnostic, 'DspCapture', side_effect=lambda prefix, engine: prefix):
                self.assertEqual(v34_diagnostic.configured(object()), root + '/call.originate-chain.T1.dsp')



class V34EvidenceFileTests(unittest.TestCase):
    class Engine:
        def __init__(self):
            self.sink = None

        def set_v34_event_sink(self, sink):
            self.sink = sink

    def session(self, stem):
        cls = modem_dce.OnlineAudioSession
        obj = cls.__new__(cls)
        obj._call_stem = stem
        obj._v22 = self.Engine()
        return obj

    def test_records_from_the_hook_land_in_the_call_file(self):
        import json
        with tempfile.TemporaryDirectory() as root:
            obj = self.session(root + '/call.originate-chain.T1')
            obj._install_v34_evidence()
            self.assertIsNotNone(obj._v22.sink)
            obj._v22.sink({'schema_version': 1, 'event': 'MP', 'details': {'crc_ok': True, 'fields': {'rate': 0}}})
            obj._v22.sink({'schema_version': 1, 'event': 'semantic', 'details': {'text': 'INFO0c'}})
            obj._write_v34_evidence()
            lines = [json.loads(l) for l in open(root + '/call.originate-chain.T1.v34events.jsonl')]
            self.assertEqual([l['event'] for l in lines], ['MP', 'semantic'])
            self.assertIn('arrival_monotonic', lines[0])
            self.assertEqual(lines[0]['details']['fields']['rate'], 0)

    def test_an_unrecorded_call_installs_nothing(self):
        obj = self.session(None)
        obj._install_v34_evidence()
        self.assertIsNone(obj._v22.sink)
        obj._write_v34_evidence()            # no file, no error

    def test_the_record_cap_counts_what_it_drops(self):
        import json
        with tempfile.TemporaryDirectory() as root:
            obj = self.session(root + '/s')
            obj.V34_EVIDENCE_MAX_RECORDS = 2
            obj._install_v34_evidence()
            for i in range(5):
                obj._v22.sink({'event': 'semantic', 'i': i})
            obj._write_v34_evidence()
            lines = [json.loads(l) for l in open(root + '/s.v34events.jsonl')]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[-1], {'event': 'capture-limit', 'dropped': 3})


if __name__ == '__main__':
    unittest.main()
