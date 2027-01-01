"""Offline startup ordering checks; no transport or timing qualification."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import modem_dce


class ResidentPreparationTests(unittest.TestCase):
    def run_main(self, args, preimport, serve):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(sys, 'argv', ['modem_dce.py', *args]), \
                mock.patch.object(modem_dce, 'preimport_v34_modules', preimport), \
                mock.patch.object(modem_dce, 'run_pty', serve), \
                mock.patch.object(modem_dce.signal, 'signal'):
            modem_dce.main()

    def test_preparation_finishes_before_serving_dte(self):
        events = []
        self.run_main(['--v34-preimport'],
                      lambda: events.append(('prepared', os.getpid())),
                      lambda *a, **kw: events.append(('serve', os.getpid())))
        self.assertEqual(events, [('prepared', os.getpid()), ('serve', os.getpid())])

    def test_failed_preparation_never_serves_dte(self):
        serve = mock.Mock()
        with self.assertRaisesRegex(ImportError, 'missing dependency'):
            self.run_main(['--v34-preimport'],
                          mock.Mock(side_effect=ImportError('missing dependency')), serve)
        serve.assert_not_called()

    def test_runner_environment_prepares_resident_process(self):
        events = []
        with mock.patch.dict(os.environ, {'V34_PREIMPORT': '1'}, clear=True), \
                mock.patch.object(sys, 'argv', ['modem_dce.py']), \
                mock.patch.object(modem_dce, 'preimport_v34_modules',
                                  lambda: events.append('prepared')), \
                mock.patch.object(modem_dce, 'run_pty',
                                  lambda *a, **kw: events.append('serve')), \
                mock.patch.object(modem_dce.signal, 'signal'):
            modem_dce.main()
        self.assertEqual(events, ['prepared', 'serve'])

    def test_missing_requested_arithmetic_backend_never_opens_dte(self):
        serve=mock.Mock()
        with mock.patch.dict(os.environ, {'V34_EQUALIZER_BACKEND':'rust'}, clear=True), \
                mock.patch.dict(sys.modules, {'el_modem_dsp':None}), \
                mock.patch.object(sys,'argv',['modem_dce.py']), \
                mock.patch.object(modem_dce,'run_pty',serve):
            with self.assertRaises(ImportError):modem_dce.main()
        serve.assert_not_called()

    def test_arithmetic_warmup_precedes_dte(self):
        events=[]
        with mock.patch('v34_equalizer_backend.warmup',side_effect=lambda:events.append('arithmetic')):
            self.run_main([],lambda:None,lambda *a,**kw:events.append('serve'))
        self.assertEqual(events,['arithmetic','serve'])

    def test_separate_self_test_does_not_run_resident_preparation(self):
        prepare, serve = mock.Mock(), mock.Mock()
        with mock.patch('modem_selftest.run', return_value={'status': 'PASS'}), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as exit_result:
                self.run_main(['--self-test', '--v34-preimport'], prepare, serve)
        self.assertEqual(exit_result.exception.code, 0)
        prepare.assert_not_called()
        serve.assert_not_called()



class PreimportTests(unittest.TestCase):
    def test_the_v92_digital_session_loads_before_media(self):
        # v90_dce_factory imports it when the answerer commits to V.92 PCM; cold, that import was 86 ms of CPU on
        # the RTP thread (the >40 ms step in every V.92 split-gate run, 2026-11-27).
        import sys
        modem_dce.preimport_v34_modules()
        for name in ('v92_digital_session', 'v92_info', 'v92_equaliser'):
            self.assertIn(name, sys.modules)

    def test_the_line_modes_load_and_build_their_tables_before_media(self):
        # Choosing V.22 or V.32 imported the mode and built its filters on the RTP thread: up to 38 ms (2026-12-30).
        # In a process of its own: here the other tests have imported everything already.
        import subprocess
        code = """
import sys, modem_dce
modem_dce.preimport_v34_modules()
before = set(sys.modules)
import v32_stream
from v32_caller import V32CallerTx, rrc_pulse
from v32_stream import _low_pass_table
from v32_answer import V32Answerer
from v22 import V22Modem
from v23 import V23Modem
import bell103_engine
tables = rrc_pulse.cache_info().misses, _low_pass_table.cache_info().misses
v32_stream.V32Modem(), V32Answerer(), V22Modem(calling_party=True)
print(sorted(set(sys.modules) - before))
print((rrc_pulse.cache_info().misses, _low_pass_table.cache_info().misses) == tables)
"""
        path = [name for name in sys.path if name]
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120,
                             env={**os.environ, 'PYTHONPATH': os.pathsep.join(path)}, cwd=os.path.dirname(modem_dce.__file__))
        self.assertEqual(out.stdout.split('\n')[:2], ['[]', 'True'], out.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
