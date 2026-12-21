#!/usr/bin/env python3
"""smoke.offline must not pass a requested real-time gate without the gate's own evidence."""
import json
import subprocess
import unittest
from unittest import mock

import smoke

LEGACY = dict(status='PASS', payload_requested=True, gates=[])
LOAD = dict(blocks=500, worst_block_ms=12.0, peak_load=0.3, mean_load=0.25)
GATED = dict(LEGACY, realtime_gate=True,
             realtime_cold=dict(gate='realtime_cold', realtime=dict(caller=LOAD, answerer=LOAD),
                                rate_controllers_attached=[True, True]))


def completed(report):
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(report), stderr='')


class RealtimeGateSmokeTests(unittest.TestCase):
    def test_a_legacy_pass_without_gate_evidence_is_rejected(self):
        with mock.patch.object(smoke.subprocess, 'run', return_value=completed(LEGACY)):
            with self.assertRaisesRegex(RuntimeError, 'no gate evidence'):
                smoke.offline('el-modem', realtime_gate=True)

    def test_missing_side_or_controller_is_rejected(self):
        one_side = json.loads(json.dumps(GATED)); one_side['realtime_cold']['realtime'].pop('answerer')
        unattached = json.loads(json.dumps(GATED)); unattached['realtime_cold']['rate_controllers_attached'] = [True, False]
        for report in (one_side, unattached):
            with mock.patch.object(smoke.subprocess, 'run', return_value=completed(report)):
                with self.assertRaisesRegex(RuntimeError, 'no gate evidence'):
                    smoke.offline('el-modem', realtime_gate=True)

    def test_gate_evidence_passes_and_the_environment_switch_is_set(self):
        with mock.patch.object(smoke.subprocess, 'run', return_value=completed(GATED)) as run:
            self.assertEqual(smoke.offline('el-modem', realtime_gate=True), GATED)
        self.assertEqual(run.call_args.kwargs['env']['EL_MODEM_REALTIME_GATE'], '1')

    def test_factories_only_cannot_request_the_gate(self):
        with self.assertRaisesRegex(ValueError, 'needs the payload'):
            smoke.offline('el-modem', payload=False, realtime_gate=True)

    def test_ordinary_smoke_is_unchanged(self):
        with mock.patch.object(smoke.subprocess, 'run', return_value=completed(LEGACY)) as run:
            self.assertEqual(smoke.offline('el-modem'), LEGACY)
        self.assertEqual(run.call_args.kwargs['env']['EL_MODEM_REALTIME_GATE'], '0')


if __name__ == '__main__':
    unittest.main()
