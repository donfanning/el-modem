"""A phase hit without L1 must not leave a recovered probe using stale RTT."""
import unittest
from unittest.mock import patch
import numpy as np
import v34_call as v


class RangingTests(unittest.TestCase):
    def test_false_reversal_then_real_l1_commits_one_consistent_origin(self):
        c=v.V34Caller();c.info0a={};c.stage='probing'
        c._b_reversal_rx=1000;c.probe_start=2000;c.rtd_samples=680
        c.a_reversals=[500,2000,3000];c.rx_t=4500
        c._rx=np.zeros(4500)
        with patch.object(v.vi.InfoDemodulator,'decode',return_value=[]):c._probing()
        self.assertEqual(c.probe_start,3000)
        self.assertEqual(c.rtd_samples,680)  # still provisional, no L1
        # An actual multitone probe follows the later candidate, after 10 ms.
        probe=v.probing_signal(.16,2000)
        c._rx=np.r_[np.zeros(3080),probe,v.probing_signal(.4,1000)]
        c.rx_t=len(c._rx)
        c._probing()
        self.assertTrue(c._ranging_confirmed)
        self.assertEqual(c._ranging_reversal_rx,3000)
        self.assertEqual(c.rtd_samples,1680)
        self.assertEqual(c.stage,'toneB2')
        self.assertFalse(c.l_started)
        # Recovery deadline remains reversal + 900ms + corrected RTT,
        # not entry to toneB2 or the time confirmation finished.
        deadline=3000+7200+1680
        c.rx_t=deadline-1;c._toneB2();self.assertIsNone(c.b2_reversal_t)
        c.rx_t=deadline;c._toneB2();self.assertIsNotNone(c.b2_reversal_t)
        c._do_b2_reversal();c._start_l()
        self.assertTrue(c.l_started)
        with patch.object(c,'_own_probe_echo',return_value=None):c._finish_l2()
        self.assertEqual(c.stage,'info1c_sent')
        self.assertGreater(c.info1c_sent_t,c.b2_reversal_t)

    def test_retry_count_stays_bounded_without_probe(self):
        c=v.V34Caller();c.info0a={};c.stage='probing'
        c.probe_start=1000;c.rx_t=12000;c._rx=np.zeros(12000)
        c.a_reversals=[500,1000,2000,3000,4000,5000,6000]
        with patch.object(v.vi.InfoDemodulator,'decode',return_value=[]):
            for _ in range(8):c._probing()
        self.assertEqual(c._probe_retries,3)
        self.assertIsNone(c.l1_start)

    def test_no_l1_within_2000_ms_of_our_b_reversal_restarts_ranging(self):
        # 11.2.2.1.3: a reversal L1 does not follow is not the second one; its 2000 ms bound still runs.
        c=v.V34Caller();c.info0a={};c.stage='probing'
        c._b_reversal_rx=1000;c.probe_start=2000;c.rtd_samples=680
        c.a_reversals=[500,2000];c._rx=np.r_[np.zeros(2000),np.full(16000,100.0)]
        sent=[]
        with patch.object(v.vi.InfoDemodulator,'decode',return_value=[]),\
             patch.object(c,'_send_info0',side_effect=lambda ack:sent.append(ack)):
            c.rx_t=1000+2*v.FS-1;c._probing()
            self.assertEqual(c.stage,'probing');self.assertEqual(sent,[])
            c.rx_t=1000+2*v.FS;c._probing()
        self.assertEqual(c.stage,'info0_ack');self.assertEqual(sent,[1])
        self.assertEqual(c.a_reversals,[]);self.assertIsNone(c._b_reversal_rx)
        self.assertIsNone(c.l1_start)
