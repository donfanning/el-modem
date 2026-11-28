"""Phase 4 that breaks after the answerer's MP (its MP'/E never decodes) retrains instead of sitting out the
connect timeout."""
from __future__ import annotations

import unittest

import numpy as np


def silence() -> bytes:
    return np.zeros(160, dtype="<i2").tobytes()


class Phase4StallTests(unittest.TestCase):
    def modem(self):
        from v34_modem import V34Modem
        return V34Modem(data_rate=4800, with_v8=False)

    def stall(self, m):
        m.caller.p4_stalled = "answerer MP stream stopped decoding after 33 frames without MP' or E (0.50 s)"
        m.feed_pcm(silence())

    def test_a_stall_retrains_with_a_fresh_caller(self):
        m = self.modem()
        old = m.caller
        self.stall(m)
        self.assertIsNot(m.caller, old)
        self.assertTrue(m._retraining)
        self.assertNotEqual(m.state, "failed")
        self.assertTrue(any("without MP' or E" in t and "retrain 1/2" in t for _, t in m.events), m.events)

    def test_a_stall_inside_a_retrain_still_retrains(self):
        m = self.modem()
        m._retraining = True                                             # where a broken phase 4 happens live
        old = m.caller
        self.stall(m)
        self.assertIsNot(m.caller, old)

    def test_stalls_share_the_retrain_budget(self):
        m = self.modem()
        for _ in range(2):
            self.stall(m)
        self.stall(m)
        self.assertEqual(m.state, "failed")
        self.assertIn("after 2 retrains", m.failed_reason)


class CallerStallDetectionTests(unittest.TestCase):
    BAUD = 3428.5714285714284

    def reason(self, **kw):
        from v34_call import p4_stall_reason
        args = dict(got_ack=False, e_sent=False, b1_seen=False, idle_samples=0, baud=self.BAUD, rtd_samples=None,
                    frames=33)
        args.update(kw)
        return p4_stall_reason(**args)

    def test_a_stream_that_stops_after_mp_is_a_stall(self):
        self.assertIsNone(self.reason(idle_samples=3000))
        self.assertIn("without MP' or E", self.reason(idle_samples=6000))

    def test_after_our_e_a_missing_answerer_e_and_b1_is_a_stall_a_round_trip_later(self):
        # answerer's E lost under noise: without this the caller waited out the 45 s connect timeout
        self.assertIsNone(self.reason(got_ack=True, e_sent=True, idle_samples=6000, rtd_samples=2400))
        self.assertIn("without E/B1", self.reason(got_ack=True, e_sent=True, idle_samples=9000, rtd_samples=2400))

    def test_progress_after_the_ack_is_not_a_stall(self):
        self.assertIsNone(self.reason(got_ack=True, e_sent=True, b1_seen=True, idle_samples=100000))
        self.assertIsNone(self.reason(got_ack=True, e_sent=False, idle_samples=100000))   # our E is about to go

if __name__ == "__main__":
    unittest.main()
