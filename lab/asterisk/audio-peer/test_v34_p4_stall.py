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


class StartUpCleardownTests(unittest.TestCase):
    """An MP with zero in both directions and an empty mask, in the start-up (Capitol City, every call since 2026-12-08):
    the far end ends the call (11.7). It was reported as a training that failed."""
    GOODBYE = dict(type=1, max_c2a=0, max_a2c=0, aux=0, trellis=2, nonlinear=1, shaping=1, ack=1, mask=0, asym=1,
                   precoder=[0] * 6)

    OFFER = {**GOODBYE, "max_c2a": 12, "max_a2c": 12, "mask": 16383}

    def test_only_zero_both_ways_is_the_far_ends_goodbye(self):
        from v34_negotiation import is_cleardown
        self.assertTrue(is_cleardown(self.GOODBYE))
        for mp in (None, self.OFFER, {**self.GOODBYE, "max_c2a": 12}, {**self.GOODBYE, "max_a2c": 12}):
            self.assertFalse(is_cleardown(mp))

    def test_a_goodbye_comes_before_every_offer(self):
        from v34_negotiation import final_mp
        plain = {**self.GOODBYE, "ack": 0}
        self.assertEqual(final_mp([self.OFFER, plain]), plain)
        self.assertEqual(final_mp([plain, self.OFFER, "E"]), plain)

    def read_it(self, core, module, step, frames, agreed):
        """The core's own phase 4, with a receiver that has just read these frames; `agreed`: the offer it had already
        accepted and answered with its E."""
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        core.call_baud = core.ans_baud = 24000 / 7
        core.call_fc = core.ans_fc = 1959.0
        core._rx, core.rx_t, core._p4_last, core._p4_since, core.info0c = np.zeros(4000), 4000, 0, 0, None
        core._p4R, core._p4_x0 = NS(update_baseband=lambda x: x), 0
        core._p4rcv = NS(feed=lambda *a, **k: None, frames=[dict(f) for f in frames], trn_end=600, idx=[0] * 900,
                         b1_symbol=None, eq=NS(slips=0))
        core._p4_mp_ready, core.e_sent = True, agreed is not None
        core.mp_ans = core.mp_call = agreed
        with patch.object(module, "follow_echo_in_phase4"), patch("v34_evidence.phase4_state"):
            step()

    def test_both_roles_end_the_call_with_that_reason_and_no_retrain(self):
        for frames, agreed in (([self.GOODBYE], None),
                               ([self.OFFER, {**self.GOODBYE, "ack": 0}], None),        # the offer was acknowledged
                               ([self.OFFER, self.GOODBYE], dict(self.OFFER))):         # after our E
            with self.subTest(frames=len(frames), after_e=agreed is not None):
                self.both_roles(frames, agreed)

    def both_roles(self, frames, agreed):
        from types import SimpleNamespace as NS
        import v34_ans
        import v34_call
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        m = V34Modem(data_rate=33600, with_v8=False)
        m.caller.stage = "p4_trn"
        self.read_it(m.caller, v34_call, m.caller._phase4_rx, frames, agreed)
        self.ends(m, m.caller)
        self.assertTrue(m.training_failed)              # the other modulations the far end offers are still named
        a = V34AnswerModem(data_rate=33600, with_v8=False)
        a.answerer.stage, a.answerer._p4_state, a.answerer._p3 = "p4", "mp", dict(x0=0, R=NS(update_baseband=lambda x: x), rcv=NS())
        self.read_it(a.answerer, v34_ans, a.answerer._p4_poll, frames, agreed)
        self.ends(a, a.answerer)

    def ends(self, m, core):
        self.assertEqual(core.stage, "failed")
        m.feed_pcm(silence())
        self.assertEqual((m.state, m.failure_kind), ("failed", "startup-cleardown"))
        self.assertIn("far end ended the call", m.failed_reason)
        self.assertEqual(m._retrains, 0)


class NoCommonRateTests(unittest.TestCase):
    """Two valid MPs that leave no rate both ends permit (Domain of the Unknown 2026-12-26: we offered at most 9600
    after our echo had moved, it allowed 33600 only)."""
    OURS = dict(max_c2a=14, max_a2c=4, mask=16383, asym=1)
    THEIRS = dict(max_c2a=12, max_a2c=14, mask=8192, asym=1)

    def apart(self, **theirs):
        import v34_negotiation
        with self.assertRaises(v34_negotiation.NoCommonRate) as caught:
            v34_negotiation.resolve(self.OURS, {**self.THEIRS, **theirs}, "call", 3428.57, 3428.57)
        return caught.exception

    def caller(self):
        from v34_modem import V34Modem
        m = V34Modem(data_rate=33600, with_v8=False)

        def fail(offers):
            m.caller.p4_stalled, m.caller.rates_apart = str(offers), offers.offers
            m.feed_pcm(silence())
        return m, fail, lambda: m.caller

    def answerer(self):
        from v34_answer_modem import V34AnswerModem
        m = V34AnswerModem(data_rate=33600, with_v8=False)

        def fail(offers):
            m.answerer.info0c = dict(rate3429=1)
            m.answerer.failed_reason, m.answerer.b1_failed = str(offers), True
            m.answerer.rates_apart = offers.offers
            m.feed_pcm(silence())
        return m, fail, lambda: m.answerer

    def test_the_reason_says_what_each_end_allows(self):
        text = str(self.apart())
        self.assertIn('we allow at most 33600 to the answerer, 9600 to the caller', text)
        self.assertIn('the far end at most 28800 to the answerer, 33600 to the caller, of [33600]', text)

    def test_both_ends_measure_again(self):
        for role in (self.caller, self.answerer):
            with self.subTest(role=role.__name__):
                m, fail, core = role()
                before = core()
                fail(self.apart())
                self.assertIsNot(core(), before)
                self.assertTrue(m._retraining)
                self.assertNotEqual(m.state, 'failed')

    def test_the_same_offers_again_end_the_call_and_others_do_not(self):
        for role in (self.caller, self.answerer):
            for second, state in ((self.apart(), 'failed'), (self.apart(max_c2a=11), None)):
                with self.subTest(role=role.__name__, second=second.offers):
                    m, fail, _ = role()
                    fail(self.apart())
                    fail(second)
                    self.assertEqual(m.state == 'failed', state == 'failed', m.events)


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
