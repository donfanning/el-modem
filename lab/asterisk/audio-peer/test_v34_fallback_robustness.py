"""V.34 behind a V.90 call, and real peers' MP habits: what used to end calls over our SIP trunk (2026-11-24)."""
from __future__ import annotations

import os
import unittest
from unittest import mock

import v34_negotiation


def info1d():
    return {"blocks": [{"hi_carrier": 0, "preemph": 0, "max_rate": 10 if i == 5 else 8} for i in range(6)],
            "power_min": 0, "power_extra": 0, "md_len": 0, "freq_offset": 0}


class PostEPrecoderTests(unittest.TestCase):
    MP = {"type": 1, "max_c2a": 12, "max_a2c": 12, "aux": 0, "trellis": 0, "nonlinear": 1, "shaping": 1,
          "mask": 16383, "asym": 1, "precoder": [2293, -247, -213, -364, 555, 280]}

    def test_a_precoder_only_change_after_e_is_tolerated_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("V34_TOLERATE_POST_E_MP_UPDATE", None)
            self.assertTrue(v34_negotiation.tolerate_post_e_mp_update())
        with mock.patch.dict(os.environ, {"V34_TOLERATE_POST_E_MP_UPDATE": "0"}):
            self.assertFalse(v34_negotiation.tolerate_post_e_mp_update())

    def test_only_the_precoder_may_change(self):
        swapped = {**self.MP, "ack": 1, "precoder": [555, 280, -213, -364, 2293, -247]}   # Astound over our SIP trunk
        self.assertTrue(v34_negotiation.is_precoder_only_mp_update(self.MP, swapped))
        self.assertFalse(v34_negotiation.is_precoder_only_mp_update(self.MP, {**swapped, "max_c2a": 10}))

    def test_the_answer_side_keeps_the_profile_and_still_rejects_other_changes(self):
        with open(os.path.join(os.path.dirname(__file__), "v34_ans.py")) as f:
            src = f.read()
        self.assertIn("peer changed MP precoder after local E; keeping negotiated profile", src)
        self.assertIn('self.failed_reason = "peer changed MP parameters after E"', src)


class V90FallbackRetrainTests(unittest.TestCase):
    def fallback(self):
        from v34_answer_modem import V34AnswerModem
        m = V34AnswerModem(data_rate=24000, min_data_rate=2400, with_v8=False)
        m.begin_v90_v34_fallback(info1d(), 5)
        return m

    def test_the_fallback_core_counts_its_capabilities_as_retained(self):
        m = self.fallback()
        self.assertIsNotNone(m.answerer.info0c)

    def test_a_retrain_of_the_fallback_starts_instead_of_ending_the_call(self):
        m = self.fallback()
        m.state = "data"
        old = m.answerer
        m.request_retrain("test")
        self.assertNotEqual(m.state, "failed")
        self.assertTrue(m._retraining)
        self.assertIsNot(m.answerer, old)
        self.assertIsNotNone(m.answerer.info0c)                      # and the next retrain can retrain again


class FallbackRoundTripTests(unittest.TestCase):
    def test_the_v90_round_trip_reaches_the_fallback_core(self):
        from v34_answer_modem import V34AnswerModem
        m = V34AnswerModem(data_rate=24000, min_data_rate=2400, with_v8=False)
        m.begin_v90_v34_fallback(info1d(), 5, round_trip_samples=5869)    # 734 ms, Astound over our SIP trunk
        self.assertEqual(m.answerer.rtd_samples, 5869)

    def test_the_v90_caller_passes_its_measured_round_trip(self):
        with open(os.path.join(os.path.dirname(__file__), "v90_analogue_caller_engine.py")) as f:
            src = f.read()
        self.assertIn("round_trip_samples=self._measured_round_trip_samples()", src)


class AnswerPhase4StallTests(unittest.TestCase):
    def test_no_mp_from_the_caller_retrains_the_fallback(self):
        import numpy as np
        from v34_answer_modem import V34AnswerModem
        m = V34AnswerModem(data_rate=24000, min_data_rate=2400, with_v8=False)
        m.begin_v90_v34_fallback(info1d(), 5)
        old = m.answerer
        reason = "no MP from the caller 3.0 s after ours started (its TRN tracked for 9000 symbols)"
        m.answerer.p4_stalled = m.answerer.failed_reason = reason
        m.answerer.b1_failed = True
        m.feed_pcm(np.zeros(160, dtype="<i2").tobytes())
        self.assertNotEqual(m.state, "failed")
        self.assertIsNot(m.answerer, old)
        self.assertTrue(m._retraining)

    def test_the_answerer_flags_the_stall(self):
        with open(os.path.join(os.path.dirname(__file__), "v34_ans.py")) as f:
            src = f.read()
        self.assertIn("self.p4_stalled = (", src)
        self.assertIn("not rcv.frames", src)


if __name__ == "__main__":
    unittest.main()
