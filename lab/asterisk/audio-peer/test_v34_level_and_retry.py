"""V.34 transmit level (V.2 2.3), the retry on 4 points after an undecodable 16-point MP, and the answerer hearing a
caller retrain during training."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

import v34_call
import v34_tx
from v34_answer_modem import V34AnswerModem
from v34_modem import V34Modem


def dbm0(rms):
    return 20 * math.log10(rms / v34_tx.ZERO_DBM0_RMS)


class LevelTests(unittest.TestCase):
    def test_the_nominal_level_is_under_the_v2_cap_with_margin(self):
        self.assertAlmostEqual(dbm0(v34_tx.NOMINAL_TX_RMS), -13.5, places=6)
        self.assertLess(dbm0(v34_tx.NOMINAL_TX_RMS), -13.0)            # V.2 2.3(i): mean power <= -13 dBm0

    def test_zero_dbm0_is_the_g711_reference(self):
        self.assertAlmostEqual(v34_tx.ZERO_DBM0_RMS, 16141, delta=1)    # full-scale sine = +3.14 dBm0

    def test_the_engines_transmit_at_it_by_default(self):
        self.assertAlmostEqual(V34Modem().caller.rms, v34_tx.NOMINAL_TX_RMS)
        self.assertAlmostEqual(V34AnswerModem().answerer.rms, v34_tx.NOMINAL_TX_RMS)

    def test_a_tone_at_the_nominal_level_stays_inside_the_peak_limit(self):
        # V.2 2.3(ii): instantaneous power no more than a 0 dBm0 sine (peak sqrt(2) x 16141)
        self.assertLess(v34_tx.NOMINAL_TX_RMS * math.sqrt(2) * 4, v34_tx.ZERO_DBM0_RMS * math.sqrt(2))


class FourPointRetryTests(unittest.TestCase):
    def test_the_choice_keeps_4_points_once_16_failed_in_the_call(self):
        c = V34Modem().caller
        c._rx_p4_c, c._rx_p4_max, c._p3_mse = 16, 4, 0.004
        c._choose_rx_p4_constellation()
        self.assertEqual(c._rx_p4_c, 4)

    def test_a_good_phase_3_still_asks_for_16_without_that_history(self):
        c = V34Modem().caller
        c._rx_p4_c, c._p3_mse = 16, 0.004
        c._choose_rx_p4_constellation()
        self.assertEqual(c._rx_p4_c, 16)

    def test_a_fresh_caller_inherits_the_4_point_limit(self):
        m = V34Modem()
        m.caller._rx_p4_max = 4
        self.assertEqual(m._new_caller()._rx_p4_max, 4)
        m2 = V34Modem()
        self.assertFalse(hasattr(m2._new_caller(), "_rx_p4_max"))


class AnswererHearsTrainingRetrainTests(unittest.TestCase):
    def may(self, connected, retraining, stage):
        m = SimpleNamespace(connected=connected, _retraining=retraining, answerer=SimpleNamespace(stage=stage),
                            TRAINING_STAGES=V34AnswerModem.TRAINING_STAGES,
                            AWAITING_CALLER_STAGES=V34AnswerModem.AWAITING_CALLER_STAGES)
        return V34AnswerModem._caller_may_retrain(m)

    def test_tone_b_is_listened_for_in_phase_3_and_4(self):
        for stage in ("p3_tx", "p4"):
            self.assertTrue(self.may(False, False, stage), stage)       # before the first connect
            self.assertTrue(self.may(True, True, stage), stage)         # inside a retrain

    def test_not_before_phase_3(self):
        for stage in ("probe_rx", "wait_info1c", "info1a_tx", "l_tx"):
            self.assertFalse(self.may(False, False, stage), stage)

    def test_connected_data_mode_still_listens(self):
        self.assertTrue(self.may(True, False, "data"))

    def test_after_our_b1_before_the_callers_it_listens(self):
        # a forced-stall probe: the caller's MP'/E lost, it stalls and sends tone B after our E/B1.
        self.assertTrue(self.may(False, False, "data"))                 # before the first connect
        self.assertTrue(self.may(True, True, "data"))                   # inside a retrain, same window

if __name__ == "__main__":
    unittest.main()
