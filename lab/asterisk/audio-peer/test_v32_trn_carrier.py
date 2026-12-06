#!/usr/bin/env python3
"""The carrier loop that runs on the known TRN symbols while the equaliser trains (v32_stream._train_known)."""

import cmath
import math
import unittest

from v32_caller import GPA
from v32_rx import expected_trn
from v32_stream import BAUD, V32Modem

LEAD = 40                       # symbols of silence before TRN, so the first window lies inside the buffer
SYMBOLS = 2000


def _train(df_hz: float, **env):
    """Train a caller's equaliser on the answerer's TRN arriving ``df_hz`` off the carrier the locator corrected
    for, through a mildly dispersive channel; returns the modem once its training has run SYMBOLS symbols."""
    m = V32Modem(use_v8=False, echo=False)
    for k, v in env.items():
        setattr(m, k, v)
    trn = [0j] * LEAD + expected_trn(SYMBOLS + 100, GPA) + [0j] * 40
    u = []
    for k, s in enumerate(trn):
        prev = trn[k - 1] if k else 0j
        nxt = trn[k + 1] if k + 1 < len(trn) else 0j
        u += [s + 0.25 * prev, 0.5 * (s + nxt) + 0.1 * prev]
    step = 2 * math.pi * df_hz / (2 * BAUD)
    m.u = [z * cmath.exp(1j * step * i) for i, z in enumerate(u)]
    m.ubase = 0
    m._s0 = m._k = LEAD
    m._ph = 0
    m._reset_training_error()
    m._rx_mode = "train1"
    m._train_known(GPA, SYMBOLS, "dd1")
    return m


class TrainingCarrierLoopTests(unittest.TestCase):
    def test_loop_measures_the_offset_the_locator_left(self):
        # V.56bis 7a/8a: the locator's estimate was 0.4 Hz out; the loop must find what is left, either sign
        for df in (0.4, -0.4, -1.0):
            m = _train(df)
            self.assertAlmostEqual(m._trn_freq * BAUD / (2 * math.pi), df, delta=0.05)

    def test_data_mode_starts_from_the_loops_phase_and_frequency(self):
        m = _train(0.4)
        self.assertEqual(m._rx_mode, "dd")
        self.assertEqual((m._ph_acc, m._freq), (m._trn_ph, m._trn_freq))

    def test_training_error_with_an_offset_left_matches_none_left(self):
        clean = _train(0.0)._tmse
        self.assertLess(_train(0.4)._tmse, 2 * clean + 0.02)

    def test_without_the_loop_the_equaliser_cannot_follow_the_offset(self):
        # what 7a and 8a did: an equaliser left to chase a 0.4 Hz rotation alone ends training far from converged
        clean = _train(0.0, _trn_pll_kp=0.0, _trn_pll_ki=0.0)._tmse
        self.assertGreater(_train(0.4, _trn_pll_kp=0.0, _trn_pll_ki=0.0)._tmse, 20 * clean)


if __name__ == "__main__":
    unittest.main()
