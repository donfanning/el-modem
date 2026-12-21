"""Phase 3: a false S/PP lock is a partial match acquired before the whole S/PP arrived; the retry must find the
real start (before the false lag, not after it) by requiring a clearly better correlation."""
import unittest

import numpy as np

import v34_rx
import v34_tx as tx
from v34_call import p3_relock_bar

BAUD, FC = 3428.5714285714284, 1959.1836734693877


def passband(n_lead=4000):
    seq = np.concatenate([tx.s_signal(128), tx.s_signal(16, True), tx.pp_signal(), tx.trn_symbols(700, "answer")[0]])
    bb = tx.qam_modulate(seq, BAUD, 0, 1, baseband=True)
    t = np.arange(len(bb)) / 8000
    sig = 2000 * np.real(bb * np.exp(2j * np.pi * FC * t))
    rng = np.random.default_rng(1)
    lead = 1000 * np.cos(2 * np.pi * 2400 * np.arange(n_lead) / 8000)           # tone A before S
    return np.concatenate([lead, sig]) + rng.normal(0, 20, n_lead + len(sig)), n_lead


class Phase3RelockTests(unittest.TestCase):
    def test_a_search_starting_inside_s_gives_only_a_weak_partial_lock(self):
        x, s0 = passband()
        whole = v34_rx.Phase3Rx(BAUD, FC, "answer").acquire(x, min_metric=0.3)
        part = v34_rx.Phase3Rx(BAUD, FC, "answer").acquire(x[s0 + 120:], min_metric=0.3)
        self.assertGreater(whole["metric"], 0.8)
        self.assertLess(part["metric"], whole["metric"] - 0.1)

    def test_the_raised_bar_rejects_the_partial_lock_and_keeps_the_real_one(self):
        x, s0 = passband()
        weak = v34_rx.Phase3Rx(BAUD, FC, "answer").acquire(x[s0 + 120:], min_metric=0.3)["metric"]
        bar = p3_relock_bar(weak)                              # what _phase3_rx asks for after a false lock
        self.assertAlmostEqual(bar, weak + 0.1)
        self.assertIsNone(v34_rx.Phase3Rx(BAUD, FC, "answer").acquire(x[s0 + 120:], min_metric=bar))
        got = v34_rx.Phase3Rx(BAUD, FC, "answer").acquire(x, min_metric=bar)
        self.assertIsNotNone(got)
        self.assertLess(abs(got["lag"] - s0), 40)


    def test_the_bar_after_a_strong_lock_stays_reachable(self):
        for lock in (0.9, 0.954, 0.99):
            self.assertLess(p3_relock_bar(lock), 1.0)
            self.assertGreater(p3_relock_bar(lock), lock)


if __name__ == "__main__":
    unittest.main()
