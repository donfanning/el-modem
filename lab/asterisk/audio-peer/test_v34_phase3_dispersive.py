"""Phase-3 receive on dispersive / offset lines (V.56bis 7a/8a): TRN-end false bursts, carrier-offset
correction, fit-driven trainer widening, and the probed envelope-delay measure."""
import math
import unittest

import numpy as np

import v34_tx as tx
import v34_rx
from v34_call import channel_delay_spread

BAUD, FC = 3428.5714285714284, 1959.1836734693877


def phase3_audio(fc_offset=0.0, n_trn=1200, role="call", lead=400):
    trn, _ = tx.trn_symbols(n_trn, role)
    sy = np.concatenate([tx.s_signal(128), tx.s_signal(16, True), tx.pp_signal() * math.sqrt(2), trn])
    x = tx.qam_modulate(sy, BAUD, FC + fc_offset, 1000.0)
    return np.concatenate([np.zeros(lead), x, np.zeros(400)])


def trained(x, role="call"):
    r = v34_rx.Phase3Rx(BAUD, FC, role)
    self_got = r.acquire(x, search=2000)
    assert self_got is not None
    r._z = r.update_baseband(x)
    return r


class CarrierOffsetTests(unittest.TestCase):
    def test_offset_is_measured_and_removed(self):
        # 1.5 Hz is ~150 degrees over PP + 700 TRN: the static fit fails under both scramblers, which also
        # leaves the losing polynomial's taps in place unless the winner is refitted first.
        r = trained(phase3_audio(1.5))
        mse, role = r.train_trn_auto()
        self.assertEqual(role, "call")
        self.assertAlmostEqual(getattr(r, "carrier_offset_hz", 0.0), 1.5, delta=0.15)
        self.assertLess(mse, 0.05)

    def test_clean_line_keeps_its_carrier(self):
        r = trained(phase3_audio(0.0))
        mse, role = r.train_trn_auto()
        self.assertEqual(role, "call")
        self.assertLess(mse, 0.03)
        self.assertFalse(hasattr(r, "carrier_offset_hz"))
        self.assertEqual(r.fc, FC)

    def test_widening_is_not_used_on_a_clean_fit(self):
        r = trained(phase3_audio(0.0))
        mse, role, span = r.train_trn_widening(40)
        self.assertEqual(span, 12)
        self.assertLess(mse, 0.03)


class TrnEndTests(unittest.TestCase):
    def test_change_point_finds_the_trn_end(self):
        rng = np.random.default_rng(3)
        m = np.concatenate([(rng.random(1000) < 0.02), (rng.random(300) < 0.75)]).astype(int)
        self.assertLessEqual(abs(v34_rx.trn_change_point(m, 0, len(m)) - 1000), 4)

    def test_error_burst_inside_trn_is_not_taken_as_its_end(self):
        """Sparse errors make a mid-TRN burst end the longest clean run; TRN agreement after it must re-arm."""
        role = "answer"
        sc = tx.Scrambler(role)
        expected = []
        for _ in range(3400):
            i1, i2 = sc.step(1), sc.step(1)
            expected.append(2 * i2 + i1)
        rng = np.random.default_rng(5)
        rot = []
        for n, e in enumerate(expected):
            if n < 3000:
                bad = (n % 60 == 59) or 1150 <= n < 1162      # sparse errors, one burst at 1150
                if 950 <= n < 1150:
                    bad = False                               # the longest clean run ends at the burst
            else:
                bad = rng.random() < 0.75                     # past TRN: not the TRN sequence
            rot.append((e + (1 + int(rng.integers(3)))) % 4 if bad else e)

        class Eq:
            _step_profile = None
            def __init__(self): self.k = 0
            def available(self): return len(rot)
            def step(self, decide=None):
                y = tx.P0 * np.exp(-1j * math.pi / 2 * rot[self.k]); self.k += 1
                return y

        rcv = v34_rx.Phase3Receiver.__new__(v34_rx.Phase3Receiver)
        rcv.eq, rcv.k_trn, rcv.role = Eq(), 432, role
        rcv.idx, rcv._idx_np, rcv.sc, rcv.mismatch = [], np.empty(1024, dtype=np.int64), tx.Scrambler(role), []
        rcv._trn_end_tracker, rcv.j, rcv._end_est = v34_rx.TrnEndTracker(), None, None
        rcv._false_ends, rcv._min_end = 0, 0
        rcv.feed()
        self.assertGreaterEqual(rcv._false_ends, 1)
        self.assertLessEqual(abs(rcv._end_est - 3000), 6)


class DelaySpreadTests(unittest.TestCase):
    freqs = [150.0 * k for k in range(2, 26)]

    def test_flat_and_pure_delay_have_no_distortion(self):
        self.assertAlmostEqual(channel_delay_spread({f: 1 + 0j for f in self.freqs}), 0.0, places=9)
        d = {f: np.exp(-2j * math.pi * f * 0.0021) for f in self.freqs}
        self.assertAlmostEqual(channel_delay_spread(d), 0.0, places=6)

    def test_quadratic_phase_gives_its_group_delay_range(self):
        # group delay tau(f) = a (f - 1800)^2: range over the band from the tone grid's midpoints
        a = 3e-3 / 1650 ** 2
        ch = {f: np.exp(-2j * math.pi * a * (f - 1800) ** 3 / 3) for f in self.freqs}
        mids = [(f1 + f2) / 2 for f1, f2 in zip(self.freqs, self.freqs[1:])]
        want = max(a * (m - 1800) ** 2 for m in mids) - min(a * (m - 1800) ** 2 for m in mids)
        self.assertAlmostEqual(channel_delay_spread(ch), want, delta=0.05e-3)

    def test_weak_tones_are_ignored(self):
        ch = {f: (1.0 if 600 <= f <= 3000 else 0.05) * np.exp(-2j * math.pi * f * (0.004 if f > 3000 else 0.0))
              for f in self.freqs}
        self.assertAlmostEqual(channel_delay_spread(ch), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
