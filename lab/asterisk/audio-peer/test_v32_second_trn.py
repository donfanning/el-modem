#!/usr/bin/env python3
"""The answerer's second sequence and our own echo while it arrives (NIST ACTS, 2026-12-14: V.32bis 14400 offered,
7200 reached).

Two faults on our side, both visible in that call:
- The answerer restarts its transmitter for S, TRN, R3, so its carrier phase starts afresh against the taps trained on
  its first TRN. ACTS came back 171 degrees round; LMS shrank the reused taps while the phase loop turned, and the
  minimum 1280-symbol TRN ended before the equaliser had retrained. _train_known now measures the reused taps'
  complex gain on the known AC segment and removes it before adapting.
- _on_baseband corrected the far end's carrier offset before cancelling our echo, so our echo (on our own carrier)
  was spun at the far offset and the canceller chased the rotation: 2 dB where the echo path was static and
  cancellable to 30 dB. It now cancels first and derotates after.
"""
import cmath
import math
import random
import unittest

from v32_caller import GPA
from v32_rx import expected_trn
from v32_stream import BAUD, V32Modem

LEAD = 40
FIRST = 2000
SECOND = 1280                     # the minimum TRN an answerer may send


def _channel(symbols):
    """Two T/2 samples per symbol through a mildly dispersive channel (as test_v32_trn_carrier)."""
    u = []
    for k, s in enumerate(symbols):
        prev = symbols[k - 1] if k else 0j
        nxt = symbols[k + 1] if k + 1 < len(symbols) else 0j
        u += [s + 0.25 * prev, 0.5 * (s + nxt) + 0.1 * prev]
    return u


def _leg(m, gain, mode, acquire):
    rng = random.Random(5)
    n = FIRST if mode == "train1" else SECOND
    trn = expected_trn(n, GPA)
    after = [complex(rng.choice((-3, -1, 1, 3)), rng.choice((-3, -1, 1, 3))) for _ in range(600)]   # not TRN
    m.u = [gain * z for z in _channel([0j] * LEAD + trn + after + [0j] * 40)]
    m.ubase = 0
    m._s0 = m._k = LEAD
    m._ph = 0
    m._reset_training_error()
    m._rx_mode = mode
    m._train_acquire = acquire
    m._train_known(GPA, 7000, "dd")
    return m._trained_floor


def _second_leg_floor(acquire, gain=0.7 * cmath.exp(1j * math.radians(171))):
    m = V32Modem(use_v8=False, echo=False)
    first = _leg(m, 1.0, "train1", False)
    return first, _leg(m, gain, "train2", acquire), m


def _measured_angle(m):
    import re
    for e in m.events:
        hit = re.search(r"rescaled by measured gain [0-9.]+ at ([+-][0-9]+) degrees", str(e))
        if hit:
            return int(hit.group(1))
    raise AssertionError("no measured gain event")


class SecondTrnTests(unittest.TestCase):
    def test_restarted_transmitter_trains_to_the_first_legs_floor(self):
        first, second, m = _second_leg_floor(acquire=True)
        self.assertLess(second, 3 * first + 0.01, (first, second))
        self.assertAlmostEqual(_measured_angle(m), 171, delta=5)

    def test_without_the_measured_gain_the_minimum_trn_ends_untrained(self):
        first, second, _ = _second_leg_floor(acquire=False)
        _, fixed, _ = _second_leg_floor(acquire=True)
        self.assertGreater(second, 10 * fixed, (first, second, fixed))

    def test_an_unrotated_restart_is_left_as_it_was(self):
        first, second, m = _second_leg_floor(acquire=True, gain=1.0)
        self.assertLess(second, 3 * first + 0.01)
        self.assertAlmostEqual(_measured_angle(m), 0, delta=5)


class PairedConcealedSecondTrnTests(unittest.TestCase):
    """A paired call whose caller loses the start of the answerer's minimum second TRN to a concealed
    packet gap. The gain fit must ignore the concealed zeros: both payloads exact, no loss of sync."""

    def test_concealed_start_of_second_trn_keeps_both_payloads_exact(self):
        import v32_loop
        for ms in (90, 60):
            with self.subTest(concealed_ms=ms):
                caller, ans, got_c, got_a, _ = v32_loop.run(rate=14400, ans_trn=1280, use_v8=False, seconds=23,
                                                             drops_to_caller=((10.56, ms),))
                self.assertTrue(caller.connected and ans.connected, (caller.state, ans.state))
                self.assertEqual((caller.bit_rate, ans.bit_rate), (14400, 14400))
                self.assertEqual(sum(caller._retrain_counts[k] for k in ('local_started', 'peer_started',
                                                                         'automatic_started')), 0,
                                 caller._retrain_counts)
                self.assertEqual(got_c, b"answerer says hello\r\n")
                self.assertEqual(got_a, b"caller says hello\r\n")


class EchoBeforeCarrierCorrectionTests(unittest.TestCase):
    """_on_baseband with only our echo arriving (the answerer silent while we train) and a far-carrier correction in
    force, as after the first TRN located an offset."""

    def run_echo(self, df_hz, seconds=2.0):
        rng = random.Random(9)
        m = V32Modem(use_v8=False, echo=True)
        n = int(seconds * 2 * BAUD)
        delay = 2000
        m.ec.configure(delay - m.ec.L // 2)
        tx = [500 * complex(rng.choice((-1, 1)), rng.choice((-1, 1))) for _ in range(n)]
        path = [0.3, 0.6 + 0.2j, 0.1]
        m._echo_state, m._tx_started = "done", True
        m._echo_detected_delay = delay
        m._tx_tm0, m._txn = 0, 0                   # inside our training: the canceller adapts quickly
        m._tx_train_symbols = 10 ** 6
        m._fcorr_step = 2 * math.pi * df_hz / (2 * BAUD)
        m._phi = 0.0
        p_in = p_out = 0.0
        for k in range(n):
            m.ec.push_tx(tx[k])
            echo = sum(h * tx[k - delay - i] for i, h in enumerate(path) if k - delay - i >= 0)
            before = len(m.u)
            m._on_baseband(float(k), echo)
            if k > n // 2:
                p_in += abs(echo) ** 2
                p_out += abs(m.u[before]) ** 2
        return 10 * math.log10(p_in / max(p_out, 1e-30))

    def test_echo_is_cancelled_while_a_far_carrier_offset_is_corrected(self):
        # ACTS: -0.07 Hz; a larger offset makes the old order fail faster
        for df in (-0.07, 0.4):
            with self.subTest(df_hz=df):
                self.assertGreater(self.run_echo(df), 25.0)

    def test_no_offset_is_unchanged(self):
        self.assertGreater(self.run_echo(0.0), 25.0)


if __name__ == "__main__":
    unittest.main()
