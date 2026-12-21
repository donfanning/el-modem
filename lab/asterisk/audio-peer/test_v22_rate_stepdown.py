"""Measured V.22bis 2400 -> 1200 step-down (§6.6), driven by the receiver's own 16-QAM decision quality.

Heights BBS over voip.ms (2026-12-09) trained at 2400 but its 16-QAM decided as structureless noise while 1200 decoded;
the rate whose frames arrive faster is chosen from the measured decision error, not a fixed threshold."""
import unittest

import numpy as np

import v22


def run(caller, answerer, seconds, *, snr_db=None, burst=None, rng=None, sends=None):
    """Full-duplex loopback; optional white noise at snr_db (relative to the answerer's settled line power) and a burst
    (start_block, blocks, gain) of strong noise into the caller's receiver only."""
    rng = rng or np.random.default_rng(1)
    got_c, got_a = bytearray(), bytearray()
    ref = None
    for blk in range(int(seconds * 50)):
        xc = np.asarray(caller.tx_samples(160), float)
        xa = np.asarray(answerer.tx_samples(160), float)
        if ref is None and blk >= 100:
            ref = float(np.mean(xa ** 2))
        if snr_db is not None and ref:
            sd = np.sqrt(ref / 10 ** (snr_db / 10))
            xc = xc + rng.normal(0, sd, 160)
            xa = xa + rng.normal(0, sd, 160)
        if burst and burst[0] <= blk < burst[0] + burst[1]:
            xa = xa + rng.normal(0, burst[2] * np.sqrt(ref or 1e6), 160)
        pc = np.clip(xc, -32768, 32767).astype("<i2").tobytes()
        pa = np.clip(xa, -32768, 32767).astype("<i2").tobytes()
        got_a += answerer.feed_pcm(pc)
        got_c += caller.feed_pcm(pa)
        if sends and blk in sends:
            sends[blk]()
    return bytes(got_c), bytes(got_a)


def names(modem):
    return [e[0] for e in modem.events]


def bis_pair():
    return (v22.V22Modem(True, 2400, min_rate=1200, profile="v22bis"),
            v22.V22Modem(False, 2400, min_rate=1200, profile="v22bis"))


class PredictedGoodputTests(unittest.TestCase):
    def test_the_rate_with_more_delivered_frames_wins(self):
        m = v22.V22Modem(True, 2400, min_rate=1200, profile="v22bis")
        clean = m.predicted_goodput(10 / 10 ** (25 / 10))           # 25 dB decision SNR
        noisy = m.predicted_goodput(10 / 10 ** (12 / 10))           # 12 dB
        self.assertGreater(clean[0], clean[1])
        self.assertGreater(noisy[1], noisy[0])
        self.assertAlmostEqual(clean[0], 2400.0, delta=1.0)

    def test_structureless_16qam_predicts_nothing_at_2400(self):
        # Decisions spread uniformly over the cells (Heights 12-09: normalised error ~0.7) deliver no frames at 2400.
        g2400, g1200 = v22.V22Modem(True, 2400, min_rate=1200, profile="v22bis").predicted_goodput(0.7)
        self.assertLess(g2400, 1.0)
        self.assertGreater(g1200, 600.0)


class MeasuredStepDownTests(unittest.TestCase):
    def test_a_clean_line_stays_at_2400(self):
        caller, answerer = bis_pair()
        got_c, _ = run(caller, answerer, 10, snr_db=30,
                       sends={400: lambda: answerer.feed_bytes(b"clean line\r\n")})
        self.assertNotIn("RATE_STEP_DOWN_MEASURED", names(caller) + names(answerer))
        self.assertEqual((caller.bit_rate, answerer.bit_rate), (2400, 2400))
        self.assertEqual(got_c, b"clean line\r\n")

    def test_a_line_that_cannot_carry_16qam_steps_down_to_1200_by_6_6(self):
        caller, answerer = bis_pair()
        got_c, got_a = run(caller, answerer, 12, snr_db=5, sends={
            450: lambda: (caller.feed_bytes(b"caller says hello\r\n"), answerer.feed_bytes(b"answerer says hello\r\n"))})
        self.assertEqual(names(caller).count("RATE_STEP_DOWN_MEASURED"), 1)
        self.assertIn(("RATE_CHANGE_SUCCEEDED", 1200), caller.events)
        self.assertIn(("RATE_CHANGE_ACCEPTED", 1200), answerer.events)
        self.assertNotIn("RATE_CHANGE_STARTED", names(answerer))     # one request: the accepting side stops measuring
        self.assertEqual((caller.bit_rate, answerer.bit_rate), (1200, 1200))
        self.assertTrue(got_c.endswith(b"answerer says hello\r\n"), got_c[-40:])
        self.assertTrue(got_a.endswith(b"caller says hello\r\n"), got_a[-40:])

    def test_a_short_burst_after_good_frames_does_not_step_down(self):
        # Borderline BBS 12-08 ended with a 0.1 s click at twice the line level; one frame of averaging stepped down on it.
        caller, answerer = bis_pair()
        run(caller, answerer, 14, snr_db=30, burst=(600, 5, 2.0))
        self.assertNotIn("RATE_STEP_DOWN_MEASURED", names(caller))
        self.assertEqual(caller.bit_rate, 2400)

    def test_a_far_end_without_6_6_refuses_once_and_is_not_asked_again(self):
        caller, answerer = bis_pair()
        run(caller, answerer, 4)
        # A far end without §6.6 answers any S1 as a §6.4 retrain: S1, then scrambled ones (rate dibit 11 = 2400).
        def retrain_instead(rate):
            answerer._rate_control = None
            answerer._rate_control_bits_reset()
            answerer._start_retrain()
        answerer._respond_rate_change = retrain_instead
        caller._step_down_pending = True
        caller._begin_rate_change(1200)
        run(caller, answerer, 4)
        self.assertEqual(names(caller).count("RATE_STEP_DOWN_REFUSED"), 1)
        self.assertEqual(caller.bit_rate, 2400)
        caller._qmon_err, caller._qmon_n = 1.0, 10 ** 6               # the measurement still says 1200 would be better
        before = names(caller).count("RATE_CHANGE_STARTED")
        run(caller, answerer, 3)
        self.assertEqual(names(caller).count("RATE_CHANGE_STARTED"), before)

    def test_plain_v22_profile_and_a_2400_floor_never_step_down(self):
        for kwargs in ({"profile": "v22", "min_rate": 1200}, {"profile": "v22bis", "min_rate": 2400}):
            caller = v22.V22Modem(True, 2400, **kwargs)
            answerer = v22.V22Modem(False, 2400, **kwargs)
            run(caller, answerer, 8, snr_db=5)
            self.assertNotIn("RATE_STEP_DOWN_MEASURED", names(caller), kwargs)
            self.assertNotIn("RATE_CHANGE_STARTED", names(caller), kwargs)


if __name__ == "__main__":
    unittest.main()
