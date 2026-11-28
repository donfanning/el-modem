"""Far-echo canceller (v34_echo): finds the echo path from our own probe and removes it."""
import unittest

import numpy as np

from v34_call import probing_signal
from v34_echo import FarEchoCanceller

FS = 8000


def scenario(delay, thl_db, far_tone_at=None, seed=1, counter_offset=37, data_s=4.0):
    """Our transmit (tone B, L1, L2, then data) and what comes back: the echo through a short dispersive path,
    optionally a far-end tone B switching on during the probe, then the far end's data, plus noise."""
    rng = np.random.default_rng(seed)
    lead = 1500 * np.cos(2 * np.pi * 1200 * np.arange(800) / FS)
    l1, l2 = probing_signal(0.160, 2000.0), probing_signal(0.70, 1000.0)
    data = rng.normal(0, 1000, int(data_s * FS))
    tx = np.concatenate([lead, l1, l2, data])
    h = np.zeros(40)
    h[[2, 5, 9, 17]] = [1.0, -0.5, 0.25, -0.1]
    h *= 10 ** (-thl_db / 20)
    echo = np.concatenate([np.zeros(delay), np.convolve(tx, h)[:len(tx) - delay]])
    far = np.zeros(len(tx))
    probe_end = 800 + len(l1) + len(l2)
    if far_tone_at is not None:
        k = np.arange(far_tone_at, probe_end + delay)
        far[k] = 1800 * np.cos(2 * np.pi * 1200 * k / FS)
    far[probe_end + delay:] = rng.normal(0, 1500, len(tx) - probe_end - delay)
    rx = echo + far + rng.normal(0, 3, len(tx))
    return tx, rx, echo, far, 800, 800 + len(l1), probe_end, counter_offset


class FarEchoCancellerTests(unittest.TestCase):
    def run_case(self, delay, thl_db, far_tone_at=None, hint_error=120):
        tx, rx, echo, far, l1_tx, step_tx, probe_end, off = scenario(delay, thl_db, far_tone_at)
        ec = FarEchoCanceller()
        out, info = [], None
        for k in range(0, len(tx), 160):
            ec.push_tx(tx[k:k + 160])
            n0 = k + off                                   # receive counter = transmit counter + off
            if info is None and k >= probe_end + delay:
                hint = delay + off + hint_error              # a round-trip estimate somewhat off
                info = ec.train(step_tx + hint - 800, probe_end + delay + off, hint - 800, hint + 800,
                                tx_span=(l1_tx, probe_end), event_tx=step_tx)
            out.append(ec.process(rx[k:k + 160], n0))
        y = np.concatenate(out)
        s = slice(len(tx) - 2 * FS, len(tx))
        sir_in = 10 * np.log10(np.mean(far[s] ** 2) / np.mean(echo[s] ** 2))
        resid = y[s] - far[s] - (rx[s] - echo[s] - far[s])
        sir_out = 10 * np.log10(np.mean(far[s] ** 2) / np.mean(resid ** 2))
        return info, delay + off + 2, sir_in, sir_out      # the path's strongest tap is h[2]

    def test_finds_the_path_off_the_probe_period_and_cancels_data_echo(self):
        for delay, thl in ((2963, 20), (2900, 26), (701, 14)):
            with self.subTest(delay=delay):
                info, peak, sir_in, sir_out = self.run_case(delay, thl)
                self.assertTrue(info["enabled"], info)
                self.assertLessEqual(abs(info["path_peak"] - peak), 2, info)      # not a probe period away
                self.assertGreater(sir_out, sir_in + 15, (sir_in, sir_out))

    def test_a_far_tone_starting_during_the_probe_does_not_spoil_the_fit(self):
        info, peak, sir_in, sir_out = self.run_case(2963, 20, far_tone_at=800 + 1280 + 2963 + 2400)
        self.assertTrue(info["enabled"], info)
        self.assertLessEqual(abs(info["path_peak"] - peak), 2, info)
        self.assertGreater(sir_out, sir_in + 15, (sir_in, sir_out))

    def test_follows_a_mid_call_slip_of_the_counters(self):
        # A transmit stall (or playout change) moves the echo on our counters by 60 ms after training: the
        # canceller finds it again within a second of data and keeps cancelling.
        tx, rx, echo, far, l1_tx, step_tx, probe_end, off = scenario(2963, 20)
        ec = FarEchoCanceller()
        said = []
        ec.log = said.append
        slip_at, slip = probe_end + 2963 + FS, 480
        out, info = [], None
        for k in range(0, len(tx), 160):
            ec.push_tx(tx[k:k + 160])
            n0 = k + off + (slip if k >= slip_at else 0)      # the receive counter jumps
            if info is None and k >= probe_end + 2963:
                hint = 2963 + off
                info = ec.train(step_tx + hint - 800, probe_end + 2963 + off, hint - 800, hint + 800,
                                tx_span=(l1_tx, probe_end), event_tx=step_tx)
            out.append(ec.process(rx[k:k + 160], n0))
        y = np.concatenate(out)
        s = slice(len(tx) - FS, len(tx))
        resid = y[s] - far[s] - (rx[s] - echo[s] - far[s])
        self.assertTrue(any("moved" in t for t in said), said)
        self.assertGreater(10 * np.log10(np.mean(echo[s] ** 2) / np.mean(resid ** 2)), 15)

    def test_a_far_end_far_louder_than_our_echo_does_not_move_it(self):
        # Live (dialup.world at -13.5 dBm0): the far end's data stood ~33 dB above our echo, and checks that
        # agreed by chance moved the canceller where no echo was -- doubling the echo, B1 NMSE 0.002. On the
        # line the echo had not moved. With the echo in place it must stay in place, whatever the noise.
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                tx, rx, echo, far, l1_tx, step_tx, probe_end, off = scenario(2963, 30, seed=seed, data_s=24.0)
                ec = FarEchoCanceller()
                said = []
                ec.log = said.append
                info = None
                for k in range(0, len(tx), 160):
                    ec.push_tx(tx[k:k + 160])
                    if info is None and k >= probe_end + 2963:
                        hint = 2963 + off
                        info = ec.train(step_tx + hint - 800, probe_end + 2963 + off, hint - 800, hint + 800,
                                        tx_span=(l1_tx, probe_end), event_tx=step_tx)
                    ec.process(rx[k:k + 160], k + off)
                self.assertTrue(info["enabled"], info)
                self.assertEqual(ec.moves, 0, said)
                self.assertFalse(ec.bypass, said)

    def test_no_echo_leaves_it_off(self):
        info, _, _, _ = self.run_case(2963, 90)
        self.assertFalse(info["enabled"], info)

    def test_a_large_estimate_that_is_not_in_the_signal_is_held_back(self):
        # Live: a fit with high gain where the probe has no tones modelled our INFO1c far louder than its echo,
        # right on top of the answerer's S. Such a block must pass untouched.
        rng = np.random.default_rng(3)
        ec = FarEchoCanceller()
        ec.push_tx(rng.normal(0, 1000, 8000))
        ec.enabled, ec.d0 = True, 200
        ec.w = np.zeros(ec.L)
        ec.w[30] = 2.0                                       # "echo" twice our own level: not what arrives
        far = rng.normal(0, 800, 160)
        out = ec.process(far, 4000)
        self.assertTrue(np.array_equal(out, far))
        self.assertEqual(ec.held_blocks, 1)

    def test_lost_audio_blocks_stay_silent(self):
        ec = FarEchoCanceller()
        ec.push_tx(np.ones(4000))
        ec.enabled, ec.d0, ec.w = True, 100, np.full(ec.L, 0.01)
        self.assertFalse(np.any(ec.process(np.zeros(160), 1000)))           # the freeze guard sees zeros

    def test_a_window_too_short_to_fit_leaves_it_off(self):
        ec = FarEchoCanceller()
        ec.push_tx(np.ones(50))
        ec.process(np.ones(50), 0)
        info = ec.train(10, 40, 0, 20, tx_span=(0, 50), event_tx=20)
        self.assertFalse(info["enabled"])
        self.assertIn("too short", info["why"])


if __name__ == "__main__":
    unittest.main()
