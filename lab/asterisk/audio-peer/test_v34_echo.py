"""Far-echo canceller (v34_echo): finds the echo path from our own probe and removes it."""
import unittest
from types import SimpleNamespace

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

    def test_data_echo_step_and_stable_controls(self):
        from v34_rx import Phase3Rx, to_baseband
        for shift, level in ((30, .45), (120, .45), (-30, .45), (0, .45), (0, .02)):
            with self.subTest(shift=shift, level=level):
                rng = np.random.default_rng(17)
                tx, far = rng.normal(size=(2, 48000))
                delay = 1000
                ec = FarEchoCanceller()
                ec.enabled, ec.d0, ec.w[0] = True, delay, level
                events = []
                ec.log = events.append
                front = Phase3Rx(3200, 1920)
                eq = SimpleNamespace(R=front, _filter_future=440)
                engine = SimpleNamespace(_p4rcv=SimpleNamespace(eq=eq), _rx=np.empty(0))
                edge = 12037
                for n in range(0, len(tx), 160):
                    ec.push_tx(tx[n:n+160])
                    t = np.arange(n, n+160)
                    j = t - delay - shift*(t >= edge)
                    x = far[t] + level*np.where(j >= 0, tx[j], 0)
                    if n == 6400:
                        x[:] = 0
                    prior = engine._rx[:-400].copy()
                    chunk = ec.process(x, n, data=engine)
                    np.testing.assert_array_equal(engine._rx[:-400], prior)
                    if n == 6400:
                        self.assertFalse(chunk.any())
                    engine._rx = np.r_[engine._rx, chunk]
                    front._z = front.update_baseband(engine._rx)
                self.assertEqual(ec.moves, int(bool(shift)), events)
                self.assertEqual(ec.d0, delay + shift)
                if shift:
                    self.assertIn("estimated detection latency", events[0])
                    self.assertIn("residual power", events[0])
                np.testing.assert_allclose(engine._rx[-8000:], far[-8000:], atol=1e-10)
                np.testing.assert_allclose(front._z, to_baseband(engine._rx, front.fc, front.bw), atol=1e-10)

    def test_a_passing_likeness_far_stronger_than_the_echo_is_not_a_move(self):
        rng = np.random.default_rng(5)
        tx, rx = rng.normal(size=(2, 24000))
        delay, level = 1000, .03
        ec = FarEchoCanceller()
        ec.enabled, ec.d0, ec.w[0] = True, delay, level
        events = []
        ec.log = events.append
        engine = SimpleNamespace(_p4rcv=SimpleNamespace(eq=SimpleNamespace(R=SimpleNamespace(), _filter_future=440)),
                                 _rx=np.empty(0))
        rx[delay:] += level * tx[:-delay]
        rx[12000:12320] += .7 * tx[12000 - delay + 300:12320 - delay + 300]
        for n in range(0, len(tx), 160):
            ec.push_tx(tx[n:n + 160])
            engine._rx = np.r_[engine._rx, ec.process(rx[n:n + 160], n, data=engine)]
        self.assertEqual((ec.moves, ec.d0), (0, delay), events)

    def test_silence_in_our_transmit_does_not_turn_chance_into_a_move(self):
        """Our transmit stops for 60 ms: the offsets that look there must not set the noise floor of the others."""
        delay, level = 1000, .17
        for shift in (0, 300):
            for seed in range(12):
                with self.subTest(shift=shift, seed=seed):
                    tx, rx = np.random.default_rng(seed).normal(size=(2, 40000))
                    tx[20000:20480] = 0
                    ec = FarEchoCanceller()
                    ec.enabled, ec.d0, ec.w[0] = True, delay, level
                    events = []
                    ec.log = events.append
                    engine = SimpleNamespace(_p4rcv=SimpleNamespace(
                        eq=SimpleNamespace(R=SimpleNamespace(), _filter_future=440)), _rx=np.empty(0))
                    t = np.arange(len(tx))
                    rx += level * tx[np.maximum(t - delay - shift * (t >= 12000), 0)]
                    for n in range(0, len(tx), 160):
                        ec.push_tx(tx[n:n + 160])
                        engine._rx = np.r_[engine._rx, ec.process(rx[n:n + 160], n, data=engine)]
                    self.assertEqual((ec.moves, ec.d0), (int(bool(shift)), delay + shift), events)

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

    def place(self, hint_error, thl_db=20, seed=1, before=2080, noise=0.0, delay=2963):
        """Train as the modem does, with a round-trip estimate ``hint_error`` samples too long."""
        tx, rx, _, _, l1, step, end, off = scenario(delay, thl_db, seed=seed)
        rx = rx + np.random.default_rng(seed + 50).normal(0, noise, len(rx))
        ec = FarEchoCanceller()
        ec.push_tx(tx)
        ec.process(rx, off)
        hint = delay + off + hint_error
        info = ec.train(step + hint - before, end + delay + off - 400, hint - 800, hint + 800,
                        tx_span=(l1, end), event_tx=step)
        return ec, info, delay + off + 2

    def test_an_echo_at_or_past_the_end_of_the_search_is_followed_to_its_place(self):
        # An echo-only step of 560 samples put it 32 past the end: the canceller was switched on 54 samples off,
        # twice, and the call was lost (step matrix, answerer).
        for error in (-1300, -900, -832, -800, -784, 0, 784, 800, 832, 900):
            for seed in (1, 2):
                with self.subTest(error=error, seed=seed):
                    ec, info, peak = self.place(error, seed=seed, noise=10)
                    self.assertTrue(ec.enabled, info)
                    self.assertLessEqual(abs(info["path_peak"] - peak), 2, info)

    def test_an_echo_out_of_reach_leaves_the_canceller_off_whatever_the_tones_fit(self):
        for error, before in ((2000, 2080), (1300, 2080), (790, 800), (900, 800)):
            for thl in (14, 26, 34):
                with self.subTest(error=error, before=before, thl=thl):
                    ec, info, _ = self.place(error, thl, before=before)
                    self.assertFalse(ec.enabled, info)
                    self.assertIn("why", info)

    def test_a_weak_echo_or_none_leaves_the_canceller_off(self):
        for thl, noise in ((60, 10), (200, 10), (200, 0)):
            for seed in (1, 2, 3):
                with self.subTest(thl=thl, noise=noise, seed=seed):
                    self.assertFalse(self.place(0, thl, seed, noise=noise)[0].enabled)


    def test_a_cut_search_on_the_old_window_does_not_enable(self):
        # Codex's case: accepted at 2336 with ERLE 31.5 dB, the echo being at 3002.
        tx, rx, _, _, l1, step, end, off = scenario(2963, 20)
        for before, cut, right in ((800, True, False), (2080, True, False), (2080, False, True)):
            with self.subTest(before=before, cut=cut):
                ec = FarEchoCanceller()
                ec.push_tx(tx)
                ec.process(rx[:end + 2963], off)
                hint = 2963 + off + 120
                steps = ec.train_steps(step + hint - before, end + 2963 + off, hint - 800, hint + 800, (l1, end), step,
                                       should_stop=lambda: cut)
                for _ in steps:
                    pass
                self.assertEqual(ec.enabled, right)

    def test_a_failed_attempt_does_not_keep_the_earlier_fit_and_a_later_one_enables(self):
        ec, info, peak = self.place(0)
        self.assertTrue(ec.enabled)
        tx, rx, _, _, l1, step, end, off = scenario(2963, 20)
        hint = 2963 + off
        raw = ec.rx_segment(end + 4000, end + 4400)
        for lo, hi in ((step + hint + 400, end + 2963 + off), (step, step + 100)):      # no step inside; too short
            info = ec.train(lo, hi, hint - 800, hint + 800, tx_span=(l1, end), event_tx=step)
            self.assertFalse(ec.enabled or info["enabled"], info)
            np.testing.assert_array_equal(ec.residual(end + 4000, end + 4400), raw)
        info = ec.train(step + hint - 2080, end + 2963 + off, hint - 800, hint + 800, tx_span=(l1, end), event_tx=step)
        self.assertTrue(ec.enabled, info)
        self.assertLessEqual(abs(info["path_peak"] - peak), 2, info)

    def test_a_search_cut_during_the_fine_scan_keeps_the_coarse_place(self):
        # Codex's case: cut 1 to 7 fine candidates in, the canceller came on at 2976 for an echo at 3002.
        tx, rx, _, _, l1, step, end, off = scenario(2963, 20)
        for count in (100, 101, 102, 103, 105, 108, 115, 125):
            with self.subTest(count=count):
                ec = FarEchoCanceller()
                ec.push_tx(tx)
                ec.process(rx, off)
                hint, seen = 2963 + off + 120, []
                steps = ec.train_steps(step + hint - 2080, end + 2963 + off - 400, hint - 800, hint + 800, (l1, end),
                                       step, should_stop=lambda: len(seen) >= count)
                while True:
                    try:
                        y = next(steps)
                        if y["step"] in ("coarse-delay", "fine-delay"):
                            seen.append(y)
                    except StopIteration as done:
                        info = done.value
                        break
                self.assertEqual(info.get("stopped"), "out of time")
                self.assertTrue(ec.enabled, info)
                self.assertLessEqual(abs(info["path_peak"] - 3002), 2, info)

    def test_steady_tones_without_the_step_never_enable(self):
        # The same probe with no L1 -> L2 step in what came back: every delay fits the tones, none is right.
        steady = probing_signal(3.0, 1000.0)
        for seed in (1, 2, 3):
            for shift in (0, 37, 80, 121):
                with self.subTest(seed=seed, shift=shift):
                    tx, _, _, _, l1, step, end, off = scenario(2963, 20)
                    rx = .1 * steady[shift:shift + 23000] + np.random.default_rng(seed).normal(0, 3, 23000)
                    ec = FarEchoCanceller()
                    ec.push_tx(tx)
                    ec.process(rx[:end + 2963], off)
                    hint = 2963 + off
                    info = ec.train(step + hint - 2080, end + 2963 + off - 400, hint - 800, hint + 800,
                                    tx_span=(l1, end), event_tx=step)
                    self.assertFalse(ec.enabled, info)
                    self.assertGreater(info["step_error"], info["steady_error"])

    def test_a_cut_coarse_search_enables_only_well_past_the_echo(self):
        # Codex's cases: cut on the way up to the echo, the last delays tried look best. Upwards (+120), extending
        # upwards (-832) and extending downwards (+832); each wrong cut was enabled 50 to 110 samples off.
        tx, rx, _, _, l1, step, end, off = scenario(2963, 20)
        ec = FarEchoCanceller()
        ec.push_tx(tx)
        ec.process(rx, off)
        for error, wrong, right in ((120, (37, 38, 41), (60, 90)), (-832, (97, 98, 100, 101), ()), (832, (102,), ())):
            for count in wrong + right:
                with self.subTest(error=error, count=count):
                    hint, seen = 2963 + off + error, []
                    steps = ec.train_steps(step + hint - 2080, end + 2963 + off - 400, hint - 800, hint + 800,
                                           (l1, end), step, should_stop=lambda: len(seen) >= count)
                    while True:
                        try:
                            y = next(steps)
                            if y["step"] in ("coarse-delay", "fine-delay"):
                                seen.append(y)
                        except StopIteration as done:
                            info = done.value
                            break
                    self.assertEqual(info["stopped"], "out of time")
                    self.assertEqual(ec.enabled, count in right, info)
                    if ec.enabled:
                        self.assertLessEqual(abs(info["path_peak"] - 3002), 2, info)

    def test_a_cut_search_guards_the_side_it_has_not_extended_yet(self):
        # Codex's case: the strongest tap late, the echo below the search. Cut during the first sweep, the best delay
        # sat 16 above the low end, which is extended only after that sweep: enabled 53 samples late.
        tx, rx, echo, _, l1, step, end, off = scenario(2963, 20)
        h = np.zeros(32)
        h[[0, 6, 13, 20]] = [.22, -.45, 1, .26]
        rx = rx - echo + np.r_[np.zeros(2963), np.convolve(tx, h)[:len(tx) - 2963] * .1]
        for count in (12, 60, 100, None):
            with self.subTest(count=count):
                ec = FarEchoCanceller()
                ec.push_tx(tx)
                ec.process(rx, off)
                hint, seen = 2963 + off + 832, []
                steps = ec.train_steps(step + hint - 2080, end + 2963 + off - 400, hint - 800, hint + 800, (l1, end),
                                       step, should_stop=lambda: count is not None and len(seen) >= count)
                while True:
                    try:
                        if next(steps)["step"] == "coarse-delay":
                            seen.append(1)
                    except StopIteration as done:
                        info = done.value
                        break
                self.assertEqual(ec.enabled, count is None, info)
                if count is None:
                    self.assertLessEqual(abs(info["path_peak"] - 3013), 2, info)

if __name__ == "__main__":
    unittest.main()
