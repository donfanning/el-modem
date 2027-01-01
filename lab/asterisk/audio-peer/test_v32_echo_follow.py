"""The V.32 echo canceller follows a jump of the echo's bulk delay (EchoCanceller.follow).

A packet path moves a far echo in whole packets when a jitter buffer grows or a gap is padded: a lab host 2026-12-02, our
far echo moved 40 ms a few seconds into each retrain, out of the 10 ms the taps cover, and the answerer's second TRN
arrived under it. These drive the canceller with a synthetic echo the way _on_baseband does."""
import cmath
import math
import random
import unittest
import warnings
from types import SimpleNamespace

import numpy as np

from v32_stream import BAUD, CARRIER, EchoCanceller, GoodStates, V32Modem

FS2 = 2 * BAUD                      # T/2 samples per second


def symbols(rng, n):
    return [complex(rng.choice((-1, 1)), rng.choice((-1, 1))) for _ in range(n)]


class EchoFollowTests(unittest.TestCase):

    def run_canceller(self, jump_at, jump, far_level, seconds=6.0, span=576):
        rng = random.Random(7)
        n = int(seconds * FS2)
        tx = symbols(rng, n)
        far = [far_level * v for v in symbols(rng, n)]
        path = [0.2, 0.5 + 0.1j, 0.15]                  # a short dispersive echo path
        delay0 = 4000
        ec = EchoCanceller()
        ec.configure(delay0 - ec.L // 2)
        residual = []
        moves = []
        for m in range(n):
            ec.push_tx(tx[m])
            d = delay0 + (jump if m >= jump_at else 0)
            echo = sum(h * tx[m - d - k] for k, h in enumerate(path) if m - d - k >= 0)
            u = echo + (far[m] if m > 2 * delay0 else 0)  # the far end starts once the canceller has trained
            e = ec.process(u, m, 0.1 if m < 2 * delay0 else 0.005)
            residual.append(abs(e - (far[m] if m > 2 * delay0 else 0)) ** 2)
            if m % (EchoCanceller.FOLLOW_WINDOW // 2) == 0:
                shift = ec.follow(m, span)
                if shift:
                    moves.append((m, shift))
        return ec, moves, residual

    def test_follows_a_forty_ms_jump_under_the_far_signal(self):
        jump_at, jump = int(3.0 * FS2), int(0.040 * FS2)
        ec, moves, residual = self.run_canceller(jump_at, jump, far_level=3.0)   # echo 14 dB below the far signal
        self.assertEqual(len(moves), 1, moves)
        at, shift = moves[0]
        self.assertEqual(shift, jump)
        self.assertLess(at - jump_at, 0.5 * FS2)        # within half a second
        echo_power = 2 * (0.2 ** 2 + abs(0.5 + 0.1j) ** 2 + 0.15 ** 2)
        tail = residual[-FS2:]
        self.assertLess(sum(tail) / len(tail), 0.1 * echo_power)     # cancelled again, by more than 10 dB

    def path(self, tx, delay):
        """Our own signal ``delay`` T/2 samples later, any fraction of one, as it comes back: on our own carrier."""
        k = np.arange(-32, 33)
        i, f = math.floor(delay), delay - math.floor(delay)
        h = np.sinc(k - f) * np.hamming(65)
        return np.convolve(np.r_[np.zeros(i), tx], h)[32:32 + len(tx)] * cmath.exp(-2j * math.pi * CARRIER * delay / FS2)

    def modem(self, jump, level, trouble=False, seconds=2.2, gap=None):
        """What a modem in data mode does, sample by sample, when its echo (``level`` below the far signal) jumps."""
        rng = np.random.default_rng(5)
        n, at, delay = int((seconds + 1) * FS2), FS2, 960
        shape = lambda s: 1000 * np.convolve(s, np.sinc(np.arange(-8, 9) / 2) * np.hanning(19)[1:-1], 'same')   # 1200 Hz wide
        sent, far = (shape((rng.integers(0, 2, n) * 2 - 1 + 1j * (rng.integers(0, 2, n) * 2 - 1)) * (np.arange(n) % 2 == 0))
                     for _ in range(2))
        g = 10 ** (level / 20)
        echo = g * self.path(sent, delay)
        echo[at:] = g * self.path(sent, delay + jump)[at:]
        m = V32Modem(use_v8=False)
        m._echo_state, m._tx_started, m._tx_tm0 = 'done', True, -10 ** 9
        m._good.troubled = lambda mse: trouble
        if gap is not None:
            m.call_measurements = SimpleNamespace(packets=1000, max_gap=gap)
        m.ec.configure(delay - m.ec.L // 2)
        m.ec.c[m.ec.L // 2] = g * cmath.exp(-2j * math.pi * CARRIER * delay / FS2)
        m._step = lambda: None
        left = []
        for i in range(n):
            m.ec.push_tx(complex(sent[i]))
            m._on_baseband(float(i), complex(far[i] + echo[i]))
            left.append(m.u[-1] - far[i])
        tail = np.array(left[-FS2 // 4:])
        return m, 10 * math.log10(np.mean(abs(tail) ** 2) / np.mean(abs(echo) ** 2))

    def test_the_modem_takes_the_echo_off_again_wherever_it_went(self):
        # whole packets, whole samples a quarter turn of the carrier away, and any time between two samples
        for ms in (10, 11.25, 9, -7.3, 40):
            with self.subTest(ms=ms):
                m, left = self.modem(ms * FS2 / 1000, -12)
                self.assertEqual(len(m.ec.jumps), 1)
                self.assertLess(left, -18)

    def test_a_weak_echo_is_looked_for_longer_only_while_reception_suffers(self):
        self.assertEqual(self.modem(96, -23)[0].ec.jumps, [])
        m, left = self.modem(96, -23, trouble=True)
        self.assertEqual(len(m.ec.jumps), 1)
        self.assertLess(left, -6)                           # 29 dB below the far signal

    def test_an_echo_that_moved_further_than_our_own_path_ever_waited(self):
        # Stellar Darkness 2026-12-31: no gap over 40 ms on our side, and the echo 85 ms later from one moment to the next
        for ms in (85, -85, 200):
            with self.subTest(ms=ms):
                m, left = self.modem(ms * FS2 / 1000, -12, trouble=True, gap=.0401)
                self.assertEqual(len(m.ec.jumps), 1)
                self.assertLess(left, -18)

    def moves(self, tx, at, delay, jump, level, base=0, newest=0, checks=6):
        """What follow() does in trouble from sample ``at`` on, with our signal ``tx`` coming back ``jump`` later than the
        canceller thinks. ``base``: how much history was dropped; ``newest``: how far our transmit is ahead."""
        rng = np.random.default_rng(99)
        far = (rng.normal(size=len(tx)) + 1j * rng.normal(size=len(tx))) * 1000
        heard = far + level * np.r_[np.zeros(delay + jump), tx[:len(tx) - delay - jump]]
        ec = EchoCanceller()
        ec.configure(delay - ec.L // 2)
        ec.c[ec.L // 2], ec._pk, ec.base = level + 0j, ec.L // 2, base
        for i in range(checks):
            m = at + i * EchoCanceller.FOLLOW_WINDOW // 2
            ec.tx = list(tx[base:m + 1 + newest])
            ec._raw.clear()
            ec._raw.extend(heard[m + 1 - EchoCanceller.FOLLOW_LONGEST:m + 1])
            shift = ec.follow(m, 384, trouble=True)
            if shift:
                return i, shift
        return None

    def noise(self, seed, n):
        rng = np.random.default_rng(seed)
        return 1000 * (rng.normal(size=n) + 1j * rng.normal(size=n))

    def test_the_wide_search_ends_where_our_transmit_history_does(self):
        # received a sample ahead of what we have sent, and an echo close enough for the search to reach lag 0
        self.assertEqual(self.moves(self.noise(0, 30000), 20000, 960, 96, .3, newest=-1), (1, 96))
        # a round trip of 1.4 s, just after the older half of the history was dropped
        self.assertEqual(self.moves(self.noise(2, 30000), 24000, 6600, 96, .3, base=12000), (1, 96))
        self.assertEqual(self.moves(self.noise(2, 30000), 24000, 6600, 1100, .3, base=12000)[1], 1100)

    def test_a_time_we_were_silent_takes_no_search_away(self):
        sent = self.noise(0, 30000)
        sent[:17401] = 0
        self.assertEqual(self.moves(sent, 20000, 2000, 96, .3), (1, 96))
        sent = self.noise(0, 30000)                         # at the place where the echo was, too
        sent[:18601] = 0
        self.assertEqual(self.moves(sent, 20000, 2000, -1100, .3), (1, -1100))

    def test_nothing_sent_gives_nothing_to_look_for(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertIsNone(self.moves(np.zeros(30000, complex), 20000, 2000, 0, .3))

    def test_a_signal_that_repeats_moves_it_to_the_nearest_place(self):
        for seed in range(10):
            for jump in (96, -96):
                with self.subTest(seed=seed, jump=jump):
                    self.assertEqual(self.moves(np.tile(self.noise(seed, 720), 42), 20000, 2000, jump, .3)[1], jump)

    def test_an_echo_that_stays_is_left_alone_in_trouble(self):
        for seed in range(10):
            self.assertIsNone(self.moves(self.noise(seed, 30000), 20000, 2000, 0, .1))

    def test_trouble_alone_moves_nothing(self):
        for seed in range(20):
            rng = np.random.default_rng(seed)
            ec = EchoCanceller()
            ec.configure(2000)
            ec.c[24] = .1 + 0j
            ec.tx = list(1000 * (rng.normal(size=12000) + 1j * rng.normal(size=12000)))
            far = 1000 * (rng.normal(size=12000) + 1j * rng.normal(size=12000))
            for m in range(9000, 12000, EchoCanceller.FOLLOW_WINDOW // 2):
                ec._raw.clear()
                ec._raw.extend(far[m + 1 - EchoCanceller.FOLLOW_LONGEST:m + 1])
                self.assertEqual(ec.follow(m, 192, trouble=True), 0)

    def test_lost_audio_does_not_move_it_and_teaches_nothing(self):
        # 200 ms of silence, and only the far signal around it: at 50 ms a likeness 38 ms off passed for the echo
        rng = np.random.default_rng(1)
        moved = 0
        for _ in range(100):
            ec = EchoCanceller()
            ec.configure(960)
            ec.tx = list(1000 * (rng.normal(size=9600) + 1j * rng.normal(size=9600)))
            ec.c[24] = .1 + 0j
            for heard in (240, 300):
                r = 1000 * (rng.normal(size=1200) + 1j * rng.normal(size=1200))
                r[:1200 - heard] = 0
                ec._raw.clear()
                ec._raw.extend(r)
                moved += bool(ec.follow(9500, 576))
                self.assertEqual(ec._follow_pending, {})
        self.assertEqual(moved, 0)
        m = V32Modem(use_v8=False)
        m._echo_state, m._tx_started, m._tx_tm0 = 'done', True, -10 ** 9
        m.ec.configure(0)
        m.ec.c = [.1 + 0j] * m.ec.L
        for i in range(200):
            m.ec.push_tx(1000 + 0j)
            m._on_baseband(float(i), 0j if i >= 100 else 500 + 0j)
        self.assertNotEqual(m.u[99], 0)
        self.assertEqual(set(m.u[100:]), {0j})              # not our estimate of an echo that was lost as well

    def test_holds_still_when_the_echo_does_not_move(self):
        _, moves, _ = self.run_canceller(jump_at=10 ** 9, jump=0, far_level=3.0)
        self.assertEqual(moves, [])

    def test_holds_still_with_no_echo_at_all(self):
        rng = random.Random(3)
        ec = EchoCanceller()
        ec.configure(4000)
        far = symbols(rng, 6 * FS2)
        for m in range(len(far)):
            ec.push_tx(complex(rng.choice((-1, 1)), rng.choice((-1, 1))))
            ec.process(far[m], m, 0.005)
            if m % (EchoCanceller.FOLLOW_WINDOW // 2) == 0:
                self.assertEqual(ec.follow(m, 576), 0)


class GoodStateTests(unittest.TestCase):
    def modem(self):
        return SimpleNamespace(_dd_points=[1], _sym_count=0, _mse=.01, _k=1000, _cofs=3, _ph_acc=.5, _freq=1e-4,
                               eq=SimpleNamespace(w=[1 + 0j] * 4, _norm_avg=2.))

    def run_on(self, m, good, symbols, mse, w=None):
        for i in range(symbols):
            m._sym_count += 1
            m._k += 1
            m._ph_acc += m._freq
            m._mse = mse * (1 + .1 * math.sin(m._sym_count))
            if w is not None:
                m.eq.w = [w] * 4
            good.symbol(m)

    def test_back_to_before_the_trouble_with_the_carrier_carried_on(self):
        good, m = GoodStates(), self.modem()
        self.run_on(m, good, 4800, .01)
        self.assertFalse(good.troubled(m._mse))
        m._freq = 5e-3                                      # the loops follow wrong decisions
        self.run_on(m, good, 1200, .2, w=9 + 0j)
        self.assertTrue(good.troubled(m._mse))
        self.assertTrue(good.restore(m))
        self.assertEqual((m.eq.w, m.eq._norm_avg, m._cofs), ([1 + 0j] * 4, 2., 3))
        self.assertAlmostEqual(m._freq, 1e-4)
        self.assertAlmostEqual(m._ph_acc, .5 + 6000 * 1e-4, delta=1e-3)

    def test_the_latest_state_may_hold_the_first_wrong_decisions(self):
        good, m = GoodStates(), self.modem()
        self.run_on(m, good, 4800, .01)
        self.run_on(m, good, GoodStates.EVERY, .012, w=9 + 0j)
        self.run_on(m, good, 600, .2)
        self.assertEqual(good.rows[-1][1], [9 + 0j] * 4)
        self.assertTrue(good.restore(m))
        self.assertEqual(m.eq.w, [1 + 0j] * 4)

    def test_nothing_to_go_back_to_and_nothing_wrong(self):
        good, m = GoodStates(), self.modem()
        self.run_on(m, good, 1200, .01)
        m._mse = 1.
        self.assertFalse(good.restore(m))                   # too few states to know what this line gives
        self.run_on(m, good, 4800, .01)
        self.assertFalse(good.restore(m))                   # reception is as good as ever

    def test_a_line_that_stays_worse_is_the_line_and_a_new_rate_starts_over(self):
        good, m = GoodStates(), self.modem()
        self.run_on(m, good, 4800, .01)
        self.run_on(m, good, GoodStates.EVERY * (GoodStates.KEEP + 12), .1)
        self.assertFalse(good.troubled(.1))
        self.assertTrue(good.troubled(.5))
        m._dd_points = [2]
        self.run_on(m, good, 1, .1)
        self.assertFalse(good.troubled(.5))


if __name__ == '__main__':
    unittest.main()
