"""Restoring the receiver after an echo step, and the one fresh look the rate ladder takes after it."""
import math
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v34_rollback as rb
from v34_auto_rate import AutomaticRate
from v34_quality import DataQuality
from v34_rx import SymbolEq

N = 548


class Eq:
    """The tracking part of a SymbolEq, moved by hand."""
    tracking_state, restore_tracking = SymbolEq.tracking_state, SymbolEq.restore_tracking

    def __init__(self, freq=2e-4, vel=-1.2e-4):
        self.R = SimpleNamespace(baud=24000 / 7, fc=1959.0, spl=8000 / (24000 / 7))
        self.h = np.arange(8) + 1j
        self.k, self.phase, self.dt, self.freq, self.vel = 0, 0.0, 0.0, freq, vel
        self.c0 = self.cf = self.kff = 0.0
        self.slips = 0
        self._grid = self._g_traj = object()
        self._gradient_rows = [1]
        self.last_transport_tainted = False
        self._input_guard = SimpleNamespace(holding=False)
        self.decision_stats = [0.0, 0.0, 0]

    def run(self, nmse, n=N):
        self.k += n
        self.phase += self.freq * n
        self.dt += self.vel * n
        s = self.decision_stats
        s[0] += nmse * n
        s[1] += n
        s[2] += n


class Monitor:
    def __init__(self):
        self.restores = self.discarded_symbols = 0

    def receiver_restored(self, stats):
        self.restores += 1
        self.discarded_symbols += 1


class Line:
    def __init__(self, **kw):
        self.eq, self.ec, self.said = Eq(**kw), SimpleNamespace(moves=0), []
        self.engine = SimpleNamespace(_ec=self.ec, _ev=self.said.append)
        self.state = {'quality': Monitor()}
        self.rng = np.random.default_rng(1)

    def windows(self, count, nmse=4e-4):
        for _ in range(count):
            v = nmse * (1 + .05 * self.rng.standard_normal())
            self.eq.run(v)
            self.see(dict(decision_nmse=v, symbols=N))

    def see(self, row=None):
        rb.observe(self.engine, self.state, self.eq, row)

    @property
    def restores(self):
        return self.state['quality'].restores

    @property
    def put_back(self):
        return self.state['rollback'].restores


class Rollback(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, V34_ECHO_ROLLBACK='1')
        p.start()
        self.addCleanup(p.stop)

    def step(self, line, bad=6, nmse=2e-3):
        """The echo moved: the loops wander until it is found."""
        self.truth = line.eq.tracking_state()
        line.eq.freq, line.eq.vel = 9e-5, -3e-5
        line.eq.h += 1
        line.windows(bad, nmse)

    def test_the_state_from_before_the_step_is_carried_forward(self):
        line = Line()
        line.windows(30)
        self.step(line)
        line.ec.moves += 1
        line.see()
        eq, truth = line.eq, self.truth
        self.assertEqual(line.restores, 1)
        np.testing.assert_allclose(eq.h, truth['h'])
        self.assertAlmostEqual(eq.phase, 2e-4 * eq.k, places=9)
        self.assertAlmostEqual(eq.dt, -1.2e-4 * eq.k, places=9)
        self.assertAlmostEqual(eq.freq, 2e-4)
        self.assertAlmostEqual(eq.vel, -1.2e-4)
        self.assertEqual(eq.k, 36 * N)                       # the symbol count runs on
        self.assertEqual(eq._gradient_rows, [])
        self.assertIsNone(eq._grid)
        self.assertFalse(eq._g_traj)

    def test_feed_forward_clock_is_carried_too(self):
        eq = Eq()
        eq.kff = 1.0
        state = eq.tracking_state()
        eq.k += 1000
        eq.restore_tracking(state, 2e-4, 0.0)
        self.assertAlmostEqual(eq.dt, 1000 * 2e-4 * eq.R.baud / (2 * math.pi) / eq.R.fc * eq.R.spl)

    def test_a_move_on_a_healthy_line_changes_nothing(self):
        line = Line()
        line.windows(30)
        before = line.eq.tracking_state()
        for _ in range(5):
            line.ec.moves += 1
            line.see()
        after = line.eq.tracking_state()
        np.testing.assert_array_equal(before.pop('h'), after.pop('h'))
        self.assertEqual(before, after)
        self.assertEqual(line.restores, 0)

    def test_no_move_no_restore(self):
        line = Line()
        line.windows(30)
        self.step(line)
        self.assertEqual(line.restores, 0)

    def test_an_unfinished_window_is_evidence(self):
        line = Line()
        line.windows(30)
        line.eq.run(2e-3, 60)
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.restores, 0)                   # too few symbols to say
        line.eq.run(2e-3, 140)
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.restores, 1)

    def test_skipped_without_a_level_while_held_after_a_slip_or_when_stale(self):
        line = Line()
        line.windows(4)
        self.step(line)
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.restores, 0, 'no level yet')
        for name in ('holding', 'tainted', 'slip', 'exchange'):
            line = Line()
            line.windows(30)
            self.step(line)
            if name == 'holding':
                line.eq._input_guard.holding = True
            elif name == 'tainted':
                line.eq.last_transport_tainted = True
            elif name == 'slip':
                line.eq.slips += 1
            else:
                line.engine._connected_rate = SimpleNamespace(exchange=object())
            line.ec.moves += 1
            line.see()
            self.assertEqual((line.put_back, line.restores), (0, 1 if name == 'slip' else 0), name)
        line = Line()
        line.windows(12)
        self.step(line, bad=20)                              # further than the rates were measured over
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.put_back, 0, 'stale')
        # ... but the echo is right again: the rate policy starts afresh, it had asked for a retrain in this very tick
        self.assertEqual(line.restores, 1, 'stale')
        self.assertEqual(line.state['rollback'].skipped, 1)

    def test_rates_measured_before_a_rate_change_still_count(self):
        line = Line()
        line.windows(30)
        line.state = {'quality': Monitor()}                  # a new epoch on the same equalizer
        line.windows(10)
        self.step(line, bad=15)
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.restores, 1)
        self.assertAlmostEqual(line.eq.dt, -1.2e-4 * line.eq.k, places=9)

    def test_bad_windows_before_a_loss_of_audio_do_not_qualify_a_move_after_it(self):
        line = Line()
        line.windows(30)
        self.step(line)
        line.state['quality'].discarded_symbols += 200
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.restores, 0)

    def test_a_line_that_stays_worse_becomes_the_level(self):
        line = Line()
        line.windows(30)
        line.windows(rb.MAX_ROWS + 20, 1e-3)
        line.ec.moves += 1
        line.see()
        self.assertEqual(line.restores, 0)

    def test_off_by_default_and_checked(self):
        with mock.patch.dict(os.environ):
            del os.environ['V34_ECHO_ROLLBACK']
            self.assertFalse(rb.enabled())
            line = Line()
            line.windows(30)
            self.assertNotIn('rollback', line.state)
        with mock.patch.dict(os.environ, V34_ECHO_ROLLBACK='yes'), self.assertRaises(ValueError):
            rb.enabled()


class Policy(unittest.TestCase):
    def setUp(self):
        self.asked = []
        profile = dict(nonlinear=False, precoded=False, baud=24000 / 7)
        self.q = SimpleNamespace(windows=[], restores=0, discarded_symbols=0, invalid_batches=0, profile=profile)
        self.core = core = SimpleNamespace(_rx_state={'quality': self.q}, negotiated=SimpleNamespace(
            rx=SimpleNamespace(rate=33600, baud=24000 / 7, shaping=0)))
        self.polls = 0
        self.link = SimpleNamespace(stats={}, verify_state=None)
        engine = SimpleNamespace(connected=True, rx_bit_rate=33600, bit_rate=28800, _v42=self.link,
                                 v42_verify_connection=lambda link, rate: self.poll(rate),
                                 v42_verify_state=lambda link: link.verify_state,
                                 v42_cancel_verify=lambda link: self.cancel())
        control = SimpleNamespace(pending=None, engine=lambda: engine, core=lambda e: core,
                                  request=lambda p, **k: self.asked.append((self.now, p)) or True)
        self.rate = AutomaticRate(control)
        self.rate._evidence = lambda *a, **k: None
        self.rate._loss_worth_a_step = lambda *a: 1.0
        self.now = 100.0
        self.end = 0
        self.tick()

    answers = 0                                              # polls the far end still answers

    def poll(self, reverse_rate):
        self.link.verify_state = 'sent'
        self.polls += 1
        return .7

    def cancel(self):
        self.link.verify_state = None

    def answer(self):
        if self.link.verify_state == 'sent' and self.answers:
            self.answers -= 1
            self.link.verify_state = 'answered'

    def tick(self):
        self.answer()
        self.rate.tick(active=True, now=self.now)

    def windows(self, seconds, nmse, restore_every=None):
        for i in range(round(seconds / .16)):
            self.now += .16
            self.end += N
            self.q.windows.append(dict(end_interval=self.end, symbols=N, decision_nmse=nmse,
                                       decision_ceiling=9.3e-4, path_cost_per_symbol=.2))
            if restore_every and i % restore_every == 0:
                self.q.restores += 1
            self.tick()
            if self.asked:
                return

    def test_a_far_end_that_answers_is_left_alone(self):
        self.windows(3, 2.5e-4)
        self.windows(.8, 2e-3)
        self.q.restores += 1
        self.windows(.4, 2.5e-4)
        self.answers = 3
        self.windows(5, 2.5e-4)
        self.assertEqual(self.asked, [])

    def test_one_answer_through_a_lost_receiver_is_not_enough(self):
        self.windows(3, 2.5e-4)
        self.windows(.8, 2e-3)
        self.q.restores += 1
        self.answers = 1
        self.windows(5, 2.5e-4)
        self.assertEqual(self.polls, 2)
        self.assertEqual([p for _, p in self.asked], [3])

    def test_a_far_end_that_does_not_gets_one_resync(self):
        self.windows(3, 2.5e-4)
        self.windows(.8, 2e-3)
        self.q.restores += 1
        start = self.now
        self.windows(5, 2.5e-4)
        self.assertEqual([p for _, p in self.asked], [3])
        self.assertLess(self.asked[0][0] - start, 1.3)       # 0.7 s from the poll, then a new window

    def restored(self, healthy=.48):
        self.windows(3, 2.5e-4)
        self.q.restores += 1
        self.windows(healthy, 2.5e-4)

    def test_nothing_is_asked_after_a_pause_without_new_evidence(self):
        self.restored()
        self.now += 4
        self.rate.tick(active=False, now=self.now)
        self.tick()
        self.assertEqual(self.asked, [])
        self.windows(5, 2.5e-4)
        self.assertEqual(self.asked, [])                     # the question went with the pause
        self.assertIsNone(self.link.verify_state)

    def test_no_resync_without_a_new_window_after_the_deadline(self):
        self.restored()
        self.now += 4
        self.tick()
        self.assertEqual(self.asked, [])
        self.windows(.16, 2.5e-4)
        self.assertEqual([p for _, p in self.asked], [3])

    def test_the_cooldown_holds(self):
        self.restored()
        self.rate.next_action = self.now + 15
        self.windows(20, 2.5e-4)
        self.assertEqual(self.asked, [])

    def test_lost_audio_ends_the_question(self):
        self.restored()
        self.q.discarded_symbols += 300
        self.windows(5, 2.5e-4)
        self.assertEqual(self.asked, [])

    def test_the_time_to_answer_starts_when_the_poll_goes_out(self):
        self.restored(.16)
        self.link.verify_state = 'asked'                     # behind another enquiry
        self.windows(3, 2.5e-4)
        self.assertEqual(self.asked, [])
        self.link.verify_state = 'sent'
        start = self.now
        self.windows(3, 2.5e-4)
        self.assertEqual([p for _, p in self.asked], [3])
        self.assertGreaterEqual(self.asked[0][0] - start, .7)

    def test_a_second_restore_asks_again(self):
        self.restored(.32)
        self.q.restores += 1
        self.q.discarded_symbols += 1
        self.windows(5, 2.5e-4)
        self.assertEqual(self.polls, 2)
        self.assertEqual([p for _, p in self.asked], [3])

    def test_the_wait_for_the_echo_search_ends_at_one_moment(self):
        for gaps in (False, True):
            with self.subTest(gaps=gaps), mock.patch.dict(os.environ, V34_ECHO_ROLLBACK='1'):
                self.setUp()
                need = iter(np.linspace(1.5, 60, 1000))      # an estimate that keeps growing
                self.core._ec = SimpleNamespace(trained_in=6., time_to_find=lambda s, n: next(need))
                self.windows(3, 2.5e-4)
                start = self.now
                for i in range(60):
                    self.windows(.16, 2e-3)
                    if self.asked:
                        break
                    if gaps and i % 9 == 8:                  # each starts the bad seconds again
                        self.q.discarded_symbols += 100
                self.assertEqual([p for _, p in self.asked], [1])
                # 1.0 s of bad windows, the 3 s limit counted from the first, and at most one more second of them
                self.assertLess(self.asked[0][0] - start, 4.5 if gaps else 3.4)

    def test_no_resync_while_our_own_receiver_is_bad(self):
        self.windows(3, 2.5e-4)
        self.windows(.8, 2e-3)
        self.q.restores += 1
        self.windows(5, 2e-3)
        self.assertEqual([p for _, p in self.asked], [1])

    def test_bad_windows_before_the_restore_do_not_cost_a_retrain(self):
        self.windows(3, 2.5e-4)
        self.windows(.8, 2e-3)
        self.q.restores += 1
        self.windows(.2, 2.5e-4)
        self.answers = 3
        self.windows(5, 2.5e-4)
        self.assertEqual(self.asked, [])

    def test_a_restore_that_mends_nothing_delays_the_retrain_once(self):
        self.windows(3, 2.5e-4)
        start = self.now
        self.windows(.8, 2e-3)
        self.windows(20, 2e-3, restore_every=3)
        self.assertEqual(self.asked[0][1], 1)
        self.assertLess(self.asked[0][0] - start, 2.4)

    def test_another_disturbance_gets_its_own_look_only_after_a_steady_line(self):
        self.windows(3, 2.5e-4)
        for _ in range(3):
            self.windows(.8, 2e-3)
            self.q.restores += 1
            self.windows(.3, 2.5e-4)
            self.answers = 3
            self.windows(2.7, 2.5e-4)
        self.assertEqual(self.asked, [])
        self.windows(.8, 2e-3)
        self.q.restores += 1
        self.windows(.4, 2.5e-4)                             # not yet steady
        start = self.now
        self.windows(10, 2e-3, restore_every=2)
        self.assertLess(self.asked[0][0] - start, 1.4)


class Wait(unittest.TestCase):
    """time_to_find: is a moved echo what ails the receiver, and how long will finding it take."""

    def canceller(self, here, echo=.003, lost=4, noise=.2):
        from v34_echo import TRACK_RANGE, FarEchoCanceller
        ec = FarEchoCanceller()
        ec.enabled = True
        rng = np.random.default_rng(1)
        for i in range(12):
            rho = noise * rng.standard_normal(2 * TRACK_RANGE + 1)
            rho[TRACK_RANGE] = here if i >= 12 - lost else 1.0
            ec._blocks.append((rho * echo, np.full(len(rho), echo), 1.0))
        return ec

    def test_the_echo_left_its_place(self):
        need = self.canceller(0.0).time_to_find(1.1, 1e-3)
        self.assertAlmostEqual(need, (6 * .1) ** 2 * 1.0, delta=.1)      # 4 blocks halve the scatter of one

    def test_none_when_it_is_still_there_too_weak_to_matter_or_unknown(self):
        self.assertIsNone(self.canceller(1.0).time_to_find(1.1, 1e-3))
        self.assertIsNone(self.canceller(0.0, echo=1e-5).time_to_find(1.1, 1e-3))
        self.assertIsNone(self.canceller(0.0).time_to_find(.3, 1e-3))
        ec = self.canceller(0.0)
        ec.bypass = True
        self.assertIsNone(ec.time_to_find(1.1, 1e-3))


class Broadband(unittest.TestCase):
    def test_data_at_every_symbol_rate_and_nothing_else(self):
        from v34_echo import broadband
        rng = np.random.default_rng(1)
        n, t = 3400, np.arange(3400) / 8000
        for low, high in ((400, 2800), (320, 3550)):                     # 2400 and 3429 baud
            X = np.fft.rfft(rng.standard_normal(n))
            f = np.fft.rfftfreq(n, 1 / 8000)
            X[(f < low) | (f > high)] *= 1e-4
            self.assertTrue(broadband(np.fft.irfft(X, n)), (low, high))
        probe = sum(np.cos(2 * np.pi * 150 * k * t + k * k) for k in range(1, 26))
        for name, x in (('silence', np.zeros(n)), ('tone', np.sin(2 * np.pi * 1200 * t)), ('probe', probe)):
            self.assertFalse(broadband(x), name)


class Verify(unittest.TestCase):
    """V42Link.verify_connection against a real peer link."""

    def setUp(self):
        from v42_lapm import V42Link
        self.a, self.b = (V42Link(c, detect=False, bit_rate=28800, rtt_hint=.1) for c in (True, False))
        self.run_both(3)
        self.assertEqual((self.a.state, self.b.state), ('lapm', 'lapm'))

    @staticmethod
    def bits(link, n=576):
        return [link.tx_bit() for _ in range(n)]

    def run_both(self, seconds, hear=True, reach=True):
        for _ in range(round(seconds * 50)):
            x, y = self.bits(self.a), self.bits(self.b)
            if reach:
                self.b.rx_bits(x)
            if hear:
                self.a.rx_bits(y)

    def test_one_poll_one_answer(self):
        a = self.a
        limit = a.verify_connection()
        self.assertLess(limit, 1.0)
        self.assertEqual(a.verify_state, 'asked')
        self.run_both(.02)
        self.assertEqual(a.verify_state, 'sent')
        self.run_both(limit)
        self.assertEqual(a.verify_state, 'answered')
        self.assertGreater(a.verify_connection(2400), limit)            # a slow way back takes longer

    def test_no_answer(self):
        limit = self.a.verify_connection()
        self.run_both(limit, hear=False)
        self.assertEqual((self.a.verify_state, self.a.state), ('sent', 'lapm'))

    def test_behind_an_outstanding_poll_whose_late_final_does_not_count(self):
        a, b = self.a, self.b
        a.verify_connection()
        b.rx_bits(self.bits(a))
        late = self.bits(b)                                              # the first answer, still under way
        a.verify_connection()                                            # a new question
        timer, polls = a._t401_at, a.events.count('connection-verification poll sent')
        self.bits(a)                                                     # lost
        self.assertEqual((a._t401_at, a.verify_state), (timer, 'asked'))
        self.assertEqual(a.events.count('connection-verification poll sent'), polls)
        a.rx_bits(late)
        self.assertEqual(a.verify_state, 'asked')
        self.run_both(.5)                                                # now its own poll goes out
        self.assertEqual(a.verify_state, 'answered')
        self.assertEqual(a.events.count('connection-verification poll sent'), polls + 1)

    def test_a_retry_of_an_older_poll_starts_the_time_but_its_final_is_not_proof(self):
        a, b = self.a, self.b
        a.verify_connection()
        self.bits(a)                                                     # lost, and outstanding
        a.verify_connection()
        while a.verify_state == 'asked':
            b.rx_bits(self.bits(a, 8))                                   # until T401 repeats it
        self.assertEqual(a._tries, 1)
        self.run_both(.5)
        self.assertEqual(a.verify_state, 'answered')
        self.assertEqual(a.events.count('connection-verification poll sent'), 2)      # asked again after that final

    def test_an_older_poll_backed_off_is_repeated_within_one_plain_t401(self):
        a = self.a
        a.verify_connection()
        while a._tries < 3:
            self.bits(a)                                                 # no answers: each retry waits twice as long
        plain = a._t401_bits
        self.assertGreater(a._t401_at - a.bits_sent, 4 * plain)
        a.verify_connection()
        self.assertLessEqual(a._t401_at - a.bits_sent, max(plain, a._srtt + 4 * a._rttvar))
        self.assertEqual(a._tries, 3)                                    # N400 still counts them
        a._t401_at = a.bits_sent + 100
        a.verify_connection()
        self.assertEqual(a._t401_at, a.bits_sent + 100)                  # never later than it was

    def test_one_poll_when_a_timer_expires_on_the_same_bit(self):
        for timer in ('_t401_at', '_t403_at'):
            with self.subTest(timer=timer):
                self.setUp()
                a, b = self.a, self.b
                while a._tx:
                    self.bits(a, 1)
                a._t401_at = a._t403_at = None
                setattr(a, timer, a.bits_sent)
                seen = []
                received = b._on_s
                b._on_s = lambda f, c: (seen.append(bytes(f)) if f[2] & 1 else None, received(f, c))
                a.verify_connection()
                b.rx_bits(self.bits(a, 400))
                self.assertEqual(len(seen), 1)
                self.assertEqual(a.verify_state, 'sent')

    def test_a_busy_peer_answers_too(self):
        self.b.set_local_busy(True)
        self.run_both(.2)
        self.a.verify_connection()
        self.run_both(2.5)
        self.assertEqual(self.a.verify_state, 'answered')

    def test_data_under_way_is_delivered_once(self):
        a, b = self.a, self.b
        a.write(bytes(range(256)) * 8)
        self.run_both(.1)
        a.verify_connection()
        self.run_both(2)
        self.assertEqual(a.verify_state, 'answered')
        self.assertEqual(b.read(), bytes(range(256)) * 8)

    def test_a_new_connection_or_a_lost_one_forgets_it(self):
        a = self.a
        a.verify_connection()
        a.restart_establishment(physical_recovery=True)
        self.assertIn(a._probe if a.state != 'lapm' else a.verify_state, (None, 'asked'))
        self.setUp()
        a = self.a
        a.verify_connection()
        a.state = 'down'
        self.assertIsNone(a.verify_state)
        self.assertIsNone(a.verify_connection())


class Concurrent(unittest.TestCase):
    """The policy's calls and the sender's on one link: the policy's own path, with the real engine layer."""

    def engine(self):
        from v42_layer import V42Layer
        class Engine(V42Layer):
            bit_rate = rx_bit_rate = 28800
        v = Verify()
        v.setUp()
        eng = Engine()
        eng._v42_setup()
        eng._v42, eng.v42_mode = v.a, 'lapm'
        policy = AutomaticRate(SimpleNamespace(engine=lambda: eng))
        return eng, v.a, policy

    def test_the_sender_cannot_run_a_timer_while_it_is_being_moved(self):
        eng, link, policy = self.engine()
        policy._ask_far_end(link)
        eng.v42_tx_bits(576)
        link._t401_at = link.bits_sent + 10
        inside, sent = threading.Event(), threading.Event()
        bits, overtaken = link._t401_effective_bits, []

        def overlap():
            if threading.current_thread() is asker:
                inside.set()
                overtaken.append(sent.wait(.2))                          # false: the sender waits for the lock
            return bits()

        link._t401_effective_bits = overlap
        asker = threading.Thread(target=policy._ask_far_end, args=(link,))
        sender = threading.Thread(target=lambda: (inside.wait(2), eng.v42_tx_bits(576), sent.set()))
        for t in (asker, sender):
            t.start()
        for t in (asker, sender):
            t.join(5)
        self.assertTrue(sent.is_set())
        self.assertEqual(overtaken, [False])
        self.assertEqual(link._tries, 1)
        armed = link._t401_at
        self.assertGreater(armed, link.bits_sent + 576)                  # the one the sender set, not the old one
        eng.v42_tx_bits(576)
        self.assertEqual((link._tries, link._t401_at), (1, armed))

    def test_reading_and_cancelling_wait_for_the_lock_too(self):
        eng, link, policy = self.engine()
        policy.epoch = 1
        policy._ask_far_end(link)
        for call in (lambda: policy._follow_verify(0., link), policy._drop_verify, lambda: policy._ask_far_end(link)):
            done = threading.Event()
            with eng._v42_lock:
                t = threading.Thread(target=lambda: (call(), done.set()))
                t.start()
                self.assertFalse(done.wait(.1))
            t.join(5)
            self.assertTrue(done.is_set())

    def test_a_replaced_link_is_not_touched(self):
        eng, link, policy = self.engine()
        policy._ask_far_end(link)
        eng._v42 = object()
        self.assertIsNone(eng.v42_verify_connection(link))
        self.assertIsNone(eng.v42_verify_state(link))
        policy._drop_verify()
        self.assertEqual(link.verify_state, 'asked')


class Strength(unittest.TestCase):
    """_track follows an echo that moved and kept its size; one that changed size too is left alone, not subtracted
    where it no longer is."""

    def track(self, gain, shift=200, level=.1, seconds=16):
        from v34_echo import FarEchoCanceller
        rng = np.random.default_rng(3)
        n = seconds * 8000
        tx, rx = rng.normal(size=(2, n))
        delay, edge = 1000, 4 * 8000
        for lo, hi, d, g in ((delay, edge, delay, 1.0), (edge, n, delay + shift, gain)):
            rx[lo:hi] += g * level * tx[lo - d:hi - d]
        ec = FarEchoCanceller()
        ec.enabled, ec.d0, ec.w[0] = True, delay, level
        for k in range(0, n, 160):
            ec.push_tx(tx[k:k + 160])
            ec.process(rx[k:k + 160], k)
        return ec

    def test_inside_the_bounds(self):
        for gain in (.65, 1.0, 1.7):
            with self.subTest(gain=gain):
                ec = self.track(gain)
                self.assertEqual((ec.d0, ec.bypass), (1200, False))

    def test_outside_the_bounds_nothing_is_subtracted_at_the_old_place(self):
        for gain in (.35, .45, 2.2, 2.6):
            with self.subTest(gain=gain):
                ec = self.track(gain)
                # while old and new mix, a stronger echo can pass at its true place: subtracting there only helps
                self.assertTrue(ec.bypass or ec.d0 == 1200, (ec.d0, ec.moves))
                self.assertIn(ec.d0, (1000, 1200))

    def test_a_weak_echo_under_a_loud_far_end_stays_where_it_is(self):
        ec = self.track(1.0, shift=0, level=.02)
        self.assertEqual((ec.d0, ec.moves, ec.bypass), (1000, 0, False))


class Precoded(unittest.TestCase):
    def test_restore_and_hold_stay_off_with_a_precoder(self):
        from v34_transport import FeedbackValidity
        with mock.patch.dict(os.environ, V34_ECHO_ROLLBACK='1', V34_GAP_RECOVERY='0'):
            line = Line()
            line.state['quality'].profile = dict(precoded=True)
            line.windows(30)
            self.assertNotIn('rollback', line.state)
            guard = FeedbackValidity('hold')
            guard.precoded_data()
            self.assertFalse(guard.hold_dsp or guard.hold_carrier or guard.hold_timing or guard.discard_quality)
            split = FeedbackValidity('hold-dsp')
            split.precoded_data()
            self.assertTrue(split.hold_dsp)


class DamageWatch(unittest.TestCase):
    def test_a_retrain_clears_what_the_old_receiver_damaged(self):
        from v42_layer import V42Layer
        class Owner(V42Layer):
            bit_rate = 14400
        owner = Owner()
        owner._v42_setup()
        owner.start_v42(calling_party=True, rate=14400, detect=False)
        owner.v42_mode = 'lapm'
        link = owner._v42
        link.state = 'lapm'
        owner.v42_receive_lost()                                      # takes its mark
        link.stats['fcs_errors'] += 11
        owner._v42_rx_total += 20 * 14400
        owner.set_v42_rate(14400)                                     # a retrain completed at the same rate
        self.assertIsNone(owner.v42_receive_lost())
        link.stats['fcs_errors'] += 11                                # and the watch still works afterwards
        owner._v42_rx_total += 20 * 14400
        self.assertIn('receive path lost', owner.v42_receive_lost() or '')


class Quality(unittest.TestCase):
    def test_the_window_a_restore_falls_in_is_discarded(self):
        det = SimpleNamespace(m4=0, metric_offset=0.0, h=[0], pts=[1])
        q = DataQuality(det, SimpleNamespace(rate=33600, nonlinear=False), 24000 / 7)
        q.sample(decision=(0, 0, 0))
        det.m4 = 200
        q.receiver_restored((1.0, 400.0, 400))
        self.assertEqual((q.restores, q.discarded_symbols, len(q.windows)), (1, 400, 0))
        det.m4 = 500
        row = q.sample(decision=(1.0 + 600 * 3e-4, 1000.0, 1000))
        self.assertAlmostEqual(row['decision_nmse'], 3e-4)


class BroadbandTests(unittest.TestCase):
    def test_the_quick_way_for_prime_lengths_is_exact(self):
        import v34_echo
        rng, quick = np.random.default_rng(42), 0
        for n in (1, 2, 5, 255, 257, 563, 1201, 1202, 2404, 3000, 3407, 3408, 5003):
            for u in (rng.normal(size=n), rng.normal(size=n) + .402 * np.sin(1.4 * np.arange(n)), 1 + np.arange(n) % 2.,
                      np.sin(1.4 * np.arange(n)), np.zeros(n)):
                quick += v34_echo._padded(n) is not None
                power = np.abs(np.fft.rfft(u)) ** 2
                got = v34_echo._power_sums(u)
                np.testing.assert_allclose(got, (power.sum(), (power ** 2).sum()), rtol=1e-9)
                spec = np.abs(np.fft.rfft(u * np.hanning(n))) ** 2
                want = spec.sum() > 0 and spec.sum() ** 2 > v34_echo.MIN_SPREAD * len(spec) * (spec ** 2).sum()
                self.assertEqual(v34_echo.broadband(u), want)
        self.assertGreater(quick, 20)


if __name__ == '__main__':
    unittest.main()
