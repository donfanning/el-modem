"""A far-end rate exchange (V.34 11.6) that follows a step in the network delay.

When the delay towards the far end grows, the far end loses us and asks for an exchange, and our echo from its
hybrid moves by the same step. The canceller, still at the old place, then adds an echo instead of removing one,
and B1 failed (TuxedoCat and Party Bowl, 2026-12). Functional test on paired modems, not a line qualification.
"""
import struct
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v34_answer_modem import V34AnswerModem
from v34_echo import FarEchoCanceller
from v34_modem import V34Modem
from v34_rate_live import KnownSignalEcho


class EchoStepTests(unittest.TestCase):
    ONE_WAY = 800                        # samples each way
    ECHO = 0.03                          # our echo, 30 dB below the far end's signal

    def call(self, step, then=(), echo=ECHO):
        c, a = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
        to_answer = deque([0.0] * self.ONE_WAY)
        to_caller = deque([0.0] * self.ONE_WAY)
        sent = np.zeros(8192)            # the caller's recent transmit, for the echo
        delay = [2 * self.ONE_WAY]

        def tick():
            nonlocal sent
            ct = np.asarray(c.tx_samples(160), float)
            at = np.asarray(a.tx_samples(160), float)
            to_answer.extend(ct)
            to_caller.extend(at)
            sent = np.r_[sent[160:], ct]
            end = len(sent) - delay[0]
            heard = np.array([to_caller.popleft() for _ in range(160)]) + echo * sent[end - 160:end]
            a.feed_pcm(struct.pack('<160h', *(int(to_answer.popleft()) for _ in range(160))))
            c.feed_pcm(struct.pack('<160h', *np.clip(np.round(heard), -32768, 32767).astype(int)))

        for _ in range(2500):
            tick()
            if c.connected and a.connected:
                break
        self.assertTrue(c.connected and a.connected, (c.events[-5:], a.events[-5:]))
        self.assertTrue(c.caller._ec.enabled, 'the echo was not worth cancelling: the test proves nothing')
        core, place = c.caller, c.caller._ec.d0
        for _ in range(25):
            tick()
        delay[0] += step
        a.request_rate_change(33600)
        for _ in range(500):
            tick()
            if getattr(c.caller, '_rate_epoch', 0) and getattr(a.answerer, '_rate_epoch', 0):
                break
        for more in then:
            for _ in range(15):
                tick()
            delay[0] += more
        if then:
            for _ in range(60):
                tick()
            stats = core._p4rcv.eq.decision_stats
            before = list(stats)
            for _ in range(25):
                tick()
            self.error = (stats[0] - before[0]) / (stats[1] - before[1])
        return c, core, place

    @patch.dict('os.environ', {'V34_CONNECTED_RATE': '1', 'V34_PHASE4_EQ_SPAN': '24', 'V34_NATIVE_TRELLIS': '1',
                               'V34_CALLER_RETRAIN': '1', 'V34_ANSWERER_RETRAIN': '1'})
    def test_the_exchange_completes_after_the_echo_moves(self):
        for step in (239, 560, -240, 0):
            with self.subTest(step=step):
                c, core, place = self.call(step)
                self.assertIs(c.caller, core, ('fell back to a full retrain', c.events[-6:]))
                self.assertEqual(getattr(core, '_rate_epoch', 0), 1, c.events[-6:])
                self.assertEqual(core._connected_rate.completed[-1]['origin'], 'peer')
                self.assertEqual(core.rx_qualification['bit_errors'], 0)
                self.assertEqual(c.rx_bit_rate, 33600)
                self.assertLessEqual(abs(core._ec.d0 - place - step), 2)


    @patch.dict('os.environ', {'V34_CONNECTED_RATE': '1', 'V34_PHASE4_EQ_SPAN': '24', 'V34_NATIVE_TRELLIS': '1',
                               'V34_CALLER_RETRAIN': '1', 'V34_ANSWERER_RETRAIN': '1'})
    def test_data_recovers_when_the_echo_moves_again_after_the_exchange(self):
        # live: the far side's buffer settled in further steps within half a second of the exchange
        c, core, place = self.call(240, then=(160, 80), echo=0.018)     # 35 dB down, as measured on that call
        self.assertIs(c.caller, core, ('fell back to a full retrain', c.events[-6:]))
        self.assertLessEqual(abs(core._ec.d0 - place - 480), 2)
        self.assertLess(self.error, 6e-4)


class KnownSignalTrackingTests(unittest.TestCase):
    def canceller(self, seed, level):
        rng = np.random.default_rng(seed)
        ec = FarEchoCanceller()
        transmit = rng.normal(0, 1000, 48000)
        ec.push_tx(transmit)
        ec.enabled, ec.d0 = True, 5000
        ec.w[:] = 0
        ec.w[14:56] = level * 0.02                       # a fitted path is about 42 taps long
        ec.w[[24, 27, 33]] = level * np.array([1.0, -0.5, 0.25])
        return ec, transmit, rng

    def error(self, ec, rng, n0, n, moved):
        missed = ec._regressors(n0, n, ec.d0 + moved) @ ec.w - ec._regressors(n0, n, ec.d0) @ ec.w
        return missed + rng.normal(0, 60, n)

    def test_a_weak_echo_is_found_and_one_in_place_is_left_alone(self):
        for moved in (239, -300, 0):
            with self.subTest(moved=moved):
                ec, _, rng = self.canceller(5, 0.02)
                shifts = []
                for n0 in range(20000, 32000, 300):
                    shifts.append(ec.track_known(self.error(ec, rng, n0, 356, moved - sum(shifts)), n0))
                self.assertEqual(sum(shifts), moved)
                self.assertEqual(ec.d0, 5000 + moved)
                self.assertEqual(ec.moves, int(bool(moved)))

    def test_a_remainder_of_an_echo_in_place_does_not_move_it(self):
        # live: the path had changed a little, and its remainder 24 samples on was significant but too weak to be it
        ec, _, rng = self.canceller(5, 0.02)
        for n0 in range(20000, 44000, 300):
            remainder = 0.3 * ec._regressors(n0, 356, 5024) @ ec.w
            ec.track_known(remainder + rng.normal(0, 5, 356), n0)
        self.assertEqual((ec.moves, ec.d0), (0, 5000))

    def test_noise_alone_never_moves_it(self):
        for seed in range(8):
            ec, _, rng = self.canceller(seed, 0.02)
            for n0 in range(20000, 44000, 300):
                ec.track_known(rng.normal(0, 200, 356), n0)
            self.assertEqual((ec.moves, ec.d0), (0, 5000))

    def test_a_batch_begun_before_another_tracker_acts_is_discarded(self):
        def moved_and_back(ec):
            ec.d0, ec.moves = ec.d0, ec.moves + 2         # A, B, A: the position alone does not show it

        def bypassed(ec):
            ec.bypass = True

        for act in (moved_and_back, bypassed):
            with self.subTest(act=act.__name__):
                ec, _, _ = self.canceller(5, 0.02)
                reader = SimpleNamespace(lag=0, LEAD=0, delay=0, spl=2, fc=0)
                eq = SimpleNamespace(R=reader, k=0, dt=0.0, phase=0.0, h=np.ones(1, complex), _offs=np.zeros(1))
                tap, seen = KnownSignalEcho(ec, eq, 19800), []
                ec.track_known = lambda r, n0: seen.append((n0, r.copy()))

                def feed(count, error):
                    for _ in range(count):
                        tap.before()
                        tap.after(error)
                        eq.k += 1

                feed(100, 1 + 0j)
                ec._known.append('evidence from before')
                act(ec)
                eq.h = np.full(1, 3 + 0j)
                feed(127, 2 + 0j)
                self.assertEqual((seen, len(ec._known)), ([], 0))
                feed(1, 2 + 0j)
                self.assertEqual([n0 for n0, _ in seen], [19800 + 2 * 100])
                self.assertEqual(set(seen[0][1][:256:2]), {6.0})          # only fresh errors, on the fresh taps

    def test_phase_4_reports_from_the_burn_in_to_e(self):
        from v34_call import P4_MP_BURNIN_SYMBOLS, follow_echo_in_phase4
        ec, _, _ = self.canceller(5, 0.02)
        eq = SimpleNamespace(residual_tap=None)
        rcv = SimpleNamespace(eq=eq, idx=[0] * (P4_MP_BURNIN_SYMBOLS - 1), b1_symbol=None)
        engine = SimpleNamespace(_ec=ec)
        follow_echo_in_phase4(engine, rcv, 700)
        self.assertIsNone(eq.residual_tap)                                  # the equalizer is still converging
        rcv.idx.append(0)
        follow_echo_in_phase4(engine, rcv, 700)
        tap = eq.residual_tap
        self.assertEqual((tap.ec, tap.eq, tap.source), (ec, eq, 700))
        follow_echo_in_phase4(engine, rcv, 700)
        self.assertIs(eq.residual_tap, tap)                                 # and keeps what it has gathered
        rcv.b1_symbol = 2000
        follow_echo_in_phase4(engine, rcv, 700)
        self.assertIsNone(eq.residual_tap)                                  # B1 is captured undecided
        for canceller in (None, SimpleNamespace(enabled=False, learner=None)):
            rcv.b1_symbol, engine._ec = None, canceller
            follow_echo_in_phase4(engine, rcv, 700)
            self.assertIsNone(eq.residual_tap)

    def test_a_tone_or_silence_is_no_evidence(self):
        for transmit in (np.zeros(48000), 3000 * np.cos(2 * np.pi * 1200 * np.arange(48000) / 8000)):
            ec, _, _ = self.canceller(1, 0.02)
            ec._tx.restart(0)
            ec.push_tx(transmit)
            for n0 in range(20000, 30000, 300):
                self.assertEqual(ec.track_known(ec._regressors(n0, 356, 5100) @ ec.w, n0), 0)


if __name__ == '__main__':
    unittest.main()
