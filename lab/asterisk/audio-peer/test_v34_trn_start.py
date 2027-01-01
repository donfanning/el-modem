"""A phase-4 TRN that doesn't start as 10.1.3.8 says: the scrambler carried on, also differentially
coded."""
import itertools
import math
import unittest

import numpy as np

import v34_mp
import v34_rx
import v34_tx as tx


def carried_on(role, seed=5):
    sc = tx.Scrambler(role)
    sc.reg = [int(b) for b in np.random.default_rng(seed).integers(0, 2, 23)]
    return sc


def bits_of(symbols, constellation):
    if constellation == 4:
        return v34_rx._interleave(v34_rx.slice4(symbols))
    q, n = zip(*(v34_rx.slice16(v) for v in symbols))
    return v34_rx._interleave4(np.array(n), np.array(q))


def far_end(role, constellation, rotation, count=600):
    """(how it starts, its symbols): rotation None for absolute coding, else differential coding from that rotation."""
    start = v34_rx.TrnStart(carried_on(role).reg, rotation)
    return start, start.symbols(count, role, constellation)


class ScramblerState(unittest.TestCase):
    def test_state_is_read_from_the_bits_even_with_errors(self):
        for role in ("answer", "call"):
            for constellation in (4, 16):
                with self.subTest(role=role, constellation=constellation):
                    sc = carried_on(role)
                    want = list(sc.reg)
                    symbols, _ = tx.trn_symbols(200, role, constellation, scrambler=sc)
                    bits = bits_of(symbols, constellation)
                    self.assertEqual(v34_rx.scrambler_before(bits, role), want)
                    bits[[7, 90, 200]] ^= 1
                    self.assertEqual(v34_rx.scrambler_before(bits, role), want)

    def test_other_bits_have_no_state(self):
        bits = np.random.default_rng(1).integers(0, 2, 400)
        self.assertIsNone(v34_rx.scrambler_before(bits, "answer"))
        symbols, _ = tx.trn_symbols(100, "call")
        self.assertIsNone(v34_rx.scrambler_before(bits_of(symbols, 4), "answer"))


class ReadFromTheLine(unittest.TestCase):
    class Line:
        """Phase 3's equalizer over symbols that are already clean."""
        LEAD, spl, lag, baud, role, delay, moved = 4, 2.0, 0, 3200, "answer", 0.25, 0.25

        def __init__(self, symbols):
            self.y = symbols

        def update_baseband(self, x):
            return x

        def equalize(self, k0, count):
            y = self.y[k0:k0 + count]
            return y if abs(self.delay - self.moved) < .1 else y + 2 * np.random.default_rng(3).normal(size=len(y))

    def test_the_symbols_may_have_moved_since_phase_3(self):                   # each clock may be 0.01 % off
        want, trn = far_end("answer", 4, None)
        since = 12000
        line = self.Line(np.concatenate([np.zeros(since), tx.s_signal(128), tx.s_signal(16, True), trn]))
        for moved in (-1.25, 1.0, 5.0):
            line.moved = moved
            got = v34_rx.read_trn_start(line, np.zeros(2 * len(line.y)), 2 * since, 4)
            self.assertEqual(None if got is None else got.scrambler, want.scrambler if abs(moved) < 2 else None)
            self.assertEqual(line.delay, .25)

    def test_the_search_may_begin_at_the_end_of_s(self):      # where the turn to S-bar was heard, and not S before it
        want, trn = far_end("answer", 4, None)
        line = self.Line(np.concatenate([np.zeros(500), tx.s_signal(128), tx.s_signal(16, True), trn]))
        for since in (500, 628 - 24, 628):
            with self.subTest(since=since):
                got = v34_rx.read_trn_start(line, np.zeros(2 * len(line.y)), 2 * since, 4)
                self.assertEqual(got.scrambler, want.scrambler)

    def test_phase_and_place_do_not_matter(self):
        for constellation, lead, turn, rotation in itertools.product((4, 16), (60, 61), (0.0, 1.0, 2.5), (None, 0, 3)):
            with self.subTest(constellation=constellation, lead=lead, turn=turn, rotation=rotation):
                want, trn = far_end("answer", constellation, rotation)
                trn = trn * abs(tx.P0) / math.sqrt(tx.constellation_power(constellation))
                y = np.concatenate([np.zeros(lead), tx.s_signal(128), tx.s_signal(16, True), trn]) * np.exp(1j * turn)
                noise = np.random.default_rng(2).normal(size=(2, len(y))) * 0.03
                line = self.Line(y + noise[0] + 1j * noise[1])
                got = v34_rx.read_trn_start(line, np.zeros(2 * len(y)), 0, constellation)
                self.assertEqual((got.scrambler, got.rotation), (want.scrambler, rotation))


class FollowedByTheReceiver(unittest.TestCase):
    class Eq:
        """An equalizer whose output is the sent symbol."""
        def __init__(self, symbols):
            self.symbols, self.k, self.L, self.h = symbols, 0, 24, np.ones(24, complex)
            self.phase = self.freq = self.dt = 0.0
            self.last_window, self._step_profile = None, None
            self._input_guard = v34_rx.InputPowerGuard("silence")
            self._input_guard.arm = lambda: None

        def available(self):
            return len(self.symbols)

        def step(self, decide):
            y = self.symbols[self.k]
            self.k += 1
            decide(y)
            return y

    def test_the_answering_receiver_finds_the_start_itself(self):
        for constellation, rotation in itertools.product((4, 16), (None, 2)):
            with self.subTest(constellation=constellation, rotation=rotation):
                want, symbols = far_end("call", constellation, rotation)
                rcv = v34_rx.Phase4Receiver(None, 0, "call", eq=self.Eq(symbols), constellation=constellation)
                rcv.feed(None)
                self.assertEqual((rcv.trn_start.scrambler, rcv.trn_start.rotation), (want.scrambler, rotation))
                self.assertEqual(sum(rcv.mismatch), 0)
                np.testing.assert_allclose(rcv.known_trn(600), symbols, atol=1e-9)

    def test_one_mp_and_e_after_it_are_read(self):
        mp = v34_mp.build_mp(1, max_c2a=14, max_a2c=14, ack=1, mask=(1 << 14) - 1, precoder=[0] * 6)
        for role, constellation, rotation in itertools.product(("call", "answer"), (4, 16), (None, 2)):
            with self.subTest(role=role, constellation=constellation, rotation=rotation):
                start, trn = far_end(role, constellation, rotation, 512)
                sc = tx.Scrambler(role)
                sc.reg = list(start.scrambler)
                tx.trn_symbols(512, role, constellation, scrambler=sc)       # the scrambler as TRN leaves it
                after, z = tx.bit_symbols(mp + [1] * 20, role, sc, tx.trn_last_rotation(trn, constellation), constellation)
                data = tx.bit_symbols(np.random.default_rng(4).integers(0, 2, 1200).tolist(), role, sc, z, constellation)[0]
                rcv = v34_rx.Phase4Receiver(None, 0, role, eq=self.Eq(np.concatenate([trn, after, data])),
                                            constellation=constellation)
                rcv.feed(None)
                self.assertEqual((rcv.trn_end, len(rcv.frames), rcv.frames[-1:]), (512, 2, ["E"]))
                self.assertEqual(rcv.b1_symbol, 512 + len(after))

    def test_a_cleared_scrambler_is_left_alone(self):
        symbols, _ = tx.trn_symbols(600, "call", 16)
        rcv = v34_rx.Phase4Receiver(None, 0, "call", eq=self.Eq(symbols), constellation=16)
        rcv.feed(None)
        self.assertIsNone(rcv.trn_start)
        self.assertEqual(sum(rcv.mismatch), 0)


if __name__ == "__main__":
    unittest.main()
