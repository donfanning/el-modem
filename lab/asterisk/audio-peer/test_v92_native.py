"""The compiled 32-state trellis of the V.92 PCM upstream (V92_NATIVE=1) decides exactly as the Python one."""
import copy
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

import dsp_native
import v92_pcm_upstream as pu
import v92_phase4_controller as controller
import v92_pcm_upstream_rx as rx


def profile(rng, sizes):
    levels = tuple(tuple(np.cumsum(rng.integers(1, 6, size=n) * 8.).tolist()) for n in sizes)
    sets = tuple(int(s) for s in rng.integers(0, len(sizes), size=12))
    moduli = tuple(2 * len(levels[s]) // (2 if i % 4 == 3 else 1) for i, s in enumerate(sets))
    return pu.PcmUpstreamProfile(levels, sets, moduli, trellis=1)


@unittest.skipUnless(dsp_native.load("V92Trellis"), "the compiled module is not installed")
class NativeTrellisTests(unittest.TestCase):
    def pair(self, prof, **options):
        made = []
        for switch in "01":
            with mock.patch.dict(os.environ, V92_NATIVE=switch):
                made.append(rx._SoftTrellis32(prof, **options))
        self.assertIsNone(made[0]._native)
        self.assertIsNotNone(made[1]._native)
        return made

    def test_same_path(self):
        rng, decided = np.random.default_rng(92), 0
        for case in range(60):
            prof = profile(rng, rng.choice((1, 2, 3, 10, 19, 64), size=rng.integers(1, 7)).tolist())
            both = self.pair(prof, candidates=int(rng.integers(1, 5)), traceback_groups=int(rng.choice((1, 2, 8, 64))))
            if case % 3 == 0:
                for trellis in both:
                    trellis.any_state()
            tx, frames = pu.PcmUpstreamTransmitter(prof, record=True), 12 if case % 4 else 40
            for _ in range(frames):
                tx.encode_frame(rng.integers(0, 2, prof.bits_per_frame).tolist())
            line = np.array(tx.levels) + rng.normal(size=len(tx.levels)) * rng.choice((0, 3, 30))
            if case % 5 == 0:
                line = np.round(line / 4) * 4                                 # halfway between two points
            if case % 7 == 0:
                line = rng.normal(size=len(line)) * 1000                      # nothing we know
            for number, group in enumerate(line.reshape(-1, 4)):
                a, b = (trellis.push(group) for trellis in both)
                self.assertEqual(a, b)
                decided += len(a)
                if number % 23 == 22:
                    self.assertEqual(*(trellis.flush() for trellis in both))
            self.assertEqual(*(trellis.flush() for trellis in both))
            self.assertEqual(*(trellis.flush() for trellis in both))
        self.assertGreater(decided, 1000)

    def test_no_path(self):
        """Values that are no numbers are refused and leave everything as it was."""
        rng = np.random.default_rng(3)
        prof = profile(rng, (10,))
        both = self.pair(prof, traceback_groups=2)
        for turn in range(12):
            for bad in (math.nan, math.inf, 1e200):
                values = rng.normal(size=4) * 100
                values[turn % 4] = bad
                for trellis in both:
                    with self.assertRaisesRegex(ValueError, "no valid 32-state"):
                        with np.errstate(all="ignore"):
                            trellis.push(values)
            values = rng.normal(size=4) * 100
            self.assertEqual(*(trellis.push(values) for trellis in both))

    def test_limits_beyond_all_there_is(self):
        prof = pu.PcmUpstreamProfile(((8., 16.),), (0,) * 12, (4, 4, 4, 2) * 3, trellis=1)
        both = self.pair(prof, candidates=2 ** 70, traceback_groups=2 ** 70)
        for _ in range(5):
            self.assertEqual(*(trellis.push([8., -16., 8., 7.]) for trellis in both))
        self.assertEqual(*(trellis.flush() for trellis in both))

    def test_levels_that_are_no_numbers(self):
        for level in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                pu.PcmUpstreamProfile(((8., level),), (0,) * 12, (4, 4, 4, 2) * 3, trellis=1)

    def test_labels_depend_on_the_last_two_bits(self):
        labels = rx._pair_labels(64)
        for a in range(-64, 64):
            for b in range(-64, 64):
                self.assertEqual(labels[a + 64, b + 64], rx._pair_labels(4)[4 + (a & 3), 4 + (b & 3)])

    def test_wrong_tables_are_refused(self):
        made, tables = dsp_native.load("V92Trellis").V92Trellis, ([[-1., 1.]], [0] * 12, bytes(16), bytes(2048), 2, 8)
        made(*tables)
        made(*tables[:4], sys.maxsize, sys.maxsize).push([0.] * 4)                    # more than there are is no error
        for at, wrong in ((0, [[1.]]), (0, [[]]), (1, [1] * 12), (2, bytes(15)), (2, b"\x08" * 16), (3, bytes(2047)),
                          (3, b"\x20" * 2048), (4, 0), (5, 0)):
            with self.assertRaises(ValueError):
                made(*tables[:at], wrong, *tables[at + 1:])


@unittest.skipUnless(dsp_native.load("v92_faults"), "the compiled module is not installed")
class NativeFramesTests(unittest.TestCase):
    """Whole data frames in the compiled module, against frame by frame: bits, counters and what is carried on."""

    def line(self, rng, prof, frames, size):
        """What a sender of HDLC flags and random octets puts on the line, scrambled."""
        tx, register, line = pu.PcmUpstreamTransmitter(prof, record=True), [0] * 23, []
        for _ in range(frames):
            bits = ([0, 1, 1, 1, 1, 1, 1, 0] * 13)[:size] if rng.random() < .5 else rng.integers(0, 2, size).tolist()
            scrambled = []
            for bit in bits:
                scrambled.append(bit ^ register[4] ^ register[22])
                register = [scrambled[-1], *register[:22]]
            tx.encode_frame(scrambled)
        return np.array(tx.levels)

    def held(self, receiver):
        slip = receiver.slip
        return (receiver.state, receiver.frames, receiver.lost_frames, receiver.consecutive_lost_frames,
                receiver.max_consecutive_lost_frames, receiver.soft_representative_corrections,
                receiver.trellis_violations, receiver._soft_input_frames, list(receiver.delay_steps), receiver.failure,
                list(receiver._rx.conv.d), receiver._rx._sign, receiver._reg, list(receiver._soft_ks), copy.copy(receiver.frame_states),
                repr([float(v) for v in receiver._pending]), repr([float(v) for v in slip.recent]), slip.waiting,
                slip._faults,
                slip._ones, slip._fruitless, slip._pending)

    def test_same_bits_and_state(self):
        rng = np.random.default_rng(94)
        seen = dict(bits=0, lost=0, steps=0, violations=0, runs=0)
        run = rx.PcmUpstreamStreamReceiver._run
        def counted(receiver):
            did = run(receiver)
            seen["runs"] += did
            return did
        for case in range(40):
            prof = profile(rng, rng.choice((2, 3, 10, 19, 40), size=rng.integers(1, 7)).tolist())
            size = prof.bits_per_frame
            line = self.line(rng, prof, 260, size) + rng.normal(size=12 * 260) * rng.choice((0, 2, 12))
            if case % 3 == 0:                                                   # samples go missing, or too many arrive
                at = 12 * 90 + int(rng.integers(0, 12))
                line = np.concatenate((line[:at], line[at + int(rng.integers(1, 12)):]))
            if case % 5 == 0:
                line[1500:1600] = 3000.                                         # beyond every point
            if case % 11 == 5:
                line[2000] = math.nan
            chunks, results = rng.integers(1, 700, 40), []
            for switch in "01":
                with (mock.patch.dict(os.environ, V92_NATIVE=switch),
                      mock.patch.object(rx.PcmUpstreamStreamReceiver, "_run", counted)):
                    receiver = rx.PcmUpstreamStreamReceiver(prof, "pcmu", decoder_mode="viterbi32", gain=1.25,
                                                            viterbi_traceback_groups=int((64, 16, 7)[case % 3]))
                    receiver.state = receiver.DATA
                    receiver.slip.hdlc = case % 4 != 3
                    receiver.slip.idle = case % 8 == 7
                    receiver.frame_states = [] if case % 2 else None
                    rows, at = [], 0
                    for chunk in chunks:
                        receiver.feed_samples(1.25 * line[at:at + chunk])
                        at += chunk
                        rows.append((self.held(receiver), receiver.take_bits()))
                    results.append(rows)
            for n, (python, native) in enumerate(zip(*results)):
                self.assertEqual(python[1], native[1], (case, n))
                for field, (one, other) in enumerate(zip(python[0], native[0])):
                    self.assertEqual(one, other, (case, n, field))
            (_, _, lost, *_), _ = rows[-1]
            seen["lost"] += lost
            seen["steps"] += len(rows[-1][0][8])
            seen["violations"] += rows[-1][0][6]
            seen["bits"] += sum(len(bits) for _, bits in rows)
        self.assertGreater(min(seen.values()), 3, seen)

    def test_same_faults(self):
        rng, found = np.random.default_rng(95), set()
        for case in range(60):
            prof = profile(rng, rng.choice((1, 2, 3, 10, 40), size=rng.integers(1, 7)).tolist())
            line = self.line(rng, prof, 24, prof.bits_per_frame) + rng.normal(size=12 * 24) * rng.choice((0, 2, 12))
            if case % 4 == 0:
                line = np.round(line / 4) * 4                                   # halfway between two points
            for hdlc in (False, True):
                slip = rx.PcmUpstreamStreamReceiver(prof, "pcmu", decoder_mode="viterbi32").slip
                slip.hdlc = hdlc
                counts = []
                for switch in "01":
                    with mock.patch.dict(os.environ, V92_NATIVE=switch):
                        counts.append([slip._count(line.tolist(), offset) for offset in range(12)])
                self.assertEqual(*counts)
                found |= set(counts[0])
        self.assertGreater(len(found), 8)

    def test_values_that_are_no_numbers(self):
        prof = profile(np.random.default_rng(96), (3,))
        self.assertIsNone(rx._HardFrames(prof).faults([math.nan] * 24, False))
        with mock.patch.dict(os.environ, V92_NATIVE="1"):
            trellis = rx._SoftTrellis32(prof)._native
        past = False, 0, 0, []
        for bad in (math.nan, math.inf, 1e200):
            self.assertIsNone(trellis.receive([bad] * 12, [2] * 12, 12, past))
        for wrong in (([0.] * 11, [2] * 12, 12, past), ([0.] * 12, [0] * 12, 12, past), ([0.] * 12, [2] * 12, 0, past),
                      ([0.] * 12, [2] * 12, 101, past), ([0.] * 12, [2] * 12, 12, (False, 0, 32, [])),
                      ([0.] * 12, [2] * 12, 12, (False, 0, 0, [0] * 12))):
            with self.assertRaises(ValueError):
                trellis.receive(*wrong)


@unittest.skipUnless(dsp_native.load("v92_decide"), "the compiled module is not installed")
class NativeDecisionTests(unittest.TestCase):
    def test_same_level_and_spacing(self):
        rng = np.random.default_rng(93)
        for size in (0, 1, 5, 12, 160, 333):
            levels = [np.sort(rng.integers(-40, 40, 2 * int(rng.integers(1, 30))) * 8.) for _ in range(12)]
            points = np.concatenate((rng.integers(-100, 100, size // 2) * 4., rng.normal(0, 200, size - size // 2)))
            at = int(rng.integers(0, 12))
            both = []
            for switch in "01":
                with mock.patch.dict(os.environ, V92_NATIVE=switch):
                    both.append(controller._decide(points, levels, at))
            for python, native in zip(*both):
                np.testing.assert_array_equal(python, native)


if __name__ == "__main__":
    unittest.main()
