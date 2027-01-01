"""The compiled V.42 framer (V42_NATIVE=1) does what the Python one does, bit for bit."""
import copy
import itertools
import os
import random
import unittest
from unittest import mock

import dsp_native
from test_v42_layer import BitEngine
from v42_lapm import FLAG_BITS, _Hdlc, _stuffed


def line(rng, count):
    """Frames good, damaged, cut short, too long and too short, between flags, shared zeros, marks and noise."""
    bits = []
    for _ in range(count):
        kind = rng.randrange(9)
        size = rng.choice((0, 1, 2, 3, 4, 5, 20, 131, 300))
        frame = _stuffed(bytes(rng.choice((0, 0xFF, 0x7E, 1, 3, rng.randrange(256))) for _ in range(size)))
        if kind == 1:
            frame[rng.randrange(len(frame))] ^= 1
        elif kind == 2:
            del frame[rng.randrange(len(frame)):]
        elif kind == 3:
            frame = [1] * rng.randrange(1, 40)
        elif kind == 4:
            frame = [rng.randrange(2) for _ in range(rng.randrange(1, 60))]
        elif kind == 5:
            frame = FLAG_BITS[1:] * rng.randrange(1, 20)                     # one zero for two flags
        elif kind == 6:
            frame = [0, 1] * rng.randrange(1, 1300)                          # never closed in time
        bits += FLAG_BITS * rng.randrange(3) + frame + FLAG_BITS[:rng.choice((8, 8, 8, 7, 3))]
    return bits



def difference(a, b, where=""):
    """Where two results first differ: unittest takes minutes to show it for long ones."""
    if type(a) in (list, tuple) and type(a) is type(b) and len(a) == len(b):
        return next((found for i, pair in enumerate(zip(a, b)) if (found := difference(*pair, f"{where}[{i}]"))), None)
    return None if a == b else f"{where}: {a!r:.200} and {b!r:.200}"


@unittest.skipUnless(dsp_native.load("hdlc_run"), "the compiled module is not installed")
class NativeFramerTests(unittest.TestCase):
    def both(self, action):
        out = []
        for native in "01":
            with mock.patch.dict(os.environ, V42_NATIVE=native):
                out.append(action())
        self.assertIsNone(difference(*out))
        return out[0]

    def test_every_run_ends_alike(self):
        rng = random.Random(42)
        framers, frames, kinds = [], 0, set()
        for native in "01":
            with mock.patch.dict(os.environ, V42_NATIVE=native):
                framers.append(_Hdlc())
        state = lambda framer: {k: v for k, v in vars(framer).items() if k != "_native"}
        for _ in range(60):
            bits, at = line(rng, 20), 0
            while at < len(bits):
                part = bits[:at + rng.choice((1, 7, 79, 672, 5000))]
                form = rng.choice((list, bytes, lambda b: [bool(x) for x in b]))
                ends = []
                for framer in framers:
                    ends.append(framer.run(framer.line_bits(form(part)), at))
                self.assertEqual(*ends)
                self.assertEqual(*map(state, framers))
                at = ends[0][0]
                for frame, ok in ends[0][1]:
                    frames += 1
                    kinds.add((frame is None, ok))
        self.assertGreater(frames, 300)
        self.assertEqual(kinds, {(True, False), (False, False), (False, True)})
        self.assertGreater(framers[0].overlong, 0)
        self.assertGreater(framers[0].max_continuous_flags, 15)

    def test_nothing_received(self):
        self.assertEqual(self.both(lambda: _Hdlc().run([], 0)), (0, []))

    def test_a_frame_for_the_line(self):
        native = dsp_native.load("hdlc_frame")
        rng = random.Random(3)
        for size in (0, 1, 2, 3, 128, 400):
            for frame in (bytes(size), b"\xff" * size, rng.randbytes(size)):
                self.assertEqual(list(native.hdlc_frame(frame)), FLAG_BITS + _stuffed(frame))

    def call(self, group, compression):
        """Two ends with data both ways and one bit in 9000 wrong; what every block left behind."""
        rng, rows = random.Random(5), []
        ends = [BitEngine(33600), BitEngine(33600)]
        text = [rng.randbytes(9000), b"\x7e\xff\x00 the same again" * 500]
        for i, end in enumerate(ends):
            end.start_v42(i == 0, rate=33600, compression=compression)
            end.v42_feed_bytes(text[i])
        for turn in range(700):
            count = (79, 672, 17, 1136)[turn % 4]
            sent = [[bit ^ (rng.random() < 1 / 9000) for bit in end.v42_tx_bits(count)] for end in ends]
            for i, end in enumerate(ends):
                bits, at = sent[1 - i], 0
                while at < len(bits):
                    taken, data = end.v42_rx_run(bits, at, group)
                    if not taken:
                        taken, data = group, end.v42_rx_bits(bits[at:at + group])
                    end.out += data
                    at += taken
                end.out += end.v42_read()
                link = end._v42
                rows.append(copy.deepcopy((sent, link.state, link.events, link.stats, link.vs, link.va, link.vr,
                                           list(link._tx), {k: v for k, v in vars(link._hdlc).items() if k != "_native"},
                                           len(end.out), end._v42_rx_total)))
        return [bytes(end.out) for end in ends], [end._v42.stats["fcs_errors"] for end in ends], text, rows[-40:], hash(
            repr(rows))

    def test_a_link_with_errors(self):
        for group, compression in ((4, None), (6, (3, 1024, 32))):
            got, errors, text, _rows, _all = self.both(lambda: self.call(group, compression))
            self.assertEqual(got, [text[1], text[0]])
            self.assertTrue(all(errors), errors)

    def groups(self, together, plain):
        """A V.34 packet's worth of uneven groups at a time, at once or one by one: what one end made of it."""
        from v42_detect import ADP_V42
        rng, rows = random.Random(8), []
        ends = [BitEngine(33600), BitEngine(33600)]
        for i, end in enumerate(ends[:1] if plain else ends):
            end.start_v42(i == 0, rate=33600)
            end.v42_feed_bytes(b"some text to send " * 300)
        # a board that says it has V.42, and then just writes, slowly: marks between its characters
        typed = lambda text, marks: [bit for c in text for bit in (0, *(c >> k & 1 for k in range(8)), *[1] * marks)]
        line = itertools.chain(typed(ADP_V42 * 12, 9), itertools.cycle(typed(b"Welcome! login: ", 40)))
        for _ in range(600):
            sizes = [rng.choice((78, 79)) for _ in range(rng.randrange(1, 10))]
            if plain:
                sent = [next(line) for _ in range(sum(sizes))]
            else:
                ends[0].v42_rx_bits(ends[1].v42_tx_bits(sum(sizes)))
                sent = [bit ^ (rng.random() < 1 / 9000) for bit in ends[0].v42_tx_bits(sum(sizes))]
            end, stops = ends[0 if plain else 1], list(itertools.accumulate(sizes))
            if together:
                end.out += end.v42_rx_groups(bytes(sent), stops)
            else:
                for start, stop in zip([0, *stops], stops):
                    end.out += end.v42_rx_bits(sent[start:stop])
            end.out += end.v42_read()
            if plain:
                end.v42_tx_bits(sum(sizes))
            link = end._v42
            rows.append(copy.deepcopy((end.v42_mode, bytes(end.out), end._v42_rx_total, link and (
                link.state, link.events, link.stats, link.vr, link.va))))
        return rows

    def test_groups_at_once(self):
        """Also while V.42 is still being looked for: where it gives up, the next group is the board's own text."""
        for plain in (False, True):
            with self.subTest(plain=plain):
                one, at_once = self.both(lambda: [self.groups(together, plain) for together in (False, True)])
                self.assertIsNone(difference(one, at_once))
                self.assertIn(b"login: " if plain else b"some text to send", one[-1][1])


if __name__ == "__main__":
    unittest.main()
