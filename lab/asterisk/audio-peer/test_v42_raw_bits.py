"""Line bits without V.42: read many at a time as they were one by one."""
import random
import types
import unittest
from unittest import mock

from v42_layer import V42Layer, _Framer

FLAG = [0, 1, 1, 1, 1, 1, 1, 0]


def characters(rng, count, idle):
    bits = []
    for _ in range(count):
        bits += [1] * rng.choice(idle) + [0] + [rng.getrandbits(1) for _ in range(8)] + [1]
    return bits


def lines(rng):
    """Idle, text, flags on their own and in runs around the 16 that count, noise; one after the other."""
    parts = [[1] * 200, characters(rng, 30, (0, 1, 30)), FLAG, [1] * 9, FLAG * 2, [1], FLAG * 15, [1] * 3,
             [rng.getrandbits(1) for _ in range(300)], characters(rng, 5, (0,)), FLAG * 3, [0] * 25,
             characters(rng, 4, (0, 2)), [0, 1, 1, 1, 1, 1, 1] * 5]
    rng.shuffle(parts)
    return sum(parts, []) + (FLAG * 20 + [1] * 40 if rng.random() < .5 else [])


class FramerTests(unittest.TestCase):
    @staticmethod
    def one_by_one(framer, bits):
        b, out, i = framer.buf, [], 0
        first = framer.total_bits - len(b)
        b += bits
        framer.total_bits += len(bits)
        while i + framer.frame_bits <= len(b):
            if b[i] == 0 and b[i + framer.frame_bits - 1] == 1:
                start = first + i
                gap = None if framer.last_char_end is None else start - framer.last_char_end
                out.append((sum(b[i + 1 + j] << j for j in range(framer.data_bits)), gap))
                framer.last_char_end = start + framer.frame_bits
                i += framer.frame_bits
            else:
                i += 1
        del b[:i]
        return out

    def test_the_same_characters_and_gaps(self):
        for seed in range(60):
            rng = random.Random(seed)
            bits, at, width = lines(rng), 0, rng.choice((7, 8))
            old, new = _Framer(width), _Framer(width)
            while at < len(bits):
                count = rng.choice((0, 1, 3, 16, 16, 57, 400))
                self.assertEqual(self.one_by_one(old, bits[at:at + count]), new.push_with_gaps(bits[at:at + count]))
                self.assertEqual(vars(old), vars(new))
                at += count


class LateFlagTests(unittest.TestCase):
    """V42Layer._v42_late_flags takes bits without a flag in one go."""

    def layer(self):
        layer = V42Layer()
        layer.__dict__.update(
            v42_mode="failed", _v42_calling=True, _v42_ever_established=False, _v42_late_used=False,
            _v42_late_disarmed=False, _v42_protocol="lapm", _v42_params=(33600, 128, 15, "", False),
            _v42_late_pending=[], _v42_late_sr=0, _v42_late_run=0, _v42_late_since=0, _v42_detect_arg=True,
            _v42_establish_arg=1, _v42_compression_recovery=None, _v42=types.SimpleNamespace(), to_dte=[], to_link=[])
        layer._plain_rx_bits = lambda bits: layer.to_dte.extend(bits) or b""
        link = types.SimpleNamespace(rx_bits=layer.to_link.extend)
        layer.start_v42 = lambda *a, **k: setattr(layer, "_v42", link)
        layer._v42_check = lambda: None
        return layer

    @staticmethod
    def one_by_one(layer, bits):
        """The same, always by the loop: what it holds back makes it look at every bit."""
        for i, bit in enumerate(bits):
            sr = (layer._v42_late_sr << 1 | bit) & 0xFF
            layer._v42_late_sr = sr
            layer._v42_late_since += 1
            layer._v42_late_pending.append(bit)
            if sr == 0x7E:
                layer._v42_late_run = layer._v42_late_run + 1 if layer._v42_late_since == 8 else 1
                layer._v42_late_since = 0
            elif layer._v42_late_since > 8:
                layer._v42_late_run = 0
            if layer._v42_late_run >= layer.LATE_PEER_FLAG_FILL:
                layer._v42_late_used = True
                layer.to_link.extend(bits[i + 1:])
                return
            if layer._v42_late_run < 2:
                layer.to_dte.extend(layer._v42_late_pending)
                layer._v42_late_pending.clear()

    STATE = "_v42_late_sr", "_v42_late_run", "_v42_late_since", "_v42_late_pending", "_v42_late_used", "to_dte", "to_link"

    def test_the_same_bits_held_released_and_given_to_the_link(self):
        entered = 0
        for seed in range(80):
            rng = random.Random(seed)
            bits, at = lines(rng), 0
            old, new = self.layer(), self.layer()
            while at < len(bits) and not old._v42_late_used:
                count = rng.choice((1, 2, 7, 8, 9, 16, 16, 40, 300))
                self.one_by_one(old, bits[at:at + count])
                self.assertEqual(new._v42_late_flags(bits[at:at + count]), b"")
                if not old._v42_late_used:
                    for name in self.STATE:
                        self.assertEqual(getattr(old, name), getattr(new, name), (seed, at, name))
                at += count
            for name in ("_v42_late_used", "to_dte", "to_link"):
                self.assertEqual(getattr(old, name), getattr(new, name), (seed, name))
            entered += old._v42_late_used
        self.assertGreater(entered, 20)
        self.assertLess(entered, 80)

    def test_an_idle_line_does_not_reach_the_loop(self):
        layer = self.layer()
        with mock.patch("v42_layer.enumerate", side_effect=AssertionError("bit by bit"), create=True):
            for _ in range(20):
                layer._v42_late_flags([1] * 16)
        self.assertEqual(layer.to_dte, [1] * 320)


if __name__ == "__main__":
    unittest.main()
