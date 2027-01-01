"""Batch RX preserves frame boundaries, state changes and exact application bytes."""
import random
import unittest
from test_v42_layer import BitEngine
from v42_detect import adp_bits, char_bits, odp_bits
from v42_lapm import V42Link, FLAG_BITS, RR, DISC, SABME, _stuffed


class BatchReceiveTests(unittest.TestCase):
    def assert_link_equal(self, a, b):
        for name in ('state', 'events', 'stats', 'vs', 'va', 'vr', 'bits_sent',
                     '_need_rej', '_ack_pending', '_t401_at', 'compression'):
            self.assertEqual(getattr(a, name), getattr(b, name), name)
        self.assertEqual(list(a._tx), list(b._tx))
        self.assertEqual(a._hdlc.__dict__, b._hdlc.__dict__)

    def test_payload_and_compression_across_fragmented_establishment(self):
        for compression in (None, (3, 1024, 8)):
            ref = [BitEngine(33600), BitEngine(33600)]
            bat = [BitEngine(33600), BitEngine(33600)]
            messages = [bytes(range(256)) * 6, b'\x7e\xff\x00hello world' * 160]
            for pair in (ref, bat):
                for i, x in enumerate(pair):
                    x.start_v42(i == 0, rate=33600, compression=compression)
                    x.v42_feed_bytes(messages[i])
            # An instance wrapper forces the reference through the original
            # layer's scalar dispatch, including detection and HDLC feed.
            for x in ref:
                single = x._v42.rx_bit
                x._v42.rx_bit = lambda bit, single=single: single(bit)
            for turn in range(250):
                count = (1, 79, 1136, 17)[turn % 4]
                streams = []
                for a, b in zip(ref, bat):
                    bits = a.v42_tx_bits(count)
                    self.assertEqual(bits, b.v42_tx_bits(count))
                    streams.append(bits)
                for pair in (ref, bat):
                    for i, x in enumerate(pair):
                        x.out += x.v42_rx_bits(streams[1-i])
                        x.out += x.v42_read()
                for a, b in zip(ref, bat):
                    self.assertEqual(a.out, b.out)
                    self.assert_link_equal(a._v42, b._v42)
            for i, x in enumerate(bat):
                self.assertEqual(x.v42_mode, 'lapm')
                self.assertEqual(x.out, messages[1-i])

    def far_end(self, rnd, count):
        """What may come while we look for a V.42 far end: marks, noise, an ADP or ODP, flags, text, a frame."""
        text = lambda: [b for _ in range(rnd.randrange(1, 40))
                        for b in char_bits(rnd.choice(b"ECHello world\r\n\0")) + [1] * rnd.choice((0, 0, 0, 3, 8, 12))]
        frame = lambda: FLAG_BITS + _stuffed(bytes([rnd.choice((1, 3)), rnd.choice((SABME, 0x73, 0x63, 0xaf))])) + FLAG_BITS
        kinds = (lambda: [1] * rnd.randrange(3000), lambda: [rnd.randrange(2) for _ in range(rnd.randrange(3000))],
                 lambda: adp_bits(rnd.random() < .7, rnd.randrange(1, 6)), lambda: odp_bits(rnd.randrange(1, 6)),
                 lambda: FLAG_BITS * rnd.randrange(1, 40), text, frame)
        bits = []
        while len(bits) < count:
            bits += rnd.choice(kinds)()
        return bits[:count]

    def test_detection_in_groups(self):
        """The detection phase's shortcuts, over marks and in the characters, leave everything as bit by bit does."""
        def state(x):
            link, detector, framer = x._v42, x._v42_adp_detector, x._v42_adp_framer
            whole = lambda thing, leave=(): {k: v for k, v in vars(thing).items() if k not in leave}
            return (x.v42_mode, x.out, x._v42_rx_total, x._v42_rx_chars, x._v42_rx_char_at, x._v42_unread, x._v42_detect_text,
                    whole(x._v42_detect_tally), whole(x._v42_rx_start_stop), whole(framer), detector and whole(detector),
                    x._v42_adp_trace_bytes, x._v42_adp_trace_gaps, link and (
                        link.state, link._phase, link.adp_seen, link.adp_refused, link.events, link.rx_frames_ok, link._async,
                        link._detect_bit_count, link._last_detect_char_end, link._chars, link._char_gaps, link._dc1,
                        whole(link._hdlc)))
        seen = set()
        for seed in range(40):
            rnd = random.Random(seed)
            pair = BitEngine(9600), BitEngine(9600)
            calling, detect = rnd.random() < .7, rnd.random() < .8
            for x in pair:
                x._v42_adp_trace_enabled = True
                x.start_v42(calling, rate=9600, detect=detect)
            single = pair[0]._v42.rx_bit
            pair[0]._v42.rx_bit = lambda bit, single=single: single(bit)
            for _ in range(60):
                count = rnd.choice((1, 7, 79, 200, 672, 1500))
                bits = self.far_end(rnd, count)
                sent = [x.v42_tx_bits(count) for x in pair]
                self.assertEqual(*sent)
                for x in pair:
                    x.out += x.v42_rx_bits(bits)
                    x.out += x.v42_read()
                self.assertEqual(*map(state, pair), seed)
                link = pair[1]._v42
                seen.add((pair[1].v42_mode, link and link._phase, link and link.adp_refused))
        self.assertLessEqual({("detect", "detect", False), ("detect", "protocol", False), ("lapm", "protocol", False)}, seen)
        self.assertIn("failed", {mode for mode, _, _ in seen})

    def test_start_stop_frames_in_groups(self):
        from v42_layer import _StartStopTally
        rnd = random.Random(1)
        for _ in range(60):
            one, group = _StartStopTally(), _StartStopTally()
            for _ in range(12):
                bits, first = self.far_end(rnd, rnd.randrange(1, 900)), None
                for at, bit in enumerate(bits):
                    if one.push([bit]) is not None and first is None:
                        first = at
                self.assertEqual(group.push(bits), first)
                self.assertEqual(vars(one), vars(group))

    def test_disconnect_stops_later_frames_in_same_batch(self):
        a, b = V42Link(True, detect=False), V42Link(True, detect=False)
        a.state = b.state = 'lapm'
        frames = [bytes((a.rsp_addr, RR, 0)),
                  bytes((a.rsp_addr, DISC | 0x10)),
                  bytes((a.rsp_addr, SABME | 0x10)),
                  bytes((a.rsp_addr, 0, 0)) + b'must not arrive']
        bits = FLAG_BITS + sum((_stuffed(f) + FLAG_BITS for f in frames), [])
        for bit in bits:
            a.rx_bit(bit)
        b.rx_bits(bits)
        self.assert_link_equal(a, b)
        # DISC is not reported as fully down until its UA response has gone
        # onto the line. Later frames in this same input batch must not
        # advance the release state.
        self.assertEqual(b.state, 'release_pending')
        self.assertEqual(b.read(), b'')
        while b.state == 'release_pending':
            b.tx_bit()
        self.assertEqual(b.state, 'released')

    def test_bits_made_as_we_go(self):
        class Indexed:                                 # can be gone through by index, but has no length
            def __init__(self, bits):
                self.bits = bits

            def __getitem__(self, i):
                try:
                    return next(self.bits)
                except StopIteration:
                    raise IndexError(i) from None

        for wrap in (iter, Indexed):
            with self.subTest(wrap=wrap.__name__):
                link = V42Link(True, detect=False)
                link.state = 'lapm'
                seen = []

                def bits():
                    yield from FLAG_BITS + _stuffed(bytes((link.rsp_addr, DISC | 0x10))) + FLAG_BITS
                    seen.append((link.state, link.rx_frames_ok))
                    yield 1
                link.rx_bits(wrap(bits()))
                self.assertEqual(seen, [('release_pending', 1)])

    def test_corruption_abort_stuffing_and_boundary_splits(self):
        a, b = V42Link(True, detect=False), V42Link(True, detect=False)
        a.state = b.state = 'lapm'
        good = _stuffed(bytes((a.rsp_addr, 0, 0)) + b'\xff\x7e\x00' * 20)
        bad = _stuffed(bytes((a.rsp_addr, RR, 0)))
        bad[3] ^= 1
        bits = FLAG_BITS + good + FLAG_BITS + bad + FLAG_BITS + [1]*10 + FLAG_BITS
        for offset in range(0, len(bits), 13):
            chunk = bits[offset:offset+13]
            for bit in chunk:
                a.rx_bit(bit)
            b.rx_bits(chunk)
            self.assert_link_equal(a, b)
        self.assertEqual(b.read(), b'\xff\x7e\x00' * 20)
        self.assertEqual(b.stats['fcs_errors'], 1)


if __name__ == '__main__':
    unittest.main()
