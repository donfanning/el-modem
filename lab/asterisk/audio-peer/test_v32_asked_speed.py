"""V.32bis section 8 from the other side: the far end asks for another speed in the middle of the data, and a modem as it
is out of the box answers. Stellar Darkness 2026-12-31: we took its request for damaged frames, went down a speed, and the
same again down to 4800, without a byte in between."""
import random
import struct
import unittest
from collections import deque
from unittest.mock import patch

import v32_native
from test_v32_retrain import Pair
from v32_answer import V32Answerer
from v32_caller import A, C, POINTS, rate_word
from v32_rate_change import RateChangeTx
from v32_rate_session import RateSession, RateWatch
from v32_stream import V32Modem


class Line(Pair):
    """A Pair with a delay (ms, one way), noise (dB under the signal), and stretches of lost audio on the way to ``deaf``."""
    def __init__(self, delay=40, noise=None, seed=1):
        super().__init__()
        self.to_c, self.to_a = deque([0] * (8 * delay)), deque([0] * (8 * delay))
        self.noise, self.rng = noise, random.Random(seed)
        self.lose, self.deaf, self.blocks = (), None, 0

    def heard(self, modem, line):
        x = [line.popleft() for _ in range(160)]
        if modem is self.deaf and self.blocks in self.lose:
            return bytes(320)
        if self.noise is not None:
            level = (sum(v * v for v in x) / 160) ** .5 * 10 ** (-self.noise / 20)
            x = [max(-32768, min(32767, round(v + self.rng.gauss(0, level)))) for v in x]
        return struct.pack('<160h', *x)

    def step(self):
        self.to_a.extend(self.c.tx_samples(160))
        self.to_c.extend(self.a.tx_samples(160))
        self.got_c.extend(self.c.feed_pcm(self.heard(self.c, self.to_c)))
        self.got_a.extend(self.a.feed_pcm(self.heard(self.a, self.to_a)))
        self.blocks += 1

    def start(self, lapm=True):
        self.until(self.ready)
        if lapm:
            self.c.start_v42(True, detect=False)
            self.a.start_v42(False, detect=False)
            self.until(lambda: self.c.v42_mode == self.a.v42_mode == 'lapm')
        self.sent_c, self.sent_a = bytearray(), bytearray()

    def queue(self, size):
        for modem, sent in ((self.c, self.sent_c), (self.a, self.sent_a)):
            data = self.rng.randbytes(size)
            sent.extend(data)
            modem.feed_bytes(data)

    def through(self, limit=2300):
        self.until(lambda: len(self.got_a) >= len(self.sent_c) and len(self.got_c) >= len(self.sent_a), limit, carrier=True)

    def ends(self, asks):
        """(the modem that asks, the one that is asked)"""
        return (self.c, self.a) if asks == 'call' else (self.a, self.c)

    def ask(self, modem, rate):
        """As a far end does that has done it always."""
        return modem.enable_rate_changes() and modem.request_rate_change(rate)


class AskedSpeedTests(unittest.TestCase):
    def check(self, asks, rates, delay=40, noise=None, size=3000, seed=1, pause=10):
        line = Line(delay, noise, seed)
        line.start()
        far, near = line.ends(asks)
        line.queue(size)
        for _ in range(30):
            line.step()
        for rate in rates:
            self.assertTrue(line.ask(far, rate), rate)
            line.until(lambda: not far._rrp.active and near.bit_rate == rate, 400, carrier=True)
            self.assertEqual((far.bit_rate, near.bit_rate, near.tx.data_rate), (rate,) * 3)
            line.queue(size)
            for _ in range(pause):
                line.step()
        line.through()
        self.assertEqual((line.got_a, line.got_c), (line.sent_c, line.sent_a))
        self.assertEqual((far._retrain_attempts, near._retrain_attempts), (0, 0))
        self.assertEqual([e['status'] for e in near._rate_change_history], ['complete'] * len(rates))
        return line, near

    def test_every_speed_from_either_side(self):
        for asks in ('answer', 'call'):
            with self.subTest(asks=asks):
                line, near = self.check(asks, (9600, 14400, 7200, 12000, 4800, 14400), size=1200)
                # not one block was damaged by a change: the data goes on where it stopped
                self.assertEqual((near._v42.stats['fcs_errors'], near._v42.stats['hdlc_bad']), (0, 0))

    def test_the_next_request_at_once(self):
        for asks in ('answer', 'call'):
            for delay in (5, 40, 300, 700):
                with self.subTest(asks=asks, delay=delay):
                    self.check(asks, (9600, 12000, 4800, 14400), delay, size=600, pause=0)

    def plain(self, asks, delay, first):
        """A call without V.42 at this speed."""
        line = Line(delay)
        line.c._configured_rates = line.c.my_rates = (first,)
        line.c.tx.rate_word = line.c.my_rate_word = rate_word(first)
        line.start(lapm=False)
        for _ in range(30):
            line.step()
        return (line, *line.ends(asks))

    def test_both_ask_to_train_again(self):
        for asks in ('answer', 'call'):
            for delay in (5, 40):
                for run in (1, 2, 3):
                    with self.subTest(asks=asks, delay=delay, run=run):
                        line, far, near = self.plain(asks, delay, 14400)
                        self.assertTrue(far.request_retrain())
                        line.until(lambda: near._request_tone.run >= run, 100)
                        self.assertTrue(near.request_retrain())
                        line.until(line.ready)
                        self.assertEqual((line.got_a, line.got_c), (b'', b''))

    def test_what_has_come_stays_when_we_train_again(self):
        for asks in ('answer', 'call'):
            with self.subTest(asks=asks):
                line, far, near = self.plain(asks, 5, 4800)
                far.feed_bytes(b'0123456789AB')
                line.step()
                line.step()
                self.assertTrue(near.request_retrain())
                line.until(line.ready)
                self.assertEqual(line.got_c if near is line.c else line.got_a, b'0123456789AB')

    def test_what_came_before_the_far_end_asked_to_train_again_stays(self):
        for asks, delay, rate, both in (('answer', 14, 4800, False), ('call', 14, 4800, True), ('answer', 2, 14400, False),
                                        ('call', 52, 14400, True), ('answer', 37, 7200, True), ('call', 7, 12000, False)):
            for size in (rate // 400, 2000):                # all of it out before the request, or in the middle of it
                with self.subTest(asks=asks, delay=delay, rate=rate, both=both, size=size):
                    line, far, near = self.plain(asks, delay, rate)
                    data = bytes(line.rng.randrange(33, 127) for _ in range(size))
                    far.feed_bytes(data)
                    for _ in range(3 if size < 2000 else 20):
                        line.step()
                    self.assertTrue(far.request_retrain())
                    if both:
                        line.until(lambda: near._request_tone.run, 100)
                        self.assertTrue(near.request_retrain())
                    line.until(line.ready)
                    for _ in range(250):
                        line.step()
                    got = bytes(line.got_c if near is line.c else line.got_a)
                    lost = len(data) - len(got)             # its sender had taken those, and never sent them
                    self.assertLessEqual(lost, 0 if size < 2000 else 11)
                    self.assertTrue(any(got == data[:at] + data[at + lost:] for at in range(len(got) + 1)))

    def test_a_training_that_is_refused_changes_nothing(self):
        for asks in ('answer', 'call'):
            for run in (0, 1, 2, 3):
                with self.subTest(asks=asks, run=run):
                    line, far, near = self.plain(asks, 14, 14400)
                    near._configured_rates = (14400,)
                    data = bytes(range(40, 80))
                    far.feed_bytes(data)
                    line.step()
                    line.step()
                    self.assertTrue(far.request_retrain())
                    if run:
                        line.until(lambda: near._request_tone.run >= run, 100)
                    self.assertFalse(near.request_retrain(4800))
                    line.until(line.ready)
                    self.assertEqual(line.got_c if near is line.c else line.got_a, data)

    def test_characters_do_not_wait_for_the_next_block(self):
        line, far, near = self.plain('call', 5, 14400)
        waited = 0
        line.queue(3000)
        for _ in range(60):
            line.step()
            waited += bool(near._retrain_rx_hold)
        self.assertLessEqual(waited, 2)

    def test_a_request_to_train_again_gives_no_characters(self):
        # it begins like one for another speed, and goes on for longer
        for asks, delay, first in [(asks, delay, first) for asks in ('answer', 'call') for delay, first in
                                   ((5, 14400), (40, 14400), (47, 12000), (5, 4800), (5, 7200), (5, 9600), (5, 12000))]:
            with self.subTest(asks=asks, delay=delay, first=first):
                line, far, near = self.plain(asks, delay, first)
                self.assertTrue(far.request_retrain())
                line.until(lambda: near._retrain_attempts, 100)
                line.until(line.ready)
                self.assertEqual((line.got_a, line.got_c), (b'', b''))

    def test_long_ways_and_noise(self):
        for asks, delay, noise in (('answer', 5, 30), ('answer', 300, 30), ('answer', 700, None), ('call', 300, 30),
                                   ('call', 700, None)):
            with self.subTest(asks=asks, delay=delay, noise=noise):
                self.check(asks, (9600, 12000), delay, noise)

    def test_not_above_what_this_call_showed_to_be_too_fast(self):
        line = Line()
        line.start()
        line.c._rate_cap = 9600
        self.assertTrue(line.ask(line.a, 14400))
        line.until(lambda: not line.a._rrp.active and line.c.bit_rate == 9600 and not line.c._rrp, 400, carrier=True)
        self.assertEqual(line.a.bit_rate, 9600)
        line.queue(2000)
        line.through()
        self.assertEqual((line.got_a, line.got_c), (line.sent_c, line.sent_a))
        # where the far end can do nothing else, that
        line.c._rate_cap, line.a._configured_rates = 4800, (9600, 14400)
        line.a._rrp = None
        self.assertTrue(line.ask(line.a, 14400))
        line.until(lambda: not line.a._rrp.active and line.c.bit_rate == 14400 and not line.c._rrp, 400, carrier=True)

    def test_sound_lost_in_the_middle_of_it(self):
        for asks in ('answer', 'call'):
            for which in (0, 1):
                for at in range(0, 24, 2):
                    with self.subTest(asks=asks, deaf=which, at=at):
                        line = Line(40)
                        line.start()
                        ends = line.ends(asks)
                        line.queue(1500)
                        for _ in range(20):
                            line.step()
                        self.assertTrue(line.ask(ends[0], 9600))
                        line.deaf, line.lose = ends[which], range(line.blocks + at, line.blocks + at + 3)
                        try:
                            line.through(3000)
                        except AssertionError:
                            # A far end that is this same code ends the call when its own request fails.
                            self.assertIn('rate', ends[0].failed_reason)
                            self.assertNotEqual(ends[1].state, 'failed')
                            continue
                        self.assertEqual((line.got_a, line.got_c), (line.sent_c, line.sent_a))

    def test_a_request_that_cannot_be_read_trains_again(self):
        line = Line()
        line.start()
        self.assertTrue(line.ask(line.a, 9600))
        line.a._rrp.tx.word = 0x0eee                        # no rate word of V.32bis
        line.until(lambda: line.c._retrain_attempts or line.c.state == 'failed', 200)
        self.assertEqual(line.c._retrain_attempts, 1)
        self.assertIn('offer not readable', line.c._retrain_history[-1]['reason'])
        self.assertTrue(line.c.connected)

    def test_data_alone_is_no_request(self):
        line = Line(noise=25)
        line.start()
        asked = []
        with patch.object(V32Modem, '_speed_asked', lambda m: asked.append(m)):
            line.queue(20000)
            line.through()
        self.assertEqual(asked, [])

    def test_something_like_a_request_costs_nothing(self):
        # the session goes again, and every byte is there: 40 symbols of data have been read as if they were one
        for rate in (14400, 4800):
            line = Line()
            line.c._configured_rates = line.c.my_rates = (rate,)
            line.c.tx.rate_word = line.c.my_rate_word = rate_word(rate)
            line.start(lapm=False)
            self.assertEqual(line.c.bit_rate, rate)
            line.queue(3000)
            for _ in range(30):
                line.step()
            line.c._speed_asked()
            self.assertIsNotNone(line.c._rrp)
            line.until(lambda: line.c._rrp is None, 10)
            line.through()
            self.assertEqual((line.got_a, line.got_c), (line.sent_c, line.sent_a))

    def test_without_error_correction(self):
        for asks in ('answer', 'call'):
            for first, rates in ((14400, (9600, 4800, 12000)), (4800, (9600, 14400)), (7200, (4800, 7200))):
                with self.subTest(asks=asks, first=first):
                    line = Line()
                    far, near = line.ends(asks)
                    every = line.c._configured_rates
                    line.c._configured_rates = line.c.my_rates = (first,)
                    line.c.tx.rate_word = line.c.my_rate_word = rate_word(first)
                    line.start(lapm=False)
                    self.assertEqual((far.bit_rate, near.bit_rate), (first, first))
                    line.c._configured_rates = every
                    line.queue(1500)
                    for _ in range(30):
                        line.step()
                    far._rrp = session = RateSession(far)
                    for rate in rates:
                        session.tx = RateChangeTx(session.role, far._configured_rates, rate)     # by command only with V.42
                        far.tx.start_rate_change(session.tx)
                        session.active, session.started, session.rx_ready = True, far._t, False
                        session.events.append(dict(origin='local', status='pending'))
                        line.until(lambda: not session.active and near.bit_rate == rate, 400, carrier=True)
                    line.through()
                    self.assertEqual((line.got_a, line.got_c), (line.sent_c, line.sent_a))


class WatchTests(unittest.TestCase):
    def test_the_compiled_one_is_the_same(self):
        native = v32_native._module()
        if native is None:
            self.skipTest('the compiled module is not installed')
        rng = random.Random(3)
        found = 0
        for alternating in (True, False):
            for case in range(300):
                ours, theirs = RateWatch(A, alternating), native.RateWatch(A, alternating)
                turn = complex(rng.gauss(1, .2), rng.gauss(0, .4))
                level, start = rng.choice((.1, .5, 1., 1.5)), rng.randrange(30)
                for i in range(200):
                    v = rng.choice(POINTS) if not start <= i < start + 20 else (A, C)[i % 2 if alternating else 0]
                    v = v * turn + complex(rng.gauss(0, level), rng.gauss(0, level))
                    seed = (tuple(float(j) for j in range(8)), i % 4) if case % 2 else None
                    a, b = ours.feed(v, seed), theirs.feed(v, seed)
                    self.assertEqual(a, b)
                    found += a
                self.assertEqual(theirs.symbols(), ours.symbols())
                self.assertEqual([(v, s and (tuple(s[0]), s[1])) for v, s in theirs.take()], ours.take())
                self.assertEqual(theirs.take(), [])
        self.assertGreater(found, 500)


if __name__ == '__main__':
    unittest.main()
