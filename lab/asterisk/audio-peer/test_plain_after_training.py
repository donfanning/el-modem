"""Start-stop data without V.42 over a training that cuts it in the middle of a character."""
import os
import random
import struct
import unittest
from collections import deque
from unittest import mock

from v42_layer import PlainBits, _Framer
from v90_lapm import V90LapmLink

DATA = bytes(i % 251 for i in range(20000))
PRODUCT = dict(V34_CALLER_RETRAIN="1", V34_ANSWERER_RETRAIN="1", V34_CONNECTED_RATE="1")


class PlainBitsTests(unittest.TestCase):
    def take(self, bits, count):
        return [bits.popleft() for _ in range(count)]

    def test_a_cut_character_goes_out_again_whole(self):
        for data_bits in (7, 8):
            for sent in range(4 * (data_bits + 2) + 1):
                with self.subTest(data_bits=data_bits, sent=sent):
                    q = PlainBits()
                    q.put(b"ab", data_bits)
                    q.put(b"cd", data_bits)
                    self.take(q, sent)
                    q.whole_character()
                    self.assertEqual(_Framer(data_bits).push(list(q) + [1]), b"abcd"[sent // (data_bits + 2):])

    def test_twice_without_a_bit_sent_between_is_the_same_as_once(self):
        q = PlainBits()
        q.put(b"xyz")
        self.take(q, 14)
        q.whole_character()
        once = list(q)
        q.whole_character()
        self.assertEqual(list(q), once)
        self.take(q, 3)                                     # cut again, in the same character
        q.whole_character()
        self.assertEqual(list(q), once)

    def test_marks_other_bits_and_a_cleared_queue_are_left_alone(self):
        q = PlainBits()
        q.extend([1] * 24)
        q.put(b"a")
        self.take(q, 10)
        q.whole_character()
        self.assertEqual(len(q), 24)
        self.take(q, 17)
        q.whole_character()
        self.assertEqual(list(q), [0, 1, 0, 0, 0, 0, 1, 1, 0, 1])
        q.put(b"b")
        self.take(q, 3)
        q.clear()
        q.whole_character()
        self.assertEqual(list(q), [])
        q.extend(iter([0, 0, 1]))
        self.take(q, 1)
        q.whole_character()
        self.assertEqual(list(q), [0, 1])

    def test_sent_characters_are_forgotten(self):
        q = PlainBits()
        for i in range(1000):
            q.put(bytes([i & 255]))
            self.take(q, 10)
        self.assertLessEqual(len(q._runs), 2)


class CarriedLinkTests(unittest.TestCase):
    def test_v90_data_goes_on_with_whole_characters(self):
        link = V90LapmLink(rate=48000, calling_party=False)
        link.v42_mode = "failed"
        link.feed_bytes(b"hello")
        link.read_tx_bits(13)
        link._plain_rx_framer.push([0, 1, 1])
        link.resume(45333)
        self.assertEqual(_Framer().push(link.read_tx_bits(60)), b"ello")
        self.assertEqual(link.feed_line_bits([0, 1, 0, 0, 0, 0, 1, 1, 0, 1]), b"a")

    def test_a_character_that_came_whole_before_the_training_is_delivered(self):
        link = V90LapmLink(rate=28800, calling_party=True)
        link.read_tx_bits(28800 * 6)                        # detection unanswered: start-stop data
        self.assertEqual(link.v42_mode, "failed")
        line = PlainBits()
        line.put(b"\xf8\x7e")                               # ends as two flags would: the end is held back
        link.feed_line_bits(list(line))
        self.assertNotEqual(bytes(link._rx_application), b"\xf8\x7e")
        link.resume(26400)
        line.clear()
        line.put(b"AB")
        link.feed_line_groups(list(line), [10, 20])
        self.assertEqual(link.take_received(), b"\xf8\x7eAB")

    def test_the_same_in_v34_whose_core_a_retrain_replaces(self):
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        for kind, core, new in ((V34Modem, "caller", "_new_caller"), (V34AnswerModem, "answerer", "_new_answerer")):
            with self.subTest(kind=kind.__name__):
                m = kind()
                m.v42_mode = "failed"
                m._deframe.push([0, 0, 1, 1, 1, 1, 1, 1])   # all but the last two bits of 0x7E
                m._v42_late_pending = [0, 1]
                setattr(m, core, getattr(m, new)())
                line = PlainBits()
                line.put(b"AB")
                m._bit_sink(list(line))
                self.assertEqual(bytes(m._rx_plain), b"\x7eAB")


class RetrainInDataTests(unittest.TestCase):
    """The sender always has more to send, so there is no pause in which the far end could find its place again."""

    def crossing(self, caller, answerer, ready, retrain):
        line = {answerer: deque([0] * 320), caller: deque([0] * 320)}
        got = {answerer: bytearray(), caller: bytearray()}

        def until(condition, limit=1500):
            for _ in range(limit):
                if condition():
                    return
                line[answerer].extend(caller.tx_samples(160))
                line[caller].extend(answerer.tx_samples(160))
                for m in (caller, answerer):
                    pcm = struct.pack("<160h", *(int(line[m].popleft()) for _ in range(160)))
                    got[m].extend(m.feed_pcm(pcm) or b"")
            self.fail("timed out")

        both = lambda: ready(caller) and ready(answerer)
        until(both)
        blocks = iter(range(50))
        until(lambda: next(blocks, None) is None)
        caller.feed_bytes(DATA)
        answerer.feed_bytes(DATA)
        until(lambda: min(map(len, got.values())) > 300)
        retrain()
        until(lambda: not both())
        until(both)
        # What was on its way at the cut is gone; from here on every character follows the one before it.
        for m in got:
            got[m].clear()
        until(lambda: min(map(len, got.values())) > 400)
        for m in got:
            self.assertIn(bytes(got[m]), DATA)

    def test_v22bis(self):
        import v22
        for asks in (0, 1):
            with self.subTest(asks=asks):
                ends = [v22.V22Modem(calling, 2400, profile="v22bis") for calling in (True, False)]
                self.crossing(*ends, lambda m: m.connected and m._state == "bis" and not m._rx_data_clamped,
                              ends[asks]._start_retrain)

    def test_v34(self):
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        for asks in (0, 1):
            with self.subTest(asks=asks), mock.patch.dict(os.environ, PRODUCT):
                ends = V34Modem(), V34AnswerModem()
                self.crossing(*ends, lambda m: m.connected and not m._retraining, ends[asks].request_retrain)


class _V22PairInData(unittest.TestCase):
    """Two V.22bis ends on a line with a delay."""

    SENT = random.Random(89).randbytes(20000)               # no piece of it comes twice

    def start(self, one_way, v42=False):
        import v22
        self.ends = [v22.V22Modem(calling, 2400, profile="v22bis") for calling in (True, False)]
        self.line = [deque([0] * one_way * 8) for _ in self.ends]
        self.got = [bytearray(), bytearray()]
        self.run_line(500)
        if v42:
            for m in self.ends:
                m.start_v42(m.calling, detect=False, rate=2400)
            self.run_line(100)

    def run_line(self, blocks, silent=None):
        for _ in range(blocks):
            sent = [m.tx_samples(160) for m in self.ends]
            for i, m in enumerate(self.ends):
                self.line[i].extend(sent[1 - i])
                pcm = [int(self.line[i].popleft()) for _ in range(160)]
                self.got[i].extend(m.feed_pcm(struct.pack("<160h", *([0] * 160 if i == silent else pcm))) or b"")

    def send(self, data=None):
        for m in self.ends:
            m.feed_bytes(data or self.SENT)

    def rates(self, rate):
        self.assertEqual([m.bit_rate for m in self.ends], [rate] * 2)

    def whole(self, end, before, pieces=2, lost=400):
        """All that came is ``pieces`` pieces of the data at most, in order; the last began after ``before`` bytes."""
        got, at, n = bytes(self.got[end]), 0, 0
        while got:
            n += 1
            start = self.SENT.find(got[:12], at)
            self.assertGreaterEqual(start, at, f"garbled after piece {n - 1}: {got[:12].hex()}")
            self.assertLess(start - at, lost)
            size = next((k for k, (a, b) in enumerate(zip(got, self.SENT[start:])) if a != b), len(got))
            got, at = got[size:], start + size
        self.assertLessEqual(n, pieces)
        self.assertGreater(len(self.got[end]), before + 150)


class V22RateChangeInDataTests(_V22PairInData):
    """A V.22bis rate change (6.6) with data running both ways: what was on its way is lost, nothing is garbled (E89)."""

    def change(self, one_way, asks, rate=1200, blocks=100):
        self.send()
        self.run_line(blocks)
        before = [len(g) for g in self.got]
        self.ends[asks].request_rate_change(rate)
        self.run_line(200)
        self.rates(rate)
        return before

    def test_both_ends_go_on_with_whole_characters(self):
        for one_way in (0, 20, 150, 300):
            for asks in (0, 1):
                for blocks in (98, 100, 103):
                    with self.subTest(one_way=one_way, asks=asks, blocks=blocks):
                        self.start(one_way)
                        before = self.change(one_way, asks, blocks=blocks)
                        for end in (0, 1):
                            self.whole(end, before[end])

    def test_back_up_to_2400(self):
        for one_way in (20, 150):
            for asks in (0, 1):
                with self.subTest(one_way=one_way, asks=asks):
                    self.start(one_way)
                    self.ends[asks].request_rate_change(1200)
                    self.run_line(150)
                    before = self.change(one_way, asks, 2400)
                    for end in (0, 1):
                        self.whole(end, before[end])

    def test_a_change_right_after_another(self):
        for one_way in (0, 20, 150):
            for asks in (0, 1):
                with self.subTest(one_way=one_way, asks=asks):
                    self.start(one_way)
                    first = self.ends[asks]
                    first.request_rate_change(1200)
                    while ("RATE_CHANGE_SUCCEEDED", 1200) not in first.events:
                        self.run_line(1)
                    first.request_rate_change(2400)
                    self.send()
                    self.run_line(300)
                    self.rates(2400)
                    for end in (0, 1):
                        self.whole(end, 0, pieces=1)

    def test_a_dropout_in_the_change_keeps_its_clamp(self):
        for rate in (1200, 2400):
            with self.subTest(rate=rate):
                self.start(300)
                if rate == 2400:
                    self.ends[0].request_rate_change(1200)
                    self.run_line(150)
                self.ends[0].request_rate_change(rate)
                end, opened, until = self.ends[1], [], None
                trained = [e[0] for e in end.events].count("TRAINING_SUCCEEDED")
                self.run_line(82)
                self.run_line(8, silent=1)
                for _ in range(60):
                    self.run_line(1)
                    until = end._rx_clamp_until_symbol or until
                    if not end._rx_data_clamped:
                        opened.append(end._rb.symbols)
                self.assertIsNotNone(until)
                self.assertGreaterEqual(opened[0], until)
                self.assertTrue(end._rx_ready)
                self.assertEqual([e[0] for e in end.events].count("TRAINING_SUCCEEDED"), trained)
                self.rates(rate)

    def test_an_s1_that_leads_nowhere_does_not_shut_the_receiver_for_good(self):
        self.start(150)
        self.ends[0].request_rate_change(1200)
        self.run_line(150)
        self.ends[0].request_rate_change(2400)
        far, end = self.ends
        for _ in range(100):                                # our data runs already, the far end's ones are to come
            if end._rx_new_rate is not None and end._rate_control is None and end._tx_mode == "data":
                break
            self.run_line(1)
        self.assertIsNotNone(end._rx_new_rate)
        far._actions.clear()
        far._set_tx("s1", 1200)
        self.run_line(12)
        self.assertEqual(end._rate_control, "peer_wait_end")
        far._set_tx("scr1", 2400)
        self.run_line(60)
        self.run_line(8, silent=1)                          # 6.5 ends the clamp
        self.run_line(30)
        self.assertTrue(end._rx_ready)
        self.assertFalse(end._rx_data_clamped)

    def test_data_that_looks_like_a_request_for_the_rate_in_use_does_not_shut_the_receiver(self):
        self.start(20)
        self.ends[0].request_rate_change(1200)
        self.run_line(150)
        far, end = self.ends
        far.feed_bytes(b"\x55" * 2000)                      # with its start and stop bits: 01 all the time
        self.run_line(50)
        far._set_tx("s1", 1200)
        self.run_line(3)
        far._set_tx("data", 1200)
        self.run_line(10)
        self.run_line(8, silent=1)
        self.run_line(80)                                   # we answer it, as a far end that asks again needs that
        self.assertFalse(end._rx_data_clamped)
        self.assertTrue(end.dte_transmit_ready)
        self.got[1].clear()
        self.run_line(100)
        self.assertGreater(len(self.got[1]), 200)
        self.assertEqual(set(self.got[1]), {0x55})

    def test_a_request_hit_by_two_dropouts_is_still_answered(self):
        for what in ("rate", "retrain"):
            for second in (1, 3):
                with self.subTest(what=what, second=second):
                    self.start(20)
                    asks, end = self.ends
                    asks.request_rate_change(1200) if what == "rate" else asks._start_retrain()
                    for blocks, silent in ((7, None), (8, 1), (3, None), (second, 1), (202, None)):
                        self.run_line(blocks, silent=silent)
                    if second == 1:
                        self.assertNotIn("RATE_CHANGE_RETRY", [e[0] for e in asks.events])
                        self.assertLessEqual(len(self.got[1]), 1)       # nothing was sent
                    self.rates(1200 if what == "rate" else 2400)
                    self.got[1].clear()
                    asks.feed_bytes(self.SENT[:400])
                    self.run_line(250)
                    self.assertEqual(bytes(self.got[1]), self.SENT[:400])

    def test_with_v42_nothing_is_lost(self):
        for asks in (0, 1):
            with self.subTest(asks=asks):
                self.start(150, v42=True)
                self.send(self.SENT[:2000])
                self.run_line(100)
                self.ends[asks].request_rate_change(1200)
                self.run_line(1200)
                self.rates(1200)
                self.assertEqual([bytes(g) for g in self.got], [self.SENT[:2000]] * 2)

    def test_a_far_end_whose_ones_are_not_heard_is_listened_to_all_the_same(self):
        import v22
        for asks in (0, 1):
            with self.subTest(asks=asks), mock.patch.object(v22.V22Modem, "_hear_new_rate", lambda self: None):
                self.start(20)
                self.change(20, asks)
                self.run_line(300)                          # the framing may have to find its place first
                for got in self.got:
                    self.assertIn(bytes(got[-50:]), self.SENT[1000:])



class V22RequestsRecoverTests(_V22PairInData):
    """V.22bis requests (6.4, 6.6) that are late, lost or none at all: both ends come back, at one rate (E90, E91, E92)."""

    def hear_s1(self, end, blocks):
        """This end hears S1 for a while instead of the far end."""
        import v22
        m = self.ends[end]
        noise, real = v22.V22Modem(not m.calling, 2400, profile="v22bis"), m.feed_pcm
        noise._set_tx("s1", 1200)
        m.feed_pcm = lambda pcm: real(struct.pack("<160h", *[int(x) for x in noise.tx_samples(160)]))
        self.run_line(blocks)
        m.feed_pcm = real

    def data_passes(self, one_way):
        for g in self.got:
            g.clear()
        for m in self.ends:
            m.feed_bytes(self.SENT[:200])
        self.run_line(150 + 2 * one_way // 20)
        self.assertEqual([bytes(g) for g in self.got], [self.SENT[:200]] * 2)

    def count(self, name):
        return [[e[0] for e in m.events].count(name) for m in self.ends]

    def test_a_rate_change_over_a_long_round_trip_is_asked_for_once(self):
        for one_way in (460, 600, 760):
            for asks in (0, 1):
                with self.subTest(one_way=one_way, asks=asks):
                    self.start(one_way)
                    for rate in (1200, 2400):
                        self.ends[asks].request_rate_change(rate)
                        self.run_line(250)
                        self.rates(rate)
                        self.data_passes(one_way)
                    self.assertEqual(self.count("RATE_CHANGE_ACCEPTED")[1 - asks], 2)
                    self.assertEqual(self.count("RATE_CHANGE_ACCEPTED")[asks], 0)
                    self.assertEqual(self.count("RATE_CHANGE_RETRY"), [0, 0])
                    self.assertEqual(self.count("RETRAIN_STARTED"), [0, 0])

    def test_a_retrain_over_a_long_round_trip_ends(self):
        for one_way in (20, 300, 600):
            for busy in (False, True):
                with self.subTest(one_way=one_way, busy=busy):
                    self.start(one_way)
                    if busy:
                        self.send(self.SENT[:1500])
                    self.ends[0]._start_retrain(asked=True)
                    self.run_line(500)
                    self.assertEqual(self.count("RETRAIN_STARTED"), [1, 1])
                    self.assertEqual(self.count("RETRAIN_SUCCEEDED"), [1, 1])
                    self.rates(2400)
                    self.data_passes(one_way)

    def fade(self, end, levels, quiet=800):
        """This end hears S1 that fades away in 20 ms blocks, then nothing for ``quiet`` samples."""
        import v22
        m = self.ends[end]
        noise, real = v22.V22Modem(not m.calling, 2400, profile="v22bis"), m.feed_pcm
        noise._set_tx("s1", 1200)
        pcm = [struct.pack("<160h", *[int(level * x) for x in noise.tx_samples(160)]) for level in levels] + [bytes(2 * quiet)]
        m.feed_pcm = lambda _: real(pcm.pop(0))
        self.run_line(len(pcm))
        m.feed_pcm = real

    def test_an_s1_that_fades_away_does_not_shut_the_receiver(self):
        """The signal goes while S1 is still heard, so S1 never ends by itself."""
        for v42 in (False, True):
            for levels in ((1, .2, .04, .006, .001), (1, 1, 1), (1, 1, 1, .5, .2, .1, .05, .02, .01)):
                with self.subTest(v42=v42, levels=levels):
                    self.start(20, v42=v42)
                    self.ends[0].request_rate_change(1200)
                    self.run_line(150)
                    self.send(self.SENT[:1000])
                    self.run_line(12)
                    self.fade(1, levels)
                    self.run_line(75)
                    self.assertFalse(self.ends[1]._rx_data_clamped)
                    self.assertIsNone(self.ends[1]._rate_control)
                    self.run_line(1000)
                    self.rates(1200)
                    if v42:
                        self.assertEqual([bytes(g) for g in self.got], [self.SENT[:1000]] * 2)
                    self.data_passes(20)

    def test_what_follows_an_s1_that_a_dropout_cut_is_no_request(self):
        """The ones of an idle line at 1200 say 2400 as well (6.6.1), and a dropout hides our answer from the far end."""
        for v42 in (False, True):
            with self.subTest(v42=v42):
                self.start(20, v42=v42)
                self.ends[0].request_rate_change(1200)
                self.run_line(150)
                self.rates(1200)
                self.fade(1, (1, .2, .04, .006, .001))
                self.run_line(4)
                self.run_line(10, silent=0)
                self.run_line(300)
                self.rates(1200)
                self.data_passes(20)

    def test_gaps_in_a_retrain_leave_a_good_line_at_2400(self):
        """The level had sunk in the gap and was slow to come back at 2400: noise, by the measure of the step-down (E93)."""
        for one_way, at, gap, between, again in ((20, 25, 2, 2, 3), (20, 22, 5, 4, 6), (150, 31, 5, 2, 6)):
            for v42 in (False, True):
                with self.subTest(one_way=one_way, at=at, v42=v42):
                    self.start(one_way, v42=v42)
                    self.ends[0]._start_retrain(asked=True)
                    for blocks, silent in ((at, None), (gap, 1), (between, None), (again, 1), (400, None)):
                        self.run_line(blocks, silent=silent)
                    self.assertNotIn("RATE_STEP_DOWN_MEASURED", [name for m in self.ends for name, _ in m.events])
                    self.rates(2400)
                    self.data_passes(one_way)

    def test_what_is_learned_of_the_line_outlasts_a_gap(self):
        """One too short to be a loss of the carrier."""
        for rate in (1200, 2400):
            with self.subTest(rate=rate):
                self.start(20)
                if rate == 1200:
                    self.ends[0].request_rate_change(1200)
                    self.run_line(150)
                m = self.ends[1]
                level, turn = m._agc, m._freq
                self.run_line(3, silent=1)
                self.assertTrue(m._carrier)
                self.assertAlmostEqual(m._agc / level, 1.0, delta=0.4 if rate == 1200 else 0.1)
                self.assertAlmostEqual(m._freq, turn, delta=0.02)

    def test_dropouts_do_not_put_off_the_end_of_the_wait(self):
        """Each comes before the 500 ms without one are over; the wait ends after 1.3 s and a round trip of signal."""
        self.start(20)
        self.ends[0].request_rate_change(1200)
        self.run_line(150)
        self.send(self.SENT[:1200])
        self.run_line(50)
        end = self.ends[1]
        self.hear_s1(1, 3)
        for waited in range(20):
            self.run_line(8, silent=1)                      # shorter ones don't count as a loss of signal
            self.run_line(12)
            if end._rate_control is None:
                break
        self.assertLessEqual(waited * 240, 1300 + end._round_trip)
        self.assertEqual(self.count("RATE_CHANGE_ACCEPTED"), [0, 1])        # the one before
        self.run_line(500)
        self.data_passes(20)

    def test_an_s1_that_was_none_shuts_the_receiver_for_half_a_second(self):
        self.start(20)
        self.ends[0].request_rate_change(1200)
        self.run_line(150)
        self.send(self.SENT[:1000])                         # the ones of an idle line would say 2400
        self.run_line(50)
        self.hear_s1(1, 3)
        end = self.ends[1]
        self.run_line(20)
        self.assertTrue(end._rx_data_clamped)
        self.run_line(8)
        self.assertFalse(end._rx_data_clamped)

    def test_data_goes_on_after_an_s1_that_was_none(self):
        for rate in (1200, 2400):
            for v42 in (False, True):
                with self.subTest(rate=rate, v42=v42):
                    self.start(20, v42=v42)
                    if rate == 1200:
                        self.ends[0].request_rate_change(1200)
                        self.run_line(150)
                    self.send(self.SENT[:1000])
                    self.run_line(50)
                    self.hear_s1(1, 3)
                    self.run_line(1000)
                    self.rates(rate)
                    if v42:
                        self.assertEqual([bytes(g) for g in self.got], [self.SENT[:1000]] * 2)
                    else:
                        self.assertGreater(len(self.got[1]), 1000 - (rate // 10) * 1.2)
                        self.assertEqual(bytes(self.got[1][-100:]), self.SENT[900:1000])
                    self.data_passes(20)

    def test_an_s1_that_was_none_while_we_wait_for_the_answer(self):
        for lost in (False, True):                          # and the far end has not heard our request
            with self.subTest(lost=lost):
                self.start(300)
                self.ends[0].request_rate_change(1200)
                self.run_line(14)
                self.run_line(8, silent=1 if lost else None)
                self.hear_s1(0, 3)
                self.run_line(400)
                self.rates(1200)
                self.data_passes(300)

    def test_an_s1_that_was_none_anywhere_in_a_rate_change(self):
        """Before the far end's answer, between it and the ones, as the change ends, and just after."""
        for rate in (1200, 2400):
            for at, blocks, end in ((1, 2, 0), (25, 3, 0), (37, 6, 0), (43, 2, 0), (43, 2, 1), (49, 3, 0), (49, 3, 1), (53, 2, 0)):
                with self.subTest(rate=rate, at=at, blocks=blocks, end=end):
                    self.start(20)
                    if rate == 2400:
                        self.ends[0].request_rate_change(1200)
                        self.run_line(150)
                    self.ends[0].request_rate_change(rate)
                    self.run_line(at)
                    self.hear_s1(end, blocks)
                    self.run_line(300)
                    self.assertEqual(*[m.bit_rate for m in self.ends])
                    self.data_passes(20)

    def test_dropouts_leave_both_ends_at_one_rate(self):
        for what, cuts in (("down", (10, 8, 2, 2)), ("down", (1, 8, 3, 6)), ("down", (7, 2, 4, 6)), ("retrain", (13, 2, 3, 3)),
                           ("retrain", (19, 5, 2, 2)), ("retrain", (13, 8, 4, 2))):
            with self.subTest(what=what, cuts=cuts):
                self.start(20)
                if what == "down":
                    self.ends[0].request_rate_change(1200)
                else:
                    self.ends[0]._start_retrain(asked=True)
                for blocks, silent in zip(cuts, (None, 0, None, 0)):
                    self.run_line(blocks, silent=silent)
                self.run_line(400)
                self.assertEqual(*[m.bit_rate for m in self.ends])
                self.data_passes(20)


if __name__ == "__main__":
    unittest.main()
