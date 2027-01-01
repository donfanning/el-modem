"""A far end that asks for rate changes and retrains before our answer can cross a long round trip (E88)."""
import os
import struct
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import v34_negotiation
from v34_answer_modem import V34AnswerModem
from v34_auto_rate import AutomaticRate, RatePolicyConfig
from v34_modem import V34Modem
from v34_rate_live import limit_transmit_offer, transmit_offer_after

PRODUCT = dict(V34_CALLER_RETRAIN="1", V34_ANSWERER_RETRAIN="1", V34_CONNECTED_RATE="1")
TONE = .08


def engine(trip=1.32, waited=1.4, peer=14, now=31200, **exchange):
    state = dict(initiating=False, cleardown=False, peer=None if peer is None else dict(max_c2a=peer, max_a2c=9))
    live = SimpleNamespace(exchange=SimpleNamespace(**{**state, **exchange}), began=8000)
    return SimpleNamespace(_connected_rate=live, rx_t=8000 + round(8000 * (waited + TONE)), rtd_samples=round(8000 * trip),
                           data_rate=now, negotiated=SimpleNamespace(tx=SimpleNamespace(rate=33600)),
                           _ev=lambda text: None)


class OfferTests(unittest.TestCase):
    def test_the_lower_of_the_rate_in_use_and_the_rate_asked_for(self):
        self.assertEqual(transmit_offer_after(engine(peer=14), "call"), 13)      # it asked for more
        self.assertEqual(transmit_offer_after(engine(peer=11), "call"), 11)      # for less
        self.assertEqual(transmit_offer_after(engine(peer=None), "call"), 13)    # its MP did not arrive
        self.assertEqual(transmit_offer_after(engine(), "answer"), 9)

    def test_only_where_our_answer_was_too_late(self):
        for name, e in dict(level_29=engine(trip=.42), we_asked=engine(initiating=True), cleardown=engine(cleardown=True),
                            waited_as_it_should=engine(waited=6.4), no_round_trip_known=engine(trip=0)).items():
            with self.subTest(name):
                self.assertIsNone(transmit_offer_after(e, "call"))
        e = engine()
        e._connected_rate.exchange = None
        self.assertIsNone(transmit_offer_after(e, "call"))
        e._connected_rate = None
        self.assertIsNone(transmit_offer_after(e, "call"))

    def test_only_our_transmit_direction_is_limited(self):
        core = SimpleNamespace(_local_mp=v34_negotiation.offer(33600))
        limit_transmit_offer(core, "answer", 11)
        self.assertEqual((core._retrain_local_mp["max_a2c"], core._retrain_local_mp["max_c2a"]), (11, 14))
        self.assertEqual(core._local_mp["max_a2c"], 14)
        limit_transmit_offer(core, "answer", 12)                                        # never raised
        self.assertEqual(core._retrain_local_mp["max_a2c"], 11)


class OfferAgainTests(unittest.TestCase):
    def policy(self, limit=13, tx=31200, own=14):
        asked = []
        eng = SimpleNamespace(_tx_offer_limit=limit, bit_rate=tx, rx_bit_rate=28800, v42_mode="lapm")
        control = SimpleNamespace(pending=None, engine=lambda: eng, core=lambda _eng: None,
                                  request=lambda parameter, origin, rates: asked.append((parameter, rates)) or True)
        core = SimpleNamespace(mp_ans=dict(mask=0x3fff, shaping=0), _local_mp=dict(v34_negotiation.offer(33600), max_c2a=own),
                               negotiated=SimpleNamespace(asymmetric=True, tx=SimpleNamespace(baud=24000 / 7)))
        return AutomaticRate(control, RatePolicyConfig(up_backoff_seconds=60.)), eng, core, asked

    def test_after_the_line_has_held_and_each_time_later(self):
        policy, eng, core, asked = self.policy()
        policy._steady = 59.
        self.assertFalse(policy._offer_again(1000., eng, core))
        policy._steady = 61.
        self.assertTrue(policy._offer_again(1000., eng, core))
        self.assertEqual(asked, [(5, (33600, 28800))])
        self.assertFalse(policy._offer_again(1100., eng, core))                         # now it takes 120 s
        policy._steady = 121.
        self.assertTrue(policy._offer_again(1200., eng, core))

    def test_not_without_a_limit_or_anything_more_to_offer(self):
        for kw in (dict(limit=None), dict(tx=33600), dict(own=13), dict(own=13, tx=28800)):
            with self.subTest(**kw):
                policy, eng, core, asked = self.policy(**kw)
                policy._steady = 1000.
                self.assertFalse(policy._offer_again(1000., eng, core))
                self.assertEqual(asked, [])

    def test_a_refused_request_does_not_make_the_next_one_later(self):
        policy, eng, core, asked = self.policy()
        policy._steady = 61.
        policy.requests.extend([900.] * 8)                                              # the limit of eight in 300 s
        self.assertFalse(policy._offer_again(1000., eng, core))
        self.assertEqual(asked, [])
        self.assertFalse(policy._offer_again(1199., eng, core))
        self.assertTrue(policy._offer_again(1201., eng, core))                          # still after 60 s, not 120


class PairedTests(unittest.TestCase):
    """The far end trains at 31200 and asks for 33600 once in data; it gives up on us after 1.4 s."""

    def retrain_offer(self, us, board, one_way):
        role, key, core = (("call", "max_c2a", lambda: board.answerer) if us.__class__ is V34Modem
                           else ("answer", "max_a2c", lambda: board.caller))
        mine = lambda: us.caller if role == "call" else us.answerer
        line = {us: deque([0] * one_way * 8), board: deque([0] * one_way * 8)}

        def run(condition, limit=60):
            for _ in range(limit * 50):
                if condition():
                    return
                line[board].extend(us.tx_samples(160))
                line[us].extend(board.tx_samples(160))
                for m in (us, board):
                    m.feed_pcm(struct.pack("<160h", *(int(line[m].popleft()) for _ in range(160))))
            self.fail("timed out")

        def wait(seconds):
            blocks = iter(range(round(seconds * 50)))
            run(lambda: next(blocks, None) is None)

        core()._local_mp[key] = 13
        ready = lambda: us.connected and board.connected and not us._retraining and not board._retraining
        run(ready)
        wait(2)
        core()._local_mp[key] = 14
        board.request_rate_change(rates=(board.bit_rate, 33600))
        wait(1.4)
        heard = core()._connected_rate.exchange is None or core()._connected_rate.exchange.s_received
        if heard:
            run(lambda: us.bit_rate == 33600)
            self.assertIsNone(us._tx_offer_limit)
            return None
        board.request_retrain()
        run(lambda: us._retraining)
        run(ready)
        self.assertEqual(us.bit_rate, 31200)
        self.assertEqual(mine()._local_mp[key], 14)
        limited = us._tx_offer_limit
        wait(1)
        us.request_rate_change(rates=(33600, us.rx_bit_rate))       # as v34_auto_rate does once the line has held
        run(lambda: us.bit_rate == 33600)
        self.assertIsNone(us._tx_offer_limit)
        return limited

    def test_the_retrain_offers_no_more_and_our_own_request_does_again(self):
        with mock.patch.dict(os.environ, PRODUCT):
            for calling in (True, False):
                with self.subTest(calling=calling):
                    ends = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
                    us, board = ends if calling else ends[::-1]
                    self.assertEqual(self.retrain_offer(us, board, 660), 13)

    def test_a_short_round_trip_is_answered_in_time(self):
        with mock.patch.dict(os.environ, PRODUCT):
            self.assertIsNone(self.retrain_offer(V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600), 100))


if __name__ == "__main__":
    unittest.main()
