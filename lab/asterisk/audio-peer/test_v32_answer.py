#!/usr/bin/env python3
"""Our V32Modem caller against our V32Answerer over a simulated line (v32_loop.py)."""
import unittest

import v8
from v32_loop import run

CALLER, ANSWERER = b"caller says hello\r\n", b"answerer says hello\r\n"


def ok(result):
    c, a, got_c, got_a, _ = result
    return c.connected and a.connected and got_a.endswith(CALLER) and got_c.endswith(ANSWERER)


class LoopTests(unittest.TestCase):
    def test_every_rate_connects_and_carries_data_both_ways(self):
        for rate in (14400, 9600, 4800):
            r = run(rate=rate, seconds=60, use_v8=False)
            self.assertTrue(ok(r), rate)
            self.assertEqual((r[0].bit_rate, r[1].bit_rate), (rate, rate))

    def test_the_answerer_picks_the_highest_common_rate(self):
        r = run(rate=None, seconds=60, use_v8=False)
        self.assertTrue(ok(r))
        self.assertEqual(r[1].bit_rate, 14400)

    def test_short_answerer_trn_is_detected_not_trained_past(self):
        # NIST ACTS sends a training sequence that stops matching our expected TRN at
        # ~2440 symbols, then keeps transmitting something else. We must notice the training end
        # and fall back to decision-directed decoding, not equalise against the wrong sequence.
        # The old detector could not: it started watching the error floor at symbol 2500, so for a
        # shorter TRN the floor was pinned at the already-corrupted value and it never fired.
        for trn_len in (2400, 2000, 1200, 700):
            r = run(rate=9600, seconds=60, use_v8=False, ans_trn=trn_len)
            self.assertTrue(ok(r), f"trn_len={trn_len}: {r[0].state}/{r[1].state}")
            # the first transmission's TRN end must be reported, and close to where it really is
            ends = [int(e.split("after ")[1].split(" ")[0])
                    for _, e in r[0].events if "TRN ended after" in e]
            self.assertTrue(ends, f"trn_len={trn_len}: training end never detected")
            self.assertLessEqual(abs(ends[0] - trn_len), 120,
                                 f"trn_len={trn_len}: reported end at symbol {ends[0]}")

    def test_a_dropout_early_in_trn_is_not_taken_for_its_end(self):
        # Over our SIP trunk (2026-11-24) one lost packet in the answerer's TRN made the error jump at symbol 547; we called
        # that the end of TRN and never formed the equaliser. A jump that recovers is a dropout: train on.
        clean = run(rate=9600, seconds=60, use_v8=False)
        located = [t for t, e in clean[0].events if "answerer TRN located" in e]
        self.assertTrue(located)
        r = run(rate=9600, seconds=60, use_v8=False, drops_to_caller=((located[0] + 0.2, 20),))
        self.assertTrue(ok(r), f"{r[0].state}/{r[1].state}")
        events = [e for _, e in r[0].events]
        self.assertTrue(any("symbols of it did not arrive" in e for e in events), events[:40])
        ends = [int(e.split("after ")[1].split(" ")[0]) for e in events if "TRN ended after" in e]
        self.assertTrue(not ends or ends[0] > 1280, ends)

    def test_long_path_delay_and_echo(self):
        self.assertTrue(ok(run(rate=9600, delay_ms=150, seconds=80, use_v8=False)))
        self.assertTrue(ok(run(rate=14400, delay_ms=40, echo_db=-20, seconds=80, use_v8=False)))

    def test_voip_round_trip_of_1_3_s(self):
        # A Patton dial-in pool over the relay measured a 1.3 s round trip (2026-11-21): the answerer's S comes a
        # round trip after the back-reversal, and our S must last that long too.
        for delay in (350, 650):
            self.assertTrue(ok(run(rate=9600, delay_ms=delay, seconds=80, use_v8=False)), delay)

    def test_the_answerers_return_is_not_our_echo(self):
        # A short training of ours and a long way: the first thing the caller hears in its search is the answerer's
        # second transmission. Taken for an echo at 876 ms it cost two retrains and half the rate (46.6 s, 7200).
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, V32_TRNLEN="1280"):
            r = run(rate=None, delay_ms=600, seconds=40, use_v8=False, ans_trn=1280)
        self.assertTrue(ok(r))
        events = " | ".join(e for _, e in r[0].events)
        self.assertIn("echo: none detected", events)
        self.assertNotIn("retrain", events)
        self.assertEqual(r[0].bit_rate, 14400)

    def test_the_ac_held_for_a_long_round_trip_is_no_restart(self):
        # The answerer holds its AC for 1.2 s after we go quiet; the echo of our own last tone over the beginning of it
        # is no break, and a second of AC after that no new start-up. Two blocks make a break where packets come steadily.
        from unittest import mock
        from v32_stream import V32Modem
        for echo_ms, blocks in ((20, 2), (60, 3)):
            with self.subTest(echo_ms=echo_ms), mock.patch.object(V32Modem, "_restart_break_blocks", return_value=blocks):
                r = run(rate=None, delay_ms=600, seconds=40, use_v8=False, ans_trn=1280, echo_db=-3,
                        caller_echo_ms=echo_ms)
                self.assertTrue(ok(r))
                self.assertFalse([e for m in r[:2] for _, e in m.events if "restart" in e])

    def test_an_answerer_that_notices_our_silence_late_does_not_restart(self):
        # Codex 2026-12-26: its AC went on for 100 ms longer than we expect, and the echo of our own last tone over the
        # beginning of that AC had passed for a break.
        from unittest import mock
        from v32_answer import V32Answerer
        begin, quiet = V32Answerer._begin_training1, []

        def late(a):
            if quiet and quiet[-1] != a._t - a.blk:
                quiet.clear()
            quiet.append(a._t)
            if len(quiet) > 5:
                begin(a)
        with mock.patch.object(V32Answerer, "_begin_training1", late):
            r = run(rate=None, delay_ms=200, seconds=30, use_v8=False, ans_trn=1280, echo_db=-3, caller_echo_ms=60)
        self.assertTrue(ok(r))
        self.assertFalse([e for m in r[:2] for _, e in m.events if "restart" in e])

    def test_answerer_training_delayed_by_an_echo_canceller_sequence(self):
        # V.32 5.4 Note 3: the answerer may precede S/S-bar/TRN with up to 8192T of its own echo-canceller
        # training; a Patton dial-in pool did (2026-11-21) and the caller's +-0.5 s TRN window missed it.
        # Silence of the same length stands in for that sequence here.
        from unittest import mock
        import v32_answer
        original = v32_answer.V32Answerer._begin_training1

        def late(self):
            original(self)
            self.tx.start_training_now(gap_symbols=16 + 3600)        # 1.5 s later than usual

        with mock.patch.object(v32_answer.V32Answerer, "_begin_training1", late):
            self.assertTrue(ok(run(rate=9600, delay_ms=150, seconds=80, use_v8=False)))

        def longest(self):                                           # a full 8192T sequence, then a 1 s S
            original(self)
            self.tx.s_length = 2400
            self.tx.start_training_now(gap_symbols=16 + 8192)
            self._wait_ends += (8192 + 2400 - 256) * self.fs // 2400          # the caller answers that much later

        with mock.patch.object(v32_answer.V32Answerer, "_begin_training1", longest):
            self.assertTrue(ok(run(rate=9600, delay_ms=150, seconds=90, use_v8=False)))

    def test_caller_transmit_clock_ahead_of_its_receive_clock(self):
        # --line-mode v32 on a live call: the sender pulled samples for 0.5 s before the first RTP packet,
        # so NT (transmit counter minus receive counter) came out 670 ms for a ~1.2 s round trip and the
        # Patton never trained on our short S (2026-11-21). Times must stay on the receive clock.
        from unittest import mock
        import v32_stream
        original = v32_stream.V32Modem.__init__

        def ahead(self, *args, **kwargs):
            original(self, *args, **kwargs)
            if type(self) is v32_stream.V32Modem:                     # the caller only
                self._txn += 4000

        with mock.patch.object(v32_stream.V32Modem, "__init__", ahead):
            c, a, got_c, got_a, _ = r = run(rate=9600, delay_ms=500, seconds=90, use_v8=True)
        self.assertTrue(ok(r), [e for _, e in a.events if "FAIL" in e])
        nt = [int(e.split("NT = ")[1].split(" ")[0]) for _, e in c.events if "round-trip estimate" in e][0]
        self.assertAlmostEqual(nt / 2400, 1.05, delta=0.1)

    def test_aa_after_the_answer_tone_option(self):
        # EL_MODEM_V32_AA_AFTER_ANS=1: AA as soon as >=1 s of answer tone ends (V.32 5.4.1), not after AC -- unless
        # the answerer follows the tone with JM (dialup.world 620, 2026-11-21): then V.8 completes first.
        # "during": AA once the tone has lasted 1 s, as slmodemd does, with or without a V.8 answerer.
        from unittest import mock
        import os
        cases = (("1", False, "answer tone ended", "heard AC"), ("1", True, "JM after the answer tone", None),
                 ("during", False, "answer tone heard for 1 s", "heard AC"),
                 ("during", True, "answer tone heard for 1 s", "heard AC"))
        for mode, use_v8, expected, absent in cases:
            with mock.patch.dict(os.environ, {"EL_MODEM_V32_AA_AFTER_ANS": mode}):
                r = run(rate=14400, delay_ms=500, seconds=90, use_v8=use_v8)
            self.assertTrue(ok(r), (mode, use_v8))
            events = " | ".join(e for _, e in r[0].events)
            self.assertIn(expected, events, (mode, use_v8))
            if absent:
                self.assertNotIn(absent, events, (mode, use_v8))

    def test_v42_lapm_between_the_two_engines(self):
        r = run(rate=9600, seconds=80, v42=True, use_v8=False)
        self.assertTrue(ok(r))
        self.assertEqual((r[0].v42_mode, r[1].v42_mode), ("lapm", "lapm"))

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 negotiation cannot run")
    def test_v8_negotiation_precedes_the_v32_handshake(self):
        r = run(rate=9600, seconds=80, use_v8=True)
        self.assertTrue(ok(r))
        self.assertIn("V.8: v8-call", " | ".join(e for _, e in r[0].events))



class AnswererMissedReversalTests(unittest.TestCase):
    def test_caller_still_sending_cc_after_two_round_trips_gets_ac_again(self):
        # The caller missed our CA->AC reversal (a lost frame) and kept sending CC; we used to wait out the call.
        import math as _m
        from v32_answer import V32Answerer, AC2_MARGIN_S
        from v32_stream import BAUD
        a = V32Answerer(use_v8=False, echo=False)
        a.state, a._mt, a._aa_amp = "ac2", 240.0, 3000.0
        a._ac2_at = a._t
        tone = [round(3000 * _m.cos(2 * _m.pi * 1800 * i / a.fs)) for i in range(a.blk)]
        limit = (2 * a._mt / BAUD + AC2_MARGIN_S) * a.fs
        while a._t <= limit:
            a._t += a.blk
            a._answer_tones(tone)
            if a.state != "ac2":
                break
        self.assertEqual(a.state, "gap")
        self.assertGreater(a._t, limit)
        self.assertGreaterEqual(a._gap_left, a._ac_gone_samples(a.blk))
        self.assertTrue(any("restarting with AC" in e for _, e in a.events))


class AnswererEAfterR2Tests(unittest.TestCase):
    """The caller's E is accepted only right after a whole R2 word (V.32bis 5.4)."""

    def _answerer_waiting_for_e(self, r2=0x0FF1, rate=12000):
        from v32_answer import V32Answerer
        a = V32Answerer(use_v8=False, echo=False)
        a._phase, a._rate, a._r2 = "e", rate, r2
        a._bits.clear()
        a._nbits = 0
        return a

    def _feed(self, a, words):
        for w in words:
            for i in range(16):
                a._bits.append((w >> (15 - i)) & 1)
                a._nbits += 1
                a._scan_words()
                if a.connected:
                    return True
        return False

    def test_an_e_shaped_word_after_garbled_bits_is_not_taken(self):
        from v32_caller import RATE_BITS, RATE_WORD_BASE
        a = self._answerer_waiting_for_e()
        e = 0xF000 | RATE_WORD_BASE | RATE_BITS[12000]
        self.assertFalse(self._feed(a, [0x0FF1, 0x5A3C, e]))
        self.assertEqual(a._phase, "e")

    def test_e_after_r2_connects(self):
        from v32_caller import RATE_BITS, RATE_WORD_BASE
        a = self._answerer_waiting_for_e()
        e = 0xF000 | RATE_WORD_BASE | RATE_BITS[12000]
        self.assertTrue(self._feed(a, [0x0FF1, 0x0FF1, e]))
        self.assertEqual(a.bit_rate, 12000)


class AnswererR3FromTrainingTests(unittest.TestCase):
    """R3 is the best shared rate our training on the caller's TRN does not rule out."""

    def _r3_rate(self, floor):
        from v32_answer import V32Answerer
        from v32_caller import rate_word
        a = V32Answerer(use_v8=False, echo=False)
        a._phase, a._trained_floor = "r2", floor
        a._bits.clear()
        a._nbits = 0
        w = rate_word(14400, 12000, 9600, 7200, 4800)
        for _ in range(10):
            for i in range(16):
                a._bits.append((w >> (15 - i)) & 1)
                a._nbits += 1
                a._scan_words()
                if a._phase == "e":
                    return a._rate
        return None

    def test_a_clean_training_keeps_the_top_rate(self):
        self.assertEqual(self._r3_rate(0.002), 14400)
        self.assertEqual(self._r3_rate(None), 14400)

    def test_a_noisy_training_lowers_r3(self):
        self.assertEqual(self._r3_rate(0.1), 12000)
        self.assertEqual(self._r3_rate(0.38), 7200)

if __name__ == "__main__":
    unittest.main()
