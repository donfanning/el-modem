#!/usr/bin/env python3
"""V.32 pairs that hear their own echo (2026-12-14).

v32_loop's echo_db used to add no echo at all (its history was shorter than the delay it read from), so no paired test
had ever run with one. With it real, three faults showed:
- EchoCanceller.process normalised NLMS by the tap input's energy alone: an answerer silent between its two trainings
  divided the caller's full signal by near-zero input, its taps ran away, and its second training received our own
  estimate at ~2000 times the caller's level.
- The answerer had no round trip of its own, so its echo search stopped at the 312 ms near default and never found a
  far echo.
- The canceller kept adapting (mu 0.005) once the far end was transmitting: misadjustment noise left a caller's
  second TRN at -24 dB and its 14400 data corrupt under a -20 dB echo.
"""
import random
import unittest

import v32_loop
from v32_stream import EchoCanceller

CALLER, ANSWERER = b"caller says hello\r\n", b"answerer says hello\r\n"


def _clean(result):
    c, a, got_c, got_a, _ = result
    retrains = sum(c._retrain_counts[k] for k in ("local_started", "peer_started", "automatic_started"))
    return c.bit_rate, a.bit_rate, got_c == ANSWERER, got_a == CALLER, retrains


class EchoPairTests(unittest.TestCase):
    def test_far_echo_at_acts_delay_connects_at_14400_without_retraining(self):
        # NIST ACTS measured its echo of our signal ~455 ms back, 18 dB under its own signal
        result = v32_loop.run(rate=None, delay_ms=225, use_v8=False, seconds=40, echo_db=-18, ans_trn=1280)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))

    def test_answerer_finds_a_far_echo_from_its_own_round_trip(self):
        c, a, _, _, _ = v32_loop.run(rate=None, delay_ms=225, use_v8=False, seconds=40, echo_db=-18, ans_trn=1280)
        self.assertGreater(a._round_trip_samples(), 0)
        self.assertTrue(a.ec.enabled)
        self.assertGreater(a._echo_detected_delay / 4800, 0.4)          # T/2 samples: the 450 ms far echo, not none

    def test_near_echo_at_14400_keeps_both_payloads_exact(self):
        result = v32_loop.run(rate=14400, delay_ms=40, use_v8=False, seconds=40, echo_db=-20)
        self.assertEqual(_clean(result)[:4], (14400, 14400, True, True))


class StrongEchoTests(unittest.TestCase):
    """The answerer told "the caller is quiet" and "this is the caller's tone" by fixed measures its own echo could
    exceed. Nothing then ended the handshake but its time limit."""

    def test_the_caller_is_heard_over_an_echo_that_outlasts_the_search_for_it(self):
        result = v32_loop.run(rate=None, delay_ms=400, use_v8=False, seconds=40, echo_db=-9, ans_trn=1280)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))

    def test_our_own_tones_do_not_hide_the_far_end_s(self):
        result = v32_loop.run(rate=None, delay_ms=20, use_v8=False, seconds=40, echo_db=-4, ans_trn=1280)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))


class TrainingIsNoToneTests(unittest.TestCase):
    """S, which begins a far end's training, is 600, 1800 and 3000 Hz at once: its own tones and ours. It comes unasked
    from a far end that went on without us, and S-bar after it is the reversal of all three."""

    CALLER, ANSWERER, S = (1800,), (600, 3000), (600, 1800, 3000)

    def play(self, modem, listen, far, ours, echo_db, state, before=3, off=0, reported=False):
        """The states after each 20 ms block. ``far``: (tones, sign, blocks), every signal at the same power; S has
        half of it at 1800 Hz. Our own tones come back at ``echo_db``, and did for ``before`` blocks already. The far
        end's are ``off`` Hz too high. ``reported``: the media layer knows that the silent blocks are lost packets."""
        import math
        modem.state, states = state, []
        wave = lambda tones, share, k, off=0: sum(3000 * share[f] ** .5 * math.cos(2 * math.pi * (f + off) * k / 8000 + .3)
                                                  for f in tones)
        even = {tones: dict.fromkeys(tones, 1 / len(tones)) for tones in (self.CALLER, self.ANSWERER)}
        even.update({self.S: {600: .25, 1800: .5, 3000: .25}, (): {}})
        gain = 0 if echo_db is None else 10 ** (echo_db / 20)
        for tones, sign, blocks in [((), 0, before), *far]:
            for _ in range(blocks):
                modem._t += modem.blk
                if reported and not tones:
                    modem.note_concealed_rx(modem.blk)
                listen([sign * wave(tones, even[tones], k, off) + gain * wave(ours, even[ours], k + 3)
                        for k in range(modem._t - modem.blk, modem._t)])
                states.append(modem.state)
        return states[before:]

    def test_the_caller_takes_no_training_for_the_second_reversal(self):
        from v32_stream import V32Modem
        for echo in (None, -20, -12, -6):
            with self.subTest(echo=echo):
                m = V32Modem(use_v8=False, capture=False)
                states = self.play(m, m._handshake_tones, [(self.ANSWERER, 1, 20), (self.ANSWERER, -1, 15),
                                                           (self.S, 1, 5), (self.S, -1, 1)], self.CALLER, echo, "aa")
                self.assertEqual(states[19:21], ["aa", "cc"])
                self.assertNotIn("train1", states)

    def test_the_answerer_takes_no_training_for_the_caller_s_reversal(self):
        from v32_answer import V32Answerer
        for echo in (None, -20, -12, -6):
            with self.subTest(echo=echo):
                a = V32Answerer(use_v8=False, trn_length=1280)
                self.play(a, a._answer_tones, [(self.CALLER, 1, 10), (self.S, -1, 5), (self.S, 1, 1)],
                          self.ANSWERER, echo, "ac")
                self.assertEqual(a.state, "ca")
                self.assertFalse(any("reversal" in e for _, e in a.events), a.events)
                # and not for its AA when we start again
                states = self.play(a, a._answer_tones, [(self.S, 1, 8)], self.ANSWERER, echo, "ac")
                self.assertEqual(set(states), {"ac"})

    def test_the_real_reversals_are_heard_over_the_same_echoes(self):
        from v32_answer import V32Answerer
        from v32_stream import V32Modem
        for echo in (None, -12, -4):
            with self.subTest(echo=echo):
                m = V32Modem(use_v8=False, capture=False)
                self.play(m, m._handshake_tones, [(self.ANSWERER, s, 10) for s in (1, -1, 1)], self.CALLER, echo, "aa")
                self.assertEqual(m.state, "train1")
                a = V32Answerer(use_v8=False, trn_length=1280)
                self.play(a, a._answer_tones, [(self.CALLER, s, 10) for s in (1, -1)], self.ANSWERER, echo, "ac")
                self.assertTrue(any("AA->CC reversal" in e for _, e in a.events), a.events)


    def test_a_tone_that_begins_together_with_our_echo_is_heard_once_it_outlasts_s(self):
        from types import SimpleNamespace
        from v32_answer import V32Answerer
        from v32_stream import V32Modem
        m = V32Modem(use_v8=False, capture=False)
        states = self.play(m, m._handshake_tones, [(self.ANSWERER, 1, 12), (self.ANSWERER, -1, 2)], self.CALLER, -3,
                           "aa", before=0)
        self.assertEqual(states[11:13], ["aa", "cc"])
        # a reversal before that counts, from when it came, also after a long time without a tone
        for state, then in (("aa", "cc"), ("cc", "train1")):
            m = V32Modem(use_v8=False, capture=False)
            m._ac_gone = 100 if state == "aa" else 0
            self.play(m, m._handshake_tones, [(self.ANSWERER, 1, 4), (self.ANSWERER, -1, 12)], self.CALLER, -3, state, 0)
            self.assertEqual(m.state, then)
        self.assertEqual(m._rev2_at, 5 * m.blk)
        # an echo 6 dB down is far less than S would bring: no doubt
        a = V32Answerer(use_v8=False, trn_length=1280)
        self.assertEqual(self.play(a, a._answer_tones, [(self.CALLER, 1, 3)], self.ANSWERER, -6, "ac", 0)[-1], "ca")
        # a caller's S lasts a round trip longer, here 0.2 s; without one measured it can be 2.5 s
        for rtt, earliest in ((.2, .31), (None, 2.5)):
            a = V32Answerer(use_v8=False, trn_length=1280)
            a.call_measurements = SimpleNamespace(rtt_upper=lambda: rtt)
            states = self.play(a, a._answer_tones, [(self.CALLER, 1, 140)], self.ANSWERER, -3, "ac", before=0)
            self.assertAlmostEqual(states.index("ca") * .02, earliest, delta=.08)

    def both_ends(self):
        from v32_answer import V32Answerer
        from v32_stream import V32Modem
        m, a = V32Modem(use_v8=False, capture=False), V32Answerer(use_v8=False, trn_length=1280)
        return (m, m._handshake_tones, self.ANSWERER, self.CALLER), (a, a._answer_tones, self.CALLER, self.ANSWERER)

    def test_a_carrier_a_few_hz_off_does_not_reverse_while_it_is_in_doubt(self):
        for off in (0, 3, 5, -5):
            for modem, listen, far, ours in self.both_ends():
                with self.subTest(off=off, modem=type(modem).__name__):
                    # our echo begins with the far end's tone, 3 dB below it. The real reversal is dated from its block
                    state = "aa" if far == self.ANSWERER else "ca"
                    states = self.play(modem, listen, [(far, 1, 140)], ours, -3, state, before=0, off=off)
                    self.assertEqual(set(states), {state})
                    self.assertFalse(modem.events)
                    self.assertLessEqual(len(modem._ph_hist), 8)

    def test_a_reversal_in_doubt_is_dated_from_its_block_with_a_carrier_off_as_well(self):
        for off in (0, 3, -5):
            with self.subTest(off=off):
                (m, listen, far, ours), _ = self.both_ends()
                self.play(m, listen, [(far, 1, 4), (far, -1, 12)], ours, -3, "cc", 0, off)
                self.assertEqual((m.state, m._rev2_at), ("train1", 5 * m.blk))

    def test_the_phases_of_s_do_not_count_for_the_tone_after_it(self):
        for modem_no in (0, 1):
            for gap in range(5):
                modem, listen, far, ours = self.both_ends()[modem_no]
                with self.subTest(modem=type(modem).__name__, gap=gap):
                    state = "cc" if far == self.ANSWERER else "ca"
                    states = self.play(modem, listen, [(far, 1, 12), (self.S, -1, 5), ((), 0, gap), (far, 1, 8)],
                                       ours, None, state)
                    self.assertEqual(set(states), {state})
                    self.assertFalse(modem.events)

    def test_a_reversal_from_before_a_gap_does_not_count_for_the_tone_after_it(self):
        for gap in (4, 5, 8, 12):
            with self.subTest(gap=gap, before="a tone in doubt"):
                (m, listen, far, ours), _ = self.both_ends()
                self.play(m, listen, [(far, 1, 2), (far, -1, 2), ((), 0, gap), (far, 1, 10)], ours, -3, "aa", 0)
                self.assertEqual((m.state, m.events), ("aa", []))
            for modem, listen, far, ours in self.both_ends():
                # S, and then the tone at half its power: as loud as S had it
                with self.subTest(gap=gap, before="S", modem=type(modem).__name__):
                    state = "cc" if far == self.ANSWERER else "ca"
                    states = self.play(modem, listen, [(far, 1, 12), (self.S, -1, 5), ((), 0, gap), (far, .7071, 8)],
                                       ours, None, state)
                    self.assertEqual((set(states), modem.events), ({state}, []))

    def test_a_reversal_inside_a_block_is_seen_with_the_carrier_off(self):
        # wherever it falls in the 20 ms block, with the 7 Hz that V.32 allows
        import math
        for off in (0, 3, 7, -7):
            for modem_no in (0, 1):
                for split in range(0, 160, 16):
                    modem, listen, far, _ = self.both_ends()[modem_no]
                    with self.subTest(off=off, modem=type(modem).__name__, split=split):
                        modem.state = "aa" if far == self.ANSWERER else "ac"
                        for b in range(14):
                            modem._t += 160
                            listen([(-1 if k >= 7 * 160 + split else 1) * sum(2400 * math.cos(
                                2 * math.pi * (f + off) * k / 8000 + .3) for f in far) for k in range(b * 160, b * 160 + 160)])
                        self.assertEqual(sum("reversal" in e for _, e in modem.events), 1, modem.events)

    def test_a_reversal_shows_across_lost_audio(self):
        for off in (0, 1, -7):
            for gap in (2, 5, 12, 24):          # after 0.5 s the caller takes the attempt for over
                for sign in (1, -1):
                    (m, m_listen, ac, aa), (a, a_listen, *_) = self.both_ends()
                    with self.subTest(off=off, gap=gap, sign=sign):
                        # the answerer: a caller does nothing but reverse, so its phase before the gap counts
                        states = self.play(a, a_listen, [(aa, 1, 6), ((), 0, gap), (aa, sign, 3)], ac, None, "ac", 3, off)
                        self.assertEqual(states[-1], "ca")
                        self.assertEqual(sum("AA->CC" in e for _, e in a.events), sign < 0, a.events)
                        # the caller: only where the packets are known to be lost. An answerer can begin afresh
                        for reported in (True, False):
                            (m, m_listen, *_), _ = self.both_ends()
                            self.play(m, m_listen, [(ac, 1, 6), ((), 0, gap), (ac, sign, 3)], aa, None, "aa", 3, off, reported)
                            self.assertEqual(m.state, "cc" if sign < 0 and (reported or gap < 4) else "aa")

    def test_a_new_attempt_keeps_nothing_of_the_one_before(self):
        # We gave up our CC: the answerer's fresh AC, however long it holds it, has no reversal in the break before it
        for silent in (25, 100, 200):
            (m, listen, ac, aa), _ = self.both_ends()
            with self.subTest(silent=silent):
                self.play(m, listen, [(ac, 1, 30), (ac, -1, 20), ((), 0, silent), (ac, 1, 200)], aa, None, "aa", 0)
                self.assertEqual((m.state, m._s_extra), ("aa", 0), m.events)
                self.assertEqual(sum("sending CC" in e for _, e in m.events), 1, m.events)

    def test_a_new_tone_has_its_own_carrier(self):
        # The last tone's drift, put on the first block of the next one, made two reversals of one
        for old, new in ((5, -5), (-5, 5), (5, 5)):
            for reversed_before in (0, 10):
                (m, listen, ac, aa), _ = self.both_ends()
                with self.subTest(old=old, new=new, reversed_before=reversed_before):
                    self.play(m, listen, [(ac, 1, 14), (ac, -1, reversed_before), ((), 0, 30)], aa, None, "aa", 0, old)
                    m.events.clear()
                    self.play(m, listen, [(ac, 1, 1), (ac, -1, 6)], aa, None, m.state, 0, new)
                    self.assertEqual((m.state, sum("reversal" in e for _, e in m.events)), ("cc", 1), m.events)

    def test_a_near_echo_under_a_far_tone_whose_carrier_is_off(self):
        # the caller has its own echo at once and hears the answerer's AC for a long round trip before the reversal
        from unittest import mock
        import os
        init = v32_loop.V32Answerer.__init__

        def off(answerer, *args, **kw):
            init(answerer, *args, **kw)
            answerer.tx.carrier += 3
        with mock.patch.dict(os.environ, {"EL_MODEM_V32_AA_AFTER_ANS": "1"}), \
                mock.patch.object(v32_loop.V32Answerer, "__init__", off):
            result = v32_loop.run(rate=None, delay_ms=200, use_v8=False, seconds=22, echo_db=-3, ans_trn=1280,
                                  caller_echo_ms=20)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))
        self.assertAlmostEqual(result[1]._mt, 1080, delta=48)

    def test_a_caller_that_sends_its_tone_right_after_the_answer_tone(self):
        # its AA and the echo of the answerer's AC then arrive in the same moment over any distance
        from unittest import mock
        import os
        with mock.patch.dict(os.environ, {"EL_MODEM_V32_AA_AFTER_ANS": "1"}):
            for delay, echo in ((10, -6), (10, -3), (25, -3), (75, -3)):
                with self.subTest(delay=delay, echo=echo):
                    result = v32_loop.run(rate=None, delay_ms=delay, use_v8=False, seconds=22, echo_db=echo, ans_trn=1280)
                    self.assertEqual(_clean(result), (14400, 14400, True, True, 0))

    def test_a_reversal_that_arrives_quieter_is_heard(self):
        # one end's level drops by 3 dB with its reversal and stays there, while our own tones come back 6 dB down
        from unittest import mock
        for end, delay in ((v32_loop.V32Modem, 200), (v32_loop.V32Answerer, 200), (v32_loop.V32Modem, 10)):
            with self.subTest(end=end.__name__, delay=delay):
                real, dropped = end.tx_samples, []

                def quieter(modem, count):
                    samples = real(modem, count)
                    if type(modem) is not end:              # the answerer is a V32Modem too
                        return samples
                    if modem.state in ("cc", "ca"):
                        dropped.append(True)
                    return [round(v * .71) for v in samples] if dropped else samples
                with mock.patch.object(end, "tx_samples", quieter):
                    result = v32_loop.run(rate=None, delay_ms=delay, use_v8=False, seconds=22, echo_db=-6, ans_trn=1280)
                self.assertTrue(dropped)
                self.assertEqual(_clean(result), (14400, 14400, True, True, 0))


class CallerHeardTests(unittest.TestCase):
    """V32Answerer._wait_caller by itself: 20 ms blocks of level, 1 being the caller's own."""

    def when(self, level, trip=.8, seconds=6., stopped=None, gap=None):
        """(when the answerer says the caller's S began, when it said so), seconds since our training began."""
        from types import SimpleNamespace
        from v32_answer import V32Answerer
        a = V32Answerer(use_v8=False, trn_length=1280)                     # our R1 starts at 0.65 s
        a._mt, a._ref_power, a._tx_tm0, a.tx = trip * 2400, 1., 0, SimpleNamespace(stop=lambda: None)
        a._stop_trip = None if stopped is None else stopped * 2400
        for b in range(int(seconds * 50)):
            a._t = a._txn = 160 * b
            a.ubase = 96 * b                                               # T/2 samples received
            if gap and gap[0] <= b * .02 < gap[1]:
                a._silent_at = a.ubase
            a._rx_power = level(b * .02)
            a._wait_caller()
            if a._rx_mode == "locate_c":
                return a._s_seen_at + .03, b * .02
        return None

    def heard(self, *args, begins=2., late=.06, **kw):
        began, said = self.when(*args, **kw)
        self.assertAlmostEqual(began, begins, delta=.03)
        self.assertLess(said - began, late)

    def test_over_an_echo_of_any_strength(self):
        for echo in (0., .03, .06, .25, 1.):
            with self.subTest(echo=echo):
                self.heard(lambda t: echo * (t >= .8) + 1.7 * (t >= 2.))
                self.assertIsNone(self.when(lambda t: echo * (t >= .8)))   # our own echo coming in is not the caller

    def test_once_the_canceller_has_taken_a_loud_echo_off(self):
        self.heard(lambda t: 1.7 * (.8 <= t < 1.4) + 1.7 * (t >= 2.))

    def test_a_round_trip_read_too_long_only_delays_it(self):
        # the S is there already when we start to listen; its beginning is what the training is looked for from
        self.heard(lambda t: .06 + 1.7 * (t >= 1.36), trip=1., begins=1.36, late=.34)

    def test_the_second_measurement_of_the_round_trip_counts_when_it_is_shorter(self):
        # our first reversal reached the caller 0.7 s late: its S was there all the time we listened to "the line"
        level = lambda t: .06 + 1.7 * (t >= 1.)
        self.assertIsNone(self.when(level, trip=1.))
        self.heard(level, trip=1., stopped=.2, begins=1.)

    def test_the_dip_of_lost_audio_is_no_level_of_the_line(self):
        # it made the level "vary" so much that the S did not stand out from it any more
        level = lambda t: .5 * (t >= .1) * (not .3 <= t < .4) + 1. * (t >= 1.)
        self.heard(level, trip=.1, gap=(.3, .4), begins=1.)

    def test_a_level_that_varies_is_not_the_caller(self):
        import random
        rng = random.Random(2)
        self.assertIsNone(self.when(lambda t: 1. + rng.gauss(0, .05), seconds=20.))


class EchoJumpInDataTests(unittest.TestCase):
    def test_a_jump_costs_some_data_but_no_retrain(self):
        text = bytes(range(33, 126)) * 400
        c, a, _, _, _ = v32_loop.run(rate=None, delay_ms=20, use_v8=False, seconds=19, echo_db=-15, ans_trn=1280,
                                     answerer_text=text, echo_jump=(15., 11.25))
        self.assertTrue(c.connected)
        self.assertEqual(c.ec.jumps, [54])
        self.assertEqual(sum(c._retrain_counts.values()), 0)
        self.assertLess(c._mse, c._good.limit())


class AnswererClockTests(unittest.TestCase):
    def test_answerer_transmit_clock_ahead_keeps_mt_on_the_receive_clock(self):
        """MT feeds the answerer's echo search, V.42 timing and E budget, so it must be a receive-clock interval: a
        sender primed 200 ms before the first packet once made it 310 ms for a 510 ms round trip, the far echo went
        unfound and the pair retrained twice (the answerer counterpart of the caller's transmit-clock test)."""
        from unittest import mock
        from v32_answer import V32Answerer
        original = V32Answerer.__init__

        def primed(self, *args, **kwargs):
            original(self, *args, **kwargs)
            for _ in range(10):
                self.tx_samples(160)                      # 200 ms of our transmit before anything is received

        with mock.patch.object(V32Answerer, "__init__", primed):
            result = v32_loop.run(rate=None, delay_ms=225, use_v8=False, seconds=40, echo_db=-18, ans_trn=1280)
        a = result[1]
        self.assertAlmostEqual(a._mt / 2400, 0.51, delta=0.03)
        self.assertEqual(_clean(result), (14400, 14400, True, True, 0))

    def test_a_negative_echo_jump_is_refused(self):
        with self.assertRaises(ValueError):
            v32_loop.run(rate=9600, seconds=1, echo_db=-20, echo_jump=(0.5, -9))


class StepDownCapTests(unittest.TestCase):
    def test_a_later_clean_training_lifts_an_earlier_step_down_cap(self):
        """One transient training steps the call down; the next measures a clean line. Its rates, not the transient's,
        decide (NIST ACTS 2026-12-14: capped at 4800 by a training right after a media gap, though the next one
        measured 0.004, good for 14400)."""
        from unittest import mock
        import v32_stream
        original = v32_stream.V32Modem._connect_after_e
        injected = []

        def transient(self, *args, **kwargs):
            if type(self) is v32_stream.V32Modem and not injected:
                injected.append(self._rate)               # stand-in for a training that read a transient error
                self._restart_line("transient training (test)", connected=self.connected, stepdown=4800)
                return None
            return original(self, *args, **kwargs)

        with mock.patch.object(v32_stream.V32Modem, "_connect_after_e", transient):
            result = v32_loop.run(rate=None, delay_ms=40, use_v8=False, seconds=60)
        c = result[0]
        self.assertEqual(injected, [14400])
        self.assertTrue(any("above the 4800 bps left by an earlier step-down to 4800" in e for _, e in c.events),
                        [e for _, e in c.events if "retrain" in e])
        self.assertIsNone(c._rate_cap)
        self.assertEqual(_clean(result)[:4], (14400, 14400, True, True))


class RegularisedCancellerTests(unittest.TestCase):
    def test_taps_stay_bounded_when_our_signal_is_near_silent(self):
        """Train on our echo, then let a full-size far signal arrive while we send near silence: the taps must not
        grow (they grew past 500 against a trained size near 0.3)."""
        rng = random.Random(4)
        ec = EchoCanceller()
        delay = 400
        ec.configure(delay - ec.L // 2)
        path = [0.3, 0.6 + 0.2j, 0.1]
        tx = []
        for m in range(12000):
            loud = m < 6000
            s = complex(rng.choice((-3, -1, 1, 3)), rng.choice((-3, -1, 1, 3))) if loud else complex(
                rng.gauss(0, 0.01), rng.gauss(0, 0.01))
            tx.append(s)
            ec.push_tx(s)
            echo = sum(h * tx[m - delay - i] for i, h in enumerate(path) if m - delay - i >= 0)
            far = 0j if loud else complex(rng.gauss(0, 3), rng.gauss(0, 3))
            ec.process(echo + far, m, 0.1)
            if m == 5999:
                trained = max(abs(c) for c in ec.c)
        self.assertLess(max(abs(c) for c in ec.c), 2 * trained)


if __name__ == "__main__":
    unittest.main()
