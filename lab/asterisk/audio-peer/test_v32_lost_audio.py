"""V.32 start-up when 100 or 240 ms of audio are lost around one of its tone reversals, or at its first training."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import v32_loop
from v32_answer import V32Answerer
from v32_stream import V32Modem


class LostReversalTests(unittest.TestCase):
    """30 ms each way, plain answer tone: AC from 5.38 s, AA from 5.50, CA from 5.60, CC from 5.66, AC again from 5.76."""

    def call(self, to=None, at=0.0, ms=100, delay=30, **kw):
        self.round_trip = 2 * delay * 2.4 + 120
        drops = {f"drops_to_{to}": ((at, ms),)} if to else {}
        self.result = v32_loop.run(rate=None, delay_ms=delay, use_v8=False, seconds=40, ans_trn=1280, **drops, **kw)
        c, a, got_c, got_a, _ = self.result
        events = sorted([(t, "caller", e) for t, e in c.events] + [(t, "answerer", e) for t, e in a.events])
        self.assertEqual((c.bit_rate, a.bit_rate, b"answerer says hello" in got_c, b"caller says hello" in got_a),
                         (14400, 14400, True, True), events)
        return " | ".join(f"{who}: {e}" for _, who, e in events), max(t for t, _, _ in events)

    def test_the_answerer_sees_a_reversal_across_the_gap(self):
        # the phase before the gap tells: no waiting, also with both carriers 7 Hz off
        for at, ms in ((5.60, 100), (5.68, 240)):
            with self.subTest(at=at, ms=ms):
                events, end = self.call("answerer", at, ms)
                self.assertNotIn("reversing again", events)
                self.assertLess(end, 12.5)
                # the gap makes the round trip look longer; that must not hold up our training once the caller stops
                when = {e.split(";")[0].split(":")[0]: t for t, e in self.result[1].events}
                self.assertLess(when["caller quiet"] - when["reverted CA->AC"], .2)

    def test_the_caller_does_where_the_packets_are_known_to_be_lost(self):
        events, end = self.call("caller", 5.52, 240, report_drops=True)
        self.assertNotIn("reversing again", events)
        self.assertLess(end, 12.5)

    def test_the_answerer_reverses_again_when_its_first_reversal_was_lost(self):
        events, end = self.call("caller", 5.52, 240)
        self.assertIn("answerer: our AC->CA reversal not answered", events)
        self.assertNotIn("restarting with AC", events)
        self.assertLess(end, 15.5)
        self.assertAlmostEqual(self.result[1]._mt, 264, delta=60)            # a round trip, not all that time

    def test_an_answerer_that_only_waits_is_helped_by_the_caller(self):
        def begin(answerer, real=V32Answerer._begin_training1):
            # nothing else of its own goes by the count
            answerer.counted, answerer._mt = answerer._mt, min(answerer._mt, self.round_trip)
            real(answerer)

        def locate(answerer, real=V32Answerer._locate_caller):      # "wait for a period MT" from the caller's S (5.4.2)
            with mock.patch.object(answerer, "_mt", answerer.counted):
                real(answerer)
        with mock.patch.object(V32Answerer, "_unanswered", lambda self: None), \
                mock.patch.object(V32Answerer, "_restart_with_ac", lambda self, why=None: None), \
                mock.patch.object(V32Answerer, "_begin_training1", begin), \
                mock.patch.object(V32Answerer, "_locate_caller", locate):
            events, _ = self.call("caller", 5.52, 240)
            self.assertIn("it was in the gap -> sending CC", events)
            # its second one: 200 ms each way, our CC from 6.16 s, its AC again at 6.64
            events, _ = self.call("caller", 6.60, 240, delay=200)
            self.assertIn("it was in the gap, round trip done", events)
            # ours: an answerer that drops the old phase at a gap
            with mock.patch.object(V32Answerer, "_tone_goes_on", V32Modem._tone_goes_on):
                events, _ = self.call("answerer", 5.60)
                self.assertIn("caller: our CC not answered", events)

    def test_a_caller_that_only_waits_is_helped_by_the_answerer(self):
        with mock.patch.object(V32Modem, "_unanswered", lambda self: None), \
                mock.patch.object(V32Answerer, "_tone_goes_on", V32Modem._tone_goes_on):
            # it is in CC, takes our repeated reversal for the second and stops: we begin again
            events, _ = self.call("answerer", 5.60)
        self.assertIn("caller stopped at our repeated reversal: restarting with AC", events)

    def test_lost_audio_is_not_the_caller_stopping(self):
        # 200 ms each way: our CA->AC leaves at 6.40 s and its silence cannot be back before 6.80
        events, end = self.call("answerer", 6.40, delay=200)
        self.assertNotIn("retrain", events)
        self.assertLess(end, 15)

    def test_a_lost_training_costs_one_restart(self):
        # the restart budget went within three blocks: the search for the caller's TRN ran on after the restart
        events, _ = self.call("answerer", 7.20)
        self.assertEqual(events.count("restarting with AC"), 1)

    def test_training_goes_on_after_the_gap(self):
        # 0.7 s, soon after the caller's training began: the equaliser "learned" from the silence and blew up
        events, end = self.call("answerer", 7.24, 700)
        self.assertRegex(events, r"answerer: equaliser trained \(error floor 0\.0\d+\), 1[67]\d\d symbols of it did not arrive")
        self.assertNotIn("restarting", events)
        self.assertLess(end, 12.5)

    def test_a_training_that_begins_in_a_gap(self):
        # the first 40 ms of the caller's are lost: there was no level yet to tell the silence by
        events, end = self.call("answerer", 7.00, 240)
        self.assertNotIn("nothing learned", events)
        self.assertLess(end, 12.5)

    def test_a_lost_first_training_does_not_spoil_the_second(self):
        # nearly all of the answerer's first training is lost at the caller: its taps were the start of the second one
        events, _ = self.call("caller", 7.28, 700, delay=200)
        self.assertIn("nothing learned from it", events)
        self.assertNotIn("offers 4800", events)

    def test_the_far_level_is_not_that_of_a_gap(self):
        # the gap lies where the first training ends and is looked for: the caller took the silence for the answerer's
        # level and its own echo for the answerer coming back
        events, _ = self.call("caller", 6.24, 700, echo_db=-20, caller_echo_ms=20)
        self.assertIn("answerer's second transmission started", events)

    # second try: the caller's S from 6.88 s, its TRN from 7.13, our second training from 10.32, its E at 11.12

    def test_the_caller_follows_a_new_ac_under_its_own_loud_echo(self):
        # S and the start of its TRN are lost: AC again, while the caller's training comes back to it at -3 dB
        events, end = self.call("answerer", 6.90, 700, echo_db=-3, caller_echo_ms=20)
        self.assertIn("caller's TRN not found: restarting with AC", events)
        self.assertIn("answerer restarted with AC instead of training", events)
        self.assertLess(end, 18)

    def test_a_lost_e_starts_over(self):
        # a single word, 7 ms: one lost packet at that moment left both ends waiting for the rest of the call
        for ms in (20, 240):
            with self.subTest(ms=ms):
                events, end = self.call("answerer", 11.14, ms)
                self.assertIn("answerer: caller sends AA again", events)
                self.assertLess(end, 21)

    def test_an_answerer_waits_no_longer_than_the_caller_can_take(self):
        # its R2 and all that follows cannot be read: a caller that sends no AA of its own
        real, garbled = V32Answerer._scan_words, []

        def scan(answerer):
            if len(garbled) and answerer._t < garbled[0]:
                return
            if not garbled:
                garbled.append(answerer._t + 5 * answerer.fs)
                return
            real(answerer)
        with mock.patch.object(V32Answerer, "_scan_words", scan):
            events, end = self.call()
        self.assertIn("answerer: caller's R2 did not come: restarting with AC", events)
        self.assertIn("caller: answerer restarted with AC instead of training", events)
        self.assertLess(end, 21)

    def test_a_caller_does_not_wait_for_ever(self):
        # an answerer that lost our training and does nothing about it, until it hears AA
        with mock.patch.object(V32Answerer, "_watch_caller", lambda self: None), \
                mock.patch.object(V32Answerer, "_scan_words", lambda self: None):
            caller, answerer, *_ = v32_loop.run(rate=None, delay_ms=30, use_v8=False, seconds=20, ans_trn=1280)
        self.assertIn("answerer did not come back after our training", " ".join(e for _, e in caller.events))
        self.assertEqual(caller.state, "aa")

    def test_nothing_of_this_happens_without_a_loss(self):
        for delay in (30, 600):
            events, _ = self.call(delay=delay)
            for word in ("again", "gap", "restarting"):
                self.assertNotIn(word, events)


class TrainingWindowTests(unittest.TestCase):
    def test_a_training_from_the_start_of_the_buffer_keeps_its_taps(self):
        # found at the very edge, its first windows reach back before the buffer: they were empty, and so were the taps
        from v32_rx import expected_trn
        from v32_caller import GPA
        modem = V32Modem(use_v8=False, echo=False)
        modem.u = [v for symbol in expected_trn(1400, GPA) for v in (symbol, symbol)]
        modem.upos = [i * modem.bb.step for i in range(len(modem.u))]
        modem._rx_mode = "train1"
        modem._train_known(GPA, 1300, next_mode="dd1")
        self.assertEqual(len(modem.eq.w), 32)
        self.assertTrue(modem._learned(), modem._trained_floor)


if __name__ == "__main__":
    unittest.main()
