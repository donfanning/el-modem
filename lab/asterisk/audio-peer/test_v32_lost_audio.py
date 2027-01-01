"""V.32 start-up when 100 or 240 ms of audio are lost around one of its tone reversals, or at its first training."""
import re
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import v32_native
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

    def test_a_lost_e_is_sent_again_or_starts_over(self):
        # a single word, 7 ms: one lost packet at that moment left both ends waiting for the rest of the call
        for ms in (20, 240):
            with self.subTest(ms=ms):
                events, end = self.call("answerer", 11.14, ms)
                self.assertIn("caller: the answerer still sends R3: our E was lost, sending R2 and E again", events)
                self.assertLess(end, 15)
                with mock.patch.object(V32Modem, "_still_r3", lambda self: False):      # an answerer that sends no more R3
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

    def test_a_lost_second_training_leaves_the_first_ones_equaliser(self):
        # at the caller, all of it or all but its beginning: it connected and decoded garbage, or trained twice more
        for at in (10.0, 10.25, 10.43, 10.52):
            with self.subTest(at=at):
                events, end = self.call("caller", at, 700, echo_db=-20, caller_echo_ms=20)
                self.assertIn("reading R3 from the rate word", events)
                self.assertNotIn("retrain", events)
                self.assertLess(end, 13)

    def test_r3_is_read_from_its_newest_part_after_a_long_gap(self):
        # 2 s: where reading was to begin had left the buffer, and all that had come since was read in one block
        read, real = [], V32Modem._begin_reread

        def begin(caller):
            real(caller)
            if caller._rx_mode == "dd":
                m = 2 * caller._k + caller._ph
                read.append((m - caller.ubase, (caller._have_m() - m) / 2))
        with mock.patch.object(V32Modem, "_begin_reread", begin):
            for at, ms in ((10.40, 1900), (10.43, 700)):
                events, _ = self.call("caller", at, ms)
                self.assertNotIn("retrain", events)
            for second in (11.21, 11.22, 11.23):        # some of it came, then a second of nothing
                caller, *_ = v32_loop.run(rate=None, delay_ms=30, use_v8=False, seconds=20, ans_trn=1280,
                                          drops_to_caller=((10.43, 700), (second, 1000)))
                self.assertNotIn("retrain", " ".join(e for _, e in caller.events))
        self.assertEqual(len(read), 5)
        for start, waiting in read:
            self.assertGreaterEqual(start, 0)
            self.assertLess(waiting, 400)

    def test_after_a_lost_first_training_the_second_ones_equaliser_stays(self):
        # there is nothing to go back to; and what lost audio did to it is no reason for a lower rate
        with mock.patch.object(V32Modem, "_reread", side_effect=AssertionError):
            c, a, got_c, got_a, _ = v32_loop.run(rate=None, delay_ms=200, use_v8=False, seconds=40, ans_trn=1280,
                                                 drops_to_caller=((7.28, 700), (15.2, 200)))
        events = " | ".join(e for _, e in c.events)
        self.assertIn("nothing learned from it", events)
        self.assertRegex(events, r"symbols of the training did not arrive: training again")
        self.assertEqual((c.bit_rate, events.count("retrain: "), b"hello" in got_c, b"hello" in got_a), (14400, 1, True, True), events)

    def test_our_echo_is_looked_for_again_while_the_caller_is_silent(self):
        # most of it was lost: no canceller for the rest of the call
        for at in (7.37, 7.55):
            with self.subTest(at=at):
                events, _ = self.call("answerer", at, 700, delay=200, echo_db=-20, caller_echo_ms=20)
                self.assertRegex(events, r"answerer: echo: none detected.*answerer: echo: delay 400 ms")
                self.assertNotIn("retrain", events)

    def test_a_gap_in_our_second_training_does_not_move_the_echo(self):
        events, _ = self.call("answerer", 12.40, 240, delay=200, echo_db=-20, caller_echo_ms=20)
        self.assertNotIn("echo: moved", events)
        self.assertNotIn("retrain", events)

    def test_nothing_of_this_happens_without_a_loss(self):
        for delay in (30, 600):
            events, _ = self.call(delay=delay)
            for word in ("again", "gap", "restarting"):
                self.assertNotIn(word, events)


class DelayAndSenderTests(unittest.TestCase):
    """Stellar Darkness, 2026-12-27: our packets left up to 83 ms late, the path grew by 100 ms, and 14400 was garbage."""

    def test_our_sender_does_not_wait_for_a_training_to_be_learned(self):
        """Neither under the V.8 chain, which every automode call goes through, nor while the DTE writes."""
        from autochain import V8Chain
        from v32_rx import expected_trn
        from v32_caller import GPA
        for chained in (False, True):
            with self.subTest(chained=chained):
                modem = V32Modem(use_v8=False, echo=False)
                line = modem
                if chained:
                    line = V8Chain(True)
                    line._choose("v32")
                    line.engine = modem
                modem.u = [v for symbol in expected_trn(1400, GPA) for v in (symbol, symbol)]
                modem.upos = [i * modem.bb.step for i in range(len(modem.u))]
                modem._rx_mode = "train1"
                adapt, began, waits, done = modem.eq.adapt, threading.Event(), [], threading.Event()

                def slow(*args):                                # a computer that takes 0.6 s for this training
                    began.set()
                    time.sleep(0.0005)
                    adapt(*args)

                def slow_run(*args, train=v32_native.train):    # the same where the training is compiled
                    began.set()
                    count = train(*args)
                    time.sleep(0.0005 * count)
                    return count
                modem.eq.adapt = slow
                modem._feed_pcm = lambda pcm: modem._train_known(GPA, 1300, next_mode="dd1") or b""

                def send():
                    began.wait(5)
                    while not done.is_set():
                        before = time.perf_counter()
                        line.tx_samples(160)
                        waits.append(time.perf_counter() - before)
                        time.sleep(0.02)

                def write():
                    began.wait(5)
                    line.feed_bytes(b"x")
                threads = [threading.Thread(target=f) for f in (send, write)]
                for thread in threads:
                    thread.start()
                try:
                    before = time.perf_counter()
                    with mock.patch.object(v32_native, "train", slow_run):
                        line.feed_pcm(b"\0" * 320)
                    took = time.perf_counter() - before
                finally:
                    done.set()
                    for thread in threads:
                        thread.join()
                self.assertGreater(len(waits), 5)
                self.assertLess(sorted(waits)[len(waits) // 2], took / 10)
                self.assertLess(max(waits), took / 3)
                self.assertTrue(modem._learned(), modem._trained_floor)

    def test_an_echo_later_than_the_round_trip_is_found(self):
        # the path grows by 150 ms after the round trip was measured, before our training
        for delay in (200, 345):
            with self.subTest(delay=delay):
                caller, answerer, got_c, got_a, _ = v32_loop.run(
                    rate=None, delay_ms=delay, use_v8=False, seconds=40, ans_trn=1280, echo_db=-20,
                    echo_jump=(5.5 + 4 * delay / 1000, 150))
                events = " | ".join(e for _, e in caller.events)
                found = re.findall(r"echo:.*delay (\d+) ms", events)
                self.assertTrue(found, events)
                self.assertAlmostEqual(int(found[-1]), 2 * delay + 150, delta=6)
                self.assertNotIn("retrain", events)
                self.assertEqual((caller.bit_rate, b"hello" in got_c, b"hello" in got_a), (14400, True, True), events)

    def test_ac_that_goes_on_is_answered(self):
        # no break in it: the answerer did not get our CC, and we waited for its training for 9 s
        import math
        import struct
        for extra in (0, 8000):
            modem = V32Modem(use_v8=False)
            modem.state, modem._rx_mode, modem._s_extra = "train1", "locate1", extra
            modem._t = 40000
            modem._cc_rx_at, modem._rev2_at, modem._quiet_at = 34000, 39900, 40000       # a round trip of 0.73 s
            ends = modem._held_ac_end()
            for block in range(300):
                at = modem._t
                modem.feed_pcm(struct.pack("<160h", *(round(4000 * (math.cos(2 * math.pi * 600 * n / 8000)
                                                                    + math.cos(2 * math.pi * 3000 * n / 8000)))
                                                      for n in range(at, at + 160))))
                if modem.state == "aa":
                    break
            self.assertEqual(modem.state, "aa")
            self.assertGreater(modem._t, ends + (ends - 40000) + extra)          # not while it may still hold it
            self.assertLess(modem._t, ends + (ends - 40000) + extra + 5 * 160)


class LostETests(unittest.TestCase):
    """Stellar Darkness, 2026-12-28: it heard no E of ours in two of five trainings and sent R3 until we retrained."""

    TEXTS = b"answerer says hello\r\n", b"caller says hello\r\n"       # that and nothing else

    def call(self, delay, lost, **line):
        """A call to an answerer that cannot read our first ``lost`` Es."""
        from unittest import mock
        from v32_caller import V32CallerTx
        request, again, left = V32CallerTx.request_e, V32CallerTx.repeat_rate_signal, [lost]

        def garble(tx):
            if tx.role == "caller" and left[0]:
                left[0] -= 1
                tx._e_word = 0xF111

        def request_e(tx, rate=None):
            request(tx, rate)
            tx.whole_e = tx._e_word
            garble(tx)

        def repeat(tx):
            tx._e_word = tx.whole_e
            garble(tx)
            again(tx)
        with mock.patch.object(V32CallerTx, "request_e", request_e), \
                mock.patch.object(V32CallerTx, "repeat_rate_signal", repeat):
            caller, answerer, got_c, got_a, _ = v32_loop.run(rate=None, delay_ms=delay, use_v8=False, seconds=40, **line)
        return caller, " | ".join(e for _, e in caller.events), (got_c, got_a) == self.TEXTS

    def test_e_is_sent_again_instead_of_a_retrain(self):
        for delay in (20, 300):
            for echo in (None, -20):
                with self.subTest(delay=delay, echo=echo):
                    caller, events, data = self.call(delay, 1, echo_db=echo)
                    self.assertEqual(events.count("our E was lost"), 1, events)
                    self.assertNotIn("retrain", events)
                    self.assertEqual((caller.bit_rate, data), (14400, True), events)

    def test_an_answerer_that_never_reads_it_gets_a_new_training(self):
        _, events, _ = self.call(20, 99)
        self.assertIn("our E was lost", events)
        self.assertIn("retrain", events)

    def test_an_answerer_that_takes_its_time_with_e_gets_no_rate_words_in_its_data(self):
        # it answered R2 at once and E later: a second E after the time it took for R2 put 13 bytes into its data
        from unittest import mock
        from v32_caller import V32CallerTx
        request, tx_samples = V32CallerTx.request_e, V32CallerTx.tx_samples
        for rate in (4800, 14400):
            for late in (.06, .5, 1.5, 2.56):       # the last: after our wait, which V.32 5.4.2 does not allow it
                due = {}

                def later(tx, rate=None):
                    if tx.role == "caller":
                        return request(tx, rate)
                    due["at"] = tx._n + late * 8000
                    due["rate"] = rate

                def samples(tx, n):
                    if tx.role != "caller" and due and tx._n >= due["at"]:
                        request(tx, due["rate"])
                        due.clear()
                    return tx_samples(tx, n)
                with self.subTest(rate=rate, late=late), mock.patch.object(V32CallerTx, "request_e", later), \
                        mock.patch.object(V32CallerTx, "tx_samples", samples):
                    caller, _, got_c, got_a, _ = v32_loop.run(rate=rate, delay_ms=20, use_v8=False, seconds=40)
                    events = " | ".join(e for _, e in caller.events)
                    if late < 2.5:
                        self.assertNotIn("our E was lost", events)
                        self.assertEqual((got_c, got_a), self.TEXTS, events)
                    else:                               # 30 ms of rate words in its data, and the call goes on
                        self.assertNotIn("retrain", events)
                        self.assertEqual(got_c, self.TEXTS[0])
                        self.assertTrue(got_a.endswith(self.TEXTS[1]), got_a)
                        self.assertLess(len(got_a) - len(self.TEXTS[1]), rate // 2400 * (9 * 8 + 23) / 10)  # nine words, the descrambler

    def test_an_e_in_a_change_of_level_is_one(self):
        # 10 ms of what the caller hears are twice, or a fifth, as strong, wherever they fall around the answerer's E
        real = V32Modem.feed_pcm
        base = v32_loop.run(rate=4800, delay_ms=20, use_v8=False, seconds=16)[0]
        e = next(t for t, w in base.events if w.startswith("E received"))
        for gain in (2, .4, .2):
            for start in (-.02, -.015, -.0125, -.01):
                def feed(modem, pcm):
                    if not isinstance(modem, V32Answerer):
                        v = list(struct.unpack(f"<{len(pcm) // 2}h", pcm))
                        for i in range(len(v)):
                            if (e + start) * 8000 <= modem._t + i < (e + start + .01) * 8000:
                                v[i] = max(-32768, min(32767, int(v[i] * gain)))
                        pcm = struct.pack(f"<{len(v)}h", *v)
                    return real(modem, pcm)
                with self.subTest(gain=gain, start=start), mock.patch.object(V32Modem, "feed_pcm", feed):
                    caller, _, got_c, got_a, _ = v32_loop.run(rate=4800, delay_ms=20, use_v8=False, seconds=30)
                    events = " | ".join(w for _, w in caller.events)
                    self.assertNotIn("retrain", events)
                    self.assertNotIn("our E was lost", events)
                    self.assertEqual((got_c, got_a), self.TEXTS, events)

    def test_an_e_made_of_lost_audio_is_none(self):
        # nine fixed bits after a whole R2 word: here every word that ends in the lost packet reads as R2 and an E, for
        # all who look at that symbol, also when the first of them has ended the hold
        real, made = V32Answerer._word_at_end, []

        def word_at_end(modem, back=0):
            four = modem._four_points
            if four and four["gone"] and back == 0 and abs(sum(four["near"])) < 2:
                made.append(modem._nbits)
            if back in (0, 16) and made and made[-1] == modem._nbits:
                return modem._r2 if back else modem._e_expected
            return real(modem, back)
        with mock.patch.object(V32Answerer, "_word_at_end", word_at_end):
            caller, answerer, got_c, got_a, _ = v32_loop.run(rate=14400, delay_ms=20, use_v8=False, seconds=40,
                                                             drops_to_answerer=((10.8, 20),))
        self.assertTrue(made)
        events = " | ".join(e for _, e in caller.events)
        self.assertNotIn("retrain", events)
        self.assertEqual((got_c, got_a), self.TEXTS, answerer.events)

    def test_a_level_that_changes_while_we_wait_for_e_is_learnt(self):
        # 20 ms of the caller's R2 are lost, and what follows is half as strong: rate words are read, so go on learning
        from unittest import mock
        real, seen = V32Modem.tx_samples, {}
        from v32_answer import V32Answerer

        def quieter(modem, n):
            out = real(modem, n)
            if isinstance(modem, V32Answerer):
                seen["waits"] = seen.get("waits", 0) + (modem._phase == "e")
                return out
            if seen.get("waits", 0) < 10:
                return out
            seen["lost"] = seen.get("lost", 0) + 1
            return [0] * n if seen["lost"] == 1 else [int(v / 2) for v in out]
        with mock.patch.object(V32Modem, "tx_samples", quieter):
            caller, answerer, got_c, got_a, _ = v32_loop.run(rate=14400, delay_ms=20, use_v8=False, seconds=40)
        self.assertGreater(seen.get("lost", 0), 1)
        self.assertEqual((got_c, got_a), self.TEXTS, answerer.events)

    def test_an_e_that_arrives_is_not_repeated(self):
        for delay in (20, 600):
            _, events, data = self.call(delay, 0)
            self.assertNotIn("our E was lost", events)
            self.assertTrue(data)


class TransmitLevelTests(unittest.TestCase):
    def test_tones_and_data_are_sent_at_the_nominal_level(self):       # V.2: -13 dBm0 at most
        import numpy as np
        from v32_answer import V32Answerer
        for modem in (V32Modem(use_v8=False), V32Answerer(use_v8=False)):
            tx = modem.tx
            tx.start_training()
            tx.request_e(14400)
            levels = [np.std(tx.tx_samples(8000)) for _ in range(6)][1:]
            for level in levels + [modem._tone_amp / 2 ** .5]:
                dbm0 = 20 * np.log10(level * 2 ** .5 / 32768) + 3.14            # G.711: a full-scale sine is +3.14
                self.assertAlmostEqual(dbm0, -13.5, delta=0.3)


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
