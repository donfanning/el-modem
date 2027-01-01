"""Retrain response when no INFO1a follows INFO1c and the answerer still sends tone A (V.34 11.2.2.1.6, 11.5.1.2)."""
import os
import unittest
from unittest.mock import patch
import numpy as np

import v34_ans
import v34_call

FS = 8000


def loop(seconds=14.0, delay_ms=25.0, blank_to_answerer=None, rate=4800, to_caller=None):
    """Caller <-> answerer; `blank_to_answerer(call, chunk)` -> chunk lets a test drop what the answerer hears."""
    call = v34_call.V34Caller(symbol_rates=[2400], data_rate=rate)
    ans = v34_ans.V34Answerer(symbol_rates=[2400], data_rate=rate)
    d = int(delay_ms * 8)
    to_ans, to_call = [np.zeros(d)], [np.zeros(d)]
    reached = None
    for tick in range(int(seconds * 50)):
        to_ans.append(call.tx(160)); to_call.append(ans.tx(160))
        xa = np.concatenate(to_ans)[:160]; xc = np.concatenate(to_call)[:160]
        to_ans = [np.concatenate(to_ans)[160:]]; to_call = [np.concatenate(to_call)[160:]]
        if blank_to_answerer:
            xa = blank_to_answerer(call, xa)
        for x in to_caller(call, xc) if to_caller else [xc]:
            call.rx(x)
        ans.rx(xa)
        if reached is None and call.stage == 'data' and ans.stage == 'data':
            reached = tick * 0.02
    return call, ans, reached


def lose_info1c(seconds=0.5):
    """Silence everything the answerer hears from the moment the caller sends INFO1c until ``seconds`` after it ends."""
    state = {}

    def blank(call, chunk):
        if call.stage == 'info1c_sent' and 'until' not in state:
            state['until'] = call.info1c_sent_t + int(seconds * FS)
        if 'until' in state and call.t < state['until']:
            return np.zeros_like(chunk)
        return chunk
    return blank


def marks(seconds, level=2000.0):
    """INFOMARKSa of an answerer (10.1.2.3.6): ones on its DPSK modulator, with the guard tone."""
    return v34_ans.vi.InfoModulator('answer', amplitude=level).modulate([1] * int(seconds * 600))


class InfoMarksTests(unittest.TestCase):
    """A far end can ask for a lost INFO1c with INFOMARKSa (11.2.2.2.4), and wait for it for ever."""

    def test_info1c_is_sent_again_when_the_far_end_asks(self):
        for delay in (25.0, 300.0):
            for asks in (1, 2):
                with self.subTest(one_way_ms=delay, asks=asks):
                    ones, at = marks(40.0), [0]

                    def deaf(call, chunk):                         # the answerer hears no INFO1c before the last one
                        return np.zeros_like(chunk) if call._info1c_signal is not None and call._info1c_asked < asks \
                            and call.stage == 'info1c_sent' else chunk

                    def ask(call, chunk):
                        n = at[0]
                        if call._info1c_signal is None or call._info1c_asked >= asks or call.info1a is not None:
                            return [chunk]
                        at[0] += len(chunk)
                        return [ones[n:n + len(chunk)] if n >= FS * (0.4 + 2 * delay / 1000) else chunk]
                    with patch.object(v34_ans.V34Answerer, '_info1c_overdue', lambda self: False):   # it asks, no retrain
                        call, ans, reached = loop(delay_ms=delay, seconds=24.0, blank_to_answerer=deaf, to_caller=ask)
                    self.assertIsNotNone(reached, call.events[-5:])
                    self.assertEqual(call._info1c_asked, asks)
                    self.assertEqual(call._info1_retries, 0)

    def test_marks_during_phase_3_get_info1c_and_then_a_retrain(self):
        # Magnum asked for 6.5 s on 2026-12-26 and got nothing but our training signal.
        call = v34_call.V34Caller()
        call._info1c_signal = np.ones(1500)
        call._rx = marks(1.0)[:FS]
        call.rx_t = FS
        stages = []
        for _ in range(2):
            call.stage = 'phase3'
            self.assertTrue(call._phase_retrain_due())
            stages.append(call.stage)
        self.assertEqual(stages, ['info1c_sent', 'info0_ack'])

    def test_info0a_after_info1c_starts_again(self):
        # A far end that has just begun a retrain can take our second INFO1c for a lost INFO0c and repeat INFO0a.
        info0a = v34_ans.vi.InfoModulator('answer', amplitude=2000.0).modulate(v34_ans.vi.build_info0(ack=0) * 4)
        for at, expected in ((FS // 2, 'info0_ack'), (-FS, 'info1c_sent')):       # after our INFO1c, or before it
            call = v34_call.V34Caller()
            call.stage, call._info1c_signal = 'info1c_sent', np.ones(1500)
            call.info1c_sent_t, call._info1c_end = 2 * FS, 2 * FS + 1500
            call._rx = np.zeros(4 * FS)
            i = call._info1c_end + at
            call._rx[i:i + len(info0a)] = info0a[:4 * FS - i]
            call.rx_t = call.t = 4 * FS
            call._try_info1a()
            self.assertEqual(call.stage, expected)

    def test_the_tone_that_ends_l2_is_lost_either_way(self):
        for name in ('answerer', 'caller'):
            with self.subTest(lost_by=name):
                left = [int(1.6 * FS)]

                def drop(call, chunk, stage):
                    if left[0] <= 0 or not stage():
                        return chunk
                    left[0] -= len(chunk)
                    return np.zeros_like(chunk)
                ends = []
                init = v34_ans.V34Answerer.__init__

                def keep(self, *a, **k):
                    init(self, *a, **k)
                    ends.append(self)
                with patch.object(v34_ans.V34Answerer, '__init__', keep):
                    call, ans, reached = loop(seconds=26.0, **(
                        dict(blank_to_answerer=lambda c, x: drop(c, x, lambda: ends[0].stage == 'l_tx'))
                        if name == 'answerer' else
                        dict(to_caller=lambda c, x: [drop(c, x, lambda: c.stage == 'toneB2' and c.l_started)])))
                self.assertLess(left[0], FS // 2)
                self.assertIsNotNone(reached, (call.events[-3:], ans.events[-3:]))
                self.assertTrue(any('11.2.2.2.3' in e[1] or '11.2.2.1.5' in e[1] for e in call.events + ans.events))

    def test_only_marks_look_like_marks(self):
        call = v34_call.V34Caller()
        n = np.arange(FS)
        rng = np.random.default_rng(1)
        tone = lambda *fs: sum(1500 * np.cos(2 * np.pi * f / FS * n + f) for f in fs)
        bits = rng.integers(0, 2, 600)
        for name, x, expected in (
                ('marks', marks(1.0), True), ('marks and noise', marks(1.0)[:FS] + rng.normal(0, 300, FS), True),
                ('quiet marks', marks(1.0, 20.0), False), ('tone A and guard', tone(2400, 1800), False),
                ('one line', tone(2100), False), ('line probe', tone(*range(150, 3800, 150)), False),
                ('data', v34_ans.vi.InfoModulator('answer', amplitude=2000.0).modulate(list(bits)), False),
                ('S at 3000 baud', tone(300, 1800, 3300), False), ('noise', rng.normal(0, 1500, FS), False)):
            with self.subTest(name):
                call._rx = np.asarray(x[:FS], dtype=float)
                self.assertEqual(call._marks_on(), expected)


class Info1RetryTests(unittest.TestCase):
    def test_healthy_call_never_retries(self):
        call, ans, reached = loop()
        self.assertIsNotNone(reached)
        self.assertEqual(call._info1_retries, 0)
        self.assertEqual(call._info1c_repeats, 0)

    def test_an_ignored_info1c_is_sent_again(self):
        for delay in (25.0, 300.0):
            with self.subTest(one_way_ms=delay):
                _, _, clean = loop(delay_ms=delay, seconds=22.0)
                call, ans, reached = loop(delay_ms=delay, seconds=22.0, blank_to_answerer=lose_info1c(0.05 + delay / 1000))
                self.assertIsNotNone(reached)
                self.assertEqual((call._info1c_repeats, call._info1_retries), (1, 0))
                self.assertLess(reached - clean, 2 * delay / 1000 + 1.3)

    def test_a_caller_that_can_use_no_symbol_rate_measures_again_and_then_the_call_ends(self):
        publish, build = v34_call.V34Caller._publish_info1c, v34_ans.vi.build_info1a
        for unusable, delay in ((1, 25.0), (1, 300.0), (99, 25.0), (99, 300.0)):
            with self.subTest(unusable_info1cs=unusable, one_way_ms=delay):
                measured, chosen = [], []

                def hit(call, blocks):
                    measured.append(blocks)
                    publish(call, [dict(b, max_rate=0) for b in blocks] if len(measured) <= unusable else blocks)
                with patch.object(v34_call.V34Caller, '_publish_info1c', hit), patch.object(
                        v34_ans.vi, 'build_info1a', lambda **kw: (chosen.append(kw), build(**kw))[1]):
                    call, ans, reached = loop(delay_ms=delay, seconds=26.0)
                self.assertGreaterEqual(len(measured), 2)
                if unusable == 1:
                    self.assertIsNotNone(reached, ans.events[-4:])
                    self.assertEqual(len(chosen), 1)
                else:
                    self.assertEqual((ans.stage, ans.failure_kind, chosen), ('failed', 'unsupported-symbol-rate', []))

    def test_a_packet_sent_meanwhile_can_make_the_repeat_too_late(self):
        call = v34_call.V34Caller()
        call.stage, call._info1c_signal, call._toneb2_t0 = 'info1c_sent', np.zeros(1500), 6000
        call.rtd_samples, call.info1c_sent_t = 5600, 21000
        call.rx_t = call.t = 6000 + 2 * FS + 2 * 5600 - 1500 - 40
        call._tone_a_unturned = lambda seconds: bool(call.tx(160).size)        # the sender, after the first check
        self.assertFalse(call._send_info1c_again())
        self.assertEqual((call._info1c_repeats, call.info1c_sent_t), (0, 21000))

    def test_a_tone_steadier_than_any_info1a_is_tone_a(self):
        """Lost packets put the decision off only until the tone has been back for that long."""
        need = v34_call.V34Caller.INFO1A_UNTURNED / 600
        n = np.arange(int(0.2 * FS))
        tone = 3000 * np.cos(2 * np.pi * 2400 / FS * n)

        def steady(*parts):
            call = v34_call.V34Caller()
            x, seen = np.concatenate(parts), []
            for i in range(0, len(x) - 39, 40):
                call.rx(x[i:i + 40])
                seen.append(call._tone_a_unturned(need))
            return seen
        self.assertTrue(steady(tone, tone)[-1])
        self.assertFalse(steady(tone, tone, np.zeros(320))[-1])
        self.assertTrue(steady(tone, np.zeros(320), tone[:int(need * FS) + 80])[-1])
        info = v34_call.vi.InfoModulator('answer', amplitude=3000)
        rng = np.random.default_rng(1)
        fields = dict(power_min=8, power_extra=8, md_len=128, hi_carrier=2, preemph=11, max_rate=15, sym_ans=6, sym_call=6)
        for k in range(24):
            payload = {} if k < 6 else {name: int(rng.integers(0, top)) for name, top in fields.items()}
            signal = info.modulate(v34_call.vi.build_info1a(**payload), tail_bits=0)
            shift = 3 * k
            seen = steady(tone, tone[:shift + 40], signal)
            begun = (len(tone) + shift + 40) // 40
            self.assertFalse(any(seen[begun + 3:begun + len(signal) // 40 - 1]), (k, payload))

    def test_the_answerer_looks_once_more_before_it_gives_up_on_info1c(self):
        """It looks every 200 ms; an INFO1c that came after the last look, in time, went unread."""
        for arrived in (True, False):
            with self.subTest(arrived=arrived):
                ans = v34_ans.V34Answerer()
                ans.stage, ans.info1c, ans.rtd_samples = 'wait_info1c', None, 0
                ans._tone_b_626_rx, ans.rx_t, ans._info_checked = 0, 2 * FS + 100, 2 * FS
                seen = []
                ans._phase2_retrain = lambda: seen.append('retrain')

                def look(now=False):
                    seen.append(('look', now))
                    ans.info1c = {} if arrived else None
                ans._try_info1c = look
                ans._step()
                self.assertEqual(seen, [('look', True)] + ([] if arrived else ['retrain']))

    def test_the_last_look_at_info1c_can_end_the_start_up(self):
        ans = v34_ans.V34Answerer()
        ans.stage, ans.info1c, ans.rtd_samples = 'wait_info1c', None, 0
        ans._tone_b_626_rx, ans.rx_t, ans._info_checked, ans._no_symbol_rate_at = 100, 2 * FS + 200, 2 * FS, 50
        ans._phase2_retrain = lambda: self.fail('trained again after the end')
        ans._try_info1c = lambda now=False: ans._no_symbol_rate([dict(max_rate=0)] * 6)
        ans._step()
        self.assertEqual((ans.stage, ans.failure_kind), ('failed', 'unsupported-symbol-rate'))

    def test_a_slow_answerer_gets_no_repeat(self):
        """Ours looks for INFO1c every 200 ms; tone A goes on until it has."""
        for wait, sent in ((0.10, False), (0.45, False), (0.75, True)):
            with self.subTest(past_the_round_trip=wait):
                call = v34_call.V34Caller()
                call.stage, call._info1c_signal, call._toneb2_t0 = 'info1c_sent', np.zeros(1500), 6000
                call.info1c_sent_t = call._info1c_end = 10000
                call.rtd_samples = 400
                call._tone_a_unturned = lambda seconds: True
                call.rx_t = call.t = 10000 + 400 + int(wait * FS)
                self.assertEqual(call._send_info1c_again(), sent)
                self.assertFalse(call._send_info1c_again())           # and never a third

    def test_a_long_path_repeats_at_the_last_moment_that_can_help(self):
        """As long before it as an answer takes: 70 bits of INFO1a, and the timing wander this call has shown."""
        latest = 6000 + 2 * FS + 2 * 5600 - 1500
        for wander in (0, 480):
            for before, sent in ((960 + wander + 200, False), (-1, False), (900 + wander, True)):
                with self.subTest(wander=wander, before=before):
                    call = v34_call.V34Caller()
                    call.stage, call._info1c_signal, call._toneb2_t0 = 'info1c_sent', np.zeros(1500), 6000
                    call.rtd_samples, call.info1c_sent_t = 5600, 21000
                    call._tone_a_unturned = lambda seconds: True
                    for i in range(6):                       # looks while the answer cannot be here yet
                        call.rx_t = 21000 + 20 * i
                        call.t = call.rx_t + 800 + (wander if i == 3 else 0)
                        self.assertFalse(call._send_info1c_again())
                    call._info1c_looks['rx'] = call.rx_t = latest - before - 800
                    call.t = latest - before
                    self.assertEqual(call._send_info1c_again(), sent)

    def test_the_wander_follows_late_packets(self):
        call = v34_call.V34Caller()
        waits = []
        for lead, step in ((0, 160), (0, 160), (800, 0), (0, 800), (0, 160)):
            call.rx_t += step; call.t = call.rx_t + lead
            waits.append(call._info1c_wander())
        self.assertEqual(waits, [0, 160, 800, 800, 800])

    def test_late_and_lost_packets_do_not_cost_the_repeat(self):
        """Codex on eab11362, 350 ms each way: packets held back after INFO1c and then all at once; two packets lost."""
        for held, lost in ((9, ()), (0, (42400, 42560))):
            with self.subTest(held=held, lost=lost):
                call, ans, reached = loop(delay_ms=350.0, seconds=9.0, blank_to_answerer=lose_info1c(0.4),
                                          to_caller=self.deliver(held, lost))
                self.assertEqual((call._info1c_repeats, call._info1_retries), (1, 0))
                self.assertIsNotNone(call.info1a)

    @staticmethod
    def deliver(held, lost):
        queue, state = [], dict(ticks=0)

        def packets(call, chunk):
            queue.append(np.zeros_like(chunk) if call.stage == 'info1c_sent' and call.t in lost else chunk)
            if call.stage == 'info1c_sent' and call.rx_t >= call.info1c_sent_t + 320 or state['ticks']:
                state['ticks'] += 1
            if 0 < state['ticks'] <= held:
                return []
            out = list(queue)
            queue.clear()
            return out
        return packets

    def test_a_far_end_that_takes_neither_gets_a_retrain(self):
        call, ans, reached = loop(blank_to_answerer=lose_info1c(3.0), seconds=10.0)
        self.assertGreaterEqual(call._info1_retries, 1)

    def test_lost_info1c_makes_the_caller_answer_the_retrain(self):
        call, ans, reached = loop(blank_to_answerer=lose_info1c(3.0), seconds=10.0)
        self.assertGreaterEqual(call._info1_retries, 1)
        self.assertLessEqual(call._info1_retries, call.INFO1_RETRY_MAX)
        self.assertTrue(any('answering the retrain' in e for _, e in call.events))

    def test_switch_disables_it(self):
        with patch.dict(os.environ, {'V34_INFO1_RETRY': '0'}):
            call, ans, reached = loop(blank_to_answerer=lose_info1c(), seconds=10.0)
        self.assertEqual(call._info1_retries, 0)

    def test_no_retry_inside_the_wait_or_without_tone_a(self):
        call = v34_call.V34Caller()
        call.stage = 'info1c_sent'
        call.info1c_sent_t = 10000
        call.rtd_samples = 800
        call._tone_a_on = lambda: True
        call.rx_t = 10000 + int(0.65 * FS)
        self.assertFalse(call._info1_retrain_due())
        call._tone_a_on = lambda: False
        call.rx_t = 10000 + int(1.5 * FS)
        self.assertFalse(call._info1_retrain_due())
        call._tone_a_on = lambda: True
        self.assertTrue(call._info1_retrain_due())
        self.assertEqual(call.stage, 'info0_ack')

    def test_retries_are_bounded(self):
        call = v34_call.V34Caller()
        call.info1c_sent_t = 0
        call._tone_a_on = lambda: True
        call.rx_t = 5 * FS
        n = 0
        for _ in range(10):
            call.stage = 'info1c_sent'
            n += call._info1_retrain_due()
        self.assertEqual(n, call.INFO1_RETRY_MAX)


if __name__ == '__main__':
    unittest.main()
