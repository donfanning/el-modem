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
