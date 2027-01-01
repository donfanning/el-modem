"""The answering side reads both probes while it waits for INFO1c: INFO1a says the same, and is ready at once."""
import unittest
from unittest import mock

import numpy as np

import v34_ans
import v34_rate_select
from test_v34_echo import scenario
from v34_call import analyze_probe, probing_signal

FS = 8000


def waiting(thl_db=20, l1=True, canceller=True, slope=0.):
    """An answerer that has sent its probe, heard the echo of it and then the caller's probe, and waits for INFO1c."""
    delay = 1200
    tx, rx, *_, l1_tx, step_tx, probe_end, _ = scenario(delay, thl_db)
    far = np.r_[probing_signal(.160, 3000.), probing_signal(.300, 1500.)]
    band = np.fft.rfftfreq(4 * FS, 1 / FS)                          # a line that is worse the higher the tone
    h = np.fft.irfft(10 ** (-slope * band / 3400 / 20) * np.exp(-2j * np.pi * band * 60 / FS))[:400]
    far = np.convolve(far, h)[:len(far)] + np.random.default_rng(2).normal(0, 3, len(far))
    start = probe_end + delay + 200
    rx = np.r_[rx[:start], far, np.zeros(1600)]
    tx = np.r_[tx[:probe_end], np.zeros(len(rx) - probe_end)]
    ans = v34_ans.V34Answerer(data_rate=33600)
    if not canceller:
        ans._ec = None
    for k in range(0, len(rx), 160):
        if canceller:
            ans._ec.push_tx(tx[k:k + 160])
            ans._ec.process(rx[k:k + 160], k)
    ans._rx, ans.rx_t, ans.t = rx, len(rx), len(rx)
    ans._l_t0 = ans._l_rx0 = l1_tx
    ans._l2_end_t, ans.rtd_samples = probe_end, delay - 40
    ans.info0c = {}
    if l1:
        ans.l1_start = start
        ans.probe_result = analyze_probe(rx[start + 1280 + 240:start + 1280 + 2400])
    ans._try_info1c = lambda now=False: None                         # until the test says it has come
    ans._goto_wait_info1c()
    return ans


def said(ans):
    return [text for _, text in ans.events]


class ProbesAhead(unittest.TestCase):
    BLOCKS = [dict(hi_carrier=1, preemph=0, max_rate=n) for n in (9, 10, 11, 12, 13, 14)]

    def answer(self, ans):
        ans.info1c = dict(blocks=self.BLOCKS)
        with mock.patch.object(v34_ans.vi, 'build_info1a', wraps=v34_ans.vi.build_info1a) as info:
            ans._send_info1a()
        return info.call_args

    def test_the_same_info1a_as_in_one_go(self):
        for case in (dict(), dict(thl_db=26, slope=25.), dict(thl_db=90), dict(l1=False), dict(canceller=False), dict(slope=40.)):
            with self.subTest(**case):
                ahead, at_once = waiting(**case), waiting(**case)
                for packets in range(1, 400):
                    ahead.rx(np.zeros(160))
                    if ahead._probe_work.done:
                        break
                self.assertLess(packets, 399)
                self.assertFalse([t for t in said(ahead) if 'canceller' in t])          # nothing has changed yet
                if ahead._ec is not None:
                    self.assertFalse(ahead._ec.enabled)
                with mock.patch.object(v34_rate_select, 'project_steps', side_effect=AssertionError('again')):
                    sent = self.answer(ahead)
                self.assertEqual(sent, self.answer(at_once))
                self.assertEqual(said(ahead), said(at_once))
                self.assertEqual((ahead.call_fc, ahead.ans_rate, ahead._local_mp), (at_once.call_fc, at_once.ans_rate, at_once._local_mp))
                if ahead._ec is not None:
                    self.assertEqual((ahead._ec.enabled, ahead._ec.d0), (at_once._ec.enabled, at_once._ec.d0))
                    np.testing.assert_array_equal(ahead._ec.w, at_once._ec.w)

    def test_an_info1c_that_comes_early_gets_the_rest_at_once(self):
        ahead, at_once = waiting(), waiting()
        ahead.rx(np.zeros(160))
        self.assertIsNotNone(ahead._probe_work)
        ahead._probe_work.done or ahead._probe_work.step()
        self.assertEqual(self.answer(ahead), self.answer(at_once))
        self.assertEqual(said(ahead), said(at_once))
        self.assertIsNone(ahead._probe_work)

    def test_a_ranging_done_again_is_read_again(self):
        ans = waiting()
        ans.rx(np.zeros(160))
        first = ans._probe_work
        ans._goto_wait_info1c()
        self.assertIsNone(ans._probe_work)
        ans.rx(np.zeros(160))
        self.assertIsNot(ans._probe_work, first)

    def test_it_waits_for_all_the_search_looks_at(self):
        ans = waiting()
        with mock.patch.object(type(ans._ec), 'sent_until', 0):
            ans.rx(np.zeros(160))
        self.assertIsNone(ans._probe_work)
        ans._l2_end_t = None                                            # the end of our probe is not known: as before
        ans.rx(np.zeros(160))
        self.assertIsNone(ans._probe_work)


if __name__ == '__main__':
    unittest.main()
