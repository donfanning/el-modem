"""Audio lost while V.34 trains: what was made up for it must not teach the equalizer, end the TRN or rate the line."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import v34_rx
import v34_tx as tx
from v34_ans import V34Answerer
from v34_answer_modem import V34AnswerModem
from v34_call import V34Caller, acquire_phase4, p4_no_mp_symbol_limit
from test_v34_phase4_dispersive import channel, through
from v34_modem import V34Modem
from v34_transport import mark_lost, register_concealed_ranges

BAUD, FC = 24000 / 7, 1959.0


def phase3(trn=3000, j=200, seed=1):
    """The answerer's S, S-bar, PP, TRN, J through a short channel, in noise."""
    symbols, scrambler = tx.trn_symbols(trn, 'answer')
    js, _ = tx.j_symbols(tx.J['J_4PT'], j // 8, 'answer', scrambler, tx.trn_last_rotation(symbols, 4))
    z = tx.qam_modulate(np.concatenate([tx.s_signal(128), tx.s_signal(16, True), v34_rx.pp_reference()[:288], symbols, js]),
                        BAUD, FC, 1.0)
    x = np.convolve(np.r_[np.zeros(400), np.real(z), np.zeros(400)], [.1, 1., -.2, .05])[:len(z) + 800]
    x *= 2000 / np.sqrt(np.mean(x ** 2))
    return x + np.random.default_rng(seed).normal(0, 10, len(x))


def repeat_last(x, start, count):
    """As the DCE fills a short gap: the last packet again."""
    x = x.copy()
    x[start:start + count] = np.resize(x[start - 160:start], count)
    return x


class TrainingGapTests(unittest.TestCase):
    OFFSET = 5000                                              # the buffer starts here in the received audio

    def front(self, x, lost=()):
        R = v34_rx.Phase3Rx(BAUD, FC, 'answer')
        mark_lost(R, self.OFFSET, list(lost))
        self.assertIsNotNone(R.acquire(x, search=3000))
        R._z = R.update_baseband(x)
        return R

    def test_a_gap_in_pp_or_trn_leaves_the_fit_as_good_as_without_it(self):
        x = phase3()
        clean = self.front(x).train_trn_widening(12)[0]
        for start in (900, 1500, 2200):
            with self.subTest(start=start):
                broken = repeat_last(x, start, 320)
                if start > 900:                                   # a gap in PP alone leaves TRN to fit
                    self.assertGreater(self.front(broken).train_trn_widening(12)[0], .05)
                mse, role, _ = self.front(broken, [(self.OFFSET + start, 320)]).train_trn_widening(12)
                self.assertEqual(role, 'answer')
                self.assertLess(mse, 2 * clean)

    def test_a_gap_elsewhere_or_one_that_leaves_too_little_changes_nothing(self):
        x = phase3()
        want = self.front(x)
        want.train_trn_widening(12)
        for lost in ((0, 160), (self.OFFSET + 7000, 160), (self.OFFSET, 4000)):
            R = self.front(x)
            mark_lost(R, self.OFFSET, [lost])
            R.train_trn_widening(12)
            np.testing.assert_array_equal(R.taps, want.taps)

    def test_a_short_gap_in_trn_is_not_its_end(self):
        x = repeat_last(phase3(), 5200, 480)
        lost = [(self.OFFSET + 5200, 480)]
        with patch.dict(os.environ, {'V34_GAP_FEEDBACK': 'hold'}):
            R = self.front(x, lost)
            rcv = v34_rx.Phase3Receiver(R, role=R.train_trn_widening(12)[1])
            register_concealed_ranges(None, lost, rcv.eq)
            rcv.feed()
        self.assertIsNotNone(rcv.j)
        self.assertEqual(rcv.j[2], 'J_4PT')
        self.assertLessEqual(abs(rcv.j[3] - 3000), 2)
        self.assertEqual(rcv._false_ends, 0)
        self.assertIn(v34_rx.TRN_ERASED, rcv.mismatch)

    def test_a_gap_does_not_hide_the_signal_being_searched_for(self):
        x = phase3()
        R = v34_rx.Phase3Rx(BAUD, FC, 'answer')
        whole = R.acquire(x, search=3000)
        broken = repeat_last(x, whole['lag'] + 150, 400)       # 40 % of it: S, S-bar and a third of PP
        R = v34_rx.Phase3Rx(BAUD, FC, 'answer')
        plain = R.acquire(broken, search=3000, min_metric=.9)
        self.assertIsNone(plain)
        R = v34_rx.Phase3Rx(BAUD, FC, 'answer')
        mark_lost(R, self.OFFSET, [(self.OFFSET + whole['lag'] + 150, 400)])
        got = R.acquire(broken, search=3000, min_metric=.9)
        self.assertIsNotNone(got)
        self.assertLessEqual(abs(got['lag'] - whole['lag']), 1)

    def test_s_without_pp_is_not_taken_for_s_pp(self):
        x = np.r_[np.zeros(400), tx.qam_modulate(np.r_[tx.s_signal(128), tx.s_signal(16, True)], BAUD, FC, 1.0).real * 2000,
                  np.zeros(3000)]
        x += np.random.default_rng(42).normal(0, 10, len(x))
        for count in (160, 320):
            with self.subTest(count=count):
                a = V34Answerer(data_rate=33600)
                a._p3, a.call_fc, a.call_baud, a.probe_result = dict(flip=700, R=None), FC, BAUD, None
                a._rx, a.rx_t, a._concealed = repeat_last(x, 800, count), len(x), [(800, count)]
                a._p3_poll()
                self.assertIsNone(a._p3['R'])
                self.assertIn('S/PP not found', a.failed_reason)

    def test_phase_4_is_found_through_a_gap_at_its_start_and_nothing_else_is(self):
        for baud, fc in ((2400, 1800), (BAUD, 1959.1836734693877)):
            for c in (4, 16):
                trn = tx.trn_symbols(800, 'answer', constellation=c)[0]
                for name, tail in (('trn', trn), ('silence', trn[:0]), ('other', tx.trn_symbols(800, 'call', constellation=c)[0])):
                    for ch in (None, channel(.001, .35)):
                        x = np.r_[np.zeros(560 - round(128 * 8000 / baud)), tx.qam_modulate(
                            np.r_[tx.s_signal(128), tx.s_signal(16, True), tail], baud, fc, 1500.).real, np.zeros(3000)]
                        x = (through(x, ch) if ch else x)
                        x = x + np.random.default_rng(1).normal(0, 10, len(x))
                        for size in (160, 320):
                            with self.subTest(baud=baud, c=c, tail=name, channel=bool(ch), size=size):
                                R = v34_rx.Phase3Rx(baud, fc, 'answer')
                                mark_lost(R, 0, [(680, size)])
                                got = acquire_phase4(R, repeat_last(x, 680, size), trn, ch)
                                self.assertEqual(got is not None, name == 'trn')

    def test_the_measured_rate_survives_a_retrain_but_not_the_call(self):
        for kind, core, build, role, key in ((V34Modem, 'caller', '_new_caller', 'call', 'max_a2c'),
                                             (V34AnswerModem, 'answerer', '_new_answerer', 'answer', 'max_c2a')):
            with self.subTest(role=role):
                modem = kind(data_rate=33600)
                old = getattr(modem, core)
                old._trn_measured[3200], old.p4_stalled = 12, 'old'
                new = getattr(modem, build)()
                self.assertIsNot(new._trn_measured, old._trn_measured)
                self.assertIsNone(getattr(new, 'p4_stalled', None))
                V34Caller._cap_mp_from_trn(new, SimpleNamespace(), role, 3000)         # nothing known at this rate
                self.assertEqual(new._local_mp[key], 14)
                V34Caller._cap_mp_from_trn(new, SimpleNamespace(), role, 3200)
                self.assertEqual(new._local_mp[key], 12)
                self.assertEqual(getattr(kind(data_rate=33600), core)._trn_measured, {})

    def test_noise_with_a_gap_is_still_not_a_signal(self):
        rng = np.random.default_rng(3)
        for seed in range(6):
            R = v34_rx.Phase3Rx(BAUD, FC, 'answer')
            mark_lost(R, 0, [(700 + 150 * seed, 480)])
            self.assertIsNone(R.acquire(rng.normal(0, 1000, 4000), search=3000))

    def test_the_caller_gives_up_on_an_s_bar_that_went_by(self):
        said = []
        c = SimpleNamespace(rtd_samples=4000, ans_baud=BAUD, _rx_p4_c=16, _ev=said.append, rx_t=0)
        allowed = 800 + 4000 + p4_no_mp_symbol_limit(BAUD, 4000, 16) / BAUD * 8000
        c.rx_t = int(allowed) - 1
        V34Caller._p4_unheard(c, 0)
        self.assertFalse(said)
        c.rx_t = int(allowed) + 2
        V34Caller._p4_unheard(c, 0)
        V34Caller._p4_unheard(c, 0)
        self.assertEqual(len(said), 1)
        self.assertEqual(c.p4_stalled, said[0])

    def test_without_a_measurement_the_offer_is_what_the_line_last_measured(self):
        said = []
        engine = SimpleNamespace(_trn_measured={}, _local_mp=dict(max_a2c=14, max_c2a=14, mask=0x3fff), _ev=said.append)
        short = SimpleNamespace()
        V34Caller._cap_mp_from_trn(engine, short, 'call', BAUD)
        self.assertEqual(engine._local_mp['max_a2c'], 14)      # nothing ever measured: nothing to go by
        engine._trn_measured[BAUD] = 12
        V34Caller._cap_mp_from_trn(engine, short, 'call', BAUD)
        self.assertEqual((engine._local_mp['max_a2c'], engine._local_mp['max_c2a']), (12, 14))
        self.assertIn('28800', said[-1])


if __name__ == '__main__':
    unittest.main()
