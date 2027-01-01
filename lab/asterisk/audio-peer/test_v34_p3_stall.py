"""The answerer gives up on an unanswered phase-3 J and retrains instead of waiting out the call."""
import unittest

from v34_ans import FS, V34Answerer


def stalled(rx_seconds, rtd=0):
    a = V34Answerer.__new__(V34Answerer)
    a.events = []
    a._ev = lambda msg: a.events.append(msg)
    a.ans_baud, a.p3_start, a._p3, a.rtd_samples = 3429, 0, None, rtd
    a.rx_t = int(rx_seconds * FS)
    a.failed_reason, a.b1_failed, a.info1c = None, False, None
    return a


class Phase3StallTests(unittest.TestCase):
    def test_no_caller_s_past_our_signals_and_two_round_trips_retrains(self):
        ours = (128 + 16 + 288 + 3000) / 3429
        a = stalled(ours + V34Answerer.P3_STALL_S - 0.1)
        self.assertFalse(a._p3_stall_due())
        self.assertFalse(a.b1_failed)
        a.rx_t = int((ours + V34Answerer.P3_STALL_S + 0.1) * FS)
        self.assertTrue(a._p3_stall_due())
        self.assertTrue(a.b1_failed)                       # the wrapper's retrain path
        self.assertIn("our J unanswered", a.failed_reason)
        self.assertFalse(a._p3_stall_due())                # once

    def test_the_bound_grows_with_the_measured_round_trip(self):
        ours = (128 + 16 + 288 + 3000) / 3429
        a = stalled(ours + V34Answerer.P3_STALL_S + 0.5, rtd=int(0.4 * FS))
        self.assertFalse(a._p3_stall_due())               # two 400 ms round trips still to come

    def test_a_caller_s_seen_ends_the_watch(self):
        a = stalled(30)
        a._p3 = {"flip": 1, "R": None}
        self.assertFalse(a._p3_stall_due())


class OwnEchoTests(unittest.TestCase):
    """Our S and S-bar come back as an echo one round trip after we sent them. The caller sends its own only once it
    has heard our J (V.34 11.3.1.1.3), which is about a second later."""

    def hears(self, rtd, caller=True):
        import numpy as np
        import v34_tx
        baud, fc = 24000 / 7, 1959.1836734693877
        front = np.concatenate([v34_tx.s_signal(128), v34_tx.s_signal(16, True), v34_tx.pp_signal() * 2 ** .5,
                                v34_tx.trn_symbols(3000, 'answer')[0]])
        ours = v34_tx.qam_modulate(front, baud, fc, 1.0).real
        x = np.random.default_rng(1).normal(0, 3, int(4 * FS))
        x[rtd:rtd + len(ours)] += 40 * ours[:len(x) - rtd]                    # what the canceller left of it
        s_at = int(3432 / baud * FS) + rtd + int(.03 * FS)                    # 30 ms to find our J
        if caller:
            theirs = v34_tx.qam_modulate(front[:432], baud, fc, 1.0).real
            x[s_at:s_at + len(theirs)] += 2000 * theirs
        a = stalled(0, rtd=rtd)
        a.call_fc, a.call_baud, a.ans_baud, a.probe_result, a._flip_checked = fc, baud, baud, None, 0
        a._play = lambda source: None
        for a.rx_t in range(160, s_at + int(.4 * FS), 160):
            a._rx = x[:a.rx_t]
            a._p3_poll()
            if a._p3 is not None:
                return (a._p3['flip'] - s_at) / FS
        return None

    def test_our_own_s_is_not_taken_for_the_callers(self):
        for rtd in (1000, 3000, 3600, 5000, 8000):
            with self.subTest(rtd=rtd):
                self.assertIsNone(self.hears(rtd, caller=False))
                self.assertAlmostEqual(self.hears(rtd), 128 * 7 / 24000, delta=.005)

    def test_a_round_trip_that_got_shorter_does_not_hide_the_callers(self):
        hears = V34Answerer._p3_poll
        def poll(a):
            a.rtd_samples = 5000 + int(.2 * FS)                               # as measured, 0.2 s ago
            hears(a)
        from unittest.mock import patch
        with patch.object(V34Answerer, '_p3_poll', poll):
            self.assertAlmostEqual(self.hears(5000), 128 * 7 / 24000, delta=.005)


class MakersSignalTests(unittest.TestCase):
    """A caller may send a signal of its own (MD) between two S / S-bar, as long as its INFO1c says (11.3.1.2.4)."""

    def hears(self, md_units):
        import numpy as np
        import v34_tx
        baud, fc = 24000 / 7, 1959.1836734693877
        flip = np.concatenate([v34_tx.s_signal(128), v34_tx.s_signal(16, True)])
        md = np.random.default_rng(3).choice([1, -1, 1j, -1j], int(md_units * .035 * baud)) * 2 ** .5
        md[400:544] = flip[:len(md[400:544])]                                                     # its content is the maker's own
        theirs = v34_tx.qam_modulate(np.concatenate([flip, md, flip, v34_tx.pp_signal() * 2 ** .5]), baud, fc, 1.0).real
        s_at = int(3432 / baud * FS) + 800
        x = np.random.default_rng(1).normal(0, 3, s_at + len(theirs) + 1600)
        x[s_at:s_at + len(theirs)] += 2000 * theirs
        a = stalled(0, rtd=0)
        a.call_fc, a.call_baud, a.ans_baud, a.probe_result, a._flip_checked = fc, baud, baud, None, 0
        a.info1c = dict(md_len=md_units)
        silent = []
        a._play = lambda source: silent.append(a.rx_t)
        for a.rx_t in range(160, len(x), 160):
            a._rx = x[:a.rx_t]
            a._p3_poll()
            if a._p3 is not None:
                return (a._p3['flip'] - s_at) / FS, (silent[0] - s_at) / FS
        return None

    def test_the_s_after_it_is_the_one_that_counts(self):
        first = 128 * 7 / 24000
        for units in (13, 20):
            with self.subTest(units=units):
                flip, silent = self.hears(units)
                self.assertLess(silent, first + .1)                            # the first ends our J
                self.assertAlmostEqual(flip, first + 144 * 7 / 24000 + units * .035, delta=.005)

    def test_without_one_the_first_counts(self):
        self.assertAlmostEqual(self.hears(0)[0], 128 * 7 / 24000, delta=.005)

    def test_the_stall_limit_waits_for_its_end(self):
        a = stalled(8)
        a._p3_md_end = a.p3_start + int(6 * FS)
        self.assertFalse(a._p3_stall_due())
        a.rx_t = a._p3_md_end + int((V34Answerer.P3_STALL_S + .1) * FS)
        self.assertTrue(a._p3_stall_due())


class _Rcv:
    def __init__(self, n, end, j=None):
        self.idx, self._end_est, self.j = [0] * n, end, j


class CallerJSearchStallTests(unittest.TestCase):
    """Our receiver lost the caller inside its TRN: the mismatch read as the TRN end and J never decoded."""

    def test_no_j_long_past_the_estimated_trn_end_retrains(self):
        a = stalled(30)
        a._p3 = {"flip": 1, "R": object(), "rcv": _Rcv(905 + V34Answerer.P3_J_SEARCH_SYMBOLS, 905)}
        self.assertFalse(a._p3_stall_due())
        a._p3["rcv"].idx.append(0)
        self.assertTrue(a._p3_stall_due())
        self.assertTrue(a.b1_failed)
        self.assertIn("no J decoded", a.failed_reason)
        self.assertFalse(a._p3_stall_due())                # once

    def test_no_end_estimate_or_a_decoded_j_is_not_a_stall(self):
        a = stalled(30)
        a._p3 = {"flip": 1, "R": object(), "rcv": _Rcv(20000, None)}
        self.assertFalse(a._p3_stall_due())                # still in TRN (a long one is legal)
        a._p3["rcv"] = _Rcv(20000, 905, j=(910, 32, "J_16PT", 905))
        self.assertFalse(a._p3_stall_due())

    def test_before_the_caller_s_is_read_there_is_no_receiver_yet(self):
        a = stalled(1)
        a._p3 = {"flip": 1, "R": None}
        self.assertFalse(a._p3_stall_due())


class Phase4TrnLimitRetrainTests(unittest.TestCase):
    def test_burn_in_past_the_trn_limit_takes_the_retrain_path(self):
        import types
        a = V34Answerer.__new__(V34Answerer)
        a.events = []
        a._ev = lambda msg: a.events.append(msg)
        a._p4_mp_ready, a._p4_trn_symbol_limit, a._p4_trn_symbols_queued = False, 1500, 1500
        a.failed_reason, a.b1_failed = None, False
        q = types.SimpleNamespace(fill=a._fill_phase4_trn)
        a._fill_phase4_trn(q)
        self.assertIsNone(q.fill)
        self.assertIn("TRN limit", a.failed_reason)
        self.assertTrue(a.b1_failed)                       # retrain (11.5), not the end of the call


if __name__ == "__main__":
    unittest.main()
