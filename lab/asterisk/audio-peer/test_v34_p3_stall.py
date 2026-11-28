"""The answerer gives up on an unanswered phase-3 J and retrains instead of waiting out the call."""
import unittest

from v34_ans import FS, V34Answerer


def stalled(rx_seconds, rtd=0):
    a = V34Answerer.__new__(V34Answerer)
    a.events = []
    a._ev = lambda msg: a.events.append(msg)
    a.ans_baud, a.p3_start, a._p3, a.rtd_samples = 3429, 0, None, rtd
    a.rx_t = int(rx_seconds * FS)
    a.failed_reason, a.b1_failed = None, False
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
