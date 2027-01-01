"""A V.34 training cycle that repeats the previous one exactly ends the attempt; one that differs does not.

Shapes from live calls: Silver Millennium BBS (2026-12-09) repeated the same INFO1c and stopped at info1c_sent in every
cycle; Particles BBS (2026-12-08) stopped there once, then measured a different projection, reached data mode, failed
B1 once and connected on its third cycle.
"""
import unittest
from types import SimpleNamespace

from v34_cycles import TrainingCycles

PATH = ("info0_ack", "b_reversal_wait", "b_done", "probing", "toneB2", "info1c_preparing", "info1c_sent")
SILVER = [dict(max_rate=r, hi_carrier=c) for r, c in ((11, 1), (12, 1), (0, 0), (0, 0), (0, 0), (0, 1))]
PARTICLES_1 = [dict(max_rate=r, hi_carrier=c) for r, c in ((10, 0), (12, 0), (12, 0), (13, 0), (14, 0), (14, 0))]
PARTICLES_2 = [dict(max_rate=r, hi_carrier=c) for r, c in ((11, 0), (13, 1), (13, 0), (14, 0), (14, 0), (14, 0))]


def run_cycle(tracker, core, blocks, path=PATH, retrains=0, expired=False):
    """Walk ``core`` through one cycle's stages, publishing a fresh INFO1c (as the caller does) at info1c_sent."""
    closed = []
    for stage in path:
        core.stage = stage
        if stage == "info1c_preparing":
            core._info1c_work = SimpleNamespace(expired=expired)
        if stage == "info1c_sent" and blocks is not None:
            core._info1c_blocks = [dict(b) for b in blocks]
        closed.append(tracker.observe(core, retrains))
    return closed


def info1_retry(core):
    core._info1_retries += 1
    core.stage = "silence75"


class TrainingCycleTests(unittest.TestCase):
    def test_the_same_infoc1_stopping_at_the_same_stage_three_times_is_a_repeat(self):
        # Not twice: a far end that lost 0.15 s of the first INFO1c can connect on the third cycle.
        t, core = TrainingCycles(), SimpleNamespace(stage="info0", _info1_retries=0)
        for _ in range(2):
            run_cycle(t, core, SILVER)
            info1_retry(core)
        run_cycle(t, core, SILVER)
        self.assertEqual(len(t.cycles), 2)
        self.assertIsNone(t.repeated())
        info1_retry(core)
        self.assertTrue(t.observe(core))
        same = t.repeated()
        self.assertIsNotNone(same)
        self.assertEqual(same["stage"], "info1c_sent")

    def test_a_different_projection_is_not_a_repeat(self):
        # Particles: cycle 1 stopped like Silver Millennium, cycle 2 measured a different projection.
        t, core = TrainingCycles(), SimpleNamespace(stage="info0", _info1_retries=0)
        run_cycle(t, core, PARTICLES_1)
        info1_retry(core)
        run_cycle(t, core, PARTICLES_2)
        info1_retry(core)
        t.observe(core)
        self.assertEqual(len(t.cycles), 2)
        self.assertIsNone(t.repeated())

    def test_deadline_truncated_projections_compare_by_outcome_not_numbers(self):
        # Replay of the Silver Millennium capture on a slower host: every cycle hit the preparation deadline at a
        # different point, so each truncated INFO1c had different numbers, and the far end retrained every time.
        truncated = [[(11, 1), (12, 1), (0, 0), (0, 0), (0, 0), (0, 1)], [(11, 1), (0, 0), (0, 0), (0, 0), (0, 0), (0, 1)],
                     [(11, 1), (12, 1), (12, 0), (0, 0), (0, 0), (0, 1)]]
        t, core = TrainingCycles(), SimpleNamespace(stage="info0", _info1_retries=0)
        for n, blocks in enumerate(truncated):
            run_cycle(t, core, [dict(max_rate=r, hi_carrier=c) for r, c in blocks], expired=True)
            info1_retry(core)
        t.observe(core)
        self.assertEqual(t.cycles[-1]["info"], ("preparation-deadline",))
        self.assertIsNotNone(t.repeated())

    def test_one_truncated_and_one_complete_projection_differ(self):
        t, core = TrainingCycles(), SimpleNamespace(stage="info0", _info1_retries=0)
        run_cycle(t, core, SILVER, expired=True)
        info1_retry(core)
        run_cycle(t, core, SILVER, expired=False)
        info1_retry(core)
        t.observe(core)
        self.assertIsNone(t.repeated())

    def test_a_cycle_that_reached_data_mode_is_never_a_repeat(self):
        # A B1 failure after data mode is a receiver question for the retrain budget, not "nothing new".
        t = TrainingCycles()
        path = PATH + ("phase3", "p3_tx", "p4_trn", "p4_mp", "data")
        for n in range(3):
            core = SimpleNamespace(stage="info0", _info1_retries=0)
            run_cycle(t, core, PARTICLES_2, path=path, retrains=n)
        t.observe(SimpleNamespace(stage="silence75", _info1_retries=0), 3)
        self.assertEqual(len(t.cycles), 3)
        self.assertIsNone(t.repeated())

    def test_a_cycle_that_sent_no_new_infoc1_is_not_compared(self):
        # A cycle that stopped before INFO1c still carries the core's old INFO1c object: that is not "the same INFO1c".
        t, core = TrainingCycles(), SimpleNamespace(stage="info0", _info1_retries=0)
        run_cycle(t, core, SILVER)
        info1_retry(core)
        run_cycle(t, core, None, path=("info0_ack", "b_done", "probing"))
        info1_retry(core)
        run_cycle(t, core, None, path=("info0_ack", "b_done", "probing"))
        info1_retry(core)
        t.observe(core)
        self.assertEqual([c["info"] is None for c in t.cycles], [False, True, True])
        self.assertIsNone(t.repeated())

    def test_a_wrapper_retrain_with_a_new_core_closes_the_cycle(self):
        t = TrainingCycles()
        first = SimpleNamespace(stage="info0", _info1_retries=0)
        run_cycle(t, first, SILVER)
        second = SimpleNamespace(stage="silence75", _info1_retries=0)
        self.assertTrue(t.observe(second, 1))
        run_cycle(t, second, SILVER, retrains=1)
        third = SimpleNamespace(stage="silence75", _info1_retries=0)
        self.assertTrue(t.observe(third, 2))
        run_cycle(t, third, SILVER, retrains=2)
        self.assertTrue(t.observe(SimpleNamespace(stage="silence75", _info1_retries=0), 3))
        self.assertIsNotNone(t.repeated())


if __name__ == "__main__":
    unittest.main()
