"""The delay-step matrix's own line, and the cells kept as regressions (the whole matrix: v34_step_matrix.py)."""
import unittest

import numpy as np

import v34_step_matrix as matrix


class LineTests(unittest.TestCase):
    def heard(self, kind=None, samples=0, at=10, blocks=40):
        """Where one click sent by each side after a step arrives: (far signal at us, our click at them, our echo)."""
        line = matrix.Line(forward=400, reverse=300, reflection=50, echo_db=-6, noise=0.0)
        us, them = [], []
        for k in range(blocks):
            mine, theirs = np.zeros(160), np.zeros(160)
            if k == at and kind:
                line.slip(kind, samples)
            if k == at:
                mine[0] = 20000
            if k == at + 12:
                theirs[0] = 20000
            a, b = line.exchange(mine, theirs)
            us.append(a), them.append(b)
        us, them = np.concatenate(us), np.concatenate(them)
        edge = (at + 12) * 160
        return (int(np.argmax(np.abs(us[edge:]))), int(np.argmax(np.abs(them)) - at * 160),
                int(np.argmax(np.abs(us[:edge])) - at * 160))

    def test_each_step_moves_what_it_should(self):
        far, out, echo = self.heard()
        self.assertEqual((far, out, echo), (300, 400, 750 + int(np.argmax(np.abs(matrix.HYBRID)))))
        for n in (160, -40):
            self.assertEqual(self.heard('forward', n), (far, out + n, echo + n))
            self.assertEqual(self.heard('reverse', n), (far + n, out, echo + n))
            self.assertEqual(self.heard('echo', n), (far, out, echo + n))

    def test_a_path_cannot_lose_more_than_it_holds(self):
        with self.assertRaises(ValueError):
            matrix.Path(100).slip(-101)

    def test_cells_are_distinct(self):
        for chosen in matrix.SETS.values():
            names = [c.name for c in chosen()]
            self.assertEqual(len(names), len(set(names)))


class CompareTests(unittest.TestCase):
    def test_every_changed_cell_is_listed(self):
        row = lambda name, verdict, rt=0: dict(name=name, verdict=verdict, end='x', retrains=rt, exchanges=0, longest_wait=0)
        text = matrix.compare([row('a', 'ok'), row('b', 'failed'), row('c', 'ok'), row('d', 'ok')],
                              [row('a', 'failed'), row('b', 'ok'), row('c', 'ok', 2), row('d', 'ok')])
        self.assertIn('WORSE  a', text)
        self.assertIn('BETTER b', text)
        self.assertIn('changed c', text)
        self.assertNotIn(' d', text)

    def test_a_change_of_wait_rate_or_loss_alone_is_listed(self):
        base = dict(name='a', verdict='failed', end='x', retrains=1, exchanges=0, longest_wait=.5, tx_rate=33600,
                    rx_rate=33600, exact=False, no_wrong_bytes=True, undelivered=[0, 10])
        for key, value in (('longest_wait', 4.), ('rx_rate', 14400), ('undelivered', [0, 300]), ('exact', True),
                           ('no_wrong_bytes', False)):
            self.assertIn(key, matrix.compare([base], [dict(base, **{key: value})]))



class RepairedStepTests(unittest.TestCase):
    def test_a_step_towards_us_at_3429_baud_is_repaired_without_a_retrain(self):
        # The network inserts or removes 20 ms of what the far end sends (2026-12-16 live, nibbler -> voip.ms ->
        # Telnyx). The receiver used to decode garbage until V.42's damage watch retrained (1 or 2 retrains here).
        # The step moves our echo too (both come back over the same path), which hid the displacement until the
        # canceller found the move by itself: the answering side retrained once, the calling side took 2 s.
        for role in ('call', 'answer'):
            for step in (160, -160):
                with self.subTest(role=role, step=step):
                    r = matrix.run(matrix.Cell(role, 'reverse', ((0.0, step),), 'data', 'fast', 0))
                    self.assertEqual((r['verdict'], r['retrains'], r['no_wrong_bytes']), ('ok', 0, True), r.get('end'))

    def test_steps_of_whole_symbols_are_repaired_without_a_retrain(self):
        # 10 ms is a whole number of symbols at 2400 and 3000 baud, 50 or 70 ms at 3200. The far end of a step
        # decided every symbol right and framed none, for 4.5 s; we took 4 s to find our own moved echo. Three steps
        # 12 s apart ended an idle call, whose retrain allowance does not renew.
        thrice = ((0.0, 160), (12.0, 160), (24.0, 160))
        for cell in (matrix.Cell('call', 'forward', thrice, 'data', 'dense', 2),
                     matrix.Cell('answer', 'forward', thrice, 'data', 'dense', 2),
                     matrix.Cell('answer', 'reverse', ((0.0, -160),), 'data', '3000'),
                     matrix.Cell('call', 'reverse', ((0.0, 560),), 'data', '3200')):
            with self.subTest(cell=cell.name):
                r = matrix.run(cell)
                self.assertEqual((r['verdict'], r['retrains'], r['far_retrains'], r['no_wrong_bytes']),
                                 ('ok', 0, 0, True), r.get('end'))

    def test_our_echo_moving_between_mp_and_b1_does_not_cost_the_start(self):
        # B1 was read over the misplaced echo, 0.6 s after it moved, and failed: a full retrain at the very start.
        for role in ('call', 'answer'):
            for kind in ('forward', 'echo'):
                with self.subTest(role=role, kind=kind):
                    r = matrix.run(matrix.Cell(role, kind, ((0.0, 160),), 'before-e', 'dense'))
                    self.assertEqual((r['verdict'], r['retrains'], r['far_retrains'], r['no_wrong_bytes']),
                                     ('ok', 0, 0, True), r.get('end'))


class StartTests(unittest.TestCase):
    def test_the_caller_starts_at_31200_without_a_retrain(self):
        # B1 failed on this clean line in most starts: the caller's equalizer brought too much noise of its own to it
        for seed in (1, 2, 4):
            with self.subTest(seed=seed):
                r = matrix.run(matrix.Cell('call', 'none', (), 'data', '31200@3429', seed=seed), after=9.0)
                self.assertEqual((r['verdict'], r['retrains'], r['rx_rate']), ('ok', 0, 31200), r.get('end'))

    def test_the_answerer_starts_over_a_long_round_trip_with_an_echo(self):
        # it took the echo of its own S for the caller's above 0.45 s
        for echo in (-25., -45.):
            with self.subTest(echo=echo):
                r = matrix.run(matrix.Cell('answer', 'none', (), 'data', '33600@3429', delay=2500, echo_db=echo), after=5.0)
                self.assertEqual((r['verdict'], r['retrains']), ('ok', 0), r.get('end'))


class AnsweringSideTests(unittest.TestCase):
    """Cells that caught caller and B1 changes costing our own answering side (2026-12-19, both reverted)."""

    def test_the_answerer_retrains_at_2400_baud_after_a_step(self):
        # A caller that answered the probe with tone B after 80 ms of L2 cut our answerer's L2 short: its echo
        # canceller trained on less of its echo (ERLE 32 -> 18 dB in the retrain) and missed the caller's S/PP twice.
        r = matrix.run(matrix.Cell('answer', 'reverse', ((0.0, 160),), 'data', 'dense', 0))
        self.assertEqual((r['verdict'], r['no_wrong_bytes']), ('ok', True), r.get('end'))
        self.assertLessEqual(r['retrains'], 1)

    def test_the_answerer_keeps_busy_traffic_moving_through_lost_audio(self):
        # A B1 that kept one gain on the phase-4 taps instead of refitting them held the call but stalled its data
        # for 33 s through a lost-audio hole at 3429 baud.
        r = matrix.run(matrix.Cell('answer', 'hole', ((0.0, 160),), 'data', 'fast', 0, traffic='busy', seed=3))
        self.assertEqual((r['verdict'], r['no_wrong_bytes']), ('ok', True), r.get('end'))


if __name__ == '__main__':
    unittest.main()
