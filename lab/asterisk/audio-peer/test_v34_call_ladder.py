"""The live-correction ladder (plan step 4): one place for every rung's admission and one history."""
import unittest

from call_ladder import CallLadder, RUNGS


class CallLadderTests(unittest.TestCase):
    def test_retrains_draw_on_one_budget_then_are_refused(self):
        ladder = CallLadder(2)
        self.assertEqual([ladder.admit_retrain('x') for _ in range(3)], ['budget', 'budget', None])
        self.assertEqual(ladder.counts['retrain'], 3)

    def test_a_retrain_that_lowers_the_rate_runs_beyond_the_budget_a_bounded_number_of_times(self):
        ladder = CallLadder(1)
        ladder.admit_retrain('b1')
        got = [ladder.admit_retrain('b1', lowers_rate=True, max_stepdowns=2) for _ in range(3)]
        self.assertEqual(got, ['stepdown', 'stepdown', None])

    def test_a_peer_retrain_after_stable_data_is_answered_without_budget(self):
        ladder = CallLadder(1)
        ladder.admit_retrain('local')
        self.assertIsNone(ladder.admit_retrain('peer'))
        self.assertEqual(ladder.admit_retrain('peer', peer_after_stable=True), 'stable')

    def test_history_names_every_rung_in_order(self):
        ladder = CallLadder(2)
        ladder.record('renegotiate', 'persistent degradation', 11.1, rates=[33600, 31200])
        ladder.admit_retrain('B1 failed', t=12.0)
        ladder.clear_down('remote hang-up', 80.0)
        r = ladder.report()
        self.assertEqual([h['rung'] for h in r['history']], ['renegotiate', 'retrain', 'clear_down'])
        self.assertEqual(r['rungs'], list(RUNGS))
        with self.assertRaises(ValueError):
            ladder.record('reboot', 'no such rung')

    def test_both_v34_modems_admit_retrains_through_the_ladder(self):
        from v34_modem import V34Modem
        from v34_answer_modem import V34AnswerModem
        for m in (V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)):
            self.assertIs(m._retrain_budget, m._ladder.budget)
            m._fail('test')
            self.assertEqual(m._ladder.report()['history'][-1]['rung'], 'clear_down')

    def test_v32_retrains_and_clear_down_go_through_the_ladder_and_survive_the_restart(self):
        from v32_stream import V32Modem
        from call_ladder import ladder_of
        m = V32Modem(use_v8=False, echo=True)
        ladder = ladder_of(m)
        self.assertIs(ladder.budget, m._retrain_budget)
        m._fail('test')
        self.assertEqual(ladder.report()['history'][-1]['rung'], 'clear_down')
