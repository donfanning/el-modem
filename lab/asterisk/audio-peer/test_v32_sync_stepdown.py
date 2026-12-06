"""V.32 loss of sync steps the rate down on what the receiver measured, and the step holds for the call."""
import unittest

from v32_stream import SYNC_LOSS_NORMALISED_MSE, V32Modem, rate_points


class V32SyncStepdownTests(unittest.TestCase):
    def modem(self, rate=14400):
        m = V32Modem(use_v8=False, echo=False)
        m.connected, m.state, m.bit_rate = True, 'data', rate
        m._sync_dmin2 = m._decision_gate(rate_points(rate))
        return m

    def level_at(self, m, level, rate):
        """The error ``level`` measured at m.bit_rate, as it would be at ``rate`` (same line noise)."""
        return level * m._sync_dmin2 / m._decision_gate(rate_points(rate))

    def test_steps_to_the_highest_rate_the_measured_error_leaves_under_the_loss_level(self):
        m = self.modem()
        for level in (0.55, 0.7, 0.95, 1.5, 3.0):
            want = next((r for r in (12000, 9600, 7200, 4800)
                         if self.level_at(m, level, r) < SYNC_LOSS_NORMALISED_MSE), 4800)
            self.assertEqual(m._stepdown_rate(level), want, level)
        self.assertEqual(m._stepdown_rate(0.7), 12000)      # half the error at 12000: still a candidate
        self.assertEqual(m._stepdown_rate(50.0), 4800)      # nothing predicted to work: the lowest

    def test_no_step_below_the_lowest_rate(self):
        self.assertIsNone(self.modem(4800)._stepdown_rate(0.9))

    def test_nothing_measured_yet_steps_one_rate_down(self):
        # every frame failing before the sync watch has measured this rate (V.56bis 8c, 2026-12-01: a TypeError)
        m = self.modem(12000)
        m._sync_dmin2 = None
        self.assertEqual(m._stepdown_rate(0.0), 9600)

    def test_only_configured_rates_are_offered(self):
        m = V32Modem(use_v8=False, echo=False, my_rates=(14400, 9600, 4800))
        m.connected, m.state, m.bit_rate = True, 'data', 14400
        m._sync_dmin2 = m._decision_gate(rate_points(14400))
        self.assertEqual(m._stepdown_rate(0.7), 9600)

    def test_stepdown_caps_later_retrains_including_the_peers(self):
        m = self.modem()
        self.assertTrue(m._restart_line('receive sync lost', stepdown=12000))
        self.assertEqual(m.my_rates, (12000, 9600, 7200, 4800))
        m.state, m.connected, m._retraining, m.bit_rate = 'data', True, False, 12000
        self.assertTrue(m._restart_line('peer request'))
        self.assertEqual(m.my_rates, (12000, 9600, 7200, 4800))
        self.assertEqual(m._retrain_history[-1]['offered_rates'], [12000, 9600, 7200, 4800])

    def test_stepdowns_and_peer_requests_go_past_the_budget_but_stay_bounded(self):
        m = self.modem()
        m._retrain_budget.take(); m._retrain_budget.take()
        self.assertFalse(m._restart_line('concealed media gap 400 ms'))   # no step: the budget decides
        m = self.modem()
        m._retrain_budget.take(); m._retrain_budget.take()
        admitted = 0
        for _ in range(8):
            m.state, m.connected, m._retraining = 'data', True, False
            if not m._restart_line('peer request'):
                break
            admitted += 1
        self.assertEqual(admitted, 4)                        # one per rate below the top
        self.assertEqual(m.state, 'failed')

    def test_every_frame_failing_retrains_one_rate_down(self):
        m = self.modem(9600)
        m.v42_mode = 'lapm'
        m._mse = 0.3 * m._sync_dmin2                         # under the loss-of-sync level: the frames decide
        m.v42_receive_lost = lambda: None
        m._watch_frames()
        self.assertEqual(m._retrain_counts['automatic_started'], 0)
        m.v42_receive_lost = lambda: "receive path lost: every frame from the peer failed its FCS (5)"
        m._watch_frames()
        self.assertEqual(m._rate_cap, 7200)
        self.assertEqual(m.my_rates, (7200, 4800))
        self.assertIn("offering 7200 bps", m._retrain_history[-1]['reason'])

    def test_frame_watch_waits_for_data_mode_and_lapm(self):
        for change in ('training', 'retraining', 'detect'):
            m = self.modem(9600)
            m.v42_mode = 'lapm'
            m.v42_receive_lost = lambda: "lost"
            if change == 'training':
                m.state = 'train_c'
            elif change == 'retraining':
                m._retraining = True
            else:
                m.v42_mode = 'detect'
            m._watch_frames()
            self.assertIsNone(m._rate_cap, change)

    def sync_watch(self, m, level, floor):
        """Hold ``level`` past the watch window with this call's settled ``floor``; whether a retrain started."""
        m._rx_mode, m._dd_points, m._sync_points = 'dd', rate_points(m.bit_rate), rate_points(m.bit_rate)
        m._sync_floor, m._sync_data_samples, m._sync_bad = floor, 10 ** 9, 0
        m._rx_power, m._ref_power, m._quiet_blocks = 1.0, 1.0, 0
        m._mse = level * m._sync_dmin2
        for _ in range(400):
            m._watch_sync(160)
            if m._retraining:
                return True
        return False

    def test_marginal_line_is_retrained_while_a_lower_rate_is_left(self):
        self.assertTrue(self.sync_watch(self.modem(9600), 0.6, floor=0.25))
        self.assertFalse(self.sync_watch(self.modem(4800), 0.6, floor=0.25))   # lowest rate: the floor rule
        self.assertTrue(self.sync_watch(self.modem(4800), 0.8, floor=0.25))    # several times the floor
        self.assertFalse(self.sync_watch(self.modem(9600), 0.4, floor=0.25))   # under the loss level



class TrainingRestartsTest(unittest.TestCase):
    def test_counts_retrains_and_ac_restarts_for_the_connect_deadline(self):
        m = V32Modem.__new__(V32Modem)
        m._retrain_attempts, m._answerer_restarts = 0, 0
        self.assertEqual(m.training_restarts, 0)
        m._retrain_attempts, m._answerer_restarts = 2, 1
        self.assertEqual(m.training_restarts, 3)


class RatesFromTrainingTests(unittest.TestCase):
    """A rate whose training error alone reaches the loss-of-sync level is skipped (V32Modem._rates_training_allows)."""

    ALL = (14400, 12000, 9600, 7200, 4800)

    def test_nothing_measured_keeps_every_rate(self):
        m = V32Modem(use_v8=False, echo=False)
        self.assertEqual(m._rates_training_allows(self.ALL), self.ALL)

    def test_skips_the_rates_the_floor_rules_out(self):
        m = V32Modem(use_v8=False, echo=False)
        for floor in (0.001, 0.03, 0.1, 0.245, 0.38, 0.9):
            m._trained_floor = floor
            want = tuple(r for r in self.ALL
                         if floor / m._decision_gate(rate_points(r)) < SYNC_LOSS_NORMALISED_MSE) or (4800,)
            self.assertEqual(m._rates_training_allows(self.ALL), want, floor)
        m._trained_floor = 0.38                              # V.56bis 9a, the caller's second training
        self.assertEqual(max(m._rates_training_allows(self.ALL)), 7200)

    def test_keeps_the_lowest_rate_when_none_would_hold(self):
        m = V32Modem(use_v8=False, echo=False)
        m._trained_floor = 50.0
        self.assertEqual(m._rates_training_allows((9600, 7200)), (7200,))

    def _caller_after_r3(self, rate, floor):
        from v32_caller import RATE_BITS, RATE_WORD_BASE
        m = V32Modem(use_v8=False, echo=False)
        m._phase, m._rate, m._trained_floor = "r3", rate, floor
        m._r3 = RATE_WORD_BASE | RATE_BITS[rate]
        m._e3_word = 0xF000 | RATE_WORD_BASE | RATE_BITS[rate]
        m._bits.clear()
        m._nbits = 0
        for w in (m._r3, m._r3, m._e3_word):
            for i in range(16):
                m._bits.append((w >> (15 - i)) & 1)
                m._nbits += 1
                m._scan_words()
                if m.connected or m._retrain_attempts:
                    return m
        return m

    def test_caller_retrains_straight_to_the_rate_its_second_training_allows(self):
        m = self._caller_after_r3(14400, 0.38)
        self.assertFalse(m.connected)
        self.assertEqual(m._retrain_attempts, 1)
        self.assertEqual(m._rate_cap, 7200)
        self.assertEqual(max(m.my_rates), 7200)

    def test_caller_connects_when_the_training_allows_the_rate(self):
        m = self._caller_after_r3(14400, 0.003)
        self.assertTrue(m.connected)
        self.assertEqual(m.bit_rate, 14400)

    def test_r2_leaves_out_what_the_first_training_rules_out(self):
        from v32_caller import RATE_BITS, RATE_WORD_BASE
        m = V32Modem(use_v8=False, echo=False)
        m._trained_floor = 0.3
        m._offer_trained_rates()
        self.assertEqual(m.tx.rate_word, RATE_WORD_BASE | RATE_BITS[7200] | RATE_BITS[4800])
        m = V32Modem(use_v8=False, echo=False)
        before = m.tx.rate_word
        m._trained_floor = 0.001
        m._offer_trained_rates()
        self.assertEqual(m.tx.rate_word, before)

if __name__ == '__main__':
    unittest.main()
