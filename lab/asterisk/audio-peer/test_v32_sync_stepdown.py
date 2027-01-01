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


class BackUpTests(unittest.TestCase):
    """After a step-down whose cause has passed, the call goes back up (V32Modem._watch_for_more)."""

    def modem(self, rate=9600, level=.1, of=14400, limit=True, took=8.0, kind=V32Modem):
        """In data at ``rate``, with the error that is ``level`` of the decision distance at ``of``."""
        m = kind(use_v8=False, echo=False)
        m.connected, m.state, m.bit_rate, m.v42_mode, m._we_limit, m._rate_cap = True, 'data', rate, 'lapm', limit, rate
        m._rx_mode, m._dd_points, m._sync_points = 'dd', rate_points(rate), rate_points(rate)
        m._sync_dmin2, m._sync_data_samples = m._decision_gate(rate_points(rate)), 10 ** 9
        m._rx_power, m._ref_power, m._quiet_blocks = 1.0, 1.0, 0
        m._mse = level * m._decision_gate(rate_points(of))
        m._retrain_history.append(dict(start_seconds=20.0, completed_seconds=20.0 + took))
        m.v42_receive_lost = lambda: None
        return m

    def seconds(self, m, most=600):
        """How long it takes until it trains again; None: it does not."""
        for n in range(50 * most):
            m._watch_sync(160)
            if m._retraining:
                return n / 50
        return None

    def test_when_the_higher_rate_has_made_up_for_the_training(self):
        for rate, took in ((9600, 8.0), (9600, 4.0), (12000, 8.0)):
            m = self.modem(rate, took=took)
            self.assertAlmostEqual(self.seconds(m), took * 14400 / (14400 - rate), delta=3)
            self.assertEqual((m._rate_cap, max(m.my_rates)), (None, 14400))

    def test_as_far_as_the_error_leaves_room(self):
        m = self.modem(7200, level=.4)                       # 14400 would be read badly, and 12000 well
        self.assertIsNotNone(self.seconds(m))
        self.assertEqual((m._rate_cap, max(m.my_rates)), (12000, 12000))
        self.assertIsNone(self.seconds(self.modem(12000, level=.4)))

    def test_a_far_end_that_trains_again_lifts_the_cap_only_where_there_is_room(self):
        for worse, cap in ((False, 14400), (True, 9600)):
            m = self.modem()
            for n in range(200):
                m._watch_sync(160)
            self.assertGreaterEqual(m._more_for, m._sync_window_samples())
            if worse:                                       # not for long enough to train again for it
                m._mse = .6 * m._sync_dmin2
                m._watch_sync(160)
                self.assertFalse(m._retraining)
            m._restart_line("peer request")
            self.assertEqual(m._rate_cap, cap)

    def test_not_where_it_cannot_help_or_would_cost(self):
        self.assertIsNone(self.seconds(self.modem(limit=False)))                # the far end chose this rate
        m = self.modem()
        m.v42_mode = 'off'                                                      # characters would be lost
        self.assertIsNone(self.seconds(m))
        m = self.modem()
        m._retrain_budget.take()                                                # no way back down
        self.assertIsNone(self.seconds(m))
        self.assertIsNone(self.seconds(self.modem(14400)))

    def test_twice_as_long_after_a_try_that_did_not_last(self):
        m, waits = self.modem(), []
        for _ in range(3):
            waits.append(self.seconds(m))
            m._retraining, m.bit_rate, m.state, m.connected = False, 14400, 'data', True
            m._t += 3 * m.fs
            m._sync_dmin2 = m._decision_gate(rate_points(14400))
            self.assertTrue(m._restart_line('receive sync lost', stepdown=9600))
            tries, since = m._more_tries, m._more_since
            m = self.modem()
            m._more_tries, m._more_since = tries, since
        self.assertAlmostEqual(waits[1], 2 * waits[0], delta=5)
        self.assertAlmostEqual(waits[2], 4 * waits[0], delta=9)

    def test_a_try_that_lasted_is_forgotten(self):
        m = self.modem()
        self.seconds(m)
        self.assertEqual(m._more_tries, 1)
        m._retraining, m.bit_rate, m.state = False, 14400, 'data'
        m._t += 60 * m.fs
        m._restart_line('receive sync lost', stepdown=9600)
        self.assertEqual(m._more_tries, 0)

    def test_a_training_the_far_end_asks_for_lifts_the_cap_too(self):
        for level, top in ((.1, 14400), (.45, 12000), (1.2, 9600)):
            m = self.modem(limit=False, level=level)
            for _ in range(200):
                m._watch_sync(160)
            m._restart_line('peer request')
            self.assertEqual(max(m.my_rates), top, level)

    def test_the_answering_modem_lets_the_caller_go_first(self):
        from v32_answer import V32Answerer
        self.assertGreater(self.seconds(self.modem(kind=V32Answerer)), self.seconds(self.modem()) + 7)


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


class GoingBackUpTests(unittest.TestCase):
    """After a step-down a later training raises the rate again only where the call says that it holds in data."""

    def lost(self, rate, trained, level, usual):
        """A modem at ``rate`` that loses sync, each error in parts of the decision distance; its data level was ``usual``."""
        m = V32Modem(use_v8=False, echo=False)
        m.connected, m.state, m.bit_rate = True, 'data', rate
        gate = m._decision_gate(rate_points(rate))
        m._trained_floor = trained * gate
        m._rx_mode, m._dd_points, m._sync_points = 'dd', rate_points(rate), rate_points(rate)
        m._sync_dmin2, m._sync_floor, m._sync_data_samples, m._sync_bad = gate, usual, 10 ** 9, 0
        m._rx_power, m._ref_power, m._quiet_blocks = 1.0, 1.0, 0
        m._mse = level * gate
        for _ in range(400):
            m._watch_sync(160)
            if m._retraining:
                return m
        self.fail("no step-down")

    def restores(self, m, rate, trained):
        """Whether a training with error ``trained`` at ``rate`` would bring that rate back."""
        m._trained_floor = trained * m._decision_gate(rate_points(rate))
        self.assertIn(rate, m._rates_training_allows(m._configured_rates))      # the training alone allows it
        return rate in m._rates_training_restores()

    def test_a_rate_the_noise_was_too_much_for_stays_away(self):
        # (rate, training, level at the loss, level before, next training), simulated calls at 13 to 21 dB, 2026-12-31
        for rate, trained, level, usual, again in ((12000, .335, .520, .410, .367), (12000, .390, .605, .399, .498),
                                                   (14400, .257, .686, .376, .299), (14400, .356, .666, None, .362),
                                                   (14400, .300, .610, .397, .300), (9600, .442, .541, .433, .458)):
            m = self.lost(rate, trained, level, usual)
            self.assertFalse(self.restores(m, rate, again), (rate, level, m._data_over_training))

    def test_a_rate_a_disturbance_took_away_comes_back(self):
        for rate, trained, level, usual, again in ((14400, .033, .697, .090, .044), (14400, .033, 2.42, .090, .040),
                                                   (14400, .166, 2.416, .256, .224), (14400, .176, 3.559, .251, .205)):
            m = self.lost(rate, trained, level, usual)
            self.assertTrue(self.restores(m, rate, again), (rate, level, m._data_over_training))

    def test_a_much_better_training_brings_the_rate_back(self):
        self.assertTrue(self.restores(self.lost(14400, .356, .666, None), 14400, .05))

    def test_what_the_call_measured_outlives_the_retrains(self):
        m = self.lost(14400, .257, .581, .378)
        ratio = m._data_over_training
        self.assertAlmostEqual(ratio, .581 / .257, places=6)
        m.state, m.connected, m._retraining = 'data', True, False
        self.assertTrue(m._restart_line('peer request'))
        self.assertEqual(m._data_over_training, ratio)

    def test_frames_lost_to_noise_keep_the_rate_away_and_others_do_not(self):
        for level, usual, back in ((.35, .35, False), (.35, .24, False), (.35, .26, False), (.07, .07, True), (.45, .08, True)):
            m = V32Modem(use_v8=False, echo=False)
            m.connected, m.state, m.bit_rate, m.v42_mode = True, 'data', 9600, 'lapm'
            m._sync_dmin2 = m._decision_gate(rate_points(9600))
            m._mse, m._sync_floor, m._trained_floor = level * m._sync_dmin2, usual, usual / 1.5 * m._sync_dmin2
            m.v42_receive_lost = lambda: "every frame failed"
            m._watch_frames()
            self.assertEqual(m._rate_cap, 7200)
            self.assertEqual(self.restores(m, 9600, usual / 1.5), back, (level, usual))

    def after_e(self, r1, r2, rate=7200, cap=7200, trained=0.003, ratio=None):
        """A caller that reads the answerer's E at ``rate``, after a step-down to ``cap``; R1 and R2 as given."""
        from v32_caller import RATE_BITS, RATE_WORD_BASE
        word = lambda rates: RATE_WORD_BASE | sum(RATE_BITS[r] for r in rates)
        m = V32Modem(use_v8=False, echo=False)
        m._phase, m._rate, m._trained_floor, m._rate_cap, m._data_over_training = "r3", rate, trained, cap, ratio
        if r1 is not None:
            m._r1 = word(r1)
        m.tx.rate_word, m._r3, m._e3_word = word(r2), word((rate,)), 0xF000 | word((rate,))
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

    ALL = (14400, 12000, 9600, 7200, 4800)

    def test_trains_again_only_where_that_can_raise_the_rate(self):
        m = self.after_e(self.ALL, (7200, 4800))
        self.assertEqual((m.connected, m._retrain_attempts, m._rate_cap, max(m.my_rates)), (False, 1, None, 14400))
        m = self.after_e(None, (7200, 4800))                            # its R1 was never read: it may offer more
        self.assertEqual((m.connected, m._retrain_attempts, max(m.my_rates)), (False, 1, 14400))
        m = self.after_e((7200, 4800), (7200, 4800))                    # the answerer offers no more
        self.assertEqual((m.connected, m._retrain_attempts, m.bit_rate), (True, 0, 7200))
        m = self.after_e(self.ALL, self.ALL[2:], cap=9600, trained=.03, ratio=4)     # ours had 9600, its R3 didn't take it
        self.assertEqual((m.connected, m._retrain_attempts, m.bit_rate), (True, 0, 7200))

    def test_a_first_training_that_ruled_out_too_much_is_made_up_for(self):
        """Under the cap, and no higher than the rate the data has shown to hold."""
        m = self.after_e(self.ALL, (9600, 7200, 4800), rate=9600, cap=12000, trained=.036, ratio=2.3)
        self.assertEqual((m.connected, m._retrain_attempts, m._rate_cap, max(m.my_rates)), (False, 1, 12000, 12000))

    def test_a_noisy_call_steps_down_once_and_stays(self):
        import random
        import v32_loop
        from unittest import mock
        rng, original = random.Random(1), V32Modem.feed_pcm
        level = []

        def noisy(self, pcm):
            import array
            x = array.array("h", pcm)
            power = (sum(v * v for v in x) / len(x)) ** .5
            level.append(power)
            sigma = max(level[-400:]) / 10 ** (20 / 20)
            return original(self, array.array("h", (max(-32768, min(32767, round(v + rng.gauss(0, sigma)))) for v in x)).tobytes())

        with mock.patch.object(V32Modem, "feed_pcm", noisy):
            result = v32_loop.run(rate=None, delay_ms=40, use_v8=False, seconds=40, caller_text=b"x" * 60000,
                                  answerer_text=b"y" * 60000)
        caller = result[0]
        self.assertEqual(caller._retrain_counts['automatic_started'], 1, [e for _, e in caller.events if "retrain" in e])
        self.assertEqual((caller.bit_rate, caller.connected, caller.state), (12000, True, 'data'))


if __name__ == '__main__':
    unittest.main()
