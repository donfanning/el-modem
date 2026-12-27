"""Losses that come from a noisy line are weighed against the rate: the policy on a simulated line, without the DSP."""
import math
import random
import unittest

from test_v34_auto_rate import NS, Owner, nmse_for
from v34_auto_rate import AutomaticRate, RatePolicyConfig
from v34_net_rate import NetRate, link_round_trip
from v34_rate_select import LOSS_FREE_GAP_DB, noise_damages_frames

ROUND_TRIP = .4
EXCHANGE = 1.2
RETRAIN = 7.5
B1 = .045                               # seconds of an exchange in which a damaged frame fails its B1 (paired modems)
RATES = 33600, 31200, 28800, 26400, 24000
BAUD = 24000 / 7
# Damaged frames a second against what a line has in hand for the rate, dB: the calls recorded in December 2026
DAMAGED = ((2.5, 18.5), (3.25, 14.9), (3.75, 9.8), (4.25, 3.5), (4.75, 1.7), (5.25, .93), (5.75, .56), (6.25, .31),
           (6.75, .01), (7.5, 1e-4))


def from_noise(margin):
    if margin <= DAMAGED[0][0]:
        return DAMAGED[0][1] if margin > 1.5 else 40.
    for (a, x), (b, y) in zip(DAMAGED, DAMAGED[1:]):
        if margin <= b:
            return x * (y / x) ** ((margin - a) / (b - a))
    return 0.


def needs(rate):
    """The SNR a rate needs at the very least, dB."""
    return 10 * math.log10(2 ** (rate / BAUD) - 1)


class Line:
    """A line with ``margin`` dB in hand at 33600 (more at lower rates) and ``other`` damaged frames a second on top,
    at any rate. Reading and losses belong together as on the recorded calls. A damaged frame costs a round trip; one
    during an exchange fails its B1, which costs a retrain, and with none left the call. Two of those come back once
    ten seconds have passed without a damaged frame."""

    def __init__(self, margin=9., other=0., rx=33600, seed=1, round_trip=ROUND_TRIP, b1=B1, noise=from_noise):
        self.margin = margin if callable(margin) else lambda now: margin
        self.other = other if callable(other) else lambda now: other
        self.noise, self.b1 = noise, b1
        self.owner = Owner(rx=rx, tx=rx)
        self.link = self.owner.eng._v42
        if round_trip:
            self.link._srtt, self.link.rate = round_trip * 33600, 33600
        self.used, self.clean, self.ended = 0, 0., None
        self.owner.eng._ladder = NS(retrain_left=True, record=lambda *a, **k: None)
        self.policy = AutomaticRate(self.owner, RatePolicyConfig())
        self.random = random.Random(seed)
        self.now, self.i, self.resending, self.due, self.bits, self.frames = 0., 0, 0., None, 0., 0.
        self.rates = [(0., rx)]

    @property
    def rate(self):
        return self.owner.eng.rx_bit_rate

    @property
    def path(self):
        return [rate for _, rate in self.rates]

    def losses(self, rate):
        return self.noise(self.margin(self.now) + needs(33600) - needs(rate)) + self.other(self.now)

    def reads(self):
        nmse = 10 ** (-(self.margin(self.now) + needs(33600)) / 10) * 10 ** self.random.gauss(0, .045)
        hit = self.random.random() < 1 - math.exp(-self.other(self.now) * .16)
        return min(.3, nmse * 10 ** (1.5 * self.random.random())) if hit else nmse

    def change(self, rate, status='rate-exchanged'):
        if status != 'rate-exchanged':
            self.owner.rx = NS(**vars(self.owner.rx))
        self.owner.finish(rate, rate, status)
        self.rates.append((round(self.now, 1), rate))

    def retrain(self, rate):
        ladder = self.owner.eng._ladder
        if not ladder.retrain_left:
            self.ended = self.now
            return
        self.used += 1; self.clean = 0.
        ladder.retrain_left = self.used < 2
        self.due = self.now + RETRAIN, rate, 'fallback-retrained'

    def run(self, seconds, step=.05):
        end = self.now + seconds
        while self.now < end and self.ended is None:
            self.now += step; self.i += 1
            if self.due is not None:
                if self.now >= self.due[0]:
                    _, rate, status = self.due; self.due = None
                    if self.random.random() < math.exp(-self.losses(rate) * self.b1): self.change(rate, status)
                    else: self.retrain(min(rate, self.rate))
            else:
                self.frames += self.rate * step / 1048
                whole, self.frames = divmod(self.frames, 1)
                if self.random.random() < self.losses(self.rate) * step:
                    self.link.stats['hdlc_bad'] += 1; whole -= 1; self.clean = 0.
                    if self.now >= self.resending: self.resending = self.now + ROUND_TRIP
                else:
                    self.clean += step
                    if self.clean >= 10.: self.used, self.owner.eng._ladder.retrain_left = 0, True
                self.link.stats['hdlc_good'] += int(max(0, whole))
                if self.now >= self.resending: self.bits += self.rate * step
                if self.i % 3 == 0:
                    m = self.owner.monitor
                    m.windows.append(dict(end_interval=self.i, symbols=3 * step * BAUD, path_cost_per_symbol=0.,
                                          decision_nmse=self.reads(), decision_ceiling=1.))
            calls = len(self.owner.calls)
            self.policy.tick(active=True, loaded=True, now=self.now)
            if len(self.owner.calls) > calls and self.owner.accept:
                rates = self.owner.calls[-1][1].get('rates')
                if rates: self.due = self.now + EXCHANGE, rates[1], 'rate-exchanged'
                else: self.retrain(33600)
        return self

    def events(self, name):
        return [h for h in self.policy.history if h['event'] == name]


def fixed(rate, seconds, **line):
    """What arrives at one rate all along."""
    line = Line(rx=rate, **line)
    line.policy.tick = lambda **k: None
    return line.run(seconds).bits


class PolicyTests(unittest.TestCase):
    def test_it_judges_the_recorded_calls_as_they_turned_out(self):
        # rate, dB in hand, damaged frames a second, seconds of it, left?
        for name, rate, margin, a_second, seconds, left in (
                ('Level 29, 12-24 11:10', 33600, 3.6, 12.82, 140, True),
                ('Level 29, 12-24 14:36', 31200, 4.4, 2.92, 110, True),
                ('Level 29, 12-23 14:46', 31200, 4.2, 3.14, 102, True),
                ('Party Bowl, 12-24', 33600, 6.8, 0., 66, False),
                ("Wizard's, 12-24: something else damages them", 9600, 8.8, 1.89, 15, False),
                ('paired modems, 12-16: likewise', 33600, 7.2, 1.57, 35, False)):
            with self.subTest(name):
                line = Line(margin + needs(rate) - needs(33600), rx=rate, noise=lambda margin: a_second)
                line.policy.next_up = 1e9                                       # whoever asked for this rate
                line.run(8.); self.assertEqual(bool(line.events('losses outweigh the rate')), left)
                if not left:
                    line.run(seconds - 8.); self.assertEqual(line.owner.calls, [])

    def test_on_a_noisy_line_it_delivers_nearly_what_the_best_rate_would(self):
        # before, a line at 5 dB stayed at 33600 and lost 30 % there
        for margin in (3.2, 3.6, 4., 4.3, 5., 5.6, 6.2):
            shares = []
            for seed in range(1, 5):
                line = Line(margin, seed=seed).run(420.)
                self.assertIsNone(line.ended)
                shares.append(line.bits / max(fixed(rate, 420., margin=margin, seed=seed) for rate in RATES))
            self.assertGreater(sum(shares) / len(shares), .92, (margin, shares))

    def test_a_line_with_enough_in_hand_is_left_alone(self):
        self.assertEqual(Line(7.).run(300.).owner.calls, [])

    def test_losses_the_noise_does_not_explain_are_not_weighed_against_the_rate(self):
        # clicks are as many at the next rate, and each exchange they hit costs a retrain
        for a_second in (.2, .6, 1.):
            for seed in range(1, 5):
                with self.subTest(a_second=a_second, seed=seed):
                    self.assertEqual(Line(9., a_second, seed=seed).run(420.).events('losses outweigh the rate'), [])
        line = Line(9., 1.).run(20.)
        self.assertEqual((line.policy._noise, line.policy.net.excess), (False, 0.))

    def test_a_click_does_not_make_a_line_noisy(self):
        line = Line(9.)
        line.reads = lambda: .05 if line.i % 4 == 0 else 10 ** (-(9. + needs(33600)) / 10)
        line.run(10.); self.assertFalse(line.policy._noise)
        line.reads = lambda: .05 if line.i % 4 else 10 ** (-(9. + needs(33600)) / 10)
        line.run(10.); self.assertTrue(line.policy._noise)

    def test_a_new_rate_is_judged_on_its_own_readings_and_on_more_than_one(self):
        line = Line(3.5, noise=lambda margin: 0.).run(5.)
        self.assertTrue(line.policy._noise)
        line.change(31200); line.run(.1)
        self.assertFalse(line.policy._noise)
        line.run(.3); self.assertGreater(len(line.owner.monitor.windows), 2); self.assertFalse(line.policy._noise)
        line.run(.5); self.assertTrue(line.policy._noise)

    def test_a_loss_now_and_then_is_cheaper_than_a_step(self):
        # one in twelve seconds costs 3 %, the step 7 %
        for seed in range(1, 6):
            self.assertEqual(Line(6., seed=seed, noise=lambda margin: 1 / 12).run(600.).path, [33600])

    def test_only_one_judge_steps_down_for_the_losses_of_a_noisy_line(self):
        # The older rule asks for the same step without a wait before the next raise, so that the two would take turns.
        line = Line(6., noise=lambda margin: 19. if margin < 7. else 0.)
        while not line.owner.calls: line.run(.05)
        self.assertEqual(line.events('request')[0]['reason'], 'losses cost more than the next rate down')
        self.assertEqual(line.policy.next_up, line.now + 60.)

    def test_the_wait_before_the_rate_is_tried_again_doubles(self):
        line = Line(5.5, noise=lambda margin: 5. if margin < 6. else 0.).run(600.)
        self.assertEqual([h['seconds'] for h in line.events('up-backoff')][:3], [60., 120., 240.])
        self.assertGreaterEqual(next(t for t, rate in line.rates[1:] if rate == 33600), 60.)

    def test_a_raise_that_damages_frames_is_taken_back_at_once(self):
        line = Line(4.6, rx=31200, b1=0., noise=lambda margin: 12. if margin < 5. else 0.).run(100.)
        self.assertEqual(line.path[:3], [31200, 33600, 31200])
        up, down = (t for t, _ in line.rates[1:3])
        self.assertLess(down - up, 9.)                          # the pause after an exchange and the next one included

    def test_a_raise_whose_losses_cost_too_much_is_one_failure_not_two(self):
        line = Line(4.6, rx=31200, b1=0., noise=lambda margin: 2. if margin < 5. else 0.)
        while not line.events('losses outweigh the rate'): line.run(.05)
        self.assertIsNone(line.policy.trial_from)
        line.run(3.)
        self.assertEqual((line.path, [h['seconds'] for h in line.events('up-backoff')]), ([31200, 33600, 31200], [60.]))

    def test_a_refused_request_does_not_lengthen_the_wait(self):
        line = Line(5.5, noise=lambda margin: 5.)
        line.owner.accept = False
        line.run(200.)
        self.assertGreater(len(line.events('refused')), 1)
        self.assertEqual((line.policy.up_backoff, line.events('up-backoff')), (60., []))

    def test_damaged_frames_still_count_where_their_cost_cannot_be_judged(self):
        clean = lambda: 10 ** (-(9. + needs(33600)) / 10)
        for name, line in (('no round trip', Line(5., 10., round_trip=None)), ('not from noise', Line(9., 30.))):
            with self.subTest(name):
                line.reads = clean
                self.assertEqual(line.run(12.).owner.calls[0][0], 4)
                self.assertEqual(line.events('request')[0]['reason'], 'persistent degradation')
        line = Line(3. - needs(33600) + needs(4800), rx=4800).run(12.)
        self.assertEqual((line.owner.calls, line.policy.net.seconds), ([], 0.))                 # no lower rate to weigh

    def offered(self, line):
        """What an exchange now would offer to receive, on a line that reads as clean as can be."""
        from v34_rate_live import ConnectedRate, DataMeasure
        core = NS(**vars(line.owner.rx))
        core.rx_qualification, core._data_measure = dict(held_out_nmse=1e-6), DataMeasure(1e-6, False)
        return ConnectedRate._measured_units(NS(engine=core))[0]

    def test_an_exchange_of_the_far_end_gets_no_offer_of_the_rate_just_given_up(self):
        # It can start one at any moment: right after we asked for the step down, during it, on its first tick, while
        # the policy is suspended or switched off, and on the core of the next training.
        line = Line(5.5, noise=lambda margin: 5. if margin < 6. else 0.)
        line.run(.05)
        while not line.owner.calls:
            self.assertEqual(self.offered(line), 14); line.run(.05)
        self.assertEqual(self.offered(line), 0)
        while line.rate == 33600: line.run(.05); self.assertEqual(self.offered(line), 0)
        line.run(.05); self.assertEqual(self.offered(line), 0)
        line.owner.rx._p4rcv.eq._input_guard.holding = True
        line.run(.1); self.assertEqual((line.policy.reason, self.offered(line)), ('suspended', 0))
        line.owner.rx._p4rcv.eq._input_guard.holding = False
        line.owner.rx = NS(**{k: v for k, v in vars(line.owner.rx).items() if k != '_rate_held'})
        line.run(.05); self.assertEqual(self.offered(line), 0)
        line.policy.tick(active=True, mode=0, now=line.now); self.assertEqual(self.offered(line), 0)
        line.policy.tick(active=True, mode=0, now=line.now + 70.); self.assertEqual(self.offered(line), 14)

    def lost(self, line, seconds=1.):
        """What one damaged frame now costs in the policy's books."""
        before = line.policy.net.lost
        line.link.stats['hdlc_bad'] += 1; line.run(seconds)
        return line.policy.net.lost - before

    def test_frames_an_exchange_damages_are_not_the_rates_doing(self):
        for after, cost in ((.2, 0.), (.6, ROUND_TRIP)):
            line = Line(7.5, noise=lambda margin: 0.).run(5.)
            line.change(31200); line.run(.05); line.run(after)
            self.assertAlmostEqual(self.lost(line), cost)

    def test_frames_lost_with_the_audio_are_not_the_rates_doing(self):
        line = Line(7.5, noise=lambda margin: 0.).run(5.)
        line.owner.monitor.discarded_symbols += 100; line.run(.1)
        self.assertAlmostEqual(self.lost(line), 0.)
        self.assertAlmostEqual(self.lost(line), ROUND_TRIP)

    def test_frames_lost_while_a_moved_echo_is_looked_for_are_not_the_rates_doing(self):
        line = Line(7.5, noise=lambda margin: 0.).run(5.)
        line.policy._wait_until = line.now + .5
        self.assertAlmostEqual(self.lost(line, .3), 0.)

    def test_a_hold_counts_for_nothing(self):
        line = Line(7.5, noise=lambda margin: 0.).run(5.)
        seconds = line.policy.net.seconds
        line.owner.rx._p4rcv.eq._input_guard.holding = True
        line.link.stats['hdlc_bad'] += 1; line.run(5.)
        line.owner.rx._p4rcv.eq._input_guard.holding = False
        line.run(.1)
        self.assertEqual(line.policy.net.lost, 0.)
        self.assertLess(line.policy.net.seconds, seconds + .2)

    def test_what_a_step_costs_is_what_the_last_one_took(self):
        line = Line(5.5, noise=lambda margin: 5. if margin < 6. else 0., b1=0.)
        while line.rate == 33600: line.run(.05)
        line.run(.1)
        self.assertAlmostEqual(line.policy.net.exchange_seconds, EXCHANGE, delta=.1)

    def test_a_restored_receiver_starts_with_a_clean_slate(self):
        line = Line(5.5, noise=lambda margin: 0.).run(5.)
        self.lost(line, .2); self.assertGreater(line.policy.net.excess, 0.)
        line.owner.eng.v42_verify_connection = lambda link, rate: None
        line.owner.monitor.restores = 1; line.run(.05)
        self.assertEqual(line.policy.net.excess, 0.)

    def test_what_the_line_read_before_an_interruption_does_not_explain_losses_after_it(self):
        def restore(line):
            line.owner.eng.v42_verify_connection = lambda link, rate: None
            line.owner.monitor.restores = 1
        def discard(line): line.owner.monitor.discarded_symbols += 100
        def hold(line):
            guard = line.owner.rx._p4rcv.eq._input_guard
            guard.holding = True; line.run(.1); guard.holding = False
        for interrupt in (restore, discard, hold):
            with self.subTest(interrupt.__name__):
                line = Line(5.5, noise=lambda margin: 0.).run(9.5)
                self.assertTrue(line.policy._noise)
                line.policy.net.exchange_seconds = .6                               # asks before new readings outnumber the old
                interrupt(line)
                line.margin, line.noise = lambda now: 9., lambda margin: 2.
                line.run(6.)
                self.assertEqual((line.owner.calls, line.policy._noise), ([], False))
                line.margin = lambda now: 5.5                                       # and what it reads since then does
                line.run(12.); self.assertTrue(line.events('losses outweigh the rate'))

    def test_interruptions_do_not_keep_a_noisy_line_from_being_judged(self):
        # the answering receiver's input guard holds for an instant several times a minute, on any line (2026-12-25)
        for seed in range(1, 5):
            line = Line(5.5, noise=lambda margin: 2. if margin < 6. else 0., seed=seed)
            while not line.owner.calls and line.now < 30.:
                line.run(1.5); line.owner.monitor.discarded_symbols += 68
            self.assertTrue(line.events('losses outweigh the rate')); self.assertLess(line.now, 16.)

    def test_the_cheaper_rate_is_not_worth_the_call(self):
        # a click in the exchange fails its B1, and without a retrain left that ends the call
        line = Line(5.5, noise=lambda margin: 2.)
        line.owner.eng._ladder.retrain_left = False
        line.run(30.); self.assertEqual((line.owner.calls, line.policy.net.excess), ([], 0.))
        line.owner.eng._ladder.retrain_left = True
        line.run(10.); self.assertTrue(line.events('losses outweigh the rate'))
        line = Line(5.5, noise=lambda margin: 19.)                                  # hardly a frame arrives: as before
        line.owner.eng._ladder.retrain_left = False
        line.run(10.); self.assertEqual(line.events('request')[0]['reason'], 'persistent degradation')

    def test_a_line_that_damages_frames_has_not_settled(self):
        # until it has, the next disturbance does not get the echo search's time again
        line = Line(5.5, noise=lambda margin: 19.).run(1.)
        line.policy._fresh_look = False
        line.run(1.5); self.assertTrue(line.policy._noise); self.assertFalse(line.policy._fresh_look)
        line.noise = lambda margin: 0.
        line.run(2.); self.assertTrue(line.policy._fresh_look)


class NetRateTests(unittest.TestCase):
    def net(self, rate=33600):
        net = NetRate(); net.moved(rate); net.look(0., 0, .4, rate - 2400)
        return net

    def test_a_burst_costs_one_round_trip(self):
        net = self.net()
        for i in range(1, 5): net.look(i / 20, 3, .4, 31200)
        self.assertAlmostEqual(net.lost, .4)

    def test_it_asks_once_the_losses_cost_more_than_a_step_down_and_up_again(self):
        # one loss in t seconds costs .4/t, the step 2400/33600
        def asks_after(every, seconds=2000.):
            net, now = self.net(), 0.
            net.exchange_seconds = EXCHANGE
            while now < seconds:
                now += every
                if net.look(now, 1, .4, 31200): return now
        self.assertIsNone(asks_after(.4 * 14 * 1.01))
        self.assertAlmostEqual(asks_after(.4 * 14 / 2), 2 * EXCHANGE / (1 / 14), delta=4.)      # twice the break-even
        self.assertLess(asks_after(.5), 4.)

    def test_a_long_good_time_is_no_credit_for_a_bad_one(self):
        net = self.net(); net.look(600., 0, .4, 31200)
        self.assertEqual(net.excess, 0.)

    def test_without_an_exchange_of_ours_it_takes_three_round_trips_for_one(self):
        net = self.net(); net.excess = 2.35
        self.assertFalse(net.look(.01, 0, .4, 31200)); net.excess = 2.45
        self.assertTrue(net.look(.02, 0, .4, 31200))

    def test_time_outside_data_mode_counts_for_nothing(self):
        net = self.net(); net.look(1., 1, .4, 31200); excess = net.excess
        net.pause(); net.look(50., 0, .4, 31200)
        self.assertEqual((net.excess, net.seconds), (excess, 1.))

    def test_a_new_rate_starts_from_nothing(self):
        net = self.net(); net.look(1., 1, .4, 31200); net.moved(31200)
        self.assertEqual((net.rate, net.seconds, net.lost, net.excess), (31200, 0., 0., 0.))

    def test_the_link_knows_the_round_trip_better_than_the_training(self):
        self.assertEqual(link_round_trip(NS(rtd_samples=2400), NS(_srtt=16800., rate=33600)), .5)
        self.assertEqual(link_round_trip(NS(rtd_samples=2400), NS(_srtt=None, rate=33600)), .3)
        self.assertIsNone(link_round_trip(NS(), None))

    def test_noise_damages_frames_where_little_is_in_hand(self):
        for rate in (4800, 9600, 33600):
            edge = 10 ** (-(LOSS_FREE_GAP_DB + needs(rate)) / 10)
            self.assertTrue(noise_damages_frames(1.01 * edge, rate, BAUD))
            self.assertFalse(noise_damages_frames(.99 * edge, rate, BAUD))
            self.assertTrue(noise_damages_frames(math.inf, rate, BAUD))
            self.assertFalse(noise_damages_frames(0., rate, BAUD))
        self.assertTrue(noise_damages_frames(nmse_for(33600), 33600, BAUD))     # what B1 asks for is not loss-free


if __name__ == '__main__':
    unittest.main()
