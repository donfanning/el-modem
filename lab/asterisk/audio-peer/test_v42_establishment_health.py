"""Confirmed V.42 establishment stays protocol-owned and recovers; raw only when the peer's own line has left LAPM."""
import itertools
import random
import unittest
from test_v42_layer import BitEngine, pump
from v42_detect import ADP_ARM_BITS, adp_bits, odp_bits
from v42_lapm import N400
from call_ladder import CallLadder


FLAG = [0, 1, 1, 1, 1, 1, 1, 0]


class HealthEngine(BitEngine):
    v42_physical_establishment_recovery = True

    def __init__(self, rate=33600):
        super().__init__(rate)
        self._call_ladder = CallLadder()


class EstablishmentHealthTests(unittest.TestCase):
    def test_v90_rearm_preserves_original_queue_parser_and_role_constraints(self):
        from v90_lapm import V90LapmLink
        caller = V90LapmLink(rate=33600, calling_party=True, detect=False)
        caller.read_tx_bits(200)
        link = caller._v42
        self.assertGreater(link._xid_sent, 0)
        link._tries = 5
        parser, queued = link._hdlc, list(link._tx)
        self.assertTrue(queued)
        self.assertTrue(caller.v42_restart_establishment())
        self.assertIs(link._hdlc, parser)
        self.assertEqual(list(link._tx), queued)
        self.assertEqual(link._tries, 0)
        link.state = 'down'
        self.assertFalse(caller.v42_restart_establishment())
        self.assertEqual(link.state, 'down')
        answerer = V90LapmLink(rate=33600, calling_party=False, detect=False)
        self.assertFalse(answerer.v42_restart_establishment())

    def test_physical_restart_uses_the_existing_startup_preamble_pacing(self):
        from v42_lapm import V42Link
        startup = V42Link(True, detect=False, bit_rate=33600)
        startup.bits_sent = 1234
        startup._begin_protocol()
        recovery = V42Link(True, detect=False, bit_rate=33600)
        recovery.bits_sent = startup.bits_sent
        recovery.adp_seen = True
        self.assertTrue(recovery.restart_establishment(physical_recovery=True))
        self.assertEqual(recovery._establish_at, startup._establish_at)
        self.assertEqual(startup._establish_at - startup.bits_sent, 20 * 8)

    def confirmed(self, rate=33600):
        a = HealthEngine(rate)
        a.v42_detect_extra_seconds = 1.5035
        a.v42_rtt_hint_seconds = .5035
        a.start_v42(True, rate=rate, detect=True, frame_size=128)
        a.v42_tx_bits(ADP_ARM_BITS + 10)
        a.v42_rx_bits(adp_bits(repeats=10))
        self.assertTrue(a._v42.adp_seen)
        self.assertFalse(a._v42_direct)
        return a

    # No 16 back-to-back flags, 0.70 ones: neither LAPM idle, nor noise, nor above the LAPM maximum. Unclassified.
    UNCLASSIFIED = [1, 1, 1, 0, 1, 1, 1, 0, 1, 0] * 34

    def drive(self, a, seconds=25, flags=False, stream=None):
        """Drive establishment; the peer sends ``stream`` (or flags, or the unclassified pattern) back."""
        for _ in range(int(seconds * a.bit_rate / 336)):
            a.v42_tx_bits(336)
            if stream is not None:
                a.v42_rx_bits(stream(336))
            else:
                a.v42_rx_bits((FLAG * 42) if flags else self.UNCLASSIFIED[:336])
            if a._v42_establishment_request is not None or a.v42_mode != 'detect':
                break

    def test_bits_taken_together_are_those_taken_one_by_one(self):
        """While establishing, the bits that wait in the link go without a check each: same bits, same end.

        Without a detection phase (V.8 agreed on V.42) the ADP comes after the first block: it was missed where that
        block went past the bit from which an ADP counts (2026-12-31)."""
        for detect, calling, flags in itertools.product((True, False), repeat=3):
            seen = []
            for together in (True, False):
                a = HealthEngine(4800)
                a.start_v42(calling, rate=4800, detect=detect, frame_size=128)
                sent, checks, check = [], [], a._v42_check
                a._v42_check = lambda: checks.append(1) or check()
                if not together:
                    a._v42_same_answer = lambda link, limit: []
                for block in range(400):
                    sent += a.v42_tx_bits((79, 336, 641)[block % 3])
                    if block == (3 if detect else 0):
                        a.v42_rx_bits(adp_bits(repeats=10) if calling else [1] * 40)
                    a.v42_rx_bits(FLAG * 42 if flags else self.UNCLASSIFIED[:336])
                link = a._v42
                seen.append((sent, a.v42_mode, a._v42_bits, link.bits_sent, link.state, link.stats, link._tries,
                             a._v42_adp_armed, a._v42_peer_confirmed, a._v42_establishment_request))
                seen.append(len(checks))
            self.assertTrue(seen[0] == seen[2], (detect, calling, flags))      # a diff of the bits would take minutes
            if calling:
                self.assertLess(seen[1], seen[3] / 1.5)

    def test_unclassified_stream_passes_old_raw_deadline_then_requests_one_recovery(self):
        a = self.confirmed()
        a.v42_feed_bytes(b'keep across training')
        self.drive(a)
        evidence = a.v42_take_establishment_recovery()
        self.assertIsNotNone(evidence)
        self.assertTrue(evidence['adp_seen'])
        self.assertGreater(evidence['tries'], N400)
        self.assertGreater(evidence['tx_line_bits'], 633989)
        self.assertEqual(a.v42_mode, 'detect')
        self.assertIsNone(a.v42_take_establishment_recovery())
        a.v42_tx_bits(3360)
        self.assertIsNone(a.v42_take_establishment_recovery())
        self.assertEqual(bytes(a._v42_hold), b'keep across training')
        self.assertEqual(a._call_ladder.counts['retransmit'], a._v42.stats['t401_expiries'])

    def test_adp_plus_flags_also_requests_bounded_recovery(self):
        a = self.confirmed()
        self.drive(a, flags=True)
        self.assertTrue(a.v42_take_establishment_recovery()['peer_flag_fill'])
        self.assertEqual(a.v42_mode, 'detect')

    def test_slow_answer_before_protocol_exhaustion_does_not_escalate(self):
        a, b = HealthEngine(), HealthEngine()
        a.start_v42(True, rate=33600)
        b.start_v42(False, rate=33600)
        receive = b._v42._on_frame
        b._v42._on_frame = lambda frame: receive(frame) if a._v42.stats['t401_expiries'] >= 2 else None
        pump(a, b, 33600 * 6)
        self.assertEqual((a.v42_mode, b.v42_mode), ('lapm', 'lapm'))
        self.assertIsNone(a.v42_take_establishment_recovery())

    def test_success_keeps_exact_queued_data_and_does_not_escalate(self):
        a, b = HealthEngine(9600), HealthEngine(9600)
        a.start_v42(True, rate=9600); b.start_v42(False, rate=9600)
        payload = bytes(range(256))
        a.v42_feed_bytes(payload)
        pump(a, b, 9600 * 4)
        self.assertEqual(b.out, payload)
        self.assertEqual(a.v42_mode, 'lapm')
        self.assertIsNone(a.v42_take_establishment_recovery())

    def test_no_adp_legacy_fallback_is_unchanged(self):
        a = HealthEngine(9600); a.start_v42(True, rate=9600)
        self.drive(a, seconds=6, stream=lambda n: [1] * n)
        self.assertEqual(a.v42_mode, 'failed')
        self.assertIsNone(a.v42_take_establishment_recovery())

    def test_owner_without_retrain_support_fails_closed_after_confirmation(self):
        a = self.confirmed(); a.v42_physical_establishment_recovery = False
        self.drive(a)
        self.assertEqual(a.v42_mode, 'lost')
        self.assertIsNone(a.v42_take_establishment_recovery())

    def test_physical_completion_rearms_down_link_and_new_episode(self):
        a = self.confirmed(); self.drive(a)
        a.v42_take_establishment_recovery()
        self.assertTrue(a.v42_restart_establishment())
        self.assertEqual(a._v42._tries, 0)
        self.assertEqual(a._v42.state, 'idle')
        self.assertEqual(a._v42_establishment_episode, 1)
        self.drive(a)
        self.assertEqual(a.v42_take_establishment_recovery()['episode'], 1)

    def test_flag_only_confirmation_survives_physical_parser_reset(self):
        a = HealthEngine(); a.start_v42(True, detect=False, rate=33600)
        self.drive(a, flags=True)
        self.assertIsNotNone(a.v42_take_establishment_recovery())
        self.assertFalse(a._v42.adp_seen)
        self.assertTrue(a.v42_restart_establishment())
        self.assertFalse(a._v42.peer_flag_fill)   # new physical stream, new HDLC parser
        self.drive(a, flags=False)
        self.assertIsNotNone(a.v42_take_establishment_recovery())
        self.assertEqual(a.v42_mode, 'detect')

    def test_passive_answerer_uses_its_existing_bound_and_rearms(self):
        a = HealthEngine(); a.start_v42(False, detect=False, rate=33600)
        self.drive(a, flags=True)
        self.assertIsNotNone(a.v42_take_establishment_recovery())
        self.assertTrue(a.v42_restart_establishment())
        self.assertEqual(a._v42.state, 'idle')
        self.assertIsNone(a._v42._t401_at)

    def test_passive_answerer_waiting_for_flags_after_odp_also_recovers(self):
        a = HealthEngine(); a.start_v42(False, detect=True, rate=33600)
        a.v42_rx_bits(odp_bits(repeats=10))
        self.assertTrue(a._v42.adp_seen)
        self.drive(a, stream=lambda n: [1] * n)
        self.assertIsNotNone(a.v42_take_establishment_recovery())
        self.assertTrue(a.v42_restart_establishment())
        self.assertEqual(a._v42._phase, 'protocol')


def async_text(text: bytes, idle_bits: int):
    """A start-stop peer in non-error-correcting mode: characters, then mark idle."""
    bits = []
    for v in text:
        bits += [0] + [(v >> i) & 1 for i in range(8)] + [1]
    return bits + [1] * idle_bits


class PeerLeftV42Tests(unittest.TestCase):
    """ADP seen, our flags and XID/SABME unanswered: classify what the peer itself sends (Party Bowl 2026-12-11).

    V.42 8.1.5: an LAPM peer fills between frames with flags; zero insertion keeps any LAPM stream at or under 5/6
    ones. 7.2.1.3: a waiting answerer leaves mark idle when our continuous flags arrive. So, once a T401 round (our
    measured SRTT + 4 RTTVAR) has passed, a window above 5/6 ones is a peer that has left V.42."""

    UNCLASSIFIED = EstablishmentHealthTests.UNCLASSIFIED
    confirmed = EstablishmentHealthTests.confirmed
    drive = EstablishmentHealthTests.drive

    def window_bits(self, a):
        return a._v42._t401_effective_bits()

    def test_adp_then_mark_idle_falls_back_within_two_t401_rounds(self):
        a = self.confirmed()
        a.v42_feed_bytes(b'held for the peer')
        start = a._v42_bits
        self.drive(a, stream=lambda n: [1] * n)
        self.assertEqual(a.v42_mode, 'failed')
        self.assertIsNone(a.v42_take_establishment_recovery())
        evidence = a._v42_peer_left
        self.assertEqual(evidence['ones'], 1.0)
        self.assertGreaterEqual(evidence['rx_bits'], self.window_bits(a))
        # First T401 round, then one T401 window of received bits (plus the startup preamble and a drive group).
        self.assertLess(a._v42_bits - start, 3 * self.window_bits(a))
        self.assertEqual(a._call_ladder.counts['renegotiate'], 1)
        self.assertEqual(a._call_ladder.history[-1]['action'], 'non-error-correcting fallback')
        from v42_layer import _Framer
        sent = [a.v42_tx_bit() for _ in range(2000)]
        self.assertIn(b'held for the peer', _Framer().push(sent))

    def test_adp_then_async_prompt_with_idle_falls_back_and_delivers_later_text(self):
        a = self.confirmed()
        pattern = async_text(b'Press RETURN\r\n', 40000)
        position = [0]

        def stream(n):
            out = [pattern[(position[0] + i) % len(pattern)] for i in range(n)]
            position[0] += n
            return out
        self.drive(a, stream=stream)
        self.assertEqual(a.v42_mode, 'failed')
        self.assertGreater(a._v42_peer_left['ones'], a.LAPM_MAX_ONES)
        self.assertEqual(a.v42_rx_bits([1] * 20 + async_text(b'login: ', 20)), b'login: ')

    def test_adp_then_flag_idle_keeps_protocol_recovery_never_raw(self):
        a = self.confirmed()
        self.drive(a, flags=True)
        self.assertIsNone(a._v42_peer_left)
        self.assertTrue(a.v42_take_establishment_recovery()['peer_flag_fill'])
        self.assertEqual(a.v42_mode, 'detect')

    def test_adp_then_noise_retrains_through_receive_lost_not_fallback(self):
        a = self.confirmed()
        rng = random.Random(7)
        reason = None
        for _ in range(int(25 * a.bit_rate / 336)):
            a.v42_tx_bits(336)
            a.v42_rx_bits([rng.getrandbits(1) for _ in range(336)])
            reason = a.v42_receive_lost()
            if reason or a.v42_mode != 'detect':
                break
        self.assertEqual(a.v42_mode, 'detect')
        self.assertIsNone(a._v42_peer_left)
        self.assertIn('receive path lost', reason)
        self.assertGreaterEqual(a._v42.stats['t401_expiries'], a.RX_LOST_T401)
        self.assertLessEqual(a._v42.stats['t401_expiries'], N400)

    def run_until_judged(self, a, stream):
        reason = None
        for _ in range(int(25 * a.bit_rate / 336)):
            a.v42_tx_bits(336)
            a.v42_rx_bits(stream(336))
            reason = a.v42_receive_lost()
            if reason or a.v42_mode != 'detect':
                break
        return reason

    @staticmethod
    def looping(pattern):
        position = [0]

        def stream(n):
            out = [pattern[(position[0] + i) % len(pattern)] for i in range(n)]
            position[0] += n
            return out
        return stream

    BANNER = (b"\x1b[2J\x1b[HWildcat! Interactive Net Server\r\n"
              b"Welcome to the BBS. Enter your first name: ") * 4

    def test_adp_then_dense_banner_falls_back_instead_of_retraining(self):
        """Wizard's Rainbow 2026-12-14: after ADP the peer sent its banner as 8N1 text. Dense text is about half
        ones, inside the receive-lost noise band; its stop bits show it is start-stop data, so fall back (7.2.2)."""
        a = self.confirmed()
        pattern = async_text(self.BANNER, 30)
        self.assertLess(abs(sum(pattern) / len(pattern) - 0.5), 0.1)        # inside RX_LOST_ONES
        reason = self.run_until_judged(a, self.looping(pattern))
        self.assertIsNone(reason)
        self.assertEqual(a.v42_mode, 'failed')
        e = a._v42_peer_left
        self.assertEqual(e['kind'], 'start-stop')
        self.assertGreaterEqual(e['z'], a.START_STOP_Z)
        self.assertEqual(a._call_ladder.history[-1]['action'], 'non-error-correcting fallback')
        self.assertEqual(a.v42_rx_bits([1] * 20 + async_text(b'login: ', 20)), b'login: ')

    def test_dense_banner_with_line_errors_still_falls_back(self):
        a = self.confirmed()
        rng = random.Random(3)
        clean = async_text(self.BANNER, 30)
        noisy = [b ^ (rng.random() < 0.02) for b in clean]                # 2 % bit errors
        self.assertIsNone(self.run_until_judged(a, self.looping(noisy)))
        self.assertEqual(a._v42_peer_left['kind'], 'start-stop')

    def test_text_with_idle_above_the_noise_band_falls_back(self):
        """Wizard's retrain epoch replayed with echo corrected is 0.71 ones (bursts with idle). That is
        above the receive-lost band, so the framing judgement must come before the band gate."""
        a = self.confirmed()
        pattern = async_text(self.BANNER, 0) + [1] * 2600
        self.assertGreater(sum(pattern) / len(pattern), a.RX_LOST_ONES[1])
        self.assertLess(sum(pattern) / len(pattern), a.LAPM_MAX_ONES)
        self.assertIsNone(self.run_until_judged(a, self.looping(pattern)))
        self.assertEqual(a.v42_mode, 'failed')
        self.assertEqual(a._v42_peer_left['kind'], 'start-stop')

    def test_biased_noise_still_retrains(self):
        """Independent bits at 0.56 ones scored z 6.4 against a half null. Against the stream's own
        ones probability they score near zero, so this is still a receive path decoding noise."""
        a = self.confirmed()
        rng = random.Random(1)
        reason = self.run_until_judged(a, lambda n: [int(rng.random() < 0.56) for _ in range(n)])
        self.assertIn('receive path lost', reason)
        self.assertIsNone(a._v42_peer_left)
        self.assertEqual(a.v42_mode, 'detect')

    def test_start_stop_tally_separates_text_from_unframed_streams(self):
        from v42_layer import _StartStopTally
        rng = random.Random(11)
        flag = [0, 1, 1, 1, 1, 1, 1, 0]
        lapm = []
        for _ in range(200):
            run = 0
            lapm += flag * rng.randint(1, 4)
            for _ in range(rng.randint(32, 1000)):      # frame content with zero insertion
                b = rng.getrandbits(1)
                lapm.append(b)
                run = run + 1 if b else 0
                if run == 5:
                    lapm.append(0)
                    run = 0
        unframed = {
            'noise 0.50': [rng.getrandbits(1) for _ in range(44000)],
            'noise 0.56': [int(rng.random() < 0.56) for _ in range(44000)],
            'noise 0.44': [int(rng.random() < 0.44) for _ in range(44000)],
            'HDLC flags': flag * 6000,
            'LAPM frames and flags': lapm,
            'marks with 1 % errors': [int(rng.random() > 0.01) for _ in range(60000)],
        }
        framed = {
            'text 8N1': async_text(self.BANNER, 0) * 4,
            'text 8N1 with idle': (async_text(self.BANNER, 0) + [1] * 2600) * 4,
            'text 7E1': [b for v in self.BANNER * 4 for b in
                         [0] + [(v >> i) & 1 for i in range(7)] + [bin(v & 0x7F).count('1') % 2, 1]],
        }
        for name, bits in {**unframed, **framed}.items():
            tally = _StartStopTally()
            tally.push(bits)
            with self.subTest(name):
                if name in unframed:
                    self.assertLess(tally.z(), 4, (tally.frames, tally.framed, tally.ones / tally.bits))
                else:
                    self.assertGreater(tally.framed / tally.frames, 0.99)
                    self.assertGreater(tally.z(), 2 * 5)

    def test_tally_restarts_with_the_physical_stream(self):
        a = self.confirmed()
        a.v42_rx_bits(async_text(self.BANNER, 0))
        self.assertGreater(a._v42_rx_start_stop.frames, 0)
        self.assertTrue(a.v42_restart_establishment())
        self.assertEqual(a._v42_rx_start_stop.frames, 0)

    def test_marks_before_the_first_t401_round_are_not_judged(self):
        """A peer still turning around after our first frame is not judged: evidence starts after one T401."""
        a = self.confirmed()
        while a._v42._tries == 0:
            a.v42_tx_bits(336)
            a.v42_rx_bits([1] * 336)
        self.assertIsNone(a._v42_peer_left)
        self.drive(a, flags=True)
        self.assertIsNone(a._v42_peer_left)
        self.assertEqual(a.v42_mode, 'detect')

    def test_owner_without_retrain_support_still_falls_back_on_mark_idle(self):
        a = self.confirmed(); a.v42_physical_establishment_recovery = False
        self.drive(a, stream=lambda n: [1] * n)
        self.assertEqual(a.v42_mode, 'failed')

    def test_v8_direct_lapm_with_mark_idle_is_unchanged(self):
        """Without an ADP the classifier does not act (V.8-agreed LAPM keeps its existing recovery)."""
        a = HealthEngine(); a.start_v42(True, detect=False, rate=33600)
        self.drive(a, stream=lambda n: [1] * n)
        self.assertIsNone(a._v42_peer_left)


class DelayedReceiveTests(unittest.TestCase):
    """The evidence window is placed in receive-stream position, calibrated by the ODP/ADP exchange, so a receive
    backlog (0.5-0.8 s live at data start, 2026-12-11) delays when we judge, never what we judge (Codex 1244)."""
    RATE = 33600
    RTT = 16800                                      # 0.5 s round trip, in line bits

    def run_backlog(self, backlog_bits, peer_flags_after_slack_fraction=None):
        a = HealthEngine(self.RATE)
        a.v42_detect_extra_seconds = 1.5 + backlog_bits / self.RATE
        a.v42_rtt_hint_seconds = self.RTT / self.RATE
        a.start_v42(True, rate=self.RATE, detect=True, frame_size=128)
        adp = adp_bits(repeats=12)
        adp_at = max(self.RTT, ADP_ARM_BITS + 10)     # the peer's answer to the ODP we start at transmit bit 0
        state = dict(flags_at=None)

        def wire(r):
            if r < adp_at:
                return 1
            if r < adp_at + len(adp):
                return adp[r - adp_at]
            link = a._v42
            started = getattr(link, 'protocol_started_at', None)
            if peer_flags_after_slack_fraction is not None and started is not None and state['flags_at'] is None:
                # A slow but valid V.42 answerer: it reacts to our flags later than it reacted to our ODP, by a part
                # of the 4 RTTVAR slack.
                state['flags_at'] = adp_at + started + int(peer_flags_after_slack_fraction * 4 * link._rttvar)
            if state['flags_at'] is None or r < state['flags_at']:
                return 1
            return (0, 1, 1, 1, 1, 1, 1, 0)[(r - state['flags_at']) % 8]

        sent = received = 0
        for _ in range(int(30 * self.RATE / 336)):
            a.v42_tx_bits(336); sent += 336
            target = max(0, sent - backlog_bits)       # our receiver is backlog_bits behind the line
            if target > received:
                a.v42_rx_bits([wire(r) for r in range(received, target)])
                received = target
            if a.v42_mode != 'detect' or a._v42_establishment_request is not None or a._v42.peer_flag_fill:
                break
        return a, state, received

    def test_slow_valid_answer_inside_the_slack_is_never_judged_left_at_any_backlog(self):
        for backlog in (0, int(0.8 * self.RATE), int(1.6 * self.RATE)):
            with self.subTest(backlog_s=backlog / self.RATE):
                a, state, _ = self.run_backlog(backlog, peer_flags_after_slack_fraction=0.9)
                self.assertTrue(a._v42.adp_seen)
                self.assertIsNone(a._v42_peer_left)
                self.assertEqual(a.v42_mode, 'detect')
                self.assertTrue(a._v42.peer_flag_fill)

    def test_peer_that_left_falls_back_at_any_backlog_and_only_after_the_due_position(self):
        for backlog in (0, int(0.8 * self.RATE), int(1.6 * self.RATE)):
            with self.subTest(backlog_s=backlog / self.RATE):
                a, _, received = self.run_backlog(backlog)
                self.assertEqual(a.v42_mode, 'failed')
                e = a._v42_peer_left
                self.assertGreaterEqual(e['first_rx_index'], e['due_rx_index'])
                self.assertGreaterEqual(e['due_rx_index'],
                                        a._v42_adp_rx_index + a._v42.protocol_started_at)
                self.assertGreaterEqual(received, e['due_rx_index'] + e['rx_bits'])
