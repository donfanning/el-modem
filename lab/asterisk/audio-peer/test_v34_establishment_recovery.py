"""Native owner budgets, physical rearm, and paired PCM establishment recovery."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from v42_detect import ADP_ARM_BITS, adp_bits
from v34_modem import V34Modem
from v34_answer_modem import V34AnswerModem

# A received stream no classifier can place: no flag fill, 0.70 ones (neither noise nor above the LAPM maximum).
# Mark idle after an ADP is evidence the peer left V.42 and now falls back (test_v42_establishment_health), so the
# physical-recovery mechanics here are driven by an unclassified stream.
UNCLASSIFIED = [1, 1, 1, 0, 1, 1, 1, 0, 1, 0] * 34


class NativeEstablishmentRecoveryTests(unittest.TestCase):
    def test_repeated_failed_episodes_consume_budget_then_report_no_carrier(self):
        from modem_dce import OnlineAudioSession, AtDce
        for cls, name, calling in ((V34Modem, 'caller', True),
                                   (V34AnswerModem, 'answerer', False)):
            with self.subTest(role=name), patch.dict(os.environ, {'V34_CALLER_RETRAIN':'0'}):
                m = cls(with_v8=False)
                m.state = 'data'; m.bit_rate = 33600
                getattr(m, name).info0c = dict(rate3429=1)
                m.start_v42(calling, rate=33600, detect=calling)
                if calling:
                    m.v42_tx_bits(ADP_ARM_BITS + 10)
                    m.v42_rx_bits(adp_bits(repeats=10))
                m.v42_feed_bytes(b'keep through every episode')
                episodes = []
                for attempt in range(m.RETRAIN_MAX + 1):
                    for _ in range(3000):
                        m.v42_tx_bits(336)
                        m.v42_rx_bits(UNCLASSIFIED[:336] if calling else [0,1,1,1,1,1,1,0] * 42)
                        if m._v42_establishment_request is not None:break
                    self.assertIsNotNone(m._v42_establishment_request)
                    episodes.append(m._v42_establishment_request['episode'])
                    self.assertTrue(m.v42_recover_establishment())
                    if attempt == m.RETRAIN_MAX:break
                    self.assertTrue(m._retraining)
                    self.assertEqual(m._retrain_budget.used, attempt + 1)
                    # Drive the real owner's completion/rearm branch; PHY
                    # completion itself is covered by the paired PCM case.
                    setattr(m, name, SimpleNamespace(rx=lambda x:None, events=[],
                        failed_reason=None, answerer_retrain=False, lost_too_long=False,
                        stage='data', _rx_state=object(), data_rate=33600,
                        rx_rate=33600, info0c=dict(rate3429=1)))
                    m.feed_pcm(bytes(320))
                    self.assertFalse(m._retraining)
                    self.assertIsNone(m._v42_establishment_request)
                self.assertEqual(episodes, list(range(m.RETRAIN_MAX + 1)))
                self.assertEqual(m._retrain_budget.used, m.RETRAIN_MAX)
                self.assertEqual(m._retrain_counts['local_started'], m.RETRAIN_MAX)
                self.assertEqual(m._retrain_counts['completed'], m.RETRAIN_MAX)
                self.assertEqual(m.state, 'failed')
                self.assertEqual(m.v42_mode, 'lost')
                self.assertEqual(bytes(m._v42_hold), b'keep through every episode')
                session = object.__new__(OnlineAudioSession); session._v22 = m
                dce = AtDce(dial=lambda number: not session.link_lost)
                dce.feed(b'ATE0\r')
                self.assertEqual(dce.feed(b'ATD123\r'), b'\r\nNO CARRIER\r\n')

    def exhaust(self, m):
        m.state = 'data'; m.bit_rate = 33600
        m.start_v42(True, rate=33600)
        m.v42_tx_bits(ADP_ARM_BITS + 10); m.v42_rx_bits(adp_bits(repeats=10))
        m.v42_feed_bytes(b'held DTE')
        for _ in range(3000):
            m.v42_tx_bits(336); m.v42_rx_bits(UNCLASSIFIED[:336])
            if m._v42_establishment_request is not None:break
        self.assertIsNotNone(m._v42_establishment_request)

    def test_both_native_owners_take_one_budgeted_action(self):
        for cls in (V34Modem, V34AnswerModem):
            with self.subTest(role=cls.__name__):
                m = cls(with_v8=False)
                if cls is V34AnswerModem:m.answerer.info0c = dict(rate3429=1)
                self.exhaust(m)
                self.assertTrue(m.v42_recover_establishment())
                self.assertTrue(m._retraining)
                self.assertFalse(m.v42_recover_establishment())
                self.assertEqual(m._retrain_budget.used, 1)
                self.assertEqual(bytes(m._v42_hold), b'held DTE')
                rungs = [x['rung'] for x in m._ladder.report()['history']]
                self.assertEqual(rungs[-2:], ['renegotiate', 'retrain'])
                self.assertIn('retransmit', rungs)

    def test_exhausted_budget_and_failed_retrain_do_not_become_raw_connect(self):
        from modem_dce import OnlineAudioSession, AtDce
        for cls in (V34Modem, V34AnswerModem):
            with self.subTest(role=cls.__name__):
                m = cls(with_v8=False)
                if cls is V34AnswerModem:m.answerer.info0c = dict(rate3429=1)
                self.exhaust(m); m._retrain_budget.used = m.RETRAIN_MAX
                m.v42_recover_establishment()
                self.assertEqual(m.state, 'failed')
                self.assertEqual(m.v42_mode, 'lost')
                self.assertEqual(bytes(m._v42_hold), b'held DTE')
                session = object.__new__(OnlineAudioSession); session._v22 = m
                self.assertTrue(session.link_lost)
                dce = AtDce(dial=lambda number: not session.link_lost)
                dce.feed(b'ATE0\r')
                self.assertEqual(dce.feed(b'ATD123\r'), b'\r\nNO CARRIER\r\n')

    def test_physical_retrain_failure_fails_closed_with_held_dte(self):
        m = V34Modem(with_v8=False); self.exhaust(m)
        m.v42_recover_establishment(); m._fail('retrain timed out')
        self.assertEqual(m.v42_mode, 'lost')
        self.assertEqual(bytes(m._v42_hold), b'held DTE')

    def test_paired_pcm_peer_ignores_establishment_until_one_retrain(self):
        with patch.dict(os.environ, {'V34_CALLER_RETRAIN':'1', 'V34_ANSWERER_RETRAIN':'1'}):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            up = bytes((73*i + 19) & 255 for i in range(2048))
            down = bytes((151*i + 7) & 255 for i in range(2048))
            got_up, got_down, started = bytearray(), bytearray(), set()
            ignored = []
            def pcm(x):return np.clip(np.rint(x), -32768, 32767).astype('<i2').tobytes()
            for _ in range(90 * 50):
                ctx, atx = caller.tx_samples(160), answerer.tx_samples(160)
                got_up.extend(answerer.feed_pcm(pcm(ctx)))
                got_down.extend(caller.feed_pcm(pcm(atx)))
                for name, m, calling, payload in [('c',caller,True,up),('a',answerer,False,down)]:
                    if m.connected and name not in started:
                        started.add(name)
                        # Faulty peer remains silent through its ordinary passive
                        # deadline. Only the DUT's normal retry/retrain bound acts.
                        opts = {} if calling else {'establish_seconds':120}
                        m.start_v42(calling, rate=m.bit_rate, frame_size=128, **opts)
                        m.feed_bytes(payload)
                        if not calling:
                            original = m._v42._on_frame
                            def receive(frame):
                                if caller._retrains == 0:ignored.append(bytes(frame))
                                else:original(frame)
                            m._v42._on_frame = receive
                if caller.failed_reason or answerer.failed_reason:break
                if got_up == up and got_down == down:break
            self.assertTrue(ignored)
            self.assertEqual(caller._retrain_counts['local_started'], 1, caller.events[-15:])
            self.assertEqual(caller._retrain_counts['completed'], 1, caller.events[-15:])
            self.assertEqual((caller.v42_mode,answerer.v42_mode), ('lapm','lapm'), (caller.events[-10:],answerer.events[-10:]))
            self.assertEqual(got_up, up)
            self.assertEqual(got_down, down)


PRODUCT_V34 = {'V34_CALLER_RETRAIN': '1', 'V34_ANSWERER_RETRAIN': '1', 'V34_CONNECTED_RATE': '1'}


def pcm(x):
    return np.clip(np.rint(x), -32768, 32767).astype('<i2').tobytes()


class PeerLeftV42PairedTests(unittest.TestCase):
    """An ADP-confirmed answerer that then idles in marks while our establishment goes unanswered (Party Bowl
    2026-12-11 and 2026-12-12). Marks are ambiguous: a peer that left V.42 sends them, and so does one that cannot
    decode our frames. Once per call the caller asks the peer to restate its receive rate (V.34 11.6); only if the
    marks persist after that does it fall back to non-error-correcting operation."""

    def run_pair(self, *, answerer_ready, seconds=90, on_recovery=None, after_fallback=None, stop=None):
        """Caller with V.42; the answerer sends an ADP, then marks until ``answerer_ready(caller)``, when it starts
        V.42 itself (protocol phase). Returns the modems and the byte streams each side delivered."""
        with patch.dict(os.environ, PRODUCT_V34):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            got_up, got_down = bytearray(), bytearray()
            state = dict(started=False, adp=False, answering=False, fallback_up=None, recovery_up=None)
            for _ in range(seconds * 50):
                ctx, atx = caller.tx_samples(160), answerer.tx_samples(160)
                got_up.extend(answerer.feed_pcm(pcm(ctx)))
                got_down.extend(caller.feed_pcm(pcm(atx)))
                if caller.connected and answerer.connected and not state['started']:
                    state['started'] = True
                    caller.start_v42(True, rate=caller.bit_rate, frame_size=128)
                if state['started'] and not state['adp'] and caller._v42_adp_armed:
                    state['adp'] = True               # the answerer heard our ODP: ADP, then mark idle
                    answerer._plain_bits.extend(adp_bits(repeats=12))
                if (state['adp'] and not state['answering'] and caller.v42_mode == 'detect'
                        and answerer_ready(caller) and not answerer._retraining):
                    state['answering'] = True
                    answerer.start_v42(False, rate=answerer.bit_rate, frame_size=128, detect=False)
                if caller._v42_left_recovery_used and state['recovery_up'] is None:
                    state['recovery_up'] = bytes(got_up)
                    if on_recovery:
                        on_recovery(caller, answerer)
                if caller.v42_mode == 'failed' and state['fallback_up'] is None:
                    state['fallback_up'] = bytes(got_up)
                    if after_fallback:
                        after_fallback(caller, answerer)
                if caller.failed_reason or answerer.failed_reason:
                    break
                if stop is not None and stop(caller, answerer, got_up, got_down):
                    break
            return caller, answerer, got_up, got_down, state

    def exchanges(self, modem):
        rate = getattr(modem.caller, '_connected_rate', None)
        return list(getattr(rate, 'completed', []) or [])

    def test_non_ec_peer_falls_back_after_one_rate_exchange_and_carries_text(self):
        banner, keys = b'Welcome to the BBS\r\nlogin: ', b'guest\r'
        caller, answerer, up, down, state = self.run_pair(
            answerer_ready=lambda c: False,
            on_recovery=lambda c, a: c.feed_bytes(keys),      # typed while V.42 is unresolved: held until fallback
            after_fallback=lambda c, a: a.feed_bytes(banner),
            stop=lambda c, a, u, d: d.endswith(banner) and u.endswith(keys))
        self.assertEqual(caller.v42_mode, 'failed', caller.events[-15:])
        self.assertIn('ADP peer idles in marks', ' '.join(str(e) for e in caller.events))
        self.assertGreaterEqual(len(self.exchanges(caller)), 1, caller.events[-15:])
        self.assertEqual(caller._retrain_counts['local_started'], 0, caller.events[-15:])
        self.assertFalse(keys in state['fallback_up'], 'DTE data went out raw before the fallback')
        self.assertTrue(up.endswith(keys), bytes(up[-60:]))
        self.assertTrue(down.endswith(banner), bytes(down[-60:]))
        self.assertIsNotNone(caller._v42_peer_left)
        self.assertGreater(caller._v42_peer_left['ones'], caller.LAPM_MAX_ONES)
        self.assertEqual(caller._v42_establishment_episode, 1)

    def test_peer_that_cannot_decode_our_rate_establishes_after_it_lowers_caller_to_answerer(self):
        """The peer's receiver cannot take our 33600: it idles in marks, and in the rate exchange its MP limits
        caller-to-answerer to 28800 (as Party Bowl's did). At that rate it decodes us and answers: LAPM, no retrain,
        no fallback."""
        import v34_rate_live
        original = v34_rate_live.ConnectedRate._offer_measured

        def peer_limit(rate_self, local, *args, **kwargs):
            original(rate_self, local, *args, **kwargs)
            if rate_self.role == 'answer':
                local['max_c2a'] = min(local['max_c2a'], 12)
        with patch.object(v34_rate_live.ConnectedRate, '_offer_measured', peer_limit):
            caller, answerer, up, down, state = self.run_pair(
                answerer_ready=lambda c: c.bit_rate <= 28800,
                stop=lambda c, a, u, d: c.v42_mode == a.v42_mode == 'lapm')
        self.assertEqual(caller.v42_mode, 'lapm', caller.events[-15:])
        self.assertEqual(answerer.v42_mode, 'lapm', answerer.events[-15:])
        self.assertEqual(caller.bit_rate, 28800)
        self.assertEqual(caller._retrain_counts['local_started'], 0, caller.events[-15:])
        self.assertIn('ADP peer idles in marks', ' '.join(str(e) for e in caller.events))
        self.assertNotIn('falling back to non-error-correcting', ' '.join(str(e) for e in caller.events))

    def test_late_v42_peer_in_flags_is_not_renegotiated(self):
        """A V.42 answerer that idles in flags but ignores our first frames is running LAPM: no rate exchange,
        no fallback; it establishes once it answers."""
        ignored = []
        with patch.dict(os.environ, PRODUCT_V34):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            started = set()
            for _ in range(60 * 50):
                ctx, atx = caller.tx_samples(160), answerer.tx_samples(160)
                answerer.feed_pcm(pcm(ctx)); caller.feed_pcm(pcm(atx))
                for name, m, calling in (('c', caller, True), ('a', answerer, False)):
                    if m.connected and name not in started:
                        started.add(name)
                        m.start_v42(calling, rate=m.bit_rate, frame_size=128,
                                    **({} if calling else {'establish_seconds': 120}))
                        if not calling:
                            original = m._v42._on_frame
                            t0 = m._v42_bits

                            def receive(frame, m=m, original=original, t0=t0):
                                if m._v42_bits - t0 < 2 * m.bit_rate:
                                    ignored.append(bytes(frame))      # two seconds of our frames go unheard
                                else:
                                    original(frame)
                            m._v42._on_frame = receive
                if caller.v42_mode == answerer.v42_mode == 'lapm':
                    break
                if caller.failed_reason or answerer.failed_reason:
                    break
        self.assertTrue(ignored)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ('lapm', 'lapm'), caller.events[-15:])
        text = ' '.join(str(e) for e in caller.events)
        self.assertNotIn('ADP peer idles in marks', text)
        self.assertNotIn('connected rate exchange started', text)

    def test_no_exchange_and_no_budget_fails_closed_without_raw(self):
        """When neither a rate exchange nor a retrain is available the call ends (NO CARRIER); held DTE data never
        goes out raw to a peer that has not yet shown it left V.42 twice."""
        with patch.dict(os.environ, PRODUCT_V34):
            m = V34Modem(with_v8=False)
        m.state = 'data'; m.bit_rate = 33600; m.rx_bit_rate = 33600
        m.start_v42(True, rate=33600)
        m.v42_tx_bits(ADP_ARM_BITS + 10); m.v42_rx_bits(adp_bits(repeats=10))
        m.v42_feed_bytes(b'held DTE')
        for _ in range(3000):
            m.v42_tx_bits(336); m.v42_rx_bits([1] * 336)
            if m._v42_left_recovery is not None:
                break
        self.assertIsNotNone(m._v42_left_recovery)
        self.assertNotEqual(m.v42_mode, 'failed')
        m._retrain_budget.used = m.RETRAIN_MAX
        with patch.object(V34Modem, 'request_rate_change', side_effect=RuntimeError('not in qualified data mode')):
            self.assertTrue(m.v42_recover_peer_left())
        self.assertEqual(m.state, 'failed')
        self.assertEqual(m.v42_mode, 'lost')
        self.assertEqual(bytes(m._v42_hold), b'held DTE')


class PeerRepeatsItsAdpTests(unittest.TestCase):
    """End of the Line 2026-12-26: V.8 agreed LAPM, so we began with flags; the board sent an ADP every second with
    flags between, five times, and then switched error control off for good. It answered nothing until the next rate
    exchange. ``Board`` does the same with an El-Modem's receiver, which starts to be heard when ``reads`` says so."""

    FLAG = [0, 1, 1, 1, 1, 1, 1, 0]

    class Board:
        def __init__(self, modem, reads, tries=5, first=0):
            self.modem, self.reads, self.tries = modem, reads, tries
            self.state, self.sent, self.next = 'adp', 0, first
            self.flag = 0

        def step(self, caller, samples, rate):
            m = self.modem
            if self.state != 'adp':
                return
            if self.reads(caller):
                self.state = 'v42'
                m._plain_bits.clear()
                m.start_v42(False, rate=m.bit_rate, frame_size=128, detect=False, establish_seconds=60)
                return
            if samples >= self.next:
                if self.sent == self.tries:
                    self.state = 'off'                       # error control off: marks for the rest of the call
                    m._plain_bits.clear()
                    return
                self.sent, self.next = self.sent + 1, self.next + 8000
                m._plain_bits.extend(adp_bits(repeats=10))
            while self.sent and len(m._plain_bits) < rate // 25:
                m._plain_bits.extend(PeerRepeatsItsAdpTests.FLAG * 8)

    def run_board(self, reads, *, one_way=0.0, seconds=60, tries=5, first=0.0):
        """One call; ``one_way`` seconds of delay each way. Returns caller, answerer, board, seconds from data to the
        end of the wait (LAPM on both sides or the caller's failure), seconds of the call."""
        from collections import deque
        with patch.dict(os.environ, PRODUCT_V34):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            hold = round(one_way * 50)
            up, down = deque([np.zeros(160)] * hold), deque([np.zeros(160)] * hold)
            board, began, up_at = None, None, None
            for tick in range(seconds * 50):
                up.append(caller.tx_samples(160)); down.append(answerer.tx_samples(160))
                answerer.feed_pcm(pcm(up.popleft())); caller.feed_pcm(pcm(down.popleft()))
                if began is None and caller.connected and answerer.connected:
                    began = tick
                    board = self.Board(answerer, reads, tries, round(first * 8000))
                    caller.start_v42(True, rate=caller.bit_rate, frame_size=128, detect=False)
                if board is not None and not answerer._retraining:
                    board.step(caller, (tick - began) * 160, answerer.bit_rate)
                if caller.failed_reason or answerer.failed_reason:
                    break
                if board is not None and caller.v42_mode == answerer.v42_mode == 'lapm':
                    up_at = (tick - began) / 50
                    break
            return caller, answerer, board, up_at

    def exchanges(self, modem):
        rate = getattr(modem.caller, '_connected_rate', None)
        return len(getattr(rate, 'completed', []) or [])

    def test_a_rate_exchange_lets_the_board_read_us_before_it_gives_up(self):
        for one_way, first in ((0.0, 0.0), (0.34, 1.77)):        # the second: End of the Line's own times
            with self.subTest(one_way=one_way):
                caller, answerer, board, up_at = self.run_board(lambda c: self.exchanges(c) > 0, one_way=one_way,
                                                                first=first)
                self.assertEqual(board.state, 'v42', caller.events[-15:])
                self.assertEqual(caller.v42_mode, 'lapm', caller.events[-15:])
                self.assertEqual(caller._retrain_counts['local_started'], 0, caller.events[-15:])
                self.assertIn('the peer repeats its ADP', ' '.join(str(e) for e in caller.events))

    def test_adp_after_the_exchange_is_a_retrain_at_once(self):
        caller, answerer, board, up_at = self.run_board(lambda c: c._retrain_counts['completed'] > 0, tries=60)
        self.assertEqual(caller.v42_mode, 'lapm', caller.events[-15:])
        self.assertEqual(self.exchanges(caller) >= 0 and caller._retrain_counts['local_started'], 1)
        self.assertLess(up_at, 25)

    def test_a_board_that_reads_us_is_left_alone(self):
        for one_way in (0.0, 0.35):
            with self.subTest(one_way=one_way):
                hears = {}

                def reads(c):                                # our flags reach it one way after we start them
                    hears.setdefault('from', c._v42_bits)
                    return c._v42_bits - hears['from'] > (one_way + 0.1) * c.bit_rate
                caller, answerer, board, up_at = self.run_board(reads, one_way=one_way)
                self.assertEqual(caller.v42_mode, 'lapm', caller.events[-15:])
                self.assertEqual(self.exchanges(caller), 0)
                self.assertEqual(caller._retrain_counts['local_started'], 0)
                self.assertNotIn('repeats its ADP', ' '.join(str(e) for e in caller.events))

    def waiting(self, exchanged=False, frame_size=128):
        """A caller whose flags have had their round trip; ``exchanged``: a rate exchange and all retrains are used."""
        with patch.dict(os.environ, PRODUCT_V34):
            m = V34Modem(with_v8=False)
        m.state, m.bit_rate, m.rx_bit_rate = 'data', 33600, 24000
        m.start_v42(True, rate=33600, detect=False, frame_size=frame_size)
        self.flags(m, 76)
        if exchanged:
            m.v42_rx_bits(adp_bits(repeats=3)); self.flags(m, 4)
            self.assertIsNotNone(m.v42_take_peer_left_recovery())
            self.assertTrue(m.v42_restart_establishment())
            m._retrain_budget.used = m.RETRAIN_MAX
            self.flags(m, 230)
        return m

    def flags(self, m, blocks):
        for _ in range(blocks):
            m.v42_tx_bits(672); m.v42_rx_bits(self.FLAG * 60)

    def test_a_valid_frame_after_the_adp_withdraws_the_request(self):
        """Codex on 37f6a2d4: with the retrains used up, the request ended a call whose board had just answered."""
        from v42_lapm import XID, _stuffed
        xid = self.FLAG + _stuffed(bytes((3, XID, 0x82))) + self.FLAG
        for exchanged in (False, True):
            for between in (0, 4):                          # mapping frames; blocks of flags, so that the request is out
                with self.subTest(exchanged=exchanged, between=between):
                    m = self.waiting(exchanged)
                    m.v42_rx_bits(adp_bits(repeats=3))
                    self.flags(m, between)
                    pending = m._v42_establishment_request if exchanged else m._v42_left_recovery
                    self.assertEqual(pending is not None, between > 0)
                    stream = xid + self.FLAG * 8
                    for i in range(0, len(stream), 56):
                        m.v42_rx_bits(stream[i:i + 56])
                    self.assertGreater(m._v42.rx_frames_ok, 0)
                    self.assertFalse(m.v42_recover_establishment())
                    self.assertFalse(m.v42_recover_peer_left())
                    self.assertNotEqual((m.state, m.v42_mode), ('failed', 'lost'))

    def test_an_adp_inside_a_frame_is_data(self):
        from v42_lapm import XID, _stuffed, build_xid
        raw = '01010001010110000101' * 2
        adp = bytes(int(raw[i:i + 8][::-1], 2) for i in range(0, len(raw), 8))
        frame = self.FLAG + _stuffed(bytes((3, XID)) + build_xid(128, 7, None) + bytes([0xff, 1, 90]) + adp + b'1' * 85) + self.FLAG
        for offer in (128, 32):                             # the peer's XID may be longer than what we offer
            for exchanged in (False, True):
                with self.subTest(offer=offer, exchanged=exchanged):
                    m = self.waiting(exchanged, frame_size=offer)
                    for i in range(0, len(frame), 56):
                        m.v42_rx_bits(frame[i:i + 56])
                        self.assertFalse(m.v42_recover_establishment())
                        self.assertFalse(m.v42_recover_peer_left())
                    self.assertGreater(m._v42.rx_frames_ok, 0)
                    self.assertNotEqual((m.state, m.v42_mode), ('failed', 'lost'))

    def test_adps_close_together_do_not_put_the_recovery_off(self):
        """Codex on 3b87559d: every new burst replaced the one that was waiting to be judged."""
        m = self.waiting()
        begun = m._v42_rx_total
        for _ in range(40):
            m.v42_rx_bits(adp_bits(repeats=10)); m.v42_rx_bits(self.FLAG * 30)
            if m._v42_left_recovery is not None:
                break
        self.assertIsNotNone(m._v42_left_recovery)
        self.assertLess(m._v42_rx_total - begun, 3000)

    def test_a_flag_between_two_bursts_keeps_them_apart(self):
        """Codex on eab11362: a burst from before our flags were due, eight flags, and one from after it, which counts."""
        for exchanged in (False, True):
            for between in (1, 8, 30):
                with self.subTest(exchanged=exchanged, between=between):
                    m = self.waiting(exchanged)
                    if exchanged:                           # a fresh stream, its own deadline still ahead
                        m._retrain_budget.used = 0
                        self.assertTrue(m.v42_restart_establishment())
                        due = m._v42_reply_due_rx_index(m._v42)
                    else:
                        with patch.dict(os.environ, PRODUCT_V34):
                            m = V34Modem(with_v8=False)
                        m.state, m.bit_rate, m.rx_bit_rate = 'data', 33600, 24000
                        m.start_v42(True, rate=33600, detect=False, frame_size=128)
                        due = int(m._v42._t401_effective_bits() / 1.4)
                    stream = (self.FLAG * ((due - m._v42_rx_total) // 8 - 10) + adp_bits(repeats=10)
                              + self.FLAG * between + adp_bits(repeats=10) + self.FLAG * 300)
                    for i in range(0, len(stream), 70):
                        m.v42_tx_bits(round(1.4 * len(stream[i:i + 70]))); m.v42_rx_bits(stream[i:i + 70])
                    pending = m._v42_establishment_request if exchanged else m._v42_left_recovery
                    self.assertIsNotNone(pending)

    def test_an_adp_that_answered_our_odp_is_not_held_against_the_link_that_follows(self):
        """Codex on 52cf3c6f and fe33ebbb: the ADP detector may start the link late in the stream, also after a rate
        exchange and with the ADP lying across the exchange's own deadline. The new flags need their round trip from
        there; the ADPs before and just after it are the answer to our ODP. Later ones count again."""
        def feed(m, bits):
            for i in range(0, len(bits), 70):
                m.v42_tx_bits(round(1.4 * len(bits[i:i + 70]))); m.v42_rx_bits(bits[i:i + 70])

        for exchanged in (False, True):
            with self.subTest(exchanged=exchanged):
                with patch.dict(os.environ, PRODUCT_V34):
                    m = V34Modem(with_v8=False)
                m.state, m.bit_rate, m.rx_bit_rate = 'data', 33600, 24000
                m.caller.rtd_samples = 800 if exchanged else 2400
                m.start_v42(True, rate=33600, detect=True, frame_size=128)
                if exchanged:
                    feed(m, [1] * 3000); feed(m, self.FLAG * 70)
                    m.set_v42_rate(m.bit_rate)
                    self.assertTrue(m.v42_restart_establishment())
                    due = m._v42_reply_due_rx_index(m._v42)
                    feed(m, self.FLAG * ((due - m._v42_rx_total) // 8 - 5))
                else:
                    feed(m, [1] * 37440); feed(m, self.FLAG * 24)
                self.assertFalse(m._v42_direct)
                before = m._v42_rx_total
                feed(m, adp_bits(repeats=10))
                self.assertTrue(m._v42_direct)
                begun = m._v42_direct_rx_index
                self.assertGreater(begun, before)
                feed(m, self.FLAG * 4600)
                self.assertIsNone(m._v42_left_recovery)
                self.assertGreater(m._v42_rx_total - begun, m._v42._t401_effective_bits() / 1.4)
                feed(m, adp_bits(repeats=10)); feed(m, self.FLAG * 300)
                self.assertEqual(m._v42_left_recovery['kind'], 'adp-again')


class DeafFarEndTests(unittest.TestCase):
    """KEEP 2026-12-30: V.8 agreed LAPM, our receiver was perfect, and the far end read none of our data: only marks,
    until it hung up after 21 s. The answerer here does the same, with an El-Modem's transmitter: marks until
    ``reads`` says that it hears us, then V.42."""

    BANNER = b'Welcome to the BBS. Press RETURN twice to begin.\r\n' * 8

    def run_far_end(self, reads, *, one_way=0.0, seconds=60, text=b'', typed=b'', act=None):
        """Returns caller, answerer, seconds from data mode to the end of the wait, and what the answerer received.
        ``act``: called with both half a second into data mode."""
        from collections import deque
        with patch.dict(os.environ, PRODUCT_V34):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            hold = round(one_way * 50)
            up, down = deque([np.zeros(160)] * hold), deque([np.zeros(160)] * hold)
            began, end, started, got = None, None, False, bytearray()
            for tick in range(seconds * 50):
                up.append(caller.tx_samples(160)); down.append(answerer.tx_samples(160))
                got.extend(answerer.feed_pcm(pcm(up.popleft()))); caller.feed_pcm(pcm(down.popleft()))
                if began is None and caller.connected and answerer.connected:
                    began = tick
                    caller.start_v42(True, rate=caller.bit_rate, frame_size=128, detect=False)
                    caller.feed_bytes(typed)
                    answerer.feed_bytes(text)
                if began is None:
                    continue
                if act is not None and tick - began == 25:
                    act(caller, answerer)
                if not started and not answerer._retraining and not caller._retraining and reads(caller):
                    started = True
                    answerer.start_v42(False, rate=answerer.bit_rate, frame_size=128, detect=False)
                if caller.failed_reason or answerer.failed_reason:
                    break
                if caller.v42_mode == 'failed' or caller.v42_mode == answerer.v42_mode == 'lapm':
                    if end is None:
                        end = (tick - began) / 50
                    if caller.v42_mode == 'lapm' or not typed or got.endswith(typed):
                        break
            return caller, answerer, end, bytes(got)

    def exchanges(self, modem):
        rate = getattr(modem.caller, '_connected_rate', None)
        return [x['origin'] for x in getattr(rate, 'completed', []) or []]

    def events(self, modem):
        return ' '.join(str(e) for e in modem.events)

    def test_a_far_end_that_hears_us_only_after_a_retrain_gets_one(self):
        for one_way in (0.0, 0.23):                                              # the second: KEEP's own round trip
            with self.subTest(one_way=one_way):
                caller, answerer, end, _ = self.run_far_end(
                    lambda c: c._retrain_counts['completed'] > 0, one_way=one_way)
                self.assertEqual((caller.v42_mode, answerer.v42_mode), ('lapm', 'lapm'), caller.events[-15:])
                self.assertEqual(caller._retrain_counts['local_started'], 1)
                self.assertIn('still idles in marks after a rate exchange', self.events(caller))
                self.assertLess(end, 21)                                         # KEEP's patience

    def test_a_rate_exchange_that_helps_is_the_end_of_it(self):
        caller, answerer, end, _ = self.run_far_end(lambda c: len(self.exchanges(c)) > 0)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ('lapm', 'lapm'), caller.events[-15:])
        self.assertEqual(caller._retrain_counts['local_started'], 0, caller.events[-15:])
        self.assertIn('far end idles in marks', self.events(caller))

    def test_its_own_rate_exchange_counts(self):
        """The far end has asked for new rates itself and still reads nothing: no second exchange first."""
        ours = []

        def reads(c):
            ours[:] = self.exchanges(c) or ours
            return c._retrain_counts['completed'] > 0
        caller, answerer, end, _ = self.run_far_end(reads, act=lambda c, a: a.request_rate_change(28800))
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ('lapm', 'lapm'), caller.events[-15:])
        self.assertEqual(ours, ['peer'])
        self.assertEqual(caller._retrain_counts['local_started'], 1)

    def test_marks_after_the_retrain_are_a_far_end_without_v42(self):
        caller, answerer, end, got = self.run_far_end(lambda c: False, seconds=80, typed=b'guest\r')
        self.assertEqual(caller.v42_mode, 'failed', caller.events[-15:])
        self.assertEqual(caller._retrain_counts['local_started'], 1, caller.events[-15:])
        self.assertEqual(caller.failed_reason, '')
        self.assertTrue(got.endswith(b'guest\r'), got[-40:])                    # connected without error control

    def test_a_retrain_for_another_reason_counts(self):
        """The far end has just learned our signal again, so marks after that say that it has no LAPM. A second retrain
        kept a far end that had given up on error control waiting for 8 s more (offline, 2026-12-30)."""
        for name, act in (('ours', lambda c, a: c.request_retrain('test')), ('its own', lambda c, a: a.request_retrain('test'))):
            with self.subTest(retrain=name):
                caller, answerer, end, _ = self.run_far_end(lambda c: False, act=act)
                self.assertEqual(caller.v42_mode, 'failed', caller.events[-15:])
                self.assertEqual(caller._retrain_counts['completed'], 1, caller.events[-15:])
                self.assertEqual(self.exchanges(caller), [])

    def test_a_retrain_during_start_up_does_not_count(self):
        """What went wrong in KEEP's training can go wrong in that one too."""
        m = self.calling()
        m.v42_restart_establishment(trained=True)
        m.start_v42(True, rate=33600, detect=False, frame_size=128)              # V.42 begins with data mode
        self.assertIsNotNone(self.marks(m)._v42_left_recovery)

    def test_a_far_end_that_sends_text_is_not_deaf(self):
        caller, answerer, end, _ = self.run_far_end(lambda c: False, text=self.BANNER)
        self.assertEqual(caller.v42_mode, 'failed', caller.events[-15:])         # N400 decides, as before
        self.assertEqual(self.exchanges(caller), [])
        self.assertEqual(caller._retrain_counts['local_started'], 0, caller.events[-15:])

    def test_a_far_end_that_answers_in_its_round_trip_is_left_alone(self):
        for one_way in (0.0, 0.35, 0.6):
            with self.subTest(one_way=one_way):
                heard = {}

                def reads(c):
                    heard.setdefault('from', c._v42_bits)
                    return c._v42_bits - heard['from'] > (one_way + 0.1) * c.bit_rate
                caller, answerer, end, _ = self.run_far_end(reads, one_way=one_way)
                self.assertEqual((caller.v42_mode, answerer.v42_mode), ('lapm', 'lapm'), caller.events[-15:])
                self.assertEqual(self.exchanges(caller), [])
                self.assertEqual(caller._retrain_counts['local_started'], 0)

    FLAG = [0, 1, 1, 1, 1, 1, 1, 0]

    def calling(self, rate=33600, rx_rate=33600):
        with patch.dict(os.environ, PRODUCT_V34):
            m = V34Modem(with_v8=False)
        m.state, m.bit_rate, m.rx_bit_rate = 'data', rate, rx_rate
        m.start_v42(True, rate=rate, detect=False, frame_size=128)
        return m

    def marks(self, m, until=lambda m: m._v42_left_recovery or m._v42_establishment_request, seconds=60):
        """The far end idles in marks, one mapping frame after the other, until ``until`` says so."""
        for _ in range(seconds * 600):
            m.v42_tx_bits(56); m.v42_rx_bits([1] * 56)
            if until(m) or m.v42_mode != 'detect':
                return m

    def asked(self, exchanged):
        """A caller that has just asked for the rate exchange, or ``exchanged``: for the retrain after it."""
        m = self.marks(self.calling())
        self.assertIsNotNone(m._v42_left_recovery)
        if exchanged:
            self.assertIsNotNone(m.v42_take_peer_left_recovery())
            self.assertTrue(m.v42_restart_establishment())
            self.marks(m)
            self.assertTrue(m._v42_establishment_request['peer_marks'])
        return m, m.v42_take_establishment_recovery if exchanged else m.v42_take_peer_left_recovery

    def groups(self, m, bits):
        m.v42_rx_groups(bits, list(range(56, len(bits), 56)) + [len(bits)])

    def test_a_valid_frame_withdraws_the_recovery(self):
        """Codex on 5200e9fe: the far end's XID came in the same block of samples as the end of the evidence."""
        from v42_lapm import XID, _stuffed
        xid = self.FLAG + _stuffed(bytes((3, XID, 0x82))) + self.FLAG
        for exchanged in (False, True):
            with self.subTest(exchanged=exchanged, answer='frame'):
                m, take = self.asked(exchanged)
                self.groups(m, [1] * 100 + xid)
                self.assertEqual(m._v42.rx_frames_ok, 1)
                self.assertIsNone(take())
                self.assertEqual((m._v42_left_recovery, m._v42_establishment_request), (None, None))
                self.assertEqual(m._v42_left_recovery_used, exchanged)           # its exchange is still to come
                self.assertEqual(m._retrain_budget.used, 0)
            with self.subTest(exchanged=exchanged, answer='flags'):
                m, take = self.asked(exchanged)
                self.groups(m, self.FLAG * 20)
                self.assertIsNone(take())
                self.assertEqual((m._v42_left_recovery, m._v42_establishment_request), (None, None))
            with self.subTest(exchanged=exchanged, answer='text'):                # Codex on b046d5ee
                m, take = self.asked(exchanged)
                self.groups(m, self.text(self.BANNER * 3))
                self.assertFalse(m._v42.rx_frames_ok or m._v42.peer_flag_fill)
                self.assertIsNone(take())
                self.assertEqual((m._v42_left_recovery, m._v42_establishment_request), (None, None))
            with self.subTest(exchanged=exchanged, answer='half a frame'):
                m, take = self.asked(exchanged)
                self.groups(m, xid[:30])
                self.assertIsNone(take())                                        # the rest may be on its way
                self.groups(m, xid[30:])
                self.assertIsNone(take())
                self.assertEqual((m._v42_left_recovery, m._v42_establishment_request), (None, None))
            with self.subTest(exchanged=exchanged, answer='half a frame, then marks'):
                m, take = self.asked(exchanged)
                self.groups(m, xid[:30])
                self.assertIsNone(take())
                self.groups(m, [1] * 56)
                self.assertIsNotNone(take())

    def test_marks_are_not_judged_in_the_middle_of_a_frame(self):
        from v42_lapm import XID, _stuffed
        xid = self.FLAG + _stuffed(bytes((3, XID, 0x82))) + self.FLAG
        m = self.calling()
        self.marks(m, until=lambda m: m._v42_est_window and m._v42_est_window['need'] - m._v42_est_window['bits'] <= 56)
        self.assertIsNone(m._v42_left_recovery)
        for i in range(0, len(xid), 20):
            m.v42_rx_bits(xid[i:i + 20])
            self.assertIsNone(m._v42_left_recovery)
        self.assertEqual(m._v42.rx_frames_ok, 1)

    def test_a_rate_exchange_under_way_comes_first(self):
        """Codex on 5200e9fe: the retrain broke into an exchange that was sending the rest of our data."""
        m, take = self.asked(True)
        with patch.object(V34Modem, 'v42_rate_exchange_active', return_value=True):
            self.assertIsNone(take())
        self.assertTrue(m.v42_restart_establishment())                           # it has completed
        self.assertIsNone(m._v42_establishment_request)
        self.marks(m)
        self.assertIsNotNone(take())                                             # and has not helped

    def test_marks_during_a_rate_exchange_are_not_judged(self):
        need = self.marks(self.calling())._v42_rx_total
        m = self.calling()
        with patch.object(V34Modem, 'v42_rate_exchange_active', return_value=True):
            self.marks(m, until=lambda m: m._v42_left_recovery or m._v42_rx_total > 2 * need)
        self.assertIsNone(m._v42_left_recovery)
        self.assertEqual(m.v42_mode, 'detect')

    def test_a_retrain_in_place_of_the_exchange_is_the_only_one(self):
        m, _ = self.asked(False)
        self.assertTrue(m.v42_recover_peer_left())                               # no core in data mode, no exchange
        self.assertTrue(m._retraining)
        m._retraining = False
        self.assertTrue(m.v42_restart_establishment(trained=True))
        self.marks(m)
        self.assertEqual(m.v42_mode, 'failed')
        self.assertEqual(m._retrain_budget.used, 1)

    def test_an_adp_again_after_a_retrain_still_gets_its_rate_exchange(self):
        """Codex on b046d5ee: it was taken for marks (KeyError). Only marks say that a peer has no LAPM."""
        m = self.calling()
        m.v42_tx_bits(2000)
        self.assertTrue(m.v42_restart_establishment(trained=True))
        for _ in range(600):
            m.v42_tx_bits(560); m.v42_rx_bits(adp_bits(repeats=10) + self.FLAG)
            if m._v42_left_recovery or m.v42_mode != 'detect':
                break
        self.assertEqual(m._v42_left_recovery['kind'], 'adp-again')
        self.assertIsNotNone(m.v42_take_peer_left_recovery())

    def text(self, data):
        return [bit for c in data for bit in [0, *(c >> i & 1 for i in range(8)), 1]]

    def test_one_false_character_is_not_text(self):
        """Codex on 5c84f0a8: a few wrong bits at the start, nearly all zeros, scored as text for good."""
        m = self.calling()
        m.v42_tx_bits(56); m.v42_rx_bits([0] * 45 + [1] + [0] * 9 + [1])
        self.assertFalse(m._v42_peer_text)
        self.assertIsNotNone(self.marks(m)._v42_left_recovery)

    def test_a_short_prompt_is_text(self):
        """Codex on 6c04b303, d3f6583a and ff7cb646: a far end that has asked for a key and waits is not deaf, however
        long it idled first, and whatever came before that."""
        import random
        noise = random.Random(1)
        for before in ([1] * 4, [1] * 60, [1] * 3000, [1] * 45000, ([0] + [1] * 55) * 12, ([0] + [1] * 30) * 500,
                       [noise.getrandbits(1) for _ in range(900)] + [1] * 20):
            with self.subTest(before=len(before)):
                m = self.calling()
                bits = before + self.text(b'\r\nPRESS ENTER TO START')
                for i in range(0, len(bits), 56):
                    m.v42_tx_bits(56); m.v42_rx_bits(bits[i:i + 56])
                self.assertTrue(m._v42_peer_text)
                self.marks(m)
                self.assertEqual(m.v42_mode, 'failed')                           # N400
                self.assertGreater(m._v42_bits, m._v42_establish_deadline)

    def test_wrong_bits_in_the_marks_are_not_text(self):
        import random
        rng = random.Random(2)
        m = self.calling()
        for _ in range(60 * 600):
            bits = [1] * 56
            if rng.random() < .1:                                                # one error, three wrong bits
                for at in (0, 18, 23):
                    bits[rng.randrange(30) + at] = 0
            m.v42_tx_bits(56); m.v42_rx_bits(bits)
            if m._v42_left_recovery or m.v42_mode != 'detect':
                break
        self.assertGreater(len(m._v42_rx_start_stop.run), 25)                         # text would need no more
        self.assertFalse(m._v42_peer_text)
        self.assertIsNotNone(m._v42_left_recovery)

    def test_text_before_a_retrain_says_nothing_about_the_marks_after_it(self):
        """Codex on 5c84f0a8: the call without error control came 11 s later than it could."""
        ends = []
        for before in (b'', self.BANNER):
            m = self.calling()
            m.v42_tx_bits(2000); m.v42_rx_bits(self.text(before))
            self.assertEqual(m._v42_peer_text, bool(before))
            self.assertTrue(m.v42_restart_establishment(trained=True))
            begun = m._v42_bits
            self.marks(m)
            self.assertEqual(m.v42_mode, 'failed')
            ends.append(m._v42_bits - begun)
        self.assertLess(ends[1], ends[0] + 5000)
        m = self.calling()                                                       # text after it: N400, as before
        m.v42_tx_bits(2000)
        self.assertTrue(m.v42_restart_establishment(trained=True))
        m.v42_rx_bits(self.text(self.BANNER))
        self.marks(m)
        self.assertEqual(m.v42_mode, 'failed')
        self.assertGreater(m._v42_bits, 2 * ends[0])

    def test_no_retrain_left_leaves_it_to_the_retry_limit(self):
        m = self.calling()
        m._retrain_budget.used = m.RETRAIN_MAX
        self.marks(m)
        self.assertEqual(m.v42_mode, 'failed')
        self.assertGreater(m._v42_bits, m._v42_establish_deadline)
        self.assertEqual((m._v42_left_recovery, m._v42_establishment_request), (None, None))

    def test_a_v42_far_end_that_goes_quiet_is_left_to_the_retry_limit(self):
        from v42_lapm import N400
        for sign, bits in (('flags', self.FLAG * 70), ('ADP', adp_bits(repeats=10))):
            with self.subTest(sign=sign):
                m = self.calling()
                m.v42_tx_bits(ADP_ARM_BITS + 10); m.v42_rx_bits(bits)            # before our flags are due there
                self.marks(m)
                self.assertIsNone(m._v42_left_recovery)
                self.assertGreater(m._v42_establishment_request['tries'], N400)  # it gets the retrain then

    def test_the_answer_is_due_to_the_bit(self):
        """Codex on 5200e9fe: one bit early with rates that differ."""
        for rate, rx_rate in ((28800, 31200), (31200, 28800), (33600, 33600), (33600, 4800)):
            m = self.calling(rate, rx_rate)
            for bits in range(40000, 41000):
                with patch.object(type(m._v42), '_t401_effective_bits', return_value=bits):
                    self.assertEqual(m._v42_reply_due_rx_index(m._v42), bits * rx_rate // rate)


class RestartAnchorTests(unittest.TestCase):
    def test_restart_anchor_follows_the_peers_first_new_data_bit_in_both_roles(self):
        """Codex 1264: the episode >= 1 receive anchor (_v42_restart_rx_index) is taken when the owner sees the new
        rate epoch after a receive block. Trace every block's V.42 receive-stream index against the rate controller's
        epoch: no bit of the old data stream may lie at or after the anchor (stale marks could then be counted), and
        the anchor trails the peer's first new-epoch data bit only by block granularity, small against the 2 SRTT +
        4 RTTVAR it is followed by."""
        with patch.dict(os.environ, PRODUCT_V34):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            trace = {'call': [], 'answer': []}
            for role, m, core_name in (('call', caller, 'caller'), ('answer', answerer, 'answerer')):
                original = m.v42_rx_bits

                def sink(bits, m=m, core_name=core_name, original=original, log=trace[role]):
                    core = getattr(m, core_name)
                    if getattr(m, '_v42', None) is not None:
                        log.append((m._v42_rx_total, len(bits), getattr(core, '_rate_epoch', 0)))
                    return original(bits)
                m.v42_rx_bits = sink
            started, requested = set(), None
            for step in range(40 * 50):
                ctx, atx = caller.tx_samples(160), answerer.tx_samples(160)
                answerer.feed_pcm(pcm(ctx)); caller.feed_pcm(pcm(atx))
                for name, m, calling in (('c', caller, True), ('a', answerer, False)):
                    if m.connected and name not in started:
                        started.add(name)
                        m.start_v42(calling, rate=m.bit_rate, frame_size=128,
                                    **({} if calling else {'establish_seconds': 120}))
                        if not calling:
                            m._v42._on_frame = lambda frame: None     # unanswered: both stay in establishment
                if (requested is None and len(started) == 2 and caller.v42_mode == 'detect'
                        and getattr(caller._v42, '_phase', None) == 'protocol'):
                    caller.request_rate_change()
                    requested = step
                if (requested is not None and step > requested + 100
                        and caller._v42_restart_rx_index is not None and answerer._v42_restart_rx_index is not None):
                    break
        self.assertIsNotNone(requested)
        for role, m in (('call', caller), ('answer', answerer)):
            with self.subTest(role=role):
                anchor = m._v42_restart_rx_index
                self.assertIsNotNone(anchor, m.events[-10:])
                old_end = max(index + n for index, n, epoch in trace[role] if epoch == 0)
                first_new = min(index for index, n, epoch in trace[role] if epoch >= 1)
                self.assertLessEqual(old_end, first_new)
                self.assertGreaterEqual(anchor, first_new)          # never before the peer's restarted stream
                self.assertLess(anchor - first_new, m.rx_bit_rate // 10, (role, first_new, anchor))  # < 100 ms
