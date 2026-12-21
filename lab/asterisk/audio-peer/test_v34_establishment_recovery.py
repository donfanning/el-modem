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
        original = v34_rate_live.ConnectedRate._raise_to_measured

        def peer_limit(rate_self, local):
            original(rate_self, local)
            if rate_self.role == 'answer':
                local['max_c2a'] = min(local['max_c2a'], 12)
        with patch.object(v34_rate_live.ConnectedRate, '_raise_to_measured', peer_limit):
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
