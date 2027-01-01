"""Two-ended line recovery, original profile ceilings and retained application link."""
import struct
import random
import unittest
from unittest.mock import patch
from collections import deque
from v32_stream import V32Modem
from v32_answer import V32Answerer
from v34_retrain_budget import RetrainBudget


class Pair:
    def __init__(self):
        self.c=V32Modem(use_v8=False,echo=False)
        self.a=V32Answerer(use_v8=False,echo=False)
        self.to_c=deque([0]*320);self.to_a=deque([0]*320)
        self.got_c=bytearray();self.got_a=bytearray()

    def step(self):
        self.to_a.extend(self.c.tx_samples(160));self.to_c.extend(self.a.tx_samples(160))
        self.got_c.extend(self.c.feed_pcm(struct.pack('<160h',*(self.to_c.popleft() for _ in range(160)))))
        self.got_a.extend(self.a.feed_pcm(struct.pack('<160h',*(self.to_a.popleft() for _ in range(160)))))

    def until(self,predicate,limit=2300,carrier=False):
        for _ in range(limit):
            if predicate():return
            self.step()
            if carrier and not (self.c.connected and self.a.connected):
                raise AssertionError('logical carrier dropped during recovery')
            if self.c.state=='failed' or self.a.state=='failed':
                raise AssertionError(str((self.c.failed_reason,self.a.failed_reason)))
        raise AssertionError(str((self.c.state,self.a.state,self.c.retrain_stats,self.a.retrain_stats)))

    def ready(self):
        return all(m.state=='data' and not m._retraining for m in (self.c,self.a))


class NoisyPair(Pair):
    """A Pair whose line toward one modem can carry noise at the received signal's own level."""
    def __init__(self, seed=7):
        super().__init__()
        self.noise_to = None
        self.rng = random.Random(seed)

    def step(self):
        c_tx, a_tx = self.c.tx_samples(160), self.a.tx_samples(160)
        if self.noise_to is not None:
            line = a_tx if self.noise_to is self.c else c_tx
            rms = (sum(v * v for v in line) / len(line)) ** 0.5 or 1000.0
            noisy = [max(-32768, min(32767, int(v + self.rng.gauss(0, rms)))) for v in line]
            if self.noise_to is self.c:
                a_tx = noisy
            else:
                c_tx = noisy
        self.to_a.extend(c_tx); self.to_c.extend(a_tx)
        self.got_c.extend(self.c.feed_pcm(struct.pack('<160h', *(self.to_c.popleft() for _ in range(160)))))
        self.got_a.extend(self.a.feed_pcm(struct.pack('<160h', *(self.to_a.popleft() for _ in range(160)))))

    def lapm(self):
        self.until(self.ready)
        self.c.start_v42(True, detect=False)
        self.a.start_v42(False, detect=False)
        self.until(lambda: self.c.v42_mode == self.a.v42_mode == 'lapm')


def sync_retrains(modem):
    return [e for _, e in modem.events if 'receive sync lost' in str(e)]


class RetrainTests(unittest.TestCase):
    def test_lifecycle_counters_survive_completion_and_failure(self):
        modem = V32Modem.__new__(V32Modem)
        modem._retraining = True
        modem._retrain_attempts = 1
        modem._retrain_counts = dict(local_started=1, peer_started=0,
                                     automatic_started=0, completed=0, failed=0)
        modem._rrp = None
        modem._retrain_history = deque([dict(previous_rate=14400)], maxlen=8)
        modem._retrain_budget = RetrainBudget()
        modem._event_offset = 0.0
        modem._t = 8000
        modem.fs = 8000
        modem.state = 'data'
        modem.bit_rate = 9600
        modem._rate_changes_enabled = False
        modem.set_v42_rate = lambda _rate: None
        modem._ev = lambda _text: None
        modem._v42_setup = lambda: None
        modem._retrain_completed()
        self.assertEqual(modem.retrain_stats['completed'], 1)
        self.assertFalse(modem.retrain_stats['active'])

        modem._retraining = True
        modem._fail('test timeout')
        self.assertEqual(modem.retrain_stats['failed'], 1)
        self.assertEqual(modem.retrain_stats['attempts'], 1)

    # -- loss of receive sync in data mode (dynamic adaptation: the live-correction ladder's retrain rung) --------
    def test_sustained_loss_of_sync_retrains_and_keeps_the_lapm_link_in_both_roles(self):
        # 1772, 2026-11-23: after a jump in the received signal the equaliser settled at 0.65-0.75 of the decision
        # distance, every HDLC frame failed, and the call sat there for 18 s until the far end hung up.
        for role in ('call', 'answer'):
            with self.subTest(role=role):
                p = NoisyPair()
                p.lapm()
                links = (p.c._v42, p.a._v42)
                affected = p.c if role == 'call' else p.a
                p.noise_to = affected
                p.until(lambda: affected.retrain_stats['active'], limit=400)
                p.noise_to = None
                self.assertEqual(len(sync_retrains(affected)), 1, affected.events[-5:])
                p.until(p.ready, carrier=True)
                self.assertIs(p.c._v42, links[0])
                self.assertIs(p.a._v42, links[1])
                p.got_c.clear(); p.got_a.clear()
                sent_c = bytes((i * 29 + 0x31) & 0xff for i in range(1024))
                sent_a = bytes((i * 47 + 0x73) & 0xff for i in range(1024))
                p.c.feed_bytes(sent_c); p.a.feed_bytes(sent_a)
                p.until(lambda: len(p.got_a) == len(sent_c) and len(p.got_c) == len(sent_a), carrier=True)
                self.assertEqual(bytes(p.got_a), sent_c)
                self.assertEqual(bytes(p.got_c), sent_a)

    def test_short_bursts_are_ridden_out_and_data_still_flows(self):
        # Before the decision-confidence gate, even a 60 ms burst left the equaliser at 0.7 of the decision distance
        # for good and nothing got through (the 1772 signature). Bursts this short must cost nothing.
        for steps in (3, 15):                       # 60 ms and 300 ms of noise at the signal's own level
            with self.subTest(burst_ms=steps * 20):
                p = NoisyPair()
                p.lapm()
                for _ in range(100):
                    p.step()
                p.noise_to = p.c
                for _ in range(steps):
                    p.step()
                p.noise_to = None
                for _ in range(100):
                    p.step()
                p.got_c.clear()
                sent = bytes((i * 31 + 7) & 0xff for i in range(600))
                p.a.feed_bytes(sent)
                p.until(lambda: len(p.got_c) >= len(sent), limit=600, carrier=True)
                self.assertEqual(bytes(p.got_c[:len(sent)]), sent)
                self.assertEqual(sync_retrains(p.c), [])
                self.assertEqual(p.c.retrain_stats['attempts'], 0)

    def test_silence_is_not_a_loss_of_sync(self):
        # the far end going quiet (a hangup, a long gap) is not something a retrain fixes
        p = NoisyPair()
        p.lapm()
        for _ in range(120):                 # 2.4 s of nothing toward the caller
            p.to_a.extend(p.c.tx_samples(160)); p.a.tx_samples(160)
            p.c.feed_pcm(struct.pack('<160h', *([0] * 160)))
            p.a.feed_pcm(struct.pack('<160h', *(p.to_a.popleft() for _ in range(160))))
        self.assertEqual(sync_retrains(p.c), [])

    def test_the_window_comes_from_the_trained_equaliser_and_the_path(self):
        m = V32Modem(use_v8=False, echo=False)
        m._train_converge_symbols = 1200
        self.assertEqual(m._sync_window_samples(), 2 * 1200 * 8000 // 2400)

        class Path:
            max_gap = 0.25
        m.call_measurements = Path()
        self.assertEqual(m._sync_window_samples(), 2 * 1200 * 8000 // 2400 + 2000)

    def test_fresh_line_dsp_keeps_the_call_measurements(self):
        # The path's measured gaps and round trip bound every later timer; a retrain must not drop them.
        m = V32Modem(use_v8=False, echo=False)
        path = object()
        m.call_measurements = path
        m.connected, m.state, m.bit_rate = True, 'data', 9600
        self.assertTrue(m._restart_line('local request'))
        self.assertIs(m.call_measurements, path)
        m._swap_in_fresh_line(m.my_rates)
        self.assertIs(m.call_measurements, path)

    def test_concealed_media_uses_160ms_single_gap_threshold_only_in_lapm(self):
        with patch.dict('os.environ', {'V32_AUTO_LOSS_RETRAIN_MS': '160'}):
            m=V32Modem(use_v8=False,echo=False)
        m.connected=True;m.state='data';m.v42_mode='lapm'
        with patch.object(m, '_restart_line') as restart:
            m.note_concealed_rx(1279)
            restart.assert_not_called()
            m.note_concealed_rx(1280)
            restart.assert_called_once()
            self.assertIn('concealed media gap 160 ms', restart.call_args.args[0])

        with patch.object(m, '_restart_line') as restart:
            m.v42_mode='none'
            m.note_concealed_rx(1600)
            restart.assert_not_called()

    def test_concealed_media_retrain_can_be_disabled(self):
        with patch.dict('os.environ', {'V32_AUTO_LOSS_RETRAIN_MS': '0'}):
            m=V32Modem(use_v8=False,echo=False)
        m.connected=True;m.state='data';m.v42_mode='lapm'
        with patch.object(m, '_restart_line') as restart:
            m.note_concealed_rx(1600)
            restart.assert_not_called()

    def test_concealed_gap_retrains_lapm_end_to_end_in_both_roles(self):
        """A receive-side RTP erasure triggers full retrain without losing LAPM."""
        with patch.dict('os.environ', {'V32_AUTO_LOSS_RETRAIN_MS': '120'}):
            for role in ('call', 'answer'):
                with self.subTest(role=role):
                    p = Pair()
                    p.until(p.ready)
                    p.c.start_v42(True, detect=False)
                    p.a.start_v42(False, detect=False)
                    p.until(lambda: p.c.v42_mode == p.a.v42_mode == 'lapm')
                    links = (p.c._v42, p.a._v42)

                    # The DCE is told about one 120-ms timestamp gap, then gets
                    # the concealed PCM that production RTP supplies for it.
                    affected = p.c if role == 'call' else p.a
                    affected.note_concealed_rx(960)
                    self.assertTrue(affected.retrain_stats['active'])
                    for _ in range(6):
                        c_tx = p.c.tx_samples(160)
                        a_tx = p.a.tx_samples(160)
                        c_rx = [0] * 160 if affected is p.c else c_tx
                        a_rx = [0] * 160 if affected is p.a else a_tx
                        p.c.feed_pcm(struct.pack('<160h', *c_rx))
                        p.a.feed_pcm(struct.pack('<160h', *a_rx))

                    p.until(p.ready, carrier=True)
                    self.assertIs(p.c._v42, links[0])
                    self.assertIs(p.a._v42, links[1])
                    self.assertEqual((p.c.bit_rate, p.a.bit_rate), (14400, 14400))
                    # The peer detects the retrain request tone and enters the
                    # coordinated full-retrain path too.
                    self.assertEqual((p.c.retrain_stats['attempts'],
                                      p.a.retrain_stats['attempts']), (1, 1))

                    sent_c = bytes((i * 29 + 0x31) & 0xff for i in range(1024))
                    sent_a = bytes((i * 47 + 0x73) & 0xff for i in range(1024))
                    p.c.feed_bytes(sent_c)
                    p.a.feed_bytes(sent_a)
                    p.until(lambda: len(p.got_a) == len(sent_c)
                            and len(p.got_c) == len(sent_a), carrier=True)
                    self.assertEqual(bytes(p.got_a), sent_c)
                    self.assertEqual(bytes(p.got_c), sent_a)

    def test_same_initiator_retrains_three_times_with_verified_lapm_and_budget_renewal(self):
        for role in ('call', 'answer'):
            with self.subTest(role=role):
                p=Pair();p.until(p.ready)
                p.c.start_v42(True,detect=False)
                p.a.start_v42(False,detect=False)
                p.until(lambda:p.c.v42_mode==p.a.v42_mode=='lapm')
                links=(p.c._v42,p.a._v42)
                initiator=p.c if role=='call' else p.a
                expected_c=bytearray();expected_a=bytearray()
                for epoch in range(4):
                    cbytes=random.Random(301+epoch).randbytes(16384)
                    abytes=random.Random(401+epoch).randbytes(16384)
                    expected_c.extend(cbytes);expected_a.extend(abytes)
                    p.c.feed_bytes(cbytes);p.a.feed_bytes(abytes)
                    p.until(lambda:len(p.got_a)>=len(expected_c) and len(p.got_c)>=len(expected_a),carrier=True)
                    self.assertEqual(p.got_a,expected_c)
                    self.assertEqual(p.got_c,expected_a)
                    if epoch<3:
                        self.assertTrue(initiator.request_retrain(9600))
                        p.until(p.ready,carrier=True)
                        self.assertEqual((p.c.bit_rate,p.a.bit_rate),(9600,9600))
                self.assertIs(p.c._v42,links[0]);self.assertIs(p.a._v42,links[1])
                for m in (p.c,p.a):
                    self.assertEqual(m.retrain_stats['attempts'],3)
                    self.assertEqual(m.retrain_stats['budget']['total'],3)
                    self.assertGreaterEqual(m.retrain_stats['budget']['rearms'],1)
                    self.assertTrue(all('completed_seconds' in e for e in m.retrain_stats['events']))

    def test_completed_raw_character_is_not_replayed_during_following_marks(self):
        m=V32Modem(use_v8=False,echo=False)
        m.feed_bytes(b'ab')
        for _ in range(5):m.tx._frame_bit()
        self.assertEqual(m.tx._current_byte,ord('a'))
        m.tx.feed_marks(50)
        for _ in range(5):m.tx._frame_bit()
        self.assertIsNone(m.tx._current_byte)
        m.state='data';m.connected=True;m.bit_rate=9600
        self.assertTrue(m.request_retrain())
        self.assertEqual(list(m.tx._tx_bytes),list(b'b'))

    def test_both_roles_recover_down_then_up_and_preserve_pending_raw_character(self):
        p=Pair();p.until(p.ready)
        self.assertEqual((p.c.bit_rate,p.a.bit_rate),(14400,14400))
        p.c.feed_bytes(b'ab');p.c.tx._frame_bit()
        self.assertTrue(p.c.request_retrain(4800))
        self.assertEqual(list(p.c.tx._tx_bytes),list(b'ab'))
        # The partial old raw character may already have reached the remote DTE.
        # Prove its retention, then isolate the fresh post-recovery payload gate.
        p.c.tx._tx_bytes.clear()
        p.until(p.ready,carrier=True)
        self.assertEqual((p.c.bit_rate,p.a.bit_rate),(4800,4800))
        self.assertTrue(p.a.request_retrain())
        p.until(p.ready,carrier=True)
        self.assertEqual((p.c.bit_rate,p.a.bit_rate),(14400,14400))
        p.got_c.clear();p.got_a.clear()
        cbytes=bytes(range(256))*2;abytes=bytes(reversed(range(256)))*2
        p.c.feed_bytes(cbytes);p.a.feed_bytes(abytes)
        p.until(lambda:len(p.got_a)>=len(cbytes) and len(p.got_c)>=len(abytes),carrier=True)
        self.assertEqual(bytes(p.got_a),cbytes);self.assertEqual(bytes(p.got_c),abytes)
        self.assertEqual([e['negotiated_rate'] for e in p.c.retrain_stats['events']],[4800,14400])
        self.assertEqual([e['negotiated_rate'] for e in p.a.retrain_stats['events']],[4800,14400])
        self.assertFalse(p.c.use_echo or p.a.use_echo)

    def test_waiting_bytes_follow_a_retrain_from_the_first_one(self):
        """The sender has more to send than the line carries all the time, so it leaves no pause of its own after E."""
        for cap in (12000, 4800):
            for initiator in ("c", "a"):
                with self.subTest(cap=cap, initiator=initiator):
                    p = Pair()
                    p.until(p.ready)
                    data = bytes(i % 251 for i in range(20000))
                    p.c.feed_bytes(data)
                    p.a.feed_bytes(data)
                    p.until(lambda: len(p.got_a) >= 300 and len(p.got_c) >= 300)
                    self.assertTrue(getattr(p, initiator).request_retrain(cap))
                    waiting = {}
                    def ready():
                        for m in (p.c, p.a):            # before each one's first symbol of data
                            if m._retraining:
                                waiting[m] = len(m.tx._tx_bytes)
                        return p.ready()
                    p.until(lambda: p.c._retraining and p.a._retraining, limit=200)
                    p.got_c.clear(); p.got_a.clear()
                    p.until(ready, carrier=True)
                    p.until(lambda: len(p.got_a) >= 500 and len(p.got_c) >= 500, limit=100, carrier=True)
                    for got, sender in ((p.got_a, p.c), (p.got_c, p.a)):
                        start = len(data) - waiting[sender]
                        self.assertEqual(bytes(got), data[start:start + len(got)])

    def test_lapm_payload_crosses_both_role_retrains_without_new_link(self):
        self.lapm_crossing(None)

    def test_compression_dictionaries_survive_both_role_retrains(self):
        self.lapm_crossing((3,512,8))

    def lapm_crossing(self, compression):
        p=Pair();p.until(p.ready)
        p.c.start_v42(True,detect=False,compression=compression)
        p.a.start_v42(False,detect=False,compression=compression)
        p.until(lambda:p.c.v42_mode==p.a.v42_mode=='lapm')
        links=(p.c._v42,p.a._v42)
        dictionaries=[(m._v42._enc,m._v42._dec) for m in (p.c,p.a)]
        if compression:
            self.assertTrue(all(enc is not None and dec is not None for enc,dec in dictionaries))
        cbytes=random.Random(101).randbytes(8192);abytes=random.Random(102).randbytes(8192)
        p.c.feed_bytes(cbytes);p.a.feed_bytes(abytes)
        p.until(lambda:len(p.got_a)>=300 and len(p.got_c)>=300)
        self.assertTrue(p.c.request_retrain(12000))
        p.until(p.ready,carrier=True)
        self.assertEqual((p.c.bit_rate,p.a.bit_rate),(12000,12000))
        self.assertEqual((p.c._v42.rate,p.a._v42.rate),(12000,12000))
        self.assertTrue(p.a.request_retrain())
        p.until(p.ready,carrier=True)
        self.assertEqual((p.c.bit_rate,p.a.bit_rate),(14400,14400))
        self.assertIs(p.c._v42,links[0]);self.assertIs(p.a._v42,links[1])
        for m,(enc,dec) in zip((p.c,p.a),dictionaries):
            self.assertIs(m._v42._enc,enc);self.assertIs(m._v42._dec,dec)
        p.until(lambda:len(p.got_a)>=len(cbytes) and len(p.got_c)>=len(abytes),carrier=True)
        self.assertEqual(bytes(p.got_a),cbytes);self.assertEqual(bytes(p.got_c),abytes)

    def test_timeout_budget_and_ineligible_cap_do_not_restart_link(self):
        m=V32Modem(use_v8=False,echo=False)
        m.connected=True;m.state='data';m.bit_rate=9600
        self.assertFalse(m.request_retrain(300))
        self.assertEqual(m.retrain_stats['attempts'],0)
        self.assertTrue(m.request_retrain())
        m._t=45*m.fs;m._retrain_block([0]*160)
        self.assertEqual(m.state,'failed');self.assertFalse(m.connected)
        self.assertFalse(m.retrain_stats['active'])
        m=V32Modem(use_v8=False,echo=False)
        m.connected=True;m.state='data';m._retrain_attempts=2
        m._retrain_budget.take();m._retrain_budget.take()
        self.assertFalse(m.request_retrain())
        self.assertEqual(m.state,'failed');self.assertFalse(m.connected)


class LostAnswererETests(unittest.TestCase):
    """After our E the caller waits for the answerer's single E word; a burst could take it for good (line
    simulator, 9 % loss in 200 ms bursts, seed 3: the caller sat for 60 s with the answerer connected)."""

    def caller_after_e(self, bits):
        m = V32Modem(use_v8=False, echo=False)
        m._phase = 'wait'                                  # past R1: our training is out
        m._r3, m._rate, m._e3_word = 0x0999, 14400, 0xF000 | 0x0111
        m._e_deadline, m._t = 100, 200                      # past the deadline
        m._bits = type(m._bits)(bits, *( [m._bits.maxlen] if getattr(m._bits, 'maxlen', None) else []))
        m._nbits = len(bits)
        return m

    def test_ones_without_e_do_not_connect(self):
        # V.32bis 5.3.2 / 6.2: the receive rate comes from the answerer's E; ones alone are not grounds to connect.
        m = self.caller_after_e([1] * 64)
        with patch.object(V32Modem, '_restart_line', return_value=True) as restart:
            m._dd()
        restart.assert_called_once()
        self.assertFalse(m.connected)
        self.assertNotEqual(m.state, 'data')

    def test_the_restart_from_initial_training_keeps_carrier_off(self):
        rnd = random.Random(3)
        m = self.caller_after_e([rnd.getrandbits(1) for _ in range(64)])
        m._configured_rates = (14400, 9600, 4800)
        m._dd()
        self.assertFalse(m.connected)                  # no carrier / CONNECT before a real E
        self.assertTrue(m._retraining)
        self.assertIn("E not decoded", m._retrain_history[-1]["reason"])

    def test_no_e_and_no_ones_retrains(self):
        rnd = random.Random(3)
        m = self.caller_after_e([rnd.getrandbits(1) for _ in range(64)])
        with patch.object(V32Modem, '_restart_line', return_value=True) as restart:
            m._dd()
        restart.assert_called_once()
        self.assertIn("E not decoded", restart.call_args[0][0])
        self.assertFalse(m.connected)

    def test_the_e_wait_is_two_round_trips_plus_64T_plus_blocks_plus_the_measured_gap(self):
        from types import SimpleNamespace
        from v32_stream import BAUD, R3_WORD_BUDGET
        # A long path: the round-trip formula is above the R3 word budget and sets the wait.
        m = V32Modem(use_v8=False, echo=False)
        m._round_trip_samples = lambda: 2 * 8000                   # 2 s measured
        base = 2 * 16000 + 64 * m.fs / BAUD + 2 * m.blk
        self.assertEqual(m._e_wait_samples(), int(base))
        m.call_measurements = SimpleNamespace(max_gap=0.12, packets=10)
        self.assertEqual(m._e_wait_samples(), int(base + 0.12 * m.fs))
        m._round_trip_samples = lambda: 0
        self.assertEqual(m._e_wait_samples(), int(R3_WORD_BUDGET * m.fs))

    def test_a_short_path_still_waits_for_the_answerers_turnaround(self):
        from v32_stream import R3_WORD_BUDGET
        # Local line, 50 ms round trip: an El-Modem answerer's E came 0.64 s after ours. The wait must cover it,
        # and the recorded ACTS answerer's (0.88 s after ours on a 0.53 s round trip) too.
        m = V32Modem(use_v8=False, echo=False)
        m._round_trip_samples = lambda: int(0.05 * 8000)
        self.assertGreaterEqual(m._e_wait_samples(), int(0.64 * m.fs))
        self.assertEqual(m._e_wait_samples(), int(R3_WORD_BUDGET * m.fs))
        m._round_trip_samples = lambda: int(0.53 * m.fs)
        self.assertGreaterEqual(m._e_wait_samples(), int(0.88 * m.fs))

    def test_an_exhausted_budget_clears_down_without_connecting(self):
        rnd = random.Random(5)
        m = self.caller_after_e([rnd.getrandbits(1) for _ in range(64)])
        m._configured_rates = (14400, 9600, 4800)
        from call_ladder import ladder_of
        with patch.object(type(ladder_of(m)), 'admit_retrain', return_value=None):
            m._dd()
        self.assertFalse(m.connected)
        self.assertEqual(m.state, 'failed')
        self.assertIn('budget exhausted', m.failed_reason)

    def test_an_e_shaped_word_counts_only_right_after_r3(self):
        # A real E follows the answerer's R3 word (V.32bis 5.4); a random data word passes the structural match
        # about once in 2^10, which gave false Es after a lost one (line simulator, 2026-11-28).
        e_word = 0xF000 | 0x0999 | 0x0100
        for before, connects in ((0x0999, True), (0x5A3C, False)):
            with self.subTest(before=hex(before)):
                m = self.caller_after_e([0] * 64)
                m._r3, m._e_deadline = 0x0999, None
                words = {0: e_word, 16: before}
                with patch.object(m, '_word_at_end', side_effect=lambda k=0: words.get(k)), \
                        patch.object(V32Modem, '_restart_line', return_value=True):
                    m._scan_words()
                self.assertEqual(m.connected, connects)

    def test_before_the_deadline_it_keeps_waiting(self):
        rnd = random.Random(4)
        m = self.caller_after_e([rnd.getrandbits(1) for _ in range(64)])
        m._t = 50
        with patch.object(V32Modem, '_restart_line') as restart:
            m._dd()
        restart.assert_not_called()
        self.assertFalse(m.connected)


class LostAnswererTrainingTests(unittest.TestCase):
    """The answerer's TRN never located: restart through the ladder rather than clear down at once."""

    def caller_searching(self):
        m = V32Modem(use_v8=False, echo=False)
        m._rev2_at, m._locate1_shift = 8000, 10 ** 6                       # the search window is spent
        m._round_trip_samples = lambda: 800
        m._locate = lambda *a, **k: None
        return m

    def test_a_lost_answerer_training_restarts(self):
        m = self.caller_searching()
        with patch.object(V32Modem, '_restart_line', return_value=True) as restart:
            m._locate1()
        restart.assert_called_once()
        self.assertEqual(restart.call_args.args[0], "answerer TRN not found")
        self.assertFalse(restart.call_args.kwargs["connected"])
        self.assertNotEqual(m.state, 'failed')

    def test_when_the_restart_is_refused_it_clears_down(self):
        m = self.caller_searching()
        with patch.object(V32Modem, '_restart_line', return_value=False):
            m._locate1()
        self.assertEqual(m.state, 'failed')
        self.assertIn("answerer TRN not found", m.failed_reason)


class LostCallerTrainingTests(unittest.TestCase):
    """Answerer side: the caller's TRN never located restarts with AC (V.32 Figure 5b) through the ladder."""

    def answerer_searching(self):
        from v32_answer import V32Answerer
        m = V32Answerer(use_v8=False, echo=False)
        m._s_seen_at, m._mt = 1.0, 360
        m._locate = lambda *a, **k: None
        return m

    def test_a_lost_caller_training_restarts_with_ac(self):
        m = self.answerer_searching()
        m._locate_caller()
        self.assertNotEqual(m.state, 'failed')
        self.assertEqual(m.state, 'gap')
        self.assertTrue(any("restarting with AC" in str(e) for e in m.events))

    def test_an_exhausted_budget_clears_down(self):
        from call_ladder import ladder_of
        m = self.answerer_searching()
        with patch.object(type(ladder_of(m)), 'admit_retrain', return_value=None):
            m._locate_caller()
        self.assertEqual(m.state, 'failed')
        self.assertIn("caller's TRN not found", m.failed_reason)


class EWordTests(unittest.TestCase):
    def test_e_is_matched_by_structure_not_by_our_own_word(self):
        from v32_caller import is_e_word
        self.assertTrue(is_e_word(0xF591, 4800))          # Patton 1771: R3 0x0591 (B4 clear)
        self.assertTrue(is_e_word(0xF000 | 0x0991 | 0x0400, 4800))
        self.assertFalse(is_e_word(0x0591, 4800))         # R3 itself is not E
        self.assertFalse(is_e_word(0xF591, 14400))        # E for another rate
        self.assertFalse(is_e_word(0xF581, 4800))         # sync bit B11 missing
        self.assertFalse(is_e_word(0xFFFF, 4800))         # the scrambled ones after E
