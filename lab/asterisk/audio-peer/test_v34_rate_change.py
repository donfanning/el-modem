"""Section 11.6 wire tests; these do not qualify a live PCM frontend."""
import unittest

import numpy as np

import v34_data
import v34_mp
import v34_negotiation as negotiation
import v34_tx as tx
from v34_rate_change import MPScanner, RateExchange, RateQamBridge


def rotations(symbols):
    return [tx.rotation_of(z) for z in symbols]


def wire(role, length, mp_type=1, precoder=None):
    trn, sc = tx.trn_symbols(length, role, 4)
    z = tx.trn_last_rotation(trn, 4) if length else 0
    ordinary = v34_mp.build_mp(mp_type, max_c2a=14, max_a2c=14,
                              mask=0x3fff, precoder=precoder)
    prime = v34_mp.build_mp(mp_type, max_c2a=14, max_a2c=14,
                           mask=0x3fff, ack=1, precoder=precoder)
    sy, _ = tx.bit_symbols(ordinary * 3 + prime + [1] * 20, role, sc, z, 4)
    return np.concatenate((trn, sy))


class ScannerTests(unittest.TestCase):
    def test_unknown_training_and_global_rotation(self):
        for role in ('call', 'answer'):
            for length in (0, 1, 11, 1024, 6000):
                for ambiguity in range(4):
                    with self.subTest(role=role, length=length, ambiguity=ambiguity):
                        scanner = MPScanner(role)
                        events = []
                        symbols = wire(role, length)
                        for r in rotations(symbols):
                            events += scanner.feed_rotation((r + ambiguity) % 4, allow_e=True)
                            self.assertLessEqual(len(scanner.buffer), 187)
                            self.assertEqual(len(scanner.history), 23)
                        messages = [e['mp'] for e in events if e['kind'] == 'mp']
                        self.assertGreaterEqual(len(messages), 3)
                        self.assertTrue(messages[-1]['ack'])
                        self.assertEqual(scanner.e_end, len(symbols) * 2)

    def test_e_requires_both_valid_mp_and_permission(self):
        for allowed in (False, True):
            scanner = MPScanner('call')
            sy, _ = tx.bit_symbols([1] * 200, 'call', tx.Scrambler('call'))
            for r in rotations(sy):
                self.assertFalse(scanner.feed_rotation(r, allow_e=allowed))
            self.assertIsNone(scanner.e_end)
        scanner = MPScanner('call')
        for r in rotations(wire('call', 64)):
            scanner.feed_rotation(r, allow_e=False)
        self.assertTrue(scanner.have_mp)
        self.assertIsNone(scanner.e_end)

    def test_bad_crc_followed_by_recovery_and_type_zero(self):
        sc = tx.Scrambler('answer')
        bad = v34_mp.build_mp(0)
        bad[70] ^= 1
        good = v34_mp.build_mp(0, ack=1)
        sy, _ = tx.bit_symbols([0] * 24 + bad + good + [1] * 20, 'answer', sc)
        scanner = MPScanner('answer')
        events = []
        for r in rotations(sy):
            events += scanner.feed_rotation(r, allow_e=True)
        self.assertEqual([e['kind'] for e in events], ['mp', 'e'])
        self.assertEqual(events[0]['mp']['type'], 0)
        self.assertEqual(events[0]['start'], 24 + 88)
        self.assertEqual(scanner.e_end, len(sy) * 2)


class ExchangeTests(unittest.TestCase):
    def make(self, role, cap=33600, **kwargs):
        exchange = RateExchange(negotiation.offer(cap), negotiation.offer(33600),
                            role=role, initiating=role == 'call',
                            tx_baud=tx.SYMBOL_RATES[5], rx_baud=tx.SYMBOL_RATES[5], **kwargs)
        exchange.receive_s()
        return exchange

    def test_two_way_wire_downward_and_upward(self):
        # Fresh transactions with the same original ceiling: do not accidentally
        # cap the upward transaction at the previous negotiated lower rate.
        for cap in (4800, 7200, 9600, 14400, 24000, 28800, 33600):
            a, b = self.make('call', cap), self.make('answer')
            for _ in range(20):
                units = [a.next_unit(), b.next_unit()]
                for own, peer, unit in ((a, b, units[0]), (b, a, units[1])):
                    if unit is None:
                        continue
                    if unit.kind not in ('s', 'sbar', 'b1'):
                        for r in rotations(unit.symbols):
                            peer.feed_rotation(r)
                    own.transmitted(unit)
                if a.tx_ready and b.tx_ready:
                    break
            for exchange in (a, b):
                self.assertIsNone(exchange.failed)
                self.assertTrue(exchange.tx_ready)
                self.assertTrue(exchange.peer_e)
                self.assertEqual(exchange.negotiated.tx.rate, cap)
                self.assertEqual(exchange.negotiated.rx.rate, cap)
                self.assertTrue(exchange.rx_clamped)
                exchange.receive_b1(qualified=True)
                self.assertFalse(exchange.rx_clamped)

    def test_physical_completion_and_fresh_b1(self):
        e = self.make('call')
        for kind in ('s', 'sbar', 'trn', 'mp'):
            unit = e.next_unit()
            self.assertEqual(unit.kind, kind)
            e.transmitted(unit)
        for r in rotations(wire('answer', 64)):
            e.feed_rotation(r)
        # Peer E cannot bypass transmission of our first MP'.
        self.assertFalse(e.prime_sent)
        unit = e.next_unit()
        self.assertEqual(unit.kind, 'mp_prime')
        self.assertFalse(e.prime_sent)
        e.transmitted(unit)
        self.assertTrue(e.prime_sent)
        e.transmitted(e.next_unit())  # E
        b1 = e.next_unit()
        self.assertEqual(b1.kind, 'b1')
        self.assertFalse(e.tx_ready)
        p = e.negotiated.tx
        reference = v34_data.DataTx(p.rate, p.baud,
            precoder=v34_data.precoder_from_mp(p.precoder))
        sc = tx.Scrambler('call')
        expected = np.asarray(reference.data_frame([sc.step(1) for _ in range(reference.bits_per_data_frame)]))
        np.testing.assert_array_equal(b1.symbols, expected * np.sqrt(2 / reference.avg_power))
        e.transmitted(b1)
        self.assertTrue(e.tx_ready)
        self.assertEqual(e.data_sc.reg, sc.reg)
        with self.assertRaises(RuntimeError):
            e.transmitted(b1)

    def test_the_new_profile_is_warmed_before_b1_and_b1_is_unchanged(self):
        # live Astound 2026-11-25: B1's DataTx built cold with a new Type 1 precoder took ~100 ms on the transmit thread
        # and left a 155-160 ms hole across our MP'/E/B1; the profile is now warmed when the peer's MP fixes it
        import threading, time
        precoder = [911, 37, -187, -143, 141, 33]                        # a profile no other test has cached
        e = self.make('call')
        for kind in ('s', 'sbar', 'trn', 'mp'):
            e.transmitted(e.next_unit())
        for r in rotations(wire('answer', 64, precoder=precoder)):
            e.feed_rotation(r)
        for t in [t for t in threading.enumerate() if t.name == 'v34-rate-warm']:
            t.join(timeout=30)
        e.transmitted(e.next_unit())                                     # MP'
        e.transmitted(e.next_unit())                                     # E
        b1 = e.next_unit()
        self.assertEqual(b1.kind, 'b1')
        self.assertLess(e.b1_build_ms, 20.0)
        p = e.negotiated.tx
        reference = v34_data.DataTx(p.rate, p.baud, expanded=p.shaping,
            precoder=v34_data.precoder_from_mp(p.precoder), nonlinear=p.nonlinear, trellis=p.trellis)
        sc = tx.Scrambler('call')
        expected = np.asarray(reference.data_frame([sc.step(1) for _ in range(reference.bits_per_data_frame)]))
        np.testing.assert_array_equal(b1.symbols, expected * np.sqrt(2 / reference.avg_power))

    def _b1_with_unready_exact(self, precoder, zero_warmed):
        import v34_rate_change
        e = self.make('call')
        for kind in ('s', 'sbar', 'trn', 'mp'):
            e.transmitted(e.next_unit())
        for r in rotations(wire('answer', 64, precoder=precoder)):
            e.feed_rotation(r)
        # the background warm-ups would refill the caches cleared below if they finished after the clear
        import threading
        for t in [t for t in threading.enumerate() if t.name.startswith('v34-rate-warm')]:
            t.join(timeout=30)
        v34_rate_change._EXACT_POWER.pop(e._profile_key(), None)     # as if the warm-up had not finished
        p = e.negotiated.tx
        zkey = (p.rate, p.baud, bool(p.shaping), bool(p.nonlinear), p.trellis)
        if zero_warmed:
            v34_rate_change._remember(v34_rate_change._ZERO_POWER, zkey, v34_rate_change.zero_precoder_power(
                p.rate, p.baud, p.shaping, p.nonlinear, p.trellis))
        else:
            v34_rate_change._ZERO_POWER.pop(zkey, None)
        e.transmitted(e.next_unit())                                     # MP'
        e.transmitted(e.next_unit())                                     # E
        self.assertEqual(e.next_unit().kind, 'b1')
        self.assertEqual(e.b1_power_source, 'precoder-free' if zero_warmed else 'quick')
        self.assertLess(e.b1_build_ms, 30.0)
        exact = v34_data.DataTx(p.rate, p.baud, expanded=p.shaping,
            precoder=v34_data.precoder_from_mp(p.precoder), nonlinear=p.nonlinear, trellis=p.trellis)
        return e.data_tx.avg_power / exact.avg_power

    def test_b1_uses_the_per_call_precoder_free_scale_when_the_exact_one_is_not_ready(self):
        # the peer's MP precedes our B1 by a few MP frames, too soon for the exact estimate of its new precoder; the
        # precoder-free scale warmed at data-mode entry is within 0.1-0.3 % of it on live Astound precoders
        self.assertAlmostEqual(self._b1_with_unready_exact([2741, -93, -411, 77, 59, -23], True), 1.0, delta=0.005)

    def test_b1_quick_scale_before_the_per_call_warm_up_is_within_a_fraction_of_a_db(self):
        self.assertAlmostEqual(self._b1_with_unready_exact([1913, 61, -233, 45, 17, -9], False), 1.0, delta=0.03)

    def test_responder_trn_lasts_until_the_peer_mp_decodes(self):
        # Astound acknowledged none of our MPs after a fixed 0.3 s responder TRN; the responder now trains the peer at
        # least as long as the peer trained itself
        e = self.make('answer')
        kinds = []
        for _ in range(3):
            unit = e.next_unit(); kinds.append(unit.kind); e.transmitted(unit)
        self.assertEqual(kinds, ['s', 'sbar', 'trn'])
        for _ in range(4):
            unit = e.next_unit(); self.assertEqual(unit.kind, 'trn'); e.transmitted(unit)
        for r in rotations(wire('call', 64)):
            e.feed_rotation(r)
        unit = e.next_unit()
        if unit.kind == 'trn':                                           # one chunk may already be reserved
            e.transmitted(unit); unit = e.next_unit()
        self.assertEqual(unit.kind, 'mp')
        self.assertGreater(e.trn_queued, 1024)

    def test_responder_trn_stops_at_the_section_limit(self):
        e = self.make('answer')
        units = []
        while True:
            unit = e.next_unit(); e.transmitted(unit); units.append(unit)
            if unit.kind != 'trn' and unit.kind not in ('s', 'sbar'):
                break
        self.assertEqual(units[-1].kind, 'mp')
        trn = sum(len(u.symbols) for u in units if u.kind == 'trn')
        self.assertLessEqual(trn, int(2.0 * tx.SYMBOL_RATES[5]))
        self.assertGreater(trn, int(1.9 * tx.SYMBOL_RATES[5]))

    def test_the_initiator_trn_is_unchanged(self):
        e = self.make('call')
        kinds = [e.next_unit().kind for _ in range(4)]
        self.assertEqual(kinds, ['s', 'sbar', 'trn', 'mp'])

    def test_an_evicted_estimator_cache_does_not_reach_the_transmit_thread(self):
        # a warm flag outliving the 128-entry LRU would recompute at B1; the stored pair is used instead
        import threading
        import v34_rate_change
        precoder = [1555, 72, -301, 19, 44, -7]
        e = self.make('call')
        for kind in ('s', 'sbar', 'trn', 'mp'):
            e.transmitted(e.next_unit())
        for r in rotations(wire('answer', 64, precoder=precoder)):
            e.feed_rotation(r)
        for t in [t for t in threading.enumerate() if t.name == 'v34-rate-warm']:
            t.join(timeout=30)
        self.assertIn(e._profile_key(), v34_rate_change._EXACT_POWER)
        v34_data.DataTx._estimate_power_cached.cache_clear()              # evicted
        e.transmitted(e.next_unit())                                     # MP'
        e.transmitted(e.next_unit())                                     # E
        self.assertEqual(e.next_unit().kind, 'b1')
        self.assertEqual(e.b1_power_source, 'exact')
        self.assertLess(e.b1_build_ms, 30.0)

    def test_lookahead_preserves_physical_barrier_and_order(self):
        e = self.make('call')
        queued = [e.next_unit() for _ in range(4)]
        self.assertEqual([u.kind for u in queued], ['s', 'sbar', 'trn', 'mp'])
        with self.assertRaises(RuntimeError):
            e.transmitted(queued[1])
        for unit in queued:
            e.transmitted(unit)
        for r in rotations(wire('answer', 32)):
            e.feed_rotation(r)
        p1, p2 = e.next_unit(), e.next_unit()
        self.assertEqual([p1.kind, p2.kind], ['mp_prime', 'mp_prime'])
        self.assertFalse(e.prime_sent)
        e.transmitted(p1)
        end = e.next_unit()
        self.assertEqual(end.kind, 'e')
        with self.assertRaises(RuntimeError):
            e.transmitted(end)
        e.transmitted(p2)
        e.transmitted(end)
        b1 = e.next_unit()
        self.assertIsNone(e.next_unit())
        self.assertFalse(e.tx_ready)
        e.transmitted(b1)
        self.assertTrue(e.tx_ready)
        limited = self.make('call')
        for _ in range(32):
            limited.next_unit()
        with self.assertRaises(RuntimeError):
            limited.next_unit()

    def test_type_zero_retains_previous_precoder(self):
        old = negotiation.offer(33600)
        old['precoder'] = [323, 0, -162, 16, -8, 36]
        e = RateExchange(negotiation.offer(33600), old, role='call', initiating=True,
                         tx_baud=tx.SYMBOL_RATES[5], rx_baud=tx.SYMBOL_RATES[5])
        e.receive_s()
        for r in rotations(wire('answer', 32, mp_type=0)):
            e.feed_rotation(r)
        self.assertEqual(e.negotiated.tx.precoder, tuple(old['precoder']))

    def test_peer_e_can_replace_lost_prime(self):
        e = self.make('call')
        for _ in range(4):
            e.transmitted(e.next_unit())
        sc = tx.Scrambler('answer')
        ordinary = v34_mp.build_mp(1, **negotiation.offer(33600))
        sy, z = tx.bit_symbols(ordinary * 3, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        prime = e.next_unit()
        self.assertEqual(prime.kind, 'mp_prime')
        e.transmitted(prime)
        sy, _ = tx.bit_symbols([1] * 20, 'answer', sc, z)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertFalse(e.peer_prime)
        self.assertTrue(e.peer_e)
        self.assertEqual(e.next_unit().kind, 'e')
        e.receive_b1(qualified=False)
        self.assertTrue(e.rx_clamped)
        with self.assertRaises(RuntimeError):
            e.receive_b1(qualified=True)

    @staticmethod
    def _zero_rate_mp(ack, c2a=0, a2c=0, mask=0):
        """A CRC-valid Type 0 MP with the given rate fields (build_mp refuses the zeros a cleardown uses)."""
        bits = v34_mp.build_mp(0, max_c2a=1, max_a2c=1, ack=ack, mask=mask)
        bits[20:24] = [(c2a >> i) & 1 for i in range(4)]       # fields are LSB first
        bits[24:28] = [(a2c >> i) & 1 for i in range(4)]
        info = bits[18:34] + bits[35:51] + bits[52:68]
        crc = v34_mp.crc16(info)
        bits[69:85] = [(crc >> i) & 1 for i in range(16)]
        parsed = v34_mp.parse_mp(bits)
        assert parsed is not None and (parsed['max_c2a'], parsed['max_a2c'], parsed['ack']) == (c2a, a2c, ack)
        return bits

    def test_a_zero_zero_mp_is_a_cleardown_answered_with_mp_prime(self):
        # V.34 11.7.2: answer the initiator's zero/zero MP with MP', then terminate once its MP' has arrived and ours
        # is out. Heights BBS (12-20) cleared down this way during our 11.6 exchange; we used to retrain.
        e = self.make('call')
        for _ in range(4):
            e.transmitted(e.next_unit())                  # S, S-bar, TRN, our MP
        sc = tx.Scrambler('answer')
        sy, _ = tx.bit_symbols(self._zero_rate_mp(0) * 2 + self._zero_rate_mp(1) * 2, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertTrue(e.cleardown)
        self.assertTrue(e.peer_prime)
        self.assertIsNone(e.failed)                       # our MP' is not out yet
        unit = e.next_unit()
        self.assertEqual(unit.kind, 'mp_prime')
        e.transmitted(unit)
        self.assertEqual(e.failed, RateExchange.CLEARDOWN)
        self.assertIsNone(e.next_unit())                  # no E, no B1

    def test_a_cleardown_waits_for_the_peer_mp_prime(self):
        e = self.make('call')
        for _ in range(4):
            e.transmitted(e.next_unit())
        sc = tx.Scrambler('answer')
        sy, z = tx.bit_symbols(self._zero_rate_mp(0) * 2, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        unit = e.next_unit()
        self.assertEqual(unit.kind, 'mp_prime')
        e.transmitted(unit)
        self.assertTrue(e.cleardown)
        self.assertIsNone(e.failed)                       # the peer's MP' has not arrived
        self.assertEqual(e.next_unit().kind, 'mp_prime')
        sy, _ = tx.bit_symbols(self._zero_rate_mp(1) * 2, 'answer', sc, z)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertEqual(e.failed, RateExchange.CLEARDOWN)

    def test_a_cleardown_that_stalls_still_ends_as_a_cleardown(self):
        e = self.make('call', rtd=.5)
        for _ in range(4):
            e.transmitted(e.next_unit())
        e.mark_sbar_start(1.0)
        sc = tx.Scrambler('answer')
        sy, _ = tx.bit_symbols(self._zero_rate_mp(0) * 2, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertIsNotNone(e.check_timeout(100))
        self.assertTrue(e.cleardown)                      # the live wrapper ends the call, not a retrain

    def test_an_e_during_a_cleardown_is_ignored_and_the_timeout_still_runs(self):
        # Codex 1554 (1): an unexpected E after our MP' must not mark peer_e (which stopped the timeout, and could lead
        # the live poll into B1 with nothing negotiated).
        e = self.make('call', rtd=.5)
        e.mark_sbar_start(0)
        for _ in range(4):
            e.transmitted(e.next_unit())
        sc = tx.Scrambler('answer')
        sy, z = tx.bit_symbols(self._zero_rate_mp(0) * 2, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        e.transmitted(e.next_unit())                      # our MP'
        sy, _ = tx.bit_symbols([1] * 40, 'answer', sc, z)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertFalse(e.peer_e)
        self.assertIsNotNone(e.check_timeout(100))
        self.assertTrue(e.cleardown)

    def test_an_mp_prime_before_the_cleardown_does_not_complete_it(self):
        # Codex 1554 (2): an ordinary MP' acknowledged before the zero/zero MP is not the peer's cleardown MP'.
        e = self.make('call', rtd=.5)
        e.mark_sbar_start(0)
        for _ in range(4):
            e.transmitted(e.next_unit())
        sc = tx.Scrambler('answer')
        ordinary = v34_mp.build_mp(1, max_c2a=12, max_a2c=12, mask=0xfff, ack=1)
        sy, _ = tx.bit_symbols(ordinary * 2 + self._zero_rate_mp(0) * 2, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertTrue(e.cleardown)
        self.assertFalse(e.peer_prime)
        e.transmitted(e.next_unit())                      # our MP'
        self.assertIsNone(e.failed)                       # still waiting for the zero/zero MP'

    def test_a_completed_cleardown_keeps_its_reason_past_the_timeout(self):
        e = self.make('call', rtd=.5)
        e.mark_sbar_start(0)
        for _ in range(4):
            e.transmitted(e.next_unit())
        sc = tx.Scrambler('answer')
        sy, _ = tx.bit_symbols(self._zero_rate_mp(0) * 2 + self._zero_rate_mp(1) * 2, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        e.transmitted(e.next_unit())
        self.assertEqual(e.check_timeout(100), RateExchange.CLEARDOWN)

    def test_an_mp_that_permits_no_rate_is_a_cleardown(self):
        # End of the Line sent 13/0 and Basement 15/15, both with an empty mask (2026-12-26). They leave without the
        # zero/zero MP' of 11.7.2.3: our MP' ends it.
        for c2a, a2c in ((13, 0), (15, 15), (12, 12)):
            with self.subTest(c2a=c2a, a2c=a2c):
                e = self.make('call')
                for _ in range(4):
                    e.transmitted(e.next_unit())
                sy, _ = tx.bit_symbols(self._zero_rate_mp(0, c2a, a2c) * 2, 'answer', tx.Scrambler('answer'))
                for r in rotations(sy):
                    e.feed_rotation(r)
                self.assertTrue(e.cleardown)
                self.assertIsNone(e.failed)
                unit = e.next_unit()
                self.assertEqual(unit.kind, 'mp_prime')
                e.transmitted(unit)
                self.assertEqual(e.failed, RateExchange.CLEARDOWN)

    def test_a_single_zero_rate_is_not_a_cleardown(self):
        e = self.make('call')
        sc = tx.Scrambler('answer')
        sy, _ = tx.bit_symbols(self._zero_rate_mp(0, c2a=0, a2c=12, mask=0xfff) * 3, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertFalse(e.cleardown)
        self.assertIn('zero MP directional rate', e.failed)

    def test_changed_fields_fail_without_unclamping(self):
        e = self.make('call')
        sc = tx.Scrambler('answer')
        bits = v34_mp.build_mp(1, **negotiation.offer(33600)) * 2
        bits += v34_mp.build_mp(1, ack=1, **negotiation.offer(24000))
        sy, _ = tx.bit_symbols(bits, 'answer', sc)
        for r in rotations(sy):
            e.feed_rotation(r)
        self.assertIn('changed coding', e.failed)
        self.assertTrue(e.rx_clamped)
        self.assertIsNone(e.next_unit())

    def test_timeouts_and_b1_barrier(self):
        for initiating in (True, False):
            for cme in (True, False):
                e = RateExchange(negotiation.offer(33600), negotiation.offer(33600),
                    role='call', initiating=initiating, tx_baud=3200, rx_baud=3200,
                    rtd=.5, cme=cme)
                limit = 30 if cme else 2.5 + (2 if initiating else 3) * .5
                self.assertIsNone(e.check_timeout(100))  # transition not transmitted yet
                e.mark_sbar_start(4)
                self.assertIsNone(e.check_timeout(4 + limit - .001))
                self.assertIn('full retrain', e.check_timeout(4 + limit))
        with self.assertRaises(RuntimeError):
            self.make('call').receive_b1(qualified=True)
        for n in (0, 10000):
            with self.assertRaises(ValueError):
                self.make('answer', trn_symbols=n)

    def test_initiator_keeps_receiving_until_peer_s(self):
        e = RateExchange(negotiation.offer(33600), negotiation.offer(33600),
            role='call', initiating=True, tx_baud=3200, rx_baud=3200)
        self.assertFalse(e.rx_clamped)
        with self.assertRaises(RuntimeError):
            e.feed_rotation(0)
        e.receive_s()
        self.assertTrue(e.rx_clamped)
        self.assertEqual(e.feed_rotation(0), [])

    def test_qam_bridge_drains_old_data_without_resetting_shaper(self):
        baud, fc = tx.SYMBOL_RATES[5], 1959.1836734693877
        e = RateExchange(negotiation.offer(24000), negotiation.offer(33600),
            role='call', initiating=True, tx_baud=baud, rx_baud=baud,
            tx_carrier=fc, rx_carrier=fc, trn_symbols=64)
        qam = tx.StreamQam(baud, fc, 1000)
        reference = tx.StreamQam(baud, fc, 1000)
        qam.set_constellation(16)
        reference.set_constellation(16)
        old = np.tile(np.asarray([1 + 3j, -3 + 1j, -1 - 3j, 3 - 1j]), 300)
        qam.push(old)
        reference.push(old)
        np.testing.assert_array_equal(qam.read(13), reference.read(13))
        queue, history, buffered = list(qam.queue), list(qam.history), qam.buf.copy()

        def data_fill(q, exchange):
            encoder = exchange.data_tx
            bits = [exchange.data_sc.step(1) for _ in range(encoder.bits_per_data_frame)]
            q.push(np.asarray(encoder.data_frame(bits)) * np.sqrt(q.power / encoder.avg_power))

        bridge = RateQamBridge(qam, e, data_fill)
        self.assertEqual(qam.queue, queue)
        self.assertEqual(qam.history, history)
        np.testing.assert_array_equal(qam.buf, buffered)
        # Well before the old/new pulse overlap, old PCM is bit-identical.
        np.testing.assert_array_equal(bridge.read(160), reference.read(160))
        self.assertFalse(e.tx_ready)
        e.receive_s()
        for r in rotations(wire('answer', 32)):
            e.feed_rotation(r)
        for _ in range(100):
            self.assertEqual(len(bridge.read(160)), 160)
            if e.tx_ready:
                break
        self.assertTrue(e.tx_ready)
        self.assertEqual(qam.constellation, 16)
        self.assertEqual(qam.power, tx.constellation_power(16))
        self.assertEqual(qam.underrun_symbols if hasattr(qam, 'underrun_symbols') else 0, 0)
        self.assertEqual(e.transition_at, (len(old) + 128) / baud)
        self.assertTrue(e.rx_clamped)  # no receive-side qualification supplied


class CleardownEndsTheCallTests(unittest.TestCase):
    def test_the_session_ends_with_the_cleardown_and_waits_through_a_retrain(self):
        """Basement, 2026-12-26: NO CARRIER came 10 s after the goodbye had been read."""
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from modem_dce import OnlineAudioSession
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        for cls, name in ((V34Modem, 'caller'), (V34AnswerModem, 'answerer')):
            for cleardown in (True, False):
                with self.subTest(cls.__name__, cleardown=cleardown):
                    m = cls(with_v8=False)
                    m.state, m._phase, m.bit_rate = 'data', 'p2', 33600
                    setattr(m, name, SimpleNamespace(
                        rx=lambda x: None, events=[], failed_reason=None, stage='data', data_rate=33600, rx_rate=33600,
                        info0c=dict(rate3429=1), _rate_cleardown=cleardown, _rate_retrain_reason='the exchange ended'))
                    session = object.__new__(OnlineAudioSession)
                    session._v22, session._auto, session._was_up, session._carrier_down_at = m, None, True, None
                    session._created = session._last_rtp_at = time.monotonic()
                    session._carrier_loss_seconds, session._want_v42 = 10.0, False
                    with patch.object(m, 'request_retrain') as retrain:
                        m.feed_pcm(bytes(320))
                    session._track_carrier()
                    self.assertEqual((session.link_lost, retrain.called), (cleardown, not cleardown))


if __name__ == '__main__':
    unittest.main()
