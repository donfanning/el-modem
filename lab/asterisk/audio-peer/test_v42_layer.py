#!/usr/bin/env python3
"""V42Layer: two engines wired bit-for-bit, one calling and one answering."""
import os
import unittest
from unittest import mock
import time
from collections import deque
from unittest.mock import patch

import v42_lapm
from v42_detect import ADP_ARM_BITS, adp_bits
from v42_layer import V42Layer, _Framer
from v42bis import N6


class BitEngine(V42Layer):
    def __init__(self, rate=9600):
        self.bit_rate = rate
        self._v42_setup()
        self.q = deque()
        self.fr = _Framer()
        self.out = bytearray()

    def _plain_tx_bit(self):
        return self.q.popleft() if self.q else 1

    def _plain_feed_bytes(self, data):
        for v in data:
            self.q.extend([0] + [(v >> i) & 1 for i in range(8)] + [1])

    def _plain_feed_marks(self, n):
        self.q.extend([1] * n)

    def _plain_rx_bits(self, bits):
        return self.fr.push(list(bits))


def pump(a, b, bits):
    for _ in range(bits):
        ba, bb = a.v42_tx_bit(), b.v42_tx_bit()
        a.out += a.v42_rx_bits([bb])
        b.out += b.v42_rx_bits([ba])
        a.out += a.v42_read()
        b.out += b.v42_read()


class V42LayerTests(unittest.TestCase):
    def test_opt_in_adp_trace_records_exact_async_bytes_and_mark_gaps(self):
        with patch.dict("os.environ", {"V42_CAPTURE_DETECTOR": "1"}):
            caller = BitEngine()
            caller.start_v42(True, rate=9600)
            caller.v42_tx_bits(ADP_ARM_BITS + 10)
            caller.v42_rx_bits(adp_bits(repeats=2))

        self.assertEqual(caller._v42_adp_detector.result, "v42")
        trace = caller.v42_adp_trace()
        self.assertEqual(bytes.fromhex(trace["bytes_hex"]), b"ECEC")
        self.assertEqual(trace["mark_gaps"], [None, 8, 8, 8])
        self.assertFalse(trace["truncated"])
        self.assertEqual(trace["byte_limit"], V42Layer.ADP_TRACE_LIMIT)

    def test_adp_trace_is_off_by_default(self):
        caller = BitEngine()
        caller.start_v42(True, rate=9600)
        self.assertIsNone(caller.v42_adp_trace())

    def test_response_role_i_frame_marks_layer_lost_without_payload_delivery(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        self.assertTrue(answerer._v42_ever_established)

        # A valid-FCS response-address I frame is not a legal V.42 frame type.
        # Exercise the full V42Layer receive/check path, not just V42Link.
        frame = bytes((answerer._v42.cmd_addr, 0, 0)) + b"must not reach DTE"
        wire = (v42_lapm.FLAG_BITS + v42_lapm._stuffed(frame)
                + v42_lapm.FLAG_BITS)
        answerer.v42_rx_bits(wire)

        self.assertTrue(answerer.v42_lost)
        self.assertEqual(answerer.v42_mode, "lost")
        self.assertTrue(answerer._v42_ever_established)
        self.assertEqual(answerer.v42_read(), b"")
        self.assertEqual(answerer._v42._out, b"")

        answerer.start_v42(False, rate=9600)
        self.assertFalse(answerer._v42_ever_established)

    @mock.patch.dict(os.environ, {"V42_XID_COMPACT": "0"})     # TEST is advertised only by the full XID
    def test_test_loopback_primitive_is_exposed_through_control_function_layer(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        payload = bytes(range(96))
        self.assertTrue(caller.v42_request_test(payload))
        pump(caller, answerer, 9600)
        self.assertEqual(answerer.v42_read_test_indication(), payload)
        self.assertIsNone(answerer.v42_read_test_indication())
        # V.42's control function chooses to return the test information; the
        # error-control layer exposes the indication rather than inventing a
        # response policy itself.
        self.assertTrue(answerer.v42_request_test(payload))
        pump(caller, answerer, 9600)
        self.assertEqual(caller.v42_read_test_indication(), payload)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

    def test_v42bis_reset_is_exposed_through_layer_at_dte_boundary(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(1, 1024, 8))
        answerer.start_v42(False, rate=9600, compression=(1, 1024, 8))
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        before = b"layer reset prefix; " * 120
        after = b"layer reset suffix"
        caller.v42_feed_bytes(before)
        self.assertTrue(caller.v42_request_compression_reset())
        self.assertFalse(answerer.v42_request_compression_reset())
        caller.v42_feed_bytes(after)
        pump(caller, answerer, 9600 * 10)
        self.assertEqual(bytes(answerer.out), before + after)

    def test_v42bis_c_error_marks_layer_lost_instead_of_delivering_corrupt_data(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(1, 1024, 8))
        answerer.start_v42(False, rate=9600, compression=(1, 1024, 8))
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        answerer._v42._dec.compressed = True
        invalid_codeword = answerer._v42._dec.c1.to_bytes(2, "little")
        answerer._v42._on_i(bytes((answerer._v42.cmd_addr, 0, 0)) + invalid_codeword)
        answerer._v42_check()
        self.assertEqual(answerer._v42.state, "lapm")
        self.assertEqual(answerer.v42_mode, "lost")
        self.assertTrue(answerer.v42_lost)
        self.assertEqual(answerer.v42_read(), b"")

    def test_c_error_rejects_following_i_frame_in_same_rx_batch(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(3, 1024, 8),
                         compression_recovery=True)
        answerer.start_v42(False, rate=9600, compression=(3, 1024, 8),
                           compression_recovery=True)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        decoder = answerer._v42._dec
        decoder.compressed = True
        invalid = decoder.c1.to_bytes(2, "little")
        valid_after_error = (N6 + ord("X")).to_bytes(2, "little")
        tx = caller._v42
        # The C-ERROR frame also polls us, so it exercises the mandatory
        # immediate RNR(F=1) response as well as the corrupted dictionary.
        tx._send(bytes((tx.cmd_addr, 0, 1)) + invalid)
        tx._send(bytes((tx.cmd_addr, 2, 0)) + valid_after_error)
        wire = list(tx._tx)
        tx._tx.clear()

        # Both valid-FCS I-frames arrive within one RTP/audio receive batch.
        answerer._v42.rx_bits(wire)
        answerer._v42_check()
        self.assertEqual(answerer.v42_mode, "recovering")
        self.assertTrue(answerer._v42._local_busy)
        self.assertEqual(answerer._v42.vr, 1)
        self.assertEqual(answerer._v42._out, b"")
        self.assertEqual(answerer._v42_recovery_stats["c_error_input_octets"],
                         len(invalid))
        parser = v42_lapm._Hdlc()
        responses = []
        for bit in list(answerer._v42._tx) + v42_lapm.FLAG_BITS:
            responses.extend(parser.push(bit))
        self.assertTrue(any(
            valid and (frame[1] & 0xEF) == v42_lapm.RNR and frame[2] & 1
            for frame, valid in responses
        ))

    def test_v42bis_c_error_reestablishes_lapm_and_resets_both_dictionaries(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(3, 1024, 8),
                         compression_recovery=True)
        answerer.start_v42(False, rate=9600, compression=(3, 1024, 8),
                           compression_recovery=True)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        old_decoder = answerer._v42._dec
        answerer._v42._dec.compressed = True
        invalid_codeword = old_decoder.c1.to_bytes(2, "little")
        answerer._v42._on_i(bytes((answerer._v42.cmd_addr, 0, 0)) + invalid_codeword)
        answerer._v42_check()
        self.assertEqual(answerer.v42_mode, "recovering")
        held_outbound = b"queued while LAPM dictionaries are reset" * 4
        answerer.v42_feed_bytes(held_outbound)

        pump(caller, answerer, 9600 * 8)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        self.assertIsNot(answerer._v42._dec, old_decoder)
        self.assertIsNotNone(caller._v42._enc)
        self.assertIsNotNone(answerer._v42._dec)

        suffix = b"payload after synchronized compression recovery" * 5
        caller.v42_feed_bytes(suffix)
        pump(caller, answerer, 9600 * 3)
        self.assertEqual(bytes(answerer.out), suffix)
        self.assertEqual(bytes(caller.out), held_outbound)

    def test_simultaneous_v42bis_c_error_reestablishes_both_directions(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(3, 1024, 8),
                         compression_recovery=True)
        answerer.start_v42(False, rate=9600, compression=(3, 1024, 8),
                           compression_recovery=True)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        # Queue both reverse directions before C-ERROR. Each endpoint's RNR
        # then blocks the other's drain, the bilateral case that used to
        # leave both layers stuck until the overall recovery deadline.
        caller.v42_feed_bytes(bytes(range(256)) * 8)
        answerer.v42_feed_bytes(bytes(reversed(range(256))) * 8)
        old_links = (caller._v42, answerer._v42)

        # Both decoders lose compression synchronization before either control
        # function completes release. This exercises the simultaneous-DISC
        # collision and ensures only the caller starts the fresh SABME exchange.
        for engine in (caller, answerer):
            decoder = engine._v42._dec
            decoder.compressed = True
            invalid = decoder.c1.to_bytes(2, "little")
            link = engine._v42
            link._on_i(bytes((link.cmd_addr, 0, 0)) + invalid)
            engine._v42_check()
            self.assertEqual(engine.v42_mode, "recovering")

        pump(caller, answerer, 9600 * 20)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        self.assertEqual(caller._v42_recovery_stats["completed"], 1)
        self.assertEqual(answerer._v42_recovery_stats["completed"], 1)
        self.assertTrue(any("peer remained busy for T401" in event
                            for link in old_links for event in link.events))

        caller_payload = b"caller after simultaneous compression error" * 3
        answerer_payload = b"answerer after simultaneous compression error" * 3
        caller_start, answerer_start = len(caller.out), len(answerer.out)
        caller.v42_feed_bytes(caller_payload)
        answerer.v42_feed_bytes(answerer_payload)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual(bytes(answerer.out[answerer_start:]), caller_payload)
        self.assertEqual(bytes(caller.out[caller_start:]), answerer_payload)

    def test_c_error_peer_disc_during_reverse_drain_restarts_instead_of_failing(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(3, 1024, 8),
                         compression_recovery=True)
        answerer.start_v42(False, rate=9600, compression=(3, 1024, 8),
                           compression_recovery=True)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        # The caller has reverse data to drain; the answerer does not. As its
        # DISC reaches the still-draining caller, that early peer release must
        # advance recovery instead of being mistaken for link failure.
        caller.v42_feed_bytes(bytes(range(256)) * 8)
        for engine in (caller, answerer):
            decoder = engine._v42._dec
            decoder.compressed = True
            link = engine._v42
            link._on_i(bytes((link.cmd_addr, 0, 0))
                       + decoder.c1.to_bytes(2, "little"))
            engine._v42_check()

        pump(caller, answerer, 9600 * 8)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        self.assertEqual((caller._v42_recovery_stats["completed"],
                          answerer._v42_recovery_stats["completed"]), (1, 1))
        self.assertFalse(caller.v42_lost or answerer.v42_lost)

        caller_payload = b"after early peer DISC" * 4
        answerer_payload = b"after early peer DISC in reverse" * 4
        caller_start, answerer_start = len(caller.out), len(answerer.out)
        caller.v42_feed_bytes(caller_payload)
        answerer.v42_feed_bytes(answerer_payload)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual(bytes(answerer.out[answerer_start:]), caller_payload)
        self.assertEqual(bytes(caller.out[caller_start:]), answerer_payload)

    def test_c_error_recovery_preserves_queued_data_on_both_sides(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600, compression=(3, 1024, 8),
                         compression_recovery=True)
        answerer.start_v42(False, rate=9600, compression=(3, 1024, 8),
                           compression_recovery=True)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        # Queue the detecting side's reverse-direction payload before C-ERROR;
        # its recovery procedure must drain this direction before DISC.
        answerer_pending = b"answerer data that must drain before DISC" * 4
        answerer.v42_feed_bytes(answerer_pending)

        decoder = answerer._v42._dec
        decoder.compressed = True
        invalid = decoder.c1.to_bytes(2, "little")
        tx = caller._v42
        tx._queue_i(invalid)
        tx._send_i(*tx._unacked[-1])
        for _ in range(9600):
            answerer.v42_rx_bits([caller.v42_tx_bit()])
            answerer.out += answerer.v42_read()
            if answerer._v42_recovery_stage == "drain":
                break
        self.assertEqual(answerer._v42_recovery_stage, "drain")

        # Deliver the busy indication before the caller accepts the queued
        # payload, so it is still raw DTE data rather than a sent I-frame.
        for _ in range(9600):
            caller_bit = caller.v42_tx_bit()
            answerer_bit = answerer.v42_tx_bit()
            caller.v42_rx_bits([answerer_bit])
            answerer.v42_rx_bits([caller_bit])
            caller.out += caller.v42_read()
            answerer.out += answerer.v42_read()
            if caller._v42._peer_busy:
                break
        self.assertTrue(caller._v42._peer_busy)

        # This DTE data arrives on the peer after RNR and before DISC. It is in
        # the old link's unsent DTE queue when the peer accepts orderly release.
        caller_pending = b"caller data held by peer RNR" * 4
        held_after_error = b"answerer data held after C-ERROR" * 4
        caller.v42_feed_bytes(caller_pending)
        caller._v42._cq.append(b"\x01\x02")  # an already-compressed frame cannot be replayed
        answerer.v42_feed_bytes(held_after_error)

        pump(caller, answerer, 9600 * 10)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        self.assertEqual(bytes(answerer.out), caller_pending)
        self.assertEqual(bytes(caller.out), answerer_pending + held_after_error)
        self.assertEqual(caller._v42_recovery_stats["requeued_dte_bytes"],
                         len(caller_pending))
        self.assertEqual(caller._v42_recovery_stats["discarded_encoded_octets"], 2)
        self.assertEqual(answerer._v42_recovery_stats["completed"], 1)
        self.assertEqual(answerer._v42_recovery_stats["c_error_input_octets"],
                         len(invalid))

    def test_v42bis_recovery_timeout_marks_link_lost(self):
        engine = BitEngine()
        engine.start_v42(True, rate=9600, compression=(1, 1024, 8),
                         compression_recovery=True)
        engine.v42_mode = "recovering"
        engine._v42_recovery_stage = "establish"
        engine._v42_recovery_deadline = time.monotonic() - 0.001
        engine._v42_check()
        self.assertTrue(engine.v42_lost)
        self.assertIn("re-establishment timed out", engine._v42.events[-1])

    def test_connected_lapm_n400_exhaustion_marks_layer_lost_without_raw_fallback(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        link = caller._v42
        # Simulate each T401 expiry at the production link state boundary.
        # The LAPM suite separately drives the bit-clock timer and retry count.
        for _ in range(v42_lapm.N400 + 1):
            if link.state != "lapm":
                break
            link._t401_expired()
            caller._v42_check()

        self.assertEqual(link.state, "down")
        self.assertTrue(caller.v42_lost)
        self.assertEqual(caller.v42_mode, "lost")
        caller.v42_feed_bytes(b"must not leak into raw mode")
        self.assertEqual(list(caller.q), [])
        self.assertEqual(caller.v42_read(), b"")
        self.assertEqual(caller.v42_tx_bit(), 1)

    def test_v42bis_recovery_deadline_is_not_extended_by_link_restart(self):
        engine = BitEngine()
        engine.start_v42(True, rate=9600, compression=(1, 1024, 8),
                         compression_recovery=True)
        engine.v42_mode = "recovering"
        engine._v42_recovery_stage = "release"
        deadline = time.monotonic() + 1.0
        engine._v42_recovery_deadline = deadline
        engine._v42_bits = 1234
        engine._v42_restart_link(calling=True)
        self.assertEqual(engine._v42_recovery_deadline, deadline)
        self.assertEqual(engine._v42_bits, 0)
        engine._v42.close()

    def test_v42bis_recovery_hold_overflow_fails_closed(self):
        engine = BitEngine()
        engine.start_v42(True, rate=9600, compression=(1, 1024, 8),
                         compression_recovery=True)
        engine.v42_mode = "recovering"
        engine._v42_recovery_stage = "establish"
        engine._v42_recovery_deadline = time.monotonic() + 1.0
        engine._v42_recovery_hold_limit = 4

        engine.v42_feed_bytes(b"safe")
        self.assertEqual(engine.v42_mode, "recovering")
        self.assertEqual(bytes(engine._v42_hold), b"safe")
        engine.v42_feed_bytes(b"!")

        self.assertTrue(engine.v42_lost)
        self.assertEqual(engine._v42_recovery_stage, "failed")
        self.assertEqual(bytes(engine._v42_hold), b"")
        self.assertEqual(list(engine.q), [])  # never leak bytes into raw fallback
        self.assertEqual(engine.v42_read(), b"")
        self.assertIn("DTE data exceeded recovery hold limit", engine._v42.events[-1])
        engine._v42.close()

    @patch.dict(os.environ, V42_NATIVE="0")                     # reaches into the decoder; the compiled one: test_v42bis
    def test_all_v42bis_c_error_conditions_recover_in_both_lapm_roles(self):
        import v42bis

        cases = ("stepup", "current-code", "empty-code", "reserved-command")
        for receive_role in ("caller", "answerer"):
            for case in cases:
                with self.subTest(receive_role=receive_role, condition=case):
                    caller, answerer = BitEngine(), BitEngine()
                    caller.start_v42(True, rate=9600, compression=(3, 1024, 8),
                                     compression_recovery=True)
                    answerer.start_v42(False, rate=9600, compression=(3, 1024, 8),
                                       compression_recovery=True)
                    pump(caller, answerer, 9600 * 4)
                    sender, receiver = ((answerer, caller) if receive_role == "caller"
                                        else (caller, answerer))
                    decoder = receiver._v42._dec
                    if case == "reserved-command":
                        invalid = bytes((decoder.escape, 9))
                    else:
                        decoder.compressed = True
                        if case == "stepup":
                            decoder.c2 = decoder.n1
                            codeword = v42bis.STEPUP
                        elif case == "current-code":
                            codeword = decoder.d.c1
                        else:
                            codeword = v42bis.N5
                            decoder.d.c1 = v42bis.N5 + 1
                        invalid = codeword.to_bytes(2, "little")

                    tx = sender._v42
                    tx._queue_i(invalid)
                    tx._send_i(*tx._unacked[-1])
                    pump(caller, answerer, 9600 * 8)
                    self.assertEqual((caller.v42_mode, answerer.v42_mode),
                                     ("lapm", "lapm"))
                    self.assertFalse(receiver.v42_lost)
                    self.assertEqual(bytes(receiver.out), b"")

                    suffix = (f"post-recovery {receive_role} {case} ".encode("ascii")
                              * 8)
                    sender.v42_feed_bytes(suffix)
                    pump(caller, answerer, 9600 * 3)
                    self.assertEqual(bytes(receiver.out), suffix)

    def test_connected_parameter_renegotiation_is_exposed_through_layer(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        self.assertTrue(caller.v42_renegotiate_parameters(
            tx_n401=32, rx_n401=24, tx_k=4, rx_k=3
        ))
        caller.v42_feed_bytes(b"queued while renegotiating")
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller._v42.tx_n401, caller._v42.rx_n401,
                          caller._v42.tx_k, caller._v42.rx_k), (32, 24, 4, 3))
        self.assertEqual((answerer._v42.rx_n401, answerer._v42.tx_n401,
                          answerer._v42.rx_k, answerer._v42.tx_k), (32, 24, 4, 3))
        self.assertEqual(bytes(answerer.out), b"queued while renegotiating")

    def test_connected_parameter_renegotiation_answerer_initiated(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        caller_payload = b"caller data held behind connected XID"
        answerer_payload = b"answerer data held behind connected XID"
        self.assertTrue(answerer.v42_renegotiate_parameters(
            tx_n401=24, rx_n401=32, tx_k=3, rx_k=4
        ))
        caller.v42_feed_bytes(caller_payload)
        answerer.v42_feed_bytes(answerer_payload)
        pump(caller, answerer, 9600 * 4)

        self.assertEqual(answerer._v42.tx_n401, 24)
        self.assertGreaterEqual(answerer._v42.rx_n401, 32)
        self.assertEqual(answerer._v42.tx_n401, caller._v42.rx_n401)
        self.assertEqual(answerer._v42.rx_n401, caller._v42.tx_n401)
        self.assertEqual((answerer._v42.tx_k, answerer._v42.rx_k), (3, 4))
        self.assertEqual((answerer._v42.tx_k, answerer._v42.rx_k),
                         (caller._v42.rx_k, caller._v42.tx_k))
        self.assertEqual(bytes(caller.out), answerer_payload)
        self.assertEqual(bytes(answerer.out), caller_payload)

    def test_explicit_xid_policy_is_passed_to_lapm_link(self):
        engine = BitEngine()
        engine.start_v42(True, rate=9600, xid_fallback=False)
        self.assertFalse(engine._v42.xid_fallback)
        # The value is retained in the parameters used if ADP detection later
        # replaces the provisional link with direct V.42 establishment.
        self.assertFalse(engine._v42_params[-1])

    def test_strict_xid_attempt_does_not_fall_back_at_layer_deadline(self):
        """An unanswered XID must exhaust LAPM's N400 before raw fallback."""
        from v42_lapm import N400

        engine = BitEngine(rate=1200)
        engine.start_v42(True, rate=1200, establish_seconds=0.1,
                         detect=False, xid_fallback=False)
        # Cross the V42Layer establishment deadline, but not the first T401.
        for _ in range(1200 * 2):
            engine.v42_tx_bit()
        self.assertEqual(engine._v42.state, "idle")
        self.assertEqual(engine._v42._xid_sent, 1)
        self.assertEqual(engine.v42_mode, "detect")

        # No response: strict LAPM retries through N400, then the layer records
        # failure. It must never replace that attempt with raw asynchronous.
        for _ in range(1200 * 40):
            engine.v42_tx_bit()
            if engine.v42_mode == "failed":
                break
        self.assertEqual(engine._v42.state, "down", engine._v42.events)
        self.assertGreater(engine._v42._tries, N400)
        self.assertFalse(engine._v42._sabme_sent)
        self.assertEqual(engine.v42_mode, "failed")

    def test_invalid_v42bis_parameters_drop_call_instead_of_raw_fallback(self):
        from v42_lapm import XID

        private = (bytes((0, 3)) + b"V42"
                   + bytes((1, 1, 3, 2, 2, 4, 0, 3, 1, 251)))
        info = b"\x82\xF0" + len(private).to_bytes(2, "big") + private
        for calling in (False, True):
            with self.subTest(calling=calling):
                engine = BitEngine()
                engine.start_v42(calling, rate=9600, detect=False,
                                 compression=(3, 1024, 32))
                address = engine._v42.cmd_addr if calling else engine._v42.rsp_addr
                engine._v42._on_frame(bytes((address, XID)) + info)
                engine._v42_check()
                self.assertEqual(engine._v42.state, "down")
                self.assertEqual(engine.v42_mode, "lost")
                self.assertTrue(engine.v42_lost)

    def test_destructive_expedited_break_drops_decoded_but_uncollected_data(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))
        answerer._v42_rx.extend(b"not yet delivered")

        self.assertTrue(caller.v42_request_break(destructive=True, expedited=True))
        pump(caller, answerer, 9600 // 2)
        indication = answerer.v42_read_break_events()
        self.assertEqual(len(indication), 1)
        self.assertTrue(indication[0]["destructive"] and indication[0]["expedited"])
        self.assertTrue(answerer.v42_acknowledge_break())
        self.assertEqual(answerer.v42_read(), b"")
        pump(caller, answerer, 9600 // 2)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

    def test_what_the_main_loop_asks_every_packet_does_not_wait_for_the_lock(self):
        """No BREAK waiting and the terminal's state unchanged is the rule. The audio thread holds the lock."""
        class Lock:
            taken = 0
            def __enter__(self):
                self.taken += 1
            def __exit__(self, *_):
                pass

        engine, peer = BitEngine(), BitEngine()
        engine._v42_lock = lock = Lock()
        self.assertEqual(engine.v42_read_break_events(), [])        # before there is a link
        engine.v42_set_local_busy(True)
        self.assertEqual(lock.taken, 0)
        engine.start_v42(True, rate=9600)
        peer.start_v42(False, rate=9600)
        pump(engine, peer, 9600 * 4)
        self.assertEqual((engine.v42_mode, peer.v42_mode), ("lapm", "lapm"))
        lock.taken = 0
        self.assertEqual(engine.v42_read_break_events(), [])
        engine.v42_set_local_busy(False)
        self.assertEqual(lock.taken, 0)
        for busy in (True, True, False, False):
            engine.v42_set_local_busy(busy)
            self.assertEqual(engine._v42._local_busy, busy)
        self.assertEqual(lock.taken, 2)
        engine._v42._local_busy = True              # while it asks for other parameters, the link is busy by itself,
        engine._v42._renegotiation = {}             # and it stops being busy when it gives that up
        engine.v42_set_local_busy(True)
        self.assertEqual(lock.taken, 3)

    def test_l_signal_api_keeps_control_function_in_the_break_ack_path(self):
        caller, answerer = BitEngine(), BitEngine()
        caller.start_v42(True, rate=9600)
        answerer.start_v42(False, rate=9600)
        pump(caller, answerer, 9600 * 4)
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

        self.assertTrue(caller.v42_request_break(length_ms=250, expedited=True))
        pump(caller, answerer, 9600 // 2)
        indication = answerer.v42_read_break_events()
        self.assertEqual(len(indication), 1)
        self.assertEqual(indication[0]["type"], "break_indication")
        self.assertEqual(indication[0]["length_ms"], 250)
        self.assertTrue(answerer.v42_acknowledge_break())
        pump(caller, answerer, 9600 // 2)
        confirmation = caller.v42_read_break_events()
        self.assertEqual(len(confirmation), 1)
        self.assertEqual(confirmation[0]["type"], "break_confirmed")
        self.assertEqual((caller.v42_mode, answerer.v42_mode), ("lapm", "lapm"))

    def test_local_orderly_release_completes_on_both_ends_without_carrier_loss(self):
        local, peer = BitEngine(), BitEngine()
        local.start_v42(False, rate=9600)
        peer.start_v42(True, rate=9600)
        pump(peer, local, 9600 * 3)
        self.assertEqual((local.v42_mode, peer.v42_mode), ("lapm", "lapm"))

        self.assertTrue(local.v42_release())
        pump(peer, local, 9600)
        self.assertEqual((local.v42_mode, peer.v42_mode), ("failed", "failed"))
        self.assertFalse(local.v42_lost)
        self.assertFalse(peer.v42_lost)

    def test_orderly_disc_falls_back_without_marking_the_physical_link_lost(self):
        from v42_lapm import DISC
        local, peer = BitEngine(), BitEngine()
        local.start_v42(False, rate=9600)
        peer.start_v42(True, rate=9600)
        pump(peer, local, 9600 * 3)
        self.assertEqual((local.v42_mode, peer.v42_mode), ("lapm", "lapm"))

        local._v42._out.extend(b"queued before DISC")
        local._v42._tx.clear()
        local._v42._on_frame(bytes((local._v42.rsp_addr, DISC | 0x10)))
        self.assertEqual(local.v42_mode, "lapm")  # wait until the UA leaves

        for _ in range(256):
            local.v42_tx_bit()
            if local.v42_mode == "failed":
                break
        self.assertEqual(local.v42_mode, "failed")  # orderly auto-reliable fallback
        self.assertFalse(local.v42_lost)
        self.assertEqual(local.v42_read(), b"queued before DISC")

    def test_answerer_direct_flags_leave_detection_timer_then_establish_lapm(self):
        from v42_lapm import FLAG_BITS
        a,b=BitEngine(),BitEngine()
        b.start_v42(False,rate=9600)
        b.v42_feed_bytes(b'held answerer payload')
        # A direct-protocol originator sends flags, not ODP. Let detection
        # expire while protocol establishment is still legitimately pending.
        for i in range(9600):
            b.v42_rx_bits([FLAG_BITS[i%8]]);b.v42_tx_bit()
        self.assertEqual(b._v42.state,'idle')
        self.assertFalse(b._v42.adp_seen)
        self.assertEqual(b.v42_mode,'detect')
        a.start_v42(True,rate=9600,detect=False)
        a.v42_feed_bytes(b'direct originator payload')
        pump(a,b,9600*5)
        self.assertEqual((a.v42_mode,b.v42_mode),('lapm','lapm'))
        self.assertEqual(bytes(a.out),b'held answerer payload')
        self.assertEqual(bytes(b.out),b'direct originator payload')

    def test_answerer_flags_without_establishment_still_have_finite_deadline(self):
        # Finite still; but a caller in flags runs V.42, so the end is a release, never raw data (2026-11-22).
        from v42_lapm import FLAG_BITS
        b=BitEngine();b.start_v42(False,rate=9600,establish_seconds=2.)
        for i in range(9600*3):
            b.v42_rx_bits([FLAG_BITS[i%8]]);b.v42_tx_bit()
        self.assertEqual(b.v42_mode,'lost')

    def test_isolated_flags_do_not_extend_raw_detection_deadline(self):
        from v42_lapm import FLAG_BITS
        b = BitEngine()
        b.start_v42(False, rate=9600)
        incoming = (FLAG_BITS + [1] * 128) * 4 + [1] * 9600
        for bit in incoming:
            b.v42_rx_bits([bit])
            b.v42_tx_bit()
        self.assertEqual(b.v42_mode, 'failed')
        self.assertEqual(b._v42._phase, 'detect')
        self.assertFalse(b._v42.adp_seen)

    def test_continuous_flags_allow_shared_zero_and_reset_across_gap(self):
        from v42_lapm import FLAG_BITS, _Hdlc
        receiver = _Hdlc()
        for bit in FLAG_BITS + FLAG_BITS[1:] * 3:
            receiver.push(bit)
        self.assertEqual(receiver.continuous_flags, 4)
        for bit in [1] * 128 + FLAG_BITS:
            receiver.push(bit)
        self.assertEqual(receiver.flags, 5)
        self.assertEqual(receiver.continuous_flags, 1)

    def test_both_ends_reach_lapm_and_exchange_data(self):
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)
        b.start_v42(False, rate=9600)
        a.v42_feed_bytes(b"hello from the caller\r\n")
        b.v42_feed_bytes(b"hello from the answerer\r\n")
        pump(a, b, 9600 * 5)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        self.assertEqual(bytes(b.out), b"hello from the caller\r\n")
        self.assertEqual(bytes(a.out), b"hello from the answerer\r\n")

    def test_v42bis_is_negotiated_and_compresses_text(self):
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600, compression=(3, 1024, 8))
        b.start_v42(False, rate=9600, compression=(3, 1024, 8))
        text = (b"the quick brown fox jumps over the lazy dog. " * 40) + b"\r\n"
        a.v42_feed_bytes(text)
        b.v42_feed_bytes(text[::-1])
        pump(a, b, 9600 * 8)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        self.assertEqual(a.v42_compression, (3, 1024, 8))
        self.assertEqual(b.v42_compression, (3, 1024, 8))
        self.assertEqual(bytes(b.out), text)
        self.assertEqual(bytes(a.out), text[::-1])
        self.assertLess(a._v42.compressed_out, len(text) // 3)          # the line carried far less than the text

    def test_compression_is_dropped_when_the_responder_does_not_accept_it(self):
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600, compression=(3, 1024, 8))
        b.start_v42(False, rate=9600)                                  # accepts nothing
        a.v42_feed_bytes(b"plain " * 30)
        pump(a, b, 9600 * 5)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        self.assertIsNone(a.v42_compression)
        self.assertEqual(bytes(b.out), b"plain " * 30)

    def test_caller_falls_back_to_raw_async_when_peer_has_no_v42(self):
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)                 # the peer never starts V.42
        a.v42_feed_bytes(b"raw data please\r\n")
        pump(a, b, 9600 * 6)                         # a silent peer: T400 plus the 4 s unmeasured-round-trip bound
        self.assertEqual(a.v42_mode, "failed")
        self.assertIn(b"raw data please\r\n", bytes(b.out))

    def test_caller_enters_lapm_when_flags_arrive_after_its_raw_fallback(self):
        # Heights BBS 2026-12-20: the answerer sent only marks through our detection window, then idled in HDLC flags
        # waiting for our SABME. Read as start-stop data its flags were a screen of '?'.
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)
        pump(a, b, 9600 * 6)                          # silent peer: the caller falls back to raw data
        self.assertEqual(a.v42_mode, "failed")
        b.start_v42(False, rate=9600, detect=False)   # the answerer enters its protocol phase late and idles in flags
        pump(a, b, 9600 * 4)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        self.assertLessEqual(bytes(a.out).count(b"?"), 2)   # at most the first flag reaches the DTE, not the fill
        a.v42_feed_bytes(b"late lapm\r\n")
        pump(a, b, 9600)
        self.assertIn(b"late lapm\r\n", bytes(b.out))

    def test_start_stop_data_never_reads_as_a_flag_fill(self):
        # '?' (0x3F) and '~' (0x7E) characters back to back are the closest start-stop data comes to flags.
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)
        pump(a, b, 9600 * 6)
        self.assertEqual(a.v42_mode, "failed")
        b.v42_feed_bytes(b"?" * 200 + b"~" * 200 + b"?~" * 100)
        pump(a, b, 9600)
        self.assertEqual(a.v42_mode, "failed")
        self.assertIn(b"?" * 200 + b"~" * 200, bytes(a.out))

    def test_an_mnp_start_never_enters_lapm_late(self):
        # Codex 1559 (1)
        a, b = BitEngine(2400), BitEngine(2400)
        a.start_v42(True, protocol="mnp", rate=2400)
        pump(a, b, 2400 * 11)
        self.assertEqual(a.v42_mode, "failed")
        a.v42_rx_bits([0, 1, 1, 1, 1, 1, 1, 0] * 16)
        self.assertEqual(a.v42_mode, "failed")

    def test_data_just_before_the_fill_reaches_the_dte_at_any_block_size(self):
        # Codex 1559 (2): a block holding both the last characters and the start of the fill.
        for block in (1, 7, 16, 32, 48, 128, 400):
            for text in (b"A", b"HELLO"):
                with self.subTest(block=block, text=text):
                    a, b = BitEngine(), BitEngine()
                    a.start_v42(True, rate=9600)
                    a._v42_fallback()
                    b.v42_feed_bytes(text)
                    stream = list(b.q) + [0, 1, 1, 1, 1, 1, 1, 0] * 16
                    out = b""
                    for i in range(0, len(stream), block):
                        out += a.v42_rx_bits(stream[i:i + block])
                    self.assertTrue(out.startswith(text), out)
                    self.assertLessEqual(len(out) - len(text), 2)   # at most the fill's first two flags leak
                    self.assertEqual(a.v42_mode, "detect")

    def test_raw_dte_data_disarms_the_late_entry(self):
        # Codex 1559 (3): bytes already queued as start-stop characters cannot be carried into LAPM.
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)
        pump(a, b, 9600 * 6)
        self.assertEqual(a.v42_mode, "failed")
        a.v42_feed_bytes(b"X" * 100)
        b.start_v42(False, rate=9600, detect=False)
        pump(a, b, 9600 * 4)
        self.assertEqual(a.v42_mode, "failed")
        self.assertEqual(len(a.q), 0)

    def test_the_late_start_keeps_an_explicit_establishment_window(self):
        # Codex 1560
        a = BitEngine(2400)
        a.start_v42(True, detect_seconds=.1, rate=2400, establish_seconds=2)
        first = a._v42_establish_deadline
        a._v42_fallback()
        a.v42_rx_bits([0, 1, 1, 1, 1, 1, 1, 0] * 16)
        self.assertEqual(a.v42_mode, "detect")
        self.assertEqual(a._v42_establish_deadline, first)

    def test_flags_held_before_a_retrain_are_discarded_with_it(self):
        # Borderline BBS 2026-12-20: a few flags just before each far-end retrain were held by the late-LAPM watch;
        # the engine dropped its own held data for the retrain, but the watch released its bits afterwards as '?'.
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)
        a._v42_fallback()
        out = a.v42_rx_bits([0, 1, 1, 1, 1, 1, 1, 0] * 6)   # fewer than 16 flags: held, not yet a fill
        a.v42_rx_discard()                                   # the engine clamps for a retrain
        out += a.v42_rx_bits([1] * 40)                       # data resumes after the retrain
        self.assertLessEqual(len(out), 2)                    # at most the first two flags, before any hold
        self.assertEqual(a.v42_rx_bits([1] * 40), b"")
        self.assertEqual(a.v42_mode, "failed")

    def test_answerer_never_enters_lapm_late(self):
        a, b = BitEngine(), BitEngine()
        b.start_v42(False, rate=9600)
        pump(a, b, 9600 * 8)
        if b.v42_mode != "failed":
            self.skipTest("answerer did not fall back")
        a.start_v42(True, rate=9600, detect=False)
        pump(a, b, 9600 * 2)
        self.assertEqual(b.v42_mode, "failed")

    def test_plain_mode_is_untouched_async(self):
        a, b = BitEngine(), BitEngine()
        a.v42_feed_bytes(b"no error control\r\n")
        pump(a, b, 400)
        self.assertEqual(bytes(b.out), b"no error control\r\n")

    def test_mnp_protocol_runs_through_the_same_layer(self):
        for level in (2, 3, 4):
            with self.subTest(level=level):
                a, b = BitEngine(), BitEngine()
                a.start_v42(True, rate=9600, protocol="mnp", mnp_level=level)
                b.start_v42(False, rate=9600, protocol="mnp", mnp_level=level)
                a.v42_feed_bytes(b"hello over MNP\r\n")
                pump(a, b, 9600 * 4)
                self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
                self.assertEqual(bytes(b.out), b"hello over MNP\r\n")

    def test_mnp_originator_falls_back_to_raw_when_the_peer_is_silent(self):
        a = BitEngine()
        a.start_v42(True, rate=9600, protocol="mnp", establish_seconds=3.0, detect_seconds=0)
        a.v42_feed_bytes(b"late\r\n")
        for _ in range(9600 * 5):
            a.v42_tx_bit()
            a.v42_rx_bits([1])
        self.assertEqual(a.v42_mode, "failed")



def delayed_pump(a, b, bits, delay):
    """Like pump, with `delay` bits of propagation (plus receive queue) in each direction."""
    to_a, to_b = deque([1] * delay), deque([1] * delay)
    for _ in range(bits):
        ba, bb = a.v42_tx_bit(), b.v42_tx_bit()
        to_a.append(bb)
        to_b.append(ba)
        a.out += a.v42_rx_bits([to_a.popleft()])
        b.out += b.v42_rx_bits([to_b.popleft()])
        a.out += a.v42_read()
        b.out += b.v42_read()


class DetectionWindowTests(unittest.TestCase):
    """V.42 T400 timing and late ADP handling."""

    @staticmethod
    def adp_bits(gap):
        from v42_detect import char_bits

        bits = []
        for index, char in enumerate(b"ECEC"):
            bits.extend(char_bits(char))
            if index < 3:
                bits.extend([1] * gap)
        return bits

    def run_delayed(self, one_way_seconds, extra):
        a, b = BitEngine(), BitEngine()
        a.v42_detect_extra_seconds = extra
        b.v42_detect_extra_seconds = extra
        a.start_v42(True, rate=9600)
        b.start_v42(False, rate=9600)
        a.v42_feed_bytes(b"hello from the caller\r\n")
        delayed_pump(a, b, 9600 * 9, int(one_way_seconds * 9600))
        return a, b

    def test_a_silent_peers_late_adp_is_caught_without_any_extension(self):
        # 2026-11-22: no knob. The ADP is back after about 1.0 s, beyond T400; the peer sent only marks before it,
        # so detection keeps listening (up to the round-trip bound) and catches it.
        a, b = self.run_delayed(0.5, extra=0.0)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))

    def text_peer(self, text):
        a, b = BitEngine(), BitEngine()
        a.start_v42(True, rate=9600)
        b.v42_mode = "off"
        b._plain_feed_bytes(text)
        return a, b

    def test_a_peer_that_talks_without_an_adp_still_falls_back_at_t400(self):
        a, b = self.text_peer(b"\r\nWelcome. login: " * 4)
        delayed_pump(a, b, int(9600 * 1.2), int(0.05 * 9600))
        self.assertEqual(a.v42_mode, "failed")                  # within T400 plus a little, not the 4 s bound

    # What TuxedoCat's line gave 1.0 s into our detection (2026-12-30), between marks: 60 ms of wrong bits.
    WRONG_BITS = [int(b) for b in "1110001001110000101000010111110000010111010100110111011101110111011101110111011101110111"
                  "0111011101111011011111111100100101011101001010111011111111101111"]

    def quiet_then(self, *line, rate=2400, group=1, extra=0.0, rtt=None):
        """A caller at ``rate`` and what it hears, ``group`` bits at a time: (seconds, bits) of marks and then these
        bits. ``extra``, ``rtt``: what a modulation that measures the round trip adds to T400, and that round trip."""
        a = BitEngine(rate)
        a.v42_detect_extra_seconds, a.v42_rtt_hint_seconds = extra, rtt
        a.start_v42(True, rate=rate)
        self.failed_at = None
        heard = [bit for seconds, bits in line for bit in [1] * round(seconds * rate) + list(bits)]
        for i in range(0, len(heard), group):
            for _ in heard[i:i + group]:
                a.v42_tx_bit()
            a.out += a.v42_rx_bits(heard[i:i + group])
            if a.v42_mode == "failed" and self.failed_at is None:
                self.failed_at = a._v42_bits / rate
        return a

    @staticmethod
    def text_bits(text):
        return [b for v in text for b in [0] + [(v >> i) & 1 for i in range(8)] + [1]]

    def test_an_adp_after_wrong_bits_is_still_an_answer(self):
        for rate in (1200, 2400, 9600):
            for at in (0.3, 0.7, 1.0, 2.0):
                with self.subTest(rate=rate, at=at):
                    a = self.quiet_then((at, self.WRONG_BITS), (0.3, self.adp_bits(8)), rate=rate)
                    self.assertTrue(a._v42.adp_seen)
                    self.assertEqual((a.v42_mode, a._v42._phase, bytes(a.out)), ("detect", "protocol", b""))
                    self.assertFalse(a._v42_unread and a.v42_rx_bits([1] * 8))

    def test_wrong_bits_again_and_again_do_not_hold_the_call_longer_than_silence(self):
        self.quiet_then(*[(0.5, self.WRONG_BITS)] * 12)
        self.assertGreater(self.failed_at, 4.0)
        self.assertLess(self.failed_at, 0.75 + 4.0 + 0.05)

    def test_a_short_prompt_after_t400_arrives_whole(self):
        # A board that asks for the cursor position and waits: too short to be sure that it is text. And prompts that
        # begin with characters an ADP has too.
        for text, wait in ((b"\x1b[6n", 0.75), (b"Enter name: ", 0.75), (b"CECE? ", 0.75), (b"E", 4.0)):
            for offset in (0, 3, 9):
                for group in (1, 7, 16, 48):
                    with self.subTest(text=text, offset=offset, group=group):
                        a = self.quiet_then((1.5 + offset / 2400, self.text_bits(text)), (4.0, ()), group=group)
                        self.assertLess(self.failed_at, (1.5 if wait < 1 else 0.75) + wait + 0.1)
                        self.assertEqual(bytes(a.out), text)

    def test_the_wait_after_a_prompt_does_not_grow_with_the_round_trip(self):
        # V.32 and V.34 add the round trip and a second for their own delay to T400.
        a = self.quiet_then((2.0, self.text_bits(b"\x1b[6n")), (2.5, ()), rate=9600, group=16, extra=1.2, rtt=0.2)
        self.assertLess(self.failed_at, 2.0 + 0.75 + 0.05)
        self.assertEqual(bytes(a.out), b"\x1b[6n")

    def test_characters_before_t400_do_not_come_back_as_others(self):
        for end in range(1780, 1812):                       # T400 is bit 1800
            with self.subTest(end=end):
                a = self.quiet_then(((end - 10) / 2400, self.text_bits(b"X")), (4.5, ()))
                self.assertIn(bytes(a.out), (b"", b"X"))
                self.assertIsNotNone(self.failed_at)

    def test_an_answer_that_there_is_no_v42_is_not_for_the_terminal(self):
        from v42_detect import char_bits
        refusal = [b for char in b"E\0E\0" for b in list(char_bits(char)) + [1] * 8]
        for group in (1, 16):
            with self.subTest(group=group):
                a = self.quiet_then((1.5, refusal), (0.5, ()), group=group)
                self.assertLess(self.failed_at, 1.7)
                self.assertEqual(bytes(a.out), b"")

    def test_a_retrain_while_we_wait_drops_what_came_before_it(self):
        a = self.quiet_then((1.5, self.text_bits(b"\x1b[6n")), (0.1, ()))
        self.assertTrue(a._v42_unread)
        a.v42_restart_establishment(trained=True)
        for bit in [1] * int(2400 * 1.5) + self.adp_bits(8):      # longer than T400 after those characters
            a.v42_tx_bit()
            a.out += a.v42_rx_bits([bit])
        self.assertEqual((a._v42._phase, a.v42_mode, bytes(a.out)), ("protocol", "detect", b""))

    def test_a_prompt_that_begins_with_the_first_bit_after_a_retrain_arrives_whole(self):
        for text in (b"A" * 12, b"\x1b[6n", b"Enter name: "):
            with self.subTest(text=text):
                a = self.quiet_then((1.5, ()))
                a.v42_restart_establishment(trained=True)
                for bit in self.text_bits(text) + [1] * 2400:
                    a.v42_tx_bit()
                    a.out += a.v42_rx_bits([bit])
                self.assertEqual((a.v42_mode, bytes(a.out)), ("failed", text))

    def test_text_before_a_retrain_stays_text(self):
        a = self.quiet_then((0.2, self.text_bits(b"Welcome to the board, please wait. ")))
        a.v42_restart_establishment(trained=True)
        for _ in range(int(2400 * 0.5)):
            a.v42_tx_bit()
            a.out += a.v42_rx_bits([1])
        self.assertEqual(a.v42_mode, "failed")               # at T400, as without the retrain

    def test_text_after_t400_ends_the_wait_at_once_and_arrives_whole(self):
        text = b"\r\nWelcome to the board. What is your name? "
        a = self.quiet_then((1.5, self.text_bits(text)), (0.1, ()))
        self.assertLess(self.failed_at, 1.5 + 0.13)
        self.assertEqual(bytes(a.out), text)

    def test_a_silent_peer_without_v42_falls_back_at_the_round_trip_bound(self):
        a, b = self.text_peer(b"")
        delayed_pump(a, b, int(9600 * 4.5), int(0.05 * 9600))
        self.assertEqual(a.v42_mode, "detect")                  # still listening inside T400 + 4 s
        delayed_pump(a, b, int(9600 * 0.6), int(0.05 * 9600))
        self.assertEqual(a.v42_mode, "failed")

    def test_a_caller_hearing_flag_fill_enters_the_protocol_phase_without_an_adp(self):
        a = BitEngine()
        a.start_v42(True, rate=9600)
        flags = [0, 1, 1, 1, 1, 1, 1, 0] * 40
        for _ in range(100):
            a.v42_tx_bit()
        a.v42_rx_bits(flags)
        self.assertEqual(a._v42._phase, "protocol")
        self.assertIn("peer idles in V.42 flags without our seeing its ADP: beginning the protocol phase", a._v42.events)

    def test_default_detection_deadline_is_v42_t400(self):
        engine = BitEngine(rate=9600)
        engine.start_v42(True, rate=9600)
        self.assertEqual(engine._v42_detect_deadline, 750 * 9600 // 1000)

    def test_lenient_adp_path_cannot_resurrect_detection_after_t400(self):
        engine = BitEngine(rate=9600)
        engine.start_v42(True, rate=9600)
        for _ in range(72):
            engine.v42_tx_bit()
        self.assertTrue(engine._v42_adp_armed)
        engine._v42_adp_detector.feed(b"ECEC")
        engine._v42_bits = engine._v42_detect_deadline + 10
        self.assertFalse(engine._v42_lenient_adp())
        self.assertEqual(engine.v42_mode, "detect")

    def test_production_layer_accepts_back_to_back_adp_for_observed_peer(self):
        engine = BitEngine(rate=9600)
        engine.start_v42(True, rate=9600)
        for _ in range(72):
            engine.v42_tx_bit()
        self.assertTrue(engine._v42_adp_armed)

        engine.v42_rx_bits(self.adp_bits(0))

        self.assertTrue(engine._v42.adp_seen)
        self.assertEqual(engine._v42._phase, "protocol")

    def test_production_layer_does_not_accept_overlong_adp_spacing(self):
        engine = BitEngine(rate=9600)
        engine.start_v42(True, rate=9600)
        for _ in range(72):
            engine.v42_tx_bit()

        engine.v42_rx_bits(self.adp_bits(17))

        self.assertFalse(engine._v42.adp_seen)
        self.assertEqual(engine._v42._phase, "detect")

    def test_adp_returning_just_before_t400_is_not_rejected_early(self):
        a, b = self.run_delayed(0.36, extra=0.0)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))

    def test_the_extension_lets_the_same_slow_link_reach_lapm(self):
        a, b = self.run_delayed(0.5, extra=1.5)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        self.assertEqual(bytes(b.out), b"hello from the caller\r\n")

    def test_the_extension_does_not_change_a_normal_link(self):
        a, b = self.run_delayed(0.0, extra=1.5)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))

    def test_a_peer_without_v42_still_falls_back_after_the_longer_window(self):
        a = BitEngine()
        a.v42_detect_extra_seconds = 1.5
        a.start_v42(True, rate=9600)
        for _ in range(9600 * 7):                    # silent peer: T400 2.25 s plus the 4 s unmeasured-round-trip bound
            a.v42_tx_bit()
            a.v42_rx_bits([1])
        self.assertEqual(a.v42_mode, "failed")
        self.assertGreater(a._v42_detect_deadline, int(2.0 * 9600))

    def test_the_v34_engine_derives_the_extension_from_its_round_trip(self):
        from unittest.mock import patch
        import os
        from v34_modem import V34Modem
        modem = V34Modem(data_rate=9600)
        self.assertAlmostEqual(modem.v42_detect_extra_seconds, V34Modem.V42_RX_LAG_MARGIN_S)
        modem.caller.rtd_samples = 3900                      # 487.5 ms
        self.assertAlmostEqual(modem.v42_detect_extra_seconds, 0.4875 + V34Modem.V42_RX_LAG_MARGIN_S)
        with patch.dict(os.environ, {"V42_DETECT_EXTRA_S": "0"}):
            self.assertEqual(modem.v42_detect_extra_seconds, 0.0)

    def test_every_link_of_a_call_knows_its_round_trip_and_top_rate(self):
        from v42_lapm import window_for
        engine = BitEngine()
        engine.v42_rtt_hint_seconds, engine.v42_top_rate = .6, 33600
        engine.start_v42(True, rate=9600)
        first = engine._v42
        engine._v42_restart_link(calling=True)
        self.assertIsNot(engine._v42, first)
        for link in (first, engine._v42):
            self.assertEqual((link.tx_k, link.rx_k, link._srtt), (window_for(33600, .6),) * 2 + (.6 * 9600,))

    def test_a_link_without_xid_is_replaced_by_one_without_xid(self):
        # for numbers whose far end is known to take no XID: SABME at once, and the standard's parameters
        def compatible_adp(engine):
            for _ in range(ADP_ARM_BITS - 1):
                engine.v42_tx_bit()
            engine.v42_rx_bits([0, 0])
            for _ in range(83 - ADP_ARM_BITS):
                engine.v42_tx_bit()
            engine.v42_rx_bits(self.adp_bits(8))

        def restart(engine):
            engine._v42_recovery_deadline = time.monotonic() + 60
            engine._v42_restart_link(calling=True)

        for name, replace in (("restart", restart), ("compatible ADP", compatible_adp)):
            for defaults in (True, False):
                with self.subTest(name, defaults=defaults):
                    engine = BitEngine(rate=24000)
                    engine.v42_rtt_hint_seconds, engine.v42_top_rate = .45, 33600
                    engine.start_v42(True, rate=24000, default_parameters=defaults)
                    first = engine._v42
                    replace(engine)
                    link = engine._v42
                    self.assertIsNot(link, first)
                    for _ in range(800):
                        engine.v42_tx_bit()
                    self.assertEqual((link._sabme_sent, bool(link._xid_sent)), (defaults, not defaults))
                    self.assertEqual((link.tx_k, link.rx_k) == (15, 15), defaults)

    def test_the_v34_engines_can_rise_to_what_they_were_configured_for(self):
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        for role in (V34Modem, V34AnswerModem):
            with self.subTest(role.__name__):
                modem = role(data_rate=33600)
                modem.bit_rate = 24000
                self.assertEqual(modem.v42_top_rate, 33600)


class PeerFlagFillTests(unittest.TestCase):
    """2026-11-22: a Patton 3120 idled in V.42 flags while our XIDs never reached it; the establish deadline then
    fell back to raw data and the DTE got 36 KB of flags. A peer in flags runs V.42: never fall back to raw."""

    FLAG = [0, 1, 1, 1, 1, 1, 1, 0]

    def link(self):
        from v90_lapm import V90LapmLink
        return V90LapmLink(rate=2400, calling_party=True, detect=False)

    def run_bits(self, lapm, seconds, rx):
        for _ in range(int(seconds * 2400 / 240)):
            lapm.read_tx_bits(240)
            lapm.feed_line_bits(rx(240))

    def test_flags_from_the_peer_hold_off_the_raw_fallback_until_n400_then_release(self):
        lapm = self.link()
        self.run_bits(lapm, 12.0, lambda n: (self.FLAG * (n // 8 + 1))[:n])
        self.assertTrue(lapm._v42.peer_flag_fill)
        self.assertTrue(lapm._v42.peer_unanswering)
        self.assertEqual(lapm.v42_mode, "detect")                     # 12 s in (the old fixed deadline), still trying
        for _ in range(200):
            if lapm.v42_mode != "detect":
                break
            self.run_bits(lapm, 1.0, lambda n: (self.FLAG * (n // 8 + 1))[:n])
        self.assertEqual(lapm.v42_mode, "lost")                       # N400, then release: never raw data

    def test_marks_from_the_peer_still_fall_back_at_the_deadline(self):
        lapm = self.link()
        # The deadline is N400 + 1 rounds of T401 (step 2: a count of a measured unit), not a fixed 10 s.
        self.run_bits(lapm, lapm._v42_window_seconds() + 2.0, lambda n: [1] * n)
        self.assertFalse(lapm._v42.peer_flag_fill)
        self.assertEqual(lapm.v42_mode, "failed")

    def test_random_data_is_not_flag_fill(self):
        import random
        rng = random.Random(5)
        lapm = self.link()
        self.run_bits(lapm, 4.0, lambda n: [rng.getrandbits(1) for _ in range(n)])
        self.assertFalse(lapm._v42.peer_flag_fill)

    def test_an_answerer_hearing_the_callers_flags_does_not_fall_back_to_raw(self):
        from v90_lapm import V90LapmLink
        lapm = V90LapmLink(rate=2400, calling_party=False, detect=False)
        self.run_bits(lapm, lapm._v42_window_seconds() + 2.0, lambda n: (self.FLAG * (n // 8 + 1))[:n])
        self.assertTrue(lapm._v42.peer_flag_fill)
        self.assertEqual(lapm.v42_mode, "lost")                       # past its deadline: released, not raw

    def test_restarting_establishment_resets_the_retry_count(self):
        lapm = self.link()
        self.assertFalse(lapm.v42_restart_establishment())             # nothing sent yet
        self.run_bits(lapm, 6.0, lambda n: (self.FLAG * (n // 8 + 1))[:n])
        lapm._v42._tries = 7                                          # well into N400
        self.assertTrue(lapm.v42_restart_establishment())
        self.assertEqual(lapm._v42._tries, 0)
        self.assertIn("establishment restarted after a physical-layer change", lapm._v42.events)


class ReceivePathLostTests(unittest.TestCase):
    """V.8 agreed LAPM; the peer's LAPM never decodes and the received bits are scrambler noise: retrain."""

    def run_link(self, received, seconds=20, direct=True, calling=True):
        a = BitEngine(9600)
        a.start_v42(calling_party=calling, detect=not direct, frame_size=128)
        reasons = []
        for _ in range(seconds * 9600 // 96):
            for _ in range(96):
                a.v42_tx_bit()
            a.v42_rx_bits(received(96))
            why = a.v42_receive_lost()
            if why:
                reasons.append(why)
        return a, reasons

    def test_noise_with_no_valid_frame_across_three_t401_rounds_asks_for_a_retrain(self):
        import random
        rnd = random.Random(5)
        a, reasons = self.run_link(lambda n: [rnd.getrandbits(1) for _ in range(n)])
        self.assertTrue(reasons)
        self.assertIn("receive path lost", reasons[0])
        self.assertIn("3 T401 rounds", reasons[0])
        self.assertLess(len(reasons), 4)                  # once per episode of three T401 rounds, not every poll

    def test_an_answerer_that_reads_noise_asks_for_a_retrain_too(self):
        # It has no T401 running while it waits for the caller, so it never asked (matrix, 2026-12-27).
        import random
        rnd = random.Random(5)
        a, reasons = self.run_link(lambda n: [rnd.getrandbits(1) for _ in range(n)], seconds=8, calling=False)
        self.assertEqual(a._v42.stats["t401_expiries"], 0)
        self.assertEqual(len(reasons), 8 * 9600 // (3 * a._v42._t401_effective_bits()))
        self.assertIn("3 T401 rounds", reasons[0])

    def test_an_answerer_that_reads_start_stop_text_has_lost_nothing(self):
        text = [bit for c in b"A caller without error control, typing. " * 40
                for bit in (0, *((c >> i) & 1 for i in range(8)), 1)]
        at = [0]
        def typed(n):
            at[0] += n
            return [text[(at[0] - n + i) % len(text)] for i in range(n)]
        a, reasons = self.run_link(typed, seconds=8, calling=False)
        self.assertEqual(reasons, [])

    def test_a_new_physical_stream_is_judged_afresh(self):
        import random
        rnd = random.Random(5)
        a, reasons = self.run_link(lambda n: [rnd.getrandbits(1) for _ in range(n)], seconds=3, calling=False)
        a.v42_restart_establishment()
        for _ in range(3 * 100):
            a.v42_rx_bits([rnd.getrandbits(1) for _ in range(96)])
            self.assertIsNone(a.v42_receive_lost())

    def test_a_peer_idling_in_marks_or_flags_is_not_lost(self):
        flag = [0, 1, 1, 1, 1, 1, 1, 0]
        for calling in (True, False):
            a, reasons = self.run_link(lambda n: [1] * n, calling=calling)   # marks: LAPM not started yet
            self.assertEqual(reasons, [])
            a, reasons = self.run_link(lambda n: (flag * (n // 8 + 1))[:n], calling=calling)      # flags (75 % ones)
            self.assertEqual(reasons, [])

    def test_too_few_received_bits_are_not_evidence(self):
        # Three T401 rounds pass with almost nothing received: "half ones" from a handful of bits says nothing
        # about the receive path (review-11-27). The floor is three maximum-length frames.
        sent = [False]
        def sparse(n):
            if sent[0]:
                return []
            sent[0] = True
            return [0, 1]
        a, reasons = self.run_link(sparse)
        self.assertGreaterEqual(a._v42.stats["t401_expiries"], 3)
        self.assertEqual(reasons, [])

    def test_without_a_v8_lapm_agreement_detection_decides_instead(self):
        import random
        rnd = random.Random(5)
        a, reasons = self.run_link(lambda n: [rnd.getrandbits(1) for _ in range(n)], direct=False)
        self.assertEqual(reasons, [])

    def test_a_valid_frame_from_the_peer_ends_the_watch(self):
        a, b = BitEngine(9600), BitEngine(9600)
        a.start_v42(calling_party=True, detect=False, frame_size=128)
        b.start_v42(calling_party=False, detect=False, frame_size=128)
        pump(a, b, 9600 * 2)
        self.assertEqual(a.v42_mode, "lapm")
        self.assertIsNone(a.v42_receive_lost())



class EstablishedReceiveLostTests(unittest.TestCase):
    """Established LAPM whose every received frame now fails its FCS (a degraded receiver after a retrain)."""

    def established(self):
        a, b = BitEngine(9600), BitEngine(9600)
        a.start_v42(calling_party=True, detect=False, frame_size=128)
        b.start_v42(calling_party=False, detect=False, frame_size=128)
        pump(a, b, 9600 * 2)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        return a, b

    def run_damaged(self, a, b, seconds, damage):
        import random
        rnd = random.Random(7)
        reasons = []
        for _ in range(seconds * 9600 // 96):
            ta = [a.v42_tx_bit() for _ in range(96)]
            tb = [b.v42_tx_bit() for _ in range(96)]
            if damage:
                tb = [bit ^ (rnd.random() < 0.02) for bit in tb]   # every frame b sends arrives damaged
            a.out += a.v42_rx_bits(tb)
            b.out += b.v42_rx_bits(ta)
            why = a.v42_receive_lost()
            if why:
                reasons.append(why)
        return reasons

    def test_every_frame_damaged_on_an_established_link_asks_for_a_retrain(self):
        a, b = self.established()
        b.v42_feed_bytes(bytes(range(256)) * 40)
        reasons = self.run_damaged(a, b, 20, damage=True)
        self.assertTrue(reasons)
        self.assertIn("established link", reasons[0])
        self.assertLess(len(reasons), 6)                          # once per episode, not every poll

    def test_our_own_retransmission_backoff_does_not_postpone_it(self):
        # Line simulator 2026-11-28: a 1.5 dB fade in 0.6 s lost the V.34 caller's receiver while it was sending too;
        # its unacknowledged I frames backed T401 off 50,400 -> 806,400 bits, and 3 x the backed-off T401 ran ahead
        # of the received bits for the rest of the call (136 FCS errors, no retrain).
        a, b = self.established()
        a.v42_feed_bytes(bytes(range(256)) * 80)
        b.v42_feed_bytes(bytes(range(256)) * 80)
        reasons = self.run_damaged(a, b, 30, damage=True)
        link = a._v42
        self.assertGreater(link._t401_effective_bits(), link._t401_bits)     # our timer did back off
        self.assertTrue(reasons)
        self.assertIn("established link", reasons[0])

    def test_an_idle_peer_is_not_lost(self):
        a, b = self.established()
        self.assertEqual(self.run_damaged(a, b, 20, damage=False), [])

    def test_a_burst_of_damage_before_a_quiet_spell_is_not_lost(self):
        a, b = self.established()
        a.v42_receive_lost()
        before = a._v42.stats["fcs_errors"]
        for _ in range(5):                                        # the burst: five damaged frames, then only flags
            frame = bytes((a._v42.cmd_addr ^ 2, 0, 0)) + bytes(40)
            wire = v42_lapm._stuffed(frame)
            wire = [bit ^ (k == 60) for k, bit in enumerate(wire)]
            a.out += a.v42_rx_bits(list(v42_lapm.FLAG_BITS) + wire + list(v42_lapm.FLAG_BITS))
        self.assertGreaterEqual(a._v42.stats["fcs_errors"] - before, 3)
        ok, reasons = a._v42.rx_frames_ok, []
        for _ in range(int(3.5 * a._v42._t401_bits) // 96):
            a.out += a.v42_rx_bits(list(v42_lapm.FLAG_BITS) * 12)
            reasons.append(a.v42_receive_lost())
        self.assertEqual(a._v42.rx_frames_ok, ok)                 # nothing valid came: the old rule retrained here
        self.assertEqual([why for why in reasons if why], [])

    def test_a_clean_busy_link_is_not_lost(self):
        a, b = self.established()
        b.v42_feed_bytes(bytes(range(256)) * 40)
        self.assertEqual(self.run_damaged(a, b, 20, damage=False), [])

class DeafPeerTests(unittest.TestCase):
    """A far end we read well that answers nothing: it does not read us, and only a new training helps it."""

    def call(self, rate=9600):
        a, b = BitEngine(rate), BitEngine(rate)
        a.start_v42(True, rate=rate)
        b.start_v42(False, rate=rate)
        self.go_on(a, b, 3)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        return a, b

    def go_on(self, a, b, seconds, there=lambda bit: bit, back=lambda bit: bit):
        """Every reason ``a`` gives to train again, with the second it gave it at."""
        reasons, packet = [], a.bit_rate // 50
        for n in range(int(seconds * 50)):
            to_b, to_a = ([line(bit) for bit in side.v42_tx_bits(packet)] for side, line in ((a, there), (b, back)))
            a.out += a.v42_rx_bits(to_a) + a.v42_read()
            b.out += b.v42_rx_bits(to_b) + b.v42_read()
            why = a.v42_unheard()
            if why:
                reasons.append((n / 50, why))
        return reasons

    def noise(self, seed=1):
        import random
        rng = random.Random(seed)
        return lambda bit: rng.randrange(2)

    def test_where_no_training_helps_v42_ends_the_link(self):
        a, b = self.call()
        a.v42_feed_bytes(b"nobody reads this")
        asked = 0
        for _ in range(900):
            if self.go_on(a, b, 1, there=self.noise(_)):
                asked += 1
                a.set_v42_rate(9600)                         # trained, and we go on reading it well
            if a._v42.state != "lapm":
                break
        self.assertEqual(asked, 2)
        self.assertNotEqual(a._v42.state, "lapm")

    def test_one_that_reads_us_again_has_all_its_trainings_back(self):
        a, b = self.call()
        for turn in range(4):
            a.v42_feed_bytes(b"data")
            self.assertEqual(len(self.go_on(a, b, 60, there=self.noise(turn))), 1, turn)
            for side in (a, b):
                side.set_v42_rate(9600)
            self.assertEqual(self.go_on(a, b, 25), [])
        self.assertEqual(bytes(b.out), 4 * b"data")

    def test_not_while_the_link_is_being_released(self):
        a, b = self.call()
        a.v42_feed_bytes(b"data")
        self.go_on(a, b, 9, there=self.noise())
        self.assertEqual(a._v42._tries, 2)
        a._v42._tries = 3                                    # the one that makes it ask
        lock = a._v42_lock

        class Later:                                         # the release comes between the look and the lock
            def __enter__(self):
                a._v42_lock = lock
                a.v42_release()
                return lock.__enter__()

            def __exit__(self, *why):
                return lock.__exit__(*why)
        a._v42_lock = Later()
        self.assertIsNone(a.v42_unheard())
        self.assertEqual(a._v42.state, "releasing")

    def test_it_is_noticed_once_and_data_goes_on_after_the_training(self):
        for rate in (2400, 33600):
            with self.subTest(rate):
                a, b = self.call(rate)
                a.v42_feed_bytes(b"first")
                self.assertEqual(self.go_on(a, b, 3), [])
                a.v42_feed_bytes(b" and the rest")
                reasons = self.go_on(a, b, 40, there=self.noise())
                self.assertEqual(len(reasons), 1, reasons)
                self.assertLess(reasons[0][0], 30)
                self.assertIn("does not read us", reasons[0][1])
                a.set_v42_rate(rate)
                b.set_v42_rate(rate)
                self.assertEqual(self.go_on(a, b, 6), [])
                self.assertEqual(bytes(b.out), b"first and the rest")

    def test_a_quiet_link_says_nothing(self):
        a, b = self.call()
        self.assertEqual(self.go_on(a, b, 90, there=self.noise())[1:], [])      # asked by T403 at most
        a, b = self.call()
        self.assertEqual(self.go_on(a, b, 90), [])

    def test_a_line_that_damages_the_answers_is_another_matter(self):
        a, b = self.call()
        a.v42_feed_bytes(b"x" * 50)
        self.assertEqual(self.go_on(a, b, 40, back=self.noise(), there=self.noise(2)), [])

    def test_the_questions_begin_again_after_a_training(self):
        a, b = self.call()
        a.v42_feed_bytes(b"x")
        self.go_on(a, b, 40, there=self.noise())
        link = a._v42
        self.assertGreater(link._t401_at - link.bits_sent, 4 * link._t401_bits)
        a.set_v42_rate(7200)
        self.assertEqual((link._tries, link._rto_backoff), (0, 1))
        self.assertLessEqual(link._t401_at - link.bits_sent, max(link._t401_bits, (link._srtt or 0) + 4 * (link._rttvar or 0)))


if __name__ == "__main__":
    unittest.main()
