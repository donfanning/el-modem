import math
import contextlib
import unittest
from unittest.mock import patch

import numpy as np
import v34_data
import v34_tx
import v34_g711 as g711
import v90_analogue_phase4
from v90_analogue_upstream_tx import V90AnalogueUpstreamTransmitter
from v90_analogue_phase4 import (V90AnaloguePhase4Controller,
                                 V90AnaloguePhase4Encoder,
                                 V90AnaloguePhase4MediaTx, qam_symbols)
from v90_cp import V90CpSymbolDecoder, build_cp_frame, parse_cp
from v90_digital_phase4_session import V90DigitalAnswererPhase4Session
from v90_digital_phase4 import (V90DigitalPhase4Encoder, ri_codewords,
                                rbar_i_codewords)
from v90_digital_phase4_rx import V90DigitalPhase4Receiver
from v90_digital_phase4_tx import V90DigitalPhase4Transmitter
from v90_dil import g711_ucode_codewords
from v90_lapm import V90LapmLink
from v90_mp_policy import answerer_mp_profile
from v90_upstream_data import V90UpstreamDataReceiver


class V90AnaloguePhase4EncoderTests(unittest.TestCase):
    @staticmethod
    def fields(kind, *, law="pcmu", ack=1, drn=7, codec_masks=None,
               analog_rate_mask=0x109):
        return dict(
            kind=kind, drn=drn, selectors=(0, 1, 2, 0, 1, 2),
            tx_masks=(tuple(range(0, 16)), tuple(range(16, 48)),
                      tuple(range(80, 128))),
            codec_masks=codec_masks, law=law, ack=ack,
            spectral_sign_bits=0, analog_rate_mask=analog_rate_mask,
            lookahead=1, gain_q13=0x4000,
            shape_q6=(0x10, -16, 0x08, -24))

    def test_built_cpt_cp_and_cp_prime_round_trip_through_symbol_decoder(self):
        for constellation in (4, 16):
            for law in ("pcmu", "pcma"):
                with self.subTest(constellation=constellation, law=law):
                    encoder = V90AnaloguePhase4Encoder(constellation)
                    decoder = V90CpSymbolDecoder(constellation)
                    cpt_bits, cpt_symbols = encoder.encode_cp_frame(
                        **self.fields("cpt", law=law))
                    cp_bits, cp_symbols = encoder.encode_cp_frame(
                        **self.fields("cp", law=law, ack=0,
                                      drn=5,
                                      codec_masks=((2, 3), (10, 11), (110, 111))))
                    cp_prime_bits, cp_prime_symbols = encoder.encode_cp_frame(
                        **self.fields("cp", law=law, ack=1, drn=5,
                                      codec_masks=((2, 3), (10, 11), (110, 111))))
                    parsed = []
                    stream = cpt_symbols + cp_symbols + cp_prime_symbols
                    for offset in range(0, len(stream), 19):
                        parsed.extend(decoder.feed(stream[offset:offset + 19]))
                    self.assertEqual([item["kind"] for item in parsed],
                                     ["cpt", "cp", "cp"])
                    for index, bits in enumerate(
                            (cpt_bits, cp_bits, cp_prime_bits)):
                        received = dict(parsed[index])
                        received.pop("start_bit")
                        self.assertEqual(received, parse_cp(bits))
                    self.assertEqual(parsed[0]["codec"], law)
                    self.assertEqual(parsed[1]["ack"], 0)
                    self.assertEqual(parsed[2]["ack"], 1)
                    self.assertEqual(parsed[1]["codec_constellations"],
                                     ((2, 3), (10, 11), (110, 111)))

    def test_frame_builder_rejects_inconsistent_or_invalid_profiles(self):
        fields = self.fields("cpt")
        fields["selectors"] = (0, 1, 2, 0, 1)
        with self.assertRaisesRegex(ValueError, "six constellation"):
            build_cp_frame(**fields)

        fields = self.fields("cp")
        fields["tx_masks"] = ((0, 0), (16, 47), (80, 127))
        with self.assertRaisesRegex(ValueError, "unique nonempty"):
            build_cp_frame(**fields)

    def test_symbol_encoder_requires_complete_symbols(self):
        encoder = V90AnaloguePhase4Encoder(16)
        with self.assertRaisesRegex(ValueError, "align"):
            encoder.encode_bits([0, 1, 0])
        with self.assertRaisesRegex(ValueError, "contain bits"):
            V90AnaloguePhase4Encoder(4).encode_bits([0, 2])
        with self.assertRaisesRegex(ValueError, "contain bits"):
            V90AnaloguePhase4Encoder(4).encode_bits([0.0, 1.0])

    def test_controller_requires_start_before_downstream_input(self):
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"),
            cp_fields=self.fields("cp", ack=0), law="pcmu",
            constellation=4, baud=3428.5714285714,
            carrier=1959.1836734694)
        with self.assertRaisesRegex(RuntimeError, "has not started"):
            controller.feed_downstream(b"\xff" * 6)

    REFERENCE_PEER_TYPE1_MP = {
        "type": 1, "ack": 0, "max_a2d_drn": 12, "trellis": 0,
        "nonlinear": 1, "shaping": 1, "rate_mask": 0x1FFF,
        "precoder": (691, 43, -234, -3, 154, 88),
    }

    def started_type1_caller(self):
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"),
            cp_fields=self.fields("cp", ack=0, analog_rate_mask=0x1FFF),
            law="pcmu", constellation=4, baud=3200.0,
            carrier=1828.5714285714)
        controller.start()
        return controller

    def test_mp_acceptance_defers_upstream_power_estimate_to_media_feed(self):
        # The inline estimate is about 100 ms of work; at MP acceptance it
        # stalled the live sender in the middle of CP.
        controller = self.started_type1_caller()
        with patch.object(v34_data.DataTx, "_estimate_power",
                          side_effect=AssertionError("inline power estimate")):
            self.assertTrue(controller._accept_mp(dict(self.REFERENCE_PEER_TYPE1_MP)))
            self.assertIsNone(controller.upstream_transmitter)
            controller._advance_upstream_preparation(32 * 79)
            self.assertIsNone(controller.upstream_transmitter)
            controller._advance_upstream_preparation(32)
        prepared = controller.upstream_transmitter
        self.assertIsNotNone(prepared)
        reference = V90AnalogueUpstreamTransmitter(controller.upstream_profile)
        self.assertEqual(prepared.mapper.avg_power, reference.mapper.avg_power)
        self.assertEqual(prepared.mapper._linear_power,
                         reference.mapper._linear_power)
        self.assertEqual(prepared.encode_b1(), reference.encode_b1())
        bits = [i % 2 for i in range(2 * reference.bits_per_data_frame)]
        self.assertEqual(prepared.encode_bits(bits), reference.encode_bits(bits))

    def test_mp_prime_completes_pending_upstream_preparation(self):
        controller = self.started_type1_caller()
        controller._accept_mp(dict(self.REFERENCE_PEER_TYPE1_MP))
        controller._advance_upstream_preparation(32 * 10)
        self.assertIsNone(controller.upstream_transmitter)
        controller._accept_mp(dict(self.REFERENCE_PEER_TYPE1_MP, ack=1))
        self.assertEqual(controller.state, controller.WAIT_ED)
        reference = V90AnalogueUpstreamTransmitter(controller.upstream_profile)
        self.assertEqual(controller.upstream_transmitter.mapper.avg_power,
                         reference.mapper.avg_power)

    def test_data_fault_hold_is_opt_in_and_bounded(self):
        class Receiver:
            def __init__(self):
                self._pending = []

            def decode_codewords(self, frame):
                self._pending.extend(frame)
                if bytes(frame) == b"\xff" * 6:
                    raise ValueError("received mixed-radix label exceeds negotiated rate")
                self._pending.clear()
                return [1] * 27

        good = b"\x10" * 6
        silent = b"\xff" * 6
        for hold, expect_failed in ((0, True), (2, True), (3, False)):
            with self.subTest(hold=hold):
                controller = V90AnaloguePhase4Controller(
                    cpt_fields=self.fields("cpt"),
                    cp_fields=self.fields("cp", ack=0), law="pcmu",
                    constellation=4, baud=3428.5714285714,
                    carrier=1959.1836734694, data_fault_hold_frames=hold)
                controller.start()
                controller.state = controller.DATA
                controller._awaiting_trn2d = False
                controller._receiver = Receiver()
                controller.feed_downstream(good + silent * 3 + good)
                self.assertEqual(controller.state == controller.FAILED,
                                 expect_failed)
                names = [name for name, _ in controller.events]
                if hold == 3:
                    self.assertEqual(names[-2:], ["data-fault-start", "data-fault-end"])
                    self.assertEqual(controller.events[-1][1]["frames"], 3)
                    self.assertEqual(controller.events[-2][1]["codewords"], "ff" * 6)
                    self.assertEqual(controller._receiver._pending, [])
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            V90AnaloguePhase4Controller(
                cpt_fields=self.fields("cpt"),
                cp_fields=self.fields("cp", ack=0), law="pcmu",
                constellation=4, baud=3428.5714285714,
                carrier=1959.1836734694, data_fault_hold_frames=-1)

    def test_a_sustained_fault_rate_ends_data_but_a_held_burst_does_not(self):
        # 2026-11-22: ~47% faulty frames for 45 s, each run short enough to hold, masked a dead link.
        class Receiver:
            def __init__(self):
                self._pending = []

            def decode_codewords(self, frame):
                self._pending.extend(frame)
                if bytes(frame) == b"\xff" * 6:
                    raise ValueError("Ucode 0 is not legal in its CP interval")
                self._pending.clear()
                return [1] * 27

        good, bad = b"\x10" * 6, b"\xff" * 6

        def controller(hold):
            c = V90AnaloguePhase4Controller(
                cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0), law="pcmu",
                constellation=4, baud=3428.5714285714, carrier=1959.1836734694,
                data_fault_hold_frames=hold)
            c.start()
            c.state, c._awaiting_trn2d, c._receiver = c.DATA, False, Receiver()
            return c

        burst = controller(20)                       # one full-length held burst within clean data
        burst.feed_downstream(good * 200 + bad * 20 + good * 200)
        self.assertEqual(burst.state, burst.DATA)
        steady = controller(20)                      # alternating good/bad: 50% of frames, every run short
        steady.feed_downstream((good + bad) * 120)
        self.assertEqual(steady.state, steady.FAILED)
        self.assertIn("sustained", steady._failure_reason)

    def test_ed_wait_follows_the_measured_round_trip(self):
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0), law="pcmu",
            constellation=4, baud=3428.5714285714, carrier=1959.1836734694)
        self.assertEqual(controller._ed_wait_limit_frames, 4000)                 # nothing measured: 3 s
        controller.round_trip_samples, controller.round_trip_measured = 10400, True   # a 1.3 s round trip
        # V.90 9.6.2: 5000 ms plus two round trips, on the 6-codeword frame clock
        self.assertEqual(controller._ed_wait_limit_frames, (5 * 8000 + 2 * 10400 + 5) // 6)

    def test_ed_wait_is_bounded_on_the_g711_frame_clock(self):
        controllers = [
            V90AnaloguePhase4Controller(
                cpt_fields=self.fields("cpt"),
                cp_fields=self.fields("cp", ack=0), law="pcmu",
                constellation=4, baud=baud, carrier=1959.1836734694)
            for baud in (2400.0, 3428.5714285714)
        ]
        self.assertEqual([item._ed_wait_limit_frames for item in controllers],
                         [4000, 4000])

        class RepeatingMpPrime:
            @staticmethod
            def decode_codewords(_frame):
                return [1] * 12

        controller = controllers[-1]
        controller._started = True
        controller.state = controller.WAIT_ED
        controller._awaiting_trn2d = False
        controller._ed_zero_run = 0
        controller._receiver = RepeatingMpPrime()
        controller.feed_downstream(b"\x00" * (6 * 4001))
        self.assertEqual(controller.state, controller.FAILED)
        self.assertEqual(controller._ed_wait_frames, 4001)
        self.assertEqual(controller.events[-1], (
            "phase4-failed", "timed out waiting for V.90 ED after MP-prime"))

    def test_ed_transition_preserves_cp_state_and_reports_primary_failure(self):
        class ScriptedReceiver:
            def __init__(self, profile, _law):
                self.kind = profile["kind"]
                self.frames = 0

            def decode_codewords(self, _frame):
                self.frames += 1
                if self.kind == "cpt":
                    # Model two Ed frames plus a peer's extra zero frame.
                    if self.frames <= 3:
                        return [0] * 15
                    raise ValueError("CPt rejected the transition frame")
                # Make the candidate B1d frame fail, so E's already-queued
                # output cannot mask the actual Phase 4 qualification error.
                return [0] * 27

        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"),
            cp_fields=self.fields("cp", ack=0), law="pcmu",
            constellation=4, baud=3428.5714285714,
            carrier=1959.1836734694)
        controller._started = True
        controller._awaiting_trn2d = False
        controller.state = controller.WAIT_ED
        controller._receiver = ScriptedReceiver(controller.cpt_profile, "pcmu")
        with patch("v90_analogue_phase4.V90DigitalPhase4Receiver",
                   ScriptedReceiver):
            # Three zero CPt frames are still Ed. The first CPt-invalid frame
            # seeds the CP descrambler but is a transition frame, not B1d.
            controller.feed_downstream(b"\x00" * (6 * 4))
            self.assertEqual(controller.state, controller.WAIT_B1D)
            self.assertEqual(controller._b1d_frames_seen, 0)
            self.assertEqual(controller._receiver.frames, 1)
            self.assertIn(("b1d-transition-frame", {
                "frame_bits": 27, "ones": 0,
                "reason": "CPt rejected boundary frame",
            }), controller.events)
            controller.feed_downstream(b"\x00" * 6)
        self.assertEqual(controller.state, controller.FAILED)
        self.assertEqual(controller._ed_zero_run, 3)
        self.assertIn(("ed-accepted", None), controller.events)
        self.assertIn(("e-sent", 20), controller.events)
        with self.assertRaisesRegex(
                RuntimeError,
                "V.90 upstream B1 unavailable after Phase 4 failure: "
                "V.90 B1d frame was not all ones"):
            controller.encode_upstream_b1()

    def test_ed_extended_zero_run_probes_each_frame_for_cp_b1d_start(self):
        class ScriptedReceiver:
            def __init__(self, profile, _law):
                self.kind = profile["kind"]
                self.frames = 0

            def decode_codewords(self, _frame):
                self.frames += 1
                if self.kind == "cpt":
                    # Three zero frames include the two-frame Ed minimum and
                    # one extra zero-coded boundary frame from the peer.
                    return [0] * 15
                return [1] * 27

        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"),
            cp_fields=self.fields("cp", ack=0), law="pcmu",
            constellation=4, baud=3428.5714285714,
            carrier=1959.1836734694)
        controller._started = True
        controller._awaiting_trn2d = False
        controller.state = controller.WAIT_ED
        controller._receiver = ScriptedReceiver(controller.cpt_profile, "pcmu")
        with patch("v90_analogue_phase4.V90DigitalPhase4Receiver",
                   ScriptedReceiver):
            controller.feed_downstream(b"\x00" * (6 * 3))
            self.assertEqual(controller.state, controller.WAIT_B1D)
            self.assertEqual(controller._b1d_frames_seen, 1)
            controller.feed_downstream(b"\x00" * (6 * 47))
        self.assertEqual(controller.state, controller.DATA)
        self.assertEqual(controller._b1d_frames_seen, 48)
        self.assertIn(("ed-accepted", None), controller.events)
        self.assertIn(("e-sent", 20), controller.events)
        self.assertEqual(controller.events[-1][0], "b1d-qualified")

    def test_b1d_resolves_only_unobservable_pcmu_zero_signs(self):
        cp_fields = self.fields("cp", ack=0, drn=7)
        cp_fields["tx_masks"] = (tuple(range(128)),) * 3
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"), cp_fields=cp_fields,
            law="pcmu", constellation=4, baud=3428.5714285714,
            carrier=1959.1836734694)
        encoder = V90DigitalPhase4Encoder(controller.cp_profile, "pcmu")
        frame_bits = encoder.s + encoder.k
        expected_bits = [1] * (48 * frame_bits)
        wire = bytearray(encoder.encode_bits(expected_bits))
        table = g711_ucode_codewords("pcmu")
        self.assertEqual(int(g711.decode([0xff], "pcmu")[0]), 0)
        self.assertEqual(int(g711.decode([0x7f], "pcmu")[0]), 0)
        self.assertNotEqual(int(g711.decode([0xd5], "pcma")[0]),
                            int(g711.decode([0x55], "pcma")[0]))
        zero_codes = {int(table[0]), int(table[0]) ^ 0x80}
        changed = []
        for index, codeword in enumerate(wire):
            if codeword in zero_codes:
                wire[index] ^= 0x80
                changed.append(index)
        self.assertTrue(changed)

        # Exact codeword decoding sees the sign aliases as different symbols.
        raw_receiver = V90DigitalPhase4Receiver(
            controller.cp_profile, "pcmu")
        self.assertNotEqual(raw_receiver.decode_codewords(wire), expected_bits)

        controller._started = True
        controller._awaiting_trn2d = False
        controller.state = controller.WAIT_B1D
        controller._receiver = V90DigitalPhase4Receiver(
            controller.cp_profile, "pcmu")
        controller.feed_downstream(wire)
        self.assertEqual(controller.state, controller.DATA)
        self.assertEqual(controller._b1d_frames_seen, 48)
        self.assertEqual(sum(event[0] == "b1d-zero-sign-resolved"
                             for event in controller.events), len(changed))

        # A nonzero magnitude error remains fatal; the known training pattern
        # does not turn B1d into a fuzzy threshold.
        bad = bytearray(encoder.encode_bits(expected_bits)[:6])
        bad[1] = int(table[95]) ^ (bad[1] & 0x80)
        strict = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"), cp_fields=cp_fields,
            law="pcmu", constellation=4, baud=3428.5714285714,
            carrier=1959.1836734694)
        strict._started = True
        strict._awaiting_trn2d = False
        strict.state = strict.WAIT_B1D
        strict._receiver = V90DigitalPhase4Receiver(
            strict.cp_profile, "pcmu")
        strict.feed_downstream(bad)
        self.assertEqual(strict.state, strict.FAILED)
        self.assertEqual(strict._b1d_frames_seen, 0)

    def test_rejected_speculative_cp_frame_is_not_reused_at_transition(self):
        cp_fields = self.fields(
            "cp", ack=0, drn=5, analog_rate_mask=0x1fff,
            codec_masks=(tuple(range(16, 32)), tuple(range(32, 64)),
                         tuple(range(80, 128))))
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"),
            cp_fields=cp_fields, law="pcmu",
            constellation=4, baud=3428.5714285714,
            carrier=1959.1836734694)
        controller._started = True
        controller._awaiting_trn2d = False
        controller.state = controller.WAIT_ED
        controller._ed_zero_run = 2

        # Ucodes [15,47,127] are legal under CPt but Ucode 15 is excluded from
        # the negotiated CP map. The real CP decoder buffers this rejected
        # frame before raising, reproducing the state leak found during code review.
        table = g711_ucode_codewords("pcmu")
        boundary = bytes(table[value] for value in (15, 47, 127, 15, 47, 127))
        with self.assertRaisesRegex(ValueError, "Ucode 15 is not legal"):
            V90DigitalPhase4Receiver(controller.cp_profile, "pcmu").decode_codewords(
                boundary)

        controller.feed_downstream(boundary)
        self.assertEqual(controller.state, controller.WAIT_B1D)
        self.assertEqual(controller._b1d_frames_seen, 0)
        self.assertEqual(controller._receiver._pending, [])
        self.assertIn(("b1d-transition-frame", {
            "frame_bits": 15, "ones": 1,
            "reason": "CPt boundary frame is invalid under CP",
        }), controller.events)

        # The latched CP receiver starts with an empty buffer and decodes the
        # following CP-legal mapper frame without seeing the rejected Ucodes.
        next_frame = bytes(table[value]
                           for value in (31, 63, 127, 31, 63, 127))
        decoded = controller._receiver.decode_codewords(next_frame)
        self.assertEqual(len(decoded), round(controller.cp_profile["rate"] * 6 / 8000))
        self.assertEqual(controller._receiver._pending, [])

    def test_gpa_decisions_map_to_v34_qam_points(self):
        decisions = [(rotation, quarter)
                     for quarter in range(4) for rotation in range(4)]
        points = qam_symbols(decisions, 16)
        for (rotation, quarter), point in zip(decisions, points):
            self.assertEqual(point, complex(*v34_tx.C16[quarter])
                             * v34_tx.ROT_CW[rotation])
        with self.assertRaisesRegex(ValueError, "cannot carry a quarter"):
            qam_symbols([(0, 1)], 4)

    def test_phase4_media_tx_renders_continuous_8khz_pcm(self):
        baud = 2400.0 * 10 / 7
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"),
            cp_fields=self.fields("cp", ack=0), law="pcmu",
            constellation=16, baud=baud, carrier=1959.1836734694)
        media = V90AnaloguePhase4MediaTx(
            controller, baud=baud, carrier=1959.1836734694, rms=0.1)
        media.start()
        first = media.read_pcm(160)
        second = media.read_pcm(160)
        self.assertEqual(first.shape, (160,))
        self.assertEqual(second.shape, (160,))
        self.assertTrue(all(math.isfinite(float(v))
                            for v in first))
        self.assertGreater(float((first ** 2).mean()), 0.0)
        self.assertGreater(float((second ** 2).mean()), 0.0)

    def test_cpt_restarts_ri_after_packetized_wait_without_stale_repeat_tail(self):
        """CPt response starts on its own boundary across RTP-sized reads."""
        for law in ("pcmu", "pcma"):
            for wait_packets in (1, 2, 3, 4):
                with self.subTest(law=law, wait_packets=wait_packets):
                    profile = parse_cp(build_cp_frame(
                        **self.fields("cpt", law=law, ack=0)))
                    session = V90DigitalAnswererPhase4Session(
                        uinfo=90, law=law, constellation=4,
                        mp=answerer_mp_profile(3428.5714285714))
                    session.start()
                    initial_and_wait = bytearray()
                    for _ in range(wait_packets):
                        initial_and_wait.extend(session.read_g711(160, law))
                    self.assertTrue(session.receive_profile(profile))
                    actual = session.read_g711(2200, law)

                    reference = V90DigitalAnswererPhase4Session(
                        uinfo=90, law=law, constellation=4,
                        mp=answerer_mp_profile(3428.5714285714))
                    reference.start()
                    reference_initial = reference.read_g711(192, law)
                    reference.receive_profile(profile)
                    response = reference.read_g711(2200, law)
                    initial_remaining = max(0, 192 - len(initial_and_wait))
                    expected = (reference_initial[len(initial_and_wait):]
                                if initial_remaining else b"") + response
                    expected = expected[:len(actual)]
                    self.assertEqual(actual, expected)

    def test_caller_acquires_repeating_ri_after_arbitrary_codeword_offset(self):
        """Acquire the answerer's repeated R-i when receive starts midstream."""
        for law in ("pcmu", "pcma"):
            with self.subTest(law=law):
                controller = V90AnaloguePhase4Controller(
                    cpt_fields=self.fields("cpt", law=law),
                    cp_fields=self.fields("cp", law=law, ack=0),
                    law=law, constellation=4, baud=3428.5714285714,
                    carrier=1959.1836734694)
                controller.start()
                repeated_ri = ri_codewords(90, law, duration_symbols=192)
                # Start seven codewords into the repeated signal, then split
                # its remaining symbols across uneven receive chunks.
                stream = repeated_ri[7:]
                controller.feed_downstream(stream[:11])
                controller.feed_downstream(stream[11:74])
                controller.feed_downstream(stream[74:])
                self.assertIsNotNone(controller._ri_pattern)
                self.assertTrue(controller._awaiting_trn2d)

    def test_delayed_ri_packet_does_not_consume_rbar_transition(self):
        """Keep R-i/R-bar-i aligned when a 160T packet splits a mapper frame."""
        for law in ("pcmu", "pcma"):
            with self.subTest(law=law):
                reference = ri_codewords(90, law, duration_symbols=24)
                # Initial acquisition drops one 24T R-i block. Another 160T
                # R-i packet leaves four symbols of a six-symbol mapper frame
                # in flight; the first two R-bar-i symbols would complete
                # that apparent R-i frame if it were consumed immediately.
                pending = bytearray(
                    ri_codewords(90, law, duration_symbols=192)[24:]
                    + ri_codewords(90, law, duration_symbols=192)[:160]
                    + rbar_i_codewords(90, law, duration_symbols=24))
                transition = V90AnaloguePhase4Controller._find_rbar_transition(
                    pending, reference)
                self.assertEqual(transition, (168 + 160, 3))
                self.assertIsNone(V90AnaloguePhase4Controller._find_rbar_transition(
                    bytearray(ri_codewords(90, law, duration_symbols=192)),
                    reference))

    def _paired_caller_at_mp(self, law="pcmu"):
        baud, carrier = 2400.0 * 10 / 7, 1959.1836734694
        caller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt", law=law),
            cp_fields=self.fields("cp", law=law, ack=0, drn=5, analog_rate_mask=0x1FFF),
            law=law, constellation=4, baud=baud, carrier=carrier)
        media = V90AnaloguePhase4MediaTx(caller, baud=baud, carrier=carrier, rms=0.1)
        answerer = V90DigitalAnswererPhase4Session(
            uinfo=90, law=law, constellation=4, mp=answerer_mp_profile(baud))
        answerer.start()
        initial_ri = answerer.read_g711(160, law) + answerer.read_g711(32, law)
        cpt_symbols = media.start()
        media.feed_downstream(initial_ri)
        media.feed_downstream(answerer.read_g711(160, law))
        answerer.feed_symbols(cpt_symbols)
        return caller, media, answerer

    def test_an_rtp_gap_while_waiting_for_mp_is_erased_not_fatal(self):
        # A Patton 3120 call that had finished Phase 3 died on one lost 20 ms
        # packet while waiting for MP (2026-11-21). MP repeats with a CRC, so
        # erasing the frames the gap touched costs at most one copy.
        # Inside TRN2d, and straddling TRN2d into the first MP copy (which is lost).
        for drop_at in (24 + 500, 24 + 1950, 24 + 2040 - 5):
            with self.subTest(drop_at=drop_at):
                caller, media, answerer = self._paired_caller_at_mp()
                media.feed_downstream(answerer.read_g711(drop_at, "pcmu"))
                self.assertEqual(caller.state, caller.WAIT_MP)
                lost = answerer.read_g711(160, "pcmu")          # never arrives
                self.assertEqual(len(lost), 160)
                self.assertTrue(caller.conceal_downstream(160))
                cp_symbols = []
                for _ in range(60):
                    cp_symbols.extend(media.feed_downstream(answerer.read_g711(160, "pcmu")))
                    if cp_symbols:
                        break
                self.assertTrue(cp_symbols)
                self.assertEqual(caller.state, caller.WAIT_MP_PRIME)
                self.assertEqual(caller.concealed_codewords, 160)
                self.assertIn("downstream-erasure", [e[0] for e in caller.events])
                profiles = answerer.feed_symbols(cp_symbols)
                self.assertEqual([p["kind"] for p in profiles], ["cp"])

    def test_an_rtp_gap_in_ed_or_b1d_still_reaches_aligned_data(self):
        # 2026-11-22: concealment extended past the MP waits. One lost 20 ms packet
        # at each point from MP-prime through Ed and B1d must still reach DATA with
        # the mapper frames aligned: proven by an exact LAPM exchange both ways.
        law, constellation, drn = "pcmu", 4, 22
        baud, carrier = 2400.0 * 10 / 7, 1959.1836734694
        outcomes = []
        for lead in range(1, 420, 17):
            with self.subTest(lead=lead):
                cp_fields = self.fields("cp", law=law, ack=0, drn=drn, analog_rate_mask=0x1FFF)
                cp_fields["tx_masks"] = (tuple(range(128)),) * 3
                caller = V90AnaloguePhase4Controller(
                    cpt_fields=self.fields("cpt", law=law), cp_fields=cp_fields, law=law,
                    constellation=constellation, baud=baud, carrier=carrier)
                media = V90AnaloguePhase4MediaTx(caller, baud=baud, carrier=carrier, rms=0.1)
                answerer = V90DigitalAnswererPhase4Session(
                    uinfo=90, law=law, constellation=constellation, mp=answerer_mp_profile(baud))
                answerer.start()
                initial_ri = answerer.read_g711(160, law) + answerer.read_g711(32, law)
                cpt_symbols = media.start()
                media.feed_downstream(initial_ri)
                media.feed_downstream(answerer.read_g711(160, law))
                answerer.feed_symbols(cpt_symbols)
                cp_symbols, remaining = [], 24 + 2040 + 36
                while remaining and not cp_symbols:
                    packet = answerer.read_g711(min(160, remaining), law)
                    remaining -= len(packet)
                    cp_symbols.extend(media.feed_downstream(packet))
                answerer.feed_symbols(cp_symbols)
                for _ in range(200):                              # to MP-prime/CP-prime
                    if caller.state == caller.WAIT_ED:
                        break
                    response = media.feed_downstream(answerer.read_g711(160, law))
                    if response:
                        answerer.feed_symbols(response)
                dropped_in = None
                media.feed_downstream(answerer.read_g711(lead, law))
                if caller.state != caller.DATA:
                    dropped_in = caller.state
                    answerer.read_g711(160, law, data_bit_source=lambda n: [1] * n)   # lost
                    self.assertTrue(caller.conceal_downstream(160), dropped_in)
                for _ in range(300):
                    if caller.state in (caller.DATA, caller.FAILED):
                        break
                    media.read_pcm(160)                           # lets E and upstream B1 play out
                    # After B1d a real answerer streams data: mark idle before LAPM.
                    media.feed_downstream(answerer.read_g711(
                        160, law, data_bit_source=lambda n: [1] * n))
                for _ in range(10):
                    if media.upstream_b1_symbols is not None:
                        break
                    media.read_pcm(160)
                self.assertEqual(caller.state, caller.DATA, msg=(dropped_in, caller._failure_reason,
                                 [e[0] for e in caller.events[-12:]],
                                 caller._b1d_frames_seen, caller._b1d_resync_frames, caller._b1d_slack_frames,
                                 caller._erasure_discard, len(caller._downstream_pending), caller.events[-6:]))
                outcomes.append(dropped_in)
                self.assertTrue(caller.upstream_transmitter is not None and caller.upstream_transmitter.b1_sent,
                                msg=(dropped_in, caller.state, caller.lapm is None, caller.upstream_transmitter,
                                     media.upstream_b1_symbols is None, [e[0] for e in caller.events][-8:]))
                upstream = V90UpstreamDataReceiver(caller.upstream_profile, remote_role="answer")
                upstream.start_b1(0)
                for index, symbol in enumerate(media.upstream_b1_symbols):
                    upstream.feed_symbol(index, symbol)
                answerer_lapm = V90LapmLink(rate=int(round(caller.cp_profile["rate"])),
                                            calling_party=False)
                caller_payload = bytes((i * 29 + 7) & 0xFF for i in range(96))
                answer_payload = bytes((i * 53 + 11) & 0xFF for i in range(96))
                caller.feed_bytes(caller_payload)
                answerer_lapm.feed_bytes(answer_payload)
                up_bits = 3 * caller.upstream_transmitter.bits_per_data_frame
                frame_bits = round(caller.cp_profile["rate"] * 6 / 8000)
                down_octets = int(round(up_bits * caller.cp_profile["rate"]
                                        / caller.upstream_profile.rate)) // frame_bits * 6
                got_caller, got_answerer = bytearray(), bytearray()
                for _ in range(100):
                    self.assertNotEqual(caller.state, caller.FAILED,
                                        msg=(dropped_in, caller._failure_reason,
                                             [e for e in caller.events if e[0] in (
                                                 "downstream-erasure", "b1d-qualified", "ed-latched-after-erasure",
                                                 "b1d-resync-frame")][:6]))
                    for _ in range(3):
                        decoded = []
                        for offset, symbol in enumerate(media.queue_next_upstream_frame(),
                                                        start=upstream.next_symbol):
                            decoded.extend(upstream.feed_symbol(offset, symbol))
                        if decoded:
                            answerer_lapm.feed_line_bits(decoded)
                    got_answerer.extend(answerer_lapm.take_received())
                    media.feed_downstream(answerer.read_g711(
                        down_octets, law, data_bit_source=answerer_lapm.read_tx_bits))
                    got_caller.extend(caller.take_received())
                    if bytes(got_caller) == answer_payload and bytes(got_answerer) == caller_payload:
                        break
                self.assertEqual((bytes(got_caller), bytes(got_answerer)),
                                 (answer_payload, caller_payload), msg=dropped_in)
        # The sweep must actually have exercised both new states.
        self.assertIn(V90AnaloguePhase4Controller.WAIT_ED, outcomes)
        self.assertIn(V90AnaloguePhase4Controller.WAIT_B1D, outcomes)

    def test_digital_rate_renegotiation_in_data_keeps_lapm_and_steps_upstream_down(self):
        self._exercise_rate_renegotiation(answerer_mp_profile(2400.0 * 10 / 7))

    def test_patton_style_rate_renegotiation_28800_to_26400_with_nonlinear_and_shaping(self):
        self._exercise_rate_renegotiation({"mp_type": 0, "max_a2d_drn": 12, "trellis": 0, "nonlinear": 1,
                                           "shaping": 1, "rate_mask": 2047})

    ZERO_MP = {"mp_type": 1, "max_a2d_drn": 12, "trellis": 0, "nonlinear": 0, "shaping": 0, "rate_mask": 2047,
               "precoder": [0] * 6}

    @contextlib.contextmanager
    def _mp_prime_repeats(self, count=5):
        """An answerer that sends MP-prime ``count`` times before Ed, as a Cisco MICA does."""
        original = V90DigitalPhase4Transmitter.next_mp

        def repeating(transmitter):
            transmitter.repeats = getattr(transmitter, "repeats", 0) + (transmitter.state == transmitter.WAIT_CP_PRIME)
            end, transmitter._end_signal = transmitter._end_signal, None
            transmitter._end_signal = end if transmitter.repeats >= count else None
            try:
                return original(transmitter)
            finally:
                transmitter._end_signal = end

        def latch(transmitter, signal):
            transmitter._end_signal = signal
            return b""
        with patch.object(V90DigitalPhase4Transmitter, "next_mp", repeating), \
                patch.object(V90DigitalPhase4Transmitter, "_latch_end_signal", latch):
            yield

    def test_zeros_within_an_mp_prime_are_not_ed(self):
        # MP type 1 without precoding holds 97 zero bits: more than two frames of them under this CPt. An answerer
        # that repeats MP-prime a few times before Ed had us switch to CP in the middle of one.
        with self._mp_prime_repeats():
            caller, _media, answerer, _pump, exchange = self._reneg_harness(self.ZERO_MP)
            self.assertGreaterEqual(answerer.transmitter.repeats, 5)
            self.assertNotIn("b1d-transition-frame", [name for name, _ in caller.events])
            exchange(3)

    def _lose(self, start, pieces):
        """Lose ``pieces`` octets in a row, from ``start`` octets after MP-prime was accepted on."""
        original, seen = V90AnaloguePhase4MediaTx.feed_downstream, {"octets": 0, "state": None}
        cuts = [start + sum(pieces[:i]) for i in range(len(pieces) + 1)]

        def feed(media, codewords):
            output, rest = [], bytes(codewords)
            while rest:
                at = seen["octets"]
                if at >= cuts[-1]:
                    return output + original(media, rest)
                step = min(len(rest), next(cut for cut in cuts if cut > at) - at)
                if at >= start:
                    seen["state"] = seen["state"] or media.controller.state
                    self.assertTrue(media.controller.conceal_downstream(step))
                else:
                    output += original(media, rest[:step])
                if at or media.controller.state == media.controller.WAIT_ED:
                    seen["octets"] += step
                rest = rest[step:]
            return output
        return patch.object(V90AnaloguePhase4MediaTx, "feed_downstream", feed), seen

    def test_lost_audio_from_mp_prime_to_b1d_is_never_ed(self):
        # Concealed frames made an Ed out of the zeros within MP-prime, and two losses in a row counted the frame
        # they share twice, which moved the place where Ed can be.
        states = set()
        for pieces in ((160,), (160, 160, 160), (7, 160), (80, 80)):
            for start in range(1, 900, 31):
                with self.subTest(start=start, pieces=pieces), self._mp_prime_repeats():
                    lose, seen = self._lose(start, pieces)
                    with lose:
                        caller, _media, answerer, _pump, exchange = self._reneg_harness(self.ZERO_MP)
                        exchange(3)
                    self.assertGreaterEqual(answerer.transmitter.repeats, 5)
                    states.add(seen["state"])
                    self.assertIsNone(caller._ed_probe)                 # nothing left for a renegotiation
        self.assertLessEqual({V90AnaloguePhase4Controller.WAIT_ED, V90AnaloguePhase4Controller.WAIT_B1D}, states)

    def test_losses_in_a_row_count_the_frame_they_share_once(self):
        counts = []
        for pieces in ((480,), (160, 160, 160), (1, 2, 1, 476)):
            caller = V90AnaloguePhase4Controller(cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0),
                                                 law="pcmu", constellation=4, baud=3200.0, carrier=1828.57)
            caller.start()
            caller._awaiting_trn2d, caller.state, caller._mp_phase = False, caller.WAIT_ED, 13
            for piece in pieces:
                self.assertTrue(caller.conceal_downstream(piece))
            counts.append((caller._mp_phase, caller._ed_wait_frames, caller._maybe_b1d_frames))
        self.assertEqual(counts, [(93, 80, 80)] * 3)

    def test_losses_after_ed_leave_as_much_leeway_in_pieces_as_in_one(self):
        # Ed has come and B1d begins within the loss, so B1d may end early by all the frames lost after Ed.
        for start in (460, 464):
            leeway = []
            for pieces in ((160,), (80, 80), (40, 40, 80)):
                with self._mp_prime_repeats(5), self._lose(start, pieces)[0]:
                    caller, _media, _answerer, _pump, _exchange = self._reneg_harness(self.ZERO_MP)
                leeway += [detail["slack_frames"] for name, detail in caller.events
                           if name == "ed-latched-after-erasure"]
            with self.subTest(start=start):
                self.assertEqual(len(leeway), 3)
                self.assertEqual(len(set(leeway)), 1, leeway)
                self.assertGreaterEqual(leeway[0], 160 // 6)

    def test_a_loss_over_the_end_of_b1d_counts_only_the_rest_as_data(self):
        for pieces, data in (((24,), 2), ((6, 6, 12), 2), ((12,), 0), ((6,), None)):
            caller = V90AnaloguePhase4Controller(cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0),
                                                 law="pcmu", constellation=4, baud=3200.0, carrier=1828.57)
            caller.start()
            caller._awaiting_trn2d, caller.state, caller._b1d_frames_seen = False, caller.WAIT_B1D, 46
            for piece in pieces:
                self.assertTrue(caller.conceal_downstream(piece))
            self.assertEqual(caller.state, caller.WAIT_B1D if data is None else caller.DATA)
            self.assertEqual(getattr(caller, "data_erased_frames", 0), data or 0)

    def _spoil_b1d(self, number):
        """One wrong bit in frame ``number`` of the answerer's B1d."""
        original = V90DigitalPhase4Transmitter._emit_ed_and_b1d

        def spoiled(transmitter):
            sent = bytearray(original(transmitter))
            at = len(sent) - 48 * 6 + (number - 1) * 6
            sent[at] ^= 0x80                                            # the sign carries a bit
            return bytes(sent)
        return patch.object(V90DigitalPhase4Transmitter, "_emit_ed_and_b1d", spoiled)

    def test_a_faulty_b1d_is_not_taken_for_its_end(self):
        # Leeway for B1d's end comes only from frames that can have been B1d: not from a loss long before it.
        for frame, repeats, loss in ((48, 5, None), (5, 12, (100, (320,))), (30, 12, (100, (320,))), (5, 5, None),
                                    (46, 5, (460, (160,))), (46, 5, (460, (80, 80)))):
            with self.subTest(frame=frame, loss=loss), self._mp_prime_repeats(repeats), self._spoil_b1d(frame):
                lose = self._lose(*loss)[0] if loss else contextlib.nullcontext()
                with lose, self.assertRaisesRegex(AssertionError, "B1d frame was not all ones"):
                    self._reneg_harness(self.ZERO_MP)

    @contextlib.contextmanager
    def _first_data_not_ones(self):
        """One wrong bit in the first data frame: B1d's last octet is 747, counted as ``_lose`` does."""
        inner, count = V90AnaloguePhase4MediaTx.feed_downstream, [0]

        def feed(media, codewords):
            sent, at = bytearray(codewords), 750 - count[0]
            if count[0] and 0 <= at < len(sent):
                sent[at] ^= 0x80
            output = inner(media, bytes(sent))
            if count[0] or media.controller.state == media.controller.WAIT_ED:
                count[0] += len(sent)
            return output
        with patch.object(V90AnaloguePhase4MediaTx, "feed_downstream", feed):
            yield

    def test_the_first_data_after_a_loss_over_ed_is_never_taken_for_a_faulty_b1d(self):
        # Nor when our count of MP-prime's frames, or of its length, is wrong.
        accept = V90AnaloguePhase4Controller._accept_mp
        for phase, period, starts in ((0, None, range(290, 480, 13)), (-1, None, (446, 453, 459, 466)),
                                      (1, None, (446, 453, 459, 466)), (0, 1000, (446, 453, 459, 466))):
            def miscounted(caller, message):
                output = accept(caller, message)
                if caller.state == caller.WAIT_ED and caller._mp_phase is not None:
                    caller._mp_phase += phase
                    caller._mp_period = period or caller._mp_period
                return output
            for pieces in ((160,), (80, 80), (40, 40, 80), (20, 160), (320,)):
                for start in starts:
                    lose, seen = self._lose(start, pieces)
                    with self.subTest(start=start, pieces=pieces, phase=phase, period=period), \
                            self._mp_prime_repeats(5), lose, self._first_data_not_ones(), \
                            patch.object(V90AnaloguePhase4Controller, "_accept_mp", miscounted):
                        caller, *_ = self._reneg_harness(self.ZERO_MP)
                        self.assertEqual(caller.state, caller.DATA)
                        self.assertIsNotNone(seen["state"])             # the audio really was lost

    def test_b1d_still_ends_mp_prime_when_our_count_of_its_length_is_wrong(self):
        # Also when MP-prime has no zeros of its own, and CPt can't read the first frame of B1d.
        original = V90AnaloguePhase4Controller._accept_mp

        def wrong(caller, message):
            output = original(caller, message)
            if caller.state == caller.WAIT_ED and caller._mp_phase is not None:
                caller._mp_period = 1000
            return output
        for profile in (self.ZERO_MP, answerer_mp_profile(2400.0 * 10 / 7)):
            with self.subTest(mp_type=profile["mp_type"]), \
                    patch.object(V90AnaloguePhase4Controller, "_accept_mp", wrong):
                caller, _media, _answerer, _pump, exchange = self._reneg_harness(profile)
                self.assertIn("ed-latched-after-erasure", [name for name, _ in caller.events])
                self.assertEqual(len([name for name, _ in caller.events if name == "b1d-qualified"]), 1)
                exchange(3)

    def test_cp_before_the_answerers_first_mp(self):
        # V.90 9.4.2.3: CP doesn't wait for MP. Our answerer uses it once its first MP is out.
        with patch.object(v90_analogue_phase4, "SCR_BEFORE_CP", 0.0):
            caller, _media, _answerer, _pump, exchange = self._reneg_harness(answerer_mp_profile(2400.0 * 10 / 7))
            exchange(5)

    def test_one_early_cp_is_enough_for_the_answerer(self):
        received = []
        original = V90DigitalAnswererPhase4Session.receive_profile

        def first_only(session, profile):
            if profile["kind"] == "cp" and profile["ack"] == 0:
                received.append(session.transmitter.mp_frames_sent)
                if len(received) > 1 and not inside:
                    return False                                        # every other copy is lost
            return original(session, profile)
        inside = []
        read = V90DigitalAnswererPhase4Session.read_g711

        def reading(session, *args, **kwargs):
            inside.append(1)
            try:
                return read(session, *args, **kwargs)
            finally:
                inside.pop()
        with patch.object(v90_analogue_phase4, "SCR_BEFORE_CP", 0.0), \
                patch.object(V90DigitalAnswererPhase4Session, "receive_profile", first_only), \
                patch.object(V90DigitalAnswererPhase4Session, "read_g711", reading):
            caller, _media, _answerer, _pump, exchange = self._reneg_harness(answerer_mp_profile(2400.0 * 10 / 7))
            exchange(5)
        self.assertEqual(received[0], 0)
        names = [name for name, _ in caller.events]
        self.assertLess(names.index("mp-accepted"), names.index("mp-prime-accepted"))

    def test_after_rbar_i_come_scr_and_then_cp_although_no_mp_has_come(self):
        for constellation in (4, 16):
            with self.subTest(constellation=constellation):
                caller = V90AnaloguePhase4Controller(
                    cpt_fields=self.fields("cpt", law="pcmu"), cp_fields=self.fields("cp", law="pcmu", ack=0),
                    law="pcmu", constellation=constellation, baud=3200.0, carrier=1828.57)
                decoder = V90CpSymbolDecoder(constellation)
                self.assertEqual([p["kind"] for p in decoder.feed(caller.start() + caller.repeat_cpt())], ["cpt"] * 2)
                caller._awaiting_trn2d = False                          # R-bar-i has come
                sent, kinds = 0, []
                while not kinds and sent < 3200:
                    symbols = caller.repeat_cpt()
                    sent += len(symbols)
                    kinds = [p["kind"] for p in decoder.feed(symbols)]
                self.assertEqual(kinds, ["cp"])
                self.assertGreaterEqual(sent, 0.4 * 3200)
                self.assertLess(sent, 0.6 * 3200)

    def test_a_renegotiation_uses_the_points_of_jd_bit_48(self):
        caller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt", law="pcmu"), cp_fields=self.fields("cp", law="pcmu", ack=0),
            law="pcmu", constellation=16, renegotiation_constellation=4, baud=3200.0, carrier=1828.57)
        caller.start()
        caller._begin_renegotiation()
        self.assertEqual([p["kind"] for p in V90CpSymbolDecoder(4).feed(caller.repeat_cpt())], ["cp"])

    def _reneg_harness(self, mp_profile):
        """A caller and digital answerer paired into DATA with LAPM; returns (caller, media, answerer, pump, exchange)."""
        law, constellation, drn = "pcmu", 4, 22
        baud, carrier = 2400.0 * 10 / 7, 1959.1836734694
        cp_fields = self.fields("cp", law=law, ack=0, drn=drn, analog_rate_mask=0x1FFF)
        cp_fields["tx_masks"] = (tuple(range(1, 128)),) * 3
        caller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt", law=law), cp_fields=cp_fields, law=law,
            constellation=constellation, baud=baud, carrier=carrier, data_fault_hold_frames=200)
        media = V90AnaloguePhase4MediaTx(caller, baud=baud, carrier=carrier, rms=0.1)
        answerer = V90DigitalAnswererPhase4Session(
            uinfo=90, law=law, constellation=constellation, mp=mp_profile)
        answerer.start()
        initial_ri = answerer.read_g711(160, law) + answerer.read_g711(32, law)
        cpt = media.start()
        media.feed_downstream(initial_ri)
        media.feed_downstream(answerer.read_g711(160, law))
        answerer.feed_symbols(cpt)
        answer_lapm = V90LapmLink(rate=int(round(caller.cp_profile["rate"])), calling_party=False)
        upstream = {"rx": None, "b1": None}
        # Every CPt/CP/CP-prime repeat the caller renders reaches the answerer, as on a line.
        for name in ("repeat_cpt", "repeat_cp", "repeat_cp_prime"):
            def forwarded(original=getattr(caller, name)):
                decisions = original()
                answerer.feed_symbols(decisions)
                return decisions
            setattr(caller, name, forwarded)

        def source(n):
            return answer_lapm.read_tx_bits(n) if answerer.state == answerer.transmitter.DATA_READY else [1] * n

        def pump(packets, *, until=None):
            for _ in range(packets):
                if until is not None and until():
                    return True
                media.read_pcm(160)
                response = media.feed_downstream(answerer.read_g711(160, law, data_bit_source=source))
                if response:
                    answerer.feed_symbols(response)
                if media.upstream_b1_symbols is not None and media.upstream_b1_symbols is not upstream["b1"]:
                    upstream["b1"] = media.upstream_b1_symbols          # a new B1: the upstream (re)starts here
                    rx = V90UpstreamDataReceiver(caller.upstream_profile, remote_role="answer")
                    rx.start_b1(0)
                    for i, sym in enumerate(media.upstream_b1_symbols):
                        rx.feed_symbol(i, sym)
                    upstream["rx"] = rx
                if (caller.state == caller.DATA and upstream["rx"] is not None
                        and upstream["b1"] is media.upstream_b1_symbols):
                    for _ in range(3):
                        decoded = []
                        for off, sym in enumerate(media.queue_next_upstream_frame(), start=upstream["rx"].next_symbol):
                            decoded.extend(upstream["rx"].feed_symbol(off, sym))
                        if decoded:
                            answer_lapm.feed_line_bits(decoded)
            return until is not None and until()

        def exchange(tag):
            up = bytes((i * 29 + tag) & 0xFF for i in range(96))
            down = bytes((i * 53 + tag) & 0xFF for i in range(96))
            caller.feed_bytes(up)
            answer_lapm.feed_bytes(down)
            got_up, got_down = bytearray(), bytearray()

            def done():
                got_up.extend(answer_lapm.take_received())
                got_down.extend(caller.take_received())
                return bytes(got_up) == up and bytes(got_down) == down
            self.assertTrue(pump(600, until=done), (tag, len(got_up), len(got_down), caller.state))

        self.assertTrue(pump(400, until=lambda: caller.state == caller.DATA),
                        (caller.state, caller._failure_reason, answerer.state, [n for n, _ in caller.events][-6:]))
        return caller, media, answerer, pump, exchange

    def _exercise_rate_renegotiation(self, mp_profile):
        # 2026-11-22: a Patton 3120 sent Rd and MP asking our 28800 upstream down to 26400 on three calls; we never
        # answered (review #1005). The caller must answer (9.6.2.2), keep its LAPM link and carry data at the new rate.
        law, constellation, drn = "pcmu", 4, 22
        baud, carrier = 2400.0 * 10 / 7, 1959.1836734694
        cp_fields = self.fields("cp", law=law, ack=0, drn=drn, analog_rate_mask=0x1FFF)
        cp_fields["tx_masks"] = (tuple(range(1, 128)),) * 3
        caller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt", law=law), cp_fields=cp_fields, law=law,
            constellation=constellation, baud=baud, carrier=carrier, data_fault_hold_frames=200)
        media = V90AnaloguePhase4MediaTx(caller, baud=baud, carrier=carrier, rms=0.1)
        answerer = V90DigitalAnswererPhase4Session(
            uinfo=90, law=law, constellation=constellation, mp=mp_profile)
        answerer.start()
        initial_ri = answerer.read_g711(160, law) + answerer.read_g711(32, law)
        cpt = media.start()
        media.feed_downstream(initial_ri)
        media.feed_downstream(answerer.read_g711(160, law))
        answerer.feed_symbols(cpt)
        answer_lapm = V90LapmLink(rate=int(round(caller.cp_profile["rate"])), calling_party=False)
        upstream = {"rx": None, "b1": None}
        # Every CPt/CP/CP-prime repeat the caller renders reaches the answerer, as on a line.
        for name in ("repeat_cpt", "repeat_cp", "repeat_cp_prime"):
            def forwarded(original=getattr(caller, name)):
                decisions = original()
                answerer.feed_symbols(decisions)
                return decisions
            setattr(caller, name, forwarded)

        def source(n):
            return answer_lapm.read_tx_bits(n) if answerer.state == answerer.transmitter.DATA_READY else [1] * n

        def pump(packets, *, until=None):
            for _ in range(packets):
                if until is not None and until():
                    return True
                media.read_pcm(160)
                response = media.feed_downstream(answerer.read_g711(160, law, data_bit_source=source))
                if response:
                    answerer.feed_symbols(response)
                if media.upstream_b1_symbols is not None and media.upstream_b1_symbols is not upstream["b1"]:
                    upstream["b1"] = media.upstream_b1_symbols          # a new B1: the upstream (re)starts here
                    rx = V90UpstreamDataReceiver(caller.upstream_profile, remote_role="answer")
                    rx.start_b1(0)
                    for i, sym in enumerate(media.upstream_b1_symbols):
                        rx.feed_symbol(i, sym)
                    upstream["rx"] = rx
                if (caller.state == caller.DATA and upstream["rx"] is not None
                        and upstream["b1"] is media.upstream_b1_symbols):
                    for _ in range(3):
                        decoded = []
                        for off, sym in enumerate(media.queue_next_upstream_frame(), start=upstream["rx"].next_symbol):
                            decoded.extend(upstream["rx"].feed_symbol(off, sym))
                        if decoded:
                            answer_lapm.feed_line_bits(decoded)
            return until is not None and until()

        def exchange(tag):
            up = bytes((i * 29 + tag) & 0xFF for i in range(96))
            down = bytes((i * 53 + tag) & 0xFF for i in range(96))
            caller.feed_bytes(up)
            answer_lapm.feed_bytes(down)
            got_up, got_down = bytearray(), bytearray()

            def done():
                got_up.extend(answer_lapm.take_received())
                got_down.extend(caller.take_received())
                return bytes(got_up) == up and bytes(got_down) == down
            self.assertTrue(pump(600, until=done), (tag, len(got_up), len(got_down), caller.state))

        self.assertTrue(pump(400, until=lambda: caller.state == caller.DATA),
                        (caller.state, caller._failure_reason, answerer.state, [n for n, _ in caller.events][-6:]))
        exchange(7)
        first_rate = caller.upstream_profile.rate
        link = caller.lapm
        answerer.start_rate_renegotiation(first_rate // 2400 - 1)       # one step down, as the Patton asked
        self.assertTrue(pump(600, until=lambda: caller.renegotiations == 1 and caller.state == caller.DATA
                             and not caller.renegotiating), (caller.state, caller._failure_reason, caller.events[-6:]))
        names = [n for n, _ in caller.events]
        self.assertIn("v90-rd-detected", names)
        self.assertIn("v90-rate-renegotiation-complete", names)
        self.assertEqual(caller.upstream_profile.rate, first_rate - 2400)
        self.assertIs(caller.lapm, link)                               # the V.42 link survives
        exchange(11)

    def test_a_carried_lapm_link_is_adopted_and_retimed_at_mp(self):
        caller, media, answerer = self._paired_caller_at_mp()
        retimed = []
        from types import SimpleNamespace
        carried = SimpleNamespace(resume=retimed.append)
        caller.carried_lapm = carried
        for _ in range(60):
            if media.feed_downstream(answerer.read_g711(160, "pcmu")):
                break
        self.assertIs(caller.lapm, carried)
        self.assertEqual(retimed, [int(caller.upstream_profile.rate)])
        self.assertIsNone(caller.carried_lapm)
        self.assertIn("lapm-carried-across-retrain", [n for n, _ in caller.events])

    def test_consecutive_erasures_keep_mapper_alignment_at_every_offset(self):
        # Two lost packets in a row: the second erasure must start from the
        # first one's frame position, not add its pending discard (review #988).
        for offset in range(500, 506):
            with self.subTest(offset=offset):
                caller, media, answerer = self._paired_caller_at_mp()
                media.feed_downstream(answerer.read_g711(24 + offset, "pcmu"))
                for _ in range(2):
                    answerer.read_g711(160, "pcmu")              # never arrives
                    self.assertTrue(caller.conceal_downstream(160))
                cp_symbols = []
                for _ in range(60):
                    cp_symbols.extend(media.feed_downstream(answerer.read_g711(160, "pcmu")))
                    if cp_symbols or caller.state == caller.FAILED:
                        break
                self.assertEqual(caller.state, caller.WAIT_MP_PRIME, caller.events[-1:])
                self.assertEqual(caller.concealed_codewords, 320)

    def test_erasure_split_across_a_short_tail_keeps_alignment(self):
        # A gap, a short packet (shorter than the pending discard), then another gap.
        for offset in range(500, 506):
            with self.subTest(offset=offset):
                caller, media, answerer = self._paired_caller_at_mp()
                media.feed_downstream(answerer.read_g711(24 + offset, "pcmu"))
                answerer.read_g711(161, "pcmu")
                self.assertTrue(caller.conceal_downstream(161))
                media.feed_downstream(answerer.read_g711(1, "pcmu"))
                answerer.read_g711(160, "pcmu")
                self.assertTrue(caller.conceal_downstream(160))
                for _ in range(60):
                    if media.feed_downstream(answerer.read_g711(160, "pcmu")) or caller.state == caller.FAILED:
                        break
                self.assertEqual(caller.state, caller.WAIT_MP_PRIME, caller.events[-1:])

    def test_erasure_is_refused_outside_the_training_states(self):
        controller = V90AnaloguePhase4Controller(
            cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0),
            law="pcmu", constellation=4, baud=3428.5714285714, carrier=1959.1836734694)
        self.assertFalse(controller.conceal_downstream(160))       # not started
        controller.start()
        self.assertTrue(controller.conceal_downstream(160))        # R-i repeats: re-acquired (2026-11-22)
        controller._awaiting_trn2d = False
        for state in (controller.WAIT_ED, controller.WAIT_B1D):     # counted Ed/B1d (2026-11-22)
            controller.state = state
            self.assertTrue(controller.conceal_downstream(160), state)
        controller.state = controller.DATA                          # data: frames lost, alignment kept (2026-11-22)
        self.assertTrue(controller.conceal_downstream(160))
        controller.state = controller.FAILED
        self.assertFalse(controller.conceal_downstream(160))
        with self.assertRaises(ValueError):
            controller.conceal_downstream(-1)

    def test_caller_answerer_phase4_and_lapm_exchange_payload(self):
        self._exercise_caller_answerer_phase4_and_lapm_exchange_payload(
            omit_ucode0=False)

    def test_caller_answerer_phase4_and_lapm_exchange_without_ucode0(self):
        self._exercise_caller_answerer_phase4_and_lapm_exchange_payload(
            omit_ucode0=True)

    def test_caller_answerer_phase4_and_lapm_exchange_without_cp_ucode0(self):
        # captured peer keeps Ucode 0 in CPt training but cannot carry its sign in
        # DATA; the CP-only omission must still train and pass LAPM.
        self._exercise_caller_answerer_phase4_and_lapm_exchange_payload(
            omit_ucode0=True, cp_only=True)

    def _exercise_caller_answerer_phase4_and_lapm_exchange_payload(
            self, *, omit_ucode0: bool, cp_only: bool = False):
        baud = 2400.0 * 10 / 7
        carrier = 1959.1836734694
        mp_profiles = (
            ("type0", answerer_mp_profile(baud), 33600),
            ("captured_peer-type1", {
                "mp_type": 1, "max_a2d_drn": 12, "trellis": 0,
                "nonlinear": 1, "shaping": 1, "rate_mask": 0x1FFF,
                "precoder": (520, -52, -119, 1, 116, 137),
            }, 28800),
        )
        for law in ("pcmu", "pcma"):
            for constellation in (4, 16):
                for downstream_drn in (5, 22):
                    for mp_name, mp_profile, expected_upstream_rate in mp_profiles:
                        with self.subTest(law=law, constellation=constellation,
                                            downstream_drn=downstream_drn,
                                            mp_profile=mp_name):
                            cpt_fields = self.fields("cpt", law=law)
                            cp_fields = self.fields("cp", law=law, ack=0,
                                                    drn=downstream_drn,
                                                    analog_rate_mask=0x1FFF)
                            if downstream_drn == 22:
                                # 56 kbit/s requires 36 modulus bits per six-octet
                                # data frame; exercise the largest permitted Ucode
                                # maps rather than silently limiting this pair to a
                                # lower-capacity test constellation.
                                cp_fields["tx_masks"] = (
                                    tuple(range(128)),) * 3
                            if omit_ucode0:
                                for fields in ((cp_fields,) if cp_only
                                               else (cpt_fields, cp_fields)):
                                    fields["tx_masks"] = tuple(
                                        tuple(value for value in mask if value != 0)
                                        for mask in fields["tx_masks"])
                            caller = V90AnaloguePhase4Controller(
                                cpt_fields=cpt_fields, cp_fields=cp_fields,
                                law=law, constellation=constellation,
                                baud=baud, carrier=carrier,
                                capture_data_bits=True)
                            media = V90AnaloguePhase4MediaTx(
                                caller, baud=baud, carrier=carrier, rms=0.1)
                            answerer = V90DigitalAnswererPhase4Session(
                                uinfo=90, law=law, constellation=constellation,
                                mp=mp_profile)

                            answerer.start()
                            # The analogue caller can identify initial R-i partway
                            # through the second media packet. It starts CPt while
                            # the tail of that packet is already in flight.
                            initial_ri = (answerer.read_g711(160, law)
                                          + answerer.read_g711(32, law))
                            self.assertEqual(len(initial_ri), 192)
                            cpt_symbols = media.start()
                            # The caller has already acquired initial R-i before
                            # it sends CPt. Feed that observed 192T through its
                            # receive path so the post-CPt R-bar-i is recognized
                            # as the transition signal, not as first acquisition.
                            self.assertEqual(media.feed_downstream(initial_ri), [])
                            # Model one RTP turnaround after CPt starts: the
                            # answerer may have another R-i packet in flight
                            # before it receives CPt and switches to R-bar-i.
                            delayed_ri = answerer.read_g711(160, law)
                            self.assertEqual(len(delayed_ri), 160)
                            self.assertEqual(media.feed_downstream(delayed_ri), [])
                            cpt_profiles = answerer.feed_symbols(cpt_symbols)
                            self.assertEqual(len(cpt_profiles), 1)
                            self.assertEqual(cpt_profiles[0]["kind"], "cpt")

                            # Advance actual answerer output in 20 ms G.711 packets.
                            # The caller's decoded MP produces CP, which is fed back
                            # immediately as the live upstream symbol event.
                            # A Type 1 MP is 192 bits instead of the 90-bit
                            # Type 0 frame, so allow its longer codeword
                            # expansion to finish before expecting CP.
                            mp_tail = 600 if mp_name == "captured_peer-type1" else 36
                            remaining = 24 + 2040 + mp_tail
                            cp_symbols = []
                            while remaining:
                                packet = answerer.read_g711(min(160, remaining), law)
                                remaining -= len(packet)
                                cp_symbols.extend(media.feed_downstream(packet))
                                if cp_symbols:
                                    break
                            self.assertTrue(cp_symbols)
                            # Model one media-packet turnaround: the answerer may
                            # emit another MP before CP reaches its parser.
                            duplicate_mp = answerer.read_g711(36, law)
                            self.assertEqual(media.feed_downstream(duplicate_mp), [])
                            self.assertEqual(caller.state, caller.WAIT_MP_PRIME)
                            cp_profiles = answerer.feed_symbols(cp_symbols)
                            self.assertEqual(len(cp_profiles), 1)
                            self.assertEqual(cp_profiles[0]["kind"], "cp")
                            self.assertEqual(cp_profiles[0]["ack"], 0)
                            self.assertEqual(caller.state, caller.WAIT_MP_PRIME)
                            self.assertEqual(caller.upstream_profile.rate,
                                             expected_upstream_rate)
                            if mp_name == "captured_peer-type1":
                                self.assertTrue(caller.upstream_profile.nonlinear)
                                self.assertTrue(caller.upstream_profile.shaping)
                                self.assertEqual(caller.upstream_profile.precoder,
                                                 mp_profile["precoder"])
                            # Let MP′, CP′, Ed and B1d advance in RTP-sized
                            # packets. The Type 1 MP is longer than Type 0 and
                            # may not align to a test read boundary; stopping
                            # on protocol state avoids consuming queued Ed/B1d
                            # using an assumed fixed MP′ byte count.
                            cp_prime_profiles = []
                            for _ in range(200):
                                if caller.state == caller.WAIT_ED:
                                    break
                                packet = answerer.read_g711(160, law)
                                response = media.feed_downstream(packet)
                                if response:
                                    cp_prime_profiles.extend(
                                        answerer.feed_symbols(response))
                            self.assertEqual(caller.state, caller.WAIT_ED)
                            self.assertEqual(len(cp_prime_profiles), 1)
                            self.assertEqual(cp_prime_profiles[0]["ack"], 1)
                            self.assertIsNone(media.upstream_b1_symbols)
                            self.assertFalse(caller.upstream_transmitter.b1_sent)
                            self.assertNotIn(("e-sent", 20), caller.events)
                            # The analogue side must hold CP′ through the return
                            # delay; E/B1 are gated on receiving the two Ed frames.
                            media.read_pcm(160)
                            self.assertEqual(caller.state, caller.WAIT_ED)
                            self.assertNotIn(("e-sent", 20), caller.events)
                            for _ in range(200):
                                if caller.state == caller.DATA:
                                    break
                                packet = answerer.read_g711(160, law)
                                media.feed_downstream(packet)
                            self.assertEqual(caller.state, caller.DATA,
                                             msg=caller._failure_reason)
                            self.assertIn(("ed-accepted", None), caller.events)
                            self.assertEqual(caller._b1d_frames_seen, 48)

                            # E already queued caller B1 on the shared media clock;
                            # it must not wait for the independent downstream B1d.
                            upstream = V90UpstreamDataReceiver(
                                caller.upstream_profile, remote_role="answer")
                            upstream_b1 = media.upstream_b1_symbols
                            self.assertIsNotNone(upstream_b1)
                            upstream.start_b1(0)
                            gain = 0.71 * np.exp(0.27j)
                            for index, symbol in enumerate(upstream_b1):
                                upstream.feed_symbol(index, gain * symbol)
                            self.assertEqual(upstream.state, upstream.DATA)
                            answerer_lapm = V90LapmLink(
                                rate=int(round(caller.cp_profile["rate"])),
                                calling_party=False)
                            self.assertEqual(caller.cp_profile["rate"],
                                             (downstream_drn + 20) * 8000 / 6)
                            caller_payload = bytes((index * 29 + 7) & 0xFF
                                                   for index in range(128))
                            answer_payload = bytes((index * 53 + 11) & 0xFF
                                                   for index in range(128))
                            caller.feed_bytes(caller_payload)
                            answerer_lapm.feed_bytes(answer_payload)
                            up_bits_per_slice = (
                                3 * caller.upstream_transmitter.bits_per_data_frame)
                            down_bits_per_slice = int(round(
                                up_bits_per_slice * caller.cp_profile["rate"] /
                                caller.upstream_profile.rate))
                            frame_bits = round(caller.cp_profile["rate"] * 6 / 8000)
                            self.assertEqual(down_bits_per_slice % frame_bits, 0)
                            down_octets = down_bits_per_slice // frame_bits * 6
                            received_caller = bytearray()
                            received_answerer = bytearray()

                            for _ in range(100):
                                for _ in range(3):
                                    upstream_symbols = media.queue_next_upstream_frame()
                                    decoded = []
                                    for offset, symbol in enumerate(
                                            upstream_symbols,
                                            start=upstream.next_symbol):
                                        decoded.extend(upstream.feed_symbol(
                                            offset, gain * symbol))
                                    if decoded:
                                        answerer_lapm.feed_line_bits(decoded)
                                received_answerer.extend(answerer_lapm.take_received())

                                downstream = answerer.read_g711(
                                    down_octets, law,
                                    data_bit_source=answerer_lapm.read_tx_bits)
                                self.assertEqual(len(downstream), down_octets)
                                media.feed_downstream(downstream)
                                received_caller.extend(caller.take_received())
                                if (bytes(received_caller) == answer_payload
                                        and bytes(received_answerer) == caller_payload):
                                    break

                            self.assertEqual((caller.lapm.v42_mode,
                                              answerer_lapm.v42_mode), ("lapm", "lapm"))
                            self.assertEqual(bytes(received_caller), answer_payload)
                            self.assertEqual(bytes(received_answerer), caller_payload)

    def test_analogue_initiated_renegotiation_steps_upstream_down_and_keeps_lapm(self):
        # 2026-11-22 2600.network: the Patton idled in V.42 flags while none of our upstream frames reached it, and
        # took 17 s to renegotiate on its own. We initiate (9.6.2.1): S, S-bar, CP capped one step down, then the
        # digital modem's Rd and the usual MP exchange; the V.42 link survives.
        caller, media, answerer, pump, exchange = self._reneg_harness(answerer_mp_profile(2400.0 * 10 / 7))
        exchange(7)
        first_rate = caller.upstream_profile.rate
        link = caller.lapm
        self.assertTrue(caller.initiate_renegotiation("test"))
        self.assertFalse(caller.initiate_renegotiation("again"))          # one at a time
        pump(4)
        self.assertTrue(caller._initiating)
        self.assertEqual(caller.state, caller.DATA)
        mask = caller.cp_profile["analog_rate_mask"]
        self.assertLessEqual(max(4800 + 2400 * b for b in range(13) if mask & (1 << b)), first_rate - 2400)
        answerer.start_rate_renegotiation(14)                              # the digital modem would allow more
        self.assertTrue(pump(600, until=lambda: caller.renegotiations == 1 and caller.state == caller.DATA
                             and not caller.renegotiating), (caller.state, caller._failure_reason, caller.events[-6:]))
        start = [v for n, v in caller.events if n == "v90-rate-renegotiation-start"][-1]
        self.assertTrue(start["initiated"])
        self.assertEqual(caller.upstream_profile.rate, first_rate - 2400)   # our CP capped it
        self.assertEqual(caller.local_upstream_cap, first_rate - 2400)
        self.assertIs(caller.lapm, link)
        exchange(11)

    def test_an_initiated_renegotiation_without_rd_fails_for_a_retrain(self):
        caller, media, answerer, pump, exchange = self._reneg_harness(answerer_mp_profile(2400.0 * 10 / 7))
        caller.round_trip_samples = 800
        self.assertTrue(caller.initiate_renegotiation("test"))
        self.assertTrue(pump(400, until=lambda: caller.state == caller.FAILED), caller.state)
        self.assertEqual(caller._failure_code, "renegotiation_unanswered")
        self.assertEqual(caller.renegotiations, 0)

    def test_the_peer_not_hearing_us_is_three_unanswered_t401s_against_its_flags(self):
        from types import SimpleNamespace
        caller = V90AnaloguePhase4Controller(cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0, drn=22),
                                             law="pcmu", constellation=4, baud=2400.0 * 10 / 7,
                                             carrier=1959.1836734694)
        v42 = SimpleNamespace(peer_unanswering=True, stats={"t401_expiries": 2})
        caller.lapm = SimpleNamespace(_v42=v42)
        self.assertFalse(caller._peer_not_hearing_us())
        v42.stats["t401_expiries"] = 3
        self.assertTrue(caller._peer_not_hearing_us())
        caller._lapm_expiries_at_step = 3                                  # counted again after each step
        self.assertFalse(caller._peer_not_hearing_us())
        v42.peer_unanswering = False
        v42.stats["t401_expiries"] = 9
        self.assertFalse(caller._peer_not_hearing_us())

    def test_an_mp_with_drn_zero_is_the_peers_cleardown(self):
        # 9.7: a Patton 3120 sent MP with drn = 0 on its second renegotiation (2026-11-22); that ended the call with
        # a policy ValueError instead of a cleardown.
        caller = V90AnaloguePhase4Controller(cpt_fields=self.fields("cpt"), cp_fields=self.fields("cp", ack=0, drn=22),
                                             law="pcmu", constellation=4, baud=2400.0 * 10 / 7,
                                             carrier=1959.1836734694)
        caller.start()
        out = caller._accept_mp({"type": 0, "max_a2d_drn": 0, "max_a2d_rate": 0, "trellis": 0, "nonlinear": 0,
                                 "shaping": 0, "ack": 0, "rate_mask": 0})
        self.assertEqual(out, [])
        self.assertEqual(caller.state, caller.FAILED)
        self.assertEqual(caller._failure_code, "peer_cleardown")
        self.assertIn("v90-cleardown-requested", [n for n, _ in caller.events])


if __name__ == "__main__":
    unittest.main()
