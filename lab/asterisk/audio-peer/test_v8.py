#!/usr/bin/env python3
"""V.8: our negotiator against itself, with echo/noise, and against SpanDSP's V.8 as an independent reference."""
import math
import random
import unittest

import v8
import numpy as np
from g711 import linear_to_ulaw, ulaw_to_linear


def loop(call, ans, seconds=14.0, delay=40, noise=0.0, seed=1):
    rng = random.Random(seed)
    to_a, to_c = [0] * delay, [0] * delay
    for _ in range(int(seconds * 50)):
        c, a = call.tx(160), ans.tx(160)
        to_a += c
        to_c += a
        xa, xc = to_a[:160], to_c[:160]
        del to_a[:160], to_c[:160]
        if noise:
            xa = [v + rng.gauss(0, noise) for v in xa]
            xc = [v + rng.gauss(0, noise) for v in xc]
        call.rx(xc)
        ans.rx(xa)
        if call.status in (2, 3, 4) and ans.status in (2, 3, 4):
            break


class SelfTests(unittest.TestCase):
    def test_captured_patton_v8_octets_decode_by_offer_intersection(self):
        # Forced V.34 capture: peer JM has the standard tags but no selected
        # modulation, so the intersection with our V.34-only CM is empty.
        forced_v34 = v8.V8Negotiator(
            True, modulations=v8.V8_MOD_V34,
            protocols=v8.V8_PROTOCOL_LAPM_V42)
        forced_v34._on_jm([0xC1, 0x05, 0x10, 0x10, 0x2A])
        self.assertEqual(forced_v34.result["jm_octets"],
                         [0xC1, 0x05, 0x10, 0x10, 0x2A])
        self.assertEqual(forced_v34.result["modulations"], 0)
        self.assertEqual(forced_v34.result["protocols"], v8.V8_PROTOCOL_NONE)

        # Earlier broad-offer capture: the same parser returns V.32/V.22/V.21.
        broad_offer = v8.V8Negotiator(
            True, modulations=v8.V8_MOD_V32 | v8.V8_MOD_V22 | v8.V8_MOD_V21,
            protocols=v8.V8_PROTOCOL_LAPM_V42)
        broad_offer._on_jm([0xC1, 0x05, 0x13, 0x90, 0x2A])
        self.assertEqual(broad_offer.result["jm_octets"],
                         [0xC1, 0x05, 0x13, 0x90, 0x2A])
        self.assertEqual(broad_offer.result["modulations"], 0x206)

        # The answer-side result preserves the CM bytes too.
        answer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34)
        answer._on_cm([0xC1, 0x05, 0x13, 0x90, 0x2A])
        self.assertEqual(answer.result["cm_octets"],
                         [0xC1, 0x05, 0x13, 0x90, 0x2A])
        self.assertEqual(answer.result["modulations"], 0)

    def test_message_coding(self):
        self.assertEqual(v8.call_function_octet(6), 0xC1)
        self.assertEqual(v8.modulation_octets(v8.V8_MOD_V34 | v8.V8_MOD_V32 | v8.V8_MOD_V21)[0], 0x45)
        bits = v8.build_message(6, v8.V8_MOD_V32)
        self.assertEqual(bits[:20], [1] * 10 + v8.SYNC_CM_JM)
        self.assertEqual(v8.parse_sequence(bits[20:]), [0xC1, 0x05, 0x11, 0x10])
        bits_with_lapm = v8.build_message(6, v8.V8_MOD_V34, v8.V8_PROTOCOL_LAPM_V42)
        self.assertEqual(v8.parse_sequence(bits_with_lapm[20:]), [0xC1, 0x45, 0x10, 0x10, 0x2A])
        self.assertEqual(v8.decode_modulations(v8.modulation_octets(v8.V8_MOD_V34 | v8.V8_MOD_V22)),
                         v8.V8_MOD_V34 | v8.V8_MOD_V22)

    def test_pcm_role_message_coding_is_explicit_and_keeps_legacy_bool(self):
        analog_cm = v8.build_message(6, v8.V8_MOD_V34,
                                     pcm=v8.V8_PCM_ANALOG)
        self.assertEqual(v8.parse_sequence(analog_cm[20:]),
                         [0xC1, 0x65, 0x10, 0x10, 0x0D, 0x27])

        digital_jm = v8.build_message(6, v8.V8_MOD_V34,
                                      pcm=v8.V8_PCM_DIGITAL,
                                      pstn_access_bits=v8.V8_PSTN_ACCESS_DIGITAL_NETWORK)
        self.assertEqual(v8.parse_sequence(digital_jm[20:]),
                         [0xC1, 0x65, 0x10, 0x10, 0x8D, 0x47])
        self.assertEqual(v8.parse_sequence(v8.build_message(6, v8.V8_MOD_V34, pcm=True)[20:])[-1],
                         0x27)

    def test_pcm_availability_requires_v34_and_rejects_unknown_bits(self):
        with self.assertRaises(ValueError):
            v8.build_message(6, v8.V8_MOD_V32, pcm=v8.V8_PCM_ANALOG)
        with self.assertRaises(ValueError):
            v8.build_message(6, v8.V8_MOD_V34, pcm=1 << 4)
        with self.assertRaises(ValueError):
            v8.V8Negotiator(False, modulations=v8.V8_MOD_V32,
                            pcm_availability=v8.V8_PCM_DIGITAL)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_pcm_roles_negotiate_between_analog_caller_and_digital_answerer(self):
        call = v8.V8Negotiator(
            True, modulations=v8.V8_MOD_V34,
            pcm_availability=v8.V8_PCM_ANALOG,
            pstn_access_bits=v8.V8_PSTN_ACCESS_CALL_CELLULAR)
        answer = v8.V8Negotiator(
            False, modulations=v8.V8_MOD_V34,
            pcm_availability=v8.V8_PCM_DIGITAL,
            pstn_access_bits=v8.V8_PSTN_ACCESS_DIGITAL_NETWORK)
        loop(call, answer)

        self.assertEqual((call.status, answer.status), (2, 2))
        self.assertTrue(call.result["pcm_negotiated"])
        self.assertTrue(answer.result["pcm_negotiated"])
        self.assertEqual(call.result["pcm_availability"], v8.V8_PCM_DIGITAL)
        self.assertEqual(answer.result["pcm_availability"], v8.V8_PCM_ANALOG)
        self.assertEqual(call.result["pcm_negotiated_bits"], v8.V8_PCM_ANALOG)
        self.assertEqual(answer.result["pcm_negotiated_bits"], v8.V8_PCM_DIGITAL)
        self.assertEqual(call.result["pstn_access_bits"],
                         v8.V8_PSTN_ACCESS_CALL_CELLULAR | v8.V8_PSTN_ACCESS_DIGITAL_NETWORK)
        self.assertEqual(answer.result["pstn_access_bits"], v8.V8_PSTN_ACCESS_CALL_CELLULAR)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_pcm_is_not_negotiated_by_default_or_without_common_v34(self):
        default_call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34)
        default_answer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34)
        loop(default_call, default_answer)
        self.assertFalse(default_call.result["pcm_negotiated"])
        self.assertFalse(default_answer.result["pcm_negotiated"])

        no_v34_call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V32)
        no_v34_answer = v8.V8Negotiator(
            False, modulations=v8.V8_MOD_V34,
            pcm_availability=v8.V8_PCM_DIGITAL)
        loop(no_v34_call, no_v34_answer)
        self.assertFalse(no_v34_call.result["pcm_negotiated"])
        self.assertFalse(no_v34_answer.result["pcm_negotiated"])

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_caller_and_answerer_negotiate_the_common_modulation(self):
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34 | v8.V8_MOD_V32, protocols=v8.V8_PROTOCOL_LAPM_V42)
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V32 | v8.V8_MOD_V22)
        loop(call, ans)
        self.assertEqual((call.status, ans.status), (2, 2), (call.status, ans.status))
        self.assertEqual(call.result["modulations"], v8.V8_MOD_V32)
        self.assertEqual(ans.result["modulations"], v8.V8_MOD_V32)
        self.assertEqual(call.result["call_function"], 6)
        self.assertEqual(call.result["protocols"], v8.V8_PROTOCOL_NONE)
        self.assertEqual(ans.result["protocols"], v8.V8_PROTOCOL_NONE)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_lapm_is_a_mutual_protocol_and_is_reported_by_both_sides(self):
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34,
                               protocols=v8.V8_PROTOCOL_LAPM_V42)
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34,
                              protocols=v8.V8_PROTOCOL_LAPM_V42)
        loop(call, ans)
        self.assertEqual((call.status, ans.status), (2, 2))
        self.assertEqual(call.result["protocols"], v8.V8_PROTOCOL_LAPM_V42)
        self.assertEqual(ans.result["protocols"], v8.V8_PROTOCOL_LAPM_V42)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_lapm_is_not_reported_for_a_v21_only_common_modulation(self):
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V21 | v8.V8_MOD_V22,
                               protocols=v8.V8_PROTOCOL_LAPM_V42)
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V21,
                              protocols=v8.V8_PROTOCOL_LAPM_V42)
        loop(call, ans)
        self.assertEqual((call.result["modulations"], ans.result["modulations"]),
                         (v8.V8_MOD_V21, v8.V8_MOD_V21))
        self.assertEqual((call.result["protocols"], ans.result["protocols"]),
                         (v8.V8_PROTOCOL_NONE, v8.V8_PROTOCOL_NONE))

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_with_delay_and_noise(self):
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34)
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34)
        loop(call, ans, delay=1200, noise=150)
        self.assertEqual((call.status, ans.status), (2, 2))
        self.assertEqual(call.result["modulations"], v8.V8_MOD_V34)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_answerer_waits_at_least_200ms_before_ansam(self):
        answer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V21)
        initial = [answer.tx(160) for _ in range(10)]
        self.assertTrue(all(not any(frame) for frame in initial),
                        "answerer must remain silent for the first 200 ms")
        self.assertTrue(any(answer.tx(160)), "ANSam should begin after the 200 ms guard")

    def _lose_caller_cj(self, *, answer_heard=True):
        """Caller and answerer through 20 ms frames, the caller's CJ lost on the way (a network insertion broke it).
        With answer_heard False the caller never hears JM, so it keeps sending CM. Returns (call, answer, CM end)."""
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34)
        answer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34)
        cm_end = None
        for _ in range(8 * 50):
            caller_pcm, answer_pcm = call.tx(160), answer.tx(160)
            if call._stage in ("cj_pending", "post_cj", "done"):
                cm_end = answer.rx_t if cm_end is None else cm_end
                caller_pcm = [0] * len(caller_pcm)
            jm_lost = not answer_heard and answer._stage == "jm"
            call.rx([0] * len(answer_pcm) if jm_lost else answer_pcm)
            answer.rx(caller_pcm)
            if call._stage == "done" and answer._stage == "done":
                break
        return call, answer, cm_end

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_answerer_ends_jm_when_cm_stops_without_cj(self):
        # V.8 8.2.3: JM normally runs until CJ; if CJ is not received, the absence of CM may end it.
        call, answer, cm_end = self._lose_caller_cj()
        self.assertEqual(call.status, 2)
        self.assertEqual(answer._stage, "done")
        self.assertTrue(answer.cj_missed)
        self.assertTrue(answer.result["cj_missed"])
        self.assertEqual(answer.status, 2)
        self.assertIsNotNone(cm_end)
        self.assertLessEqual(answer.rx_t - cm_end, answer._cm_absent + v8.FS // 10)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_answerer_keeps_jm_while_cm_continues(self):
        call, answer, _ = self._lose_caller_cj(answer_heard=False)
        self.assertEqual(answer._stage, "jm")
        self.assertFalse(answer.cj_missed)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_upstream_dropout_while_cm_continues_does_not_end_jm(self):
        # A caller that has not yet heard JM keeps sending CM; a 40 or 80 ms gap in it must not
        # pass for CM having stopped. Both CM lengths: LAPM alone, and with PCM availability.
        profiles = (
            ({}, {}),
            ({"pcm_availability": v8.V8_PCM_ANALOG}, {"pcm_availability": v8.V8_PCM_DIGITAL}),
        )
        for call_kw, answer_kw in profiles:
            for width in (320, 640):
                for start in range(0, 30 * 160, 160):
                    with self.subTest(pcm=bool(call_kw), width=width, start=start):
                        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34, protocols=1, **call_kw)
                        answer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34, protocols=1, **answer_kw)
                        for _ in range(8 * 50):
                            c, a = call.tx(160), answer.tx(160)
                            call.rx(a)
                            answer.rx(c)
                            if answer._stage == "jm":
                                break
                        self.assertEqual(answer._stage, "jm")
                        for j in range(0, 3 * 8000, 160):
                            c = call.tx(160)
                            answer.tx(160)
                            call.rx([0] * 160)
                            erased = start <= j < start + width
                            answer.rx([0] * 160 if erased else c)
                        self.assertEqual(call._stage, "cm")
                        self.assertEqual(answer._stage, "jm")
                        self.assertFalse(answer.cj_missed)

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_caller_sends_required_silence_after_cj_before_v21(self):
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V21)
        answer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V21)
        te_silence_samples = 0
        caller_silence = None
        silence_samples = 0
        answer_silence = None
        answer_silence_samples = 0

        # Drive the negotiated audio as 20 ms RTP frames, as the production
        # DCE does. Capture the caller's samples after CJ completes and before
        # the V.8 state becomes available for the selected V.21 engine.
        for _ in range(14 * 50):
            stage_before_tx = call._stage
            answer_stage_before_tx = answer._stage
            caller_pcm = call.tx(160)
            answer_pcm = answer.tx(160)
            if stage_before_tx == "te":
                te_silence_samples += len(caller_pcm)
                self.assertEqual(caller_pcm, [0] * len(caller_pcm))
            if caller_silence is not None and stage_before_tx == "post_cj":
                silence_samples += len(caller_pcm)
                self.assertEqual(caller_pcm, [0] * len(caller_pcm))
            elif call._stage == "post_cj":
                caller_silence = call.t
            if answer_silence is not None and answer_stage_before_tx == "post_cj":
                answer_silence_samples += len(answer_pcm)
                self.assertEqual(answer_pcm, [0] * len(answer_pcm))

            call.rx(answer_pcm)
            answer.rx(caller_pcm)
            if answer_silence is None and answer._stage == "post_cj":
                answer_silence = answer.t
            if call.status == answer.status == 2:
                break

        self.assertEqual((call.status, answer.status), (2, 2))
        self.assertGreaterEqual(te_silence_samples, int(0.5 * v8.FS))
        self.assertIsNotNone(caller_silence)
        # 75 ± 5 ms, quantized to the 20 ms media cadence, permits 80 ms.
        self.assertGreaterEqual(silence_samples, int(0.070 * v8.FS))
        self.assertLessEqual(silence_samples, int(0.080 * v8.FS))
        self.assertIsNotNone(answer_silence)
        self.assertGreaterEqual(answer_silence_samples, int(0.070 * v8.FS))
        self.assertLessEqual(answer_silence_samples, int(0.080 * v8.FS))

    @unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
    def test_answerer_reports_a_non_v8_call_when_no_cm_arrives(self):
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V32)
        for _ in range(50 * 7):
            ans.tx(160)
            ans.rx([0] * 160)
        self.assertEqual(ans.status, 3)


@unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
class AnsamDetectionTests(unittest.TestCase):
    def test_caller_accepts_pcmu_ansam_with_off_tone_noise(self):
        """The 2100 Hz + 15 Hz AM cue survives G.711 and substantial unrelated energy."""
        import numpy as np

        rng = random.Random(42)
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34 | v8.V8_MOD_V22)
        source = v8._AnsAm(2500.0)
        detected_at = None
        for tick in range(100):
            frame = source.read(160)
            pcmu = [
                ulaw_to_linear(linear_to_ulaw(int(round(float(sample) + rng.gauss(0.0, 2000.0)))))
                for sample in frame
            ]
            call.rx(pcmu)
            if call.status == 1:
                detected_at = tick * 0.020
                break

        self.assertIsNotNone(detected_at, "valid ANSam was missed after PCMU coding")
        self.assertLessEqual(detected_at, 0.6)
        self.assertEqual(call.status, 1)
        self.assertFalse(call.plain_ans)

        # Pin the regression to the former failure condition: the actual 2100 Hz
        # concentration is below the old 0.70 tone gate while the AM is present.
        buf = call._rx.buf[-40 * 80:]
        n = np.arange(len(buf)) + call._rx.base + len(call._rx.buf) - len(buf)
        z = buf * np.exp(-2j * math.pi * 2100.0 * n / v8.FS)
        env = np.abs(z.reshape(-1, 80).sum(axis=1)) / 80 * 2
        total = np.sqrt(np.mean(buf ** 2) * 2)
        self.assertLess(float(np.median(env)) / total, 0.70)

    @staticmethod
    def _first_decision(tone, losses, shift=0):
        """When (s) the tone with these (start, length) losses in samples was taken for ANSam, None if it was not;
        after each loss the tone goes on ``shift`` samples away from where it was."""
        tone, moved = np.array(tone, dtype=float), 0
        heard = np.zeros(len(tone))
        edge = 0
        for start, length in [*losses, (len(tone), 0)]:
            heard[edge:start] = tone[edge + moved:start + moved][:start - edge]
            edge, moved = start + length, moved - shift
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34 | v8.V8_MOD_V22)
        for i in range(0, len(heard), 160):
            call.rx([ulaw_to_linear(linear_to_ulaw(int(round(v)))) for v in heard[i:i + 160]])
            if call.status == 1:
                return (i + 160) / v8.FS
        return None

    def test_lost_audio_does_not_hold_ansam_back(self):
        # TuxedoCat (12-30): 20, 60 and 20 ms lost in the first 0.7 s of its tone held our CM back by 0.5 s, and the
        # answerer ended its tone just before its JM was due.
        tone = v8._AnsAm(2500.0).read(2 * v8.FS)
        losses = [(1600, 160), (2880, 480), (5920, 160)]
        whole = self._first_decision(tone, [])
        for shift in (0, 200):
            with self.subTest(shift=shift):
                self.assertLessEqual(self._first_decision(tone, losses, shift), whole + 0.05)

    def test_a_phase_reversal_in_noise_is_not_lost_audio(self):
        # A reversal inside a 10 ms block cancels its 2100 Hz; the block is as loud as the others.
        source = v8._AnsAm(2500.0)
        source.read(1640)
        rng = np.random.default_rng(2)
        tone = source.read(8000) + rng.normal(0, 1200, 8000)
        self.assertLessEqual(self._first_decision(tone, []), .46)

    def test_lost_audio_does_not_turn_plain_ans_into_ansam(self):
        # CS1773 (12-26): 50 and 40 ms lost from an unmodulated tone were taken for its AM.
        n = np.arange(2 * v8.FS)
        rng = random.Random(7)
        for noise in (0.0, 300.0, 800.0):
            tone = [2500.0 * math.sin(2 * math.pi * 2100.0 * i / v8.FS + math.pi * (i // 3600 % 2))
                    + rng.gauss(0.0, noise) for i in n]
            for first in range(3200, 4800, 240):
                with self.subTest(noise=noise, first=first):
                    self.assertIsNone(self._first_decision(tone, [(first, 360), (first + 1000, 320), (9000, 160)]))

    def test_plain_ans_with_phase_reversals_is_not_misread_as_ansam(self):
        """Noisy legacy 2100 Hz ANS still follows the no-V.8 path after PCMU."""
        import numpy as np

        rng = random.Random(42)
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34 | v8.V8_MOD_V22)
        for tick in range(200):
            n = tick * 160 + np.arange(160)
            reversal = (n // int(0.450 * v8.FS)) % 2
            frame = 2500.0 * np.sin(2 * math.pi * 2100.0 * n / v8.FS + math.pi * reversal)
            pcmu = [
                ulaw_to_linear(linear_to_ulaw(int(round(float(sample) + rng.gauss(0.0, 2000.0)))))
                for sample in frame
            ]
            call.rx(pcmu)

        self.assertNotEqual(call.status, 1, "plain ANS must not be accepted as ANSam")
        self.assertTrue(call.plain_ans, "unmodulated ANS must remain eligible for legacy fallback")
        self.assertEqual(call._stage, "wait_ans")


def _scripted_answerer_caller(jm_repeats, then_tone_a=True, seconds=9.0):
    """Our caller against a scripted far end: ANSam, `jm_repeats` JM sequences, then 2400 Hz (V.34 tone A) or silence."""
    import numpy as np
    call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V32 | v8.V8_MOD_V34)
    ansam = v8._AnsAm(3000.0)
    jm = v8._Fsk(v8.V21_H, 1500.0)
    jm.bits = v8.build_message(6, v8.V8_MOD_V32 | v8.V8_MOD_V34, 0) * jm_repeats
    n_ans, jm_started, phase = 0, None, 0
    for tick in range(int(seconds * 50)):
        call.tx(160)
        t = tick * 0.02
        if t < 1.5:
            x = np.zeros(160)
        elif call.status == 0 or call._stage == 'wait_ans':
            x = ansam.read(160)
        elif call._stage in ('te', 'cm') and (jm_started is None and call._stage == 'cm' or jm_started is not None):
            if jm_started is None:
                jm_started = t
            if jm.bits:
                x = jm.read(160)
            elif then_tone_a:
                x = 3000.0 * np.sin(2 * np.pi * 2400.0 * (np.arange(160) + phase) / 8000.0); phase += 160
            else:
                x = np.zeros(160)
        else:
            x = np.zeros(160)
        call.rx(x)
        if call.status in (2, 3, 4):
            break
    return call


class SingleJmTests(unittest.TestCase):
    def test_one_jm_then_tone_a_completes_v8(self):
        call = _scripted_answerer_caller(jm_repeats=1)
        self.assertEqual(call.status, 2)
        self.assertTrue(call.single_jm)

    def test_one_jm_then_silence_does_not_complete(self):
        call = _scripted_answerer_caller(jm_repeats=1, then_tone_a=False)
        self.assertNotEqual(call.status, 2)

    def test_switch_disables_it(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {'V34_V8_SINGLE_JM': '0'}):
            call = _scripted_answerer_caller(jm_repeats=1)
        self.assertNotEqual(call.status, 2)

    def test_repeated_jm_completes_the_normal_way(self):
        call = _scripted_answerer_caller(jm_repeats=5)
        self.assertEqual(call.status, 2)
        self.assertFalse(call.single_jm)


def _ref():
    try:
        import spandsp_v8
        return spandsp_v8.V8Negotiator if spandsp_v8.available() else None
    except Exception:
        return None


@unittest.skipUnless(_ref(), "libspandsp (reference implementation) not available")
class InteropTests(unittest.TestCase):
    def test_our_caller_with_the_reference_answerer_selects_v21(self):
        import spandsp_v8
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V21)
        ans = _ref()(False, modulations=spandsp_v8.V8_MOD_V21)
        loop(call, ans)
        self.assertEqual((call.status, ans.status), (2, 2), (call.status, ans.status))
        self.assertEqual(call.result["modulations"], v8.V8_MOD_V21)
        self.assertEqual(ans.result["modulations"], spandsp_v8.V8_MOD_V21)
        self.assertEqual(call.result["call_function"], v8.V8_CALL_V_SERIES)

    def test_reference_caller_with_our_answerer_selects_v21(self):
        import spandsp_v8
        call = _ref()(True, modulations=spandsp_v8.V8_MOD_V21)
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V21)
        loop(call, ans)
        self.assertEqual((call.status, ans.status), (2, 2), (call.status, ans.status))
        self.assertEqual(call.result["modulations"], spandsp_v8.V8_MOD_V21)
        self.assertEqual(ans.result["modulations"], v8.V8_MOD_V21)

    def test_our_caller_with_the_reference_answerer(self):
        import spandsp_v8
        call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V34 | v8.V8_MOD_V32)
        ans = _ref()(False, modulations=spandsp_v8.V8_MOD_V34 | spandsp_v8.V8_MOD_V32)
        loop(call, ans)
        self.assertEqual((call.status, ans.status), (2, 2), (call.status, ans.status))
        self.assertEqual(call.result["modulations"] & v8.V8_MOD_V34, v8.V8_MOD_V34)

    def test_the_reference_caller_with_our_answerer(self):
        import spandsp_v8
        call = _ref()(True, modulations=spandsp_v8.V8_MOD_V34 | spandsp_v8.V8_MOD_V32)
        ans = v8.V8Negotiator(False, modulations=v8.V8_MOD_V34 | v8.V8_MOD_V32)
        loop(call, ans)
        self.assertEqual((call.status, ans.status), (2, 2), (call.status, ans.status))
        self.assertEqual(ans.result["modulations"] & v8.V8_MOD_V34, v8.V8_MOD_V34)


if __name__ == "__main__":
    unittest.main()


class TruncatedCjTests(unittest.TestCase):
    """CJ whose last stop bit is lost because the caller's carrier stops on it (SmartLink, 2026-11-23)."""

    def received(self, tail_bits):
        src = v8._Fsk(v8.V21_L, 2500.0)
        src.bits = v8.build_message(v8.V8_CALL_V_SERIES, v8.V8_MOD_V34) * 3 + tail_bits
        n = int(len(src.bits) * 8000 / 300)                     # read() consumes src.bits
        x = np.concatenate([src.read(n), np.zeros(1600)])
        rx = v8._FskRx(v8.V21_L)
        rx.feed(x, keep=len(x) + 1)
        return rx.cj()

    def test_cj_with_its_final_stop_bit_cut_is_detected(self):
        self.assertTrue(self.received((v8._octet_bits(0) * 3)[:29]))

    def test_cm_alone_is_not_cj(self):
        self.assertFalse(self.received([]))

    def test_one_zero_octet_is_not_cj(self):
        self.assertFalse(self.received(v8._octet_bits(0) + [0] * 9))


class CjAfterCmTests(unittest.TestCase):
    """JM can arrive at any point of the CM cycle; the caller then ends CM and sends CJ. Every cut point must leave
    three zero octets that a plain asynchronous receiver frames (desk circuit 2026-12-03: JM landed inside CM's
    synchronisation word, its zeros ran into CJ and the answerer kept sending JM)."""

    @staticmethod
    def frames(bits):
        """Characters an asynchronous receiver frames from a bit stream that starts idle: (octet, stop bit good)."""
        out, i = [], 0
        while i < len(bits):
            if bits[i] == 1:
                i += 1
                continue
            if i + 10 > len(bits):
                break
            out.append((sum(bits[i + 1 + j] << j for j in range(8)), bits[i + 9] == 1))
            i += 10
        return out

    def test_every_cut_point_ends_in_three_framed_zero_octets(self):
        jm = [0xC1, 0x05, 0x10, 0x2A]
        for pos in range(len(v8.build_message(v8.V8_CALL_V_SERIES, v8.V8_MOD_V32))):
            with self.subTest(pos=pos):
                call = v8.V8Negotiator(True, modulations=v8.V8_MOD_V32)
                src = v8._Fsk(v8.V21_L, 2500.0)
                msg = v8.build_message(call.cf, call.mods, call.protocols)
                src.bits = msg * 3
                sent = [1] * 10 + msg                               # a whole CM, then this one up to the cut
                for _ in range(pos):
                    sent.append(src.bits.pop(0))
                    src.consumed += 1
                call._tx = src
                call._on_jm(jm)
                stream = sent + src.bits + [1]                      # the carrier's end reads as a mark
                self.assertEqual(self.frames(stream)[-3:], [(0, True)] * 3)
