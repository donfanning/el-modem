"""V8Chain: automatic selection between V.34, V.32bis and V.22bis, and the legacy fallback."""
import os
import struct
import unittest
import math
import threading
from unittest.mock import patch

import v8
from autochain import V8Chain
from v8 import V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34
from v8 import V8_PCM_ANALOG, V8_PCM_DIGITAL
from g711 import linear_to_ulaw, ulaw_to_linear


def loop(a, b, seconds, delay=40, until=None):
    to_a, to_b = [0] * delay, [0] * delay
    got_a, got_b = bytearray(), bytearray()
    for tick in range(int(seconds * 50)):
        sa, sb = a.tx_samples(160), b.tx_samples(160)
        to_a += sb
        to_b += sa
        pa, pb = to_a[:160], to_b[:160]
        del to_a[:160], to_b[:160]
        got_a += a.feed_pcm(struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in pa]))
        got_b += b.feed_pcm(struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in pb]))
        if until and until(a, b, tick):
            break
    return bytes(got_a), bytes(got_b)


def exchange(a, b, seconds, delay=40):
    state = {"sent": False}

    def until(a, b, tick):
        if not state["sent"] and a.is_settled() and b.is_settled():
            a.feed_bytes(b"caller says hi\r\n")
            b.feed_bytes(b"answerer says hi\r\n")
            state["sent"] = True
            state["at"] = tick
        return state["sent"] and tick > state["at"] + 400

    return loop(a, b, seconds, delay=delay, until=until)


@unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
class ChainTests(unittest.TestCase):
    def test_digital_answerer_handoff_primes_bounded_v8_receive_history(self):
        captured = {}

        class Engine:
            events = []

            def prime_info0a_preroll(self, pcm, *, rx_at):
                captured.update(pcm=bytes(pcm), rx_at=rx_at)
                return []

            def tx_samples(self, count):
                return [0] * count

            def feed_pcm(self, pcm):
                return b""

            def feed_bytes(self, data):
                pass

            def feed_g711(self, *args, **kwargs):
                return b""

            def feed_gap(self, *args, **kwargs):
                return b""

            def tx_g711(self, count, law):
                return bytes([0xff if law == "pcmu" else 0xd5]) * count

        chain = V8Chain(
            False, pcm_availability=V8_PCM_DIGITAL,
            v90_engine_factory=lambda **_kwargs: Engine())
        try:
            history = struct.pack("<160h", *range(160))
            chain._feed_pcm_negotiating(history)
            chain._t = 1600
            chain._choose("v90", v90_role="digital-answerer", v8_result={})
            self.assertEqual(captured["pcm"], history)
            self.assertEqual(captured["rx_at"], -1600)
            self.assertEqual(chain._v90_rx_preroll_samples, 0)
            self.assertEqual(sum(name == "phase2-info0a-preroll"
                                 for name, _ in chain.events), 0)
        finally:
            chain.close()

    # -- CM that drew no JM (V.8 status 4): the answerer's signal decides (dynamic adaptation step 3) --------
    @staticmethod
    def _rx(chain, signal):
        for i in range(0, len(signal), 160):
            chain.feed_pcm(struct.pack("<160h", *signal[i:i + 160]))

    @staticmethod
    def _ansam(seconds, start=0):
        n = range(start, start + int(seconds * 8000))
        return [int(3000 * (1 + 0.2 * math.sin(2 * math.pi * 15 * k / 8000)) * math.sin(2 * math.pi * 2100 * k / 8000))
                for k in n]

    def test_cm_without_jm_while_ansam_continues_keeps_v8_going(self):
        # Astound 2026-11-20 call2: ANSam for 40 s, our CM never reached it; the chain spent 24 s on legacy V.34/V.32.
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            ansam = self._ansam(12)
            for i in range(0, len(ansam), 160):                     # real ANSam until V.8 is sending CM
                chain.tx_samples(160)
                chain.feed_pcm(struct.pack("<160h", *ansam[i:i + 160]))
                if chain._v8._stage == "cm":
                    break
            self.assertEqual(chain._v8._stage, "cm")
            chain._v8.status = 4
            chain._step_v8()
            self.assertEqual((chain.kind, chain._v8.status, chain.cm_extensions), ("v8", 1, 1))
            self.assertFalse(chain._automode_listen)
            self.assertTrue(any(chain.tx_samples(160)), "CM must still be sent")
            self.assertTrue(any("CM continues" in e[1] for e in chain.events))
        finally:
            chain.close()

    def test_cm_without_jm_while_the_jm_carrier_is_present_keeps_v8_going(self):
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            jm = v8._Fsk(v8.V21_H, 3000)
            jm.bits = [(k * 7 // 3) % 2 for k in range(200)]
            self._rx(chain, [int(v) for v in jm.read(4000)])
            chain._v8.status, chain._v8._stage = 4, "cm"
            chain._step_v8()
            self.assertEqual((chain.kind, chain._v8.status), ("v8", 1))
        finally:
            chain.close()

    def test_a_jm_decoded_after_the_cm_window_still_gets_its_cj(self):
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            chain._v8.status, chain._v8._stage = 4, "cj_pending"
            chain._step_v8()
            self.assertEqual(chain._v8.status, 1)
        finally:
            chain.close()

    def test_cm_without_jm_after_the_answerer_left_v8_rules_out_v34_and_listens(self):
        for signal, expected in (("ac", ("v32", None)), ("usb1", ("v32", "aa"))):
            with self.subTest(signal=signal):
                chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
                try:
                    self._rx(chain, [0] * 1600)
                    chain._v8.status, chain._v8._stage = 4, "cm"
                    chain._t = 40 * 8000                 # however long the call has run: no clock decides this
                    chain._step_v8()
                    self.assertEqual(chain.kind, "v8")
                    self.assertTrue(chain._automode_listen)
                    self.assertFalse(any(chain.tx_samples(160)), "a V.32 bis Annex A calling modem listens silently")
                    self.assertTrue(any("V.34 ruled out" in e[1] for e in chain.events))
                    if signal == "ac":
                        x = [int(1000 * (math.cos(2 * math.pi * 600 * k / 8000) + math.cos(2 * math.pi * 3000 * k / 8000)))
                             for k in range(1920)]
                    else:
                        x = [int(3000 * math.cos(2 * math.pi * 2250 * k / 8000)) for k in range(4000)]
                    for i in range(0, len(x), 160):
                        chain.feed_pcm(struct.pack("<160h", *x[i:i + 160]))
                        if chain.kind != "v8":
                            break
                    self.assertEqual(chain.kind, expected[0])
                    if expected[1]:
                        self.assertEqual(chain.engine.state, expected[1])
                finally:
                    chain.close()

    def test_an_answer_tone_back_after_the_listen_resumes_cm(self):
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            self._rx(chain, [0] * 1600)
            chain._v8.status, chain._v8._stage = 4, "cm"
            chain._step_v8()
            self.assertTrue(chain._automode_listen)
            self._rx(chain, self._ansam(0.5))
            self.assertEqual((chain.kind, chain._v8.status), ("v8", 1))
        finally:
            chain.close()

    def test_answerer_side_status_4_takes_the_legacy_probe(self):
        chain = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            chain._v8.status = 4
            chain._step_v8()
            self.assertEqual(chain.kind, "v32")
            self.assertEqual(chain._legacy_probe_at, chain._t)
        finally:
            chain.close()

    def test_cm_continues_until_a_deaf_answerer_hears_it_then_v8_completes(self):
        # The answerer hears nothing from us for 14 s and holds its ANSam meanwhile (Astound held it 40 s). The old
        # chain went to legacy V.34 at CM + 8 s; now CM continues and V.8 completes once CM gets through.
        allow = V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22
        a, b = V8Chain(True, allow=allow), V8Chain(False, allow=allow, patience=60.0)
        try:
            to_a, to_b = [0] * 40, [0] * 40
            for tick in range(30 * 50):
                sa, sb = a.tx_samples(160), b.tx_samples(160)
                deaf = tick < 14 * 50
                if deaf and b._v8 is not None and b._v8._stage == "ansam":
                    b._v8._stage_t = b._v8.t
                to_a += sb
                to_b += [0] * 160 if deaf else sa
                pa, pb = to_a[:160], to_b[:160]
                del to_a[:160], to_b[:160]
                a.feed_pcm(struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in pa]))
                b.feed_pcm(struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in pb]))
                if a.kind != "v8" and b.kind != "v8":
                    break
            self.assertGreaterEqual(a.cm_extensions, 1)
            self.assertEqual((a.kind, b.kind), ("v34", "v34"))
            self.assertFalse(a._automode_listen)
        finally:
            a.close()
            b.close()

    def test_no_ansam_skips_legacy_v34_and_uses_v32_or_v22(self):
        for calling, expected in ((True, "v22"), (False, "v32")):
            with self.subTest(calling=calling):
                chain = V8Chain(calling, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
                try:
                    chain._v8.status = 3  # no ANSam / no CM
                    chain._t = 12 * 8000
                    chain._step_v8()
                    self.assertEqual(chain.kind, expected)
                    self.assertNotEqual(chain.kind, "v34")
                    if expected == "v32":
                        self.assertEqual(chain._legacy_probe_at, chain._t)
                finally:
                    chain.close()

    def test_opt_in_no_v8_info0c_tone_b_selects_v34_and_exchanges_payload(self):
        """A direct V.34 caller can reach the normal answer Phase 2 when enabled."""
        from v34_modem import V34Modem

        caller = V34Modem(data_rate=9600, min_data_rate=2400, with_v8=False)
        answer = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22,
                         v34_rate=9600, v34_min_rate=2400,
                         v34_no_v8_fallback=True)
        try:
            detector_lock_states = []
            engine_lock_states = []
            detector = answer._no_v8_v34_detector
            original_detector_feed = detector.feed

            def measured_detector_feed(samples):
                detector_lock_states.append(answer._lock._is_owned())
                return original_detector_feed(samples)

            detector.feed = measured_detector_feed
            from v34_answer_modem import V34AnswerModem

            original_engine_feed = V34AnswerModem.feed_pcm

            def measured_engine_feed(engine, pcm):
                if engine is answer.engine:
                    engine_lock_states.append(answer._lock._is_owned())
                return original_engine_feed(engine, pcm)

            with patch.object(V34AnswerModem, "feed_pcm", measured_engine_feed):
                caller_rx, answer_rx = exchange(caller, answer, 90)

            self.assertTrue(caller.is_settled())
            self.assertEqual(answer.kind, "v34")
            self.assertEqual(caller_rx, b"answerer says hi\r\n")
            self.assertEqual(answer_rx, b"caller says hi\r\n")
            self.assertTrue(detector_lock_states)
            self.assertFalse(any(detector_lock_states))
            self.assertTrue(engine_lock_states)
            self.assertFalse(any(engine_lock_states))
            report = answer._no_v8_v34_detector.report()
            self.assertGreater(report["crc_valid_info0c_candidates"], 0)
            self.assertIsNotNone(report["match"])
            self.assertLess(report["tone_ratio_shortfall"], 0.0)
            self.assertLessEqual(report["scan_overlap_samples"], 1300)
            self.assertGreater(report["feed_calls"], 0)
            self.assertGreaterEqual(report["feed_max_ms"], report["feed_p95_ms"])
        finally:
            close_caller = getattr(caller, "close", None)
            if close_caller is not None:
                close_caller()
            answer.close()

    def test_no_v8_v34_fallback_off_preserves_legacy_selection(self):
        """With the extension disabled, direct V.34 is not mistaken for a connection."""
        from v34_modem import V34Modem

        caller = V34Modem(data_rate=9600, min_data_rate=2400, with_v8=False)
        answer = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22,
                         v34_rate=9600, v34_min_rate=2400,
                         v34_no_v8_fallback=False)
        try:
            loop(caller, answer, 25)

            self.assertEqual(answer.kind, "v22")
            self.assertFalse(caller.is_settled())
            self.assertFalse(answer.is_settled())
            self.assertIsNone(answer._no_v8_v34_detector)
        finally:
            close_caller = getattr(caller, "close", None)
            if close_caller is not None:
                close_caller()
            answer.close()

    def test_invalid_no_v8_v34_environment_value_is_reported_and_stays_off(self):
        with patch.dict("os.environ", {"V8CHAIN_V34_NO_V8_FALLBACK": "true"}):
            chain = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            self.assertFalse(chain.v34_no_v8_fallback)
            self.assertIsNone(chain._no_v8_v34_detector)
            self.assertTrue(any("ignored invalid V8CHAIN_V34_NO_V8_FALLBACK" in message
                                for _, message in chain.events))
        finally:
            chain.close()

    def test_opt_in_no_v8_detector_rejects_v32_and_v22_callers(self):
        """Legacy callers must still win their normal startup paths."""
        import v22
        from v32_stream import V32Modem

        callers = (
            ("v32", lambda: V32Modem(fs=8000, my_rates=(9600,),
                                      use_v8=False, echo=False)),
            ("v22", lambda: v22.V22Modem(True, 2400, ans_tone_ms=0)),
        )
        for expected, make_caller in callers:
            with self.subTest(expected=expected):
                caller = make_caller()
                answer = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22,
                                 v34_rate=9600, v34_min_rate=2400,
                                 v34_no_v8_fallback=True)
                try:
                    caller_rx, answer_rx = exchange(caller, answer, 60)

                    self.assertEqual(answer.kind, expected)
                    self.assertEqual(caller_rx, b"answerer says hi\r\n")
                    self.assertEqual(answer_rx, b"caller says hi\r\n")
                    report = answer._no_v8_v34_detector.report()
                    self.assertIsNone(report["match"])
                    self.assertEqual(report["crc_valid_info0c_candidates"], 0)
                    self.assertEqual(report["tone_ratio_shortfall"], 0.8)
                    self.assertGreater(report["feed_calls"], 0)
                finally:
                    close_caller = getattr(caller, "close", None)
                    if close_caller is not None:
                        close_caller()
                    answer.close()

    def test_v90_answer_profile_does_not_select_v90_without_v8(self):
        from v90_dce_factory import install_v90_digital_answerer

        blocks = [{} for _ in range(6)]
        blocks[5] = {"hi_carrier": 1}
        options = {
            "allow": V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22,
            "v90_digital_answerer": {
                "info0d_fields": {"rate3429": 1, "v90_3429_upstream": 1},
                "info1d_fields": {"blocks": blocks},
                "tone_b_peak": 900, "probe_rms": 450,
                "phase3_rate_mask": 0xFFFF,
            },
        }
        install_v90_digital_answerer(options, tx_role="answer", law="pcmu")
        chain = V8Chain(False, **options)
        try:
            chain._v8.status = 3  # No ANSam/CM: there is no V.8 PCM agreement.
            chain._t = 12 * 8000
            chain._step_v8()
            self.assertEqual(chain.kind, "v32")
            self.assertFalse(chain.is_settled())
            self.assertTrue(any("probing legacy V.32 AC" in str(message)
                                for _, message in chain.events))
            self.assertFalse(any(kind == "v90" for kind, _ in chain.events))
        finally:
            chain.close()

    def test_plain_ans_with_v32_allowed_sends_aa_and_still_watches_for_usb1(self):
        # V.32 5.4.1: AA after >= 1 s of answer tone; an answerer that wants V.22bis answers with USB1 instead.
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            chain._v8.status = 0
            chain._v8.plain_ans = True
            chain._step_v8()
            self.assertEqual(chain.kind, "v32")
            self.assertEqual(chain.engine.state, "aa")
            self.assertTrue(chain._aa_probe)
            # USB1 inside the answer window (3 s, AA's round trip) is the answerer's offer from before it heard AA
            # (1771 replay, 2026-11-22); USB1 that outlasts it is the answerer choosing V.22bis.
            usb1 = [int(3000 * math.cos(2 * math.pi * 2250 * n / 8000)) for n in range(8000 * 5)]
            for i in range(0, len(usb1), 160):
                chain.feed_pcm(struct.pack("<160h", *usb1[i:i + 160]))
                if i == 8000 * 2:
                    self.assertEqual(chain.kind, "v32")
                if chain.kind == "v22":
                    break
            self.assertEqual(chain.kind, "v22")
            self.assertTrue(any("chose V.22bis" in e[1] for e in chain.events))
        finally:
            chain.close()

    def test_usb1_that_begins_after_an_aa_sent_into_silence_gets_its_own_tc(self):
        # A Patton dial-in pool (2026-11-27): plain ANS, our AA into the answerer's post-tone silence, USB1 only 3.5 s
        # later. That USB1 is the answerer's automode offer made without hearing AA: answer it with AA again, and go
        # V.22bis only if USB1 then outlasts Tc. (It was taken as V.22bis at once; the V.22 call never trained.)
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            chain._v8.status = 0
            chain._v8.plain_ans = True
            chain._step_v8()
            self.assertEqual((chain.kind, chain.engine.state), ("v32", "aa"))
            for i in range(0, int(8000 * 3.5), 160):
                chain.feed_pcm(struct.pack("<160h", *([0] * 160)))
            usb1 = [int(3000 * math.cos(2 * math.pi * 2250 * n / 8000)) for n in range(8000 * 8)]
            for i in range(0, len(usb1), 160):
                chain.feed_pcm(struct.pack("<160h", *usb1[i:i + 160]))
                if i == 8000 * 2:
                    self.assertEqual((chain.kind, chain.engine.state), ("v32", "aa"))
                if chain.kind == "v22":
                    break
            self.assertEqual(chain.kind, "v22")                   # USB1 outlasted Tc after the second AA
        finally:
            chain.close()

    def _usb1_after_cm(self, chain, seconds):
        chain._v8.status, chain._v8._stage = 1, "cm"
        n_total = int(seconds * 8000)
        usb1 = [int(3000 * math.cos(2 * math.pi * 2250 * n / 8000)) for n in range(n_total)]
        for i in range(0, n_total, 160):
            chain.feed_pcm(struct.pack("<160h", *usb1[i:i + 160]))
            if chain.kind == "v22":
                break

    def test_usb1_after_a_cm_that_drew_no_jm_offers_v32_aa_first(self):
        # 1771 (2026-11-21/22): weak-AM tone taken for ANSam, CM drew no JM, USB1 followed. The chain used to take
        # V.22bis (2400); the same Patton goes straight to V.32 (14400) on AA, so AA is offered first.
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            self._usb1_after_cm(chain, 0.5)
            self.assertEqual((chain.kind, chain.engine.state), ("v32", "aa"))
            self.assertTrue(any("offering V.32 AA first" in e[1] for e in chain.events))
            # USB1 inside the answer window (3 s) is the old offer, not a refusal.
            usb1 = [int(3000 * math.cos(2 * math.pi * 2250 * n / 8000)) for n in range(8000 * 2)]
            for i in range(0, len(usb1), 160):
                chain.feed_pcm(struct.pack("<160h", *usb1[i:i + 160]))
            self.assertEqual(chain.kind, "v32")
        finally:
            chain.close()

    def test_an_automode_answerer_with_a_short_answer_tone_gets_v32(self):
        # Stellar Darkness (12-26): 2.0 s of plain 2100 Hz, too short to be decided on, then USB1. V.32 bis A.2.2: its
        # AC follows when it hears our AA, or after 3 s of USB1.
        from v32_answer import V32Answerer

        class Automode:
            def __init__(self, hears_aa):
                self.t, self.hears_aa, self.v32, self.heard = 0, hears_aa, None, 0

            def tx_samples(self, count):
                n = [self.t + i for i in range(count)]
                self.t += count
                if self.v32 is not None:
                    return self.v32.tx_samples(count)
                if self.t > 8000 * 7 + 600:                         # Ta = 3 s
                    self.start()
                if n[0] < 8000 * 2 or 8000 * 4 <= n[0] < 8000 * 4 + 600:
                    return [0] * count
                if n[0] < 8000 * 4:                                 # reversed every 450 ms
                    return [3000 * math.sin(2 * math.pi * 2100 * i / 8000 + math.pi * (i // 3600 % 2)) for i in n]
                return [3000 * math.cos(2 * math.pi * 2250 * i / 8000) for i in n]

            def start(self):
                self.v32 = V32Answerer(fs=8000, my_rates=(9600,), use_v8=False)
                self.v32.state, self.v32._gap_left = "gap", 600     # 75 ms, then AC

            def feed_pcm(self, pcm):
                if self.v32 is not None:
                    return self.v32.feed_pcm(pcm)
                x = struct.unpack(f"<{len(pcm) // 2}h", pcm)
                tone = abs(sum(v * complex(math.cos(2 * math.pi * 1800 * i / 8000), math.sin(2 * math.pi * 1800 * i / 8000))
                               for i, v in enumerate(x))) / len(x) * 2
                self.heard = self.heard + 1 if tone > 300 else 0
                if self.hears_aa and self.heard >= 5:
                    self.start()
                return b""

            def __getattr__(self, name):
                return getattr(self.__dict__["v32"], name)

            def is_settled(self):
                return self.v32 is not None and self.v32.is_settled()

        for hears_aa in (True, False):
            with self.subTest(hears_aa=hears_aa):
                a, b = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,)), Automode(hears_aa)
                try:
                    ga, gb = exchange(a, b, 40)
                    self.assertEqual(a.kind, "v32", a.events)
                    self.assertTrue(any("without V.8: offering V.32 AA first" in e[1] for e in a.events), a.events)
                    self.assertEqual((ga, gb), (b"answerer says hi\r\n", b"caller says hi\r\n"))
                finally:
                    a.close()

    def test_usb1_that_outlasts_the_aa_window_settles_v22bis(self):
        # V.32 bis A.2.1.2: V.22bis only if USB1 is still there after Tc > 3100 ms, counted from USB1's own onset
        # (the first sample of the 0.5 s fed before the AA offer), and decided as soon as Tc has passed.
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            self._usb1_after_cm(chain, 0.5)
            self.assertEqual(chain.kind, "v32")
            usb1 = [int(3000 * math.cos(2 * math.pi * 2250 * n / 8000)) for n in range(8000 * 5)]
            settled_at = None
            for i in range(0, len(usb1), 160):
                chain.feed_pcm(struct.pack("<160h", *usb1[i:i + 160]))
                since_onset = 0.5 + (i + 160) / 8000
                if since_onset < 3.1:
                    self.assertEqual(chain.kind, "v32", "USB1 inside Tc is the answerer's earlier offer")
                if chain.kind == "v22":
                    settled_at = since_onset
                    break
            self.assertEqual(chain.kind, "v22")
            self.assertTrue(any("after our AA" in e[1] for e in chain.events))
            # One 200 ms detector block of granularity, not a fresh 0.4 s qualification after the window.
            self.assertLessEqual(settled_at, 3.1 + 0.2 + 0.02)
            # A.2.1.2: S1 goes out at once, without V.22 bis 6.3.1.1.1's 155 ms + 456 ms wait.
            self.assertEqual((chain.engine._state, chain.engine._tx_mode), ("hs1", "s1"))
        finally:
            chain.close()

    def test_an_answerer_that_goes_from_usb1_to_v22_is_followed(self):
        # TuxedoCat (12-30): 2.3 s into its USB1 it took our AA for a V.22 caller and sent scrambled ones for 45 s,
        # while we sent AA.
        import v22  # noqa: PLC0415

        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        answerer = v22.V22Modem(False, 2400, min_rate=1200, profile="v22bis")
        try:
            chain._v8.status, chain._v8._stage = 1, "cm"
            heard, back = [[0] * 160] * 10, [[0] * 160] * 10                   # 200 ms each way
            for blk in range(50 * 8):
                if blk == 115:
                    answerer._set_tx("scr1")
                    answerer._enter_v22()
                heard.append(answerer.tx_samples(160))
                back.append(chain.tx_samples(160))
                told = back.pop(0)
                if chain.kind == "v22":
                    answerer.feed_pcm(struct.pack("<160h", *told))
                # our AA comes back as echo
                chain.feed_pcm(struct.pack("<160h", *(a + b // 5 for a, b in zip(heard.pop(0), told))))
                if blk < 124:
                    self.assertNotEqual(chain.kind, "v22")
                if chain.kind == "v22" and chain.engine.connected:
                    break
            self.assertEqual(chain.kind, "v22")
            self.assertTrue(chain.engine.connected)
            self.assertLess(blk, 125 + 50)
        finally:
            chain.close()

    def _heights_pair(self, mute_before_s1):
        """Chain caller after a CM that drew no JM, against a V.22 bis answerer 200 ms away each way.

        Returns the answerer's own USB1 time (s) at which it answered our S1 (left its wait state), or None.
        With ``mute_before_s1`` the answerer hears nothing from us until S1, so it cannot warm up on CM or AA.
        """
        import v22  # noqa: PLC0415

        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        answerer = v22.V22Modem(False, 2400, min_rate=1200, profile="v22bis")
        try:
            chain._v8.status, chain._v8._stage = 1, "cm"
            to_answerer, to_caller = [[0] * 160] * 10, [[0] * 160] * 10       # 200 ms each way
            answered_at = None
            for blk in range(50 * 12):
                sent = chain.tx_samples(160)
                s1_started = any(e[0] == "V22_AUTOMODE_USB1_S1" for e in getattr(chain.engine, "events", ()))
                to_answerer.append(sent if s1_started or not mute_before_s1 else [0] * 160)
                to_caller.append(answerer.tx_samples(160))
                answerer.feed_pcm(struct.pack("<160h", *to_answerer.pop(0)))
                chain.feed_pcm(struct.pack("<160h", *to_caller.pop(0)))
                if answered_at is None and answerer._state != "wait":
                    answered_at = (blk + 1) / 50                # the answerer's USB1 began at its t = 0
                if chain.kind == "v22" and chain.engine.connected and answerer.connected:
                    break
            self.assertTrue(chain.engine.connected and answerer.connected)
            self.assertEqual((chain.engine.bit_rate, answerer.bit_rate), (2400, 2400))
            return answered_at
        finally:
            chain.close()

    def test_a_v22bis_answerer_that_drops_usb1_after_4_s_still_trains(self):
        # Heights BBS (12-19): ANS, then USB1 for 4.1 s, then it hung up. Our S1 would have left 4.3 s after USB1 began
        # (Tc counted from the detection, a second 0.4 s qualification, then 155 + 456 ms of V.22 bis 6.3.1.1.1).
        # With Tc from the onset and A.2.1.2's immediate S1 the answerer itself answers S1 inside 4.1 s and trains to
        # 2400, also when it heard nothing of us before S1 (a cold low-band receiver; Codex 1546).
        for mute in (False, True):
            with self.subTest(mute_before_s1=mute):
                answered_at = self._heights_pair(mute)
                self.assertIsNotNone(answered_at)
                self.assertLess(answered_at, 4.1, "the answerer must answer S1 before it gives up on USB1")

    def test_usb1_settles_a_cm_that_drew_no_jm_when_aa_first_is_off(self):
        # EL_MODEM_USB1_AA=0: the previous behaviour (USB1 while CM is outstanding = V.22bis).
        with patch.dict(os.environ, {"EL_MODEM_USB1_AA": "0"}):
            chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            self._usb1_after_cm(chain, 0.5)
            self.assertEqual(chain.kind, "v22")
            self.assertTrue(any("CM drew no JM" in e[1] for e in chain.events))
        finally:
            chain.close()

        # Without V.32 allowed there is nothing to offer: V.22bis at once.
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V22)
        try:
            self._usb1_after_cm(chain, 0.5)
            self.assertEqual(chain.kind, "v22")
        finally:
            chain.close()

    def test_plain_ans_uses_v22_after_ac_wait_and_gates_answer_tone(self):
        # V8CHAIN_PLAIN_ANS_AA=0: the previous behaviour (wait for AC, then V.22 with the tone gated).
        with patch.dict(os.environ, {"V8CHAIN_PLAIN_ANS_AA": "0"}):
            chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        try:
            chain._v8.status = 0
            chain._v8.plain_ans = True
            chain._t = int((chain.patience + .1) * 8000)
            chain._step_v8()
            self.assertEqual(chain.kind, "v22")
            self.assertIsNotNone(chain._tone_gate)
        finally:
            chain.close()

    def test_real_plain_ans_after_pcmu_still_selects_legacy_v22(self):
        import numpy as np

        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V22)
        try:
            for tick in range(400):
                n = tick * 160 + np.arange(160)
                reversal = (n // int(0.450 * v8.FS)) % 2
                frame = 2500.0 * np.sin(2 * math.pi * 2100.0 * n / v8.FS + math.pi * reversal)
                pcm = [ulaw_to_linear(linear_to_ulaw(int(round(float(sample))))) for sample in frame]
                chain.feed_pcm(struct.pack("<160h", *pcm))
                if chain.kind != "v8":
                    break

            self.assertEqual(chain.kind, "v22")
            self.assertIsNotNone(chain.engine)
            self.assertTrue(any("plain ANS (no V.8 partner)" in message
                                for _, message in chain.events))
        finally:
            chain.close()

    def test_v8_pcm_role_requires_engine_before_it_can_be_advertised(self):
        with self.assertRaisesRegex(ValueError, "requires a V.90 engine factory"):
            V8Chain(False, pcm_availability=V8_PCM_DIGITAL)

    def test_v90_digital_answerer_marks_digital_network_access(self):
        for pcm, expected in ((V8_PCM_DIGITAL, v8.V8_PSTN_ACCESS_DIGITAL_NETWORK),
                              (0, 0)):
            with self.subTest(pcm=pcm):
                chain = V8Chain(False, allow=V8_MOD_V34, pcm_availability=pcm,
                                v90_engine_factory=(lambda **_kwargs: object())
                                if pcm else None)
                try:
                    self.assertEqual(chain._v8.pstn_access_bits, expected)
                finally:
                    chain.close()

    def test_v90_factory_must_supply_exact_raw_media_interfaces(self):
        chain = V8Chain(False, allow=V8_MOD_V34,
                        pcm_availability=V8_PCM_DIGITAL,
                        v90_engine_factory=lambda **_kwargs: object())
        chain._v8.status = 2
        chain._v8.result = {
            "modulations": V8_MOD_V34,
            "protocols": 0,
            "pcm_negotiated": True,
            "pcm_negotiated_bits": V8_PCM_DIGITAL,
        }
        try:
            with self.assertRaisesRegex(TypeError, "incomplete engine"):
                chain._step_v8()
        finally:
            chain.close()

    def test_v8_pcm_negotiation_selects_role_specific_engine(self):
        class Engine:
            events = []

            def tx_samples(self, count):
                return [0] * count

            def feed_pcm(self, _pcm):
                return b""

            def feed_bytes(self, _data):
                pass

            def tx_g711(self, count, codec):
                return bytes([0xff if codec == "pcmu" else 0xd5]) * count

            def feed_g711(self, payload, _codec, _context):
                return bytes(payload)

            def feed_gap(self, _samples, _codec, _context):
                return b""

        for calling, local_pcm, negotiated_pcm, expected_role in (
                (False, V8_PCM_DIGITAL, V8_PCM_DIGITAL, "digital-answerer"),
                (True, V8_PCM_ANALOG, V8_PCM_ANALOG, "analogue-caller"),
                # V.90 sets the PCM role whichever side dialled.
                (True, V8_PCM_DIGITAL, V8_PCM_DIGITAL, "digital-answerer"),
                (False, V8_PCM_ANALOG, V8_PCM_ANALOG, "analogue-caller")):
            with self.subTest(calling=calling, role=expected_role):
                selected = []

                def factory(*, role, negotiation, media_at, media_origin):
                    selected.append((role, negotiation["pcm_negotiated_bits"],
                                     media_at, media_origin))
                    return Engine()

                chain = V8Chain(calling, allow=V8_MOD_V34,
                                pcm_availability=local_pcm,
                                v90_engine_factory=factory)
                chain._v8.status = 2
                chain._v8.result = {
                    "modulations": V8_MOD_V34,
                    "protocols": 0,
                    "pcm_negotiated": True,
                    "pcm_negotiated_bits": negotiated_pcm,
                }
                chain._step_v8()
                self.assertEqual(chain.kind, "v90")
                self.assertEqual(selected[0][:3], (expected_role, negotiated_pcm, 0))
                self.assertGreater(selected[0][3], 0.0)
                self.assertEqual(chain.tx_g711(3, "pcmu"), bytes([0xff]) * 3)
                self.assertEqual(chain.feed_g711(b"raw", "pcmu", {}), b"raw")
                chain.close()

    def test_v90_handoff_uses_rtp_transmit_media_cursor(self):
        class Engine:
            events = []
            def tx_samples(self, count): return [0] * count
            def feed_pcm(self, _pcm): return b""
            def feed_bytes(self, _data): pass
            def tx_g711(self, count, codec): return bytes([0xff]) * count
            def feed_g711(self, payload, _codec, _context): return bytes(payload)
            def feed_gap(self, _samples, _codec, _context): return b""

        selected = []
        chain = V8Chain(False, allow=V8_MOD_V34,
                        pcm_availability=V8_PCM_DIGITAL,
                        v90_engine_factory=lambda **kwargs: (selected.append(kwargs) or Engine()))
        try:
            chain.set_tx_media_deadline(50.0)
            chain.tx_samples(160)
            chain._v8.status = 2
            chain._v8.result = {
                "modulations": V8_MOD_V34,
                "protocols": 0,
                "pcm_negotiated_bits": V8_PCM_DIGITAL,
            }
            chain._step_v8()
            self.assertEqual(selected[0]["media_at"], 160)
            self.assertAlmostEqual(selected[0]["media_origin"], 50.02)
        finally:
            chain.close()

    def test_v90_enabled_answerer_uses_v34_when_pcm_role_is_not_negotiated(self):
        """An opt-in digital-answerer profile must preserve the V.34 fallback."""
        factory_calls = []

        def v90_factory(**kwargs):
            factory_calls.append(kwargs)
            raise AssertionError("V.90 engine must not start without a negotiated PCM role")

        caller = V8Chain(True, allow=V8_MOD_V34, v34_rate=9600)
        chain = V8Chain(False, allow=V8_MOD_V34,
                        v34_rate=9600,
                        pcm_availability=V8_PCM_DIGITAL,
                        v90_engine_factory=v90_factory)
        try:
            caller_rx, answerer_rx = exchange(caller, chain, 90)

            self.assertEqual(caller.kind, "v34")
            self.assertEqual(chain.kind, "v34")
            self.assertIsNotNone(chain.engine)
            self.assertEqual(factory_calls, [])
            self.assertEqual(caller_rx, b"answerer says hi\r\n")
            self.assertEqual(answerer_rx, b"caller says hi\r\n")
        finally:
            caller.close()
            chain.close()

    def test_unavailable_negotiated_pcm_role_does_not_fall_back_to_v34(self):
        """Never reinterpret a peer's already-negotiated digital PCM as voiceband."""
        chain = V8Chain(False, allow=V8_MOD_V34)
        try:
            chain._v8.status = 2
            chain._v8.result = {
                "modulations": V8_MOD_V34,
                "protocols": 0,
                "pcm_negotiated": True,
                "pcm_negotiated_bits": V8_PCM_DIGITAL,
            }

            chain._step_v8()

            self.assertEqual(chain.kind, "v90-unavailable")
            self.assertTrue(chain._failed)
            self.assertIsNone(chain.engine)
        finally:
            chain.close()

    def test_v8_selects_v21_and_exchanges_exact_payload_in_both_roles(self):
        for calling in (True, False):
            with self.subTest(calling=calling):
                caller = V8Chain(calling, allow=V8_MOD_V21)
                answer = V8Chain(not calling, allow=V8_MOD_V21)
                ga, gb = exchange(caller, answer, 20)
                self.assertEqual((caller.kind, answer.kind), ("v21", "v21"))
                self.assertEqual((caller.bit_rate, answer.bit_rate), (300, 300))
                self.assertEqual(gb, b"caller says hi\r\n")
                self.assertEqual(ga, b"answerer says hi\r\n")
                self.assertFalse(caller.supports_v42)
                self.assertFalse(answer.supports_v42)

    def test_selected_v34_receive_does_not_block_transmit_but_close_waits(self):
        entered, release, transmitted, closed = (threading.Event() for _ in range(4))
        class Engine:
            events=[]
            def feed_pcm(self,pcm):
                entered.set()
                if not release.wait(3):raise TimeoutError('test receive release')
                return b'received'
            def tx_samples(self,count):
                transmitted.set()
                return [7]*count
            def close(self):closed.set()
        chain=V8Chain(True)
        chain.engine,chain.kind=Engine(),'v34'
        got=[]
        rx=threading.Thread(target=lambda:got.append(chain.feed_pcm(b'pcm')))
        tx=threading.Thread(target=lambda:got.append(chain.tx_samples(2)))
        shutdown=threading.Thread(target=chain.close)
        rx.start()
        try:
            self.assertTrue(entered.wait(1))
            tx.start()
            self.assertTrue(transmitted.wait(1),'RX held the transmit dispatch lock')
            shutdown.start()
            self.assertFalse(closed.wait(.05),'shutdown raced active receive')
        finally:
            release.set()
            for thread in (rx,tx,shutdown):
                if thread.ident is not None:thread.join(3)
        self.assertTrue(closed.is_set())
        self.assertIn(b'received',got)
        self.assertIn([7,7],got)

    def test_explicit_v34_call_ceiling_wins_over_process_default_in_both_roles(self):
        for calling in (True, False):
            with self.subTest(calling=calling), patch.dict('os.environ', {'V34_RATE':'33600'}):
                chain=V8Chain(calling,v34_rate=24000)
                chain._choose('v34')
                core=chain.engine.caller if calling else chain.engine.answerer
                self.assertEqual(core.data_rate,24000)
                if hasattr(chain.engine,'_v8') and chain.engine._v8 is not None:
                    chain.engine._v8.close()

    def test_tx_trace_attributes_lock_wait_without_changing_pcm(self):
        class Engine:
            events=[]
            def tx_samples(self,count):return list(range(count))
        with patch.dict('os.environ',{'EL_MODEM_TIMING_TRACE':'1'}):
            chain=V8Chain(True)
        chain.engine=Engine()
        held=threading.Event()
        release=threading.Event()
        def hold():
            with chain._lock:
                held.set()
                release.wait(1)
        worker=threading.Thread(target=hold)
        worker.start()
        self.assertTrue(held.wait(1))
        timer=threading.Timer(.03,release.set)
        timer.start()
        try:
            self.assertEqual(chain.tx_samples(160),list(range(160)))
        finally:
            release.set();worker.join(1);timer.join(1)
        timing=chain._tx_timing
        self.assertGreater(timing['lock_wait_seconds'],.015)
        self.assertLess(timing['lock_wait_cpu_seconds'],timing['lock_wait_seconds'])
        self.assertLess(timing['engine_seconds'],timing['lock_wait_seconds'])

    def test_legacy_usb1_selects_before_remote_timeout(self):
        import v22
        a = V8Chain(True, v22_rate=2400)
        b = v22.V22Modem(False, 2400, ans_tone_ms=0)
        ga, gb = exchange(a, b, 25)
        texts = [str(event[1]) for event in a.events]
        offered = next(i for i, text in enumerate(texts) if "offering V.32 AA first" in text)
        self.assertTrue(any("USB1 detected after our AA" in text for text in texts[offered:]), texts)
        self.assertEqual(a.kind, "v22")
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")

    def test_usb1_rejects_other_startup_tones_and_short_bursts(self):
        for frequency in (2100, 2225, 2400, 1800):
            with self.subTest(frequency=frequency):
                a = V8Chain(True)
                for tick in range(50):
                    a.tx_samples(160)
                    x = [int(2000 * math.sin(2 * math.pi * frequency * (tick * 160 + n) / 8000))
                         for n in range(160)]
                    a.feed_pcm(struct.pack("<160h", *x))
                texts = [str(e) for e in a.events]
                self.assertFalse(any("USB1" in t for t in texts), texts)
                if frequency == 2225:
                    # A pure 2225 Hz tone is a Bell answerer, not USB1: V.22 starts on its own detector.
                    self.assertEqual(a.kind, "v22")
                    self.assertTrue(any("Bell answer tone" in t for t in texts), texts)
                else:
                    self.assertEqual(a.kind, "v8")
        a = V8Chain(True)
        for tick in range(30):
            a.tx_samples(160)
            x = [int(2000 * math.sin(2 * math.pi * 2250 * (tick * 160 + n) / 8000))
                 if tick < 10 else 0 for n in range(160)]
            a.feed_pcm(struct.pack("<160h", *x))
        self.assertEqual(a.kind, "v8")

    def test_usb1_respects_mask_and_established_v8_offer(self):
        for allow, status in ((V8_MOD_V34, 0), (V8_MOD_V22 | V8_MOD_V34, 1)):
            a = V8Chain(True, allow=allow)
            a._v8.status = status
            for tick in range(30):
                a.tx_samples(160)
                x = [int(2000 * math.sin(2 * math.pi * 2250 * (tick * 160 + n) / 8000))
                     for n in range(160)]
                a.feed_pcm(struct.pack("<160h", *x))
            self.assertEqual(a.kind, "v8")

    def test_legacy_v32_both_roles_exchange(self):
        from v32_stream import V32Modem
        from v32_answer import V32Answerer
        for calling in (True, False):
            with self.subTest(calling=calling):
                chain = V8Chain(calling, allow=V8_MOD_V32 | V8_MOD_V22,
                                v32_rates=(9600,))
                peer = (V32Answerer if calling else V32Modem)(
                    fs=8000, my_rates=(9600,), use_v8=False)
                a, b = (chain, peer) if calling else (peer, chain)
                ga, gb = exchange(a, b, 45)
                self.assertEqual(chain.kind, "v32")
                self.assertEqual(gb, b"caller says hi\r\n")
                self.assertEqual(ga, b"answerer says hi\r\n")
                self.assertTrue(any("legacy V.32" in e[1] or "sending V.32 AA" in e[1] for e in chain.events))

    def test_legacy_v32_14400_with_half_second_round_trip(self):
        from v32_stream import V32Modem
        from v32_answer import V32Answerer
        for calling in (True, False):
            with self.subTest(calling=calling):
                chain = V8Chain(calling, allow=V8_MOD_V32 | V8_MOD_V22,
                                v32_rates=(14400,))
                peer = (V32Answerer if calling else V32Modem)(
                    fs=8000, my_rates=(14400,), use_v8=False)
                a, b = (chain, peer) if calling else (peer, chain)
                ga, gb = exchange(a, b, 45, delay=2000)
                self.assertEqual(chain.kind, "v32")
                self.assertEqual((a.bit_rate, b.bit_rate), (14400, 14400))
                self.assertEqual(gb, b"caller says hi\r\n")
                self.assertEqual(ga, b"answerer says hi\r\n")

    def test_ac_detector_chunking_and_rejections(self):
        from autochain import _LegacyAC
        for chunk in (64, 160, 320):
            detector = _LegacyAC()
            detected = False
            for start in range(0, 1280, chunk):
                samples = [1000 * (math.cos(2*math.pi*600*n/8000) +
                                   math.cos(2*math.pi*3000*n/8000))
                           for n in range(start, min(start+chunk, 1280))]
                detected |= detector.feed(samples)
            self.assertTrue(detected)
        for frequencies in ((600,), (3000,), (2100,), (2250,), (600, 2400)):
            detector = _LegacyAC()
            samples = [sum(1000*math.cos(2*math.pi*f*n/8000) for f in frequencies)
                       for n in range(1600)]
            self.assertFalse(detector.feed(samples))
        detector = _LegacyAC()
        self.assertFalse(detector.feed([1000*(math.cos(2*math.pi*600*n/8000) +
                                             math.cos(2*math.pi*3000*n/8000))
                                        for n in range(640)]))
        self.assertFalse(detector.feed([0]*1280))

    def test_ac_respects_mask_and_established_offer(self):
        for allow, status in ((V8_MOD_V22, 0), (V8_MOD_V32 | V8_MOD_V22, 1)):
            a = V8Chain(True, allow=allow)
            a._v8.status = status
            for tick in range(12):
                a.tx_samples(160)
                x = [int(1000*(math.cos(2*math.pi*600*n/8000) +
                               math.cos(2*math.pi*3000*n/8000)))
                     for n in range(tick*160, (tick+1)*160)]
                a.feed_pcm(struct.pack("<160h", *x))
            self.assertEqual(a.kind, "v8")

    def test_ac_resolves_unanswered_cm(self):
        a = V8Chain(True, v32_rates=(9600,))
        a._v8.status, a._v8._stage = 1, "cm"
        for tick in range(12):
            a.tx_samples(160)
            x = [int(1000*(math.cos(2*math.pi*600*n/8000) +
                           math.cos(2*math.pi*3000*n/8000)))
                 for n in range(tick*160, (tick+1)*160)]
            a.feed_pcm(struct.pack("<160h", *x))
        self.assertEqual(a.kind, "v32")

    def test_v32_only_probe_does_not_select_disallowed_v22(self):
        a = V8Chain(False, allow=V8_MOD_V32, patience=.1)
        for _ in range(130):
            a.tx_samples(160)
            a.feed_pcm(bytes(320))
        self.assertEqual(a.kind, "v32")

    def test_probe_preserves_queued_payload_on_v22_fallback(self):
        a = V8Chain(False, allow=V8_MOD_V32 | V8_MOD_V22, patience=.1)
        a.feed_bytes(b"queued before selection")
        for _ in range(120):
            a.tx_samples(160)
            a.feed_pcm(bytes(320))
        self.assertEqual(a.kind, "v22")
        self.assertGreater(a.pending_bits(), 0)
        self.assertEqual(a._queued, b"")
        self.assertTrue(any("probe unanswered" in e[1] for e in a.events))

    def test_v22_when_only_v22_is_common(self):
        a = V8Chain(True, allow=V8_MOD_V22, v22_rate=2400)
        b = V8Chain(False, allow=V8_MOD_V22, v22_rate=2400)
        ga, gb = exchange(a, b, 40)
        self.assertEqual((a.kind, b.kind), ("v22", "v22"))
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")

    def test_v32_beats_v22(self):
        from v8 import V8_PROTOCOL_LAPM_V42
        a = V8Chain(True, allow=V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,),
                    protocols=V8_PROTOCOL_LAPM_V42)
        b = V8Chain(False, allow=V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,),
                    protocols=V8_PROTOCOL_LAPM_V42)
        ga, gb = exchange(a, b, 60)
        self.assertEqual((a.kind, b.kind), ("v32", "v32"))
        self.assertEqual((a.negotiated_protocols, b.negotiated_protocols),
                         (V8_PROTOCOL_LAPM_V42, V8_PROTOCOL_LAPM_V42))
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")

    def test_v34_chosen_when_both_offer_it(self):
        a = V8Chain(True, v34_rate=9600)
        b = V8Chain(False, v34_rate=9600)
        ga, gb = exchange(a, b, 90)
        self.assertEqual((a.kind, b.kind), ("v34", "v34"))
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")

    def test_caller_offering_more_is_limited_by_answerer(self):
        a = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,))
        b = V8Chain(False, allow=V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,))
        exchange(a, b, 60)
        self.assertEqual((a.kind, b.kind), ("v32", "v32"))

    def test_legacy_v22_answerer_gets_fallback(self):
        import v22
        a = V8Chain(True, v22_rate=2400, patience=3.0)
        b = v22.V22Modem(False, 2400, ans_tone_ms=0)
        ga, gb = exchange(a, b, 30)
        self.assertEqual(a.kind, "v22")
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")

    def test_plain_ans_starts_v22_before_the_v8_timeout(self):
        import v22
        # The V.22bis-only automode (line_from_ms for V22B): plain ANS must beat the 6 s patience.
        a = V8Chain(True, v22_rate=2400, allow=V8_MOD_V22)
        b = v22.V22Modem(False, 2400, ans_tone_ms=3000)           # V.25 answer tone for 3 s, then V.22bis
        ga, gb = exchange(a, b, 40)
        chosen = [t for t, text in a.events if text == "line mode: v22"]
        self.assertTrue(chosen and chosen[0] < 4.0, a.events)     # not the 12 s V.8 timeout
        self.assertEqual(a.kind, "v22")
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")

    def test_silence_to_plain_ans_onset_is_not_ansam(self):
        # The onset window of a plain 2100 Hz tone looks AM-deep; it must not latch ANSam.
        n = v8.V8Negotiator(True, modulations=V8_MOD_V22)
        pcm = [0] * 4000 + [int(3000 * math.sin(2 * math.pi * 2100 * i / 8000)) for i in range(8000 * 6)]
        for i in range(0, len(pcm), 160):
            n.rx(pcm[i:i + 160])
        self.assertTrue(n.plain_ans)
        self.assertNotEqual(n.status, 1)                          # 1 = ANSam accepted

    def test_legacy_v22_caller_gets_fallback(self):
        import v22
        a = v22.V22Modem(True, 2400)
        b = V8Chain(False, v22_rate=2400, patience=3.0)
        ga, gb = exchange(a, b, 30)
        self.assertEqual(b.kind, "v22")
        self.assertEqual(gb, b"caller says hi\r\n")
        self.assertEqual(ga, b"answerer says hi\r\n")



@unittest.skipUnless(v8.available(), "numpy not installed: V.8 tones cannot be generated")
class LostCjTests(unittest.TestCase):
    """The answerer hears nothing of our CJ and goes on with JM (Neo-Vintage, 2026-12-27: 45 s of it, then NO CARRIER)."""

    def call(self, allow, delay, lost, seconds):
        """A call whose first ``lost`` CJs do not arrive, to an answerer that waits for CJ however long that takes."""
        a, b = V8Chain(True, allow=allow), V8Chain(False, allow=allow)
        to_a, to_b = [0.0] * delay, [0.0] * delay
        cjs, was = 0, None
        for _ in range(int(seconds * 50)):
            if b._v8 is not None:
                b._v8._cm_absent = 10 ** 9
            sa, sb = list(a.tx_samples(160)), list(b.tx_samples(160))
            stage = a._v8._stage if a._v8 is not None else "gone"
            if stage == "cj_pending" and was != stage:
                cjs += 1
            to_b += [0.0] * 160 if stage != "cm" and 0 < cjs <= lost else sa
            to_a += sb
            was = stage
            pa, pb = to_a[:160], to_b[:160]
            del to_a[:160], to_b[:160]
            a.feed_pcm(struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in pa]))
            b.feed_pcm(struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in pb]))
            if a.is_settled() and b.is_settled():
                break
        return a, b, sum("our CJ was lost" in str(text) for _, text in a.events)

    def test_a_lost_cj_is_sent_again(self):
        for allow, kind in ((V8_MOD_V34 | V8_MOD_V22, "v34"), (V8_MOD_V32 | V8_MOD_V22, "v32")):
            for delay in (40, 2400):
                with self.subTest(kind=kind, delay=delay):
                    a, b, again = self.call(allow, delay, 1, 60)
                    self.assertEqual((a.kind, b.kind, again), (kind, kind, 1), a.events)
                    self.assertTrue(a.is_settled() and b.is_settled(), (a.events, b.events))

    def test_a_cj_that_arrives_is_not_repeated(self):
        for allow in (V8_MOD_V34 | V8_MOD_V22, V8_MOD_V32 | V8_MOD_V22, V8_MOD_V22):
            for delay in (40, 2400, 6000):
                with self.subTest(allow=allow, delay=delay):
                    a, _, again = self.call(allow, delay, 0, 15)
                    self.assertEqual(again, 0, a.events)

    def test_cj_is_sent_for_as_long_as_jm_goes_on(self):
        a, b, again = self.call(V8_MOD_V34, 40, 5, 60)
        self.assertEqual((a.kind, b.kind, again), ("v34", "v34", 5), a.events)
        self.assertEqual(len(a.measurements.report()["responses_ms"]["v8 cm->jm"]), 1)       # one JM was timed
        self.assertTrue(a.is_settled() and b.is_settled(), (a.events, b.events))

    def test_what_the_dte_sent_goes_out_after_the_second_cj(self):
        a, n = V8Chain(True, allow=V8_MOD_V34), v8.V8Negotiator(False, modulations=V8_MOD_V34)
        a.feed_bytes(b"one ")
        kinds = [a.kind]
        for _ in range(500):
            sent = a.tx_samples(160)
            n._cm_absent = 10 ** 9
            n.rx(sent if a.kind == "v8" and a._v8._stage == "cm" else [0] * 160)         # its CJ does not arrive
            a.feed_pcm(struct.pack("<160h", *[int(s) for s in n.tx(160)]))
            if a.kind != kinds[-1]:
                kinds.append(a.kind)
                if a.kind == "v34":
                    a.feed_bytes(b"two ")
                else:
                    break
        self.assertEqual(kinds, ["v8", "v34", "v8"])
        self.assertEqual((a.kind, bytes(a._queued)), ("v8", b"one two "), a.events)

    def test_one_long_block_is_heard_from_where_it_counts(self):
        n = v8.V8Negotiator(True, modulations=V8_MOD_V34)
        n.result = {"jm_octets": [193, 69, 16, 16]}
        n.listen_for_jm(7200)
        self.assertIsNone(n.jm_goes_on([0] * 8000))
        answerer = v8.V8Negotiator(False, modulations=V8_MOD_V34)
        answerer._on_cm([193, 69, 16, 16])
        n.result = dict(answerer.result, jm_octets=[193, 69, 16, 16])
        n.listen_for_jm(7200)
        self.assertTrue(n.jm_goes_on(list(answerer.tx(20000))))


class LateAnswerToneTests(unittest.TestCase):
    def test_patience_does_not_cut_off_an_answer_tone_already_under_way(self):
        # A Patton 3120 dial-in began ANSam ~5.2 s after the SIP answer (the DCE saw it later still); the
        # 6 s patience used to expire mid-tone and fall back to V.22bis without V.8 (2026-11-21).
        from pathlib import Path
        import numpy as np
        fixture = Path(__file__).parent / "fixtures" / "net2600_late_ansam.rx.raw"
        # 0.6 s lead: the tone is under way when 6 s passes (a reversal at 6.09 s once fooled a coherent check);
        # 1.0 s lead: the tone starts after 6 s, so patience must count from the far end's first sound (~2.0 s).
        for lead in (4800, 8000):
            x = np.concatenate([np.zeros(lead, dtype="<i2"), np.fromfile(fixture, dtype="<i2")])
            chain = V8Chain(True)
            for i in range(0, len(x) - 160, 160):
                chain.tx_samples(160)
                chain.feed_pcm(x[i:i + 160].astype("<i2").tobytes())
            self.assertFalse(any("no V.8 partner" in str(e) for e in chain.events), (lead, chain.events))
            self.assertIsNotNone(chain._v8, lead)
            self.assertEqual(chain._v8.status, 1, lead)          # ANSam heard, CM going out

    @staticmethod
    def _ansam(seconds, amplitude=3000.0):
        import numpy as np
        t = np.arange(int(seconds * 8000)) / 8000.0
        phase = np.pi * (np.floor(t / 0.45) % 2)                       # V.25 ANSam: reversal every 450 ms
        return amplitude * (1 + 0.2 * np.sin(2 * np.pi * 15 * t)) * np.sin(2 * np.pi * 2100 * t + phase)

    def _run(self, x):
        import numpy as np
        chain = V8Chain(True)
        x = np.asarray(x, dtype=float).clip(-32768, 32767).astype("<i2")
        for i in range(0, len(x) - 160, 160):
            chain.tx_samples(160)
            chain.feed_pcm(x[i:i + 160].tobytes())
        return chain

    def test_silence_before_a_late_ansam_does_not_spend_the_patience(self):
        # Review #992: 8 s of quiet, then clean ANSam, used to fall back at 6.02 s.
        import numpy as np
        chain = self._run(np.concatenate([np.zeros(8 * 8000), self._ansam(3.0)]))
        self.assertFalse(any("no V.8 partner" in str(e) for e in chain.events), chain.events)
        self.assertEqual(chain._v8.status, 1)                              # ANSam heard, CM going out

    def test_a_click_does_not_start_the_patience_clock(self):
        # ... and a single 20 ms pulse at 1 s only moved that fallback to 7.04 s, still before the ANSam.
        import numpy as np
        x = np.zeros(8 * 8000)
        x[8000:8160] = 800 * np.sin(2 * np.pi * 1000 * np.arange(160) / 8000)
        chain = self._run(np.concatenate([x, self._ansam(3.0)]))
        self.assertFalse(any("no V.8 partner" in str(e) for e in chain.events), chain.events)
        self.assertEqual(chain._v8.status, 1)

    def test_a_silent_line_still_gives_up_within_the_no_signal_bound(self):
        import numpy as np
        from autochain import ANSWER_TONE_GRACE_S
        chain = V8Chain(True)
        bound = chain.patience + ANSWER_TONE_GRACE_S
        chain = self._run(np.zeros(int((bound + 1.0) * 8000)))
        self.assertTrue(any("no V.8 partner" in str(e) for e in chain.events), chain.events)


class V34AnswerHandoffHistoryTests(unittest.TestCase):
    def test_an_info0c_sent_before_v8_completed_reaches_the_v34_answer_core(self):
        # 2026-11-22: a SmartLink caller began INFO0c before our V.8 reported completion; the V.34 core never saw
        # it, took the caller's Tone B for a lost INFO0c, repeated INFO0a, and the two modems looped in Phase 2.
        import struct
        import numpy as np
        import v34_info as vi
        chain = V8Chain(False)
        try:
            bits = vi.build_info0(rate2743=1, rate2800=1, rate3429=1, lo3000=1, hi3000=1, lo3200=1, hi3200=1,
                                  allow3429=1)
            info = vi.InfoModulator("call", amplitude=3000.0, guard=True).modulate(bits, tail_bits=0)
            pcm = np.concatenate([np.zeros(800), info, np.zeros(400)])
            chain._feed_pcm_negotiating(struct.pack(f"<{len(pcm)}h", *np.clip(pcm, -32767, 32767).astype(int)))
            chain._choose("v34")
            core = chain.engine.answerer
            self.assertIsNotNone(core.info0c)
            self.assertLess(core._info0c_at, 0)                       # before the core's receive origin
            self.assertEqual(core.rx_t, 0)                            # round-trip timing untouched
            self.assertEqual(core._info0a_ack(), 0)                   # the first INFO0a is unacknowledged (11.2.1.2.1)
            core._info0a_sent = 1
            self.assertEqual(core._info0a_ack(), 1)                   # INFO0a answering INFO0c acknowledges it
        finally:
            if chain.engine is not None and hasattr(chain.engine, "close"):
                chain.engine.close()



class AnswerSideLowSpeedTests(unittest.TestCase):
    def test_automode_answerer_takes_a_bell103_caller_at_300(self):
        """A Bell 103 caller (no V.8) that answers our V.22 offer with its 1270-Hz mark is answered at 300 bit/s."""
        from bell103_engine import Bell103Engine

        chain = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22 | V8_MOD_V21)
        caller = Bell103Engine(True)
        to_chain, to_caller = bytearray(), bytearray()
        sent = False
        caller_on = None
        for block in range(0, 20 * 8000, 160):
            answer_pcm = struct.pack("<160h", *chain.tx_samples(160))
            # Like SmartLink: the Bell 103 caller takes the answerer's high-band carrier as its cue to send mark.
            if caller_on is None and chain.kind == "v22":
                caller_on = block
            caller_pcm = (struct.pack("<160h", *caller.tx_samples(160)) if caller_on is not None
                          else bytes(320))
            to_caller.extend(caller.feed_pcm(answer_pcm))
            to_chain.extend(chain.feed_pcm(caller_pcm))
            if not sent and chain.kind == "b103" and chain.is_settled() and caller.connected:
                chain.feed_bytes(b"ANSWERED AT 300\r\n")
                caller.feed_bytes(b"BELL 103 CALLER\r\n")
                sent = True
        self.assertEqual(chain.kind, "b103")
        self.assertEqual(chain.bit_rate, 300)
        self.assertIn(b"BELL 103 CALLER\r\n", to_chain)
        self.assertIn(b"ANSWERED AT 300\r\n", to_caller)

    def test_bytes_written_before_connect_survive_the_answer_step_to_300(self):
        """Terminal bytes written during V.8 and the provisional V.22 answer reach the 300-bit/s caller in order."""
        for standard, kind in (("bell103", "b103"), ("v21", "v21")):
            with self.subTest(standard=standard):
                self._early_bytes_to_fsk_caller(standard, kind)

    def _early_bytes_to_fsk_caller(self, standard, kind):
        from bell103_engine import Bell103Engine

        chain = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22 | V8_MOD_V21)
        caller = Bell103Engine(True, standard=standard)
        chain.feed_bytes(b"early")
        to_caller = bytearray()
        caller_on = mid = after = None
        for block in range(0, 20 * 8000, 160):
            answer_pcm = struct.pack("<160h", *chain.tx_samples(160))
            if caller_on is None and chain.kind == "v22":
                caller_on = block
            if mid is None and chain.kind == "v22":
                chain.feed_bytes(b"mid")
                mid = block
            caller_pcm = (struct.pack("<160h", *caller.tx_samples(160)) if caller_on is not None else bytes(320))
            to_caller.extend(caller.feed_pcm(answer_pcm))
            chain.feed_pcm(caller_pcm)
            if after is None and chain.kind == kind and chain.is_settled() and caller.connected:
                chain.feed_bytes(b"after")
                after = block
        self.assertEqual(chain.kind, kind)
        self.assertEqual(bytes(to_caller), b"earlymidafter")

    def test_bytes_written_before_connect_reach_a_v22_caller_once_trained(self):
        from v22 import V22Modem

        for rate in (1200, 2400):
            with self.subTest(rate=rate):
                chain = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22 | V8_MOD_V21, v22_rate=rate)
                caller = V22Modem(True, 1200, profile="v22")
                chain.feed_bytes(b"early")
                to_caller = bytearray()
                for block in range(0, 25 * 8000, 160):
                    answer_pcm = struct.pack("<160h", *chain.tx_samples(160))
                    caller_pcm = struct.pack("<160h", *caller.tx_samples(160)) if chain.kind == "v22" else bytes(320)
                    to_caller.extend(caller.feed_pcm(answer_pcm))
                    chain.feed_pcm(caller_pcm)
                    if b"early" in to_caller and chain.is_settled():
                        break
                self.assertEqual(chain.kind, "v22")
                self.assertIn(b"early", to_caller)
                self.assertTrue(chain.is_settled())

    def test_answerer_without_300_in_range_keeps_v22_for_a_bell103_caller(self):
        from bell103_engine import Bell103Engine

        chain = V8Chain(False, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22)
        caller = Bell103Engine(True)
        for block in range(0, 14 * 8000, 160):
            chain.tx_samples(160)
            caller_pcm = (struct.pack("<160h", *caller.tx_samples(160)) if chain.kind == "v22" else bytes(320))
            chain.feed_pcm(caller_pcm)
        self.assertEqual(chain.kind, "v22")

if __name__ == "__main__":
    unittest.main()


class NoCommonModulationTests(unittest.TestCase):
    """V.8 completing with nothing in common must not leave the line without an engine (found in review)."""

    class _Done:
        status = 2
        cj_repeats = 0
        def __init__(self, mods): self.result = {'modulations': mods}
        def close(self): pass

    def chain(self, allow):
        c = V8Chain(True, allow=allow)
        c._v8 = self._Done(V8_MOD_V34)                     # peer offers V.34 only
        return c

    def test_falls_back_to_v22_when_allowed(self):
        c = self.chain(V8_MOD_V32 | V8_MOD_V22)
        c._step_v8()
        self.assertEqual(c.kind, 'v22')
        self.assertIsNotNone(c.engine)

    def test_without_v22_it_logs_once_not_every_block(self):
        c = self.chain(V8_MOD_V32)
        for _ in range(5):
            c._step_v8()
        self.assertIsNone(c.engine)
        self.assertEqual(sum('without an allowed common modulation' in str(e) for e in c.events), 1)
