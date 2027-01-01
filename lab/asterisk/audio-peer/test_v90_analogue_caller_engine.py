import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import numpy as np

from v8 import V8_PCM_ANALOG, V8_PROTOCOL_LAPM_V42
from v90_analogue_caller_engine import (
    V90AnalogueCallerPhase2Engine,
    _phase_failure_detail,
    build_v90_analogue_caller_engine,
    select_v34_fallback_symbol_rate,
    select_v90_analogue_symbol_rate,
)
from v90_analogue_caller_phase2 import AnaloguePhase2Action
from v90_analogue_caller_phase3 import AnaloguePhase3Action, V90AnalogueCallerPhase3
from v90_analogue_phase2_tx import AnalogueTxHandoff
from v90_analogue_phase3_tx import V90AnaloguePhase3Transmitter
import v34_info
import v90_info_reference as v90
from v90_dce_factory import install_v90_analogue_caller


class PhaseFailureDiagnosticsTests(unittest.TestCase):
    def test_traceback_is_opt_in(self):
        try:
            raise TypeError("bad diagnostic value")
        except TypeError as exc:
            with patch.dict(os.environ, {"V90_DEBUG_TRACEBACK": "0"}):
                self.assertEqual(_phase_failure_detail(exc),
                                 "bad diagnostic value")
                with patch.dict(os.environ, {"V90_DEBUG_TRACEBACK": "1"}):
                    detail = _phase_failure_detail(exc)
        self.assertIn("bad diagnostic value", detail)
        self.assertIn("Traceback (most recent call last)", detail)


class V92StartupPreparationTests(unittest.TestCase):
    def test_factory_prepares_opted_in_v92_before_v8_selection(self):
        configured = profile()
        configured.update({"v92_pcm_upstream": True,
                           "v92_info1a_fields": {"uinfo": 67}})
        prepared = object()
        with patch("v90_analogue_caller_engine.prepare_v92_analogue_session",
                   return_value=prepared) as prepare:
            factory = build_v90_analogue_caller_engine(
                law="pcmu", profile=configured)
            prepare.assert_called_once_with(configured, "pcmu")
            engine = factory(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0)
        try:
            self.assertIs(engine._v92_prepared_session, prepared)
            self.assertTrue(engine._v92_requested)
        finally:
            engine.close()

    def test_v92_prewarm_failure_withdraws_offer_and_keeps_v90(self):
        configured = profile()
        configured.update({"v92_pcm_upstream": True,
                           "v92_info1a_fields": {"uinfo": 67}})
        with patch("v90_analogue_caller_engine.prepare_v92_analogue_session",
                   side_effect=ImportError("test missing module")):
            factory = build_v90_analogue_caller_engine(
                law="pcmu", profile=configured)
            engine = factory(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0)
        try:
            self.assertFalse(engine._v92_requested)
            self.assertFalse(engine._profile["info0a_fields"]["v92"])
            self.assertEqual(engine._build_info1a(6),
                             v90.build_info1a_v90(
                                 mode=6, **engine._profile_info1a_fields))
            self.assertIn("v92-prewarm-failed",
                          [name for name, _ in engine.events])
        finally:
            engine.close()


def profile():
    return {
        "info0a_fields": {"rate3429": 1, "disallow3429": 1},
        "info1a_fields": {
            "md_len": 0, "uinfo": 90, "analog_symbol_rate": 5,
            "digital_symbol_rate": 6, "freq_offset": 0,
        },
        "nominal_peak": 1200,
        "probe_rms": 300,
    }


class V90AnalogueCallerEngineTests(unittest.TestCase):
    def make_engine(self, law="pcmu", configured=None):
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law=law,
            profile=profile() if configured is None else configured)
        engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
        return engine

    def v92_profile(self):
        result = profile()
        result.update({
            "v92_pcm_upstream": True,
            "v92_info1a_fields": {
                "sections": 3, "max_coeffs_code": 0,
                "max_section_code": 0, "md_len": 0, "uinfo": 67,
            },
        })
        result["info0a_fields"]["v92"] = True
        return result

    def test_v92_opt_in_disabled_emits_the_existing_v90_info1a_frame(self):
        engine = self.make_engine()
        try:
            expected = v90.build_info1a_v90(
                mode=6, **engine._profile["info1a_fields"])
            self.assertEqual(engine._build_info1a(6), expected)
            self.assertFalse(engine._v92_requested)
            self.assertFalse(engine._v92_selected)
        finally:
            engine.close()

    def test_v92_pcm_caller_selects_table18_only_when_peer_offers_it_and_lapm(self):
        from v8 import V8_PROTOCOL_LAPM_V42
        import v92_info

        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG,
                         "protocols": V8_PROTOCOL_LAPM_V42},
            media_at=0, media_origin=100.0, law="pcmu",
            profile=self.v92_profile())
        try:
            engine._controller.info0d = {"reserved": 2}
            blocks = [{} for _ in range(6)]
            blocks[5] = {"hi_carrier": 1, "max_rate": 33600}
            engine._controller.info1d = {"blocks": blocks}
            actions = [
                AnaloguePhase2Action(0, "info1a", 6),
                AnaloguePhase2Action(None, "handoff-v90-phase3", 6,
                                     after="info1a-complete"),
            ]
            selected = engine._prepare_v90_info1a(actions)
            self.assertTrue(engine._v92_selected)
            self.assertEqual(selected[1].signal, "handoff-v92-phase3")
            self.assertIsNotNone(v92_info.parse_info1a_pcm(
                engine._build_info1a(6)))
            event = next(value for name, value in engine.events
                         if name == "v92-caller-capability-check")
            self.assertEqual(event["v8_protocols"], V8_PROTOCOL_LAPM_V42)
            self.assertTrue(event["peer_info0d_v92"])
            self.assertTrue(event["peer_info1d_pcm_upstream"])
        finally:
            engine.close()

    def test_v92_opt_in_falls_back_to_ordinary_v90_info1a_for_non_v92_peer(self):
        from v8 import V8_PROTOCOL_LAPM_V42
        import v92_info

        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG,
                         "protocols": V8_PROTOCOL_LAPM_V42},
            media_at=0, media_origin=100.0, law="pcmu",
            profile=self.v92_profile())
        try:
            engine._controller.info0d = {
                "reserved": 0, "v90_3429_upstream": 1}
            blocks = [{} for _ in range(6)]
            blocks[5] = {"hi_carrier": 1, "max_rate": 33600}
            engine._controller.info1d = {"blocks": blocks}
            actions = [AnaloguePhase2Action(0, "info1a", 6)]
            self.assertEqual(engine._prepare_v90_info1a(actions), actions)
            self.assertFalse(engine._v92_selected)
            self.assertIsNone(v92_info.parse_info1a_pcm(
                engine._build_info1a(6)))
            self.assertTrue(any(name == "v92-caller-fallback-v90"
                                for name, _ in engine.events))
        finally:
            engine.close()

    def test_v92_pcm_opt_in_without_v8_lapm_falls_back_to_v90(self):
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG, "protocols": 0},
            media_at=0, media_origin=100.0, law="pcmu",
            profile=self.v92_profile())
        try:
            engine._controller.info0d = {"reserved": 2,
                                          "v90_3429_upstream": 1}
            blocks = [{} for _ in range(6)]
            blocks[5] = {"hi_carrier": 1, "max_rate": 33600}
            engine._controller.info1d = {"blocks": blocks}
            engine._prepare_v90_info1a([
                AnaloguePhase2Action(0, "info1a", 6)])
            self.assertFalse(engine._v92_selected)
            self.assertIn(
                ("v92-caller-fallback-v90",
                 {"reason": "v8-lapm-not-negotiated"}),
                engine.events)
        finally:
            engine.close()

    def test_b1d_failure_walks_down_three_jd_rates_via_retrain(self):
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"valid": True}
            with patch.object(engine, "_start_phase3_retrain") as retrain:
                for failed_drn, retry_cap in ((21, 20), (20, 19), (19, 18)):
                    engine._phase4_downstream_selection = {
                        "drn": failed_drn,
                        "jd_rate_mask": (1 << failed_drn) - 1}
                    self.assertTrue(engine._try_phase4_rate_stepdown(
                        "b1d_not_all_ones", "V.90 B1d frame was not all ones"))
                    self.assertEqual(engine._phase4_downstream_drn_cap,
                                     retry_cap)
                    self.assertEqual(engine._phase4_rate_fallback_attempts,
                                     21 - retry_cap)
                self.assertEqual(retrain.call_count, 3)
                self.assertIn("DRN 21", retrain.call_args_list[0].kwargs["reason"])
                self.assertTrue(all(call.kwargs["rate_fallback"]
                                    for call in retrain.call_args_list))
                engine._phase4_downstream_selection = {
                    "drn": 18, "jd_rate_mask": (1 << 18) - 1}
                self.assertFalse(engine._try_phase4_rate_stepdown(
                    "b1d_not_all_ones", "V.90 B1d frame was not all ones"))
                self.assertEqual(engine._phase4_rate_fallback_attempts, 3)
                self.assertEqual(engine.events[-1][0],
                                 "phase4-rate-walkdown-exhausted")
        finally:
            engine.close()

    def test_b1d_walkdown_stops_at_connect_time_budget(self):
        engine = self.make_engine()
        try:
            engine._phase4_downstream_selection = {
                "drn": 21, "jd_rate_mask": (1 << 21) - 1}
            engine._controller.info0d = {"valid": True}
            engine._phase4_rate_fallback_started_at = 0
            engine._tx_media = 90 * 8000
            with patch.object(engine, "_start_phase3_retrain") as retrain:
                self.assertFalse(engine._try_phase4_rate_stepdown(
                    "b1d_not_all_ones", "B1d failed after budget"))
                retrain.assert_not_called()
            self.assertEqual(engine.events[-1][0],
                             "phase4-rate-walkdown-exhausted")
            self.assertEqual(engine.events[-1][1]["reason"],
                             "connect_time_budget")
        finally:
            engine.close()

    def test_active_rate_walkdown_fails_closed_at_hard_deadline(self):
        engine = self.make_engine()
        try:
            engine._phase4_rate_fallback_started_at = 0
            engine._phase4_rate_fallback_attempts = 1
            with patch.object(engine._clock, "tx_now", return_value=90 * 8000):
                engine._pump_timer()
            self.assertTrue(engine._failed)
            self.assertEqual(engine.events[-1][0],
                             "phase4-rate-walkdown-exhausted")
            self.assertEqual(engine.events[-1][1]["reason"],
                             "connect_time_budget_expired")
        finally:
            engine.close()

    def test_unrelated_phase4_failure_does_not_step_down(self):
        engine = self.make_engine()
        try:
            engine._phase4_downstream_selection = {
                "drn": 21, "jd_rate_mask": (1 << 21) - 1}
            with patch.object(engine, "_start_phase3_retrain") as retrain:
                self.assertFalse(engine._try_phase4_rate_stepdown(
                    "phase4_control_failure", "invalid CP frame"))
                retrain.assert_not_called()
                self.assertEqual(engine._phase4_downstream_drn_cap, 22)
        finally:
            engine.close()

    def test_b1d_failure_event_enters_rate_stepdown_path(self):
        engine = self.make_engine()
        try:
            reason = "V.90 B1d frame was not all ones"
            engine._phase4_downstream_selection = {
                "drn": 19, "jd_rate_mask": (1 << 19) - 1}
            engine._controller.info0d = {"valid": True}
            engine._phase4_controller = SimpleNamespace(
                FAILED="failed", DATA="data", state="failed",
                _failure_reason=reason, _failure_code="b1d_not_all_ones",
                events=[("phase4-failed", reason)], lapm=None)
            engine._phase4_media = SimpleNamespace(
                feed_downstream=Mock(return_value=[]))
            with patch.object(engine, "_start_phase3_retrain") as retrain:
                engine._feed_phase4(b"\x00")
            self.assertEqual(engine._phase4_downstream_drn_cap, 18)
            retrain.assert_called_once()
            self.assertIn(("phase4-failed", reason), engine.events)
            self.assertEqual(engine.events[-1][0], "phase4-rate-stepdown")
            self.assertFalse(engine._failed)
        finally:
            engine.close()

    def test_phase4_ucode_zero_omission_is_opt_in_for_cpt_and_cp(self):
        for enabled, expected in ((False, True), (True, False)):
            configured = profile()
            if enabled:
                configured["phase4_omit_ucode0"] = True
            engine = V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu",
                profile=configured)
            try:
                engine._phase3_baud = 2400.0 * 10 / 7
                engine._phase3_carrier = 1959.1836734694
                engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
                engine._start_phase4(ready_at=0)
                for phase_profile in (
                        engine._phase4_controller.cpt_profile,
                        engine._phase4_controller.cp_profile):
                    for mask in phase_profile["constellations"]:
                        self.assertEqual(0 in mask, expected)
            finally:
                engine.close()

    def test_phase4_lapm_starts_directly_after_v8_lapm_agreement(self):
        cases = (
            ({}, None, True),
            ({"protocols": V8_PROTOCOL_LAPM_V42}, None, False),
            ({"protocols": V8_PROTOCOL_LAPM_V42}, "1", True),
        )
        for extra, force, expected in cases:
            with self.subTest(extra=extra, force=force), \
                    patch.dict(os.environ, {}, clear=False):
                os.environ.pop("V42_FORCE_DETECT_AFTER_V8", None)
                if force is not None:
                    os.environ["V42_FORCE_DETECT_AFTER_V8"] = force
                engine = V90AnalogueCallerPhase2Engine(
                    role="analogue-caller",
                    negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG, **extra},
                    media_at=0, media_origin=100.0, law="pcmu",
                    profile=profile())
                try:
                    engine._phase3_baud = 2400.0 * 10 / 7
                    engine._phase3_carrier = 1959.1836734694
                    engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
                    engine._start_phase4(ready_at=0)
                    controller = engine._phase4_controller
                    self.assertIs(controller.lapm_detect, expected)
                    with patch("v90_analogue_phase4.select_analog_upstream_profile",
                               return_value=SimpleNamespace(rate=21600)), \
                            patch("v90_analogue_phase4.V90AnalogueUpstreamTransmitter"), \
                            patch("v90_analogue_phase4.upstream_power_estimate_job"), \
                            patch("v90_analogue_phase4.V90LapmLink") as link:
                        controller._accept_mp({"ack": 0, "type": 1})
                    self.assertIs(link.call_args.kwargs["detect"], expected)
                finally:
                    engine.close()

    def test_phase4_data_fault_hold_defaults_to_the_data_gap_limit(self):
        # On by default since 2026-11-22 (silence spliced into 56k data); 0 turns it off.
        for hold_ms, frames in ((None, 1866), (0, 0), (1500, 2000)):
            configured = profile()
            if hold_ms is not None:
                configured["phase4_data_fault_hold_ms"] = hold_ms
            engine = V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu",
                profile=configured)
            try:
                engine._phase3_baud = 2400.0 * 10 / 7
                engine._phase3_carrier = 1959.1836734694
                engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
                engine._start_phase4(ready_at=0)
                self.assertEqual(
                    engine._phase4_controller.data_fault_hold_frames, frames)
            finally:
                engine.close()
        for bad in (True, -1, 10001, 1.5):
            configured = profile()
            configured["phase4_data_fault_hold_ms"] = bad
            with self.assertRaisesRegex(ValueError, "phase4_data_fault_hold_ms"):
                V90AnalogueCallerPhase2Engine(
                    role="analogue-caller",
                    negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                    media_at=0, media_origin=100.0, law="pcmu",
                    profile=configured)

    def test_phase4_cp_only_ucode_zero_omission_keeps_cpt_mask(self):
        for enabled in (False, True):
            configured = profile()
            if enabled:
                configured["phase4_cp_omit_ucode0"] = True
            engine = V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu",
                profile=configured)
            try:
                engine._phase3_baud = 2400.0 * 10 / 7
                engine._phase3_carrier = 1959.1836734694
                engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
                engine._start_phase4(ready_at=0)
                controller = engine._phase4_controller
                for mask in controller.cpt_profile["constellations"]:
                    self.assertIn(0, mask)
                for mask in controller.cp_profile["constellations"]:
                    self.assertEqual(0 in mask, not enabled)
            finally:
                engine.close()
        configured = profile()
        configured["phase4_cp_omit_ucode0"] = "yes"
        with self.assertRaisesRegex(ValueError, "phase4_cp_omit_ucode0"):
            V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu",
                profile=configured)

    def test_phase4_ucode_zero_omission_requires_boolean(self):
        configured = profile()
        configured["phase4_omit_ucode0"] = 1
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu",
                profile=configured)

    def test_v92_lu_comes_from_the_profile_and_defaults_to_1000(self):
        from unittest import mock
        import v90_analogue_caller_engine as ace
        with mock.patch("v92_analogue_session.V92AnalogueSession") as session:
            ace.prepare_v92_analogue_session({"v92_downstream_drn": 22}, "pcmu")
            self.assertEqual(session.call_args.kwargs["lu"], 1000.0)
            ace.prepare_v92_analogue_session({"v92_downstream_drn": 22, "v92_lu": 4000}, "pcmu")
            self.assertEqual(session.call_args.kwargs["lu"], 4000.0)
        for bad in (True, "4000", 50, 9000):
            with self.assertRaises(ValueError):
                ace.prepare_v92_analogue_session({"v92_downstream_drn": 22, "v92_lu": bad}, "pcmu")

    def _pump_v92_training_deadline(self, session_connected, v42_mode="detect", frames=0, at_bound=None):
        """at_bound: rx_frames_ok when the bound began, on this link ("same", n) or on another one ("other", n)."""
        engine = self.make_engine()
        try:
            link = SimpleNamespace(v42_mode=v42_mode, v42_resolved=v42_mode in ("off", "lapm", "failed", "lost"),
                                   v42_lost=v42_mode == "lost", _v42=SimpleNamespace(rx_frames_ok=frames))
            engine._v92_session = SimpleNamespace(connected=session_connected, lapm=link,
                                                  stage="data" if session_connected else "phase4")
            engine._phase3_controller = None
            engine._v92_training_until = 0                                      # the 9.4.2 bound has passed
            if at_bound is not None:
                which, count = at_bound
                engine._v92_training_frames = (link._v42 if which == "same" else SimpleNamespace(), count)
            with patch.object(engine._adapter, "tick", return_value=[]), \
                    patch.object(engine, "_retrain_from_v92_phase3") as retrain:
                engine._pump_timer()
            return retrain, engine._v92_training_until
        finally:
            engine.close()

    def test_v92_training_bound_leaves_a_late_healthy_connect_to_lapms_own_window(self):
        # Codex 1455: in data with LAPM still establishing and the peer's frames decoding, the training bound does
        # not retrain; LAPM's own window (N400 + 1 rounds of T401) decides, and the bound stays armed.
        retrain, until = self._pump_v92_training_deadline(session_connected=True, v42_mode="detect", frames=3)
        retrain.assert_not_called()
        self.assertEqual(until, 0)

    def test_v92_training_bound_retrains_a_data_session_that_decodes_no_frame(self):
        # Live 2026-12-16 21:41: a +40 ms downstream step in training; in data the caller never decoded the answer's
        # UA. Waiting for LAPM's window ends in "lost", which a retrain cannot carry on: retrain at the bound.
        retrain, until = self._pump_v92_training_deadline(session_connected=True, v42_mode="detect", frames=0)
        retrain.assert_called_once()
        self.assertIsNone(until)

    def test_v92_training_bound_ignores_frames_a_carried_link_decoded_before_this_training(self):
        # Codex 1458: rx_frames_ok counts over the link's life. A link carried across a retrain with no frame since
        # this training began is not healthy: retrain at the bound.
        retrain, until = self._pump_v92_training_deadline(
            session_connected=True, v42_mode="detect", frames=3, at_bound=("same", 3))
        retrain.assert_called_once()
        self.assertIsNone(until)

    def test_v92_training_bound_waits_on_a_carried_link_decoding_new_frames(self):
        retrain, until = self._pump_v92_training_deadline(
            session_connected=True, v42_mode="detect", frames=5, at_bound=("same", 3))
        retrain.assert_not_called()
        self.assertEqual(until, 0)

    def test_v92_training_bound_counts_a_new_link_from_zero(self):
        retrain, until = self._pump_v92_training_deadline(
            session_connected=True, v42_mode="detect", frames=2, at_bound=("other", 5))
        retrain.assert_not_called()
        self.assertEqual(until, 0)

    def _arm_v92_training_with_carried_link(self, frames_before, frames_after):
        """Run the real arming (V.92 Phase 3 start) with a link carried from a retrain, let the session adopt it in
        data as it does live, then pass the bound with frames_after peer frames on that link."""
        from v90_analogue_caller_engine import prepare_v92_analogue_session
        from v90_lapm import V90LapmLink
        engine = self.make_engine(configured=self.v92_profile())
        try:
            carried = V90LapmLink(rate=33600, calling_party=True)
            carried._v42.rx_frames_ok = frames_before
            engine._v92_carried_lapm = carried
            engine._v92_prepared_session = prepare_v92_analogue_session(self.v92_profile(), "pcmu")
            engine._v92_selected = True
            engine._controller.state = engine._controller.COMPLETE
            engine._controller.mode = 6
            engine._controller.info1d = {"present": True}
            engine._renderer._completion["info1a-complete"] = 1000
            engine._maybe_start_phase3()
            session = engine._v92_session
            self.assertIs(session.inherited_lapm, carried)
            session._p4 = SimpleNamespace(sent_e=True, data_rx=SimpleNamespace(qualified=True),
                                          peer_cp={"rate": 32000})
            session._tx_bits(1)                                  # adoption, as in data
            self.assertIs(session.lapm, carried)
            carried._v42.rx_frames_ok = frames_after
            session.stage = "data"
            engine._phase3_controller = None
            engine._v92_training_until = 0
            with patch.object(engine._adapter, "tick", return_value=[]), \
                    patch.object(engine, "_connected_now", return_value=False), \
                    patch.object(engine, "_retrain_from_v92_phase3") as retrain:
                engine._pump_timer()
            return retrain
        finally:
            engine.close()

    def test_v92_training_bound_baseline_is_the_carried_link_taken_at_arming(self):
        # Codex 1477: the carried link waits in session.inherited_lapm until data, so the baseline must come from it
        # at arming, or after adoption it looks new and its frames from before the retrain count.
        self._arm_v92_training_with_carried_link(3, 3).assert_called_once()
        self._arm_v92_training_with_carried_link(3, 5).assert_not_called()

    def test_v92_retrain_before_adoption_carries_the_inherited_link_again(self):
        from v90_lapm import V90LapmLink
        engine = self.make_engine(configured=self.v92_profile())
        try:
            carried = V90LapmLink(rate=33600, calling_party=True)
            engine._v92_session = SimpleNamespace(lapm=None, inherited_lapm=carried, stage="phase4")
            with patch.object(engine, "_start_phase3_retrain"):
                engine._retrain_from_v92_phase3("V.92 training did not reach data in time", raise_dither=False)
            self.assertIs(engine._v92_carried_lapm, carried)
            self.assertIs(engine._v90_carried_lapm, carried)
        finally:
            engine.close()

    def test_v92_training_bound_retrains_when_lapm_was_lost_in_data(self):
        retrain, until = self._pump_v92_training_deadline(session_connected=True, v42_mode="lost", frames=3)
        retrain.assert_called_once()
        self.assertIsNone(until)

    def test_v92_training_bound_is_cleared_once_lapm_is_up(self):
        retrain, until = self._pump_v92_training_deadline(session_connected=True, v42_mode="lapm")
        retrain.assert_not_called()
        self.assertIsNone(until)

    def test_v92_training_bound_retrains_a_session_still_in_training(self):
        retrain, until = self._pump_v92_training_deadline(session_connected=False)
        retrain.assert_called_once()
        self.assertIsNone(until)

    def test_a_failed_engine_drops_carrier_even_with_a_v92_session_in_data(self):
        engine = self.make_engine()
        try:
            link = SimpleNamespace(v42_resolved=True, v42_lost=False)
            engine._v92_session = SimpleNamespace(connected=True, lapm=link, stage="data")
            self.assertTrue(engine.connected)
            engine._failed = True                       # e.g. "RTP sample gap ... during V.92 analogue-caller data"
            self.assertFalse(engine.connected)
        finally:
            engine.close()

    def test_rx_bit_rate_reports_v92_downstream_drn_not_the_cpd_upstream(self):
        # Astound, 2026-11-27: DRN 22 down (56,000), CPd 40,000 up. CONNECT printed 40000.
        engine = self.make_engine()
        try:
            engine._v92_session = SimpleNamespace(
                lapm=SimpleNamespace(), _drn_down=22,              # like V90LapmLink: no ``rate``
                _p4=SimpleNamespace(peer_cp={"rate": 40000.0, "drn": 13}))
            self.assertEqual(engine.bit_rate, 40000)
            self.assertEqual(engine.rx_bit_rate, 56000)
            engine._v92_session._drn_down = 18                    # renegotiated downstream
            self.assertEqual(engine.rx_bit_rate, 50667)
            engine._v92_session.lapm = None                       # no data link yet
            self.assertEqual(engine.rx_bit_rate, 0)
        finally:
            engine.close()

    def test_rx_bit_rate_reports_v90_downstream_not_upstream(self):
        engine = self.make_engine()
        try:
            engine._phase4_controller = SimpleNamespace(
                DATA="data", state="data",
                cp_profile={"rate": 36000.0, "drn": 7},
                upstream_profile=SimpleNamespace(rate=28800))
            # Transmit stays the V.34 upstream; receive is the V.90 downstream.
            self.assertEqual(engine.bit_rate, 28800)
            self.assertEqual(engine.rx_bit_rate, 36000)
            # Before DATA the downstream is not yet established.
            engine._phase4_controller.state = "wait-mp"
            self.assertEqual(engine.rx_bit_rate, 0)
            # A V.34 fallback is symmetric; it reports its own receive rate.
            engine._phase4_controller = None
            engine._v34_fallback_engine = SimpleNamespace(
                bit_rate=28800, rx_bit_rate=28800)
            self.assertEqual(engine.rx_bit_rate, 28800)
        finally:
            engine.close()

    def test_fallback_preserves_lapm_establishment_history(self):
        engine = self.make_engine()
        try:
            engine._v34_fallback_engine = SimpleNamespace(
                _v42_ever_established=True, v42_mode="lost")
            self.assertEqual(engine.v42_mode, "lost")
            self.assertTrue(engine.v42_ever_established)
        finally:
            engine.close()

    def test_fallback_diagnostics_include_transport_gap_feedback(self):
        engine = self.make_engine()
        expected = {"registered_gaps": 1, "tainted_symbols": 12,
                    "payload_truth_used": False}
        guard = SimpleNamespace(report=Mock(return_value=expected))
        receiver = SimpleNamespace(
            eq=SimpleNamespace(_transport_guard=guard, slips=0,
                               timing_snapshot=lambda: {}),
            idx=[], frames=[], trn_end=None, _end_est=None, b1_symbol=None)
        answerer = SimpleNamespace(
            _p4rcv=receiver, rx_qualification=None, stage="data",
            _p4_state="data", _data_rx_stage_profile=None,
            _p4_poll_profile=None, t=0, rx_t=0, mp_ans=None,
            _mp_ack=0, _mp_ack_sent=False, mp_call=None, events=[])
        fallback = SimpleNamespace(
            answerer=answerer, _v42=None, state="data", connected=True,
            bit_rate=28800, rx_bit_rate=28800, failed_reason=None,
            v42_mode="lapm", events=[])
        engine._v34_fallback_engine = fallback
        try:
            report = engine.v34_fallback_diagnostics
            self.assertEqual(report["phase4_rx"]["gap_feedback"], expected)
            guard.report.assert_called_once_with()
        finally:
            engine.close()

    def test_phase4_mp_wait_gap_is_concealed_within_the_training_limit_only(self):
        from types import SimpleNamespace
        from v90_analogue_downstream_rx import V90AnalogueDownstreamPhase3Receiver as Rx
        engine = self.make_engine()
        try:
            receiver = Rx(90, engine.law)
            receiver.state, receiver._next_sample = receiver.PHASE3_DONE, 5000
            from test_v90_analogue_phase4 import V90AnaloguePhase4EncoderTests as P4
            from v90_analogue_phase4 import V90AnaloguePhase4Controller
            phase4 = V90AnaloguePhase4Controller(
                cpt_fields=P4.fields("cpt"), cp_fields=P4.fields("cp", ack=0), law="pcmu",
                constellation=4, baud=3428.5714285714, carrier=1959.1836734694)
            phase4.start()
            phase4._awaiting_trn2d = False                                     # R-i done: waiting for MP
            calls = []
            real_conceal = phase4.conceal_downstream
            phase4.conceal_downstream = lambda n: calls.append(n) or real_conceal(n)
            engine._phase3_session = SimpleNamespace(receiver=receiver)
            engine._phase4_controller = phase4
            engine._phase2_gap_policy = "fill_silence"
            engine._v92_training_gap_max_samples = 1280
            rx_at = engine._rx_at
            self.assertTrue(engine._conceal_phase4_gap(160, {}))
            self.assertEqual((calls, receiver._next_sample, engine._rx_at - rx_at), ([160], 5160, 160))
            receiver._next_sample = None                                       # the stub session is not fed
            self.assertEqual(engine.events[-1][0], "phase4-rx-gap-concealed")
            # The next real packet must still be contiguous for every receive guard
            # (the Phase 2 adapter's included): a live call failed here (2026-11-21).
            with patch.object(engine._clock, "observe"):
                engine.feed_g711(bytes([0xFF]) * 160, engine.law, {})
            self.assertFalse(engine._failed, engine.events[-1])
            self.assertEqual(engine._rx_at - rx_at, 320)
            self.assertFalse(engine._conceal_phase4_gap(1281, {}))           # over the limit
            engine._phase2_gap_policy = "fail"
            self.assertFalse(engine._conceal_phase4_gap(160, {}))            # policy not opted in
            engine._phase2_gap_policy = "fill_silence"
            phase4.state = phase4.FAILED                                      # a state that cannot
            self.assertFalse(engine._conceal_phase4_gap(160, {}))
            self.assertIsNone(receiver._next_sample)                          # refused: untouched
        finally:
            engine._phase3_session = engine._phase4_controller = None
            engine.close()

    def test_phase3_gap_is_concealed_through_the_receiver_or_fails_closed(self):
        from types import SimpleNamespace
        from v90_analogue_downstream_rx import V90AnalogueDownstreamPhase3Receiver as Rx
        engine = self.make_engine()
        try:
            receiver = Rx(90, engine.law)
            receiver.state = receiver.READ_TRN1D
            calls = []
            def conceal(count, *, at, sequence_at):
                calls.append((count, sequence_at))
                return receiver.conceal(count, at=at, sequence_at=sequence_at)
            engine._phase3_session = SimpleNamespace(receiver=receiver, conceal_downstream=conceal)
            engine._phase3_receiver = receiver
            engine._phase3_controller = SimpleNamespace(phase4_ready=False)
            engine._phase3_start_rx_at = engine._rx_at
            engine._phase2_gap_policy = "fill_silence"
            engine._v92_training_gap_max_samples = 1280
            rx_at = engine._rx_at
            clock = patch.object(engine._clock, "rx_to_media", lambda at: at)
            clock.start()
            self.addCleanup(clock.stop)
            self.assertTrue(engine._conceal_phase3_gap(160, {}))
            self.assertEqual((calls, engine._rx_at - rx_at, receiver._next_sample),
                             ([(160, rx_at)], 160, rx_at + 160))
            self.assertEqual(engine.events[-1][0], "phase3-rx-gap-concealed")
            self.assertFalse(engine._conceal_phase3_gap(1281, {}))           # over the limit
            receiver.state = receiver.READ_SD_PRIME                           # receiver refuses
            receiver._sd_prime_index = 0
            self.assertFalse(engine._conceal_phase3_gap(160, {}))
            self.assertEqual(engine._rx_at - rx_at, 160)                      # refused: untouched
        finally:
            engine._phase3_session = engine._phase3_receiver = engine._phase3_controller = None
            engine.close()

    def test_phase4_constellations_fit_the_digital_modems_power_limit(self):
        # 2026-11-22: full 128-code CPt/CP were 17 dB over a Patton 3120's -12 dBm0
        # limit (V.90 8.5.2 / Table 15); it never sent MP. Fit both to INFO0d.
        from v90_analogue_caller_engine import _DEFAULT_CP_PROFILE
        from v90_constellation import average_power, power_limit
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"max_power": 23}
            cpt, cp = dict(_DEFAULT_CP_PROFILE), dict(_DEFAULT_CP_PROFILE, drn=22)
            selection = {"drn": 22}
            self.assertTrue(engine._design_phase4_constellations(cpt, cp, selection, (1 << 22) - 1))
            for fields, k in ((cpt, cpt["drn"] + 2), (cp, cp["drn"] + 14)):
                sets = [fields["tx_masks"][i] for i in fields["selectors"]]
                self.assertLessEqual(average_power(sets, k, engine.law), power_limit(23))
                self.assertTrue(all(0 not in s for s in fields["tx_masks"]))
            report = [v for n, v in engine.events if n == "phase4-constellations"][-1]
            self.assertEqual((report["max_dbm0"], report["cpt"]["moduli"]), (-12.0, [3] * 6))
            self.assertEqual(cp["drn"], selection["drn"])
            # A limit no 56k set can meet lowers DRN to one that fits, inside the Jd mask.
            engine._controller.info0d = {"max_power": 31}
            cpt, cp = dict(_DEFAULT_CP_PROFILE), dict(_DEFAULT_CP_PROFILE, drn=22)
            selection = {"drn": 22}
            original = engine._design_phase4_constellations
            import v90_constellation
            real = v90_constellation.design
            refuse_over = 30                                   # pretend K > 30 cannot fit
            with patch.object(v90_constellation, "design",
                              lambda k, limit, law, **kw: None if k > refuse_over else real(k, limit, law, **kw)):
                self.assertTrue(original(cpt, cp, selection, (1 << 22) - 1))
            self.assertEqual((cp["drn"], selection["drn"], selection["power_limited_from_drn"]), (16, 16, 22))
            # Opt-out and explicit masks keep the configured sets.
            engine._profile = dict(engine._profile, phase4_power_limited_constellations=False)
            cpt = dict(_DEFAULT_CP_PROFILE)
            self.assertTrue(engine._design_phase4_constellations(cpt, dict(cpt), {"drn": 7}, None))
            self.assertEqual(len(cpt["tx_masks"][0]), 128)
            engine._profile = dict(engine._profile, phase4_power_limited_constellations=True,
                                   phase4_cpt_fields={"tx_masks": (tuple(range(128)),) * 3})
            cpt, cp = dict(_DEFAULT_CP_PROFILE), dict(_DEFAULT_CP_PROFILE, drn=16)
            self.assertTrue(engine._design_phase4_constellations(cpt, cp, {"drn": 16}, None))
            self.assertEqual(len(cpt["tx_masks"][0]), 128)                 # configured CPt left alone
            self.assertLess(len(cp["tx_masks"][0]), 128)                   # CP still fitted
            # No INFO0d power: unchanged, and said so.
            engine._controller.info0d = {}
            cpt = dict(_DEFAULT_CP_PROFILE)
            self.assertTrue(engine._design_phase4_constellations(cpt, dict(cpt), {"drn": 7}, None))
            self.assertIn("skipped", engine.events[-1][1])
        finally:
            engine.close()

    def test_an_explicit_cpt_still_bounds_the_automatic_cp_and_table17_is_enforced(self):
        # Review #1001: an explicit CPt (here K=10, four quiet levels per interval, ~571 rms) used to leave the
        # automatic CP checked only against Table 15 - 44 dB over the CPt + 3 dB rule.
        from v90_analogue_caller_engine import _DEFAULT_CP_PROFILE
        from v90_constellation import DATA_OVER_TRAINING, average_power
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"max_power": 23}
            quiet = tuple(range(1, 5))
            engine._profile = dict(engine._profile, phase4_cpt_fields={
                "drn": 8, "selectors": (0,) * 6, "tx_masks": (quiet,)})
            cpt = dict(_DEFAULT_CP_PROFILE, drn=8, selectors=(0,) * 6, tx_masks=(quiet,))
            cp = dict(_DEFAULT_CP_PROFILE, drn=22)
            selection = {"drn": 22}
            self.assertTrue(engine._design_phase4_constellations(cpt, cp, selection, (1 << 22) - 1))
            cpt_power = average_power([quiet] * 6, 10, engine.law)
            cp_k = cp["drn"] + 14
            cp_power = average_power([cp["tx_masks"][i] for i in cp["selectors"]], cp_k, engine.law)
            self.assertLessEqual(cp_power, DATA_OVER_TRAINING * cpt_power)
            self.assertEqual(cpt["tx_masks"], (quiet,))                       # explicit CPt kept
            # Table 17: a training K outside 6..24 is refused before any design.
            engine._profile = dict(engine._profile, phase4_cpt_fields={})
            cpt = dict(_DEFAULT_CP_PROFILE, drn=22, spectral_sign_bits=3)    # K = 22 + 8 - 3 = 27
            self.assertFalse(engine._design_phase4_constellations(
                cpt, dict(_DEFAULT_CP_PROFILE), {"drn": 22}, None))
            self.assertIn("Table 17", engine.events[-1][1]["reason"])
        finally:
            engine.close()

    def test_digital_tone_b_before_any_connect_retrains_into_v34(self):
        # Neo-Vintage BBS, 2026-12-19: the digital modem sent Tone B in Phase 4 wait-MP (30.5 s) before any link
        # was up; the retrain chose V.90 again and spent 15 s failing before V.34 was selected. A digital retrain
        # before the first connect is V.90's startup failing too: the retrain selects V.34. After a connect it
        # stays V.90 (the link is carried).
        import math
        from types import SimpleNamespace
        from v90_analogue_caller_engine import _ENCODERS
        encode = None
        # An unresolved link made at MP before any connect does not block V.34; only a connect does (Codex 1539).
        for was_connected, carried, expect_v34 in ((False, False, True), (False, True, True), (True, True, False)):
            with self.subTest(was_connected=was_connected, carried=carried):
                engine = self.make_engine()
                try:
                    engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
                    encode = _ENCODERS[engine.law]
                    tone = bytes(int(encode(int(3000 * math.sin(2 * math.pi * 1200 * n / 8000))))
                                 for n in range(480))
                    link = SimpleNamespace(v42_resolved=True, v42_lost=False, v42_mode="lapm", v42_unheard=lambda: None)
                    engine._was_connected = was_connected
                    engine._phase4_controller = SimpleNamespace(
                        state="wait-mp", FAILED="failed", DATA="data", lapm=None,
                        carried_lapm=link if carried else None, events=[], renegotiating=False)
                    engine._phase4_media = None
                    engine._feed_phase4(tone)
                    retrain = [v for n, v in engine.events if n == "v90-tone-b-retrain"][-1]
                    self.assertEqual(retrain["lapm_carried"], carried)
                    self.assertEqual(engine._v34_after_v90_phase3_failure, expect_v34)
                finally:
                    engine._phase4_controller = None
                    engine.close()

    def test_tone_b_in_v90_data_retrains_carries_lapm_and_holds_carrier(self):
        # 2026-11-22: a Patton 3120 sent Tone B (V.90 9.5.1.1) in data; we ignored it and it hung up.
        import math
        from types import SimpleNamespace
        from v90_analogue_caller_engine import _ENCODERS
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            link = SimpleNamespace(v42_resolved=True, v42_lost=False, v42_mode="lapm", v42_unheard=lambda: None)
            encode = _ENCODERS[engine.law]
            tone = bytes(int(encode(int(3000 * math.sin(2 * math.pi * 1200 * n / 8000)))) for n in range(480))
            data = bytes((n * 37 + 11) & 0x7F for n in range(4000))        # not a tone
            engine._was_connected = True                                     # the link was up before Tone B
            for attempt in range(1, 4):
                engine._phase4_controller = SimpleNamespace(state="data", FAILED="failed", DATA="data",
                                                            lapm=link, events=[], renegotiating=False)
                engine._phase4_media = None
                if attempt == 1:
                    engine._feed_phase4 = engine._feed_phase4                # (bound method, real code)
                    engine._tone_b.reset()
                    phase4 = engine._phase4_controller
                    with patch.object(engine, "_start_phase4_media"):
                        with patch.object(phase4, "feed_downstream", create=True, new=lambda c: []):
                            engine._feed_phase4(data)
                    self.assertFalse(any(n == "v90-tone-b-retrain" for n, _ in engine.events))
                engine._feed_phase4(tone)
                retrain = [v for n, v in engine.events if n == "v90-tone-b-retrain"][-1]
                self.assertEqual((retrain["retrain"], retrain["lapm_carried"]), (attempt, True))
                self.assertIsNone(engine._phase4_controller)                  # Phase 4 torn down for the retrain
                self.assertIs(engine._v90_carried_lapm, link)
                self.assertTrue(engine.connected)                             # carrier held during the retrain
                self.assertFalse(engine._failed)
            engine._phase4_controller = SimpleNamespace(state="data", FAILED="failed", DATA="data",
                                                        lapm=link, events=[], renegotiating=False)
            # A retrain before MP: the link still sits in the new controller's carried_lapm (13:36 call bug).
            engine._phase4_controller = SimpleNamespace(state="wait-mp", FAILED="failed", DATA="data", lapm=None,
                                                        carried_lapm=link, events=[], renegotiating=False)
            engine._v90_data_retrains -= 1                                    # this check spends no budget
            engine._feed_phase4(tone)
            self.assertTrue([v for n, v in engine.events if n == "v90-tone-b-retrain"][-1]["lapm_carried"])
            self.assertIs(engine._v90_carried_lapm, link)
            engine._phase4_controller = SimpleNamespace(state="data", FAILED="failed", DATA="data",
                                                        lapm=link, events=[], renegotiating=False)
            engine._feed_phase4(tone)                                          # a fourth: the budget is spent
            self.assertTrue(engine._failed)                                 # the DCE hangs up on failed
            self.assertFalse(engine._data_retrain_active)                    # and the carrier hold is released
        finally:
            engine._phase4_controller = None
            engine.close()

    def test_a_retrain_before_the_first_connect_does_not_report_connected(self):
        # Astound sent Tone B in Phase 4, before data: holding carrier then made the DCE send "CONNECT 0".
        engine = self.make_engine()
        try:
            engine._data_retrain_active = True
            self.assertFalse(engine.connected)                               # never connected: no hold
            engine._was_connected = True
            self.assertTrue(engine.connected)                                # was connected: hold
        finally:
            engine.close()

    def test_the_peers_requested_upstream_caps_later_phase4s_in_the_call(self):
        # 2026-11-22 2600.network: the Patton asked 28800 -> 26400; its retrains went back to 28800 and failed,
        # while a call capped at 26400 ran clean. The peer's own request now caps later Phase 4s.
        from types import SimpleNamespace
        engine = self.make_engine()
        try:
            up = lambda rate: SimpleNamespace(rate=rate)
            engine._note_peer_upstream_cap(SimpleNamespace(peer_requested_upstream=26400, rd_seen=True,
                                                           upstream_profile=up(28800)))
            self.assertEqual(engine._upstream_cap, 26400)
            engine._note_peer_upstream_cap(SimpleNamespace(peer_requested_upstream=None, rd_seen=True,
                                                           upstream_profile=up(26400)))   # Rd, MP never decoded
            self.assertEqual(engine._upstream_cap, 24000)                               # one step below
            engine._note_peer_upstream_cap(SimpleNamespace(peer_requested_upstream=31200, rd_seen=True,
                                                           upstream_profile=up(28800)))
            self.assertEqual(engine._upstream_cap, 24000)                               # never raised
            engine._note_peer_upstream_cap(SimpleNamespace(peer_requested_upstream=None, rd_seen=False,
                                                           upstream_profile=up(24000)))   # plain retrain
            self.assertEqual(engine._upstream_cap, 24000)
            self.assertEqual([v["cap"] for n, v in engine.events if n == "upstream-cap-from-peer"], [26400, 24000])
            engine._note_peer_upstream_cap(SimpleNamespace(peer_requested_upstream=None, rd_seen=False,
                                                           local_upstream_cap=21600, upstream_profile=up(24000)))
            self.assertEqual(engine._upstream_cap, 21600)                               # our own step-down
        finally:
            engine.close()

    def test_an_unanswered_initiated_renegotiation_retrains_instead_of_ending_the_call(self):
        from types import SimpleNamespace
        engine = self.make_engine()
        try:
            calls = []
            engine._retrain_from_v90_data = calls.append
            phase4 = SimpleNamespace(FAILED="failed", state="failed", events=[], lapm=None,
                                     _failure_reason="no Rd", _failure_code="renegotiation_unanswered",
                                     feed_downstream=lambda codewords: [])
            engine._phase4_controller = phase4
            engine._phase4_media = SimpleNamespace(feed_downstream=lambda codewords: [])
            engine._tone_b = SimpleNamespace(heard=lambda samples: False)
            engine._feed_phase4(bytes(160))
            self.assertEqual(calls, ["no Rd"])
            self.assertFalse(engine._failed)
        finally:
            engine.close()

    def test_an_upstream_cap_trims_the_cp_rate_mask(self):
        configured = profile()
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller", negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=configured)
        try:
            engine._phase3_baud = 2400.0 * 10 / 7
            engine._phase3_carrier = 1959.1836734694
            engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
            engine._upstream_cap = 26400
            engine._start_phase4(ready_at=0)
            mask = engine._phase4_controller.cp_profile["analog_rate_mask"]
            rates = [4800 + 2400 * bit for bit in range(13) if mask & (1 << bit)]
            self.assertTrue(rates)
            self.assertLessEqual(max(rates), 26400)
            self.assertIn(26400, rates)
        finally:
            engine.close()

    def test_cp_has_the_points_the_server_asks_for_in_jd(self):
        # V.90 Table 13, bit 47 (training) and bit 48 (renegotiation). A Cisco MICA asks for 16 and 4.
        for training, renegotiation in ((True, False), (False, True)):
            with self.subTest(training=training):
                engine = self.make_engine()
                self.addCleanup(engine.close)
                engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1, "phase3_16point": training,
                                                "renegotiation_16point": renegotiation}
                engine._phase3_baud, engine._phase3_carrier = 3200.0, 1828.57
                engine._start_phase4(ready_at=0)
                self.assertEqual(engine._phase4_controller.constellation, 16 if training else 4)
                self.assertEqual(engine._phase4_controller.renegotiation_constellation, 16 if renegotiation else 4)

    def test_cpt_follows_s_bar_without_a_gap(self):
        # It began at the next packet of ours: up to 20 ms of silence, and another symbol clock.
        ja = v90.build_ja_descriptor(N=0, LSP=1, LTP=1, SP=[0], TP=[0], H=[0] * 8, REF=[0] * 8, Ucodes=[])
        engine = self.make_engine()
        self.addCleanup(engine.close)
        engine._phase3_baud, engine._phase3_carrier = 3200.0, 1828.57
        tx = engine._phase3_tx = V90AnaloguePhase3Transmitter(
            V90AnalogueCallerPhase3(baud=3200.0, ja_bits=ja, descriptor=v90.parse_ja_descriptor(ja)),
            carrier=1828.57, rms=2000.0)
        tx.start(0)
        tx.read_pcm(tx.controller._ja_start + 160)
        tx.notify_sd_transition(tx.cursor)
        engine._tx_media = tx.cursor
        begin = tx.cursor + 37
        tx.schedule_actions([AnaloguePhase3Action(begin, "S", 320, 128), AnaloguePhase3Action(begin + 320, "Sbar", 40, 16)])
        engine._start_phase4(ready_at=begin + 360)
        engine._phase4_timeout_at = None                                # it runs on the wall clock, which this test has not
        sent = np.array(engine.tx_samples(160) + engine.tx_samples(160) + engine.tx_samples(160) + engine.tx_samples(160),
                        dtype=float)
        level = [float(np.sqrt(np.mean(sent[i:i + 16] ** 2))) for i in range(48, 624, 16)]
        self.assertGreater(min(level), 1000.0, [round(x) for x in level])

    def test_the_users_upstream_limit_holds_from_the_first_phase4(self):
        engine = self.make_engine(configured={**profile(), "phase4_upstream_max_rate": 14400})
        try:
            engine._phase3_baud = 2400.0 * 10 / 7
            engine._phase3_carrier = 1959.1836734694
            engine._start_phase4(ready_at=0)
            mask = engine._phase4_controller.cp_profile["analog_rate_mask"]
            rates = [4800 + 2400 * bit for bit in range(13) if mask & (1 << bit)]
            self.assertEqual(max(rates), 14400)
            engine._note_peer_upstream_cap(SimpleNamespace(peer_requested_upstream=26400, rd_seen=True,
                                                           local_upstream_cap=None,
                                                           upstream_profile=None))
            self.assertEqual(engine._upstream_cap, 14400)             # the peer can lower it, never raise it
        finally:
            engine.close()

    def test_bad_rate_limits_are_refused(self):
        for name, bad in (("phase4_upstream_max_rate", 2400), ("phase4_upstream_max_rate", 36000),
                          ("v34_fallback_max_rate", 10000), ("v34_fallback_min_rate", True)):
            with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, name):
                self.make_engine(configured={**profile(), name: bad})

    def test_the_v34_fallback_keeps_the_users_limits(self):
        # The peer's INFO1d alone used to set the fallback's rate, so a limited call could still reach 28800 here.
        blocks = [{"max_rate": 0} for _ in range(5)] + [{"hi_carrier": 0, "preemph": 0, "max_rate": 12}]
        for limits, highest, lowest in (({}, 28800, 2400),
                                        ({"v34_fallback_max_rate": 14400, "v34_fallback_min_rate": 9600},
                                         14400, 9600),
                                        ({"v34_fallback_max_rate": 33600, "v34_fallback_min_rate": 31200},
                                         None, None)):
            with self.subTest(limits=limits):
                engine = self.make_engine(configured={**profile(), **limits})
                try:
                    engine._controller.info0d = {"v90_3429_upstream": 0}
                    engine._controller.info1d = {"blocks": blocks}
                    actions = engine._prepare_v90_info1a([
                        AnaloguePhase2Action(100, "info1a", 6),
                        AnaloguePhase2Action(None, "handoff-v90-phase3", 6, after="info1a-complete")])
                    if highest is None:                       # nothing we are limited to is on offer: no INFO1a at all
                        self.assertEqual(actions, [])
                        self.assertTrue(engine._failed)
                        self.assertEqual(engine.events[-1][1]["v34_limits"], [31200, 33600])
                    else:
                        with patch("v34_answer_modem.V34AnswerModem") as fallback:
                            engine._start_v34_fallback(5)
                        self.assertEqual((fallback.call_args.kwargs["data_rate"],
                                          fallback.call_args.kwargs["min_data_rate"]), (highest, lowest))
                finally:
                    engine.close()

    def test_nominal_probe_level_matches_tone_a_power_with_headroom(self):
        from v90_analogue_caller_engine import resolve_probe_rms
        import math
        self.assertAlmostEqual(resolve_probe_rms("nominal", 1200.0), 1200.0 / math.sqrt(2))
        self.assertEqual(resolve_probe_rms(300, 1200.0), 300.0)          # explicit override
        for bad in ("loud", True, 0, -5, float("nan")):
            with self.assertRaises(ValueError):
                resolve_probe_rms(bad, 1200.0)
        with self.assertRaisesRegex(ValueError, "headroom"):
            resolve_probe_rms("nominal", 30000.0)                         # L1 would clip

    def test_the_caller_originates_lapm_on_a_v34_fallback_too(self):
        # Astound idled flags as LAPM answerer after our V.34 fallback while we, also answerer, waited (2026-11-21).
        engine = self.make_engine()
        try:
            engine._v92_session = None
            engine._v34_fallback_engine = object()
            self.assertTrue(engine.v42_calling_party)
        finally:
            engine._v34_fallback_engine = None
            engine.close()

    def test_training_restarts_counts_retrains_and_renegotiations(self):
        engine = self.make_engine()
        try:
            self.assertEqual(engine.training_restarts, 0)
            engine.events.append(("phase3-retrain-started", {}))
            engine.events.append(("v92-rate-Rd-detected", 1397))
            engine.events.append(("v92-rate-ru-start", None))
            self.assertEqual(engine.training_restarts, 2)
            self.assertEqual(engine.training_restarts, 2)    # incremental scan never double-counts
        finally:
            engine.close()

    def test_a_v92_retrain_keeps_the_ended_sessions_link_report(self):
        from types import SimpleNamespace
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            report = {"stage": "data", "downstream_bps": 56000, "upstream_bps": 40000.0}
            engine._v92_session = SimpleNamespace(lapm=object(), stage="failed", link_report=lambda: report)
            engine._retrain_from_v92_phase3("V.92 digital modem sent Tone B during data")
            self.assertEqual([v for n, v in engine.events if n == "v92-session-ended"], [report])
        finally:
            engine.close()

    def test_retrains_from_v92_data_escalate_trn2u_dither_within_a_budget(self):
        # Astound reached data, rejected 44,000 with Tone B, and assigned 44,000 again after the retrain
        # (2026-11-22). Each retrain from data must raise the TRN2u dither one step, up to a per-call limit.
        from types import SimpleNamespace
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            seen = []
            import v90_analogue_caller_engine as ace
            ladder = ace._V92_RETRY_TRN2U_NOISE
            self.assertEqual(len(ladder), ace._V92_DATA_RETRAIN_LIMIT)
            self.assertLess(ladder[0], 0.004)                         # the first retry stays just below the rejected rate
            for expected in ladder:
                engine._v92_session = SimpleNamespace(lapm=object(), stage="failed")
                engine._retrain_from_v92_phase3("V.92 digital modem sent Tone B during data")
                self.assertFalse(engine._failed, engine.events[-3:])
                dither = [v for n, v in engine.events if n == "v92-retry-dither"][-1]
                seen.append(dither["trn2u_noise_to"])
                prepared = engine._v92_prepared_session
                if prepared is not None:
                    self.assertAlmostEqual(prepared._upstream_options["trn2u_noise"], expected)
            self.assertEqual(seen, list(ladder))
            # SimpleNamespace sessions have no link_report: nothing recorded, the retrain still runs.
            self.assertFalse([v for n, v in engine.events if n == "v92-session-ended"])
            self.assertEqual(engine._phase3_retrain_attempts, 0)        # Phase 3 recovery budget untouched
            engine._v92_session = SimpleNamespace(lapm=object(), stage="failed")
            engine._retrain_from_v92_phase3("V.92 digital modem sent Tone B during data")
            self.assertTrue(engine._failed)
            self.assertIn("data-mode retrain limit", str(engine.failed_reason))
        finally:
            engine.close()

    def test_a_timeout_answered_by_a_retrain_is_not_a_failure(self):
        # The DCE drops a V.90 call as soon as failed_reason is set. A Phase-3
        # timeout that started the 9.5.2.1 retrain must not report one, or the
        # call is hung up the moment the retrain begins (2026-11-21, Patton 3120).
        engine = self.make_engine()
        try:
            engine.events.append(("phase3-timeout", [{"signal": "handoff-retrain", "at": 1}]))
            engine.events.append(("phase3-retrain-started", {"at": 1}))
            self.assertFalse(engine._failed)
            self.assertIsNone(engine.failed_reason)
        finally:
            engine.close()

    def test_an_old_retrain_never_masks_a_later_terminal_failure(self):
        # Review #988: walk-down exhaustion and a failed retrain are terminal too.
        for name, value in (("phase4-rate-walkdown-exhausted", {"reason": "retry_limit"}),
                            ("phase3-retrain-failed", {"reason": "V.90 Phase-3 retrain limit reached"})):
            with self.subTest(name=name):
                engine = self.make_engine()
                try:
                    engine.events += [("phase3-timeout", [{"signal": "handoff-retrain", "at": 1}]),
                                      ("phase3-retrain-started", {"at": 1}), (name, value)]
                    engine._failed = True
                    self.assertIn(value["reason"], engine.failed_reason)
                finally:
                    engine.close()

    def test_a_failure_without_a_reason_event_still_reports_one(self):
        engine = self.make_engine()
        try:
            engine._failed = True
            self.assertEqual(engine.failed_reason, "V.90 analogue caller failed")
        finally:
            engine.close()

    def test_phase3_receives_the_round_trip_measured_in_phase2(self):
        engine = self.make_engine()
        try:
            engine._controller.rtde_samples = 5200
            self.assertEqual(engine._measured_round_trip_samples(), 5200)
            engine._controller.rtde_samples = None          # a rebuilt Phase 2 that did not re-measure
            self.assertEqual(engine._measured_round_trip_samples(), 5200)
        finally:
            engine.close()

    def test_missing_phase3_sd_retrains_once_then_fails_closed_without_tone_b(self):
        engine = self.make_engine()
        try:
            engine._controller.info0d = {
                "rate3429": 1, "v90_3429_upstream": 1,
            }
            ja = v90.build_ja_descriptor(
                N=0, LSP=1, LTP=1, SP=[0], TP=[0], H=[0] * 8,
                REF=[0] * 8, Ucodes=[])
            descriptor = v90.parse_ja_descriptor(ja)
            phase3 = V90AnalogueCallerPhase3(
                baud=3428.5714285714, ja_bits=ja, descriptor=descriptor)
            phase3.start(0)
            engine._phase3_controller = phase3
            engine._phase3_jd_descriptor = {"rate_mask": 1}
            engine._phase4_downstream_selection = {"drn": 1}

            # Drive the real Phase-3 1500 ms deadline through the production
            # engine timer. It must start, not discard, the analogue retrain.
            with patch.object(engine._clock, "tx_now",
                              return_value=phase3._deadline):
                engine._pump_timer()
            self.assertFalse(engine._failed)
            self.assertEqual(engine._phase3_retrain_attempts, 1)
            self.assertIsNone(engine._phase3_controller)
            self.assertIsNone(engine._phase3_jd_descriptor)
            self.assertIsNone(engine._phase4_downstream_selection)
            self.assertEqual(engine._controller.state,
                             engine._controller.WAIT_TONE_B)
            started = [value for name, value in engine.events
                       if name == "phase3-retrain-started"]
            self.assertEqual(len(started), 1)
            self.assertEqual(started[0]["reason"],
                             "V.90 Phase-3 recovery timer expired")

            # With no peer response, the separate 5 s local watchdog emits a
            # bounded retrain handoff; the production failure path reports a
            # safe terminal failure instead of waiting for the call watchdog.
            phase2_deadline = engine._controller._deadline_at
            with patch.object(engine._clock, "tx_now",
                              return_value=phase2_deadline):
                engine._pump_timer()
                engine._pump_tx_events()
            self.assertTrue(engine._failed)
            self.assertTrue(any(name == "phase2-failed"
                                for name, _ in engine.events))
        finally:
            engine.close()

    def test_after_v90_phase3_fails_the_retrain_selects_v34(self):
        # Neo-Vintage BBS, 2026-12-19: V.90 Phase 2 completed, Phase 3 got Jd and timed out, and the one retrain
        # chose V.90 again and failed the same way: NO CARRIER at 42 s. The same board connects V.34 31200. V.90
        # 9.2.2.1.9 lets the analogue modem choose V.34 in INFO1a; after V.90's Phase 3 failed, the retrain does.
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            ja = v90.build_ja_descriptor(
                N=0, LSP=1, LTP=1, SP=[0], TP=[0], H=[0] * 8,
                REF=[0] * 8, Ucodes=[])
            phase3 = V90AnalogueCallerPhase3(
                baud=3200.0, ja_bits=ja, descriptor=v90.parse_ja_descriptor(ja))
            phase3.start(0)
            engine._phase3_controller = phase3
            blocks = [{"max_rate": 0} for _ in range(5)]
            blocks.append({"hi_carrier": 0, "preemph": 0, "max_rate": 12})
            actions = [AnaloguePhase2Action(100, "info1a", 6),
                       AnaloguePhase2Action(None, "handoff-v90-phase3", 6,
                                            after="info1a-complete")]
            # The first Phase 2 on this line selects V.90 at 3429 (INFO0d bit 40 set).
            engine._controller.info1d = {"blocks": blocks}
            self.assertEqual(engine._prepare_v90_info1a(list(actions)), actions)

            with patch.object(engine._clock, "tx_now", return_value=phase3._deadline):
                engine._pump_timer()
            self.assertFalse(engine._failed)
            self.assertEqual(engine._phase3_retrain_attempts, 1)

            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            engine._controller.info1d = {"blocks": blocks}
            result = engine._prepare_v90_info1a(list(actions))
            self.assertEqual(result[0].value, 5)
            self.assertEqual(result[1].signal, "handoff-v34-answer-phase3")
            self.assertEqual(engine._controller.mode, 5)
            self.assertFalse(engine._failed)
            names = [name for name, _ in engine.events]
            self.assertIn("phase2-v34-after-v90-phase3-failure", names)
            self.assertEqual(names[-1], "phase2-v34-fallback-selected")
        finally:
            engine.close()

    def test_a_phase3_timeout_after_a_connect_retries_v90(self):
        # Codex 1539: a data-mode retrain whose Phase 3 times out keeps V.90; V.34 would drop the carried link.
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            ja = v90.build_ja_descriptor(
                N=0, LSP=1, LTP=1, SP=[0], TP=[0], H=[0] * 8,
                REF=[0] * 8, Ucodes=[])
            phase3 = V90AnalogueCallerPhase3(
                baud=3200.0, ja_bits=ja, descriptor=v90.parse_ja_descriptor(ja))
            phase3.start(0)
            engine._phase3_controller = phase3
            engine._was_connected = True
            with patch.object(engine._clock, "tx_now", return_value=phase3._deadline):
                engine._pump_timer()
            self.assertFalse(engine._v34_after_v90_phase3_failure)
            blocks = [{"max_rate": 0} for _ in range(5)]
            blocks.append({"hi_carrier": 0, "preemph": 0, "max_rate": 12})
            engine._controller.info0d = {"rate3429": 1, "v90_3429_upstream": 1}
            engine._controller.info1d = {"blocks": blocks}
            actions = [AnaloguePhase2Action(100, "info1a", 6),
                       AnaloguePhase2Action(None, "handoff-v90-phase3", 6,
                                            after="info1a-complete")]
            self.assertEqual(engine._prepare_v90_info1a(list(actions)), actions)
        finally:
            engine.close()

    def test_v90_rate_selection_obeys_info1d_and_info0d_bit_40(self):
        blocks = [{"max_rate": 0} for _ in range(6)]
        blocks[4] = {"hi_carrier": 0, "max_rate": 8}
        blocks[5] = {"hi_carrier": 0, "max_rate": 12}
        # 3429 has an INFO1d V.34 profile, but is not a V.90 upstream rate
        # unless INFO0d bit 40 advertises that capability.
        self.assertEqual(select_v90_analogue_symbol_rate(
            {"lo3200": 1}, {"v90_3429_upstream": 0},
            {"blocks": blocks}, 5), 4)
        self.assertEqual(select_v90_analogue_symbol_rate(
            {"rate3429": 1, "disallow3429": 1},
            {"v90_3429_upstream": 1}, {"blocks": blocks}, 5), 5)
        blocks[4] = {"max_rate": 0}
        self.assertIsNone(select_v90_analogue_symbol_rate(
            {"rate3429": 1, "disallow3429": 1},
            {"v90_3429_upstream": 0}, {"blocks": blocks}, 5))

    def test_v90_3000_upstream_uses_advertised_low_carrier_block(self):
        blocks = [{"max_rate": 0} for _ in range(6)]
        blocks[3] = {"hi_carrier": 0, "max_rate": 8}
        blocks[4] = {"hi_carrier": 0, "max_rate": 12}
        info0a = {"lo3000": 1, "lo3200": 1}
        info0d = {"v90_3429_upstream": 0}

        # A preference of 3000 selects that rate even when 3200 is offered;
        # an INFO1d carrier mismatch makes that rate ineligible.
        self.assertEqual(select_v90_analogue_symbol_rate(
            info0a, info0d, {"blocks": blocks}, 3), 3)
        self.assertEqual(select_v90_analogue_symbol_rate(
            info0a, info0d, {"blocks": blocks}, 4), 4)
        blocks[3]["hi_carrier"] = 1
        self.assertIsNone(select_v90_analogue_symbol_rate(
            info0a, info0d, {"blocks": blocks}, 3))







    def test_call13_profile_selects_v34_not_illegal_v90_3429_request(self):
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"v90_3429_upstream": 0}
            engine._controller.info1d = {
                "blocks": [{"max_rate": 0} for _ in range(5)]
                + [{"hi_carrier": 0, "preemph": 2, "max_rate": 12}],
            }
            actions = [AnaloguePhase2Action(100, "info1a", 6),
                       AnaloguePhase2Action(None, "handoff-v90-phase3", 6,
                                            after="info1a-complete")]
            result = engine._prepare_v90_info1a(actions)
            self.assertEqual(result[0].value, 5)
            self.assertEqual(result[1].signal, "handoff-v34-answer-phase3")
            self.assertEqual(result[1].value, 5)
            self.assertEqual(engine._controller.mode, 5)
            self.assertFalse(engine._failed)
            self.assertEqual(engine.events[-1][0], "phase2-v34-fallback-selected")
            decoded = v34_info.parse_info1a(engine._build_info1a(5))
            self.assertEqual(decoded["sym_ans"], 5)
            self.assertEqual(decoded["sym_call"], 5)
            self.assertEqual(decoded["max_rate"], 12)
        finally:
            engine.close()

    def test_v34_fallback_selects_lower_mutually_supported_block(self):
        blocks = [{"max_rate": 0} for _ in range(6)]
        blocks[4] = {"hi_carrier": 0, "max_rate": 8}
        blocks[5] = {"hi_carrier": 0, "max_rate": 12}
        self.assertEqual(select_v34_fallback_symbol_rate(
            {"lo3200": 1, "rate3429": 1, "allow3429": 1},
            {"blocks": blocks}, 5), 5)
        self.assertEqual(select_v34_fallback_symbol_rate(
            {"lo3200": 1, "rate3429": 0}, {"blocks": blocks}, 5), 4)
        self.assertIsNone(select_v34_fallback_symbol_rate(
            {"rate3429": 1, "allow3429": 0}, {"blocks": blocks}, 5))

    def test_v34_fallback_selects_a_symbol_rate_that_has_our_speeds(self):
        info0a = {"rate2743": 1, "rate2800": 1, "lo3000": 1, "lo3200": 1, "rate3429": 1, "allow3429": 1}
        def choice(offered, lowest, highest):
            return select_v34_fallback_symbol_rate(
                info0a, {"blocks": [{"hi_carrier": 0, "max_rate": n} for n in offered]}, 5, lowest, highest)
        everywhere = [9, 11, 11, 12, 13, 14]
        self.assertEqual(choice(everywhere, 2400, 33600), 5)
        self.assertEqual(choice(everywhere, 33600, 33600), 5)
        self.assertEqual(choice(everywhere, 2400, 2400), 0)
        self.assertEqual(choice([9, 11, 11, 12, 14, 0], 31200, 33600), 4)
        self.assertIsNone(choice([9, 11, 11, 12, 14, 0], 33600, 33600))      # 14 offered at 3200 baud is no 33600
        self.assertEqual(choice([1] * 6, 2400, 33600), 0)                     # 2400 bit/s exists at 2400 baud only

    def test_v34_fallback_names_nothing_above_28800_to_a_peer_without_1664_points(self):
        for info0d, limits, expected in (({"pts1664": 0}, {}, 12), ({"pts1664": 1}, {}, 14), ({}, {}, 14),
                                         ({"pts1664": 0}, {"v34_fallback_min_rate": 31200}, None)):
            with self.subTest(info0d=info0d, limits=limits):
                engine = self.make_engine(configured={**profile(), **limits})
                try:
                    engine._controller.info0d = {"v90_3429_upstream": 0, **info0d}
                    engine._controller.info1d = {"blocks": [{"max_rate": 0} for _ in range(5)]
                                                 + [{"hi_carrier": 0, "preemph": 0, "max_rate": 14}]}
                    actions = engine._prepare_v90_info1a([AnaloguePhase2Action(100, "info1a", 6)])
                    if expected is None:
                        self.assertEqual((actions, engine._failed), ([], True))
                        continue
                    self.assertEqual(v34_info.parse_info1a(engine._build_info1a(5))["max_rate"], expected)
                    with patch("v34_answer_modem.V34AnswerModem") as fallback:
                        engine._start_v34_fallback(5)
                    self.assertEqual(fallback.call_args.kwargs["data_rate"], expected * 2400)
                finally:
                    engine.close()

    def test_selected_v34_fallback_starts_answer_phase3_after_info1a(self):
        engine = self.make_engine()
        try:
            engine._controller.info0d = {"v90_3429_upstream": 0}
            blocks = [{"max_rate": 0} for _ in range(5)]
            blocks.append({"hi_carrier": 0, "preemph": 0, "max_rate": 12})
            engine._controller.info1d = {"blocks": blocks}
            actions = [AnaloguePhase2Action(100, "info1a", 6),
                       AnaloguePhase2Action(None, "handoff-v90-phase3", 6,
                                            after="info1a-complete")]
            engine._prepare_v90_info1a(actions)
            engine._renderer.handoffs.append(AnalogueTxHandoff(
                1000, "handoff-v34-answer-phase3", 5))
            engine._pump_tx_events()
            self.assertIsNone(engine._v34_fallback_engine,
                               "V.34 must not replace the renderer before INFO1a ends")
            engine._renderer.cursor = 1000
            engine._pump_tx_events()
            fallback = engine._v34_fallback_engine
            self.assertIsNotNone(fallback)
            self.assertEqual(fallback.answerer.stage,
                             "v90_v34_fallback_silence")
            self.assertEqual(max(map(abs, fallback.tx_samples(560)), default=0), 0)
            fallback.feed_pcm(bytes(320))
            fallback.tx_samples(1)  # drain the final 70-ms silence marker
            self.assertEqual(fallback.answerer.stage, "p3_tx")
            self.assertGreater(max(map(abs, fallback.tx_samples(160))), 0)
            self.assertTrue(any(name == "phase2-v34-fallback-started"
                                for name, _ in engine.events))
        finally:
            engine.close()

    def test_v34_fallback_gap_uses_pcm_wrapper_and_advances_receive_clock(self):
        class Fallback:
            def __init__(self):
                self.concealed = 0
                self.deadline = None
                self.pcm = b""

            def note_concealed_rx(self, count):
                self.concealed = count

            def set_rx_media_deadline(self, deadline):
                self.deadline = deadline

            def feed_pcm(self, pcm):
                self.pcm = pcm
                return b"decoded"

        engine = self.make_engine()
        try:
            fallback = Fallback()
            engine._v34_fallback_engine = fallback
            result = engine.feed_gap(160, "pcmu", {
                "packet_playout_deadline_monotonic": 100.0,
            })
            self.assertEqual(result, b"decoded")
            self.assertEqual(fallback.concealed, 160)
            self.assertEqual(fallback.deadline, 100.0)
            self.assertEqual(len(fallback.pcm), 320)
            self.assertEqual(engine._rx_at, 160)
        finally:
            engine.close()

    def test_engine_reduces_v90_upstream_rate_to_peer_supported_block(self):
        engine = self.make_engine()
        try:
            engine._profile["info0a_fields"]["lo3200"] = 1
            engine._controller.info0d = {"v90_3429_upstream": 0}
            blocks = [{"max_rate": 0} for _ in range(6)]
            blocks[4] = {"hi_carrier": 0, "max_rate": 8}
            blocks[5] = {"hi_carrier": 0, "max_rate": 12}
            engine._controller.info1d = {"blocks": blocks}
            actions = [AnaloguePhase2Action(100, "info1a", 6)]
            self.assertEqual(engine._prepare_v90_info1a(actions), actions)
            self.assertEqual(engine._profile_info1a_fields["analog_symbol_rate"], 4)
            self.assertEqual(engine.events[-1][0], "phase2-rate-selected")
        finally:
            engine.close()

    def test_requires_the_analogue_caller_pcm_role(self):
        with self.assertRaisesRegex(ValueError, "analogue-caller role"):
            V90AnalogueCallerPhase2Engine(
                role="digital-answerer",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu", profile=profile())
        with self.assertRaisesRegex(ValueError, "did not negotiate"):
            V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": 0},
                media_at=0, media_origin=100.0, law="pcmu", profile=profile())

    def test_phase2_transmitter_uses_selected_g711_law(self):
        for law in ("pcmu", "pcma"):
            with self.subTest(law=law):
                engine = self.make_engine(law)
                try:
                    samples = engine.tx_samples(160)
                    codewords = engine.tx_g711(160, law)
                    self.assertEqual(len(samples), 160)
                    self.assertEqual(len(codewords), 160)
                    self.assertEqual(engine.kind, "v90")
                    self.assertFalse(engine.connected)
                    self.assertEqual(engine.bit_rate, 0)
                finally:
                    engine.close()

    def test_phase1_silence_is_emitted_on_the_dce_sample_clock(self):
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=12000, media_origin=100.0, law="pcmu", profile=profile(),
            phase1_silence_samples=600)
        try:
            self.assertEqual(engine.tx_samples(600), [0] * 600)
            self.assertGreater(max(abs(x) for x in engine.tx_samples(160)), 0)
            self.assertEqual(engine._renderer.cursor, 12760)
        finally:
            engine.close()

    def test_raw_g711_receive_preserves_phase2_clocked_input(self):
        engine = self.make_engine("pcmu")
        try:
            received = engine.feed_g711(
                bytes([0xff]) * 160, "pcmu",
                {"packet_playout_deadline_monotonic": 100.0,
                 "payload_samples": 160})
            self.assertEqual(received, b"")
            self.assertEqual(engine._rx_at, 160)
            self.assertFalse(engine._failed)
        finally:
            engine.close()

    def test_gap_fails_startup_instead_of_inventing_timing(self):
        engine = self.make_engine("pcma")
        try:
            self.assertEqual(engine.feed_gap(
                160, "pcma", {"reason": "test"}), b"")
            self.assertTrue(engine._failed)
            self.assertEqual(engine.events[-1][0], "phase2-failed")
        finally:
            engine.close()

    def test_opt_in_phase2_gap_fill_advances_clock_through_bounded_silence(self):
        p = profile()
        p.update(phase2_rtp_gap_policy="fill_silence",
                 phase2_rtp_gap_max_samples=320)
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=p)
        try:
            engine.feed_gap(160, "pcmu", {
                "sequence": 12,
                "packet_playout_deadline_monotonic": 100.0,
            })
            self.assertFalse(engine._failed)
            self.assertEqual(engine._rx_at, 160)
            self.assertEqual(engine.events[-1][0], "phase2-rx-gap-filled")
            self.assertEqual(engine.events[-1][1]["samples"], 160)
        finally:
            engine.close()

    def test_opt_in_phase2_gap_fill_still_fails_above_bound(self):
        p = profile()
        p.update(phase2_rtp_gap_policy="fill_silence",
                 phase2_rtp_gap_max_samples=160)
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=p)
        try:
            engine.feed_gap(320, "pcmu", {"sequence": 12})
            self.assertTrue(engine._failed)
            self.assertEqual(engine.events[-1][0], "phase2-failed")
        finally:
            engine.close()

    def test_v92_data_gap_is_concealed_as_silence_up_to_the_limit(self):
        from types import SimpleNamespace
        import v90_analogue_caller_engine as engine_module
        for samples, conceals in ((160, True), (engine_module.DATA_GAP_FILL_MAX_SAMPLES + 160, False)):
            with self.subTest(samples=samples):
                engine = self.make_engine(configured=self.v92_profile())
                fed = []
                try:
                    engine._v92_session = SimpleNamespace(connected=True, lapm=SimpleNamespace(
                        v42_resolved=True, v42_lost=False))
                    engine._feed_v92 = lambda data: fed.append(bytes(data)) or b""
                    engine._start_phase3_retrain = lambda **kw: None
                    engine.feed_gap(samples, "pcmu", {
                        "sequence": 7, "packet_playout_deadline_monotonic": 100.0})
                    if conceals:
                        self.assertFalse(engine._failed)
                        self.assertEqual(fed, [bytes([0xff]) * samples])
                        self.assertEqual(engine.events[-1][0], "data-rx-gap-filled")
                    else:
                        # Longer than S10 in data: retrain from our side, keeping the TRN2u rung (2026-11-28).
                        self.assertFalse(engine._failed)
                        names = [n for n, _ in engine.events]
                        self.assertIn("v92-data-gap-retrain", names)
                        self.assertIn("v92-phase3-retrain", names)
                        self.assertNotIn("v92-retry-dither", names)
                        self.assertIsNone(engine._v92_session)
                finally:
                    engine.close()

    def test_a_v92_cpt_retrain_still_allows_one_phase2_retrain(self):
        # Astound answered our CPt-stall retrain and re-ran Phase 2, which then asked for its own retrain; the
        # single-recovery rule had already spent itself on the CPt retrain and ended the call (2026-11-20).
        from types import SimpleNamespace
        for cpt_retrains, phase2_before, allowed in ((1, 0, True), (0, 0, False), (1, 1, True), (1, 2, False)):
            with self.subTest(cpt_retrains=cpt_retrains, phase2_before=phase2_before):
                engine = self.make_engine(configured=self.v92_profile())
                try:
                    engine._controller.info0d = {"fields": "retained"}
                    engine._phase3_retrain_attempts = 1
                    engine._v92_cpt_retrains = cpt_retrains
                    engine._phase2_retrain_attempts = phase2_before
                    started = []
                    import v90_analogue_caller_engine as engine_module
                    original = engine_module.V90AnaloguePhase2Adapter.start_v90_retrain_initiation
                    engine_module.V90AnaloguePhase2Adapter.start_v90_retrain_initiation = (
                        lambda self, at, info0d: started.append(at) or [])
                    try:
                        engine._start_phase2_retrain(SimpleNamespace(signal="handoff-retrain-v90-phase2", at=0))
                    finally:
                        engine_module.V90AnaloguePhase2Adapter.start_v90_retrain_initiation = original
                    names = [name for name, _ in engine.events]
                    if allowed:
                        self.assertFalse(engine._failed, engine.events[-3:])
                        self.assertEqual(len(started), 1)
                        self.assertEqual(engine._phase2_retrain_attempts, phase2_before + 1)
                    else:
                        self.assertTrue(engine._failed)
                        self.assertIn("phase2-retrain-failed", names)
                finally:
                    engine.close()

    def test_v92_downstream_drn_comes_from_the_profile(self):
        from v90_analogue_caller_engine import prepare_v92_analogue_session
        configured = self.v92_profile()
        self.assertEqual(prepare_v92_analogue_session(configured, "pcmu")._drn_down, 2)
        configured["v92_downstream_drn"] = 22
        self.assertEqual(prepare_v92_analogue_session(configured, "pcmu")._drn_down, 22)
        for bad in (0, 23, True, 8.0):
            configured["v92_downstream_drn"] = bad
            with self.assertRaises(ValueError):
                prepare_v92_analogue_session(configured, "pcmu")

    def test_unacknowledged_v92_cpt_retrains_instead_of_failing(self):
        from types import SimpleNamespace
        from unittest import mock
        for retrain_requested in (True, False):
            with self.subTest(retrain_requested=retrain_requested):
                engine = self.make_engine(configured=self.v92_profile())
                try:
                    stalled = SimpleNamespace(
                        stage="failed", retrain_requested=retrain_requested,
                        events=[("v92-phase3-cpt-unacknowledged", {"cpt_frames": 16})],
                        feed=lambda samples: None, take_received=lambda: b"")
                    engine._v92_session = stalled
                    engine._v92_start_at = engine._v92_start_rx_at = engine._v92_tx_cursor = 0
                    engine.kind = "v92"
                    engine._rx_at = 160
                    with mock.patch.object(engine, "_start_phase3_retrain") as retrain:
                        engine._feed_v92(bytes([0xff]) * 160)
                    names = [name for name, _ in engine.events]
                    if retrain_requested:
                        self.assertFalse(engine._failed)
                        self.assertIsNone(engine._v92_session)
                        self.assertEqual(engine.kind, "v90")
                        self.assertIsNone(engine._v92_tx_cursor)
                        self.assertIsNotNone(engine._v92_prepared_session)
                        self.assertIsNot(engine._v92_prepared_session, stalled)
                        retrain.assert_called_once()
                        self.assertIn("v92-phase3-retrain", names)
                        self.assertEqual(engine._v92_cpt_retrains, 1)
                    else:
                        self.assertTrue(engine._failed)
                        retrain.assert_not_called()
                        self.assertEqual(names[-1], "v92-caller-failed")
                finally:
                    engine.close()

    def test_v92_gap_failure_distinguishes_observed_local_backlog(self):
        for context, expected, backlog in (
                ({"received_at": 10.0, "dequeued": 10.075},
                 "local RX backlog/overrun during V.92 analogue-caller data",
                 0.075),
                ({"received_at": 10.0, "dequeued": 10.010},
                 "RTP sample gap with loss location unknown during V.92 analogue-caller data",
                 0.010),
                ({}, "RTP sample gap with loss location unknown during V.92 analogue-caller data",
                 None)):
            with self.subTest(context=context):
                engine = self.make_engine(configured=self.v92_profile())
                try:
                    engine._v92_session = object()
                    engine.feed_gap(160, "pcmu", context)
                    self.assertEqual(engine.events[-1][0], "v92-caller-failed")
                    self.assertEqual(engine.events[-1][1]["reason"], expected)
                    if backlog is None:
                        self.assertIsNone(engine.events[-1][1]["rx_backlog_seconds"])
                    else:
                        self.assertAlmostEqual(
                            engine.events[-1][1]["rx_backlog_seconds"], backlog)
                finally:
                    engine.close()

    def test_phase2_clock_fit_overrides_remain_profile_scoped(self):
        default_engine = self.make_engine()
        try:
            self.assertEqual(default_engine._clock.low_delay_percentile, 15.0)
            self.assertEqual(default_engine._clock.max_rate_error, 0.002)
            self.assertEqual(default_engine._clock.anchors.maxlen, 64)
            self.assertEqual(default_engine._clock.min_fit_span_samples, 6400)
        finally:
            default_engine.close()
        p = profile()
        p.update(phase2_clock_low_delay_percentile=25,
                 phase2_clock_max_rate_error_ppm=25000,
                 phase2_clock_anchor_limit=128,
                 phase2_clock_min_fit_span_samples=12800)
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=p)
        try:
            self.assertEqual(engine._clock.low_delay_percentile, 25.0)
            self.assertAlmostEqual(engine._clock.max_rate_error, 0.025)
            self.assertEqual(engine._clock.anchors.maxlen, 128)
            self.assertEqual(engine._clock.min_fit_span_samples, 12800)
        finally:
            engine.close()

    def test_v92_caller_clock_tolerates_jitter_like_the_digital_side(self):
        # One jitter-bent fit used to end a V.92 call mid-data; the caller
        # now shares the digital side's V.92 defaults and overrides.
        cases = (({}, 80, 1),
                 ({"v92_pcm_upstream": True}, 40, 3),
                 ({"v92_pcm_upstream": True,
                   "phase2_clock_offset_step_samples": 80,
                   "phase2_clock_violation_epochs": 1}, 80, 1))
        for overrides, step, epochs in cases:
            with self.subTest(overrides=overrides):
                p = profile()
                p.update(overrides)
                engine = V90AnalogueCallerPhase2Engine(
                    role="analogue-caller",
                    negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                    media_at=0, media_origin=100.0, law="pcmu", profile=p)
                try:
                    self.assertEqual(engine._clock.offset_step_samples, step)
                    self.assertEqual(engine._clock.violation_epochs, epochs)
                finally:
                    engine.close()
        p = profile()
        p["phase2_clock_violation_epochs"] = 0
        with self.assertRaises(ValueError):
            V90AnalogueCallerPhase2Engine(
                role="analogue-caller",
                negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                media_at=0, media_origin=100.0, law="pcmu", profile=p)


    def test_factory_binds_the_profile_and_law(self):
        factory = build_v90_analogue_caller_engine(
            law="pcmu", profile=profile())
        engine = factory(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0)
        try:
            self.assertEqual(engine.law, "pcmu")
        finally:
            engine.close()

    def test_peer_recovery_route_defaults_on_and_can_be_disabled(self):
        default_engine = self.make_engine()
        try:
            # V.90 9.2.2.1.6: the L2-echo window is a ceiling; a path with no echo advances when it ends.
            self.assertEqual(default_engine._controller.late_l2_echo_policy,
                             "advance-after-window")
            self.assertTrue(
                default_engine._controller.accept_early_peer_recovery)
        finally:
            default_engine.close()
        configured = profile()
        configured["phase2_accept_early_peer_recovery"] = False
        disabled = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=configured)
        try:
            self.assertFalse(disabled._controller.accept_early_peer_recovery)
        finally:
            disabled.close()
        configured = profile()
        configured["phase2_late_l2_echo_policy"] = "continue"
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=configured)
        try:
            self.assertEqual(engine._controller.late_l2_echo_policy, "continue")
        finally:
            engine.close()

    def test_early_peer_recovery_profile_can_override_default(self):
        configured = profile()
        configured.update(phase2_late_l2_echo_policy="bounded",
                          phase2_late_l2_echo_max_samples=20000)
        options = {"v90_analogue_caller": configured}
        self.assertTrue(install_v90_analogue_caller(
            options, tx_role="originate", law="pcmu"))
        engine = options["v90_engine_factory"](
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0)
        try:
            self.assertTrue(engine._controller.accept_early_peer_recovery)
        finally:
            engine.close()

        configured["phase2_accept_early_peer_recovery"] = False
        options = {"v90_analogue_caller": configured}
        self.assertTrue(install_v90_analogue_caller(
            options, tx_role="originate", law="pcmu"))
        disabled = options["v90_engine_factory"](
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0)
        try:
            self.assertFalse(disabled._controller.accept_early_peer_recovery)
        finally:
            disabled.close()

        configured["phase2_accept_early_peer_recovery"] = 1
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            install_v90_analogue_caller(
                {"v90_analogue_caller": configured},
                tx_role="originate", law="pcmu")

    def test_info1d_timeout_retrain_is_profile_opt_in(self):
        configured = profile()
        configured["phase2_info1d_timeout_retrain"] = True
        options = {"v90_analogue_caller": configured}
        self.assertTrue(install_v90_analogue_caller(
            options, tx_role="originate", law="pcmu"))
        engine = options["v90_engine_factory"](
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0)
        try:
            self.assertTrue(engine._controller.info1d_timeout_retrain)
            self.assertFalse(engine._failed)
        finally:
            engine.close()

        configured["phase2_info1d_timeout_retrain"] = 1
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            install_v90_analogue_caller(
                {"v90_analogue_caller": configured},
                tx_role="originate", law="pcmu")

    def test_dce_profile_factory_accepts_bounded_echo_policy(self):
        configured = profile()
        configured.update(phase2_late_l2_echo_policy="bounded",
                          phase2_late_l2_echo_max_samples=20000)
        options = {"v90_analogue_caller": configured}
        self.assertTrue(install_v90_analogue_caller(
            options, tx_role="originate", law="pcmu"))
        self.assertIn("v90_engine_factory", options)

        configured = profile()
        configured.update(phase2_late_l2_echo_policy="bounded",
                          phase2_late_l2_echo_max_samples=20000)
        engine = V90AnalogueCallerPhase2Engine(
            role="analogue-caller",
            negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
            media_at=0, media_origin=100.0, law="pcmu", profile=configured)
        try:
            self.assertEqual(engine._controller.late_l2_echo_policy, "bounded")
            self.assertEqual(engine._controller.late_l2_echo_max_samples, 20000)
        finally:
            engine.close()

    def test_dce_profile_factory_accepts_advance_after_window_policy(self):
        configured = profile()
        configured["phase2_late_l2_echo_policy"] = "advance-after-window"
        options = {"v90_analogue_caller": configured}
        self.assertTrue(install_v90_analogue_caller(
            options, tx_role="originate", law="pcmu"))
        self.assertIn("v90_engine_factory", options)

    def _advance_to_phase3_handoff(self, engine, at=0, preemph=0):
        engine._controller.state = engine._controller.COMPLETE
        engine._controller.mode = 6
        engine._controller.info1d = {
            "blocks": [{"hi_carrier": 0, "preemph": preemph} for _ in range(6)]}
        engine._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
        engine._renderer._completion["info1a-complete"] = at
        engine._renderer.cursor = at
        engine._tx_media = at
        engine._renderer._events.clear()
        engine._renderer._mode = "silence"
        engine._renderer._array = None
        engine._maybe_start_phase3()

    def test_info1d_preemphasis_shapes_the_phase3_upstream(self):
        # Review #992: a nonzero INFO1d pre-emphasis index used to be ignored.
        flat, shaped = self.make_engine(), self.make_engine()
        try:
            self._advance_to_phase3_handoff(flat, at=1600)
            self._advance_to_phase3_handoff(shaped, at=1600, preemph=4)
            self.assertIsNone(flat._phase3_tx.preemphasis)
            self.assertIsNotNone(shaped._phase3_tx.preemphasis)
            start = [v for n, v in shaped.events if n == "phase3-start"][-1]
            self.assertEqual(start["preemphasis_index"], 4)
            a, b = flat.tx_samples(2400), shaped.tx_samples(2400)
            self.assertEqual(a[:560], b[:560])                   # the 70 ms silence is untouched
            self.assertNotEqual(a[600:], b[600:])                # S/S-bar/PP are filtered
            self.assertIsNotNone(shaped._upstream_preemphasis(shaped._phase3_baud,
                                                              shaped._phase3_carrier))
        finally:
            flat.close(); shaped.close()

    def test_phase3_uses_one_level_dil_and_preserves_the_70ms_silence(self):
        engine = self.make_engine()
        try:
            self._advance_to_phase3_handoff(engine, at=1600)
            self.assertEqual(engine._phase3_start_at, 1600)
            self.assertEqual(len(engine._phase3_expected_dil), 768)
            self.assertEqual(engine._phase3_ja_descriptor["N"], 1)
            self.assertEqual(engine._phase3_ja_descriptor["Ucodes"], [0])
            self.assertEqual(engine._phase3_ja_descriptor["TP"], [0])
            pcm = engine.tx_samples(800)
            self.assertEqual(pcm[:560], [0] * 560)
            self.assertGreater(max(abs(sample) for sample in pcm[560:]), 1)
            self.assertFalse(engine.connected)
        finally:
            engine.close()

    def test_phase4_cp_rate_uses_jd_mask_and_profile_cap(self):
        for mask, cap, expected in (
                ((1 << 22) - 1, 22, 22),
                (1 << 9, 22, 10),
                ((1 << 22) - 1, 7, 7),
                ((1 << 22) - 1, 22, 22)):
            with self.subTest(mask=mask, cap=cap):
                engine = self.make_engine(configured={
                    **profile(), "phase4_downstream_drn_cap": cap})
                try:
                    self._advance_to_phase3_handoff(engine, at=0)
                    engine._phase3_jd_descriptor = {"rate_mask": mask}
                    engine._start_phase4(0)
                    self.assertFalse(engine._failed)
                    self.assertEqual(
                        engine._phase4_controller.cp_profile["drn"], expected)
                    self.assertEqual(
                        engine._phase4_downstream_selection["drn"], expected)
                finally:
                    engine.close()

    def test_phase4_exact_drn_pin_is_explicit_and_must_be_advertised(self):
        pinned = self.make_engine(configured={
            **profile(), "phase4_downstream_drn_pin": 7})
        try:
            self._advance_to_phase3_handoff(pinned, at=0)
            pinned._phase3_jd_descriptor = {"rate_mask": (1 << 22) - 1}
            pinned._start_phase4(0)
            self.assertEqual(pinned._phase4_controller.cp_profile["drn"], 7)
            self.assertEqual(pinned._phase4_downstream_selection["pinned_drn"], 7)
            self.assertTrue(pinned._phase4_downstream_selection["requested_pin_met"])
        finally:
            pinned.close()

        for mask, expected_reason in ((0b1, "absent from Jd"),):
            engine = self.make_engine(configured={
                **profile(), "phase4_downstream_drn_pin": 7})
            try:
                self._advance_to_phase3_handoff(engine, at=0)
                engine._phase3_jd_descriptor = {"rate_mask": mask}
                engine._start_phase4(0)
                self.assertTrue(engine._failed)
                self.assertIsNone(engine._phase4_controller)
                self.assertIn(expected_reason, engine.events[-1][1]["reason"])
            finally:
                engine.close()

        missing = self.make_engine()
        try:
            self._advance_to_phase3_handoff(missing, at=0)
            missing._phase3_jd_descriptor = None
            missing._start_phase4(0)
            self.assertTrue(missing._failed)
            self.assertIsNone(missing._phase4_controller)
            self.assertIn("missing CRC-valid Jd",
                          missing.events[-1][1]["reason"])
        finally:
            missing.close()

    def test_phase4_invalid_or_disjoint_jd_mask_fails_closed_without_exception(self):
        engine = self.make_engine(configured={
            **profile(), "phase4_downstream_drn_cap": 5})
        try:
            self._advance_to_phase3_handoff(engine, at=0)
            engine._phase3_jd_descriptor = {"rate_mask": 1 << 10}
            engine._start_phase4(0)
            self.assertTrue(engine._failed)
            self.assertIsNone(engine._phase4_controller)
            self.assertEqual(engine.events[-1][0], "phase4-rate-rejected")
        finally:
            engine.close()

    def test_phase4_timeout_does_not_impersonate_b1d_failure(self):
        engine = self.make_engine()
        try:
            engine._phase4_timeout_at = 0
            with patch.object(engine, "_try_phase4_rate_stepdown",
                              return_value=True) as stepdown:
                engine._pump_timer()
            stepdown.assert_not_called()
            self.assertTrue(engine._failed)
            self.assertEqual(engine.events[-1][0], "phase4-timeout")
        finally:
            engine.close()

    def test_phase4_training_bound_stops_once_phase4_is_in_data(self):
        # 9.4.2 bounds the training; LAPM's establishment has its own window (2600.network, 2026-11-23: the bound
        # fired 18.4 s after Phase 4 start while LAPM was still inside its establish window).
        engine = self.make_engine()
        try:
            engine._phase4_timeout_at = 0
            with patch.object(type(engine), "phase4_state", new_callable=PropertyMock,
                              return_value="data"):
                engine._pump_timer()
            self.assertFalse(engine._failed)
            self.assertIsNone(engine._phase4_timeout_at)
            self.assertNotIn("phase4-timeout", [name for name, _ in engine.events])
        finally:
            engine.close()

    def test_phase3_receiver_gets_exact_raw_g711_after_handoff(self):
        engine = self.make_engine("pcma")
        try:
            self._advance_to_phase3_handoff(engine, at=80)
            engine._clock.observe(0, {
                "packet_playout_deadline_monotonic": 100.0,
                "payload_samples": 160,
            })
            session = Mock()
            session.feed_downstream_g711.return_value = []
            engine._phase3_session = session
            payload = bytes(range(160))
            engine._rx_at = len(payload)
            engine._feed_phase3(payload)
            received, keywords = session.feed_downstream_g711.call_args
            self.assertEqual(received[0], payload[80:])
            self.assertEqual(keywords["at"], 80)
        finally:
            engine.close()

    def test_phase3_dil_length_rejects_invalid_profile_values(self):
        for value in (-6, 5, 774, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                V90AnalogueCallerPhase2Engine(
                    role="analogue-caller",
                    negotiation={"pcm_negotiated_bits": V8_PCM_ANALOG},
                    media_at=0, media_origin=100.0, law="pcmu",
                    profile={**profile(), "dil_codewords": value})


if __name__ == "__main__":
    unittest.main()
