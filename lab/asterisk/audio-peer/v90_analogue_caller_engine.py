"""Production-DCE adapter for opt-in V.90 analogue-caller startup and data.

The explicit caller profile drives Phase 2/3/4 through the production media
surface. It reports CONNECT only after B1d and LAPM qualify; a paired full-DCE
path is still under qualification.
"""

from __future__ import annotations

import os
import traceback
from dataclasses import replace
import threading

import numpy as np

from g711 import (LAWS, alaw_to_linear, linear_to_alaw, linear_to_ulaw,
                  ulaw_to_linear)
from v8 import V8_PCM_ANALOG, V8_PROTOCOL_LAPM_V42
from v34_call import probing_signal
from v90_analogue_caller_phase2 import V90AnalogueCallerPhase2
from v90_analogue_phase2_rx import V90AnaloguePhase2Adapter
from v90_analogue_phase2_tx import V90AnaloguePhase2Transmitter
from v90_analogue_caller_phase3 import V90AnalogueCallerPhase3
from v90_analogue_downstream_rx import V90AnalogueDownstreamPhase3Receiver
from v90_analogue_phase3_session import V90AnaloguePhase3Session
from v90_analogue_phase3_tx import V90AnaloguePhase3Transmitter
from v90_analogue_phase4 import (V90AnaloguePhase4Controller,
                                 V90AnaloguePhase4MediaTx)
from v90_media_clock import RtpMediaClock

# V.90 Phase-2 restarts per call. One meant a single unlucky Phase 2 and its retry ended the call (Astound over our SIP trunk,
# 2026-11-24, tone B lost twice with only 2-packet gaps); the connect timeout still bounds the whole attempt.
PHASE2_RETRAIN_MAX = 2
# V.90 9.2.2.1.6: the analogue modem receives the local echo of its L2 "for a period of time not to exceed 550 ms plus a
# round-trip delay", then sends Tone A. The window is a ceiling, not a requirement to hear an echo: a digital path with no
# hybrid near us returns none. Requiring the echo ("fail") left us silent after L2 until the peer gave up (Neo-Vintage,
# 2026-12-19: RTT 584 ms, no L2 echo, three Phase-2 attempts each stalled after our probes).
DEFAULT_LATE_L2_ECHO_POLICY = "advance-after-window"
import v90_info_reference as v90
import v34_tx
import v34_info
import v34_negotiation
from v90_cp import downstream_rate
from v90_dil import dil_codewords_match, dil_g711_codewords
from v90_mp_policy import select_downstream_drn_from_jd


# Data-mode retrains the digital modem may start per call, and the TRN2u dither ladder each one climbs: a doubling
# search from a small dither, so a rejected rate is retried just below it rather than far below. With the PCM-upstream
# scale fixed (313c4c5b) Astound carried 40,000 with no dither, rejected 44,000, and the old first step (0.004) dropped
# a retrain straight to 30,667 (2026-11-27). The limit bounds the search; it is not where it stops.
_V92_DATA_RETRAIN_LIMIT = 5
_V90_DATA_RETRAIN_LIMIT = 3
_TRAINING_RESTART_EVENTS = frozenset(("phase3-retrain-started", "v92-rate-ru-start"))
_V92_RETRY_TRN2U_NOISE = (0.001, 0.002, 0.004, 0.008, 0.015)

_PROBE_PEAK_LIMIT = 32000.0   # below 16-bit full scale, which both G.711 laws reach


def resolve_probe_rms(value, nominal_peak: float) -> float:
    """The L2 probe RMS a profile asks for; L1 is sent at twice it (+6 dB).

    ``"nominal"`` sends L2 at the same continuous-tone power as Tone A
    (nominal_peak / sqrt 2), the V.34 10.1.2.4 relationship. A fixed 300 left L2
    9 dB under Tone A and a Patton 3120 never sent Sd; at nominal it did
    (review #990, 2026-11-21). A number is kept as an explicit override. Either
    way the actual L1 waveform must stay clear of clipping.
    """
    if value == "nominal":
        rms = float(nominal_peak) / np.sqrt(2.0)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        rms = float(value)
    else:
        raise ValueError("probe_rms must be a positive number or \"nominal\"")
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("probe_rms must be finite and positive")
    peak = float(np.max(np.abs(probing_signal(.160, rms * 2.0))))
    if peak > _PROBE_PEAK_LIMIT:
        raise ValueError(f"probe_rms {rms:.0f} drives L1 to {peak:.0f}, past the {_PROBE_PEAK_LIMIT:.0f} headroom")
    return rms


FS = 8000
_PHASE4_RATE_FALLBACK_MAX_RETRIES = 3
_PHASE4_RATE_FALLBACK_BUDGET_SAMPLES = 90 * FS
_DEFAULT_CP_COMMON = {
    "drn": 7,
    "selectors": (0, 1, 2, 0, 1, 2),
    "tx_masks": (tuple(range(128)),) * 3,
    "spectral_sign_bits": 0,
}
_DEFAULT_CP_PROFILE = {
    # Every upstream rate our transmitter has (4800..33600); the peer's MP picks the maximum. 0x1081 (4800,
    # 21600, 33600 only) came from a test fixture and held a Patton 3120 (MP max 28800) at 21600 (2026-11-22).
    "analog_rate_mask": 0x1FFF, "codec_masks": None,
    "lookahead": 1, "gain_q13": 0x4000,
    "shape_q6": (0x10, -16, 0x08, -24), **_DEFAULT_CP_COMMON,
}
_DECODERS = {"pcmu": ulaw_to_linear, "pcma": alaw_to_linear}
_ENCODERS = {"pcmu": linear_to_ulaw, "pcma": linear_to_alaw}
_SILENCE = {"pcmu": 0xff, "pcma": 0xd5}
# Longest RTP gap concealed as silence once data flows: 1.4 s, a modem's default S10 carrier-loss time and the V.92
# downstream erasure limit. The data receivers ride it out and LAPM retransmits (T401 is at least 1.5 s); Phase 2
# stays fail-closed unless its own policy says otherwise. A 400 ms ZeroTier outage ended a relay call at 300 ms
# (2026-11-19); a WAN relay path has seen 0.4-3.8 s ones.
DATA_GAP_FILL_MAX_SAMPLES = 11200


class _ToneBDetector:
    """Tone B (1200 Hz) for > 50 ms: three 160-sample blocks dominated by it, as V92AnalogueSession._tone_b_heard."""
    HZ, BLOCK, BLOCKS, SHARE, MIN_RMS = 1200.0, 160, 3, 0.8, 100.0

    def __init__(self) -> None:
        n = np.arange(self.BLOCK)
        self._ref = np.exp(-2j * np.pi * self.HZ * n / 8000.0)
        self.reset()

    def reset(self) -> None:
        self._pending = np.zeros(0)
        self._run = 0

    def heard(self, x: np.ndarray) -> bool:
        x = np.asarray(x, dtype=float)
        self._pending = np.concatenate((self._pending, x)) if len(self._pending) else x
        while len(self._pending) >= self.BLOCK:
            seg, self._pending = self._pending[:self.BLOCK], self._pending[self.BLOCK:]
            power = float(seg.dot(seg)) / self.BLOCK
            if (power >= self.MIN_RMS ** 2
                    and 2.0 * abs(self._ref.dot(seg)) ** 2 / self.BLOCK ** 2 >= self.SHARE * power):
                self._run += 1
                if self._run >= self.BLOCKS:
                    self._pending = np.zeros(0)
                    return True
            else:
                self._run = 0
        return False


def prepare_v92_analogue_session(profile: dict, law: str):
    """Load and construct opt-in V.92 caller state before real-time media."""
    import v92_info  # noqa: F401 -- INFO0a/INFO1a support is used by this profile
    from v92_analogue_session import V92AnalogueSession
    from v92_qualification_helpers import lapm_detect_required  # noqa: F401

    # The digital-to-analogue rate we request in CPu: (drn + 20) * 8000/6, up to DRN 22 (56,000); the
    # constellations come from v92_phase4_controller.downstream_cpu_constellations. 2 (29,333) was the
    # bring-up default.
    drn_down = profile.get("v92_downstream_drn", 2)
    if isinstance(drn_down, bool) or not isinstance(drn_down, int) or not 1 <= drn_down <= 22:
        raise ValueError("v92_downstream_drn must be an integer in 1..22")
    # LU (V.92 3.8): the TRN1u/TRN2u level, "the desired data mode transmit power"; the digital modem's G = 1/LU makes
    # the data power follow it. In this 16-bit scale 1000 is about -24 dBm0; V.92 Table 6 uses 1000 for -12 dBm0 on
    # the 14-bit u-law scale, where ours is about 3990 (2026-11-27).
    lu = profile.get("v92_lu", 1000.0)
    if isinstance(lu, bool) or not isinstance(lu, (int, float)) or not 100.0 <= float(lu) <= 8000.0:
        raise ValueError("v92_lu must be a number in 100..8000")
    return V92AnalogueSession(
        law=law,
        lu=float(lu),
        drn_down=drn_down,
        dil_ucodes=tuple(profile.get("v92_dil_ucodes", ())),
        fractional_tx_timing=bool(profile.get("v92_fractional_tx_timing", False)),
        enable_fast_parameter_exchange=bool(
            profile.get("v92_fast_parameter_exchange", False)),
        # Answer a digital modem's rate renegotiation (Rd, clause 9.8): Astound's server starts one about 3.6 s into
        # data, and a caller that ignores it reads TRN2d as data and loses the link (calls 4 and 5, 2026-11-19).
        enable_rate_renegotiation=bool(profile.get("v92_rate_renegotiation", False)),
        # Lab options for a digital modem that rates our upstream too high (v92_phase4_controller.analogue_side).
        trn2u_noise=float(profile.get("v92_trn2u_noise", 0.0)),
        pad_aware_upstream=bool(profile.get("v92_pad_aware_upstream", False)),
        upstream_landing_margin=float(profile.get("v92_upstream_landing_margin", 0.0)),
        # Strip the runs of marks Astound inserts into a 56000 downstream (v92_analogue_session.DownstreamMarkFill).
        downstream_mark_fill=profile.get("v92_downstream_mark_fill", False),
        # The negotiated V.8 protocol mask is not known until Phase 2. Set the
        # final LAPM detection policy on this unused session at handoff.
        lapm_detect=True,
        v42bis_compression=profile.get("v92_v42bis_compression"),
        v42_compression_recovery=bool(
            profile.get("v92_v42_compression_recovery", False)))


def _omit_ucode_zero(masks, *, field_name: str):
    """Return CP/CPt masks with Ucode 0 removed from every constellation."""
    if masks is None:
        return None
    filtered = tuple(tuple(value for value in mask if value != 0)
                     for mask in masks)
    if any(not mask for mask in filtered):
        raise ValueError(
            f"phase4_omit_ucode0 leaves an empty {field_name} constellation")
    return filtered


def _write_test_phase3_marker(role: str, media_sample: int) -> None:
    """Emit an opt-in filesystem marker for phase-targeted lab impairment."""
    path = os.environ.get("EL_MODEM_TEST_PHASE3_MARKER")
    if not path:
        return
    try:
        from pathlib import Path
        import time
        Path(path).write_text(f"{role} {time.monotonic():.9f} {media_sample}\n")
    except OSError:
        # Test diagnostics must not change modem behavior.
        pass


def _phase_failure_detail(exc: Exception) -> str:
    detail = str(exc)
    if os.environ.get("V90_DEBUG_TRACEBACK") == "1":
        detail += "\n" + traceback.format_exc()
    return detail


def select_v90_analogue_symbol_rate(info0a: dict, info0d: dict, info1d: dict,
                                    preferred_index: int) -> int | None:
    """Return the highest V.90 upstream rate no higher than the preference.

    INFO1d's projected-rate block must be nonzero and the selected carrier
    must be advertised in the local INFO0a. The 3429-symbol/s rate additionally
    requires INFO0a bit 19 set (raw ``disallow3429`` key) and INFO0d bit 40.
    Indices 3, 4 and 5 represent 3000, 3200 and 3429 symbols/s respectively.
    """
    if (isinstance(preferred_index, bool)
            or not isinstance(preferred_index, int)
            or not 3 <= preferred_index <= 5):
        return None
    if (not isinstance(info0a, dict) or not isinstance(info0d, dict)
            or not isinstance(info1d, dict)):
        return None
    blocks = info1d.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 6:
        return None
    v90_3429 = info0d.get("v90_3429_upstream")
    if isinstance(v90_3429, bool) or v90_3429 not in (0, 1):
        return None
    for index in range(preferred_index, 2, -1):
        block = blocks[index]
        if not isinstance(block, dict):
            continue
        maximum = block.get("max_rate")
        if (isinstance(maximum, bool) or not isinstance(maximum, int)
                or maximum <= 0):
            continue
        carrier = block.get("hi_carrier")
        if isinstance(carrier, bool) or carrier not in (0, 1):
            continue
        if index == 3 and info0a.get("hi3000" if carrier else "lo3000") != 1:
            continue
        if index == 4 and info0a.get("hi3200" if carrier else "lo3200") != 1:
            continue
        if index == 5 and (v90_3429 != 1
                           or info0a.get("rate3429") != 1
                           or info0a.get("disallow3429") != 1):
            continue
        return index
    return None


def select_v34_fallback_symbol_rate(info0a: dict, info1d: dict,
                                    preferred_index: int, lowest: int = 2400,
                                    highest: int = 33600) -> int | None:
    """Select a V.34-compatible upstream profile when V.90 cannot be used.

    ``lowest``/``highest`` are the data rates (bit/s) this modem is limited to: a symbol rate has to have one of
    them within what the peer's INFO1d block offers (33600 exists at 3429 baud only, 2400 at 2400 baud only).

    Unlike V.90, V.34 3429 baud does not depend on INFO0d bit 40. It still
    requires the analogue modem's INFO0a permission (raw bit 19) and a
    nonzero peer INFO1d offer for the selected carrier/rate block.
    """
    if (isinstance(preferred_index, bool) or not isinstance(preferred_index, int)
            or not 0 <= preferred_index <= 5 or not isinstance(info0a, dict)
            or not isinstance(info1d, dict)):
        return None
    blocks = info1d.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 6:
        return None
    for index in range(preferred_index, -1, -1):
        block = blocks[index]
        if not isinstance(block, dict):
            continue
        maximum = block.get("max_rate")
        carrier = block.get("hi_carrier", 0)
        if (isinstance(maximum, bool) or not isinstance(maximum, int)
                or maximum <= 0 or isinstance(carrier, bool)
                or carrier not in (0, 1)):
            continue
        if not any(lowest <= n * 2400 <= highest and n <= maximum
                   for n in v34_negotiation.rates_at(v34_tx.SYMBOL_RATES[index])):
            continue
        supported = (
            index == 0
            or (index == 1 and info0a.get("rate2743") == 1)
            or (index == 2 and info0a.get("rate2800") == 1)
            or (index == 3 and info0a.get("hi3000" if carrier else "lo3000") == 1)
            or (index == 4 and info0a.get("hi3200" if carrier else "lo3200") == 1)
            or (index == 5 and info0a.get("rate3429") == 1
                and info0a.get("allow3429", info0a.get("disallow3429", 0)) == 1)
        )
        if supported:
            return index
    return None


class V90AnalogueCallerPhase2Engine:
    """Run V.90 analogue-caller startup and data under the production DCE API.

    The profile makes the transmitted INFO0a capabilities and signal levels
    explicit. It joins the caller Phase 3 state machine to exact downstream
    G.711 codewords and sample-timed V.34 waveform responses. It does not claim
    CONNECT or pass DTE payload until caller Phase 4 has qualified B1d and LAPM.
    """

    kind = "v90"

    @property
    def supports_v42(self) -> bool:
        """Expose the V.34 fallback's V.42 capability to the DCE.

        Native V.90 Phase 4 owns its LAPM link. Once Phase 2 falls back to
        V.34, however, the ordinary DCE V.42 manager must start and qualify
        the fallback modem's link using the user's configured policy.
        """
        fallback = self._v34_fallback_engine
        if self._v92_session is not None:
            return True
        return bool(fallback is not None
                    and getattr(fallback, "supports_v42", True))

    @property
    def v42_managed_by_engine(self) -> bool:
        # Pure V.90 Phase 4 owns LAPM. V.34 fallback delegates it to the DCE.
        return self._v34_fallback_engine is None

    @property
    def v42_calling_party(self) -> bool:
        # The calling DCE (the V.8 CM sender) is the LAPM originator, on the V.90/V.92 path and on a V.34 fallback
        # alike. Taking the role from the fallback's V.34 *answer* carrier role (V.90 §9.2.2.1.9) made this side the
        # LAPM answerer; Astound's server, also an answerer, then idled flags for 5 s while we waited, and LAPM never
        # came up (2026-11-21, astound-cpdfix: our V.34 receive was perfect, 3,000 flags/s, and nobody sent XID).
        return True

    def start_v42(self, *args, **kwargs) -> None:
        fallback = self._v34_fallback_engine
        if fallback is None:
            raise RuntimeError("V.90 Phase 4 manages its own LAPM link")
        if getattr(self, "call_measurements", None) is not None:
            fallback.call_measurements = self.call_measurements
        fallback.start_v42(*args, **kwargs)

    @property
    def _v42(self):
        fallback = self._v34_fallback_engine
        if fallback is not None:
            return getattr(fallback, "_v42", None)
        if self._v92_session is not None:
            return self._v92_session.lapm
        phase4 = self._phase4_controller
        link = None if phase4 is None else (phase4.lapm or getattr(phase4, "carried_lapm", None))
        # During a retrain from data the V.42 link is carried, not attached to any Phase 4 yet.
        link = link or self._v90_carried_lapm or self._v92_carried_lapm
        return None if link is None else getattr(link, "_v42", None)

    def __init__(self, *, role: str, negotiation: dict, media_at: int,
                 media_origin: float, law: str, profile: dict,
                 phase1_silence_samples: int = 0,
                 v92_prepared_session=None,
                 v92_prepare_error: str | None = None):
        if role != "analogue-caller":
            raise ValueError("caller engine requires the analogue-caller role")
        if int(negotiation.get("pcm_negotiated_bits", 0)) != V8_PCM_ANALOG:
            raise ValueError("V.8 did not negotiate the analogue PCM role")
        law = str(law).lower()
        if law not in _DECODERS:
            raise ValueError("law must be pcmu or pcma")
        if not isinstance(profile, dict):
            raise TypeError("caller Phase 2 profile must be a mapping")
        omit_ucode0 = profile.get("phase4_omit_ucode0", False)
        if not isinstance(omit_ucode0, bool):
            raise ValueError("phase4_omit_ucode0 must be a boolean")
        cp_omit_ucode0 = profile.get("phase4_cp_omit_ucode0", False)
        if not isinstance(cp_omit_ucode0, bool):
            raise ValueError("phase4_cp_omit_ucode0 must be a boolean")
        if (isinstance(phase1_silence_samples, bool)
                or not isinstance(phase1_silence_samples, int)
                or not 0 <= phase1_silence_samples <= FS):
            raise ValueError("Phase 1 silence must be an integer sample count in 0..8000")
        required = {"info0a_fields", "info1a_fields", "nominal_peak", "probe_rms"}
        missing = required - set(profile)
        if missing:
            raise ValueError("caller Phase 2 profile missing: "
                             + ", ".join(sorted(missing)))
        if not isinstance(profile["info0a_fields"], dict):
            raise TypeError("info0a_fields must be a mapping")
        if not isinstance(profile["info1a_fields"], dict):
            raise TypeError("info1a_fields must be a mapping")
        if not bool(profile.get("prefer_v90", True)):
            raise ValueError("V.90 analogue-caller profile requires prefer_v90=true")
        dil_codewords = profile.get("dil_codewords", 768)
        if (isinstance(dil_codewords, bool) or not isinstance(dil_codewords, int)
                or dil_codewords < 0 or dil_codewords > 768
                or (dil_codewords and dil_codewords % 6)):
            raise ValueError("dil_codewords must be 0 or a multiple of 6 in 6..768")
        cp_override = profile.get("phase4_cp_fields", {})
        if not isinstance(cp_override, dict):
            raise TypeError("phase4_cp_fields must be a mapping")
        downstream_cap = profile.get(
            "phase4_downstream_drn_cap", cp_override.get("drn", 22))
        if (isinstance(downstream_cap, bool)
                or not isinstance(downstream_cap, int)
                or not 1 <= downstream_cap <= 22):
            raise ValueError("phase4_downstream_drn_cap must be an integer in 1..22")
        downstream_pin = profile.get("phase4_downstream_drn_pin")
        if (downstream_pin is not None
                and (isinstance(downstream_pin, bool)
                     or not isinstance(downstream_pin, int)
                     or not 1 <= downstream_pin <= 22)):
            raise ValueError("phase4_downstream_drn_pin must be an integer in 1..22")
        if downstream_pin is not None and downstream_pin > downstream_cap:
            raise ValueError("phase4_downstream_drn_pin cannot exceed its DRN cap")
        # The user's AT+MS limits (modem_dce.limited_pcm_caller_profile): V.90 upstream, and the V.34 this engine may
        # fall back to, whose rate otherwise comes from the peer's INFO1d alone.
        for name, lowest in (("phase4_upstream_max_rate", 4800), ("v34_fallback_max_rate", 2400),
                             ("v34_fallback_min_rate", 2400)):
            value = profile.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                      or value % 2400 or not lowest <= value <= 33600):
                raise ValueError(f"{name} must be {lowest}..33600 in steps of 2400")
        phase3_rms = float(profile.get("phase3_rms", 2000.0))
        if not np.isfinite(phase3_rms) or phase3_rms <= 0:
            raise ValueError("phase3_rms must be finite and positive")
        phase3_sd_timeout_ms = profile.get("phase3_sd_timeout_ms", 1500)
        if (isinstance(phase3_sd_timeout_ms, bool)
                or not isinstance(phase3_sd_timeout_ms, int)
                or not 500 <= phase3_sd_timeout_ms <= 10000):
            raise ValueError("phase3_sd_timeout_ms must be an integer in 500..10000")
        phase2_gap_policy = profile.get("phase2_rtp_gap_policy", "fail")
        if phase2_gap_policy not in ("fail", "fill_silence"):
            raise ValueError("phase2_rtp_gap_policy must be fail or fill_silence")
        phase2_gap_max_samples = profile.get("phase2_rtp_gap_max_samples", 0)
        if (isinstance(phase2_gap_max_samples, bool)
                or not isinstance(phase2_gap_max_samples, int)
                or not 0 <= phase2_gap_max_samples <= 1600):
            raise ValueError("phase2_rtp_gap_max_samples must be an integer in 0..1600")
        if phase2_gap_policy == "fill_silence" and phase2_gap_max_samples <= 0:
            raise ValueError("fill_silence requires a positive Phase 2 gap limit")
        # V.92 Phase 3/4 training under the same fill_silence policy. Filled silence keeps the sample clock, so a
        # dropout costs training symbols, not alignment; a 60 ms gap ended an Astound call there (2026-11-19).
        v92_training_gap_max_samples = profile.get(
            "v92_training_rtp_gap_max_samples", phase2_gap_max_samples)
        if (isinstance(v92_training_gap_max_samples, bool)
                or not isinstance(v92_training_gap_max_samples, int)
                or not 0 <= v92_training_gap_max_samples <= 3200):
            raise ValueError("v92_training_rtp_gap_max_samples must be an integer in 0..3200")
        clock_low_delay_percentile = profile.get(
            "phase2_clock_low_delay_percentile", 15.0)
        if (isinstance(clock_low_delay_percentile, bool)
                or not isinstance(clock_low_delay_percentile, (int, float))
                or not np.isfinite(clock_low_delay_percentile)
                or not 5.0 <= float(clock_low_delay_percentile) <= 50.0):
            raise ValueError("phase2_clock_low_delay_percentile must be in 5..50")
        clock_max_rate_error_ppm = profile.get(
            "phase2_clock_max_rate_error_ppm", 2000.0)
        if (isinstance(clock_max_rate_error_ppm, bool)
                or not isinstance(clock_max_rate_error_ppm, (int, float))
                or not np.isfinite(clock_max_rate_error_ppm)
                or not 1.0 <= float(clock_max_rate_error_ppm) <= 50000.0):
            raise ValueError(
                "phase2_clock_max_rate_error_ppm must be in 1..50000")
        clock_anchor_limit = profile.get("phase2_clock_anchor_limit", 64)
        if (isinstance(clock_anchor_limit, bool)
                or not isinstance(clock_anchor_limit, int)
                or not 16 <= clock_anchor_limit <= 512):
            raise ValueError("phase2_clock_anchor_limit must be an integer in 16..512")
        clock_min_fit_span = profile.get(
            "phase2_clock_min_fit_span_samples", 6400)
        if (isinstance(clock_min_fit_span, bool)
                or not isinstance(clock_min_fit_span, int)
                or not 6400 <= clock_min_fit_span <= 64000):
            raise ValueError(
                "phase2_clock_min_fit_span_samples must be an integer in 6400..64000")
        # As on the digital side (v90_dce_factory), a V.92 PCM-upstream call
        # runs long enough for jitter to bend one clock fit past the envelope;
        # it defaults to the finer delay-step detector and three epochs.
        v92_pcm = bool(profile.get("v92_pcm_upstream", False))
        clock_offset_step = profile.get(
            "phase2_clock_offset_step_samples", 40 if v92_pcm else 80)
        if (isinstance(clock_offset_step, bool)
                or not isinstance(clock_offset_step, int)
                or not 1 <= clock_offset_step <= 8000):
            raise ValueError(
                "phase2_clock_offset_step_samples must be an integer in 1..8000")
        clock_violation_epochs = profile.get(
            "phase2_clock_violation_epochs", 3 if v92_pcm else 1)
        if (isinstance(clock_violation_epochs, bool)
                or not isinstance(clock_violation_epochs, int)
                or not 1 <= clock_violation_epochs <= 16):
            raise ValueError(
                "phase2_clock_violation_epochs must be an integer in 1..16")
        value = float(profile["nominal_peak"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("nominal_peak must be finite and positive")
        self._probe_rms = resolve_probe_rms(profile["probe_rms"], value)

        self.law = law
        self._negotiation = dict(negotiation)
        self._v92_requested = bool(profile.get("v92_pcm_upstream", False))
        self._v92_selected = False
        self._v92_session = None
        self._v92_start_at: int | None = None
        self._v92_start_rx_at: int | None = None
        self._v92_tx_cursor: int | None = None
        self._v92_events_reported = 0
        self._decoder = _DECODERS[law]
        self._encoder = _ENCODERS[law]
        self._clock = RtpMediaClock(
            origin=media_origin, media_at=media_at,
            low_delay_percentile=float(clock_low_delay_percentile),
            max_rate_error_ppm=float(clock_max_rate_error_ppm),
            max_anchors=clock_anchor_limit,
            min_fit_span_samples=clock_min_fit_span,
            offset_step_samples=clock_offset_step,
            violation_epochs=clock_violation_epochs)
        self._media_at = int(media_at)
        self._rx_at = 0
        self._tx_media = int(media_at)
        self._phase1_silence_samples = phase1_silence_samples
        self._phase2_start_at = int(media_at) + phase1_silence_samples
        self._phase2_gap_policy = phase2_gap_policy
        self._phase2_gap_max_samples = phase2_gap_max_samples
        self._v92_training_gap_max_samples = v92_training_gap_max_samples
        self._closed = False
        self._failed = False
        self._lock = threading.RLock()
        self._queued_dte = bytearray()
        self._queue_limit = 65536
        self.events: list[tuple[str, object]] = []
        self._controller = V90AnalogueCallerPhase2(
            l2_base_samples=int(profile.get("l2_base_samples", 4400)),
            prefer_v90=bool(profile.get("prefer_v90", True)),
            v34_mode=int(profile.get("v34_mode", 5)),
            late_l2_echo_policy=profile.get(
                "phase2_late_l2_echo_policy", DEFAULT_LATE_L2_ECHO_POLICY),
            late_l2_echo_max_samples=int(profile.get(
                "phase2_late_l2_echo_max_samples", 0)),
            accept_early_peer_recovery=bool(profile.get(
                "phase2_accept_early_peer_recovery", True)),
            info1d_timeout_retrain=profile.get(
                "phase2_info1d_timeout_retrain", False))
        info1a_fields = dict(profile["info1a_fields"])
        self._profile_info1a_fields = info1a_fields
        self._profile = dict(profile)
        # As in the V.34 path (modem_dce), a V.8 LAPM agreement starts V.42
        # LAPM directly; V42_FORCE_DETECT_AFTER_V8=1 restores ODP/ADP
        # detection for comparison captures. captured peer answered V.34 XID
        # directly but cleared a V.90 call during ODP detection (2026-11-10).
        from v92_qualification_helpers import lapm_detect_required
        v8_protocols = int(negotiation.get("protocols", 0))
        self._phase4_lapm_detect = lapm_detect_required(
            v8_protocols,
            force_detect=os.environ.get("V42_FORCE_DETECT_AFTER_V8", "0") == "1")
        # Invalid V.90 data frames are held (dropped, LAPM retransmits) for up to the data gap limit by default:
        # the path can splice silence into data - 561 octets of 0xFF ended a clean 56k Patton link (2026-11-22).
        hold_ms = self._profile.get("phase4_data_fault_hold_ms", DATA_GAP_FILL_MAX_SAMPLES // 8)
        if (isinstance(hold_ms, bool) or not isinstance(hold_ms, int)
                or not 0 <= hold_ms <= 10000):
            raise ValueError("phase4_data_fault_hold_ms must be an integer in 0..10000")
        # V.90 mapper frames are six PCM octets: 8000 / 6 frames per second.
        self._phase4_data_fault_hold_frames = hold_ms * 8000 // 6000
        self._v34_fallback_info1a_fields: dict | None = None
        self._v34_fallback_profile: tuple[dict, int] | None = None
        self._v34_fallback_engine = None
        self._renderer = V90AnaloguePhase2Transmitter(
            info0a_fields=dict(profile["info0a_fields"]),
            info1a_builder=self._build_info1a,
            probe_builder=probing_signal,
            nominal_peak=float(profile["nominal_peak"]),
            probe_rms=self._probe_rms,
            # The renderer's cursor is the DCE/RTP transmit sample clock. The
            # controller schedules INFO0a at the end of the Phase 1 silence;
            # starting the cursor there would emit that signal immediately
            # while labeling it with the earlier V.8 handoff timestamp.
            start_at=int(media_at))
        self._adapter = V90AnaloguePhase2Adapter(
            self._controller, rx_to_media=self._clock.rx_to_media)
        self._renderer.submit(self._adapter.start(self._phase2_start_at))
        self._reported_completion: int | None = None
        self._reported_handoffs = 0
        self._pending_v34_fallback_handoff = None
        self._last_state = self._controller.state
        self._dil_codewords = dil_codewords
        self._phase4_downstream_drn_cap = downstream_cap
        self._phase4_downstream_drn_pin = downstream_pin
        self._phase3_rms = phase3_rms
        self._phase3_sd_timeout_ms = phase3_sd_timeout_ms
        self._phase3_controller: V90AnalogueCallerPhase3 | None = None
        self._phase3_receiver: V90AnalogueDownstreamPhase3Receiver | None = None
        self._phase3_session: V90AnaloguePhase3Session | None = None
        self._phase3_tx: V90AnaloguePhase3Transmitter | None = None
        self._phase3_retrain_attempts = 0
        # V.90 9.2.2.1.9: the analogue modem chooses V.90 or V.34 in INFO1a. After V.90's own Phase 3 has failed on
        # this line, the retrain chooses V.34 (set by the Phase-3 recovery timer, see _pump_timer).
        self._v34_after_v90_phase3_failure = False
        # Retrains the digital modem starts from V.92 data (Tone B after it rejected our upstream), counted apart
        # from Phase 3 recoveries, and the TRN2u dither escalated for each retry (see _retrain_from_v92_phase3).
        self._v92_data_retrains = 0
        # V.90 9.5.2.2: Tone B for > 50 ms during Phase 4 or data is the digital modem's retrain. A Patton 3120 sent it
        # after its rate renegotiation went unanswered and hung up when we didn't answer either (2026-11-22, #1005).
        self._v90_data_retrains = 0
        # Upstream ceiling: the user's, then any lower one the peer asks for in this call (_note_peer_upstream_cap).
        self._upstream_cap: int | None = profile.get("phase4_upstream_max_rate")
        self._v90_carried_lapm = None
        self._v92_carried_lapm = None
        self._tone_b = _ToneBDetector()
        # A retrain from data keeps carrier (and the V.42 link) up for the DCE until it ends; failure ends it.
        self._data_retrain_active = False
        self._was_connected = False
        self._v92_trn2u_noise = float(profile.get("v92_trn2u_noise", 0.0))
        self._phase2_retrain_attempts = 0
        # Phase-3 retrains started because a V.92 digital modem never acknowledged CPt. Such a retrain
        # re-runs Phase 2, which may still need its own recovery (Astound, 2026-11-20).
        self._v92_cpt_retrains = 0
        self._phase3_start_at: int | None = None
        self._phase3_start_rx_at: int | None = None
        self._phase3_expected_dil = b""
        self._phase3_received_dil = bytearray()
        self._phase3_ja_descriptor: dict | None = None
        self._phase3_jd_descriptor: dict | None = None
        self._phase4_downstream_selection: dict | None = None
        self._phase4_rate_fallback_attempts = 0
        self._phase4_rate_fallback_started_at: int | None = None
        self._phase3_baud: float | None = None
        self._phase3_carrier: float | None = None
        self._phase4_controller: V90AnaloguePhase4Controller | None = None
        self._phase4_media: V90AnaloguePhase4MediaTx | None = None
        self._phase4_cpt_decisions = None
        self._phase4_pending_decisions = []
        self._phase4_initial_octets = 0
        self._phase4_timeout_at: int | None = None
        self._v92_training_until: int | None = None
        self._v92_training_frames: tuple[object, int] = (None, 0)  # the LAPM link and its rx_frames_ok when the bound began
        self._phase4_start_at: int | None = None
        self._phase4_media_at = 0                 # the media sample where CPt begins
        self._reported_phase4_events = 0
        self._v92_prepared_session = v92_prepared_session
        if self._v92_requested and self._v92_prepared_session is None:
            # Direct engine users/tests do not go through the DCE factory.
            # Prepare here before their first media feed.
            try:
                self._v92_prepared_session = prepare_v92_analogue_session(
                    self._profile, self.law)
            except Exception as exc:  # V.92 is optional; retain V.90 fallback.
                self._disable_v92_offer()
                v92_prepare_error = f"{type(exc).__name__}: {exc}"
        if v92_prepare_error:
            self.events.append(("v92-prewarm-failed", {
                "error": v92_prepare_error, "fallback": "v90"}))

    def _disable_v92_offer(self) -> None:
        self._v92_requested = False
        self._v92_prepared_session = None
        info0a = dict(self._profile.get("info0a_fields", {}))
        info0a["v92"] = False
        self._profile["info0a_fields"] = info0a
        self._renderer.info0a_fields = dict(info0a)

    def _build_info1a(self, mode: int) -> list[int]:
        """Build the selected protocol's INFO1a frame on the shared 2400-Hz carrier."""
        if self._v92_selected:
            from v92_info import build_info1a_pcm

            return build_info1a_pcm(**dict(self._profile.get(
                "v92_info1a_fields", {})))
        if self._v34_fallback_info1a_fields is not None:
            fields = dict(self._v34_fallback_info1a_fields)
            fields["sym_ans"] = fields["sym_call"] = int(mode)
            return v34_info.build_info1a(**fields)
        return v90.build_info1a_v90(mode=mode, **self._profile_info1a_fields)

    @property
    def connected(self) -> bool:
        if self._failed:
            # A failed engine has no carrier, whatever its sessions still say: a 2.28 s RTP gap failed the V.92
            # session while its stage stayed "data", so the DCE held a dead link until the DTE hung up and never
            # reported NO CARRIER (Astound, 2026-11-28).
            return False
        live = self._connected_now()
        if live:
            self._data_retrain_active = False
            self._was_connected = True
        # Hold carrier only for a link that was up: a retrain before the first CONNECT must not report one
        # (Astound's Tone B in Phase 4 made the DCE send "CONNECT 0", 2026-11-22).
        return live or (self._data_retrain_active and self._was_connected and not self._failed)

    def _v92_frames_since_training(self, link) -> int:
        """Valid peer frames on this LAPM link since the V.92 training bound began (a new link counts from zero)."""
        v42 = getattr(link, "_v42", None)
        count = getattr(v42, "rx_frames_ok", 0)
        base_link, base = self._v92_training_frames
        return count - base if v42 is not None and v42 is base_link else count

    def _connected_now(self) -> bool:
        if self._v92_session is not None:
            link = self._v92_session.lapm
            return bool(self._v92_session.connected and link is not None
                        and link.v42_resolved and not link.v42_lost)
        if self._v34_fallback_engine is not None:
            return bool(self._v34_fallback_engine.connected)
        phase4 = self._phase4_controller
        # A rate renegotiation (9.6) leaves DATA briefly but keeps the link and its LAPM.
        if phase4 is None or (phase4.state != phase4.DATA and not getattr(phase4, "renegotiating", False)):
            return False
        link = phase4.lapm
        return bool(link is not None and link.v42_resolved and not link.v42_lost)

    @property
    def bit_rate(self) -> int:
        # The caller's transmit (analogue-to-digital, V.34 upstream) rate.
        if self._v34_fallback_engine is not None:
            return int(self._v34_fallback_engine.bit_rate)
        if self._v92_session is not None:
            # The PCM upstream the digital modem's CPd set. (V90LapmLink has no ``rate``; reading one reported tx_rate
            # 0 on every V.92 call.)
            if self._v92_session.lapm is None:
                return 0
            side = getattr(self._v92_session, "_p4", None)
            peer = None if side is None else getattr(side, "peer_cp", None)
            rate = None if not isinstance(peer, dict) else peer.get("rate")
            return 0 if rate is None else int(round(float(rate)))
        profile = (None if self._phase4_controller is None
                   else self._phase4_controller.upstream_profile)
        return 0 if profile is None else int(round(float(profile.rate)))

    @property
    def rx_bit_rate(self) -> int:
        """Receive (digital-to-analogue, V.90 downstream) rate.

        V.90 is asymmetric: the downstream PCM rate is the headline 56k-class
        figure and is what CONNECT should report, not the V.34 upstream.
        Available once Phase 4 reaches DATA; the caller's CP carries it.
        """
        if self._v34_fallback_engine is not None:
            return int(getattr(self._v34_fallback_engine, "rx_bit_rate", 0))
        if self._v92_session is not None:
            # V.92: the digital modem's CPd describes the PCM *upstream* (it is what bit_rate and the LAPM run at); the
            # downstream is the DRN our CPu asked for. Reporting the CPd rate made CONNECT and rx_rate show the
            # upstream (CONNECT 29333 / 40000 on Astound calls that were 56,000 down, 2026-11-22..27).
            if self._v92_session.lapm is None:
                return 0
            drn = getattr(self._v92_session, "_drn_down", None)
            return 0 if drn is None else downstream_rate(drn)
        phase4 = self._phase4_controller
        if (phase4 is None
                or (phase4.state != phase4.DATA and not getattr(phase4, "renegotiating", False))
                or not isinstance(phase4.cp_profile, dict)):
            return 0
        rate = phase4.cp_profile.get("rate")
        return 0 if rate is None else int(round(float(rate)))

    @property
    def v42_mode(self) -> str:
        if self._v34_fallback_engine is not None:
            return self._v34_fallback_engine.v42_mode
        if self._v92_session is not None:
            link = self._v92_session.lapm
            return "off" if link is None else link.v42_mode
        link = None if self._phase4_controller is None else self._phase4_controller.lapm
        return "off" if link is None else link.v42_mode

    @property
    def v42_ever_established(self) -> bool:
        """Preserve LAPM history through fallback and post-link failure metrics."""
        if self._v34_fallback_engine is not None:
            return bool(getattr(self._v34_fallback_engine,
                                "_v42_ever_established", False))
        if self._v92_session is not None:
            link = self._v92_session.lapm
            return bool(getattr(link, "_v42_ever_established", False))
        phase4 = self._phase4_controller
        lapm = None if phase4 is None else getattr(phase4, "lapm", None)
        return bool(getattr(lapm, "_v42_ever_established", False))

    @property
    def v42_lost(self) -> bool:
        if self._v34_fallback_engine is not None:
            return bool(self._v34_fallback_engine.v42_lost)
        if self._v92_session is not None:
            return bool(self._v92_session.lapm and self._v92_session.lapm.v42_lost)
        link = None if self._phase4_controller is None else self._phase4_controller.lapm
        return False if link is None else bool(link.v42_lost)

    @property
    def v42_resolved(self) -> bool:
        if self._v34_fallback_engine is not None:
            return bool(self._v34_fallback_engine.v42_resolved)
        if self._v92_session is not None:
            return bool(self._v92_session.lapm and self._v92_session.lapm.v42_resolved)
        link = None if self._phase4_controller is None else self._phase4_controller.lapm
        return bool(link is not None and link.v42_resolved)

    @property
    def v42_compression(self):
        if self._v34_fallback_engine is not None:
            return self._v34_fallback_engine.v42_compression
        if self._v92_session is not None:
            link = self._v92_session.lapm
            return None if link is None else link.v42_compression
        link = None if self._phase4_controller is None else self._phase4_controller.lapm
        return None if link is None else link.v42_compression

    def measured_round_trip(self):
        """(seconds, source, resolution) from V.90 Phase 2 (RTDEa), or None: CallMeasurements' engine hook."""
        rtd = self._measured_round_trip_samples()
        return (rtd / 8000, "v90 phase 2 rtde", 0.0025) if rtd else None

    def _measured_round_trip_samples(self) -> int:
        """The round trip Phase 2 measured from the Tone A/Tone B reversals (0 if unknown).

        A retrain rebuilds Phase 2, and its recovery path may not measure the
        delay again, so the most recent measurement is kept."""
        rtde = getattr(self._controller, "rtde_samples", None)
        if isinstance(rtde, int) and not isinstance(rtde, bool) and rtde >= 0:
            self._last_round_trip_samples = min(rtde, 4 * 8000)
        return getattr(self, "_last_round_trip_samples", 0)

    # Events that carry the reason for a terminal failure, newest first wins.
    _TERMINAL_EVENTS = (
        "phase2-failed", "phase2-retrain-failed",
        "phase3-failed", "phase3-timeout", "phase3-retrain-failed",
        "phase4-failed", "phase4-timeout", "phase4-rate-rejected",
        "phase4-rate-walkdown-exhausted",
        "v92-caller-failed", "v92-prewarm-missing")

    @property
    def training_restarts(self) -> int:
        """Retrains and rate renegotiations started so far; the DCE restarts its connect deadline on each."""
        events = self.events
        scanned = getattr(self, "_restart_scan", 0)
        count = getattr(self, "_restart_count", 0)
        for name, _ in events[scanned:]:
            if name in _TRAINING_RESTART_EVENTS:
                count += 1
        self._restart_scan, self._restart_count = len(events), count
        return count

    @property
    def failed_reason(self) -> str | None:
        """Why the caller failed, or None while it has not.

        The DCE hangs up as soon as this is set, so it follows the terminal
        state (``_failed``), not the event log: a Phase 3 timeout that starts
        the 9.5.2.1 retrain is not a failure (reporting it hung up the retrain,
        2026-11-21), and an earlier retrain can never hide a later exhausted
        retry or rate walk-down (review #988).
        """
        if self._v34_fallback_engine is not None:
            reason = self._v34_fallback_engine.failed_reason
            if reason:
                return str(reason)
        if not self._failed:
            return None
        for name, value in reversed(self.events):
            if name in self._TERMINAL_EVENTS:
                return str(value)
        return "V.90 analogue caller failed"

    @property
    def phase3_state(self) -> str | None:
        if self._v34_fallback_engine is not None:
            return str(self._v34_fallback_engine.answerer.stage)
        if self._v92_session is not None:
            return str(self._v92_session.stage)
        return None if self._phase3_controller is None else self._phase3_controller.state

    @property
    def phase4_state(self) -> str | None:
        if self._v92_session is not None:
            return str(self._v92_session.stage)
        return None if self._phase4_controller is None else self._phase4_controller.state

    @property
    def v34_fallback_diagnostics(self) -> dict | None:
        """Return bounded state for the V.34 leg used after V.90 selection.

        The wrapper's ordinary Phase 3/4 controllers are not used on this
        path: a V34AnswerModem owns the fallback handshake and LAPM state.
        Keeping that state visible prevents a successful Phase-2 handoff from
        looking like an unexplained null Phase-3/4 result in call metrics.
        """
        fallback = self._v34_fallback_engine
        if fallback is None:
            return None
        answerer = getattr(fallback, "answerer", None)
        link = getattr(fallback, "_v42", None)
        receiver = getattr(answerer, "_p4rcv", None)
        receiver_eq = getattr(receiver, "eq", None)
        gap_feedback_guard = getattr(receiver_eq, "_transport_guard", None)
        qualification = getattr(answerer, "rx_qualification", None)
        # The PSTN fallback investigations need to distinguish three cases
        # that the former mode/state pair could not: no LAPM symbols reached
        # the V.42 layer, detection saw ODP but rejected/missed ADP, or LAPM
        # decoded a frame and then failed to establish.  Keep this snapshot
        # bounded and collect it only when call metrics are requested.
        detector = getattr(fallback, "_v42_adp_detector", None)
        v42_diagnostics = None
        if link is not None:
            stats = getattr(link, "stats", None)
            v42_diagnostics = {
                "calling": getattr(fallback, "_v42_calling", None),
                "mode": getattr(fallback, "v42_mode", None),
                "state": getattr(link, "state", None),
                "phase": getattr(link, "_phase", None),
                "bits_emitted": getattr(fallback, "_v42_bits", None),
                "detect_deadline_bits": getattr(fallback, "_v42_detect_deadline", None),
                "establish_deadline_bits": getattr(fallback, "_v42_establish_deadline", None),
                "adp_armed": getattr(fallback, "_v42_adp_armed", None),
                "adp_seen": getattr(link, "adp_seen", None),
                "link_bits_sent": getattr(link, "bits_sent", None),
                "link_detect_bits": getattr(link, "_detect_bit_count", None),
                "link_t400_at": getattr(link, "_t400_at", None),
                "answer_detect_at": getattr(link, "_answer_detect_at", None),
                "decoded_chars_hex": bytes(getattr(link, "_chars", ()))[-64:].hex(),
                "decoded_char_gaps": list(getattr(link, "_char_gaps", ())[-64:]),
                "partial_async_bits": list(getattr(link, "_async", ())[-32:]),
                "answerer_adp_count": getattr(link, "_adp_count", None),
                "answerer_adp_started": getattr(link, "_answer_adp", None),
                "hdlc_flags": getattr(getattr(link, "_hdlc", None), "flags", None),
                "hdlc_continuous_flags": getattr(
                    getattr(link, "_hdlc", None), "continuous_flags", None),
                "adp_detector_result": getattr(detector, "result", None),
                "adp_marker_tail_hex": bytes(getattr(detector, "_buf", b""))[-16:].hex(),
                "adp_gap_tail_bits": list(getattr(detector, "_gaps", ()))[-15:],
                "link_stats": dict(stats) if isinstance(stats, dict) else None,
                "link_events": list(getattr(link, "events", ())[-64:]),
                "detector_trace": fallback.v42_adp_trace(),
                "bit_trace": fallback.v42_bit_trace(),
            }
        b1_qualification = None
        if isinstance(qualification, dict):
            keys = (
                "profile", "qualified", "reason", "bit_errors", "bit_count",
                "held_out_nmse", "calibration_nmse", "tap_calibration_nmse",
                "energy", "gain_real", "gain_imag", "length_mismatch",
                "mapper_symbol_errors", "differential_convention",
                "convention_policy", "boundary_offset", "rate_candidates",
                "state_candidates", "boundary_candidates",
                "standard_qualification",
            )
            b1_qualification = {key: qualification[key] for key in keys
                                if key in qualification}
            error_indices = qualification.get("error_bit_indices")
            if isinstance(error_indices, (list, tuple)):
                b1_qualification["error_bit_index_count"] = len(error_indices)
                b1_qualification["first_error_bit_indices"] = list(error_indices[:32])
            divergence = qualification.get("first_divergence")
            if isinstance(divergence, dict):
                b1_qualification["first_divergence"] = {
                    key: divergence[key] for key in ("symbol", "interval")
                    if key in divergence
                }
        return {
            "modem_state": getattr(fallback, "state", None),
            "answerer_stage": getattr(answerer, "stage", None),
            "answerer_phase4_state": getattr(answerer, "_p4_state", None),
            "connected": bool(getattr(fallback, "connected", False)),
            "tx_rate": int(getattr(fallback, "bit_rate", 0)),
            "rx_rate": int(getattr(fallback, "rx_bit_rate", 0)),
            "failed_reason": getattr(fallback, "failed_reason", None),
            "b1_qualification": b1_qualification,
            "answerer_data_rx_stage_profile": (
                None if getattr(answerer, "_data_rx_stage_profile", None) is None
                else list(answerer._data_rx_stage_profile)),
            "answerer_p4_poll_profile": (
                None if getattr(answerer, "_p4_poll_profile", None) is None
                else list(answerer._p4_poll_profile)),
            "answerer_tx_samples": int(getattr(answerer, "t", 0)),
            "answerer_rx_samples": int(getattr(answerer, "rx_t", 0)),
            "phase4_rx": (None if receiver is None else {
                "state": getattr(answerer, "_p4_state", None),
                "symbols_seen": len(getattr(receiver, "idx", ())),
                "trn_end": getattr(receiver, "trn_end", None),
                "end_estimate": getattr(receiver, "_end_est", None),
                "frames": list(getattr(receiver, "frames", ())[-8:]),
                "b1_symbol": getattr(receiver, "b1_symbol", None),
                "timing_slips": int(getattr(receiver_eq, "slips", 0)),
                "gap_feedback": (None if gap_feedback_guard is None
                                 else gap_feedback_guard.report()),
                "equalizer_timing": (None if receiver_eq is None else
                                     receiver_eq.timing_snapshot()),
            }),
            "mp_state": {
                "sent": getattr(answerer, "mp_ans", None),
                "sent_ack": getattr(answerer, "_mp_ack", None),
                "ack_frame_sent": getattr(answerer, "_mp_ack_sent", None),
                "e_sent": getattr(answerer, "e_sent", None),
                "peer_mp": getattr(answerer, "mp_call", None),
            },
            "v42_mode": getattr(fallback, "v42_mode", None),
            "v42_state": (None if link is None else
                          str(getattr(link, "state", "unknown"))),
            "v42_diagnostics": v42_diagnostics,
            "events": list(getattr(fallback, "events", ())[-128:]),
            "answerer_events": list(getattr(answerer, "events", ())[-128:]),
        }

    def is_settled(self) -> bool:
        return self.connected

    @property
    def pending_bits(self) -> int:
        if self._v34_fallback_engine is not None:
            return int(self._v34_fallback_engine.pending_bits())
        if self._v92_session is not None:
            link = self._v92_session.lapm
            return 0 if link is None else int(link.pending_bits())
        phase4 = self._phase4_controller
        if phase4 is not None and phase4.lapm is not None:
            return int(phase4.lapm.pending_bits())
        return 8 * len(self._queued_dte)

    def tx_samples(self, count: int) -> list[int]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("sample count must be a nonnegative integer")
        with self._lock:
            if self._closed or self._failed:
                self._tx_media += count
                return [0] * count
            if self._v34_fallback_engine is not None:
                samples = self._v34_fallback_engine.tx_samples(count)
                self._tx_media += count
                return samples
            start = self._tx_media
            pcm = self._renderer.render(count)
            timing_session = self._v92_session or self._v92_prepared_session
            fractional_tx_timing = bool(
                timing_session is not None
                and timing_session._p3.fractional_tx_timing)
            if self._v92_session is not None:
                boundary = self._v92_start_at
                if boundary is None or self._v92_tx_cursor is None:
                    raise RuntimeError("V.92 caller session lacks its media boundary")
                offset = max(0, min(count, boundary - start))
                pcm[offset:] = 0.0
                if fractional_tx_timing and offset:
                    # Advance the same fixed-latency TX filter through the
                    # Phase-2 prefix before the V.92 session filters its tail.
                    pcm[:offset] = timing_session._apply_tx_fractional_timing(
                        pcm[:offset], np.zeros(offset, dtype=float))
                cursor = self._v92_tx_cursor
                if cursor < start + offset:
                    late = start + offset - cursor
                    # TX can reach the INFO1a boundary before the receive
                    # worker parses the peer's completed frame. Preserve the
                    # absolute clock and report the missed prefix.
                    self._v92_session.read(late)
                    self._v92_tx_cursor += late
                    self.events.append(("v92-phase3-tx-late", {
                        "samples": late, "boundary": boundary,
                        "tx_start": start,
                    }))
                active_start = max(start, boundary)
                active_count = max(0, start + count - active_start)
                if active_count:
                    pcm[offset:offset + active_count] += self._v92_session.read(active_count)
                    self._v92_tx_cursor += active_count
            if self._phase3_tx is not None:
                cursor = self._phase3_tx.cursor
                if cursor is None:
                    raise RuntimeError("caller Phase 3 transmitter has no sample cursor")
                offset = 0
                if cursor < start:
                    # The RX thread may recognize the INFO1a boundary after
                    # the TX thread has crossed it. Only backfill within the
                    # protocol's 70 ms silent lead; beyond that, training was
                    # missed and the exchange cannot be claimed valid.
                    late = start - cursor
                    if late > 70 * FS // 1000:
                        raise RuntimeError("caller Phase 3 transmitter missed its scheduled start")
                    self._phase3_tx.read_pcm(late)
                elif cursor > start:
                    offset = min(count, cursor - start)
                active_count = count - offset
                # INFO1a completion is the Phase 2/3 handoff. The Phase 2
                # renderer may still hold Tone A as its last mode; it must
                # not be mixed underneath the mandated Phase 3 silence or
                # the caller's shaped QAM waveform.
                pcm[offset:] = 0.0
                if active_count:
                    pcm[offset:] += self._phase3_tx.read_pcm(active_count)
            if self._phase4_media is not None:
                offset = min(count, max(0, self._phase4_media_at - start))
                if offset < count:
                    pcm[offset:] += self._phase4_media.read_pcm(count - offset)
            if fractional_tx_timing and self._v92_session is None:
                # Apply the fixed 18-sample bulk delay from this Phase 2
                # engine's start, so the fractional phase introduced at V.92
                # Phase 3 does not insert a new latency step mid-handshake.
                pcm = timing_session._apply_tx_fractional_timing(
                    pcm, np.zeros(count, dtype=float))
            self._tx_media += count
            self._pump_timer()
            self._pump_tx_events()
            self._maybe_start_phase3()
            self._start_phase4_media()
            return np.minimum(np.maximum(np.rint(pcm), -32768), 32767).astype(np.int16).tolist()

    def tx_g711(self, count: int, codec: str) -> bytes:
        if codec != self.law:
            raise ValueError("RTP codec changed after V.8 PCM negotiation")
        return LAWS[self.law].encode(self.tx_samples(count))

    def feed_pcm(self, pcm: bytes) -> bytes:
        if len(pcm) % 2:
            raise ValueError("linear PCM must contain complete 16-bit samples")
        samples = np.frombuffer(pcm, dtype="<i2")
        payload = LAWS[self.law].encode(samples.tolist())
        deadline = self._clock.origin + self._rx_at / FS
        return self.feed_g711(payload, self.law, {
            "packet_playout_deadline_monotonic": deadline,
            "payload_samples": len(payload),
        })

    def feed_g711(self, payload: bytes, codec: str, context: dict) -> bytes:
        if codec != self.law:
            raise ValueError("RTP codec changed after V.8 PCM negotiation")
        data = bytes(payload)
        if not data:
            return b""
        with self._lock:
            if self._closed or self._failed:
                return b""
            try:
                self._clock.observe(self._rx_at, context)
                samples = LAWS[self.law].levels(data)
                if self._v34_fallback_engine is not None:
                    pcm = np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()
                    deadline = context.get("packet_playout_deadline_monotonic")
                    set_deadline = getattr(
                        self._v34_fallback_engine, "set_rx_media_deadline", None)
                    if callable(set_deadline) and deadline is not None:
                        set_deadline(float(deadline))
                    result = self._v34_fallback_engine.feed_pcm(pcm)
                    self._rx_at += len(data)
                    return result
                tx_now = max(self._clock.tx_now(), self._renderer.cursor)
                actions = self._adapter.feed(
                    samples, rx_at=self._rx_at, tx_now=tx_now)
                actions = self._prepare_v90_info1a(actions)
                self._renderer.submit(actions)
                self._rx_at += len(data)
                self._pump_timer()
                self._pump_tx_events()
                self._maybe_start_phase3()
                if self._v92_session is not None:
                    if self._controller.state != self._last_state:
                        self.events.append(("phase2-state", self._controller.state))
                        self._last_state = self._controller.state
                    return self._feed_v92(data)
                self._feed_phase3(data)
                if self._controller.state != self._last_state:
                    self.events.append(("phase2-state", self._controller.state))
                    self._last_state = self._controller.state
                if self._phase4_controller is None:
                    return b""
                return self._phase4_controller.take_received()
            except (TypeError, ValueError, RuntimeError, KeyError, IndexError) as exc:
                self._failed = True
                detail = _phase_failure_detail(exc)
                if self._phase4_controller is not None:
                    self._phase4_controller.state = self._phase4_controller.FAILED
                    self.events.append(("phase4-failed", detail))
                elif self._phase3_controller is not None:
                    self._phase3_controller.state = self._phase3_controller.FAILED
                    self.events.append(("phase3-failed", detail))
                else:
                    self._controller.state = self._controller.FAILED
                    self.events.append(("phase2-failed", detail))
                return b""

    def _prepare_v90_info1a(self, actions: list) -> list:
        """Apply the peer's measured V.90 upstream-rate constraints.

        Do this after INFO1d is decoded but before its INFO1a action reaches
        the transmitter. INFO1d's V.34 3429 profile alone is not sufficient:
        V.90 3429 upstream additionally requires INFO0d bit 40.
        """
        request = next((action for action in actions
                        if getattr(action, "signal", None) == "info1a"
                        and getattr(action, "value", None) == 6), None)
        if request is None:
            return actions
        info0d = self._controller.info0d
        info1d = self._controller.info1d
        v34_instead = self._v34_after_v90_phase3_failure
        if self._v92_requested and not v34_instead:
            from v92_info import info0d_flags, pcm_upstream_supported

            peer_v92 = bool(isinstance(info0d, dict)
                            and info0d_flags(info0d)["v92"])
            peer_pcm = False
            try:
                peer_pcm = pcm_upstream_supported(info1d)
            except (KeyError, TypeError, ValueError):
                pass
            v8_lapm = bool(int(self._negotiation.get("protocols", 0))
                           & V8_PROTOCOL_LAPM_V42)
            self.events.append(("v92-caller-capability-check", {
                "local_v92_pcm_upstream_opt_in": True,
                "peer_info0d_v92": peer_v92,
                "peer_info1d_pcm_upstream": peer_pcm,
                "v8_protocols": int(self._negotiation.get("protocols", 0)),
                "v8_lapm_negotiated": v8_lapm,
            }))
            self._v92_selected = peer_v92 and peer_pcm and v8_lapm
            if self._v92_selected:
                rewritten = [
                    replace(action, signal="handoff-v92-phase3")
                    if getattr(action, "signal", None) == "handoff-v90-phase3"
                    else action for action in actions]
                self.events.append(("v92-caller-selected", {
                    "info1a": "table18-pcm-upstream"}))
                return rewritten
            reason = ("peer-not-v92" if not peer_v92 else
                      "peer-no-pcm-upstream" if not peer_pcm else
                      "v8-lapm-not-negotiated")
            self.events.append(("v92-caller-fallback-v90", {"reason": reason}))
        preferred = int(self._profile_info1a_fields.get(
            "analog_symbol_rate", 5))
        selected = (None if v34_instead else select_v90_analogue_symbol_rate(
            self._profile.get("info0a_fields"), info0d, info1d, preferred))
        if v34_instead:
            self.events.append(("phase2-v34-after-v90-phase3-failure", {
                "reason": "V.90 Phase 3 failed on this line; INFO1a selects V.34 (V.90 9.2.2.1.9)"}))
        if selected is None:
            v34_preferred = int(self._profile.get("v34_fallback_symbol_rate",
                                                 preferred))
            v34_selected = select_v34_fallback_symbol_rate(
                self._profile.get("info0a_fields"), info1d, v34_preferred,
                self._v34_fallback_min_rate(), self._v34_fallback_max_rate())
            if v34_selected is not None:
                block = info1d["blocks"][v34_selected]
                self._v34_fallback_profile = (dict(info1d), v34_selected)
                self._v34_fallback_info1a_fields = {
                    # INFO1d's power fields command our transmitter; they are
                    # not values to mirror back as INFO1a requests to the peer.
                    "power_min": int(self._profile.get(
                        "v34_fallback_info1a_fields", {}).get("power_min", 0)),
                    "power_extra": int(self._profile.get(
                        "v34_fallback_info1a_fields", {}).get("power_extra", 0)),
                    "md_len": int(self._profile_info1a_fields.get("md_len", 0)),
                    "hi_carrier": int(block.get("hi_carrier", 0)),
                    "preemph": int(block.get("preemph", 0)),
                    "max_rate": min(int(block["max_rate"]), self._v34_fallback_max_rate() // 2400,
                                    v34_negotiation.rates_at(v34_tx.SYMBOL_RATES[v34_selected])[-1]),
                    "freq_offset": int(self._profile_info1a_fields.get(
                        "freq_offset", 0)),
                }
                self._controller.mode = v34_selected
                self._v92_selected = False
                self.events.append(("phase2-v34-fallback-selected", {
                    "symbol_rate_index": v34_selected,
                    "baud": v34_tx.SYMBOL_RATES[v34_selected],
                    "peer_info0d_v90_3429": (info0d.get("v90_3429_upstream")
                                               if isinstance(info0d, dict) else None),
                    "peer_info1d_rate": int(block["max_rate"]),
                }))
                rewritten = []
                for action in actions:
                    if (getattr(action, "signal", None) == "info1a"
                            and getattr(action, "value", None) == 6):
                        action = replace(action, value=v34_selected)
                    elif (getattr(action, "signal", None) == "handoff-v90-phase3"):
                        action = replace(action,
                                         signal="handoff-v34-answer-phase3",
                                         value=v34_selected)
                    rewritten.append(action)
                return rewritten
            blocks = info1d.get("blocks") if isinstance(info1d, dict) else None
            rates = ([block.get("max_rate") if isinstance(block, dict) else None
                      for block in blocks] if isinstance(blocks, list) else None)
            self._failed = True
            self._controller.state = self._controller.FAILED
            self.events.append(("phase2-failed", {
                "reason": "peer INFO0d/INFO1d offers no usable V.90 analogue-to-digital symbol rate",
                "preferred_index": preferred,
                "v90_3429_upstream": (info0d.get("v90_3429_upstream")
                                        if isinstance(info0d, dict) else None),
                "info1d_projected_rates": rates,
                "local_info0a": dict(self._profile.get("info0a_fields") or {}),
                "peer_info0d": dict(info0d) if isinstance(info0d, dict) else None,
                "peer_info1d": dict(info1d) if isinstance(info1d, dict) else None,
                "v34_fallback_available": False,
                "v34_limits": [self._v34_fallback_min_rate(), self._v34_fallback_max_rate()],
            }))
            return []
        self._profile_info1a_fields["analog_symbol_rate"] = selected
        self.events.append(("phase2-rate-selected", {
            "analog_symbol_rate_index": selected,
            "baud": v34_tx.SYMBOL_RATES[selected],
            "preferred_index": preferred,
            "info1d_projected_rate": info1d["blocks"][selected]["max_rate"],
        }))
        return actions

    def feed_gap(self, samples: int, codec: str, context: dict) -> bytes:
        if codec != self.law:
            raise ValueError("RTP codec changed after V.8 PCM negotiation")
        if samples < 0:
            raise ValueError("gap length must be nonnegative")
        with self._lock:
            if samples:
                if self._v34_fallback_engine is not None:
                    fallback = self._v34_fallback_engine
                    fallback.note_concealed_rx(int(samples))
                    gap_context = dict(context)
                    gap_context["payload_samples"] = int(samples)
                    sample = _DECODERS[self.law](_SILENCE[self.law])
                    concealed = np.full(int(samples), sample, dtype="<i2")
                    deadline = gap_context.get("packet_playout_deadline_monotonic")
                    set_deadline = getattr(fallback, "set_rx_media_deadline", None)
                    if callable(set_deadline) and deadline is not None:
                        set_deadline(float(deadline))
                    result = fallback.feed_pcm(concealed.tobytes())
                    self._rx_at += int(samples)
                    return result
                if (self._in_data_mode() and samples <= DATA_GAP_FILL_MAX_SAMPLES
                        and not self._closed and not self._failed):
                    gap_context = dict(context)
                    gap_context["payload_samples"] = int(samples)
                    result = self.feed_g711(
                        bytes((_SILENCE[self.law],)) * int(samples), codec, gap_context)
                    if not self._failed:
                        self.events.append(("data-rx-gap-filled", {
                            "samples": int(samples), "context": dict(context),
                        }))
                    return result
                if self._v92_session is not None:
                    if (self._phase2_gap_policy == "fill_silence"
                            and samples <= self._v92_training_gap_max_samples
                            and not self._closed and not self._failed):
                        gap_context = dict(context)
                        gap_context["payload_samples"] = int(samples)
                        result = self.feed_g711(
                            bytes((_SILENCE[self.law],)) * int(samples),
                            codec, gap_context)
                        if not self._failed:
                            self.events.append(("v92-rx-gap-filled", {
                                "samples": int(samples),
                                "context": dict(context),
                            }))
                        return result
                    self._rx_at += int(samples)
                    session = self._v92_session
                    in_data = (bool(getattr(session, "connected", False))
                               and getattr(session, "lapm", None) is not None and not self._closed)
                    if in_data:
                        # Longer than the S10 concealment: the receivers cannot ride it out, but the digital modem may
                        # still be there (a 2.28 s outage on the lab caller's path, 2026-11-28, ended the call's data for
                        # good). Retrain from our side (V.92 9.5.2.2), keeping the V.42 link; it is the bounded
                        # Phase-3 recovery, so a peer that is gone still ends in NO CARRIER. Not a rate rejection,
                        # so the TRN2u dither keeps its rung.
                        why = f"RTP gap of {samples / 8000:.2f} s in V.92 data (longer than S10 concealment)"
                        self.events.append(("v92-data-gap-retrain", {"samples": int(samples), "context": dict(context)}))
                        self._retrain_from_v92_phase3(why, raise_dither=False)
                        return b""
                    self._failed = True
                    received_at = context.get("received_at")
                    dequeued = context.get("dequeued")
                    rx_backlog_seconds = None
                    if (isinstance(received_at, (int, float))
                            and isinstance(dequeued, (int, float))):
                        rx_backlog_seconds = max(0.0, float(dequeued) - float(received_at))
                    # A sequence/timestamp gap tells us samples are missing,
                    # not where they were lost. When the RTP worker is already
                    # more than two frame periods behind the socket arrival,
                    # describe the locally observed condition instead of
                    # blaming the network. Keep the generic wording when the
                    # arrival/dequeue timestamps do not support attribution.
                    local_overrun = (rx_backlog_seconds is not None
                                     and rx_backlog_seconds > 0.040)
                    self.events.append(("v92-caller-failed", {
                        "reason": (
                            "local RX backlog/overrun during V.92 analogue-caller data"
                            if local_overrun else
                            "RTP sample gap with loss location unknown during V.92 analogue-caller data"
                        ),
                        "samples": int(samples),
                        "rx_backlog_seconds": rx_backlog_seconds,
                        "context": dict(context),
                    }))
                    return b""
                if (self._phase3_session is None
                        and self._phase2_gap_policy == "fill_silence"
                        and samples <= self._phase2_gap_max_samples
                        and not self._closed and not self._failed):
                    # This is an explicit, bounded playout-concealment policy,
                    # not recovered signal: preserve the receive clock by
                    # advancing the Phase 2 detectors through G.711 silence.
                    # The default remains fail-closed because probe/tone timing
                    # can be corrupted by missing media.
                    gap_context = dict(context)
                    gap_context["payload_samples"] = int(samples)
                    result = self.feed_g711(
                        bytes((_SILENCE[self.law],)) * int(samples),
                        codec, gap_context)
                    if not self._failed:
                        self.events.append(("phase2-rx-gap-filled", {
                            "samples": int(samples), "context": dict(context),
                        }))
                    return result
                if self._conceal_phase4_gap(int(samples), context):
                    return b""
                if self._conceal_phase3_gap(int(samples), context):
                    return b""
                self._rx_at += int(samples)
                stage = ("phase3" if self._phase3_session is not None
                         else "phase2")
                self._failed = True
                if stage == "phase3" and self._phase3_controller is not None:
                    self._phase3_controller.state = self._phase3_controller.FAILED
                else:
                    self._controller.state = self._controller.FAILED
                self.events.append((f"{stage}-failed", {
                    "reason": f"RTP gap during V.90 analogue-caller {stage.title()}",
                    "samples": int(samples), "context": dict(context),
                }))
        return b""

    def _upstream_preemphasis(self, baud: float, carrier: float):
        """A fresh V.34 5.4 pre-emphasis filter for one upstream burst, or None if flat.

        Index 0 is exactly flat, so it is left out rather than adding a no-op stage.
        A nonzero filter has a constant 64-sample (8 ms) group delay, the same as
        the V.34 caller's, applied uniformly to the burst.
        """
        index = int(getattr(self, "_phase3_preemph", 0) or 0)
        if index == 0:
            return None
        from v34_preemphasis import PreEmphasis
        return PreEmphasis(baud, carrier, index)

    def _conceal_phase4_gap(self, samples: int, context: dict) -> bool:
        """Erase an RTP gap while Phase 4 waits for the repeated MP/MP-prime.

        A lost 20 ms packet there ended a Patton 3120 call that had finished
        Phase 3 (2026-11-21). Bounded by the training gap limit and the same
        fill_silence opt-in as Phase 2; any other stage still fails closed.
        """
        phase4, session = self._phase4_controller, self._phase3_session
        receiver = None if session is None else getattr(session, "receiver", None)
        in_data = phase4 is not None and phase4.state == phase4.DATA
        limit = DATA_GAP_FILL_MAX_SAMPLES if in_data else self._v92_training_gap_max_samples
        if (phase4 is None or receiver is None or self._closed or self._failed
                or (self._phase2_gap_policy != "fill_silence" and not in_data)
                or samples > limit
                or receiver.state != receiver.PHASE3_DONE):
            return False
        if not phase4.conceal_downstream(samples):
            return False
        receiver.skip_phase4_samples(samples)
        # The Phase 2 adapter has its own contiguity guard: give it the gap as
        # silence, as the Phase 2 fill does. Once Phase 2 is over it takes the
        # samples and does nothing with them; a retrain begins with a new one.
        silence = np.full(samples, float(self._decoder(_SILENCE[self.law])))
        tx_now = max(self._clock.tx_now(), self._renderer.cursor)
        actions = self._adapter.feed(silence, rx_at=self._rx_at, tx_now=tx_now)
        if actions:
            self._renderer.submit(actions)
        self._rx_at += samples
        self.events.append(("phase4-rx-gap-concealed", {
            "samples": samples, "state": phase4.state, "context": dict(context)}))
        return True

    def _conceal_phase3_gap(self, samples: int, context: dict) -> bool:
        """Erase an RTP gap inside Phase 3 (Sd, TRN1d, Jd, DIL), where the receiver can.

        Same policy and bound as the Phase 2 and Phase 4 concealment; the receiver
        decides per signal (V90AnalogueDownstreamPhase3Receiver.conceal) and any
        state it can't handle still fails closed.
        """
        session, receiver = self._phase3_session, self._phase3_receiver
        if (session is None or receiver is None or self._closed or self._failed
                or self._phase2_gap_policy != "fill_silence"
                or samples > self._v92_training_gap_max_samples
                or self._phase3_start_rx_at is None
                or self._rx_at < self._phase3_start_rx_at
                or receiver.state == receiver.PHASE3_DONE):
            return False
        if receiver._next_sample is not None and receiver._next_sample != self._rx_at:
            return False
        state = receiver.state
        records = session.conceal_downstream(
            samples, at=self._clock.rx_to_media(self._rx_at), sequence_at=self._rx_at)
        if records is None:
            return False
        silence = np.full(samples, float(self._decoder(_SILENCE[self.law])))
        tx_now = max(self._clock.tx_now(), self._renderer.cursor)
        actions = self._adapter.feed(silence, rx_at=self._rx_at, tx_now=tx_now)
        if actions:
            self._renderer.submit(actions)
        self._rx_at += samples
        self.events.append(("phase3-rx-gap-concealed", {
            "samples": samples, "state": state, "context": dict(context)}))
        self._handle_phase3_records(records)
        return True

    def _in_data_mode(self) -> bool:
        """Whether a concealed gap lands in data a receiver can ride out.

        V.92 tolerates erased downstream frames; V.90 does only with ``phase4_data_fault_hold_ms``.
        """
        if self._v92_session is not None:
            return bool(getattr(self._v92_session, "connected", False))
        controller = self._phase4_controller
        # V.90 data gaps are erased by _conceal_phase4_gap (mapper alignment kept), not filled with silence,
        # which would decode as illegal Ucode 0 under power-fitted constellations.
        return False

    def feed_bytes(self, data: bytes) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("V.90 caller engine is closed")
            payload = bytes(data)
            if self._v34_fallback_engine is not None:
                self._v34_fallback_engine.feed_bytes(payload)
                return
            if self._v92_session is not None:
                self._v92_session.feed_bytes(payload)
                return
            if (self._phase4_controller is not None
                    and self._phase4_controller.lapm is not None):
                self._phase4_controller.feed_bytes(payload)
                return
            if len(self._queued_dte) + len(payload) > self._queue_limit:
                raise OverflowError("DTE queue exceeds 64 KiB before Phase 4")
            self._queued_dte.extend(payload)

    def _pump_tx_events(self) -> None:
        completed = self._renderer._completion.get("info0a-complete")
        if completed is not None and completed <= self._renderer.cursor \
                and completed != self._reported_completion:
            self._reported_completion = completed
            actions = self._adapter.feed_tx_complete(
                "info0a_complete", media_at=completed,
                tx_now=max(self._clock.tx_now(), self._renderer.cursor))
            self._renderer.submit(actions)
        # INFO1a's handoff is scheduled when the controller selects a mode,
        # which can be ahead of the media cursor. Do not replace the renderer
        # with the V.34 engine until the complete INFO1a has actually gone on
        # the wire; otherwise its tail is truncated and the peer never sees a
        # CRC-valid frame.
        pending = self._pending_v34_fallback_handoff
        if (pending is not None and pending.at <= self._renderer.cursor
                and self._v34_fallback_engine is None):
            self._start_v34_fallback(pending.mode)
            self._pending_v34_fallback_handoff = None

        while self._reported_handoffs < len(self._renderer.handoffs):
            handoff = self._renderer.handoffs[self._reported_handoffs]
            self.events.append(("phase2-handoff", {
                "signal": handoff.signal, "at": handoff.at,
                "mode": handoff.mode,
            }))
            self._reported_handoffs += 1
            if handoff.signal.startswith("handoff-retrain-"):
                if handoff.signal == "handoff-retrain-v90-phase2":
                    self._start_phase2_retrain(handoff)
                else:
                    self._failed = True
                    self.events.append((
                        "phase2-failed",
                        f"unsupported V.90 retrain handoff ({handoff.signal})"))
            elif handoff.signal == "handoff-v34-answer-phase3":
                self._pending_v34_fallback_handoff = handoff
                if handoff.at <= self._renderer.cursor:
                    self._start_v34_fallback(handoff.mode)
                    self._pending_v34_fallback_handoff = None

    def _start_phase2_retrain(self, handoff) -> None:
        """Restart V.90 Phase 2 after its bounded recovery handoff, at most PHASE2_RETRAIN_MAX times."""
        info0d = self._controller.info0d
        if (self._phase2_retrain_attempts >= PHASE2_RETRAIN_MAX
                or self._phase3_retrain_attempts - self._v92_cpt_retrains >= 1):
            self._controller.state = self._controller.FAILED
            self._failed = True
            self.events.append(("phase2-retrain-failed", {
                "reason": ("V.90 Phase-2 retrain limit reached"
                           if self._phase2_retrain_attempts >= PHASE2_RETRAIN_MAX else
                           "V.90 Phase-3 recovery already used"),
                "handoff": handoff.signal,
                "attempts": self._phase2_retrain_attempts,
                "safe_disconnect": True,
            }))
            self.events.append(("phase2-failed",
                                "bounded V.90 retrain recovery exhausted"))
            from call_ladder import ladder_of
            ladder_of(self).record("retrain", "V.90 phase-2 retrain", None, admitted=None,
                                   attempts=self._phase2_retrain_attempts)
            ladder_of(self).clear_down("bounded V.90 retrain recovery exhausted")
            return
        if not isinstance(info0d, dict) or not info0d:
            self._controller.state = self._controller.FAILED
            self._failed = True
            self.events.append(("phase2-retrain-failed", {
                "reason": "V.90 Phase-2 retrain lacks retained INFO0d",
                "handoff": handoff.signal,
                "safe_disconnect": True,
            }))
            return

        old = self._controller
        media_at = max(int(handoff.at or 0), self._tx_media,
                       self._renderer.cursor)
        controller = V90AnalogueCallerPhase2(
            l2_base_samples=int(self._profile.get("l2_base_samples", 4400)),
            prefer_v90=bool(self._profile.get("prefer_v90", True)),
            v34_mode=int(self._profile.get("v34_mode", 5)),
            late_l2_echo_policy=self._profile.get(
                "phase2_late_l2_echo_policy", DEFAULT_LATE_L2_ECHO_POLICY),
            late_l2_echo_max_samples=int(self._profile.get(
                "phase2_late_l2_echo_max_samples", 0)),
            accept_early_peer_recovery=bool(self._profile.get(
                "phase2_accept_early_peer_recovery", True)),
            info1d_timeout_retrain=False)
        adapter = V90AnaloguePhase2Adapter(
            controller, rx_to_media=self._clock.rx_to_media)
        actions = adapter.start_v90_retrain_initiation(
            media_at, info0d=info0d)
        renderer = V90AnaloguePhase2Transmitter(
            info0a_fields=dict(self._profile.get("info0a_fields", {})),
            info1a_builder=self._build_info1a,
            probe_builder=probing_signal,
            nominal_peak=float(self._profile["nominal_peak"]),
            probe_rms=self._probe_rms,
            start_at=media_at)
        renderer.submit(actions)
        self._controller = controller
        self._adapter = adapter
        self._renderer = renderer
        self._phase2_retrain_attempts += 1
        from call_ladder import ladder_of
        ladder_of(self).record("retrain", "V.90 phase-2 retrain", None, admitted="phase2-limit",
                               attempt=self._phase2_retrain_attempts, limit=PHASE2_RETRAIN_MAX)
        self._reported_completion = None
        self._reported_handoffs = 0
        self._pending_v34_fallback_handoff = None
        self._phase4_timeout_at = None
        self._last_state = controller.state
        self.events.append(("phase2-retrain-started", {
            "media_at": media_at,
            "attempt": self._phase2_retrain_attempts,
            "previous_state": old.state,
            "retained_info0d": True,
            "same_engine": True,
            "initial_silence_ms": 70,
            "tone_b_watchdog_ms": 5000,
        }))

    def _v34_fallback_max_rate(self) -> int:
        # nothing above 28800 with a peer whose INFO0d says it has no 1664-point constellations
        return min(int(self._profile.get("v34_fallback_max_rate") or 33600),
                   v34_negotiation.peer_top(self._controller.info0d) * 2400)

    def _v34_fallback_min_rate(self) -> int:
        return int(self._profile.get("v34_fallback_min_rate") or 2400)

    def _start_v34_fallback(self, rate_index: int | None) -> None:
        if self._v34_fallback_profile is None:
            self._failed = True
            self.events.append(("phase2-failed",
                                "V.34 fallback handoff has no selected profile"))
            return
        info1d, selected_index = self._v34_fallback_profile
        if rate_index is not None and int(rate_index) != selected_index:
            raise ValueError("V.34 fallback handoff rate differs from selected profile")
        rate = min(self._v34_fallback_max_rate(),
                   max(2400, int(info1d["blocks"][selected_index]["max_rate"]) * 2400))
        lowest = self._v34_fallback_min_rate()
        from v34_answer_modem import V34AnswerModem
        if self._v34_fallback_engine is not None:
            return
        if rate < lowest:
            self._failed = True
            self.events.append(("phase2-failed", {
                "reason": "the V.34 rate this line offers is below the configured minimum",
                "data_rate_ceiling": rate, "minimum": lowest}))
            return
        fallback = V34AnswerModem(
            fs=FS, data_rate=rate, min_data_rate=lowest,
            rms=self._phase3_rms, with_v8=False)
        fallback.begin_v90_v34_fallback(info1d, selected_index,
                                        round_trip_samples=self._measured_round_trip_samples() or None,
                                        peer_info0=self._controller.info0d)
        if self._queued_dte:
            fallback.feed_bytes(bytes(self._queued_dte))
            self._queued_dte.clear()
        self._v34_fallback_engine = fallback
        capture_callback = getattr(
            self, '_dce_v34_fallback_capture_callback', None)
        if callable(capture_callback):
            capture_callback(fallback, kind='v90-v34-fallback')
        self.events.append(("phase2-v34-fallback-started", {
            "symbol_rate_index": selected_index,
            "baud": v34_tx.SYMBOL_RATES[selected_index],
            "data_rate_ceiling": rate,
        }))
        _write_test_phase3_marker("caller", self._rx_at)

    def _start_phase3_retrain(self, *, media_at: int, reason: str,
                              rate_fallback: bool = False, data_retrain: bool = False) -> None:
        """Start an analogue-initiated V.90 retrain from a failed Phase 3.

        V.90 §9.3 permits the analogue modem to initiate retrain, and §9.5.2.1
        defines the Tone-A/Tone-B preamble. Keep the retry count bounded and
        fail closed if there is no retained V.90 negotiation state.
        """
        info0d = self._controller.info0d
        retry_limit = (_PHASE4_RATE_FALLBACK_MAX_RETRIES
                       if rate_fallback else 1)
        if self._phase3_retrain_attempts >= retry_limit and not data_retrain:
            self._failed = True
            self.events.append(("phase3-retrain-failed", {
                "reason": "V.90 Phase-3 retrain limit reached",
                "rate_fallback": bool(rate_fallback),
                "attempts": self._phase3_retrain_attempts,
                "limit": retry_limit,
                "safe_disconnect": True,
            }))
            return
        if (rate_fallback
                and self._phase3_retrain_attempts
                > self._phase4_rate_fallback_attempts):
            self._failed = True
            self.events.append(("phase3-retrain-failed", {
                "reason": "non-rate Phase-3 recovery already used",
                "rate_fallback": True,
                "safe_disconnect": True,
            }))
            return
        if not isinstance(info0d, dict) or not info0d:
            self._failed = True
            self.events.append(("phase3-retrain-failed", {
                "reason": "V.90 Phase-3 retrain lacks retained INFO0d",
                "safe_disconnect": True,
            }))
            return

        previous_phase3 = (None if self._phase3_controller is None else
                            self._phase3_controller.state)
        controller = V90AnalogueCallerPhase2(
            l2_base_samples=int(self._profile.get("l2_base_samples", 4400)),
            prefer_v90=True,
            v34_mode=int(self._profile.get("v34_mode", 5)),
            late_l2_echo_policy=self._profile.get(
                "phase2_late_l2_echo_policy", DEFAULT_LATE_L2_ECHO_POLICY),
            late_l2_echo_max_samples=int(self._profile.get(
                "phase2_late_l2_echo_max_samples", 0)),
            accept_early_peer_recovery=bool(self._profile.get(
                "phase2_accept_early_peer_recovery", True)),
            info1d_timeout_retrain=False)
        adapter = V90AnaloguePhase2Adapter(
            controller, rx_to_media=self._clock.rx_to_media)
        actions = adapter.start_v90_retrain_initiation(
            int(media_at), info0d=info0d)
        renderer = V90AnaloguePhase2Transmitter(
            info0a_fields=dict(self._profile.get("info0a_fields", {})),
            info1a_builder=self._build_info1a,
            probe_builder=probing_signal,
            nominal_peak=float(self._profile["nominal_peak"]),
            probe_rms=self._probe_rms,
            start_at=int(media_at))
        self._controller = controller
        self._adapter = adapter
        self._renderer = renderer
        self._renderer.submit(actions)
        self._reported_completion = None
        self._reported_handoffs = 0
        self._pending_v34_fallback_handoff = None
        self._phase3_controller = None
        self._phase3_receiver = None
        self._phase3_session = None
        self._phase3_tx = None
        self._phase3_start_at = None
        self._phase3_start_rx_at = None
        self._phase3_expected_dil = b""
        self._phase3_received_dil.clear()
        # Every new Phase 3 must negotiate a fresh Jd and deliver a fresh DIL.
        # Carrying either observation across retrain can make Phase 4 select
        # a rate from stale channel data.
        self._phase3_ja_descriptor = None
        self._phase3_jd_descriptor = None
        self._phase4_downstream_selection = None
        self._phase3_baud = None
        self._phase3_carrier = None
        self._phase4_controller = None
        self._phase4_media = None
        self._phase4_cpt_decisions = None
        self._phase4_pending_decisions.clear()
        self._phase4_initial_octets = 0
        self._phase4_timeout_at = None
        self._phase4_start_at = None
        self._reported_phase4_events = 0
        if not data_retrain:
            self._phase3_retrain_attempts += 1
        self._last_state = controller.state
        self.events.append(("phase3-retrain-started", {
            "at": int(media_at),
            "reason": reason,
            "attempt": self._phase3_retrain_attempts,
            "previous_phase3_state": previous_phase3,
            "retained_info0d": True,
            "analog_tone_a_after_silence_ms": 70,
            "tone_b_watchdog_ms": 5000,
        }))

    def _pump_timer(self) -> None:
        now = max(self._clock.tx_now(), self._renderer.cursor)
        if (not self._failed and not self.connected
                and self._phase4_rate_fallback_attempts > 0
                and self._phase4_rate_fallback_started_at is not None
                and now >= (self._phase4_rate_fallback_started_at
                            + _PHASE4_RATE_FALLBACK_BUDGET_SAMPLES)):
            self._failed = True
            self._phase4_timeout_at = None
            self.events.append(("phase4-rate-walkdown-exhausted", {
                "reason": "connect_time_budget_expired",
                "attempts": self._phase4_rate_fallback_attempts,
                "budget_samples": _PHASE4_RATE_FALLBACK_BUDGET_SAMPLES,
                "elapsed_samples": max(
                    0, now - self._phase4_rate_fallback_started_at),
            }))
            return
        actions = self._adapter.tick(media_now=now)
        if actions:
            self._renderer.submit(actions)
        if self._phase3_controller is not None:
            actions = self._phase3_controller.tick(now)
            if actions:
                details = [
                    {"signal": action.signal, "at": action.at}
                    for action in actions]
                self.events.append(("phase3-timeout", details))
                if any(action.signal == "handoff-retrain"
                       for action in actions):
                    # V.90's Phase 3 did not complete: the retrain offers V.34 instead (one retrain, as before).
                    # Retained live calls with this retrain (Astound 2026-11-27, Neo-Vintage 2026-12-19) both
                    # failed V.90 again; the profile key phase3_failure_retrain_selects_v34=false retries V.90.
                    # The peer stays in V.90 Phase 2 for any later retrain (9.2.1.1.8), whatever we choose here.
                    self._note_v90_startup_failed()
                    self._start_phase3_retrain(
                        media_at=now,
                        reason="V.90 Phase-3 recovery timer expired")
                else:
                    self._failed = True
        if self._v92_training_until is not None:
            session = self._v92_session
            link = None if session is None else session.lapm
            if session is None or self._connected_now():
                self._v92_training_until = None
            elif (now >= self._v92_training_until and session.connected and link is not None
                    and not link.v42_resolved and self._v92_frames_since_training(link) > 0):
                # In data with LAPM still establishing and the peer's frames decoding since this training began (a
                # link carried across a retrain keeps its old count, which says nothing about this one): a late but healthy connect,
                # so LAPM's own window (N400 + 1 rounds of T401) decides. With no valid frame at all the downstream
                # is not being read - live 2026-12-16 21:41, a +40 ms step in training: the UA was sent eleven
                # times and never decoded - so it retrains below while the link is still establishing, and the
                # retrained session carries it on. Waiting for "lost" would end the call instead.
                pass
            elif now >= self._v92_training_until and not self._failed:
                self._v92_training_until = None
                self._retrain_from_v92_phase3("V.92 training did not reach data in time", raise_dither=False)
                return
        if (self._phase4_timeout_at is not None and self._v92_session is None
                and self.phase4_state == "data"):
            # V.90 9.4.2 bounds the training, not the link: once Phase 4 is in data, LAPM's establishment runs on
            # its own window (V42Layer: N400 retries of the derived T401), so this bound stops here.
            self._phase4_timeout_at = None
        if (self._phase4_timeout_at is not None
                and now >= self._phase4_timeout_at and not self.connected):
            self.events.append(("phase4-timeout", {
                "reason": "caller Phase 4 did not establish LAPM",
                "state": self.phase4_state,
            }))
            self._phase4_timeout_at = None
            # A timeout can mean missing CP/Ed/LAPM traffic after B1d passed.
            # Only an explicit B1d qualification failure can justify a DRN
            # step-down; timeouts fail closed without pretending B1d failed.
            self._failed = True

    def _maybe_start_phase3(self) -> None:
        if self._phase3_session is not None or self._v92_session is not None:
            return
        if (self._controller.state != self._controller.COMPLETE
                or self._controller.mode != 6
                or not self._controller.info1d):
            return
        start_at = self._renderer._completion.get("info1a-complete")
        if start_at is None:
            return
        if self._v92_selected:
            protocols = int(self._negotiation.get("protocols", 0))
            from v92_qualification_helpers import lapm_detect_required
            # The complete module graph and Phase-3 state were prepared when
            # this opted-in call's factory ran, before RTP media.
            self._v92_session = self._v92_prepared_session
            self._v92_prepared_session = None
            carried = getattr(self, "_v92_carried_lapm", None)
            if self._v92_session is not None:
                # The renegotiation-loop rule judges how long data held against this (v92_analogue_session).
                self._v92_session.round_trip_samples = self._measured_round_trip_samples() or None
            if self._v92_session is not None and carried is not None:
                self._v92_session.inherited_lapm = carried
                self._v92_carried_lapm = self._v90_carried_lapm = None
            if self._v92_session is None:
                # Defensive invariant: never leave the receive callback to
                # import/construct the V.92 engine on first use.
                self._v92_selected = False
                self._failed = True
                self.events.append(("v92-prewarm-missing", {
                    "reason": "selected V.92 without prepared session"}))
                return
            from v92_qualification_helpers import lapm_detect_required
            self._v92_session._lapm_detect = lapm_detect_required(
                protocols)
            self._v92_start_at = int(start_at)
            # V.90 9.4.2's bound on the same training, from the same point (INFO1a). Nothing else ends it when one
            # side waits for a signal that a delay step hid from the other.
            trip = self._measured_round_trip_samples()
            self._v92_training_until = int(start_at) + (15 * FS + 5 * trip if trip else 20 * FS)
            # The link carried across a retrain waits in session.inherited_lapm until the session adopts it in data;
            # take it from here, where it is still in hand, or the adopted link would look new and its old frames count.
            baseline = getattr(carried if carried is not None else self._v92_session.lapm, "_v42", None)
            self._v92_training_frames = (baseline, getattr(baseline, "rx_frames_ok", 0))
            self._v92_start_rx_at = self._clock.media_to_rx(self._v92_start_at)
            self._v92_tx_cursor = int(start_at)
            self.kind = "v92"
            self.events.append(("v92-phase3-start", {
                "tx_sample": self._v92_start_at,
                "rx_sample": self._v92_start_rx_at,
                "direct_lapm": bool(protocols & V8_PROTOCOL_LAPM_V42),
            }))
            if self._queued_dte:
                self._v92_session.feed_bytes(bytes(self._queued_dte))
                self._queued_dte.clear()
            return
        # The signal builder owns INFO1a fields; the selected baud is the
        # profile's analogue symbol-rate index, and the far-end INFO1d block
        # supplies its permitted carrier choice.
        rate_index = int(self._profile_info1a_fields.get(
            "analog_symbol_rate", 5))
        if not 0 <= rate_index < len(v34_tx.SYMBOL_RATES):
            raise ValueError("negotiated analogue symbol-rate index is invalid")
        baud = float(v34_tx.SYMBOL_RATES[rate_index])
        blocks = self._controller.info1d.get("blocks")
        if not isinstance(blocks, list) or len(blocks) != 6:
            raise ValueError("negotiated INFO1d must contain six rate blocks")
        carrier_index = int(blocks[rate_index].get("hi_carrier", 0))
        carriers = v34_tx.CARRIERS.get(round(baud))
        if carriers is None or not 0 <= carrier_index < len(carriers):
            raise ValueError("negotiated INFO1d has an invalid caller carrier")

        if self._dil_codewords:
            # Keep the established one-level DIL on the production path. The
            # experimental multilevel descriptor is useful for margin studies,
            # but changes the upstream waveform and is not required to select
            # a downstream rate from the peer's Jd capability mask.
            h0 = self._dil_codewords // 6 - 1
            ja_fields = dict(
                N=1, LSP=1, LTP=1, SP=[0], TP=[0],
                H=[h0] + [0] * 7, REF=[0] * 8, Ucodes=[0])
        else:
            ja_fields = dict(
                N=0, LSP=1, LTP=1, SP=[0], TP=[0], H=[0] * 8,
                REF=[0] * 8, Ucodes=[])
        ja_bits = v90.build_ja_descriptor(**ja_fields)
        descriptor = v90.parse_ja_descriptor(ja_bits)
        if descriptor is None or descriptor.get("valid") is not True:
            raise ValueError("local caller Ja descriptor did not validate")
        self._phase3_ja_descriptor = descriptor
        self._phase3_expected_dil = dil_g711_codewords(descriptor, self.law)
        round_trip = self._measured_round_trip_samples()
        self._phase3_controller = V90AnalogueCallerPhase3(
            baud=baud, ja_bits=ja_bits, descriptor=descriptor,
            sd_timeout_ms=self._phase3_sd_timeout_ms,
            round_trip_samples=round_trip)
        self._phase3_receiver = V90AnalogueDownstreamPhase3Receiver(
            int(self._profile_info1a_fields.get("uinfo", 90)), self.law)
        if round_trip:
            # J-prime-d answers our S, so it can't arrive sooner than half the
            # measured round trip after S starts (lets a gap there be erased).
            self._phase3_receiver.jprime_min_delay = int(round_trip) // 2
        # INFO1d names the pre-emphasis filter for the selected symbol rate; it
        # applies to every upstream burst from Phase 3 on (review #992: it was
        # read nowhere, so a nonzero index was silently sent flat).
        self._phase3_preemph = int(blocks[rate_index].get("preemph", 0))
        self._phase3_tx = V90AnaloguePhase3Transmitter(
            self._phase3_controller, carrier=carriers[carrier_index],
            preemphasis=self._upstream_preemphasis(baud, carriers[carrier_index]),
            rms=self._phase3_rms)
        self._phase3_baud = baud
        self._phase3_carrier = float(carriers[carrier_index])
        self._phase3_session = V90AnaloguePhase3Session(
            self._phase3_controller, self._phase3_receiver, self._phase3_tx)
        self._phase3_start_at = int(start_at)
        self._phase3_start_rx_at = self._clock.media_to_rx(self._phase3_start_at)
        actions = self._phase3_session.start(self._phase3_start_at)
        self.events.append(("phase3-start", {
            "at": self._phase3_start_at, "baud": baud,
            "carrier": carriers[carrier_index],
            "dil_codewords": len(self._phase3_expected_dil),
            "round_trip_samples": round_trip,
            "preemphasis_index": self._phase3_preemph,
            "initial_actions": [action.signal for action in actions],
        }))

    def _feed_v92(self, raw_g711: bytes) -> bytes:
        session = self._v92_session
        boundary = self._v92_start_rx_at
        if session is None or boundary is None or not raw_g711:
            return b""
        rx_start = self._rx_at - len(raw_g711)
        if rx_start + len(raw_g711) <= boundary:
            return b""
        offset = max(0, boundary - rx_start)
        payload = raw_g711[offset:]
        if payload:
            samples = LAWS[self.law].levels(payload)
            session.feed(samples)
        while self._v92_events_reported < len(session.events):
            name, details = session.events[self._v92_events_reported]
            self.events.append((str(name), details))
            self._v92_events_reported += 1
        if session.stage == "failed":
            if getattr(session, "retrain_requested", False):
                received = session.take_received()
                self._retrain_from_v92_phase3(
                    getattr(session, "retrain_reason", None)
                    or "V.92 digital modem did not acknowledge CPt with R-bar-i")
                return received
            self._failed = True
            self.events.append(("v92-caller-failed", {
                "reason": "V.92 analogue session entered failed state"}))
        elif session.lapm is not None and self._in_data_mode() and self._v92_data_retrains < _V92_DATA_RETRAIN_LIMIT:
            deaf = session.lapm.v42_unheard()
            if deaf:
                received = session.take_received()
                self._retrain_from_v92_phase3(deaf, raise_dither=False)
                return received
        return session.take_received()

    def _note_peer_upstream_cap(self, phase4) -> None:
        """Keep, for this call, the upstream ceiling the peer asked for before it retrained.

        A Patton 3120 asked to step 28800 down to 26400 by rate renegotiation; when that went unanswered, or after it
        completed, its Tone B retrain went back to 28800 and the link failed again; capped at 26400 the same line ran
        clean (2026-11-22). The peer's own MP request is the measure; with Rd seen but no MP decoded, one rate step
        below the current upstream.
        """
        if phase4 is None:
            return
        requested = getattr(phase4, "peer_requested_upstream", None)
        current = getattr(getattr(phase4, "upstream_profile", None), "rate", None)
        cap = None
        if isinstance(requested, int) and requested > 0:
            cap = requested
        elif getattr(phase4, "rd_seen", False) and isinstance(current, (int, float)) and current > 4800:
            cap = int(current) - 2400
        local = getattr(phase4, "local_upstream_cap", None)
        if isinstance(local, int) and local > 0 and (cap is None or local < cap):
            cap = local                    # our own step-down, made because the peer was not hearing us
        if cap is not None and (self._upstream_cap is None or cap < self._upstream_cap):
            self.events.append(("upstream-cap-from-peer", {"cap": cap, "previous": self._upstream_cap,
                                                           "peer_requested": requested, "current": current}))
            self._upstream_cap = cap

    def _note_v90_startup_failed(self) -> None:
        """V.90's startup failed on this line: the retrain selects V.34 in INFO1a (V.90 9.2.2.1.9).

        Only before the first connect. A link that has carried data is kept by V.90's retrain, and the V.34 fallback
        starts a fresh V.34 engine with no carried link. A LAPM object made at MP before any connect (unresolved, no
        data delivered) does not count: it carries nothing to lose. Profile key phase3_failure_retrain_selects_v34=false
        retries V.90 instead."""
        if self._was_connected:
            return
        self._v34_after_v90_phase3_failure = bool(self._profile.get("phase3_failure_retrain_selects_v34", True))

    def _retrain_from_v90_data(self, reason: str) -> None:
        """Answer the digital modem's retrain from V.90 Phase 4/data (9.5.2.2): 70 ms silence, Tone A, Phase 2.

        The V.42 link is carried into whichever Phase 4 follows (V.90 or V.92) and carrier stays up meanwhile.
        """
        media_at = max(self._clock.tx_now(), self._tx_media)
        phase4 = self._phase4_controller
        self._v90_data_retrains += 1
        self._tone_b.reset()
        if self._v90_data_retrains > _V90_DATA_RETRAIN_LIMIT:
            self._failed = True
            self._data_retrain_active = False
            self.events.append(("phase3-retrain-failed", {
                "reason": "V.90 data-mode retrain limit reached",
                "attempts": self._v90_data_retrains - 1, "limit": _V90_DATA_RETRAIN_LIMIT,
                "safe_disconnect": True}))
            return
        # A retrain before MP has not adopted the link carried from the last one yet: carry that instead.
        link = None if phase4 is None else (phase4.lapm or getattr(phase4, "carried_lapm", None))
        if link is not None:
            self._v90_carried_lapm = self._v92_carried_lapm = link
            self._data_retrain_active = True
        self._note_peer_upstream_cap(phase4)
        # The digital modem gave up on V.90's startup (Tone B in Phase 4 before any connect): as when our own Phase-3
        # timer fires, the retrain selects V.34. Neo-Vintage BBS, 2026-12-19: Tone B at 30.5 s in wait-MP; the next
        # V.90 attempt cost 15 s more, and V.34 was in data 5.9 s after it was finally selected.
        self._note_v90_startup_failed()
        self.events.append(("v90-tone-b-retrain", {"reason": reason, "at": int(media_at),
                                                   "retrain": self._v90_data_retrains,
                                                   "lapm_carried": link is not None}))
        self._start_phase3_retrain(media_at=media_at, reason=reason, data_retrain=True)

    def _retrain_from_v92_phase3(self, reason: str, raise_dither: bool = True) -> None:
        """Drop the stalled V.92 session and start an analogue-initiated retrain (V.92 9.5.2.2, 9.7.2.1).

        A fresh session (about 2 ms to build) takes the next Phase 3 if the retrain selects V.92 again; the
        retrain itself is the bounded V.90 Phase-3 recovery, so a second stall disconnects."""
        media_at = max(self._clock.tx_now(), self._tx_media)
        old = self._v92_session
        from_data = old is not None and getattr(old, "lapm", None) is not None
        if from_data:
            # A retrain from data: keep the established V.42 link for the next session (V.42 survives retrains).
            self._v92_carried_lapm = self._v90_carried_lapm = old.lapm
            self._data_retrain_active = True
        inherited = None if old is None else getattr(old, "inherited_lapm", None)
        if not from_data and inherited is not None:
            # A retrain before this session adopted the link carried from the last one (it adopts it only in data):
            # carry that link again, as the V.90 path does with carried_lapm, or V.42's state is lost with the session.
            self._v92_carried_lapm = self._v90_carried_lapm = inherited
            self._data_retrain_active = True
        retry_profile = self._profile
        if from_data:
            # The digital modem reached data, then rejected our upstream at the rate it chose (Astound: 44,000, twice
            # in one call, 2026-11-22). Offering the same TRN2u again gets the same rate, so each such retrain raises
            # the TRN2u dither one step, lowering the rate the peer assigns; bounded per call.
            self._v92_data_retrains += 1
            if self._v92_data_retrains > _V92_DATA_RETRAIN_LIMIT:
                self._failed = True
                self.events.append(("phase3-retrain-failed", {
                    "reason": "V.92 data-mode retrain limit reached",
                    "attempts": self._v92_data_retrains - 1, "limit": _V92_DATA_RETRAIN_LIMIT,
                    "safe_disconnect": True}))
                return
            previous = self._v92_trn2u_noise
            options = getattr(self._v92_session, "_upstream_options", None)
            if isinstance(options, dict):                 # the session's rung: renegotiations climb and descend it
                previous = float(options.get("trn2u_noise", previous))
            if raise_dither:
                self._v92_trn2u_noise = next((step for step in _V92_RETRY_TRN2U_NOISE if step > previous + 1e-9),
                                             max(previous, _V92_RETRY_TRN2U_NOISE[-1]))
                self.events.append(("v92-retry-dither", {"retrain": self._v92_data_retrains,
                                                         "trn2u_noise_from": previous,
                                                         "trn2u_noise_to": self._v92_trn2u_noise}))
            else:                                         # not a rate rejection (a media gap): keep the rung
                self._v92_trn2u_noise = previous
            retry_profile = {**self._profile, "v92_trn2u_noise": self._v92_trn2u_noise}
        # The call metrics report the live session's link; keep the one this retrain ends, or a V.90 fallback loses
        # the V.92 rates it ran at (2026-11-27, LU 4000 call 1).
        report = getattr(self._v92_session, "link_report", None)
        if callable(report):
            try:
                self.events.append(("v92-session-ended", report()))
            except Exception as exc:                      # diagnostics must not stop the retrain
                self.events.append(("v92-session-ended", {"error": str(exc)}))
        self._v92_session = None
        self._v92_start_at = self._v92_start_rx_at = self._v92_tx_cursor = None
        self._v92_events_reported = 0
        self.kind = "v90"
        try:
            self._v92_prepared_session = prepare_v92_analogue_session(retry_profile, self.law)
        except Exception as exc:  # V.92 is optional; the retrain can still select V.90.
            self._disable_v92_offer()
            self.events.append(("v92-prewarm-failed", {
                "error": f"{type(exc).__name__}: {exc}", "fallback": "v90"}))
        self.events.append(("v92-phase3-retrain", {"reason": reason, "at": int(media_at)}))
        if self._phase3_retrain_attempts < 1:
            self._v92_cpt_retrains += 1
        self._start_phase3_retrain(media_at=media_at, reason=reason, data_retrain=from_data)

    def _feed_phase3(self, raw_g711: bytes) -> None:
        if (self._phase3_session is None or self._phase3_start_at is None
                or self._phase3_controller is None):
            return
        rx_start = self._rx_at - len(raw_g711)
        phase3_start_rx = self._phase3_start_rx_at
        if phase3_start_rx is None or rx_start + len(raw_g711) <= phase3_start_rx:
            return
        offset = max(0, phase3_start_rx - rx_start)
        codewords = raw_g711[offset:]
        if not codewords:
            return
        sequence_at = rx_start + offset
        last = self.events[-1][1] if self.events else None
        if (self._phase4_controller is not None and isinstance(last, dict) and last.get("event") == "phase4_codewords"
                and self._phase3_session.pass_to_phase4(len(codewords), sequence_at)):
            self._feed_phase4(codewords)                    # what follows would come to this, for nearly every packet
            return
        start_at = self._clock.rx_to_media(sequence_at)
        records = self._phase3_session.feed_downstream_g711(
            codewords, at=start_at, sequence_at=sequence_at)
        self._handle_phase3_records(records)

    def _handle_phase3_records(self, records) -> None:
        phase4_tail = bytearray()
        phase4_ready_at = None
        for record in records:
            details = dict(record["details"])
            if record["event"] == "jd":
                self._phase3_jd_descriptor = dict(details.get("descriptor") or {})
            elif record["event"] == "dil_codewords":
                chunk = bytes(details.pop("codewords"))
                self._phase3_received_dil.extend(chunk)
                details["codeword_count"] = len(chunk)
            elif record["event"] == "phase4_codewords":
                chunk = bytes(details.pop("codewords"))
                phase4_tail.extend(chunk)
                last = self.events[-1][1] if self.events else None
                if (not record.get("actions") and isinstance(last, dict)
                        and last.get("event") == "phase4_codewords"):
                    continue                    # there is one for every packet of the call: the first of a run will do
                details["codeword_count"] = len(chunk)
            for action in record.get("actions", ()):
                if action.signal == "phase4-ready":
                    phase4_ready_at = int(action.at)
            self.events.append(("phase3-event", {
                "event": record["event"], "at": int(record["at"]),
                "details": details,
            }))
        if self._phase4_controller is None and self._phase3_controller.phase4_ready:
            received_dil = bytes(self._phase3_received_dil)
            if len(received_dil) != len(self._phase3_expected_dil):
                self._failed = True
                self._phase3_controller.state = self._phase3_controller.FAILED
                self.events.append(("phase3-failed", {
                    "reason": "caller received an incomplete DIL sequence",
                    "received": len(self._phase3_received_dil),
                    "expected": len(self._phase3_expected_dil),
                }))
                return
            matches = dil_codewords_match(
                self._phase3_expected_dil, received_dil, self.law)
            if not any(name == "phase3-ready" for name, _ in self.events):
                self.events.append(("phase3-ready", {
                    "dil_codewords": len(self._phase3_received_dil),
                    "exact": received_dil == self._phase3_expected_dil,
                    "matches_descriptor": matches,
                }))
            self._start_phase4(phase4_ready_at)
        if phase4_tail:
            self._feed_phase4(bytes(phase4_tail))

    @staticmethod
    def _supported_upstream_mask(baud: float) -> int:
        """CP bits 36:48 for every upstream rate (4800..33600) our transmitter carries at ``baud``, either shaping.

        The digital modem picks the highest rate in both masks under its MP maximum (V.90 9.4.2.4), so a sparse
        mask strands it below what both ends can do: 0x1081 held a Patton 3120 (max 28800) at 21600 (2026-11-22).
        """
        from v34_negotiation import supported
        mask = 0
        for bit in range(13):
            rate = 4800 + 2400 * bit
            if supported(rate, float(baud), shaping=False) and supported(rate, float(baud), shaping=True):
                mask |= 1 << bit
        return mask or 0x1081

    def _design_phase4_constellations(self, cpt_fields, cp_fields, selection, jd_rate_mask) -> bool:
        """Fit CPt and CP to the digital modem's power limits (V.90 8.5.2, Tables 15 and 17); lower DRN if CP can't.

        The full 128-code sets were 17 dB over a Patton 3120's -12 dBm0 limit; it answered with one PCM code and
        never sent MP (2026-11-22). Automatic sets meet both limits: Table 15 for INFO0d's maximum power, and CP
        within the CPt actually sent + 3 dB. Masks a profile sets explicitly are kept but checked, and an excess
        is reported (review #1001: an explicit CPt used to leave the automatic CP unchecked against it).
        Profile ``phase4_power_limited_constellations: false`` keeps the old sets unchecked.
        """
        if not self._profile.get("phase4_power_limited_constellations", True):
            return True
        info0d = self._controller.info0d if isinstance(self._controller.info0d, dict) else {}
        code = info0d.get("max_power")
        if not isinstance(code, int) or not 0 <= code <= 31:
            self.events.append(("phase4-constellations", {"skipped": "INFO0d has no maximum power"}))
            return True
        from v90_constellation import (DATA_OVER_TRAINING, TRAINING_K_RANGE, average_power,
                                       design, power_limit)
        limit = power_limit(code)
        report = {"info0d_max_power": code, "max_dbm0": -0.5 * (code + 1), "limit_rms": round(limit ** 0.5),
                  "measured_at": "codec output" if info0d.get("power_at_codec") else "digital terminals"}

        def power_of(fields, k):
            masks = [tuple(m) for m in fields["tx_masks"]]
            return average_power([masks[i] for i in fields["selectors"]], k, self.law)

        def reject(reason, **details):
            self._failed = True
            self.events.append(("phase4-rate-rejected", {"reason": reason, **details, **report}))
            return False

        sr = int(cpt_fields.get("spectral_sign_bits", 0) or 0)
        k_cpt = int(cpt_fields["drn"]) + 8 - (6 - sr)
        if not TRAINING_K_RANGE[0] <= k_cpt <= TRAINING_K_RANGE[1]:
            return reject("CPt K is outside Table 17 (6..24)", k=k_cpt, drn=int(cpt_fields["drn"]), sr=sr)
        if "tx_masks" not in self._profile.get("phase4_cpt_fields", {}):
            fitted = design(k_cpt, limit, self.law)
            if fitted is None:
                return reject("no CPt constellation fits the power limit", k=k_cpt)
            cpt_fields["selectors"], cpt_fields["tx_masks"] = fitted
        try:
            cpt_power = power_of(cpt_fields, k_cpt)
        except ValueError as exc:
            return reject(f"configured CPt cannot carry K bits: {exc}", k=k_cpt)
        report["cpt"] = {"k": k_cpt, "moduli": [len(cpt_fields["tx_masks"][i]) for i in cpt_fields["selectors"]],
                         "rms": round(cpt_power ** 0.5)}
        if cpt_power > limit:
            self.events.append(("phase4-constellation-over-limit", {"which": "configured CPt",
                                                                    "rms": round(cpt_power ** 0.5), **report}))
        cp_limit = min(limit, DATA_OVER_TRAINING * cpt_power)
        report["cp_limit_rms"] = round(cp_limit ** 0.5)
        sr = int(cp_fields.get("spectral_sign_bits", 0) or 0)
        if "tx_masks" not in self._profile.get("phase4_cp_fields", {}):
            drn = int(cp_fields["drn"])
            fitted = None
            while drn >= 1:
                if not (isinstance(jd_rate_mask, int) and not jd_rate_mask & (1 << (drn - 1))):
                    fitted = design(drn + 20 - (6 - sr), cp_limit, self.law)
                    if fitted is not None:
                        break
                drn -= 1
            if fitted is None:
                return reject("no CP constellation fits the power limits")
            if drn != int(cp_fields["drn"]):
                selection["power_limited_from_drn"] = int(cp_fields["drn"])
                selection["drn"] = drn
                selection["rate_bps"] = downstream_rate(drn)
            cp_fields["drn"] = drn
            cp_fields["selectors"], cp_fields["tx_masks"] = fitted
        k_cp = int(cp_fields["drn"]) + 20 - (6 - sr)
        try:
            cp_power = power_of(cp_fields, k_cp)
        except ValueError as exc:
            return reject(f"configured CP cannot carry K bits: {exc}", k=k_cp)
        report["cp"] = {"drn": int(cp_fields["drn"]), "k": k_cp,
                        "moduli": [len(cp_fields["tx_masks"][i]) for i in cp_fields["selectors"]],
                        "rms": round(cp_power ** 0.5)}
        if cp_power > cp_limit:
            self.events.append(("phase4-constellation-over-limit", {"which": "configured CP",
                                                                    "rms": round(cp_power ** 0.5), **report}))
        self.events.append(("phase4-constellations", report))
        return True

    def _start_phase4(self, ready_at: int | None) -> None:
        if self._phase4_controller is not None:
            return
        if ready_at is None:
            raise RuntimeError("Phase 3 became ready without a timed Phase 4 boundary")
        if self._phase3_baud is None or self._phase3_carrier is None:
            raise RuntimeError("Phase 4 lacks negotiated carrier parameters")
        # V.90 8.5.2, Table 13: bit 47 of Jd says with how many points the digital modem wants to receive CP, E and SCR
        # in this start-up. One that asked for 16 can't read a CPt sent with 4.
        jd_16point = bool((self._phase3_jd_descriptor or {}).get("phase3_16point"))
        constellation = int(self._profile.get("phase4_constellation", 16 if jd_16point else 4))
        if constellation not in (4, 16):
            raise ValueError("phase4_constellation must be 4 or 16")
        cpt_fields = dict(_DEFAULT_CP_PROFILE)
        cp_fields = dict(_DEFAULT_CP_PROFILE)
        cpt_fields.update(dict(self._profile.get("phase4_cpt_fields", {})))
        cp_fields.update(dict(self._profile.get("phase4_cp_fields", {})))
        omit_fields = []
        if self._profile.get("phase4_omit_ucode0", False):
            omit_fields = [cpt_fields, cp_fields]
        elif self._profile.get("phase4_cp_omit_ucode0", False):
            # captured peer rejected a Ucode-0-free CPt (call 4, 2026-11-10) but
            # flattens PCMU -0 to +0, erasing the sign of every DATA Ucode 0
            # (call 5). Keep the CPt training mask and drop Ucode 0 from CP.
            omit_fields = [cp_fields]
        if omit_fields:
            for fields in omit_fields:
                fields["tx_masks"] = _omit_ucode_zero(
                    fields.get("tx_masks"), field_name="tx_masks")
                fields["codec_masks"] = _omit_ucode_zero(
                    fields.get("codec_masks"), field_name="codec_masks")
        jd = self._phase3_jd_descriptor
        if not isinstance(jd, dict):
            self._failed = True
            self.events.append(("phase4-rate-rejected", {
                "reason": "missing CRC-valid Jd downstream rate mask",
                "jd_rate_mask": None,
                "profile_cap": self._phase4_downstream_drn_cap,
            }))
            return
        jd_rate_mask = jd.get("rate_mask")
        selection_cap = min(
            self._phase4_downstream_drn_cap,
            self._phase4_downstream_drn_pin or self._phase4_downstream_drn_cap)
        try:
            selection = select_downstream_drn_from_jd(
                jd_rate_mask, profile_cap=selection_cap)
        except (TypeError, ValueError) as exc:
            self._failed = True
            self.events.append(("phase4-rate-rejected", {
                "reason": f"no valid Jd/profile downstream rate: {exc}",
                "jd_rate_mask": jd_rate_mask,
                "profile_cap": selection_cap,
            }))
            return
        # phase4_cp_fields.drn remains a legacy ceiling for compatibility;
        # use phase4_downstream_drn_pin when an exact DRN is required.
        selection["configured_cp_drn_cap"] = (
            self._profile.get("phase4_cp_fields", {}).get("drn"))
        selection["pinned_drn"] = self._phase4_downstream_drn_pin
        if self._phase4_downstream_drn_pin is not None:
            pin = self._phase4_downstream_drn_pin
            if not isinstance(jd_rate_mask, int) or not jd_rate_mask & (1 << (pin - 1)):
                self._failed = True
                self.events.append(("phase4-rate-rejected", {
                    "reason": "configured pinned DRN is absent from Jd",
                    "pinned_drn": pin, "jd_rate_mask": jd_rate_mask,
                }))
                return
            if selection["drn"] != pin:
                self._failed = True
                self.events.append(("phase4-rate-rejected", {
                    "reason": "configured pinned DRN is not the selected DRN",
                    **selection,
                    "requested_pin_met": False,
                }))
                return
        selection["requested_pin_met"] = (
            self._phase4_downstream_drn_pin is None
            or selection["drn"] == self._phase4_downstream_drn_pin)
        cp_fields["drn"] = selection["drn"]
        upstream_mask = self._supported_upstream_mask(self._phase3_baud)
        if self._upstream_cap is not None:
            capped = upstream_mask & ((1 << ((self._upstream_cap - 4800) // 2400 + 1)) - 1)
            upstream_mask = capped or upstream_mask
        for name, fields in (("phase4_cpt_fields", cpt_fields), ("phase4_cp_fields", cp_fields)):
            if "analog_rate_mask" not in self._profile.get(name, {}):
                fields["analog_rate_mask"] = upstream_mask
        if not self._design_phase4_constellations(cpt_fields, cp_fields, selection, jd_rate_mask):
            return
        self._phase4_downstream_selection = selection
        carried = self._v90_carried_lapm or self._v92_carried_lapm
        self._v90_carried_lapm = self._v92_carried_lapm = None
        self._phase4_controller = V90AnaloguePhase4Controller(
            cpt_fields=cpt_fields, cp_fields=cp_fields, law=self.law,
            constellation=constellation, baud=self._phase3_baud,
            renegotiation_constellation=16 if (self._phase3_jd_descriptor or {}).get("renegotiation_16point") else 4,
            carrier=self._phase3_carrier, lapm_detect=self._phase4_lapm_detect,
            data_fault_hold_frames=self._phase4_data_fault_hold_frames)
        self._phase4_controller.carried_lapm = carried
        round_trip = self._measured_round_trip_samples()
        if round_trip:
            self._phase4_controller.round_trip_samples = round_trip
            self._phase4_controller.round_trip_measured = True
        self._phase4_cpt_decisions = self._phase4_controller.start()
        self._phase4_start_at = int(ready_at)
        self._start_phase4_media()
        if self._phase4_rate_fallback_started_at is None:
            self._phase4_rate_fallback_started_at = int(ready_at)
        # V.90 9.4.2: B1d within 15 s plus five round trips (from INFO1a; counted here from the later Phase 4 start).
        # It bounds the training only: _pump_timer drops it once Phase 4 reaches data and LAPM's own window takes
        # over. 20 s where Phase 2 measured no round trip.
        self._phase4_timeout_at = int(ready_at) + (15 * FS + 5 * round_trip if round_trip else 20 * FS)
        self.events.append(("phase4-start", {
            "at": int(ready_at), "constellation": constellation,
            "state": self._phase4_controller.state,
            "downstream_rate": dict(selection),
        }))

    def _start_phase4_media(self) -> None:
        if (self._phase4_media is not None or self._phase4_controller is None
                or self._phase4_start_at is None):
            return
        # V.90 9.3.2.10, 9.4.2.1: CPt comes right after S-bar. A server that keeps the symbol clock it took from S
        # can't read a CPt that starts later, so both go out on one transmitter.
        last = self._phase3_tx.last_segment() if self._phase3_tx is not None else None
        if last is None and self._tx_media < self._phase4_start_at:
            return
        if self._phase3_baud is None or self._phase3_carrier is None:
            raise RuntimeError("caller Phase 4 waveform lacks negotiated carrier")
        self._phase4_media = V90AnaloguePhase4MediaTx(
            self._phase4_controller, baud=self._phase3_baud,
            carrier=self._phase3_carrier, rms=self._phase3_rms,
            preemphasis=self._upstream_preemphasis(self._phase3_baud, self._phase3_carrier),
            qam=last[0] if last else None)
        self._phase4_media_at = last[1] if last else self._tx_media
        self._phase4_media.start(decisions=(
            list(self._phase4_cpt_decisions) + self._phase4_pending_decisions))
        self._phase4_pending_decisions = []
        self.events.append(("phase4-cpt-transmit", {
            "at": self._phase4_media_at,
            "initial_ri_codewords": self._phase4_initial_octets,
        }))

    def _feed_phase4(self, codewords: bytes) -> None:
        phase4 = self._phase4_controller
        if phase4 is None:
            return
        if phase4.state != phase4.FAILED and self._tone_b.heard(
                LAWS[self.law].levels(codewords)):
            self._retrain_from_v90_data(
                f"V.90 digital modem sent Tone B during Phase 4 {phase4.state} (digital-initiated retrain)")
            return
        self._phase4_initial_octets += len(codewords)
        if self._phase4_media is None:
            self._phase4_pending_decisions.extend(
                phase4.feed_downstream(codewords))
            self._start_phase4_media()
        else:
            self._phase4_media.feed_downstream(codewords)
        while self._reported_phase4_events < len(phase4.events):
            self.events.append(phase4.events[self._reported_phase4_events])
            self._reported_phase4_events += 1
        if phase4.state == phase4.FAILED:
            reason = str(getattr(phase4, "_failure_reason", ""))
            failure_code = getattr(phase4, "_failure_code", None)
            if failure_code == "renegotiation_unanswered":
                # 9.6.2: the digital modem never answered our renegotiation; retrain (V.42 is carried across).
                self._retrain_from_v90_data(reason)
                return
            if self._try_phase4_rate_stepdown(failure_code, reason):
                return
            if failure_code != "peer_cleardown":
                # What we hear no longer makes sense (a delay step inside the CP/Ed/B1d exchange, or one that could
                # not be followed): 9.5 has a retrain for that, and it is counted and bounded. V.42 is carried across.
                self._retrain_from_v90_data(reason or "V.90 Phase 4 receive failed")
                return
            self._failed = True
        elif phase4.lapm is not None and phase4.state == phase4.DATA and self._v90_data_retrains < _V90_DATA_RETRAIN_LIMIT:
            deaf = phase4.lapm.v42_unheard()
            if deaf:
                self._retrain_from_v90_data(deaf)
                return
        if phase4.lapm is not None and self._queued_dte:
            phase4.feed_bytes(bytes(self._queued_dte))
            self._queued_dte.clear()

    def _try_phase4_rate_stepdown(self, failure_code: str | None,
                                  reason: str = "") -> bool:
        """Walk down Jd-advertised DRNs after bounded B1d-only failures.

        V.90 does not renegotiate CP in place during startup. The bounded
        recovery uses analogue-initiated retrains (Tone A followed by fresh
        Phase 2/3/4) and lowers the Phase-4 cap before each exchange. Only a
        typed B1d qualification failure is eligible. The retry count and total
        elapsed media time are bounded; unrelated errors fail closed.
        """
        selection = self._phase4_downstream_selection
        if (self.connected or selection is None
                or failure_code != "b1d_not_all_ones"
                or self._phase4_downstream_drn_pin is not None):
            return False
        media_at = max(self._tx_media, self._renderer.cursor, self._rx_at)
        if self._phase4_rate_fallback_started_at is None:
            self._phase4_rate_fallback_started_at = media_at
        elapsed = max(0, media_at - self._phase4_rate_fallback_started_at)
        if (self._phase4_rate_fallback_attempts
                >= _PHASE4_RATE_FALLBACK_MAX_RETRIES):
            self.events.append(("phase4-rate-walkdown-exhausted", {
                "reason": "retry_limit",
                "attempts": self._phase4_rate_fallback_attempts,
                "budget_samples": _PHASE4_RATE_FALLBACK_BUDGET_SAMPLES,
                "elapsed_samples": elapsed,
                "last_failed_drn": selection.get("drn"),
            }))
            return False
        if elapsed >= _PHASE4_RATE_FALLBACK_BUDGET_SAMPLES:
            self.events.append(("phase4-rate-walkdown-exhausted", {
                "reason": "connect_time_budget",
                "attempts": self._phase4_rate_fallback_attempts,
                "budget_samples": _PHASE4_RATE_FALLBACK_BUDGET_SAMPLES,
                "elapsed_samples": elapsed,
                "last_failed_drn": selection.get("drn"),
            }))
            return False
        selected = int(selection.get("drn", 0))
        rate_mask = selection.get("jd_rate_mask")
        if not isinstance(rate_mask, int) or isinstance(rate_mask, bool):
            return False
        lower_candidates = [bit + 1 for bit in range(22)
                            if rate_mask & (1 << bit)
                            and bit + 1 < selected
                            and bit + 1 <= self._phase4_downstream_drn_cap]
        if (not lower_candidates
                or self._phase3_retrain_attempts
                > self._phase4_rate_fallback_attempts
                or not isinstance(self._controller.info0d, dict)
                or not self._controller.info0d):
            return False
        retry_cap = max(lower_candidates)
        self._phase4_rate_fallback_attempts += 1
        self._phase4_downstream_drn_cap = min(
            self._phase4_downstream_drn_cap, retry_cap)
        media_at = max(self._tx_media, self._renderer.cursor, self._rx_at)
        self.events.append(("phase4-rate-stepdown", {
            "attempt": self._phase4_rate_fallback_attempts,
            "retry_limit": _PHASE4_RATE_FALLBACK_MAX_RETRIES,
            "elapsed_samples": elapsed,
            "budget_samples": _PHASE4_RATE_FALLBACK_BUDGET_SAMPLES,
            "failed_drn": selected,
            "retry_cap_drn": self._phase4_downstream_drn_cap,
            "reason": reason,
            "recovery": "analogue-initiated V.90 retrain",
        }))
        self._start_phase3_retrain(
            media_at=media_at,
            reason=f"Phase-4 B1d failed at DRN {selected}; retry below it",
            rate_fallback=True)
        return not self._failed

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._v34_fallback_engine is not None:
                close = getattr(self._v34_fallback_engine, "close", None)
                if callable(close):
                    close()


def build_v90_analogue_caller_engine(*, law: str, profile: dict,
                                     phase1_silence_samples: int = 0):
    """Create a V8Chain factory for an explicitly configured caller profile."""
    configured = dict(profile)
    prepared_session = None
    prepare_error = None
    if configured.get("v92_pcm_upstream", False):
        try:
            # This factory is built while OnlineAudioSession is being set up,
            # before its media threads start. V8Chain invokes the returned
            # factory from its receive callback later, so do all optional V.92
            # imports and Phase-3 construction here instead.
            prepared_session = prepare_v92_analogue_session(configured, law)
        except Exception as exc:  # fail safe to V.90 when optional setup fails
            prepare_error = f"{type(exc).__name__}: {exc}"
            configured["v92_pcm_upstream"] = False
            info0a = dict(configured.get("info0a_fields", {}))
            info0a["v92"] = False
            configured["info0a_fields"] = info0a

    def factory(*, role: str, negotiation: dict, media_at: int,
                media_origin: float):
        return V90AnalogueCallerPhase2Engine(
            role=role, negotiation=negotiation, media_at=media_at,
            media_origin=media_origin, law=law, profile=configured,
            phase1_silence_samples=phase1_silence_samples,
            v92_prepared_session=prepared_session,
            v92_prepare_error=prepare_error)

    return factory
