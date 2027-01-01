"""Automatic line-mode selection (our own code): V.8 for the fast modes, legacy automode below 14 400 bit/s.

``V8Chain`` presents the same surface as the single engines (tx_samples, feed_pcm, feed_bytes, pending_bits, bit_rate,
is_settled, v42_*...). V.8 is how V.34 / V.90 / V.92 are reached (V.34 11.1: Phase 1 *is* the V.8 exchange); V.32bis,
V.22bis and V.21 need no V.8 and are reached by the older automode. The calling side decides from what it hears, not
from clocks counted since the call began:

* ANSam (2100 Hz with 15 Hz AM): a V.8 answerer. Run V.8 to completion and take the best common modulation. If CM
  draws no JM within V.8's window, what the answerer sends next decides: still its answer tone or the JM carrier
  means it is still in V.8, so CM continues; anything else means no V.8, and V.34 (reached only through V.8) is
  ruled out: listen as a V.32 bis Annex A calling modem, where AC means V.32 and USB1 means V.22bis.
* Plain ANS (no AM): a legacy answerer, no V.8. With V.32 allowed, send AA at once (V.32 5.4.1: after at least 1 s
  of answer tone), which lets an automode answerer pick V.32 straight away; if it sends USB1 instead, it has chosen
  V.22bis and so do we. V8CHAIN_PLAIN_ANS_AA=0 restores waiting for AC.
* AC (V.32) heard before any of that: V.32. USB1: an automode answerer may still prefer V.32, so AA first and V.22bis
  if USB1 outlasts it (V.32 bis A.2.1.2).
* Nothing at all: `patience` seconds from the far end's first sound, then the legacy fallback.

Legacy answerers probe V.32 AC for two seconds after V.8 times out, then fall back to V.22 when it is allowed. While
that V.22 answer has not connected, a caller heard sending only a pure FSK calling mark (Bell 103 1270 Hz, V.21 980 Hz)
is answered at 300 bit/s when the range allows it. A V.21 caller that waits for the answerer's 1650 Hz mark before
sending is not reached: this chain never sends it.
"""
import math
import threading
import os
import time
from collections import deque

from v8 import (V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34,
                V8_PCM_ANALOG, V8_PCM_DIGITAL, V8_PCM_V91,
                V8_PSTN_ACCESS_DIGITAL_NETWORK,
                V8_PROTOCOL_NONE, V8_PROTOCOL_LAPM_V42, V8Negotiator)
from v8 import np
from autodetect import AnsGate


# How long past `patience` a present answer tone may hold off the legacy fallback (V.25 tones last <= 3.3 s).
ANSWER_TONE_GRACE_S = 8.0
# The far end's "first sound" must last this long: one loud 20 ms block (a click) moved the patience clock
# and still fell back before a late ANSam (review #992).
SUSTAINED_SOUND_S = 0.1
# "Is anything there" is judged against the line as measured, not a fixed loudness (v32_stream: tone detection is
# judged by purity; the only absolute floor is the V-series detector OFF level). A block is sound when it clears both
# that OFF level and the line's own noise floor by the ON/OFF hysteresis the V-series carrier detectors use
# (V.23 8.3 / V.25: RLSD ON above -43 dBm0, OFF below -48 dBm0).
_OFF_DBM0 = -48.0
_DBM0_POWER = (32124 / 10 ** (3.17 / 20)) ** 2 / 2       # mean power of a 0 dBm0 sine, 16-bit linear (G.711 mu-law)
OFF_LEVEL_POWER = _DBM0_POWER * 10 ** (_OFF_DBM0 / 10)
DETECT_HYSTERESIS = 10 ** ((-43.0 - _OFF_DBM0) / 10)     # 5 dB, as a power ratio
# Answer-tone frequency tolerance (V.25: ANS 2100 +-15 Hz; the others are tighter); the classifier's window adds the
# Hann main-lobe half-width of its 10 Hz bins.
ANSWER_FREQ_TOLERANCE_HZ = 15.0


class LineFloor:
    """The line's noise floor: the quietest block power heard within the last ``window`` seconds (minimum
    statistics). Until a whole window has been heard, the OFF level stands in for the part not yet measured, so a
    tone that starts the call is not mistaken for the floor."""

    def __init__(self, window: float):
        self.window = float(window)
        self._blocks = deque()                               # (time, power)
        self._start = None

    def update(self, t: float, power: float) -> None:
        if self._start is None:
            self._start = t
        self._blocks.append((t, power))
        while self._blocks and self._blocks[0][0] < t - self.window:
            self._blocks.popleft()

    def power(self, t: float) -> float:
        floor = min((p for _, p in self._blocks), default=OFF_LEVEL_POWER)
        if self._start is None or t - self._start < self.window:
            floor = min(floor, OFF_LEVEL_POWER)
        return floor
# V.32 bis A.2.1.2: a calling automode modem that hears USB1 takes V.22bis only if USB1 is still there after Tc > 3100 ms;
# an automode answerer sends USB1 for Ta = 3000 +- 50 ms and then AC. Both clocks run from the same USB1, so the window
# needs no round trip.
USB1_TC_S = 3.1

class _LegacyUSB1:
    """Two independent 200 ms blocks of V.22 answer-side unscrambled ones.

    Require a dominant 2250 Hz line, rather than interpreting plain ANS,
    ANSam, V.34 tone A, or Bell's 2225 Hz mark as V.22. This detector only
    runs while the caller is still waiting for a V.8 offer.
    """
    def __init__(self):
        self.pending = []
        self.votes = 0
        self._first = 0                 # power of the run's first block, which USB1 need not fill
        self._late = 0                  # samples of that block before USB1 began

    def feed(self, samples):
        self.pending.extend(samples)
        while len(self.pending) >= 1600:
            x = np.asarray(self.pending[:1600], dtype=float)
            del self.pending[:1600]
            x -= x.mean()
            power = float(x @ x)
            spectrum = np.abs(np.fft.rfft(x)) ** 2
            # 5 Hz bins; summing the three bins tolerates small frequency
            # offsets without admitting the distinct 2225 Hz signal.
            fraction = float(spectrum[449:452].sum()) / (800 * power + 1e-30)
            self.votes = self.votes + 1 if power / 1600 > 40 ** 2 and fraction > .8 else 0
            if self.votes == 1:
                self._first, self._late = power, 0
            elif self.votes == 2:
                self._late = int(1600 * max(0.0, 1 - self._first / power))
            if self.votes >= 2:
                return True
        return False

    @property
    def present(self) -> bool:
        """USB1 filled the last two 200 ms blocks."""
        return self.votes >= 2

    def run_samples(self) -> int:
        """Samples since the current USB1 run began."""
        return self.votes * 1600 - self._late + len(self.pending)


class _V22Scrambled:
    """Two independent 200 ms blocks of an answerer's scrambled V.22 signal: 600 baud on 2400 Hz, no line in it.

    An answerer goes from USB1 to this once it believes it heard a V.22 caller, and it does not go back to V.32 from
    there. Our own AA (1800 Hz) may return as echo and is left out.
    """
    def __init__(self):
        self.pending = []
        self.votes = 0

    def feed(self, samples) -> bool:
        self.pending.extend(samples)
        while len(self.pending) >= 1600:
            x = np.asarray(self.pending[:1600], dtype=float)
            del self.pending[:1600]
            x -= x.mean()
            spectrum = np.abs(np.fft.rfft(x * np.hanning(1600))) ** 2          # 5 Hz bins
            spectrum[356:365] = 0
            power = float(spectrum.sum())
            band = spectrum[370:591]                                          # 1850-2950 Hz: 75 % roll-off
            line = float(np.convolve(band, np.ones(5), "same").max())
            loud = power * 2 / (1600 * 600) > 40 ** 2                         # Parseval, with the window's mean square
            self.votes = self.votes + 1 if loud and band.sum() > .9 * power and line < .5 * power else 0
            if self.votes >= 2:
                return True
        return False


class _BellMark:
    """Two independent 200 ms blocks of an unmodulated 2225 Hz tone.

    A Bell 212A answerer sends it as its answer tone and a Bell 103 answerer
    as its idle mark; neither offers V.8. A 212A answerer leaves the pure tone
    for its 2400 Hz DPSK carrier once it qualifies our 1200 bit/s calling
    signal, so ``present`` still being true after that shows an answerer that
    did not answer 1200 bit/s. ``qualified`` (two consecutive blocks) is that
    measurement. The 2215-2235 Hz bins match the V.22 engine's own 2225 Hz
    qualifier and keep V.22 USB1 (2250 Hz) out.
    """
    def __init__(self, hz: float = 2225.0):
        self.pending = []
        self.votes = 0
        self.present = False
        # 5 Hz bins of a 1600-sample block, +/-10 Hz around the mark (2225: bins 443-447, as the V.22 qualifier)
        self._bins = slice(round((hz - 10) / 5), round((hz - 10) / 5) + 5)

    def feed(self, samples):
        self.pending.extend(samples)
        while len(self.pending) >= 1600:
            x = np.asarray(self.pending[:1600], dtype=float)
            del self.pending[:1600]
            x -= x.mean()
            power = float(x @ x)
            spectrum = np.abs(np.fft.rfft(x)) ** 2
            fraction = float(spectrum[self._bins].sum()) / (800 * power + 1e-30)
            self.present = power / 1600 > 40 ** 2 and fraction > .8
            self.votes = self.votes + 1 if self.present else 0
        return self.qualified

    @property
    def qualified(self):
        return self.votes >= 2


class _LegacyAC:
    """Require both legacy V.32 AC lines in two independent 80 ms blocks."""
    def __init__(self):
        self.pending = []
        self.votes = 0

    def feed(self, samples):
        self.pending.extend(samples)
        while len(self.pending) >= 640:
            x = np.asarray(self.pending[:640], dtype=float)
            del self.pending[:640]
            x -= x.mean()
            power = float(x @ x)
            spectrum = np.abs(np.fft.rfft(x)) ** 2
            lines = [float(spectrum[k-1:k+2].sum()) / (320 * power + 1e-30)
                     for k in (48, 240)]
            present = power / 640 > 40 ** 2 and min(lines) > .15 and sum(lines) > .8
            self.votes = self.votes + 1 if present else 0
            if self.votes >= 2:
                return True
        return False


class V8Chain:
    capture_detect_bits = False

    def __init__(self, calling_party: bool, v34_rate: int = 33600, v32_rates=(14400, 12000, 9600, 7200, 4800),
                 v22_rate: int = 2400, allow=(V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22), patience: float = 6.0,
                 debug: bool = False, b103_fallback: bool | None = None, v22_attempt_seconds: float | None = None,
                 v22_min_rate: int = 1200, v34_min_rate: int = 2400,
                 protocols: int = V8_PROTOCOL_NONE,
                 pcm_availability: int | bool = 0,
                 v90_engine_factory=None,
                 v34_no_v8_fallback: bool | None = None,
                 measurements=None,
                 v92_quick_connect: bool = False,
                 v92_quick_connect_law: str | None = None,
                 v92_quick_connect_level_code: int = 0b01):
        if isinstance(pcm_availability, bool):
            pcm_availability = V8_PCM_ANALOG if pcm_availability else 0
        pcm_availability = int(pcm_availability)
        if pcm_availability & V8_PCM_V91:
            raise ValueError("V.91 PCM capability is not supported by this V.90 engine selector")
        if pcm_availability not in (0, V8_PCM_ANALOG, V8_PCM_DIGITAL):
            raise ValueError("automode PCM availability must select exactly one V.90 role")
        if pcm_availability and v90_engine_factory is None:
            raise ValueError("V.8 PCM availability requires a V.90 engine factory")
        self.calling = calling_party
        self.pcm_availability = pcm_availability
        self.protocols = protocols
        self.v90_engine_factory = v90_engine_factory
        if type(v92_quick_connect) is not bool:
            raise ValueError("v92_quick_connect must be boolean")
        if v92_quick_connect and (calling_party or pcm_availability != V8_PCM_DIGITAL
                                  or v90_engine_factory is None):
            raise ValueError(
                "V.92 Quick Connect requires an answer-side digital PCM profile")
        if v92_quick_connect_law not in (None, "pcmu", "pcma"):
            raise ValueError("v92_quick_connect_law must be pcmu or pcma")
        if v92_quick_connect and v92_quick_connect_law is None:
            raise ValueError("V.92 Quick Connect requires the negotiated G.711 law")
        if (isinstance(v92_quick_connect_level_code, bool)
                or not isinstance(v92_quick_connect_level_code, int)
                or not 0 <= v92_quick_connect_level_code <= 3):
            raise ValueError("v92_quick_connect_level_code must be in 0..3")
        self.v92_quick_connect = v92_quick_connect
        self.v92_quick_connect_law = v92_quick_connect_law
        self.v92_quick_connect_level_code = v92_quick_connect_level_code
        self._qc_answerer = None
        self._qc_events_seen = 0
        self._failed = False
        self.v34_rate, self.v34_min_rate, self.v32_rates, self.v22_rate = v34_rate, v34_min_rate, tuple(v32_rates), v22_rate
        self.v22_min_rate = v22_min_rate
        self.allow = allow
        self.patience = patience
        self._live_at = None            # receive time of the far end's first sound (patience counts from here)
        self.debug = debug
        invalid_v34_no_v8_env = False
        if v34_no_v8_fallback is None:
            env_value = os.environ.get("V8CHAIN_V34_NO_V8_FALLBACK")
            invalid_v34_no_v8_env = env_value not in (None, "0", "1")
            v34_no_v8_fallback = env_value == "1"
        if type(v34_no_v8_fallback) is not bool:
            raise ValueError("v34_no_v8_fallback must be boolean")
        self.v34_no_v8_fallback = v34_no_v8_fallback
        self._no_v8_v34_detector = None
        if (v34_no_v8_fallback and not calling_party and allow & V8_MOD_V34
                and np is not None):
            from v34_no_v8_detector import NoV8V34Detector
            self._no_v8_v34_detector = NoV8V34Detector()
        self.events: list = []
        # None means V.8 has not completed (or was not used); zero means it
        # completed and the peers did not negotiate a common protocol.
        self.negotiated_protocols: int | None = None
        # The completed V.8 result (JM: the common modulation set of our CM and the far end's JM), kept after the
        # negotiator is closed: what the far end said it supports is what a fallback call may offer (TODO item 15).
        self.v8_result: dict | None = None
        self.engine = None
        # What this call has measured (step 2 of the dynamic adaptation plan), shared by every engine it runs.
        from call_measurements import CallMeasurements  # noqa: PLC0415
        self.measurements = measurements if measurements is not None else CallMeasurements()
        self._engine_events_seen = 0
        self._v8_done = None                            # the finished negotiation, until its CJ is known to have arrived
        self._v8_done_bytes = bytearray()               # what the DTE gave the engine chosen by it
        self.kind = "v8"
        self._lock = threading.RLock()
        self._rx_lock = threading.RLock()
        self._trace_tx = os.environ.get('EL_MODEM_TIMING_TRACE') == '1'
        self._tx_timing = None
        # A V.90 digital answerer is on a digital network connection; V.8
        # access0.b7 tells the analogue caller so. captured peer sets it, and the
        # SmartLink V.90 caller falls back to V.34 Phase 2 without it.
        self._v8 = V8Negotiator(calling_party, modulations=allow, protocols=protocols,
                                pcm_availability=pcm_availability,
                                pstn_access_bits=(V8_PSTN_ACCESS_DIGITAL_NETWORK
                                                  if pcm_availability == V8_PCM_DIGITAL
                                                  else 0),
                                v92_quick_connect=v92_quick_connect)
        self._t = 0
        self._rx_sample_cursor = 0
        self._v90_rx_preroll: deque[tuple[int, bytes]] = deque()
        self._v90_rx_preroll_samples = 0
        self._v90_rx_preroll_limit = 8000
        # DCE supplies the monotonic deadline associated with each outgoing
        # RTP frame before asking this chain to generate its samples. Keep the
        # sample cursor at that boundary so a later V.8 handoff can anchor the
        # negotiated RTP media clock to the actual transmit timeline rather
        # than to the receive thread's arbitrary selection time.
        self._tx_media_deadline: float | None = None
        self._tx_media_sample = 0
        self._rx_media_deadline = None
        self._queued = bytearray()
        self._queued_bits: list = []
        if invalid_v34_no_v8_env:
            self._log("ignored invalid V8CHAIN_V34_NO_V8_FALLBACK value; use 0 or 1")
        self._legacy_probe_at = None
        self._tone_gate: AnsGate | None = None      # set when plain ANS (not ANSam) ended V.8: hide the 2100 Hz tone
        self._choose_t = 0
        # Bell 103 fallback: True always takes it after a failed V.22 attempt (the October opt-in), False never;
        # None (the default) takes it only when the answerer is measured to be a Bell 103 one (_check_b103_fallback).
        env = os.environ.get('V8CHAIN_B103_FALLBACK')
        self.b103_fallback = (b103_fallback if b103_fallback is not None
                              else True if env == '1' else False if env == '0' else None)
        self.v22_attempt_seconds = v22_attempt_seconds if v22_attempt_seconds is not None else float(os.environ.get('V8CHAIN_V22_ATTEMPT_S', '8'))
        self._no_common_logged = False
        self._ac = _LegacyAC() if calling_party and allow & V8_MOD_V32 and np is not None else None
        self._usb1 = _LegacyUSB1() if calling_party and allow & V8_MOD_V22 and np is not None else None
        self._bell = _BellMark() if calling_party and allow & V8_MOD_V22 and np is not None else None
        # Answering: a caller with no V.8 that sends only an FSK calling mark (Bell 103 1270 Hz, V.21 980 Hz) while
        # our V.22 answer waits is a 300 bit/s modem. The same two-block pure-tone measurement as _BellMark.
        self._fsk_answer_pending = False
        self._caller_marks = ({"b103": _BellMark(1270.0), "v21": _BellMark(980.0)}
                              if not calling_party and allow & V8_MOD_V22 and allow & V8_MOD_V21 and np is not None
                              else None)
        self._plain_ans_aa = os.environ.get("V8CHAIN_PLAIN_ANS_AA", "1") != "0"
        self._aa_probe = False          # V.32 AA sent on plain ANS; USB1 from the answerer still switches to V.22bis
        # USB1 answering a CM that drew no JM: offer V.32 (AA) first, and accept V.22bis only if USB1 outlasts Tc
        # (V.32 bis A.2.1.2). A Patton 2960 (1771) offers USB1 to a CM, connects at 2400, yet goes straight to V.32 and
        # 14400 when it hears AA (2026-11-22).
        self._usb1_aa = os.environ.get("EL_MODEM_USB1_AA", "1") != "0"
        self._usb1_aa_window = int(USB1_TC_S * 8000)
        # CM drew no JM and the answerer has left V.8: silent, AC/USB1 detectors armed (V.32 bis A.2.1).
        self._automode_listen = False
        self.cm_extensions = 0          # CM windows added because the answerer was still in V.8
        self._aa_probe_wait = 0         # received samples still inside the AA answer window
        self._aa_probe_t = 0            # received samples since the AA probe started
        self._usb1_onset = None         # _aa_probe_t when USB1 was first detected in the probe
        self._usb1_onset_detector = None
        self._v22_settled = None          # the answerer's scrambled V.22, looked for once USB1 was heard in the probe
        self._usb1_immediate_s1 = False   # the AA probe answers USB1 after a CM: S1 at once when Tc passes (A.2.1.2)

    _no_round_trip = None

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _log(self, text: str) -> None:
        self.events.append((round(self._t / 8000.0, 3), text))

    def _sync_engine_events(self) -> None:
        """Forward the chosen engine's events into our own list so the DCE's poll() can log them.

        Without this, a V.34 (or V.32) handshake after V.8 is invisible in the live log: the engine
        keeps its own ``events`` list and the DCE only reads ``V8Chain.events``.
        """
        eng = self.engine
        if eng is None:
            return
        ev = eng.events
        while self._engine_events_seen < len(ev):
            self.events.append(ev[self._engine_events_seen])
            self._engine_events_seen += 1
        if eng is not self._no_round_trip:
            self._note_engine_round_trip(eng)

    def _note_engine_round_trip(self, eng) -> None:
        """Record the engine's round-trip measurement in the call's state as soon as it has one (step 2). The
        uncertainty is the method's resolution with the path's measured jitter: a reading taken through a jittery
        path is worth less, and the cross-check in CallMeasurements weighs it that way."""
        hook = getattr(eng, "measured_round_trip", None)
        if hook is None:
            self._no_round_trip = eng                         # FSK and V.22: asked once, not at every packet
        reading = hook() if callable(hook) else None
        if reading and reading != getattr(self, "_last_engine_round_trip", None):
            self._last_engine_round_trip = reading
            seconds, source, resolution = reading
            self.measurements.note_rtt(seconds, source, self.measurements.timing_uncertainty(resolution))

    def _note_v8_response(self) -> None:
        """How long the peer took to answer V.8: our CM to its JM (we then send CJ), or its ANSam to our hearing its
        CM (we then send JM). Transmit-clock samples on both ends, so the receive path's lag is included."""
        times = getattr(self._v8, "stage_times", None) or {}
        start, end = ("cm", "cj_pending") if self.calling else ("ansam", "jm")
        if start in times and end in times and times[end] >= times[start]:
            self.measurements.note_response("v8 cm->jm" if self.calling else "v8 ansam->cm",
                                            (times[end] - times[start]) / 8000)

    def _check_b103_fallback(self) -> None:
        """A V.22 attempt that has not connected after ``v22_attempt_seconds`` gives way to Bell 103 at 300 bit/s.
        Bell 103 is not a V.8 modulation, so only this step reaches it. By default the step needs the answerer to be
        measured as a Bell 103 one: it is still sending the unmodulated 2225 Hz mark it answered with, so it never
        answered our 1200 bit/s calling signal (a 212A answerer leaves that tone for its DPSK carrier), and 300 bit/s
        is inside the AT+MS range. ``b103_fallback=True`` (``V8CHAIN_B103_FALLBACK=1``) takes it without that
        measurement, ``False`` (``=0``) never."""
        if self.b103_fallback is False or self.kind != "v22" or self.engine is None or self.engine.connected:
            return
        if self._t - self._choose_t < self.v22_attempt_seconds * 8000:
            return
        if self.b103_fallback is None:
            if not (self.allow & V8_MOD_V21 and self._bell is not None and self._bell.qualified):
                return
            self._log("V.22 attempt did not connect and the answerer still sends only its 2225 Hz Bell mark: "
                      "it is a Bell 103 answerer; falling back to Bell 103 (300 bit/s)")
        else:
            self._log("V.22 attempt did not connect: falling back to Bell 103 (300 bit/s)")
        self._choose("b103")

    def set_v34_event_sink(self, sink):
        if sink is not None and not callable(sink):
            raise TypeError("V.34 event sink must be callable or None")
        self._v34_event_sink = sink
        setter = getattr(self.engine, "set_v34_event_sink", None)
        if setter is not None:
            setter(sink)

    def _choose(self, kind: str, *, probe=False, v90_role: str | None = None,
                v8_result: dict | None = None) -> None:
        if self.engine is not None and hasattr(self.engine, "close"):
            self.engine.close()
        self._legacy_probe_at = self._t if probe else None
        self._choose_t = self._t
        self.kind = kind
        self._log(f"line mode: {kind}")
        calling = self.calling
        if kind == "v90":
            if self.v90_engine_factory is None or v90_role not in (
                    "digital-answerer", "analogue-caller"):
                raise RuntimeError("V.90 selection requires an enabled role engine")
            media_origin = time.monotonic()
            if self._tx_media_deadline is not None:
                media_origin = (self._tx_media_deadline
                                + (self._t - self._tx_media_sample) / 8000.0)
            engine = self.v90_engine_factory(
                role=v90_role, negotiation=dict(v8_result or {}),
                media_at=self._t, media_origin=media_origin)
            required = ("tx_samples", "feed_pcm", "feed_bytes", "tx_g711",
                        "feed_g711", "feed_gap")
            missing = [name for name in required
                       if not callable(getattr(engine, name, None))]
            if missing:
                raise TypeError("V.90 engine factory returned incomplete engine; missing "
                                + ", ".join(missing))
            self.engine = engine
            if (v90_role == "digital-answerer"
                    and self._v90_rx_preroll_samples):
                raw = b"".join(chunk for _, chunk in self._v90_rx_preroll)
                first_sample = self._v90_rx_preroll[0][0]
                rx_at = first_sample - self._t
                primer = getattr(engine, "prime_info0a_preroll", None)
                if callable(primer) and rx_at < 0:
                    primer(raw, rx_at=rx_at)
                    self._log(
                        "V.90 digital answerer primed INFO0a receive history: "
                        f"{self._v90_rx_preroll_samples} samples, "
                        f"relative RX start {rx_at}")
                self._v90_rx_preroll.clear()
                self._v90_rx_preroll_samples = 0
        elif kind == "v34":
            from v34_answer_modem import V34AnswerModem  # noqa: PLC0415
            from v34_modem import V34Modem  # noqa: PLC0415

            self.engine = (V34Modem if calling else V34AnswerModem)(data_rate=self.v34_rate,
                                                                    min_data_rate=self.v34_min_rate, debug=self.debug,
                                                                    with_v8=False)
            primer = getattr(self.engine, "prime_info0c_preroll", None)
            if not calling and callable(primer) and self._v90_rx_preroll_samples:
                raw = b"".join(chunk for _, chunk in self._v90_rx_preroll)
                rx_at = self._v90_rx_preroll[0][0] - self._rx_sample_cursor
                if primer(raw, rx_at=rx_at):
                    self._log(f"V.34 answerer found INFO0c in the V.8 handoff history "
                              f"({self._v90_rx_preroll_samples} samples, relative RX start {rx_at})")
            self._v90_rx_preroll.clear()
            self._v90_rx_preroll_samples = 0
        elif kind == "v32":
            if calling:
                from v32_stream import V32Modem  # noqa: PLC0415

                self.engine = V32Modem(fs=8000, my_rates=self.v32_rates, debug=self.debug, use_v8=False, echo=True)
            else:
                from v32_answer import V32Answerer  # noqa: PLC0415

                self.engine = V32Answerer(fs=8000, my_rates=self.v32_rates, debug=self.debug, use_v8=False, echo=True)
                self.engine.state, self.engine._lead_left = "gap", 0          # V.8 has just finished
        elif kind == "b103":
            from bell103_engine import Bell103Engine  # noqa: PLC0415

            self.engine = Bell103Engine(calling)
        elif kind == "v21":
            from bell103_engine import Bell103Engine  # noqa: PLC0415

            self.engine = Bell103Engine(calling, standard="v21")
        else:
            from v22 import V22Modem  # noqa: PLC0415

            # 2400 bit/s is V.22bis: its §6.4 retrain and §6.6 rate signalling live in the "v22bis" profile. Without
            # it a far end's retrain request (S1 while connected) went unanswered and was decoded as data: Borderline
            # BBS (12-08) leaked its one retrain as ~150 garbage bytes; Heights BBS (12-09) repeated S1 every 2.1 s
            # from 1200 while we kept deciding 16-QAM. modem_dce.py's direct V.22bis line mode makes the same choice.
            self.engine = V22Modem(calling, self.v22_rate, min_rate=self.v22_min_rate,
                                   profile="v22bis" if self.v22_rate >= 2400 else "v22")
        try:
            self.engine.call_measurements = self.measurements
        except AttributeError:
            pass                                            # an engine with no V.42 layer has no use for it
        if self._v8 is not None:
            self._v8.close()
            self._v8 = None
        self._engine_events_seen = 0
        if kind == "v90":
            # Collect any receive-preroll diagnostics only after resetting the
            # per-engine event cursor; syncing earlier duplicates the event.
            self._sync_engine_events()
        if self._queued and not probe and not self._provisional_answer():
            self.engine.feed_bytes(bytes(self._queued))
            self._queued.clear()

        setter = getattr(self.engine, "set_v34_event_sink", None)
        if setter is not None:
            setter(getattr(self, "_v34_event_sink", None))

    def _pick(self, mods: int) -> str | None:
        mods &= self.allow
        for bit, kind in ((V8_MOD_V34, "v34"), (V8_MOD_V32, "v32"),
                          (V8_MOD_V22, "v22"), (V8_MOD_V21, "v21")):
            if mods & bit:
                return kind
        return None

    def _patience_over(self) -> bool:
        """`patience` seconds without V.8 progress, counted from the far end's first sound rather than the call's
        start (an answerer may play something, then wait seconds before its answer tone: a Patton 3120 dial-in
        3120 sounded at 2.0 s and began ANSam at 5.2 s), and never while an answer tone is under way."""
        now = self._t / 8000.0
        if self._live_at is None:
            if not self._heard_signal():
                self._loud_since = None
            elif getattr(self, "_loud_since", None) is None:
                self._loud_since = now
            elif now - self._loud_since >= SUSTAINED_SOUND_S:
                self._live_at = self._loud_since
        plain_ans = bool(getattr(self._v8, "plain_ans", False))
        if self._live_at is None and self.calling and not plain_ans:
            # Calling, nothing sustained heard yet: a separate, longer no-signal bound. Counting silence as
            # patience fell back at 6 s on a line whose ANSam came after 8 s of quiet (review #992). The answering
            # side and a caller that has already heard plain ANS keep counting from the call's start. While the
            # network still plays call progress (ringback), the answerer has not picked up: count from the last
            # non-modem sound heard (ringback, chime), so a board that rings several times is not abandoned at 14 s.
            return now > (getattr(self, "_progress_at", None) or 0.0) + self.patience + ANSWER_TONE_GRACE_S
        since = now - (self._live_at if self._live_at is not None else 0.0)
        if since <= self.patience:
            return False
        return not self._answer_tone_now() or since > self.patience + ANSWER_TONE_GRACE_S

    # Where an answering modem's first signal lies: ANS/ANSam 2100, Bell 103/212A answer 2225, V.22bis USB1 2250,
    # V.32 AC 600+3000, V.21 answer channel 1650/1850, V.23 1300 (Hz).
    MODEM_ANSWER_HZ = (600.0, 1300.0, 1650.0, 1850.0, 2100.0, 2225.0, 2250.0, 3000.0)

    def _heard_signal(self) -> bool:
        """Sustained sound that is plausibly the answering modem. Other sound (in-band ringback, a provider's
        connecting chime, an announcement) does not start the V.8 patience clock; it only marks the far end as
        still connecting, which extends the no-signal bound. TuxedoCat BBS (2026-12-08): its provider answered the
        SIP leg at 2 s, played a chime and ringback while it rang the modem, and the modem sent ANSam at 9.35 s.
        The chime had started patience at 1.94 s, so the chain gave up on V.8 at 7.96 s, listened silently in legacy
        mode through the ANSam and landed on V.22bis 2400."""
        rx = getattr(self._v8, "_rx", None)
        buf = getattr(rx, "buf", None)
        if buf is None or len(buf) < 160:
            return False
        x = np.asarray(buf[-160:], dtype=float)
        now = self._t / 8000.0
        floor = getattr(self, "_line_floor", None)
        if floor is None:
            floor = self._line_floor = LineFloor(self.patience)
        power = float(np.mean(x * x))
        floor.update(now, power)
        if power <= max(OFF_LEVEL_POWER, floor.power(now) * DETECT_HYSTERESIS):
            return False
        if not self._modem_answer_sound(floor.power(now)):
            self._progress_at = self._t / 8000.0
            v8neg = getattr(self, "_v8", None)
            if v8neg is not None and hasattr(v8neg, "ans_wait_from"):
                v8neg.ans_wait_from = v8neg.rx_t          # the far end is still connecting: restart V.8's 12 s wait
            return False
        return True

    def _modem_answer_sound(self, noise_power: float = 0.0) -> bool:
        """Most of the last 100 ms's energy above the line's noise floor lies at a modem answer frequency (within
        the answer tolerance plus the analysis resolution). The measured floor is taken off as white noise spread
        over every bin, so a faint answer tone on a noisy line is still judged by its purity."""
        rx = getattr(self._v8, "_rx", None)
        buf = getattr(rx, "buf", None)
        if buf is None or len(buf) < 800:
            return True                    # too little to classify: keep the old behaviour (any sound counts)
        x = np.asarray(buf[-800:], dtype=float)
        x = x - x.mean()
        spectrum = np.abs(np.fft.rfft(x * np.hanning(800))) ** 2
        total = float(spectrum.sum()) + 1e-30
        bin_hz = 8000.0 / 800
        half = int(math.ceil((ANSWER_FREQ_TOLERANCE_HZ + 2 * bin_hz) / bin_hz))   # Hann main lobe: +-2 bins
        bins = set()
        for hz in self.MODEM_ANSWER_HZ:
            centre = int(round(hz / bin_hz))
            bins.update(range(max(0, centre - half), min(len(spectrum), centre + half + 1)))
        block_power = float(np.mean(x * x)) + 1e-30
        noise = total * min(1.0, max(0.0, noise_power) / block_power)
        signal_total = total - noise
        if signal_total <= 0.0:
            return False
        signal_in = float(spectrum[sorted(bins)].sum()) - noise * len(bins) / len(spectrum)
        return signal_in / signal_total > 0.5

    def _answerer_in_v8(self) -> bool:
        """The answerer is still in V.8: its answer tone, or the V.21 high channel (1650/1850 Hz) that carries JM,
        dominates the last 100 ms received."""
        if self._answer_tone_now():
            return True
        rx = getattr(self._v8, "_rx", None)
        buf = getattr(rx, "buf", None)
        if buf is None or len(buf) < 800:
            return False
        x = np.asarray(buf[-800:], dtype=float)
        x = x - x.mean()
        if float(x @ x) / 800 < 40 ** 2:
            return False
        spectrum = np.abs(np.fft.rfft(x * np.hanning(800))) ** 2   # 10 Hz bins; JM puts 98 % in this band, noise 11 %
        return float(spectrum[155:196].sum()) / (float(spectrum.sum()) + 1e-30) > 0.8

    def _answer_tone_now(self) -> bool:
        """2100 Hz dominates the last 100 ms received (read-only; V8's own detector keeps voting state).

        Patience counts from the call's start, but an answerer may begin its tone late: a Patton 3120 dial-in
        3120 started ANSam ~5.2 s after the SIP answer, so the 6 s patience expired mid-tone and we fell back
        to V.22bis without V.8 (2026-11-21). While a tone is present, V.8 gets to finish."""
        rx = getattr(self._v8, "_rx", None)
        buf = getattr(rx, "buf", None)
        if buf is None or len(buf) < 800:
            return False
        x = np.asarray(buf[-800:], dtype=float)
        n = np.arange(800)
        # Non-coherent over eight 12.5 ms blocks: ANSam reverses phase every 450 ms, and a coherent 100 ms sum
        # across a reversal cancels (the first live try fell back exactly on one, at 6.09 s).
        z = (x * np.exp(-2j * math.pi * 2100.0 * n / 8000.0)).reshape(8, 100)
        amp = float(np.mean(np.abs(z.sum(axis=1)))) * 2 / 100
        rms = math.sqrt(float(np.mean(x * x)) * 2)
        return rms > 40 and amp / rms > 0.6

    def _step_v8(self) -> None:
        if self._qc_answerer is not None:
            self._sync_qc_events()
            return
        st = self._v8.status
        # Plain ANS can start V.22 at once only when no legacy V.32 AC is possible; otherwise the AC detector
        # keeps listening (a V.32 answerer sends ANS, then AC) and V.22 waits for the patience timeout.
        plain_now = st == 0 and self._v8.plain_ans and self._ac is None
        if (st == 0 and self.calling and self._v8.plain_ans and self._plain_ans_aa
                and self.allow & V8_MOD_V32):
            # A legacy answerer: no V.8 to wait for. V.32 5.4.1 has the caller send AA after >= 1 s of answer tone
            # (slmodemd does, and a Patton dial-in pool then went straight to V.32 instead of probing V.22bis/V.21
            # first). An answerer that wants V.22bis says so with USB1, which _feed_pcm_negotiating still watches.
            self._log("plain ANS: sending V.32 AA now (V.32 5.4.1); USB1 from the answerer would mean V.22bis")
            self._choose("v32")
            self.engine.state, self.engine._tone_n = "aa", 0
            self._aa_probe = self._usb1 is not None
            if self._aa_probe:
                # USB1 sent before our AA reached the answerer is not its answer to AA: a 1771 replay took USB1 at
                # 1.9 s after AA (1.3 s round trip) as V.22bis, where the live Patton goes to V.32 on AA (2026-11-22).
                self._usb1 = _LegacyUSB1()
                self._aa_probe_wait = self._usb1_aa_window
                self._aa_probe_t, self._usb1_onset = 0, None
                self._usb1_onset_detector = _LegacyUSB1()
                self._v22_settled = _V22Scrambled()
                self._usb1_immediate_s1 = False
            return
        if st == 2:
            if not self._v8.cj_repeats:                 # with a second CJ it is the same JM, measured already
                self._note_v8_response()
            self.negotiated_protocols = int(self._v8.result.get("protocols", V8_PROTOCOL_NONE))
            result = self._v8.result
            self.v8_result = dict(result)
            kind = self._pick(result["modulations"])
            pcm_role = int(result.get("pcm_negotiated_bits", 0))
            self._log(f"V.8 complete: {result}")
            if pcm_role:
                if pcm_role != self.pcm_availability or self.v90_engine_factory is None:
                    # Do not silently start voiceband V.34 after the peers
                    # agreed to a digital PCM role; that would corrupt the
                    # negotiated call rather than provide a valid fallback.
                    self.kind = "v90-unavailable"
                    self._failed = True
                    self._log("V.8 negotiated a PCM role without a matching V.90 engine; refusing V.34 fallback")
                    self._v8.close()
                    self._v8 = None
                    return
                # The engine names follow the usual direction, but V.90 sets
                # the role by PCM side whichever modem dialled.
                role = ("analogue-caller" if pcm_role == V8_PCM_ANALOG
                        else "digital-answerer")
                self._choose("v90", v90_role=role, v8_result=result)
                return
            if kind is not None:
                done, queued = self._v8, bytes(self._queued)
                self._choose(kind)
                times = done.stage_times
                if self.calling and "cm" in times:
                    done.listen_for_jm(times["cj_pending"] - times["cm"])
                    self._v8_done, self._v8_done_bytes = done, bytearray(queued)
            elif self.allow & V8_MOD_V22:
                # No common modulation: fall back to V.22/V.22bis as before, rather than leaving the line silent.
                self._log("V.8 completed without an allowed common modulation: falling back to V.22/V.22bis")
                self._choose("v22")
            elif not self._no_common_logged:
                self._no_common_logged = True       # _step_v8 runs on every receive block; log once
                self._log("V.8 completed without an allowed common modulation and V.22 is not allowed")
        elif st == 4 and self.calling:
            # CM drew no JM within V.8's window. What the answerer sends now decides, not a clock. V.8 8.2.2: an answerer
            # that hears no CM ends ANSam after 5 +- 1 s and continues per V.32 bis Annex A, so a tone or JM carrier
            # still present means it is in V.8 and simply has not heard us (8.1.2: CM goes on until JM). Four Astound calls
            # (2026-11-19/20) spent 12 s on legacy V.34 and 12 s on V.32 while the answerer kept sending ANSam for
            # 40 s; it had never heard our CM, so no other modulation could have reached it either.
            if self._v8._stage == "cj_pending" or self._answerer_in_v8():
                if self._v8.continue_cm():
                    self.cm_extensions += 1
                    self._log("CM drew no JM, but the answerer is still in V.8 (answer tone or JM carrier): "
                              "CM continues")
            elif not self._automode_listen:
                # V.34 is reached only through V.8 (V.34 11.1): without it, V.32 and V.22bis are what is left.
                self._automode_listen = True
                self._log("CM drew no JM and the answerer has left V.8: V.34 ruled out; listening as a "
                          "V.32 bis Annex A calling modem (AC means V.32, USB1 means V.22bis)")
        elif (st == 3 or st == 4 or plain_now
              or (st == 0 and self._patience_over())):
            # No ANSam or plain V.25 ANS follows the direct legacy path. In
            # particular, don't spend another 12 seconds on undefined V.34
            # startup before the already-supported V.32/V.22 paths.
            if not self.calling and self.allow & V8_MOD_V32:
                self._log("no V.8 partner: probing legacy V.32 AC")
                self._choose("v32", probe=True)
            elif self.allow & V8_MOD_V22:
                if self._v8.plain_ans:
                    # Plain ANS: the answerer is a V.22-era modem. Start V.22/V.22bis now, not after the 12 s V.8 timeout,
                    # and keep the answer tone away from the V.22 engine (a V.22 caller trains on it otherwise).
                    self._log("plain ANS (no V.8 partner): starting V.22/V.22bis")
                    self._tone_gate = AnsGate()
                else:
                    self._log("no V.8 partner: falling back to V.22/V.22bis")
                self._choose("v22")
            elif self.allow & V8_MOD_V32:
                self._choose("v32")

    def _start_quick_connect(self) -> None:
        request = self._v8.quick_connect_request
        if request is None or self._qc_answerer is not None:
            return
        from v92_qc_answerer import V92QuickConnectAnswerer

        lapm_offer = bool(self.protocols & V8_PROTOCOL_LAPM_V42)
        self._qc_answerer = V92QuickConnectAnswerer(
            peer=request, law=self.v92_quick_connect_law,
            lapm_offer=lapm_offer,
            level_code=self.v92_quick_connect_level_code,
            amplitude=self._v8.amp)
        self.kind = "v92-qc"
        self._log("V.92 Quick Connect QC1a accepted: "
                  f"UQTS={request.get('uqts_code'):#x}, "
                  f"Ucode={request.get('ucode')}, LAPM offer={lapm_offer}, "
                  f"agreed={self._qc_answerer.lapm}")
        self._sync_qc_events()

    def _sync_qc_events(self) -> None:
        qc_engine = self._qc_answerer
        if qc_engine is None:
            return
        while self._qc_events_seen < len(qc_engine.events):
            name, value = qc_engine.events[self._qc_events_seen]
            self._qc_events_seen += 1
            self._log(f"V.92 Quick Connect {name}: {value}")

    def _finish_quick_connect(self) -> None:
        qc_engine = self._qc_answerer
        if qc_engine is None:
            return
        self._sync_qc_events()
        if qc_engine.expired:
            self._log("V.92 Quick Connect timed out waiting for TONEq; restarting V.8")
            self._qc_answerer = None
            self._qc_events_seen = 0
            self.kind = "v8"
            self._v8.resume_after_quick_connect_timeout()
            return
        if not qc_engine.complete:
            return
        from v8 import V8_CALL_V_SERIES

        self._log("V.92 Quick Connect TONEq qualified; entering V.90/V.92 Phase 2")
        self._v8.result = {
            "status": 2,
            "call_function": V8_CALL_V_SERIES,
            "modulations": V8_MOD_V34,
            "protocols": (V8_PROTOCOL_LAPM_V42 if qc_engine.lapm
                          else V8_PROTOCOL_NONE),
            "pcm": True,
            "pcm_availability": V8_PCM_ANALOG,
            "pcm_negotiated": True,
            "pcm_negotiated_bits": V8_PCM_DIGITAL,
            "pcm_local_availability": V8_PCM_DIGITAL,
            "quick_connect": True,
            "quick_connect_peer": dict(qc_engine.peer),
        }
        self._v8.status = 2
        self._qc_answerer = None
        self._qc_events_seen = 0
        self._step_v8()

    # -- engine surface --------------------------------------------------------------------------------------------
    @property
    def tx_g711(self):
        """Expose exact-codeword transmit only when the selected engine supports it."""
        engine = self.engine
        method = None if engine is None else getattr(engine, "tx_g711", None)
        if engine is None and self._qc_answerer is not None:
            return self._qc_answerer.tx_g711
        return method if callable(method) else None

    @property
    def feed_g711(self):
        """Expose exact-codeword receive only after a raw-G.711 engine is selected."""
        engine = self.engine
        method = None if engine is None else getattr(engine, "feed_g711", None)
        if engine is None and self._qc_answerer is not None:
            return self._feed_qc_g711
        if not callable(method):
            return None

        def feed(payload, codec, context):
            # The DCE feeds a raw-G.711 engine (V.90) directly, past feed_pcm's engine sync, so take its
            # round-trip measurement here; _note_engine_round_trip records a reading only when it changes.
            out = method(payload, codec, context)
            self._note_engine_round_trip(engine)
            return out
        return feed

    @property
    def feed_gap(self):
        """Expose sample-gap notification only when the selected engine supports it."""
        engine = self.engine
        method = None if engine is None else getattr(engine, "feed_gap", None)
        if engine is None and self._qc_answerer is not None:
            return self._feed_qc_gap
        return method if callable(method) else None

    def _feed_qc_g711(self, payload: bytes, codec: str, context: dict) -> bytes:
        del context
        with self._rx_lock, self._lock:
            qc_engine = self._qc_answerer
            if qc_engine is None:
                return b""
            qc_engine.feed_g711(payload, codec)
            self._finish_quick_connect()
            return b""

    def _feed_qc_gap(self, samples: int, codec: str, context: dict) -> bytes:
        del context
        with self._rx_lock, self._lock:
            qc_engine = self._qc_answerer
            if qc_engine is None:
                return b""
            if codec != self.v92_quick_connect_law:
                raise ValueError("QC gap codec does not match the negotiated G.711 law")
            qc_engine.feed_gap(samples)
            self._finish_quick_connect()
            return b""

    def tx_coded(self, count: int, alaw: bool) -> bytes | None:
        """``tx_samples`` as G.711 codewords, from an engine that can (V.22, V.34). None, and nothing done: ask tx_samples."""
        with self._lock:
            eng = self.engine
            make = getattr(eng, "tx_coded", None)
            if make is not None and self.kind == 'v34' and self._tx_media_deadline is not None:
                eng.set_tx_media_deadline(self._tx_media_deadline + (self._t - self._tx_media_sample) / 8000)
            out = None if make is None or self._failed or self._trace_tx else make(count, alaw)
            if out is not None:
                self._t += count
                if len(eng.events) != self._engine_events_seen:           # its round trip is the receiver's to ask for
                    self._sync_engine_events()
            return out

    def tx_samples(self, count: int) -> list[int]:
        started = time.monotonic() if self._trace_tx else None
        cpu_started = time.thread_time() if self._trace_tx else None
        with self._lock:
            acquired = time.monotonic() if self._trace_tx else None
            cpu_acquired = time.thread_time() if self._trace_tx else None
            try:
                self._t += count
                if self._failed:
                    return [0] * count
                if self.engine is None and self._qc_answerer is not None:
                    return self._qc_answerer.tx_samples_pcm(count)
                if self.engine is None:
                    return self._v8.tx(count)
                if self.kind == 'v34' and self._tx_media_deadline is not None:
                    setter = getattr(self.engine, 'set_tx_media_deadline', None)
                    if setter is not None:
                        setter(self._tx_media_deadline + (self._t-count-self._tx_media_sample)/8000)
                engine = self.engine
                out = engine.tx_samples(count)
                if len(engine.events) != self._engine_events_seen:        # its round trip is the receiver's to ask for
                    self._sync_engine_events()
                return out
            finally:
                if self._trace_tx:
                    ended, cpu_ended = time.monotonic(), time.thread_time()
                    self._tx_timing = dict(lock_wait_seconds=acquired-started,
                        lock_wait_cpu_seconds=cpu_acquired-cpu_started,
                        engine_seconds=ended-acquired,
                        engine_cpu_seconds=cpu_ended-cpu_acquired)

    def set_tx_media_deadline(self, deadline: float) -> None:
        """Anchor the current generated-sample cursor to an RTP TX deadline."""
        with self._lock:
            self._tx_media_deadline = float(deadline)
            self._tx_media_sample = self._t

    def _note_receive_transport(self, method: str, samples: int) -> None:
        # Notification belongs to the current receive chunk/selected engine.
        # Do not retain V.8-era marks for an engine selected on a later chunk.
        with self._rx_lock:
            with self._lock:
                note = getattr(self.engine, method, None)
                if note is not None:note(samples)

    def note_concealed_rx(self, n: int) -> None:
        self._note_receive_transport('note_concealed_rx', n)

    def note_transport_discontinuity_rx(self, n: int = 0) -> None:
        self._note_receive_transport('note_transport_discontinuity_rx', n)

    def set_rx_media_deadline(self, deadline: float) -> None:
        """Bind only the next RX chunk, never a later V8-selected engine."""
        with self._rx_lock:
            self._rx_media_deadline = float(deadline)

    def feed_pcm(self, pcm: bytes) -> bytes:
        # Keep receive and shutdown serialized, but do not hold the dispatch
        # lock through V.34's DSP. Match the selected engine's direct-DCE
        # TX/RX concurrency; the caller protects its own waveform splices.
        # Blocking TX here stalls RTP during expensive training.
        with self._rx_lock:
            deadline, self._rx_media_deadline = self._rx_media_deadline, None
            with self._lock:
                if self._failed:
                    return b""
                if self._v8_done is not None and self._repeat_cj(pcm):
                    return b""
                engine = self.engine if self.kind == 'v34' else None
                if engine is None and self._only_the_engine():
                    if self.kind != 'v32':                  # V.32 has a lock of its own, see _feed_pcm_negotiating
                        engine = self.engine
                        out = engine.feed_pcm(pcm)
                        if engine is not self._no_round_trip or len(engine.events) != self._engine_events_seen:
                            self._sync_engine_events()
                        return out
                    engine = self.engine
            if engine is not None:
                setter = getattr(engine, 'set_rx_media_deadline', None)
                if deadline is not None and setter is not None:
                    setter(deadline)
                out = engine.feed_pcm(pcm)
                with self._lock:
                    self._sync_engine_events()
                return out
            return self._feed_pcm_negotiating(pcm)

    def _only_the_engine(self) -> bool:
        """The engine is connected and what it hears decides nothing here any more."""
        return (self.engine is not None and self._legacy_probe_at is None and self._caller_marks is None
                and not (self._aa_probe or self._fsk_answer_pending) and self._tone_gate is None and self.engine.connected)

    def _repeat_cj(self, pcm: bytes) -> bool:
        """An answerer that did not get our CJ goes on with JM, and we waited 45 s for its V.34 (Neo-Vintage,
        2026-12-27). Go back into V.8 for another CJ, as often as a whole JM shows that the last one was lost: S7 ends
        a call that gets no carrier. True: this audio is dealt with."""
        import struct  # noqa: PLC0415

        v8 = self._v8_done
        still = v8.jm_goes_on(struct.unpack(f"<{len(pcm) // 2}h", pcm))
        if still is None:
            return False
        held, self._v8_done, self._v8_done_bytes = self._v8_done_bytes, None, bytearray()
        if not still or getattr(self.engine, "connected", False):
            return False
        self._log("the answerer still sends JM: our CJ was lost, sending CM and CJ again")
        self._sync_engine_events()
        if hasattr(self.engine, "close"):
            self.engine.close()
        v8.repeat_cj()
        self.engine, self.kind, self._v8 = None, "v8", v8
        self._queued[:0] = held                         # the next engine sends it
        return True

    def _feed_pcm_negotiating(self, pcm: bytes) -> bytes:
        import struct  # noqa: PLC0415

        if len(pcm) % 2:
            raise ValueError("linear PCM input must contain complete samples")
        samples = list(struct.unpack(f"<{len(pcm) // 2}h", pcm))
        # An answerer keeps about a second of receive history: V.8 can finish after the caller has already begun
        # its first Phase 2 frame (INFO0a for the V.90 digital answerer, INFO0c for V.34).
        if not self.calling or (self.pcm_availability == V8_PCM_DIGITAL
                                and self.v90_engine_factory is not None):
            start = self._rx_sample_cursor
            self._rx_sample_cursor += len(samples)
            self._v90_rx_preroll.append((start, bytes(pcm)))
            self._v90_rx_preroll_samples += len(samples)
            excess = self._v90_rx_preroll_samples - self._v90_rx_preroll_limit
            while excess > 0 and self._v90_rx_preroll:
                old_start, old_pcm = self._v90_rx_preroll.popleft()
                old_samples = len(old_pcm) // 2
                if old_samples <= excess:
                    self._v90_rx_preroll_samples -= old_samples
                    excess -= old_samples
                else:
                    cut = excess
                    old_start += cut
                    old_pcm = old_pcm[2 * cut:]
                    old_samples -= cut
                    self._v90_rx_preroll.appendleft((old_start, old_pcm))
                    self._v90_rx_preroll_samples -= cut
                    excess = 0
        detector = None
        with self._lock:
            if self.engine is None:
                if self._qc_answerer is not None:
                    self._qc_answerer.feed_pcm(samples)
                    self._finish_quick_connect()
                    return b""
                self._v8.rx(samples)
                self._start_quick_connect()
                if self._qc_answerer is not None:
                    self._finish_quick_connect()
                    return b""
                if self._v8.status != 2:
                    detector = self._no_v8_v34_detector

        # INFO0 demodulation is DSP work. Keep it outside the dispatch lock so
        # a slow scan cannot hold up the media TX thread.
        matched = detector is not None and detector.feed(samples)
        if matched:
            report = detector.report()
            retained = detector.retained_pcm()
            selected = None
            with self._lock:
                # TX-side no-V.8 timeout selection can race this scan. Only
                # take the V.34 handoff if the chain is still negotiating.
                if not self._failed and self.engine is None and self._v8.status != 2:
                    self._log("opt-in INFO0c+Tone B match: entering direct V.34 answer Phase 2; "
                              f"detector={report}")
                    self._choose("v34")
                    selected = self.engine
            if selected is not None:
                replay_started = time.perf_counter_ns()
                selected.feed_pcm(retained)
                replay_ms = (time.perf_counter_ns() - replay_started) / 1e6
                with self._lock:
                    self._sync_engine_events()
                    self._log(f"V.34 detector handoff replay took {replay_ms:.3f} ms; TX lock held 0 ms")
                return b""

        with self._lock:
            if self.engine is None:
                # USB1 is the answerer choosing V.22bis, so it also settles a CM that drew no JM: a weak-AM tone can
                # be either a V.8 answerer (another Patton line at 2.9% AM, two commercial references at 1.6-1.9%) or
                # a legacy one (1771, which sends USB1 right after its tone), and only what follows tells them apart.
                usb1_open = (self._v8.status == 0 or self._automode_listen or
                             (self._v8.status == 1 and getattr(self._v8, "_stage", None) == "cm"))
                if self._usb1 is not None and usb1_open and self._usb1.feed(samples):
                    if self.calling and self._usb1_aa and self.allow & V8_MOD_V32:
                        # Also with no CM sent and no plain ANS decided on: Stellar Darkness (12-26) ends its answer
                        # tone after 2.0 s and states 14400, and was taken for a V.22bis modem at its USB1.
                        after = "after our CM drew no JM" if self._v8.status in (1, 4) else "without V.8"
                        self._log(f"legacy V.22 USB1 {after}: offering V.32 AA first "
                                  f"(V.22bis if USB1 outlasts {self._usb1_aa_window / 8000:.1f} s)")
                        self._choose("v32")
                        self.engine.state, self.engine._tone_n = "aa", 0
                        # Tc is counted from USB1's onset, which the detector's two qualifying blocks put
                        # run_samples() before now. V.32 bis A.2.1.2 starts the timer on detection; counting from the
                        # onset is an interoperability choice: the 0.4 s of qualification came on top of Tc, and
                        # Heights BBS (12-19) dropped its USB1 after 4.1 s, just as the late window closed.
                        run = self._usb1.run_samples()
                        self._usb1 = _LegacyUSB1()
                        self._aa_probe = True
                        self._aa_probe_wait = max(0, self._usb1_aa_window - run)
                        self._aa_probe_t, self._usb1_onset = 0, -run
                        self._usb1_onset_detector = None
                        self._v22_settled = _V22Scrambled()
                        self._usb1_immediate_s1 = True        # short ANS, V.8 or no tone: A.2.1.2, not A.2.1.3
                        return b""
                    if self._v8.status in (1, 4):
                        self._log("legacy V.22 USB1 detected after our CM drew no JM: the answerer chose V.22bis")
                    else:
                        self._log("legacy V.22 USB1 detected: sustained 2250 Hz")
                    self._choose("v22")
                    return b""
                # A pure 2225 Hz tone is a Bell 212A answer tone or a Bell 103 mark: a modem that will never offer
                # V.8, so start V.22 now (its engine takes 2225 Hz as the national answer tone, V.22 6.3.1.1) rather
                # than after the V.8 timeout. The detector keeps running in V.22 for the Bell 103 decision.
                if self._bell is not None and usb1_open and self._bell.feed(samples):
                    self._log("Bell answer tone (unmodulated 2225 Hz, no V.8): starting V.22 for a Bell 212A answerer")
                    self._choose("v22")
                    return b""
                # ANS phase reversals can look like ANSam. A dominant AC
                # pair can resolve an unanswered CM attempt, but cannot
                # override a completed menu exchange.
                awaiting_legacy = (self._v8.status == 0 or self._automode_listen or
                                   (self._v8.status == 1 and self._v8._stage == "cm"))
                if self._ac is not None and awaiting_legacy and self._ac.feed(samples):
                    self._log("legacy V.32 AC detected: sustained 600/3000 Hz")
                    self._choose("v32")
                    self.engine.feed_pcm(pcm)
                    self._sync_engine_events()
                    return b""
                self._step_v8()
                return b""
            # Only while V.32 is a probe does what it hears decide anything here.
            if self.kind == "v34" or self.kind == "v32" and self._legacy_probe_at is None:
                selected_engine = self.engine
            else:
                selected_engine = None
            if self._tone_gate is not None:
                samples = self._tone_gate.process(list(struct.unpack(f"<{len(pcm) // 2}h", pcm)))
                pcm = struct.pack(f"<{len(samples)}h", *samples)
            if self._aa_probe:
                if self.kind != "v32" or getattr(self.engine, "state", "") != "aa":
                    self._aa_probe = False                   # the answerer took V.32 (AC reversal) or we moved on
                else:
                    block = list(struct.unpack(f"<{len(pcm) // 2}h", pcm))
                    self._aa_probe_t += len(block)
                    # Tc runs from USB1's own onset (V.32 bis A.2.1.2), not from our AA. On plain ANS our AA goes out
                    # into the answerer's post-tone silence; a Patton (a dial-in pool, 2026-11-27) began USB1 2.6 s
                    # later, heard our AA during it and switched to AC 1.2 s after USB1 began, but a window counted
                    # from our AA had already run out and the chain took V.22bis (a V.22 call that never trained).
                    if (self._usb1_onset is None and self._usb1_onset_detector is not None
                            and self._usb1_onset_detector.feed(block)):
                        self._usb1_onset = self._aa_probe_t - self._usb1_onset_detector.run_samples()
                    # USB1 is tracked continuously, so once Tc has passed "USB1 is again detected" (A.2.1.2) is its
                    # presence in the latest blocks, not a fresh 0.4 s qualification started after the window.
                    self._usb1.feed(block)
                    if self._usb1_onset is not None and self._v22_settled.feed(block):
                        # USB1 ended, but not in AC: it took our AA for a V.22 caller (TuxedoCat, 2026-12-30, 2.3 s
                        # into USB1) and will send this until it gives up.
                        self._aa_probe = False
                        self._log("scrambled V.22 after USB1 instead of AC: the answerer is in V.22")
                        self._choose("v22")
                        self.engine.begin_after_automode_usb1()
                        return b""
                    if self._aa_probe_wait > 0:
                        self._aa_probe_wait -= len(block)    # AA still on its way: USB1 here is the old offer
                    elif self._usb1.present:
                        onset = (self._usb1_onset if self._usb1_onset is not None
                                 else self._aa_probe_t - self._usb1.run_samples())
                        # "Again detected" is a block that ends after Tc. Any earlier one may be the USB1 of an answerer
                        # that did not hear our AA and has just gone over to AC (Ta = 3000 +- 50 ms).
                        if self._aa_probe_t - len(self._usb1.pending) - onset >= self._usb1_aa_window:
                            self._aa_probe = False
                            self._log("legacy V.22 USB1 detected after our AA: the answerer chose V.22bis")
                            self._choose("v22")
                            # A.2.1.2: S1 (or 1200's scrambled ones) now; the USB1 wait was the automode wait itself.
                            # The plain-ANS probe does not measure the ANS that remained after its first second, so it
                            # cannot tell A.2.1.2 from A.2.1.3 (long ANS: 456 ms silence before S1) and keeps the
                            # V.22 bis 6.3.1.1.1 start.
                            if self._usb1_immediate_s1:
                                self.engine.begin_after_automode_usb1()
                            return b""
            if selected_engine is None:
                out = self.engine.feed_pcm(pcm)
                self._sync_engine_events()
                if self.kind == "v22" and self._bell is not None and not self.engine.connected:
                    self._bell.feed(list(struct.unpack(f"<{len(pcm) // 2}h", pcm)))
                self._check_b103_fallback()
                if self.engine.connected and (self._fsk_answer_pending
                                              or self.kind == "v22" and self._caller_marks is not None):
                    self._caller_marks = None                   # trained: the answer is no longer provisional
                    self._fsk_answer_pending = False
                    if self._queued:
                        self.engine.feed_bytes(bytes(self._queued))
                        self._queued.clear()
                if self.kind == "v22" and self._caller_marks is not None and not self.engine.connected:
                    samples = list(struct.unpack(f"<{len(pcm) // 2}h", pcm))
                    for kind, mark in self._caller_marks.items():
                        if mark.feed(samples):
                            self._caller_marks = None
                            self._fsk_answer_pending = True     # hold bytes until the caller has our idle mark
                            self._log(f"answering V.22, the caller sends only its "
                                      f"{'Bell 103' if kind == 'b103' else 'V.21'} calling mark: "
                                      f"answering it at 300 bit/s")
                            self._choose(kind)
                            return b""
                if self._legacy_probe_at is not None:
                    if self.engine.state not in ("gap", "ac"):
                        self._legacy_probe_at = None
                        self._log("legacy V.32 probe accepted: caller answered AC")
                        if self._queued:
                            self.engine.feed_bytes(bytes(self._queued))
                            self._queued.clear()
                    elif self._t - self._legacy_probe_at >= 16000 and self.allow & V8_MOD_V22:
                        self._log("legacy V.32 probe unanswered: falling back to V.22/V.22bis")
                        self._choose("v22")
                return out
            # A TX-side fallback can select V.34 while the detector scans
            # outside the lock. Keep that race on V.34's normal unlocked
            # receive path too. V.32 has its own lock and lets the sender in while it learns a training
            # (V32Modem._sender_first); under ours the sender would wait for all of it.
        out = selected_engine.feed_pcm(pcm)
        with self._lock:
            self._sync_engine_events()
        return out

    def _provisional_answer(self) -> bool:
        """Hold terminal bytes while answering V.22 that a 300-bit/s caller could still replace, and after switching to
        that caller until our FSK engine has carrier: the caller only decodes once it has our idle mark."""
        if self.engine is None or self.engine.connected:
            return False
        return (self.kind == "v22" and self._caller_marks is not None) or self._fsk_answer_pending

    def feed_bytes(self, data: bytes) -> None:
        with self._lock:
            if self._failed:
                return
            if self.engine is None or self._legacy_probe_at is not None or self._provisional_answer():
                self._queued += data
                return
            if self._v8_done is not None:
                self._v8_done_bytes += data
            engine = self.engine
            if self.kind != "v32":
                engine.feed_bytes(data)
                return
        engine.feed_bytes(data)                         # may wait for V.32's receiver; our sender must not wait with it

    @property
    def connected(self) -> bool:
        engine = self.engine
        return False if engine is None else engine.connected

    def __getattr__(self, name: str):
        eng = self.__dict__.get("engine")
        if eng is not None:
            return getattr(eng, name)
        defaults = {"connected": False, "bit_rate": 0, "v42_mode": "off", "v42_lost": False, "v42_compression": None,
                    "v42_resolved": False, "rx_signal_power_dbm0": -90.0, "pending_bits": 0}
        if name in defaults:
            value = defaults[name]
            return (lambda: value) if name == "pending_bits" else value
        if name == "is_settled":
            return lambda: False
        raise AttributeError(name)

    def close(self) -> None:
        with self._rx_lock, self._lock:
            if self._v8 is not None:
                self._v8.close()
            if self.engine is not None and hasattr(self.engine, "close"):
                self.engine.close()
