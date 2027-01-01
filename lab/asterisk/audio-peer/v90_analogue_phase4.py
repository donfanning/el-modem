"""Analogue-caller V.90 Phase 4 control-frame symbol encoder.

This maps caller CPt/CP/CP′ information bits to upstream V.34 rotation and
quarter decisions. It is the inverse counterpart to ``V90CpSymbolDecoder``;
sample shaping and the connected modem's carrier/timing loops remain the
responsibility of the caller's waveform transmitter.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Iterable
import math
from numbers import Integral

import v34_tx
from pcm_slip import FrameSlip
from v90_cp import build_cp_frame, parse_cp
from v90_digital_phase4_rx import V90DigitalPhase4Receiver
from v90_digital_phase4 import ri_codewords
from v90_mp import V90MpScanner
from v90_mp_policy import select_analog_upstream_profile
from v90_analogue_upstream_tx import (V90AnalogueUpstreamTransmitter,
                                      upstream_power_estimate_job)
from v90_lapm import V90LapmLink


# R-i acquisition tries all 128 UINFO values. Generating each 24-codeword
# reference inside the packet receive path costs tens of milliseconds, so
# prepare both negotiated G.711 laws once when this caller-side module loads.
_RI_CODEWORD_REFERENCES = {
    law: tuple(ri_codewords(uinfo, law, duration_symbols=24)
               for uinfo in range(128))
    for law in ("pcmu", "pcma")
}


def qam_symbols(decisions: Iterable[tuple[int, int]],
                constellation: int) -> list[complex]:
    """Map analogue GPA decisions onto the V.34 QAM constellation points.

    V.90 supplies the differential rotation and optional quarter index; the
    existing V.34 pulse shaper consumes complex points. This boundary performs
    only the normative point lookup and leaves pulse shaping/carrier timing to
    ``StreamQam``.
    """
    if constellation not in (4, 16):
        raise ValueError("caller Phase 4 constellation must be 4 or 16")
    points = []
    for decision in decisions:
        if (not isinstance(decision, (tuple, list)) or len(decision) != 2):
            raise ValueError("QAM decision must be a (rotation, quarter) pair")
        rotation, quarter = decision
        if (isinstance(rotation, bool) or not isinstance(rotation, Integral)
                or not 0 <= rotation < 4
                or isinstance(quarter, bool) or not isinstance(quarter, Integral)
                or not 0 <= quarter < 4):
            raise ValueError("QAM rotation and quarter must be integers in 0..3")
        if constellation == 4 and quarter != 0:
            raise ValueError("four-point QAM decisions cannot carry a quarter index")
        base = complex(*v34_tx.C16[int(quarter)])
        points.append(base * v34_tx.ROT_CW[int(rotation)])
    return points



SCR_BEFORE_CP = 0.4      # seconds of SCR we send after R-bar-i while there is no MP (at most 4 s, 9.4.2.2)

# Rd / R-bar-d frame counts (8.6.4, 9.6): frames of R that arm detection, and R-bar-d's length (24T).
RD_ARM_FRAMES = 8
RBAR_FRAMES = 4

# Faulty-frame share, over SUSTAINED_FAULT_WINDOWS hold windows, that ends DATA instead of being held (see
# _note_data_frame_fault). One maximal held burst is 1/5 = 20% of that span, below the limit.
SUSTAINED_FAULT_WINDOWS = 5
SUSTAINED_FAULT_FRACTION = 0.25

class V90AnaloguePhase4Encoder:
    """Encode CP-family control bits with the analogue GPA/differential state.

    Instantiate at the first CPt symbol and preserve one encoder through CP
    and CP′. The selected four- or sixteen-point geometry is fixed for the
    control exchange. ``encode_bits`` returns ``(rotation, quarter)`` pairs
    for the caller's V.34 QAM waveform path.
    """

    def __init__(self, constellation: int):
        if constellation not in (4, 16):
            raise ValueError("caller CP constellation must be 4 or 16")
        self.constellation = int(constellation)
        self._width = 2 if constellation == 4 else 4
        self.reset()

    def reset(self) -> None:
        """Reset GPA and differential memories at the CPt boundary."""
        self._gpa = [0] * 23
        self._rotation = 0

    def encode_bits(self, bits: Iterable[int]) -> list[tuple[int, int]]:
        values = list(bits)
        if any(isinstance(bit, bool) or not isinstance(bit, Integral)
               or bit not in (0, 1) for bit in values):
            raise ValueError("caller Phase 4 input must contain bits")
        values = [int(bit) for bit in values]
        if len(values) % self._width:
            raise ValueError("caller Phase 4 control frame must align to symbol width")
        symbols = []
        for offset in range(0, len(values), self._width):
            scrambled = []
            for bit in values[offset:offset + self._width]:
                coded = bit ^ self._gpa[4] ^ self._gpa[22]
                self._gpa = [coded, *self._gpa[:22]]
                scrambled.append(coded)
            self._rotation = (
                self._rotation + 2 * scrambled[1] + scrambled[0]) % 4
            quarter = (2 * scrambled[3] + scrambled[2]
                       if self.constellation == 16 else 0)
            symbols.append((self._rotation, quarter))
        return symbols

    def encode_cp_frame(self, **fields) -> tuple[list[int], list[tuple[int, int]]]:
        """Build and encode one caller CP-family control frame."""
        bits = build_cp_frame(**fields)
        return bits, self.encode_bits(bits)


class V90AnaloguePhase4Controller:
    """Pair caller CP negotiation with exact-codeword downstream reception.

    The CPt/CP offers are explicit local capability choices. The controller
    checks the answerer's MP against the selected CP's analogue rate mask,
    emits CP and CP′ with continuous caller-side GPA/differential state, then
    qualifies the two ED frames and all 48 B1d frames before exposing
    downstream data bits. Caller upstream B1 and LAPM bits run concurrently
    with answerer B1d on the independent V.34 transmit clock. Sample
    modulation and carrier/timing recovery remain in the caller's waveform/DSP
    layer.
    """

    WAIT_MP = "wait-mp"
    WAIT_MP_PRIME = "wait-mp-prime"
    WAIT_ED = "wait-ed"
    WAIT_B1D = "wait-b1d"
    DATA = "data"
    FAILED = "failed"

    ED_WAIT_UNMEASURED_FRAMES = max(512, math.ceil(8000 * 3.0 / 6.0))

    @property
    def _ed_wait_limit_frames(self) -> int:
        if not self.round_trip_measured:
            return self.ED_WAIT_UNMEASURED_FRAMES
        return math.ceil((5 * 8000 + 2 * max(0, int(self.round_trip_samples))) / 6)

    def __init__(self, *, cpt_fields: dict, cp_fields: dict, law: str,
                 constellation: int, baud: float, carrier: float,
                 capture_data_bits: bool = False, lapm_detect: bool = True,
                 data_fault_hold_frames: int = 0,
                 renegotiation_constellation: int | None = None):
        self.law = str(law).lower()
        self.lapm_detect = bool(lapm_detect)
        if (isinstance(data_fault_hold_frames, bool)
                or not isinstance(data_fault_hold_frames, int)
                or data_fault_hold_frames < 0):
            raise ValueError("data_fault_hold_frames must be a non-negative integer")
        # 0 keeps the fail-closed default: the first invalid DATA frame ends
        # Phase 4. A positive hold rides through that many consecutive
        # invalid frames (signal loss or a peer retrain) before failing.
        self.data_fault_hold_frames = data_fault_hold_frames
        self._data_fault_run = 0
        self._data_frames = 0
        # Faulty data frames over the last hold window: the hold rides out bursts (spliced silence), but a sustained
        # fault rate means the line or the peer has changed and must not be masked (2026-11-22: a Patton 3120 sent
        # ~47% faulty frames for 45 s, every run short enough to be held, until it hung up).
        self._fault_window: deque[int] = deque()
        self._fault_window_sum = 0
        # Digital-initiated rate renegotiation (V.90 9.6.2.2): Rd / R-bar-d detection in DATA, then the MP exchange
        # again. A Patton 3120 asked to step our upstream down this way on three calls we never answered
        # (2026-11-22, review #1005).
        self._r_pattern: tuple[int, ...] | None = None
        self._r_frames = 0
        self._rbar_frames = 0
        self._rd_armed = False
        self._rd_quiet_frames = 0
        self.renegotiating = False
        self.renegotiations = 0
        # The upstream ceiling the digital modem asked for in a rate renegotiation (its MP's max_a2d_rate): the
        # engine keeps it for any later retrain in this call, so we don't climb back to a rate it rejected.
        self.peer_requested_upstream: int | None = None
        self.rd_seen = False
        self.reneg_tx_symbols: list[complex] = []
        # Analogue-initiated rate renegotiation (9.6.2.1): our own upstream ceiling, the S/S-bar/CP phase before
        # the digital modem's Rd, and the round trip that bounds its answer (the engine sets the measured one).
        self.local_upstream_cap: int | None = None
        self._initiating = False
        self._initiate_frames = 0
        self.round_trip_samples = 4000
        self.round_trip_measured = False        # True once the engine has set round_trip_samples from Phase 2
        self._lapm_expiries_at_step = 0
        # A V.42 link carried across a retrain from data (set by the engine before Phase 4 starts).
        self.carried_lapm = None
        if self.law not in ("pcmu", "pcma"):
            raise ValueError("caller Phase 4 law must be 'pcmu' or 'pcma'")
        if constellation not in (4, 16):
            raise ValueError("caller CP constellation must be 4 or 16")
        cpt = dict(cpt_fields)
        cpt.update(kind="cpt", ack=0, law=self.law)
        cp = dict(cp_fields)
        cp.update(kind="cp", ack=0, law=self.law)
        self.cpt_bits = build_cp_frame(**cpt)
        self.cp_bits = build_cp_frame(**cp)
        self.cp_prime_bits = build_cp_frame(**{**cp, "ack": 1})
        self._cp_fields = cp
        self.cpt_profile = parse_cp(self.cpt_bits)
        self.cp_profile = parse_cp(self.cp_bits)
        if self.cpt_profile is None or self.cp_profile is None:
            raise ValueError("caller CP capability frame failed local validation")
        if self.cpt_profile["spectral_sign_bits"] != 0:
            raise NotImplementedError("caller Phase 4 currently requires S_r=0 CPt")
        if self.cp_profile["spectral_sign_bits"] != 0:
            raise NotImplementedError("caller Phase 4 currently requires S_r=0 CP")
        if self.cpt_profile["codec"] != self.law or self.cp_profile["codec"] != self.law:
            raise ValueError("caller CP frames must use the negotiated G.711 law")

        self.constellation = int(constellation)
        self.renegotiation_constellation = int(renegotiation_constellation or constellation)   # Jd, bit 48
        self.baud = float(baud)
        self.carrier = float(carrier)
        self.capture_data_bits = bool(capture_data_bits)
        self.state = self.WAIT_MP
        self.events: list[tuple[str, object]] = []
        self._started = False
        self._encoder = V90AnaloguePhase4Encoder(self.constellation)
        self._receiver = V90DigitalPhase4Receiver(self.cpt_profile, self.law)
        self._scanner = V90MpScanner()
        self._erasure_discard = 0
        self._frame_slip: FrameSlip | None = None
        self._frame_slip_for = None
        self.concealed_codewords = 0
        # After an erasure: B1d frames that may decode wrong while the GPC
        # descrambler and the sign memory refill, and B1d frames an erasure
        # in Ed may have hidden (so B1d can end early, on its content).
        self._b1d_resync_frames = 0
        self._b1d_slack_frames = 0              # how many frames sooner than we count B1d may end
        self._maybe_b1d_frames = 0              # frames in WAIT_ED since the last one known not to be B1d
        self._ed_run_lost = 0                   # erased frames counted into the zero run
        self._ed_probe = None
        self._ed_probe_bits = 0
        self._ed_probe_ones = 0
        self._downstream_pending = bytearray()
        # R-i may repeat while CPt is crossing the analogue channel. Wait for
        # its exact 24T codeword block to stop before treating subsequent
        # codewords as TRN2d/MP. A fixed 24-octet skip only works when the test
        # starts precisely at the post-CPt response boundary.
        self._ri_pending = bytearray()
        self._ri_pattern: bytes | None = None
        self._ri_alignment_end: int | None = None
        self._ri_alignment_phase: int | None = None
        self._trn2d_start: bytes | None = None
        self._awaiting_trn2d = True
        self._scr_symbols = 0                   # SCR sent between CPt and CP
        self._mp_phase: int | None = None       # frames since the accepted MP-prime began, to tell where Ed can be
        self._mp_period = 1
        # Ed is recognized as a consecutive zero-frame run under CPt. After
        # the run, keep one CP-decoded boundary frame as receiver history:
        # the GPC descrambler is self-synchronizing, so a boundary frame that
        # straddles the end of Ed may not itself decode to all ones, while the
        # following complete B1d frames can. Never count that transition
        # frame toward the 48 required B1d frames.
        self._ed_zero_run = 0
        self._ed_wait_frames = 0
        # How long CP′ may take to cross the line and Ed to return: V.90 9.6.2's bound for the same exchange in a
        # rate renegotiation, 5000 ms plus two round trips, with the round trip Phase 2 measured (dynamic
        # adaptation step 2). Without a measurement it stays 3 s, sized from one 0.5 s captured path. A receive
        # frame is six 8 kHz codewords (0.75 ms), so the deadline is independent of symbol baud.
        self._b1d_frames_seen = 0
        self._mp: dict | None = None
        self._failure_reason: str | None = None
        self._failure_code: str | None = None
        self._data_bits: list[int] = []
        self._upstream_b1_started = False
        self.upstream_profile = None
        self.upstream_transmitter: V90AnalogueUpstreamTransmitter | None = None
        self._upstream_power_job = None
        self._upstream_prep_credit = 0
        self.lapm: V90LapmLink | None = None

    def start(self) -> list[tuple[int, int]]:
        """Emit CPt symbols; call once at the V.90 digital Phase 4 boundary."""
        if self.state != self.WAIT_MP or self.events:
            raise RuntimeError("caller Phase 4 controller already started")
        self._started = True
        symbols = self._encoder.encode_bits(self.cpt_bits)
        self.events.append(("cpt-sent", self.cpt_profile))
        return symbols

    def start_qam(self) -> list[complex]:
        """Emit CPt as complex V.34 QAM points for the caller pulse shaper."""
        return qam_symbols(self.start(), self.constellation)

    def _r_signs(self, frame: bytes) -> tuple[int, ...] | None:
        """Signs of a frame whose six codewords are each its interval's highest CP level (signal R), else None."""
        receiver = self._receiver
        points = getattr(receiver, "_codeword_to_point", None)
        sets = getattr(receiver, "code_sets", None)
        if points is None or sets is None:
            return None
        signs = []
        for index, codeword in enumerate(frame):
            point = points.get(codeword)
            if point is None or point[0] != sets[index][0]:
                return None
            signs.append(point[1])
        return tuple(signs)

    def _r_signal(self, frame: bytes, output) -> bool:
        """Track Rd and R-bar-d in DATA; True when this frame belongs to them (not data).

        8.6.4: R repeats +++--- on the highest level of each interval, R-bar the opposite signs, neither
        differentially coded, so either polarity is accepted and the reversal is what matters. Rd is 384T (64
        frames); 8 identical frames arm it (six codewords at the peak level with an exact sign pattern, 8 times
        over, does not occur in scrambled data). R-bar-d is 24T (4 frames); its last frame ends at a data-frame
        boundary, where TRN2d starts (9.6.1.2.2).
        """
        signs = self._r_signs(frame)
        r_shape = signs is not None and signs in ((1, 1, 1, 0, 0, 0), (0, 0, 0, 1, 1, 1))
        if not self._rd_armed:
            if not r_shape:
                self._r_pattern, self._r_frames = None, 0
                return False
            if signs == self._r_pattern:
                self._r_frames += 1
            else:
                self._r_pattern, self._r_frames = signs, 1
            if self._r_frames >= RD_ARM_FRAMES:
                self._rd_armed, self._rbar_frames, self._rd_quiet_frames = True, 0, 0
                self.rd_seen = True
                self.events.append(("v90-rd-detected", {"frame": self._data_frames, "frames": self._r_frames}))
            return True
        if r_shape and signs == self._r_pattern and not self._rbar_frames:
            self._r_frames += 1
            return True
        if r_shape and signs != self._r_pattern:
            self._rbar_frames += 1
            if self._rbar_frames == RBAR_FRAMES:
                self._begin_renegotiation()
            return True
        # Neither: Rd went away without its reversal. Give it a little longer, then go back to data.
        self._rd_quiet_frames += 1
        if self._rd_quiet_frames > RD_ARM_FRAMES:
            self.events.append(("v90-rd-abandoned", {"frames": self._r_frames, "rbar_frames": self._rbar_frames}))
            self._rd_armed, self._r_pattern, self._r_frames, self._rbar_frames = False, None, 0, 0
            return False
        return True

    def _begin_renegotiation(self) -> None:
        """After R-bar-d: receive TRN2d/MP with the CPt mapper, and send S, S-bar, then CP (9.6.2.2)."""
        self.renegotiating = True
        self.renegotiations += 1
        self._rd_armed, self._r_pattern, self._r_frames, self._rbar_frames = False, None, 0, 0
        self.state = self.WAIT_MP
        self._receiver = V90DigitalPhase4Receiver(self.cpt_profile, self.law)
        self._scanner = V90MpScanner()
        self._mp = None
        self._ed_zero_run = self._ed_wait_frames = 0
        self._b1d_frames_seen = self._b1d_slack_frames = self._b1d_resync_frames = 0
        self._maybe_b1d_frames = self._ed_run_lost = 0
        self._data_fault_run = 0
        self._fault_window.clear()
        self._fault_window_sum = 0
        initiated, self._initiating = self._initiating, False
        if not initiated:
            # Responding (9.6.2.2): S and S-bar, then CP from a fresh encoder. When we initiated (9.6.2.1) those are
            # already on the line and CP simply continues.
            self.constellation = self.renegotiation_constellation
            self._encoder = V90AnaloguePhase4Encoder(self.constellation)
            self.reneg_tx_symbols = list(v34_tx.s_signal(128)) + list(v34_tx.s_signal(16, bar=True))
        self._upstream_b1_started = False
        self.events.append(("v90-rate-renegotiation-start", {
            "renegotiation": self.renegotiations, "frame": self._data_frames, "initiated": initiated,
            "upstream_rate": None if self.upstream_profile is None else self.upstream_profile.rate}))

    # Our XID/SABME unanswered for this many T401 periods while the peer idles in flags: it is not hearing us.
    UNANSWERED_T401_EXPIRIES = 3

    def _peer_not_hearing_us(self) -> bool:
        link = getattr(self.lapm, "_v42", None)
        if link is None or getattr(link, "peer_unanswering", False) is not True:
            return False
        return link.stats.get("t401_expiries", 0) - self._lapm_expiries_at_step >= self.UNANSWERED_T401_EXPIRIES

    def initiate_renegotiation(self, reason: str) -> bool:
        """Analogue-initiated rate renegotiation one upstream step down (9.6.2.1).

        S for 128T and S-bar for 16T, then CP offering only rates below the current upstream, repeated until the
        digital modem's Rd / R-bar-d; from there it is the same MP exchange as a renegotiation we answer.
        """
        if self.state != self.DATA or self.renegotiating or self._initiating:
            return False
        current = None if self.upstream_profile is None else int(self.upstream_profile.rate)
        if current is None or current <= 4800:
            return False
        cap = current - 2400
        mask = int(self.cp_profile["analog_rate_mask"]) & ((1 << ((cap - 4800) // 2400 + 1)) - 1)
        if not mask:
            return False
        cp = {**self._cp_fields, "analog_rate_mask": mask}
        cp_bits = build_cp_frame(**cp)
        cp_profile = parse_cp(cp_bits)
        if cp_profile is None:
            return False
        self._cp_fields, self.cp_bits, self.cp_profile = cp, cp_bits, cp_profile
        self.cp_prime_bits = build_cp_frame(**{**cp, "ack": 1})
        self.local_upstream_cap = cap if self.local_upstream_cap is None else min(cap, self.local_upstream_cap)
        self._initiating = True
        self._initiate_frames = 0
        self.constellation = self.renegotiation_constellation
        self._encoder = V90AnaloguePhase4Encoder(self.constellation)
        self.reneg_tx_symbols = list(v34_tx.s_signal(128)) + list(v34_tx.s_signal(16, bar=True))
        self.events.append(("v90-rate-renegotiation-initiated", {
            "reason": reason, "upstream_rate": current, "cap": cap, "analog_rate_mask": mask,
            "frame": self._data_frames}))
        return True

    def repeat_initiating_cp(self) -> list[tuple[int, int]]:
        """CP while an initiated renegotiation waits for the digital modem's Rd (9.6.2.1.3)."""
        if not self._initiating:
            raise RuntimeError("no analogue-initiated renegotiation is waiting for Rd")
        return self._encoder.encode_bits(self.cp_bits)

    def repeat_cpt(self) -> list[tuple[int, int]]:
        """What goes out while we wait for the answerer's MP: CPt up to R-bar-i, then SCR and CP."""
        if self._started and self.state == self.WAIT_MP and (self.renegotiating or not self._awaiting_trn2d):
            # 9.4.2.2, 9.4.2.3: R-bar-i means that CPt has arrived. CP doesn't wait for MP: a Cisco MICA asks for a
            # retrain when none has come 1.2 s into TRN2d. But our own answerers up to 1.2.0 give up on a CP that
            # comes before their first MP, 0.26 s into it, so SCR goes first. A renegotiation (9.6.2.1.3) has CP only.
            if not self.renegotiating and self._scr_symbols < SCR_BEFORE_CP * self.baud:
                self._scr_symbols += 32
                return self._encoder.encode_bits([1] * (32 * (4 if self.constellation == 16 else 2)))
            return self._encoder.encode_bits(self.cp_bits)
        if not self._started or self.state != self.WAIT_MP:
            raise RuntimeError("caller CPt can repeat only while waiting for MP")
        return self._encoder.encode_bits(self.cpt_bits)

    def repeat_cp(self) -> list[tuple[int, int]]:
        """Continue CP while waiting for the answerer's acknowledged MP′."""
        if not self._started or self.state != self.WAIT_MP_PRIME:
            raise RuntimeError("caller CP can repeat only while waiting for MP-prime")
        return self._encoder.encode_bits(self.cp_bits)

    def repeat_cp_prime(self) -> list[tuple[int, int]]:
        """Continue CP′ while waiting for the answerer's Ed response."""
        if not self._started or self.state != self.WAIT_ED:
            raise RuntimeError("caller CP-prime can repeat only while waiting for Ed")
        return self._encoder.encode_bits(self.cp_prime_bits)

    def feed_downstream(self, codewords: bytes | bytearray) -> list[tuple[int, int]]:
        """Consume exact G.711 octets and return any CP/CP′ response symbols."""
        if not self._started:
            raise RuntimeError("caller Phase 4 controller has not started")
        if self.state in (self.FAILED,):
            return []
        new_codewords = bytes(codewords)
        self._advance_upstream_preparation(len(new_codewords))
        if self._erasure_discard:
            # The tail of the last mapper frame an erasure touched (see conceal_downstream).
            drop = min(self._erasure_discard, len(new_codewords))
            new_codewords = new_codewords[drop:]
            self._erasure_discard -= drop
        if self._awaiting_trn2d:
            self._ri_pending.extend(new_codewords)
            if self._ri_pattern is None:
                acquired = self._find_ri_pattern(self._ri_pending)
                if acquired is None:
                    # Keep enough history to match a 24-symbol R-i window
                    # that straddles the next RTP packet. R-i is periodic
                    # every six codewords, so acquisition is independent of
                    # the caller's packet boundary and its entry phase.
                    if len(self._ri_pending) > 23:
                        del self._ri_pending[:-23]
                    return []
                offset, phase, pattern = acquired
                self._ri_pattern = pattern
                self._ri_alignment_phase = phase
                # The repeated 24-codeword signature is phase-independent,
                # but the following six-codeword mapper frames are not. Drop
                # through the first R-i frame boundary after acquisition.
                self._ri_alignment_end = offset + 24 + ((-phase) % 6)
            if (self._ri_alignment_end is not None
                    and len(self._ri_pending) < self._ri_alignment_end):
                return []
            if self._ri_alignment_end is not None:
                del self._ri_pending[:self._ri_alignment_end]
                self._ri_alignment_end = None
            # R-i can remain in flight after CPt, and 160-symbol RTP packets
            # split six-symbol mapper frames. Do not consume matching R-i
            # frames one at a time: the last old symbols can combine with the
            # first R-bar-i symbols to form a false R-i frame. Keep a bounded
            # rolling history and detect the R-bar-i transition against the
            # phase boundary acquired from the initial R-i.
            restarted = self._find_rbar_transition(
                self._ri_pending, self._ri_pattern)
            if restarted is None:
                # Preserve 23 symbols of overlap and the six-symbol phase.
                # The initial RI alignment above makes the pending buffer's
                # origin a mapper-frame boundary; dropping whole frames keeps
                # it so and bounds the live receive-path work.
                if len(self._ri_pending) > 53:
                    discard = ((len(self._ri_pending) - 53) // 6) * 6
                    del self._ri_pending[:discard]
                return []
            offset, _phase = restarted
            # The detected sequence is the full 24T R-bar-i burst, so TRN2d
            # starts immediately after it. Keep that reset boundary even when
            # it falls between the six-symbol boundaries used by RTP packets.
            align_end = offset + 24
            if len(self._ri_pending) < align_end:
                return []
            del self._ri_pending[:align_end]
            self._trn2d_start = bytes(self._ri_pending[:24])
            self._downstream_pending.extend(self._ri_pending)
            self._ri_pending.clear()
            self._awaiting_trn2d = False
            self.events.append(("ri-complete", self._ri_pattern))
            new_codewords = b""
        self._downstream_pending.extend(new_codewords)
        output: list[tuple[int, int]] = []
        if self.state == self.DATA:
            try:
                self._frames_of_data()
            except (ValueError, RuntimeError, BufferError) as exc:
                return self._fail(f"{type(exc).__name__}: {exc}", output)
        while len(self._downstream_pending) >= 6:
            frame = bytes(self._downstream_pending[:6])
            del self._downstream_pending[:6]
            if self.state in (self.DATA, self.WAIT_MP, self.WAIT_MP_PRIME) and self._follow_frame_slip(frame):
                continue
            try:
                if self.state == self.WAIT_ED and self._mp_phase is not None:
                    self._mp_phase += 1                         # the frames since MP-prime began, with this one
                if self.state == self.WAIT_ED and self._ed_probe is not None:
                    if self._probe_b1d_after_erasure(frame, output):
                        continue
                if self.state == self.WAIT_ED:
                    self._ed_wait_frames += 1
                    if self._ed_wait_frames > self._ed_wait_limit_frames:
                        return self._fail(
                            "timed out waiting for V.90 ED after MP-prime",
                            output)
                    candidate = None
                    candidate_bits: list[int] = []
                    ed = self._ed_in_run(None if self._mp_phase is None else self._mp_phase - 1)
                    if ed:
                        # CPt can also map the first B1d frame to all zeroes.
                        # Probe with a fresh CP decoder before asking CPt to
                        # decode a possible B1d frame using the wrong mapper.
                        candidate = V90DigitalPhase4Receiver(
                            self.cp_profile, self.law)
                        try:
                            candidate_bits = candidate.decode_codewords(frame)
                        except ValueError:
                            # decode_codewords buffers octets before validating
                            # them. A rejected speculative CP frame therefore
                            # leaves this receiver dirty; never carry it across
                            # the CPt decision or retry the same frame on it.
                            candidate = None
                        if (candidate_bits
                                and all(bit == 1 for bit in candidate_bits)):
                            self._accept_ed_and_b1d_frame(
                                candidate, candidate_bits, output)
                            continue

                    # Keep CPt active while zero frames continue. Once CPt
                    # leaves the Ed run, the current frame is the CP decoder's
                    # boundary/history frame. It may straddle the transition;
                    # preserve its CP state, but count only following complete
                    # all-ones frames as B1d.
                    try:
                        bits = self._receiver.decode_codewords(frame)
                    except ValueError as exc:
                        if ed:
                            if candidate is None:
                                candidate = V90DigitalPhase4Receiver(
                                    self.cp_profile, self.law)
                            if not candidate_bits:
                                try:
                                    candidate_bits = candidate.decode_codewords(frame)
                                except ValueError as cp_exc:
                                    return self._fail(
                                        "V.90 CP transition frame is invalid: "
                                        f"{cp_exc}", output)
                            if candidate_bits and all(
                                    bit == 1 for bit in candidate_bits):
                                self._accept_ed_and_b1d_frame(
                                    candidate, candidate_bits, output)
                            else:
                                self._latch_ed(candidate, output)
                                self.events.append(("b1d-transition-frame", {
                                    "frame_bits": len(candidate_bits),
                                    "ones": sum(candidate_bits),
                                    "reason": "CPt rejected boundary frame",
                                }))
                            continue
                        if self._zeros_were_not_ed(frame, output):
                            continue
                        raise
                    if not any(bits):
                        self._ed_zero_run += 1
                        continue
                    if not ed:
                        # Nonzero mapper frames can occur while MP′/CP′ is
                        # still in flight. Ed must be a consecutive run.
                        self._zeros_were_not_ed(frame, output)
                        continue
                    if candidate is None:
                        # This frame was valid under CPt but not CP. It marks
                        # the transition, but cannot seed CP mapper/GPC state.
                        # Latch a clean CP receiver and start it on the next
                        # complete frame instead of retrying this rejected one.
                        candidate = V90DigitalPhase4Receiver(
                            self.cp_profile, self.law)
                        self._latch_ed(candidate, output)
                        self.events.append(("b1d-transition-frame", {
                            "frame_bits": len(bits),
                            "ones": sum(bits),
                            "reason": "CPt boundary frame is invalid under CP",
                        }))
                        continue
                    if (candidate_bits
                            and all(bit == 1 for bit in candidate_bits)):
                        self._accept_ed_and_b1d_frame(
                            candidate, candidate_bits, output)
                        continue
                    self._latch_ed(candidate, output)
                    self.events.append(("b1d-transition-frame", {
                        "frame_bits": len(candidate_bits),
                        "ones": sum(candidate_bits),
                        "reason": "first CPt nonzero frame",
                    }))
                    continue

                if self.state == self.DATA and self.renegotiating:
                    self.renegotiating = False
                    self.events.append(("v90-rate-renegotiation-complete", {
                        "renegotiation": self.renegotiations,
                        "upstream_rate": None if self.upstream_profile is None else self.upstream_profile.rate}))
                    restart = getattr(self.lapm, "v42_restart_establishment", None)
                    if restart is not None and restart():
                        # Still establishing V.42: the new rate deserves a full N400 of its own.
                        link = getattr(self.lapm, "_v42", None)
                        self._lapm_expiries_at_step = 0 if link is None else link.stats.get("t401_expiries", 0)
                        self.events.append(("lapm-establishment-restarted", {"renegotiation": self.renegotiations}))
                if self.state == self.DATA and self._r_signal(frame, output):
                    continue
                if self.state == self.DATA and self.data_fault_hold_frames:
                    self._data_frames += 1
                    try:
                        bits = self._receiver.decode_codewords(frame)
                        faulty = 0
                    except ValueError as exc:
                        faulty = 1
                        self._frame_slip.fault()
                        if self._note_data_frame_fault(1):
                            return self._fail(
                                "V.90 downstream DATA faults sustained above "
                                f"{SUSTAINED_FAULT_FRACTION:.0%} of the last "
                                f"{SUSTAINED_FAULT_WINDOWS * self.data_fault_hold_frames} frames: {exc}", output)
                        # The rejected frame stays in the receiver's pending
                        # buffer; drop it so the next frame decodes on its own.
                        self._receiver._pending.clear()
                        if not self._data_fault_run:
                            self.events.append(("data-fault-start", {
                                "frame": self._data_frames,
                                "codewords": frame.hex(),
                                "error": str(exc),
                            }))
                        self._data_fault_run += 1
                        if self._data_fault_run > self.data_fault_hold_frames:
                            return self._fail(
                                "V.90 downstream DATA invalid for "
                                f"{self._data_fault_run} frames: {exc}", output)
                        continue
                    self._frame_slip.bits(bits)
                    self._note_data_frame_fault(0)
                    if self._data_fault_run:
                        self.events.append(("data-fault-end", {
                            "frame": self._data_frames,
                            "frames": self._data_fault_run,
                        }))
                        self._data_fault_run = 0
                elif self.state in (self.WAIT_MP, self.WAIT_MP_PRIME):
                    # MP repeats with a CRC, so an illegal frame here (spliced silence: 2026-11-22, inside a
                    # Patton's renegotiation) is dropped like an erasure, bounded by the data-fault hold.
                    try:
                        bits = self._receiver.decode_codewords(frame)
                        self._mp_fault_run = 0
                    except ValueError as exc:
                        self._frame_slip.fault()
                        self._receiver._pending.clear()
                        self._scanner = V90MpScanner()
                        self._mp_fault_run = getattr(self, "_mp_fault_run", 0) + 1
                        if self._mp_fault_run == 1:
                            self.events.append(("mp-wait-fault", {"codewords": frame.hex(), "error": str(exc)}))
                        if self._mp_fault_run > max(1, self.data_fault_hold_frames):
                            return self._fail(f"V.90 MP wait invalid for {self._mp_fault_run} frames: {exc}",
                                              output)
                        continue
                else:
                    bits = (self._decode_b1d_frame(frame)
                            if self.state == self.WAIT_B1D
                            else self._receiver.decode_codewords(frame))
                if self.state in (self.WAIT_MP, self.WAIT_MP_PRIME):
                    for message in self._scanner.feed(bits):
                        response = self._accept_mp(message)
                        if response:
                            output.extend(response)
                        if self.state == self.FAILED:
                            return output
                elif self.state == self.WAIT_B1D:
                    if self._b1d_resync_frames:
                        self._b1d_resync_frames -= 1
                        ones = all(bit == 1 for bit in bits)
                        if not ones:
                            # Refilling the descrambler after an erasure.
                            self._b1d_frames_seen += 1
                            self.events.append(("b1d-resync-frame", {"frame": self._b1d_frames_seen}))
                            if self._b1d_frames_seen == 48:
                                self.state = self.DATA
                                self.events.append(("b1d-qualified", {
                                    "frames": 48, "frame_bits": len(bits)}))
                            continue
                    if any(bit != 1 for bit in bits):
                        if (self._b1d_slack_frames
                                and self._b1d_frames_seen >= 48 - self._b1d_slack_frames):
                            # An erasure in Ed hid some of B1d: this is the first data frame.
                            self.state = self.DATA
                            self.events.append(("b1d-qualified", {
                                "frames": self._b1d_frames_seen, "frame_bits": len(bits),
                                "ended_on_content": True}))
                            self._data_frames += 1
                            if self.capture_data_bits:
                                self._data_bits.extend(bits)
                            if self.lapm is not None:
                                self.lapm.feed_line_bits(bits)
                            continue
                        return self._fail(
                            "V.90 B1d frame was not all ones", output,
                            failure_code="b1d_not_all_ones")
                    self._b1d_frames_seen += 1
                    if self._b1d_frames_seen == 48:
                        self.state = self.DATA
                        self.events.append(("b1d-qualified", {
                            "frames": self._b1d_frames_seen,
                            "frame_bits": len(bits),
                        }))
                elif self.state == self.DATA:
                    if self.capture_data_bits:
                        self._data_bits.extend(bits)
                    if self.lapm is not None:
                        self.lapm.feed_line_bits(bits)
                    if self._initiating:
                        # 9.6.2: no answer within 5 s plus two round trips means a retrain (the engine's job).
                        self._initiate_frames += 1
                        limit = math.ceil((5 * 8000 + 2 * max(0, int(self.round_trip_samples))) / 6)
                        if self._initiate_frames > limit:
                            return self._fail(
                                f"V.90 rate renegotiation we initiated got no Rd within {limit} frames (9.6.2)",
                                output, failure_code="renegotiation_unanswered")
                    elif self._peer_not_hearing_us():
                        self._lapm_expiries_at_step = self.lapm._v42.stats.get("t401_expiries", 0)
                        self.initiate_renegotiation(
                            "the peer idles in V.42 flags but has answered none of our frames")
            except (ValueError, RuntimeError, BufferError) as exc:
                return self._fail(f"{type(exc).__name__}: {exc}", output)
        return output

    def _frames_of_data(self) -> None:
        """The whole frames that wait, in one step, where there is nothing in them but data: nearly every packet of a
        call. It does what the loop in ``feed_downstream`` does one by one, and leaves to that a packet in which there
        may be a signal, a fault or a moved boundary."""
        pending, slip, receiver, lapm = self._downstream_pending, self._frame_slip, self._receiver, self.lapm
        whole, window = bytes(pending[:len(pending) // 6 * 6]), SUSTAINED_FAULT_WINDOWS * self.data_fault_hold_frames
        if (not whole or self.renegotiating or self._initiating or self._rd_armed or self._r_pattern is not None
                or self._data_fault_run or not window or self._fault_window_sum > SUSTAINED_FAULT_FRACTION * window
                or self.capture_data_bits or slip is None or self._frame_slip_for is not True
                or slip.waiting is not None or lapm is None or lapm.v42_mode != "lapm"
                or type(receiver) is not V90DigitalPhase4Receiver or any(peak in whole for peak in receiver.peaks())):
            return
        decoded = receiver.look_ahead(whole)
        if decoded is None or not slip.clean(decoded[0]):
            return
        del pending[:len(whole)]
        bits = receiver.take(decoded)
        slip.feed(whole)
        count, faults = len(whole) // 6, self._fault_window
        self._data_frames += count
        if self._fault_window_sum:
            for _ in range(count):
                self._note_data_frame_fault(0)
        elif len(faults) < window:                          # a full one holds nothing but these
            faults.extend([0] * min(window - len(faults), count))
        size = len(bits) // count
        lapm.feed_line_groups(bits, range(size, len(bits) + 1, size))
        if self._peer_not_hearing_us():
            self._lapm_expiries_at_step = self.lapm._v42.stats.get("t401_expiries", 0)
            self.initiate_renegotiation("the peer idles in V.42 flags but has answered none of our frames")

    def _ed_in_run(self, end: int | None) -> bool:
        """True if the zero frames just read hold Ed. ``end``: whole frames since MP-prime began, or None if unknown.

        Ed is two frames of zeros where the next MP-prime would begin. MP type 1 with no precoding holds 97 zero
        bits, which are several zero frames of its own (a Cisco MICA's), so a run counts only with both frames there.
        """
        if self._ed_zero_run < 2 or end is None:
            return self._ed_zero_run >= 2
        return self._after_ed(end) <= end

    def _after_ed(self, end: int) -> int:
        """Where B1d begins, if Ed is the first one that fits into the zero run up to ``end``."""
        return -(-(end - self._ed_zero_run) // self._mp_period) * self._mp_period + 2

    def _zeros_were_not_ed(self, frame: bytes, output) -> bool:
        """The zero run ended within an MP-prime, by our count. Should that count ever be wrong, B1d itself still
        tells us: look for it from here on. False if there was no such run."""
        run, self._ed_zero_run = self._ed_zero_run, 0
        if run >= 2 and self._ed_probe is None:
            self._start_ed_probe()
            self._maybe_b1d_frames = 0
            self._feed_ed_probe(frame, output)
        return run >= 2

    def _start_ed_probe(self) -> None:
        self._ed_probe = V90DigitalPhase4Receiver(self.cp_profile, self.law)
        self._ed_probe_bits = self._ed_probe_ones = 0

    def _probe_b1d_after_erasure(self, frame: bytes, output) -> bool:
        """After an erasure in Ed: latch Ed late if this frame completes two B1d frames.

        Returns True when the frame is consumed here (latched, or rejected under
        CPt while the probe runs, which would otherwise end the call); False to
        let the ordinary CPt Ed logic see it.
        """
        if self._feed_ed_probe(frame, output):
            return True
        try:
            copy.deepcopy(self._receiver).decode_codewords(frame)
        except ValueError:
            self._ed_wait_frames += 1
            if self._ed_wait_frames > self._ed_wait_limit_frames:
                self._fail("timed out waiting for V.90 ED after MP-prime", output)
            return True                                 # the CPt mapper can't read B1d: the probe decides
        return False

    def _feed_ed_probe(self, frame: bytes, output) -> bool:
        """Read one frame as B1d; True if it is the second in a row, which latches Ed late."""
        self._maybe_b1d_frames += 1
        try:
            bits = self._ed_probe.decode_codewords(frame)
        except ValueError:
            self._start_ed_probe()
            self._maybe_b1d_frames = 0
            bits = None
        if bits is not None:
            settled = bits[max(0, 24 - self._ed_probe_bits):]
            self._ed_probe_bits += len(bits)
            if settled and all(bit == 1 for bit in settled):
                self._ed_probe_ones += 1
            else:
                self._ed_probe_ones = 0
                if settled:
                    # Not B1d, unless it is where B1d begins: the descrambler still holds what came before.
                    self._maybe_b1d_frames = -(-23 // len(bits))
            if self._ed_probe_ones >= 2:
                receiver, self._ed_probe = self._ed_probe, None
                self._latch_ed(receiver, output)
                self._b1d_slack_frames = self._maybe_b1d_frames - 2
                self._b1d_frames_seen = 2
                self._b1d_resync_frames = 0
                self.events.append(("ed-latched-after-erasure", {"slack_frames": self._b1d_slack_frames}))
                return True
        return False

    def _decode_b1d_frame(self, frame: bytes) -> list[int]:
        """Decode a known B1d frame, resolving only PCMU's zero-sign alias.

        PCMU codewords 0xff and 0x7f both decode to linear zero. If a zero
        Ucode crosses a PCM/analog boundary, its sign is not observable. The
        known all-ones B1d sequence can resolve that one erased sign bit; all
        other symbols and all other decoded bits remain exact requirements.
        """
        receiver = self._receiver
        if not hasattr(receiver, "_codeword_to_point"):
            return receiver.decode_codewords(frame)
        baseline = copy.deepcopy(receiver)
        try:
            decoded = baseline.decode_codewords(frame)
        except ValueError:
            decoded = []
        frame_bits = round(float(self.cp_profile["rate"]) * 6 / 8000)
        expected = [1] * frame_bits
        if decoded == expected:
            self._receiver = baseline
            return decoded

        zero_positions = []
        if self.law == "pcmu":
            zero_position = receiver._codeword_to_point
            for index, codeword in enumerate(frame):
                mapped = zero_position.get(codeword)
                if mapped is not None and mapped[0] == 0:
                    zero_positions.append(index)
        candidates = []
        for mask in range(1, 1 << len(zero_positions)):
            alternate = bytearray(frame)
            for bit, index in enumerate(zero_positions):
                if mask & (1 << bit):
                    alternate[index] ^= 0x80
            trial = copy.deepcopy(receiver)
            try:
                candidate = trial.decode_codewords(alternate)
            except ValueError:
                continue
            if candidate == expected:
                candidates.append(trial)
                if len(candidates) > 1:
                    break
        if len(candidates) == 1:
            self._receiver = candidates[0]
            self.events.append(("b1d-zero-sign-resolved", {
                "positions": zero_positions,
            }))
            return expected

        # Preserve the ordinary decoder's exact result/error behavior when
        # the erased-sign hypothesis does not uniquely recover B1d.
        return receiver.decode_codewords(frame)

    def _follow_frame_slip(self, frame: bytes) -> bool:
        """Keep the six-codeword boundary when the network changes its delay (pcm_slip). True: the boundary moved,
        and ``frame``, which was cut across two frames, is dropped."""
        data = self.state == self.DATA
        if self._frame_slip is None or self._frame_slip_for is not data:
            profile = self.cp_profile if data else self.cpt_profile
            self._frame_slip_for = data
            self._frame_slip = FrameSlip(lambda: V90DigitalPhase4Receiver(profile, self.law))
        slip = self._frame_slip
        mode = getattr(self.lapm, "v42_mode", None) if data else None
        slip.hdlc, slip.idle = mode == "lapm", mode == "detect"
        slip.feed(frame)
        move = slip.look()
        if move is None:
            return False
        here = min(move, len(self._downstream_pending))
        del self._downstream_pending[:here]
        self._erasure_discard = move - here
        self._receiver.discard_frame()
        self._mp_phase = None
        if not data:
            self._scanner = V90MpScanner()
        self._mp_fault_run = self._data_fault_run = 0
        self._fault_window.clear()
        self._fault_window_sum = 0
        self.events.append(("downstream-delay-step", {"codewords_mod_6": move, "state": self.state}))
        return True

    def _note_data_frame_fault(self, faulty: int) -> bool:
        """Record one DATA frame; True once faults exceed the allowed share of a full measuring span."""
        window = SUSTAINED_FAULT_WINDOWS * self.data_fault_hold_frames
        self._fault_window.append(faulty)
        self._fault_window_sum += faulty
        if len(self._fault_window) > window:
            self._fault_window_sum -= self._fault_window.popleft()
        return (len(self._fault_window) >= window
                and self._fault_window_sum > SUSTAINED_FAULT_FRACTION * window)

    def conceal_downstream(self, count: int) -> bool:
        """Treat ``count`` missing downstream codewords as an erasure, if this state can.

        Only while MP or MP-prime is awaited: both repeat until acknowledged and
        carry a CRC, so dropping the mapper frames a gap touches loses at most one
        copy. The six-codeword frame alignment is kept by discarding the rest of the
        last touched frame from the next received octets, and the MP scanner restarts
        so bits on either side of the gap never join into one message. Every other
        state keeps the fail-closed rule; returns False there.
        """
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("erasure length must be a nonnegative integer")
        if not self._started or self.state not in (
                self.WAIT_MP, self.WAIT_MP_PRIME, self.WAIT_ED, self.WAIT_B1D, self.DATA):
            return False
        if count == 0:
            return True
        self._advance_upstream_preparation(count)
        if self._awaiting_trn2d:
            # R-i repeats until R-bar-i. Before acquisition, search afresh; after
            # it, keep the acquired pattern and restore the six-codeword phase of
            # the pending buffer by discarding up to the next frame boundary. A
            # gap that hides R-bar-i itself leaves Phase 4 to its own timeout.
            if self._ri_pattern is None or self._ri_alignment_end is not None:
                self._ri_pending.clear()
                self._ri_pattern = None
                self._ri_alignment_end = None
                self._erasure_discard = 0
            else:
                touched = (len(self._ri_pending) - self._erasure_discard) % 6 + count
                self._ri_pending.clear()
                self._erasure_discard = (-touched) % 6
            self.concealed_codewords += count
            self.events.append(("downstream-erasure", {"codewords": count, "state": "ri"}))
            return True
        # Position inside the current mapper frame: what is pending, or (after an
        # earlier erasure, with nothing pending) the frame's length minus the tail
        # still to discard. Adding the discard instead misaligned a second
        # consecutive erasure (found by review, 2026-11-21).
        offset = (len(self._downstream_pending) - self._erasure_discard) % 6
        touched = offset + count
        frames = -(-touched // 6)
        # The frame an earlier erasure ended in was counted then.
        lost = touched_frames = frames - (1 if self._erasure_discard else 0)
        self._downstream_pending.clear()
        self._erasure_discard = frames * 6 - touched
        self._scanner = V90MpScanner()
        if self._receiver is not None and hasattr(self._receiver, "discard_frame"):
            self._receiver.discard_frame()
        frame_bits = max(1, round(float(self.cp_profile["rate"]) * 6 / 8000))
        resync = -(-24 // frame_bits) + 1           # GPC span + the frame's sign memory
        if self.state == self.WAIT_ED:
            # Once both frames of Ed are in, the erased ones belong to B1d. A
            # shorter run, or zeros within an MP-prime, ends here: its next
            # frames may be anything. B1d may end early by the erased frames.
            # Ed is only two frames, so a 20 ms gap usually hides all of it. Run
            # a fresh CP decoder beside CPt; two consecutive all-ones frames past
            # its descrambler span are B1d (see _probe_b1d_after_erasure).
            in_ed = self._mp_phase is not None and self._ed_in_run(self._mp_phase)
            # Only an Ed that was read tells where B1d began, give or take a frame. Anywhere else the leeway stays the
            # larger one: too much lets a damaged frame of B1d pass for data, too little ends a good call.
            b1d = self._after_ed(self._mp_phase) - 1 if in_ed else 0
            self._ed_zero_run = self._ed_zero_run + lost if in_ed else 0
            self._ed_run_lost = self._ed_run_lost + lost if in_ed else 0
            self._ed_wait_frames += lost
            if self._mp_phase is not None:
                self._mp_phase += lost
            self._maybe_b1d_frames = self._mp_phase - b1d if in_ed else self._maybe_b1d_frames + lost
            self._b1d_resync_frames = max(self._b1d_resync_frames, resync)
            self._start_ed_probe()
        elif self.state == self.WAIT_B1D:
            # B1d's 48 frames are counted, so the erased ones still count; a gap
            # past its end leaves the next frame as data, with the descrambler
            # refilling (LAPM's FCS rejects those few bits).
            in_b1d = min(lost, 48 - self._b1d_frames_seen)
            self._b1d_frames_seen += in_b1d
            lost -= in_b1d                                      # the rest is data
            self._b1d_resync_frames = max(self._b1d_resync_frames, resync)
            if self._b1d_frames_seen >= 48:
                self._b1d_frames_seen = 48
                self.state = self.DATA
                self.events.append(("b1d-qualified", {"frames": 48, "ended_in_erasure": True}))
        if self.state == self.DATA:
            # Data: the frames are simply lost. The GPC descrambler refills within 23 bits and
            # LAPM rejects and retransmits what the gap touched (2026-11-22: four short gaps
            # ended a clean 56k LAPM link to a Patton 3120 after 36 s).
            self._data_frames += lost
            self.data_erased_frames = getattr(self, "data_erased_frames", 0) + lost
        self.concealed_codewords += count
        self.events.append(("downstream-erasure", {"codewords": count, "frames": touched_frames,
                                                   "state": self.state}))
        return True

    def feed_downstream_qam(self, codewords: bytes | bytearray) -> list[complex]:
        """Consume downstream codewords and return response QAM points."""
        return qam_symbols(self.feed_downstream(codewords), self.constellation)

    def _accept_mp(self, message: dict) -> list[tuple[int, int]]:
        if self.state == self.WAIT_MP and message.get("ack") == 1 and not self._awaiting_trn2d:
            # Our CP was there before we had read an MP, so this is the first we get, already acknowledged.
            first = self._accept_mp({**message, "ack": 0})
            return first if self.state == self.FAILED else first + self._accept_mp(message)
        if self.state == self.WAIT_MP:
            if message.get("ack") != 0:
                raise ValueError("expected unacknowledged V.90 MP")
            if message.get("max_a2d_drn") == 0:
                # 9.7: drn = 0 in MP is the digital modem clearing the call down (a Patton 3120 did, 2026-11-22,
                # after a second renegotiation). End Phase 4 cleanly so the DCE reports NO CARRIER.
                self.events.append(("v90-cleardown-requested", {"renegotiating": self.renegotiating}))
                return self._fail("V.90 digital modem requested cleardown (MP drn = 0, 9.7)", [],
                                  failure_code="peer_cleardown")
            # Validate that the caller's selected CP can receive the requested
            # upstream profile before committing the CP response.
            policy_mp = {**message, "mp_type": message.get("type")}
            if self.renegotiating and isinstance(message.get("max_a2d_rate"), (int, float)):
                self.peer_requested_upstream = int(message["max_a2d_rate"])
            self.upstream_profile = select_analog_upstream_profile(
                self.cp_profile, policy_mp, baud=self.baud, carrier=self.carrier)
            # The mapper's power estimate is about 100 ms of work. Advance it
            # with the downstream feed while CP plays out instead of stalling
            # the media thread here; it is complete by MP′ at the latest.
            self._upstream_power_job = upstream_power_estimate_job(
                self.upstream_profile)
            if self.renegotiating and self.lapm is not None:
                # V.42 outlives a rate renegotiation: keep the link, retime it for the new upstream rate.
                self.lapm.resume(int(self.upstream_profile.rate))
                self.upstream_transmitter = None
            elif self.carried_lapm is not None:
                # A retrain from data: V.42 survives it (9.5); retime the link for the new upstream rate.
                self.lapm, self.carried_lapm = self.carried_lapm, None
                self.lapm.resume(int(self.upstream_profile.rate))
                self.events.append(("lapm-carried-across-retrain", {"rate": int(self.upstream_profile.rate)}))
            else:
                self.lapm = V90LapmLink(
                    rate=self.upstream_profile.rate, calling_party=True,
                    detect=self.lapm_detect,
                    rtt_seconds=self.round_trip_samples / 8000 if self.round_trip_measured else None,
                    receive_rate=self.cp_profile.get("rate"))
            self._mp = dict(message)
            symbols = self._encoder.encode_bits(self.cp_bits)
            self.state = self.WAIT_MP_PRIME
            self.events.append(("mp-accepted", dict(message)))
            self.events.append(("cp-sent", self.cp_profile))
            return symbols
        if self._mp is not None and self._mp_identity(message) == self._mp_identity(self._mp):
            if self.state == self.WAIT_MP_PRIME and message.get("ack") == 0:
                # MP repeats until the caller's CP reaches the answerer.
                return []
            if (self.state in (self.WAIT_ED, self.WAIT_B1D, self.DATA)
                    and message.get("ack") == 1):
                # MP-prime can repeat while CP-prime is in flight. The ED/B1d
                # transition must happen once; don't restart it on a duplicate.
                return []
        if message.get("ack") != 1 or self._mp is None:
            raise ValueError("expected acknowledged V.90 MP-prime")
        if self._mp_identity(message) != self._mp_identity(self._mp):
            raise ValueError("V.90 MP-prime differs from the accepted MP")
        # CP′ closes profile negotiation. Repeat it while waiting for the
        # answerer's Ed; E and upstream B1 follow only after Ed is qualified.
        self._finish_upstream_preparation()
        symbols = self._encoder.encode_bits(self.cp_prime_bits)
        self.state = self.WAIT_ED
        self._ed_zero_run = 0
        self._ed_wait_frames = 0
        # Where the next MP-prime would begin, for _ed_in_run.
        frame_bits = round(float(self.cpt_profile["rate"]) * 6 / 8000)
        start = message.get("start_bit")
        self._mp_phase = None
        if isinstance(start, int) and start % frame_bits == 0 and message.get("frame_bits"):
            self._mp_phase = (self._scanner.bits_seen - start) // frame_bits
            self._mp_period = -(-int(message["frame_bits"]) // frame_bits)
        self.events.append(("mp-prime-accepted", dict(message)))
        self.events.append(("cp-prime-sent", self.cp_profile))
        return symbols

    def _latch_ed(self, receiver, output: list[tuple[int, int]]) -> None:
        """Latch Ed and send E at the detected CPt-to-CP boundary."""
        self._receiver = receiver
        self.state = self.WAIT_B1D
        self._b1d_slack_frames = self._ed_run_lost
        self._ed_probe = None
        self.events.append(("ed-accepted", None))
        # Acknowledge Ed before the caller's upstream B1 starts.
        output.extend(self._encoder.encode_bits([1] * 20))
        self.events.append(("e-sent", 20))

    def _accept_ed_and_b1d_frame(self, receiver, bits: list[int],
                                 output: list[tuple[int, int]]) -> None:
        """Latch Ed and the first all-ones frame, preserving CP decoder state."""
        self._latch_ed(receiver, output)
        self._b1d_frames_seen += 1
        if self._b1d_frames_seen == 48:
            self.state = self.DATA
            self.events.append(("b1d-qualified", {
                "frames": self._b1d_frames_seen,
                "frame_bits": len(bits),
            }))

    def _find_ri_pattern(self, data: bytearray) -> tuple[int, int, bytes] | None:
        """Find a 24T repeated R-i window at any received codeword offset."""
        if len(data) < 24:
            return None
        for uinfo, reference in enumerate(_RI_CODEWORD_REFERENCES[self.law]):
            rotated = self._find_rotated_pattern(data, reference)
            if rotated is not None:
                offset, phase = rotated
                return offset, phase, reference
        return None

    @staticmethod
    def _find_rotated_pattern(data: bytearray,
                              reference: bytes) -> tuple[int, int] | None:
        """Find the earliest cyclic phase of a repeated 24-codeword signal.

        R-i and R-bar-i have the same six-codeword periodic signature with a
        three-codeword rotation. Searching phase 0 first can therefore match
        inside an R-bar-i burst, three codewords after its true start, and
        lose the transition's alignment. Earliest-offset selection preserves
        the actual burst boundary when both rotations occur in the buffer.
        """
        raw = bytes(data)
        best: tuple[int, int] | None = None
        for phase in range(6):
            pattern = reference[phase:] + reference[:phase]
            offset = raw.find(pattern)
            if offset >= 0 and (best is None or offset < best[0]):
                best = (offset, phase)
        return best

    @staticmethod
    def _find_rbar_transition(data: bytearray,
                              reference: bytes) -> tuple[int, int] | None:
        """Find R-bar-i at the phase opposite the acquired initial R-i.

        With constant UINFO, R-i and R-bar-i are the same six-codeword
        periodic magnitudes with a 3T sign phase difference. The phase-3
        pattern also occurs three symbols into every ordinary R-i repeat, so
        accept it only at an offset that is not the expected phase-3 position
        of the acquired R-i stream. This preserves the actual 24T transition
        start, including when RTP packetization leaves a partial old R-i tail.
        """
        raw = bytes(data)
        pattern = reference[3:] + reference[:3]
        offset = raw.find(pattern)
        while offset >= 0:
            if offset % 6 != 3:
                return offset, 3
            offset = raw.find(pattern, offset + 1)
        return None

    @staticmethod
    def _mp_identity(message: dict) -> dict:
        return {key: value for key, value in message.items()
                if key not in ("ack", "start_bit")}

    def _fail(self, reason: str, output: list[tuple[int, int]], *,
              failure_code: str | None = None) -> list[tuple[int, int]]:
        self.state = self.FAILED
        self._failure_reason = str(reason)
        self._failure_code = failure_code
        self.events.append(("phase4-failed", reason))
        return output

    # One simulated estimate frame (about 1.3 ms) per 32 received codewords
    # (4 ms of media) finishes the 80-frame estimate in about 0.32 s.
    _UPSTREAM_PREP_CODEWORDS_PER_FRAME = 32

    def _advance_upstream_preparation(self, codeword_count: int) -> None:
        if self._upstream_power_job is None:
            return
        self._upstream_prep_credit += int(codeword_count)
        frames, self._upstream_prep_credit = divmod(
            self._upstream_prep_credit, self._UPSTREAM_PREP_CODEWORDS_PER_FRAME)
        if frames and self._upstream_power_job.advance(frames):
            self._build_upstream_transmitter()

    def _finish_upstream_preparation(self) -> None:
        if self._upstream_power_job is None:
            return
        self._upstream_power_job.advance(
            2 * self._upstream_power_job.frames)
        self._build_upstream_transmitter()

    def _build_upstream_transmitter(self) -> None:
        self.upstream_transmitter = V90AnalogueUpstreamTransmitter(
            self.upstream_profile,
            power_estimate=self._upstream_power_job.result)
        self._upstream_power_job = None

    def take_data_bits(self) -> list[int]:
        bits, self._data_bits = self._data_bits, []
        return bits

    def encode_upstream_b1(self) -> list[complex]:
        """Start upstream B1 immediately after caller E, concurrently with B1d."""
        if self.state == self.FAILED:
            reason = self._failure_reason or "unknown Phase 4 failure"
            raise RuntimeError(
                f"V.90 upstream B1 unavailable after Phase 4 failure: {reason}")
        if (self.state not in (self.WAIT_ED, self.WAIT_B1D, self.DATA)
                or self.upstream_transmitter is None
                or not any(event[0] == "e-sent" for event in self.events)):
            raise RuntimeError("V.90 upstream B1 requires transmitted E")
        if self._upstream_b1_started:
            raise RuntimeError("V.90 analogue upstream B1 was already started")
        self._upstream_b1_started = True
        return self.upstream_transmitter.encode_b1()

    def encode_upstream_bits(self, bits: Iterable[int]) -> list[complex]:
        """Map caller/LAPM bits through the negotiated upstream V.34 profile."""
        if (self.state not in (self.WAIT_ED, self.WAIT_B1D, self.DATA)
                or self.upstream_transmitter is None
                or not self.upstream_transmitter.b1_sent):
            raise RuntimeError("V.90 upstream data requires transmitted B1")
        return self.upstream_transmitter.encode_bits(bits)

    def feed_bytes(self, data: bytes) -> None:
        """Queue caller DTE bytes for the negotiated V.42/LAPM link."""
        if self.lapm is None:
            raise RuntimeError("V.90 caller LAPM is unavailable before MP negotiation")
        self.lapm.feed_bytes(bytes(data))

    def take_received(self) -> bytes:
        """Drain caller DTE bytes received through downstream V.90 bits."""
        if self.lapm is None:
            return b""
        return self.lapm.take_received()

    def encode_next_upstream_frame(self) -> list[complex]:
        """Pull one full caller LAPM bit frame and map it into V.34 symbols."""
        if (self.state not in (self.WAIT_ED, self.WAIT_B1D, self.DATA)
                or self.lapm is None
                or self.upstream_transmitter is None
                or not self.upstream_transmitter.b1_sent):
            raise RuntimeError("V.90 upstream LAPM data requires transmitted B1")
        count = self.upstream_transmitter.bits_per_data_frame
        return self.upstream_transmitter.encode_bits(self.lapm.read_tx_bits(count))


class V90AnaloguePhase4MediaTx:
    """Render caller Phase 4 decisions on a continuous 8 kHz V.34 waveform.

    The wrapper owns only the analog transmit pulse-shaper clock. The enclosing
    caller/DCE still owns receive scheduling, RTP pacing, and LAPM. One
    ``StreamQam`` instance is retained across CPt, CP, CP′, B1 and data so
    carrier and pulse history are continuous while the controller waits for
    downstream G.711 input.
    """

    def __init__(self, controller: V90AnaloguePhase4Controller, *,
                 baud: float, carrier: float, rms: float,
                 preemphasis=None, span: int = 8, qam: v34_tx.StreamQam | None = None):
        if not isinstance(controller, V90AnaloguePhase4Controller):
            raise TypeError("Phase 4 media transmitter requires its caller controller")
        self.controller = controller
        # ``qam`` is the one that still has phase 3's last S and S-bar to send: CPt then follows them directly.
        self.qam = qam or v34_tx.StreamQam(baud, carrier, rms, span=span)
        self.qam.set_constellation(controller.constellation)
        if qam is None:
            self.qam.preemphasis = preemphasis
        self._started = False
        self.upstream_b1_symbols: list[complex] | None = None
        self._e_events_used = 0          # "e-sent" events already answered with upstream B1 (one per renegotiation)

    def start(self, *, decisions=None) -> list[tuple[int, int]]:
        if self._started:
            raise RuntimeError("caller Phase 4 media transmitter already started")
        if decisions is None:
            decisions = self.controller.start()
        elif not self.controller._started:
            raise RuntimeError(
                "precomputed Phase 4 decisions require a started controller")
        self.qam.push(qam_symbols(decisions, self.controller.constellation))
        self._started = True
        return decisions

    def feed_downstream(self, codewords: bytes | bytearray) -> list[tuple[int, int]]:
        if not self._started:
            raise RuntimeError("caller Phase 4 media transmitter has not started")
        renegotiations = self.controller.renegotiations
        decisions = self.controller.feed_downstream(codewords)
        if self.controller.reneg_tx_symbols:
            # Rate renegotiation (9.6.2.2): S and S-bar (4-point), then CP at the Phase 4 constellation, and a
            # fresh upstream B1 after this renegotiation's E.
            self.qam.set_constellation(4)
            self.qam.push(self.controller.reneg_tx_symbols)
            self.controller.reneg_tx_symbols = []
            self.qam.set_constellation(self.controller.constellation)
            self.upstream_b1_symbols = None
        elif self.controller.renegotiations != renegotiations:
            self.upstream_b1_symbols = None
        if decisions:
            self.qam.push(qam_symbols(decisions, self.controller.constellation))
        # The caller's E sequence and upstream B1 share one transmit clock.
        # Start B1 at E's boundary; downstream Ed/B1d arrives independently.
        e_events = sum(1 for event in self.controller.events if event[0] == "e-sent")
        if (self.upstream_b1_symbols is None
                and self.controller.state != self.controller.FAILED
                and e_events > self._e_events_used):
            self._e_events_used = e_events
            self.start_upstream_b1()
        return decisions

    def read_pcm(self, sample_count: int):
        if not self._started:
            raise RuntimeError("caller Phase 4 media transmitter has not started")
        # CPt repeats until R-bar-i; SCR and CP until MP′; CP′ repeats until Ed.
        # Keep the pulse shaper fed
        # far enough ahead for this read, including its lookahead span, while
        # preserving one continuous QAM timeline.
        buffered = len(self.qam.buf)
        chunks = max(0, (max(0, int(sample_count) - buffered)
                         + self.qam.samples_per_chunk - 1)
                     // self.qam.samples_per_chunk)
        required = chunks * self.qam.chunk + self.qam.span
        while (self.controller.state in (
                   self.controller.WAIT_MP,
                   self.controller.WAIT_MP_PRIME,
                   self.controller.WAIT_ED)
               and len(self.qam.queue) < required):
            decisions = (self.controller.repeat_cpt()
                         if self.controller.state == self.controller.WAIT_MP
                        else (self.controller.repeat_cp()
                              if self.controller.state == self.controller.WAIT_MP_PRIME
                              else self.controller.repeat_cp_prime()))
            self.qam.push(qam_symbols(decisions, self.controller.constellation))
        # Upstream data follows caller B1 and runs concurrently with the
        # answerer's downstream B1d. Start LAPM ODP during B1d so V.42 timers
        # advance on the media clock instead of expiring before negotiation.
        while (self.controller.state == self.controller.DATA and self.controller._initiating
               and len(self.qam.queue) < required):
            # 9.6.2.1: circuit 106 is off; CP follows S/S-bar until the digital modem answers with Rd.
            self.qam.push(qam_symbols(self.controller.repeat_initiating_cp(), self.controller.constellation))
        while (self.controller.state in (
                   self.controller.WAIT_ED,
                   self.controller.WAIT_B1D,
                   self.controller.DATA)
               and not self.controller._initiating
               and self.controller.lapm is not None
               and self.controller.upstream_transmitter is not None
               and self.controller.upstream_transmitter.b1_sent
               and len(self.qam.queue) < required):
            self.qam.push(self.controller.encode_next_upstream_frame())
        return self.qam.read(sample_count)

    def start_upstream_b1(self) -> list[complex]:
        """Queue the caller's B1 immediately after the queued CP′/E waveform."""
        if self.upstream_b1_symbols is not None:
            raise RuntimeError("caller upstream B1 was already queued")
        symbols = self.controller.encode_upstream_b1()
        # Rescale already queued CP′/E symbols without changing their level,
        # then render the following B1 with the normalized 4-point data mode.
        self.qam.set_constellation(4)  # upstream symbols are normalized to E{|a|²}=2
        self.qam.push(symbols)
        self.upstream_b1_symbols = list(symbols)
        return symbols

    def queue_upstream_bits(self, bits: Iterable[int]) -> list[complex]:
        """Queue complete caller/LAPM bit frames and return their QAM symbols."""
        symbols = self.controller.encode_upstream_bits(bits)
        self.qam.set_constellation(4)
        self.qam.push(symbols)
        return symbols

    def queue_next_upstream_frame(self) -> list[complex]:
        """Queue the next complete upstream LAPM/V.34 frame onto the media clock."""
        symbols = self.controller.encode_next_upstream_frame()
        self.qam.push(symbols)
        return symbols
