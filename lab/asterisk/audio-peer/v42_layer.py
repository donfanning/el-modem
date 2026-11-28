"""V.42 (LAPM) error control over any engine's raw line-bit stream.

The project-owned V.22 engine (`v22.py`) and engines that expose synchronous
bits one at a time, such as the V.32 caller, use this layer. The behaviors that were
learned against real peers are kept:

* detection (ODP out, ADP in) runs on the bits; user data is held until the outcome is known;
* a peer whose ADP characters come back to back (not 8-16 marks apart, like NIST's modem) is
  accepted by a lenient async decode of the same bits, then we go straight to LAPM;
* fallback to raw async data happens inside a gap of our ODP so the peer gets no stray byte;
* an established link that fails is "lost" (the call should drop), not silently raw.

The engine supplies (override in the subclass):
    _plain_tx_bit()            next framed bit when V.42 is not active (idle = 1)
    _plain_feed_bytes(data)    queue application bytes for async framing
    _plain_rx_bits(bits)       turn received line bits into application bytes (bytes)
and calls ``v42_tx_bit()`` once per transmitted bit and ``v42_rx_bits(bits)`` per received group.
"""

from __future__ import annotations

import threading
import math
import os
import time


class _Framer:
    """Incremental async framing (start 0, data bits LSB first, stop 1)."""

    def __init__(self, data_bits: int = 8) -> None:
        if data_bits not in (7, 8):
            raise ValueError("async framing supports 7 or 8 data bits")
        self.data_bits = data_bits
        self.frame_bits = data_bits + 2
        self.buf: list[int] = []
        self.total_bits = 0
        self.last_char_end: int | None = None

    def push(self, bits) -> bytes:
        return bytes(char for char, _gap in self.push_with_gaps(bits))

    def push_with_gaps(self, bits) -> list[tuple[int, int | None]]:
        b = self.buf
        first_bit = self.total_bits - len(b)
        b += bits
        self.total_bits += len(bits)
        out: list[tuple[int, int | None]] = []
        i = 0
        while i + self.frame_bits <= len(b):
            if b[i] == 0 and b[i + self.frame_bits - 1] == 1:
                start = first_bit + i
                gap = (None if self.last_char_end is None else
                       start - self.last_char_end)
                value = sum(b[i + 1 + j] << j for j in range(self.data_bits))
                out.append((value, gap))
                self.last_char_end = start + self.frame_bits
                i += self.frame_bits
            else:
                i += 1
        del b[:i]
        return out


class V42Layer:
    ADP_TRACE_LIMIT = 8192
    v42_mode = "off"                    # off | detect | lapm | failed | lost
    # Seconds added to the detection phase timer T400 (V.42 9.1.1, 750 ms by default, sized for a satellite hop). An engine whose
    # line has a longer round trip, or whose receive path runs behind real time, sets this so the ADP can still arrive inside the
    # window (dialup.world, 2026-10-07: ADP arrived 0.8-1.1 s after connect, the 0.73 s window had already closed on 2 of 4 calls).
    v42_detect_extra_seconds = 0.0
    # Outer bound on waiting for an ADP while the peer has sent nothing but marks: the longest round trip the
    # modems accept (they clamp measured round trips at 4 s). A safety limit, not an operating point.
    V42_SILENT_DETECT_BOUND_S = 4.0
    # The round trip the modulation measured, seconds, or None: seeds LAPM's adaptive T401 (V42_T401_ADAPTIVE).
    v42_rtt_hint_seconds = None
    # The call's measured state (call_measurements.CallMeasurements), shared by every engine of the call, or None.
    call_measurements = None

    def _v42_measured_rtt(self) -> float | None:
        """The round trip V.42 should plan for: this modulation's own measurement (recorded into the call's state),
        else what the call measured elsewhere (another modulation, an earlier LAPM link), else None."""
        own = getattr(self, "v42_rtt_hint_seconds", None)
        state = getattr(self, "call_measurements", None)
        if own and state is not None:
            state.note_rtt(own, type(self).__name__ + " training")
        if own:
            return own
        return state.rtt_upper() if state is not None else None

    def _v42_window_seconds(self) -> float:
        """How long establishment (or re-establishment) may take: N400 + 1 rounds of the link's current T401, which
        is itself derived from the measured round trip. A count of a measured unit, not a fixed deadline: a fixed
        10 s gave up before a Patton's own 17 s renegotiation (2600.network, 2026-11-22)."""
        from v42_lapm import N400
        link = getattr(self, "_v42", None)
        t401 = getattr(link, "_t401_effective_bits", None)
        rate = self._v42_params[0] if self._v42_params and self._v42_params[0] else None
        if callable(t401) and rate:
            return (N400 + 1) * t401() / rate
        return 10.0                                         # MNP (Annex A) keeps its own retry rule

    def _v42_recovery_window_seconds(self) -> float:
        fixed = self._v42_recovery_timeout_seconds
        return float(fixed) if fixed is not None else self._v42_window_seconds()

    def _v42_note_link_rtt(self) -> None:
        """Feed LAPM's own SRTT (I frame -> acknowledgement) into the call's state, with RTTVAR as its spread."""
        state = getattr(self, "call_measurements", None)
        link = getattr(self, "_v42", None)
        srtt = getattr(link, "_srtt", None)
        if state is None or srtt is None or not getattr(link, "stats", {}).get("srtt_ms"):
            return
        rate = getattr(link, "rate", None)
        if rate:
            state.note_rtt(srtt / rate, "lapm srtt", (getattr(link, "_rttvar", None) or srtt / 2) / rate)

    def _v42_setup(self) -> None:
        self._v42 = None
        self._v42_ever_established = False
        self._v42_lock = threading.RLock()
        self._v42_bits = 0
        self._v42_detect_deadline = 0
        self._v42_establish_deadline = 0
        self._v42_params = (0, 0, 0, None, None)
        self._v42_calling = False
        self._v42_direct = False
        self._v42_hold = bytearray()
        self._v42_adp_framer = _Framer()
        self._v42_adp_detector = None
        self._v42_adp_armed = False
        self._v42_adp_trace_enabled = os.environ.get("V42_CAPTURE_DETECTOR") == "1"
        self._v42_adp_trace_bytes = bytearray()
        self._v42_adp_trace_gaps: list[int | None] = []
        self._v42_adp_trace_truncated = False
        self._v42_rx = bytearray()      # bytes delivered by LAPM, waiting to be collected
        self._v42_compression_recovery = False
        self._v42_recovery_stage: str | None = None
        self._v42_recovery_deadline = 0
        self._v42_recovery_peer_busy_at: int | None = None     # line bit (_v42_bits) at which the peer's RNR began
        self._v42_local_release = False
        self._v42_recovery_timeout_seconds = None           # None: N400 + 1 rounds of T401 (_v42_window_seconds)
        self._v42_recovery_hold_limit = 1024 * 1024
        self._v42_recovery_stats = dict(
            attempts=0, completed=0, failures=0,
            requeued_dte_bytes=0, c_error_input_octets=0,
            discarded_encoded_octets=0,
            last_failure=None,
        )

    # -- receive-path loss (ladder rung 4: retrain on loss of sync) -------------------------------------
    # V.8 agreed LAPM, so the peer sends LAPM: flags when idle (75 % ones), marks before it starts (100 %), frames
    # with a valid FCS once it does. Received bits that stay near half ones with not one valid frame across
    # RX_LOST_T401 of our own T401 rounds are scrambler noise: our demodulator is decoding something that is not the
    # peer's data, though its decisions can look clean (a V.34 retrain under 2 % packet loss decoded 77 KB of noise
    # with "worst 0.00" and the call sat for 60 s, line-simulator sweep 2026-11-26). Retraining is the recovery.
    RX_LOST_T401 = 3
    RX_LOST_ONES = (0.4, 0.6)

    def v42_receive_lost(self) -> str | None:
        """A reason to retrain when the receive path is decoding noise, else None (see RX_LOST_T401); once."""
        with self._v42_lock:
            link = self._v42
            established = self._v42_established_receive_lost(link)
            if established:
                return established
            if (link is None or self.v42_mode != "detect" or not getattr(self, "_v42_direct", False)
                    or getattr(link, "rx_frames_ok", 1) != 0):
                return None
            expiries = link.stats.get("t401_expiries", 0) - self._v42_rx_lost_t401
            seen = self._v42_rx_seen
            # Evidence floor: at least three maximum-length frames' worth of bits over those rounds. A peer sending
            # frames would have put that much on the line; a few bits that happen to be half ones say nothing.
            from v42_lapm import FRAME_OVERHEAD_OCTETS
            floor = self.RX_LOST_T401 * (getattr(link, "rx_n401", 128) + FRAME_OVERHEAD_OCTETS) * 8
            if expiries < self.RX_LOST_T401 or seen < floor:
                return None
            ones = self._v42_rx_ones / seen
            if not self.RX_LOST_ONES[0] <= ones <= self.RX_LOST_ONES[1]:
                return None
            self._v42_rx_lost_t401 = link.stats.get("t401_expiries", 0)
            self._v42_rx_seen = self._v42_rx_ones = 0
            return (f"receive path lost: no valid V.42 frame from a peer that agreed LAPM in {expiries} T401 rounds, "
                    f"received bits {ones:.2f} ones ({seen} bits)")

    def _v42_established_receive_lost(self, link) -> str | None:
        """Established LAPM whose every received frame now fails its FCS: the receive path is lost, retrain.

        The never-a-valid-frame watch above does not cover an established link. At 9 % loss in 200 ms bursts a V.34
        retrain's phase-4 TRN was damaged, the caller's receiver came up degraded, and after 17 good I frames every
        frame from the answerer failed its FCS (87), the answerer's timer-recovery polls among them, so its frames
        stayed unacknowledged for the rest of the call (line simulator, seed 1, 2026-11-27). Frames still arriving,
        all damaged, for RX_LOST_T401 of the link's own T401 rounds of received bits is the trigger. A peer idling in
        flags sends no frames and so no FCS errors: it never triggers this."""
        if (link is None or self.v42_mode != "lapm" or getattr(link, "state", None) != "lapm"
                or not hasattr(link, "stats")):
            return None
        ok, total, fcs = getattr(link, "rx_frames_ok", 0), self._v42_rx_total, link.stats.get("fcs_errors", 0)
        mark = getattr(self, "_v42_good_mark", None)
        if mark is None or ok != mark[0]:
            self._v42_good_mark = (ok, total, fcs)
            return None
        # The link's own T401 (RTT-adapted), not the retransmission backoff: the backoff paces what we resend, and
        # it grows while the peer's acknowledgements are lost with the rest of its frames. 3 x the backed-off T401
        # ran ahead of the received bits for the rest of a call whose receiver a 1.5 dB fade had lost (line
        # simulator, 2026-11-28: T401 50,400 -> 806,400 bits, 136 FCS errors, no retrain).
        t401 = getattr(link, "_t401_bits", 0) or 0
        span, damaged = total - mark[1], fcs - mark[2]
        if t401 <= 0 or span < self.RX_LOST_T401 * t401 or damaged < self.RX_LOST_T401:
            return None
        self._v42_good_mark = (ok, total, fcs)          # once per episode
        return (f"receive path lost: every frame from the peer failed its FCS ({damaged}) and none was valid "
                f"for {span / max(1, link.rate):.1f} s ({self.RX_LOST_T401} T401 rounds) on an established link")

    # -- control -------------------------------------------------------------------
    def set_v42_rate(self, bit_rate: int) -> None:
        """Update the retained link after a physical rate change, under its lock."""
        with self._v42_lock:
            link = self._v42
            if link is None:
                return
            rate = max(int(bit_rate), 300)
            previous = link.rate
            if rate == previous:
                return
            link.set_bit_rate(rate)
            for name in ('_v42_detect_deadline', '_v42_establish_deadline'):
                deadline = getattr(self, name)
                setattr(self, name, self._v42_bits + math.ceil(
                    max(0, deadline-self._v42_bits) * rate / previous))
            self._v42_params = (rate, *self._v42_params[1:])

    def start_v42(self, calling_party: bool, detect_seconds: float = 0.75, establish_seconds: float | None = None,
                  frame_size: int = 0, window: int = 0, rate: int | None = None, detect: bool = True,
                  compression: tuple[int, int, int] | None = None, protocol: str = "lapm",
                  mnp_level: int = 4, xid_fallback: bool | None = None,
                  compression_recovery: bool = False,
                  default_parameters: bool | None = None) -> None:
        """``protocol`` "lapm" is V.42 proper (ODP/ADP detection, then LAPM); "mnp" is the Annex A alternative
        procedure (MNP 2-4 class, see mnp_link.py): the originator sends its link request at once, no detection."""
        from v42_lapm import V42Link
        from v42_detect import AdpDetector

        with self._v42_lock:
            self._v42_ever_established = False
            rate = max(rate or getattr(self, "bit_rate", 0), 300)
            extra = max(0.0, float(self.v42_detect_extra_seconds)) if detect else 0.0
            detect_seconds += extra
            self._v42_params = (rate, frame_size, window, compression, xid_fallback)
            self._v42_calling = calling_party
            self._v42_compression_recovery = bool(compression_recovery and protocol == "lapm")
            self._v42_recovery_stage = None
            self._v42_recovery_deadline = 0
            self._v42_recovery_peer_busy_at = None
            self._v42_local_release = False
            self._v42_direct = False
            self._v42_adp_framer = _Framer()
            self._v42_adp_detector = AdpDetector() if calling_party else None
            self._v42_adp_armed = False
            self._v42_adp_trace_bytes.clear()
            self._v42_adp_trace_gaps.clear()
            self._v42_adp_trace_truncated = False
            if protocol == "mnp":
                from mnp_link import MNP_LEVELS, MnpLink

                detect = False
                self._v42_adp_detector = None
                self._v42 = MnpLink(calling_party, bit_rate=rate, **MNP_LEVELS[mnp_level])
            else:
                self._v42 = V42Link(calling_party, detect=detect, bit_rate=rate, frame_size=frame_size,
                                    window=window, compression=compression, t400=0.75 + extra,
                                    xid_fallback=xid_fallback,
                                    default_parameters=default_parameters,
                                    rtt_hint=self._v42_measured_rtt())
                self._v42.detect_hold = self._v42_detect_hold
            self._v42_bits = 0
            self._v42_rx_chars = 0
            self._v42_detect_deadline = int(detect_seconds * rate) if detect else 10 ** 9
            if establish_seconds is None:
                establish_seconds = self._v42_window_seconds()
            self._v42_establish_deadline = int((detect_seconds + establish_seconds) * rate)
            self._v42_direct = not detect
            self._v42_rx_seen = self._v42_rx_ones = 0       # received bits while no valid frame has arrived
            self._v42_rx_lost_t401 = 0                      # T401 expiries already accounted to an earlier episode
            self._v42_rx_total = 0                          # every received line bit (established-link watch)
            self._v42_good_mark = None                      # (rx_frames_ok, bits, fcs_errors) at the last valid frame
            self.v42_mode = "detect"

    @property
    def v42_compression(self):
        """(p0, p1, p2) when V.42bis was agreed on the established link, else None."""
        link = self._v42
        return link.compression if link is not None and self.v42_mode == "lapm" else None

    @property
    def v42_resolved(self) -> bool:
        return self.v42_mode in ("off", "lapm", "failed", "lost")

    @property
    def v42_lost(self) -> bool:
        return self.v42_mode == "lost"

    # -- bit I/O (called by the engine) -------------------------------------------------
    def v42_tx_bit(self) -> int:
        with self._v42_lock:
            if self.v42_mode == "lost":
                return 1
            if self.v42_mode in ("detect", "lapm", "recovering"):
                bit = self._v42.tx_bit()
                self._v42_bits += 1
                self._v42_arm_adp_detector()
                self._v42_check()
                return bit
        return self._plain_tx_bit()

    def v42_tx_bits(self, count: int) -> list[int]:
        """Generate a mapping frame while preserving per-bit protocol clocks.

        Only drain already-generated bits on an established ordinary LAPM
        link. Detection, fallback, link loss, MNP and every empty-queue
        scheduling boundary use the existing single-bit path. Holding the
        layer lock prevents RX or application writes changing a queued run.
        """
        from v42_lapm import V42Link
        if count<0:raise ValueError('bit count must be nonnegative')
        single=self.v42_tx_bit
        if getattr(single,'__func__',None) is not V42Layer.v42_tx_bit:
            return [single() for _ in range(count)]
        bits=[]
        with self._v42_lock:
            while len(bits)<count:
                link=self._v42
                if (self.v42_mode=='lapm' and type(link) is V42Link
                        and link.state=='lapm' and not self._v42_hold):
                    queued=link.take_queued_tx(count-len(bits))
                    if queued:
                        self._v42_bits+=len(queued)
                        bits.extend(queued)
                        continue
                bits.append(single())
        return bits

    def v42_rx_bits(self, bits) -> bytes:
        """Feed received line bits; returns application bytes for the non-LAPM case."""
        with self._v42_lock:
            if self.v42_mode == "lost":
                return b""
            if not hasattr(bits, "__len__"):
                bits = list(bits)                           # callers may pass an iterator; it is read more than once
            self._v42_rx_total = getattr(self, "_v42_rx_total", 0) + len(bits)
            if self.v42_mode in ("detect", "lapm", "recovering"):
                from v42_lapm import V42Link
                link = self._v42
                if (self.v42_mode == 'lapm' and type(link) is V42Link
                        and link.state == 'lapm'
                        and getattr(link.rx_bit, '__func__', None) is V42Link.rx_bit):
                    link.rx_bits(bits)
                    self._v42_check()
                    return b""
                if (self.v42_mode == "detect" and getattr(self, "_v42_direct", False)
                        and getattr(link, "rx_frames_ok", 1) == 0):
                    bits = list(bits)
                    self._v42_rx_seen += len(bits)
                    self._v42_rx_ones += sum(bits)
                for bit in bits:
                    if (self.v42_mode == "detect" and self._v42_adp_detector is not None
                            and self._v42_adp_armed):
                        got = self._v42_adp_framer.push_with_gaps([bit])
                        if got:
                            # Only characters that cannot belong to an ADP mean the peer is talking without one.
                            from v42_detect import ADP_NO_V42, ADP_V42
                            adp = set(ADP_V42) | set(ADP_NO_V42)
                            self._v42_rx_chars += sum(1 for char, _gap in got if char not in adp)
                            if self._v42_adp_trace_enabled:
                                room = self.ADP_TRACE_LIMIT - len(self._v42_adp_trace_bytes)
                                if room > 0:
                                    kept = got[:room]
                                    self._v42_adp_trace_bytes.extend(char for char, _gap in kept)
                                    self._v42_adp_trace_gaps.extend(gap for _char, gap in kept)
                                if len(got) > room:
                                    self._v42_adp_trace_truncated = True
                            self._v42_adp_detector.feed(
                                bytes(char for char, _gap in got),
                                [gap for _char, gap in got],
                            )
                    self._v42.rx_bit(bit)
                self._v42_check()
                return b""
        return self._plain_rx_bits(bits)

    def v42_adp_trace(self) -> dict | None:
        """Return the opt-in, bounded byte/framing trace used by ADP detection."""
        with self._v42_lock:
            if not self._v42_adp_trace_enabled:
                return None
            return {
                "bytes_hex": bytes(self._v42_adp_trace_bytes).hex(),
                "mark_gaps": list(self._v42_adp_trace_gaps),
                "truncated": self._v42_adp_trace_truncated,
                "byte_limit": self.ADP_TRACE_LIMIT,
            }

    # -- application data ---------------------------------------------------------------
    def v42_feed_bytes(self, data: bytes) -> None:
        with self._v42_lock:
            if self.v42_mode == "lost":
                return
            if self.v42_mode == "detect":
                self._v42_hold += data
                return
            if self.v42_mode == "lapm":
                self._v42.write(data)
                return
            if self.v42_mode == "recovering":
                if len(self._v42_hold) + len(data) > self._v42_recovery_hold_limit:
                    self._v42_recovery_fail("DTE data exceeded recovery hold limit")
                else:
                    self._v42_hold += data
                return
        self._plain_feed_bytes(data)

    def v42_read(self) -> bytes:
        with self._v42_lock:
            if self._v42_rx:
                out = bytes(self._v42_rx)
                self._v42_rx.clear()
                return out
            if self._v42 is not None and self.v42_mode == "lapm":
                return self._v42.read()
        return b""

    def v42_pending_bits(self) -> int:
        with self._v42_lock:
            if self.v42_mode == "lapm":
                return self._v42.pending() * 10
            if self.v42_mode == "detect":
                return len(self._v42_hold) * 10
            if self.v42_mode == "recovering":
                pending = self._v42.pending() if self._v42 is not None else 0
                return (pending + len(self._v42_hold)) * 10
        return 0

    def v42_flow_state(self) -> tuple[int, int, int] | None:
        """(unsent bits, XOFF high water, XON low water) for DTE flow control while LAPM is up, else None.

        Only data not yet framed counts: frames in flight are bounded by the window k, and counting them
        (as v42_pending_bits does) held a 1.1 s round trip to ~30 bytes in flight under &K4. Two full
        frames of backlog keep N401-sized I frames and the window full."""
        from v42_lapm import V42Link
        with self._v42_lock:
            link = self._v42
            if self.v42_mode != "lapm" or type(link) is not V42Link:
                return None
            unsent = len(link._txq) + len(link._post_break_txq) + sum(len(c) for c in link._cq)
            frame = max(int(link.tx_n401), 1) * 10
            return unsent * 10, 2 * frame, frame

    def v42_set_local_busy(self, busy: bool) -> None:
        """Throttle an established LAPM peer while DTE receive flow is paused."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                self._v42.set_local_busy(busy)

    def v42_renegotiate_parameters(self, *, tx_n401: int, rx_n401: int,
                                   tx_k: int, rx_k: int) -> bool:
        """Request connected V.42 N401/window renegotiation when the link supports it."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                return self._v42.renegotiate_parameters(
                    tx_n401=tx_n401, rx_n401=rx_n401, tx_k=tx_k, rx_k=rx_k
                )
        return False

    def v42_request_compression_reset(self) -> bool:
        """Queue a V.42bis encoder RESET at the current DTE transmit boundary."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                return self._v42.request_v42bis_reset()
        return False

    def v42_request_test(self, information: bytes) -> bool:
        """Request the negotiated V.42 TEST procedure (L-TEST primitive)."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                return self._v42.request_test(information)
        return False

    def v42_read_test_indication(self) -> bytes | None:
        """Read an L-TEST indication for the control function to handle."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                return self._v42.take_test_indication()
        return None

    def v42_release(self) -> bool:
        """Initiate LAPM orderly release; physical-call policy stays with the DCE."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                started = self._v42.release()
                self._v42_local_release = started
                return started
        return False

    def v42_request_break(self, *, length_ms: int | None = None,
                          destructive: bool = False, expedited: bool = False) -> bool:
        """Request a V.42 L-SIGNAL break; the control function owns DTE action."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                return self._v42.request_break(length_ms=length_ms,
                                               destructive=destructive,
                                               expedited=expedited)
        return False

    def v42_read_break_events(self) -> list[dict]:
        """Collect LAPM break indications/confirmations for the DCE control function."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                return self._v42.read_break_events()
        return []

    def v42_acknowledge_break(self) -> bool:
        """Return the L-SIGNAL response after the DCE has applied a received BREAK."""
        from v42_lapm import V42Link
        with self._v42_lock:
            if self.v42_mode == "lapm" and type(self._v42) is V42Link:
                acknowledged = self._v42.acknowledge_break()
                if acknowledged and self._v42._break_rx_reset_applied:
                    # These octets were decoded but had not yet crossed the
                    # L-DATA indication to the DCE when destructive BREAK hit.
                    self._v42_rx.clear()
                    self._v42._break_rx_reset_applied = False
                return acknowledged
        return False

    # -- state machine (as in spandsp_v22.py) -------------------------------------------------
    def _v42_check(self) -> None:
        link = self._v42
        state = link.state
        srtt_ms = getattr(link, "stats", {}).get("srtt_ms") if self.call_measurements is not None else None
        if srtt_ms and srtt_ms != getattr(self, "_v42_noted_srtt_ms", None):
            self._v42_noted_srtt_ms = srtt_ms
            self._v42_note_link_rtt()
        if state == "lapm":
            self._v42_ever_established = True
        if self.v42_mode == "lapm" and getattr(link, "_compression_error", None):
            if not self._v42_compression_recovery:
                self.v42_mode = "lost"
                return
            # C-ERROR is local to the decoder. Stop new peer data with RNR,
            # let our reverse direction drain, and only then release LAPM.
            # The application data accepted during this interval is held
            # locally until a fresh L-ESTABLISH confirms new dictionaries.
            self.v42_mode = "recovering"
            self._v42_recovery_stage = "drain"
            self._v42_recovery_deadline = time.monotonic() + self._v42_recovery_window_seconds()
            self._v42_recovery_peer_busy_at = None
            self._v42_recovery_stats["attempts"] += 1
            self._v42_recovery_stats["c_error_input_octets"] += int(
                getattr(link, "_compression_error_octets", 0)
            )
            link.set_local_busy(True)
            link._event("V.42bis C-ERROR: bounded LAPM recovery started; RNR sent")
            return
        if self.v42_mode == "recovering":
            if time.monotonic() >= self._v42_recovery_deadline:
                self._v42_recovery_fail("bounded LAPM re-establishment timed out")
                return
            if state == "released":
                self._v42_rx += link.read()
                if not self._v42_recovery_preserve_unsent(link):
                    return
                # A peer may initiate DISC while this endpoint is still
                # draining its reverse direction. Treat that as release
                # progress, not as a failed LAPM state transition.
                self._v42_restart_link(calling=self._v42_calling)
                return
            if state in ("down", "unsupported"):
                self._v42_recovery_fail(f"LAPM re-establishment failed ({state})")
                return
            if self._v42_recovery_stage == "drain":
                if state in ("releasing", "release_pending"):
                    self._v42_recovery_stage = "release"
                    return
                if state != "lapm":
                    self._v42_recovery_fail(f"LAPM left connected state while draining ({state})")
                    return
                # Timed in line bits, like T401 itself: a receive path running behind real time (or a test
                # pumping bits faster than it) must not stretch or shrink the wait.
                now = self._v42_bits
                if link._peer_busy:
                    if self._v42_recovery_peer_busy_at is None:
                        self._v42_recovery_peer_busy_at = now
                    elif now - self._v42_recovery_peer_busy_at >= max(
                            link.rate // 10, link._t401_bits):
                        # A persistent RNR during recovery can mean that both
                        # endpoints have C-ERROR and are waiting for the
                        # opposite data direction to drain. Wait one T401 for
                        # transient busy to clear, then let DISC reset the
                        # ambiguous encoded window within the overall bound.
                        link._event(
                            "V.42bis recovery: peer remained busy for T401; ending drain"
                        )
                        if not link.release():
                            self._v42_recovery_fail("could not begin LAPM release after busy drain")
                        else:
                            self._v42_recovery_stage = "release"
                            self._v42_recovery_peer_busy_at = None
                        return
                else:
                    self._v42_recovery_peer_busy_at = None
                if (link.pending() == 0 and not link._unacked and not link._retx
                        and not link._ack_pending and not link._tx):
                    if not link.release():
                        self._v42_recovery_fail("could not begin orderly LAPM release")
                    else:
                        self._v42_recovery_stage = "release"
                        self._v42_recovery_peer_busy_at = None
                        link._event("V.42bis recovery: outbound data drained; DISC sent")
                return
            if state == "lapm":
                self.v42_mode = "lapm"
                self._v42_recovery_stage = None
                self._v42_recovery_deadline = 0
                self._v42_recovery_peer_busy_at = None
                self._v42_local_release = False
                self._v42_recovery_stats["completed"] += 1
                if self._v42_hold:
                    link.write(bytes(self._v42_hold))
                    self._v42_hold.clear()
                link._event("V.42bis recovery complete; LAPM and compression re-established")
                return
        if state == "released":
            # An orderly DISC/release indication is not a damaged line.
            # Preserve already-delivered DTE bytes if LAPM had been active,
            # then return this auto-reliable control function to raw mode.
            if self.v42_mode == "lapm":
                self._v42_rx += link.read()
            if self._v42_compression_recovery and not self._v42_local_release:
                # A peer DISC may be the other endpoint's C-ERROR recovery
                # request. Re-arm LAPM reception during the bounded window;
                # the caller will initiate, while the answerer waits.
                if not self._v42_recovery_preserve_unsent(link):
                    return
                self.v42_mode = "recovering"
                self._v42_recovery_stage = "await_establish"
                self._v42_recovery_deadline = time.monotonic() + self._v42_recovery_window_seconds()
                self._v42_restart_link(calling=self._v42_calling)
                return
            self._v42_local_release = False
            self._v42_fallback()
            return
        if state == "down" and getattr(link, "_fatal_protocol_error", False):
            # Some negotiation errors require releasing the call, not the
            # normal no-V.42/raw-data fallback. The DCE observes v42_lost and
            # drops the carrier after the control function rejects the XID.
            self.v42_mode = "lost"
            return
        if self.v42_mode == "lapm" and state in ("down", "unsupported"):
            self.v42_mode = "lost"
            return
        if state == "lapm":
            self.v42_mode = "lapm"
            if self._v42_hold:
                link.write(bytes(self._v42_hold))
                self._v42_hold.clear()
        elif self._v42_lenient_adp():
            return
        else:
            # Once the originator has actually sent XID, a strict policy
            # owns establishment timing: keep the link in protocol mode until
            # V42Link exhausts N400 and enters ``down``. Falling back merely
            # because the layer's broader establishment deadline elapsed
            # would turn an incomplete parameter exchange into raw CONNECT.
            strict_xid_pending = (
                self._v42_calling and state == "idle"
                and getattr(link, "_xid_sent", 0) > 0
                and not getattr(link, "xid_fallback", True)
            )
            # A peer idling in back-to-back flags runs V.42: raw data to it would only be garbage, so its silence is
            # a line problem, not a missing protocol. Let N400 (and the physical layer's renegotiation) decide.
            # Either role: a caller idling in flags is as much a V.42 peer as an answerer doing so.
            peer_lapm = getattr(link, "peer_flag_fill", False) is True
            if state == "down" and peer_lapm:
                link._event("N400 exhausted against a peer in V.42 flags: releasing, not falling back to raw data")
                self.v42_mode = "lost"
                return
            if (peer_lapm and state == "idle" and not self._v42_calling
                    and self._v42_bits > self._v42_establish_deadline):
                # The answerer has no N400 of its own, so its deadline still ends the wait, as a release.
                link._event("establish deadline against a caller in V.42 flags: releasing, not falling back to raw data")
                self.v42_mode = "lost"
                return
            if state in ("unsupported", "down") or (
                not strict_xid_pending and not (peer_lapm and state == "idle")
                and state in ("detect", "idle")
                and ((state == 'detect' and not link.adp_seen
                      and self._v42_detect_expired() and self._odp_in_gap())
                     or self._v42_bits > self._v42_establish_deadline)
            ):
                self._v42_fallback()

    def _v42_detect_expired(self) -> bool:
        """T400, judged on evidence: once the peer has sent characters (no ADP among them), T400 decides as V.42
        says. While it has sent only marks, its ADP may still be crossing a long round trip that nothing measured
        (V.22), so keep listening up to the outer round-trip bound before falling back."""
        return self._v42_bits > self._v42_detect_deadline and not self._v42_detect_hold()

    def _v42_detect_hold(self) -> bool:
        """True while a caller's peer has sent only marks and one more round trip has not passed: the measured one
        (covering its estimate error), or the outer bound where nothing measured it (V.22)."""
        if not self._v42_calling or getattr(self, "_v42_rx_chars", 1):
            return False
        rtt = self._v42_measured_rtt()
        seconds = min(self.V42_SILENT_DETECT_BOUND_S, rtt) if rtt else self.V42_SILENT_DETECT_BOUND_S
        bound = int(seconds * self._v42_params[0])
        return self._v42_bits <= self._v42_detect_deadline + bound

    def v42_restart_establishment(self) -> bool:
        """Retry LAPM establishment after a physical-layer rate change, with a fresh N400 count and deadline."""
        with self._v42_lock:
            link = self._v42
            if link is None or self.v42_mode != "detect":
                return False
            restart = getattr(link, "restart_establishment", None)
            if restart is None or not restart():
                return False
            self._v42_establish_deadline = max(self._v42_establish_deadline,
                                               self._v42_bits + int(self._v42_window_seconds() * self._v42_params[0]))
            return True

    def _v42_restart_link(self, *, calling: bool) -> None:
        """Re-arm LAPM after orderly release, retaining the physical carrier."""
        from v42_lapm import V42Link

        rate, frame_size, window, compression, xid_fallback = self._v42_params
        old = self._v42
        old.close()
        self._v42 = V42Link(
            calling, detect=False, bit_rate=rate, frame_size=frame_size,
            window=window, compression=compression,
            xid_fallback=xid_fallback,
        )
        self._v42_calling = calling
        self._v42_direct = True
        self._v42_bits = 0
        self._v42_detect_deadline = 10 ** 9
        self._v42_establish_deadline = int(self._v42_recovery_window_seconds() * rate)
        self.v42_mode = "recovering"
        self._v42_recovery_stage = "establish"

    def _v42_recovery_preserve_unsent(self, link) -> bool:
        """Carry only definitely-unsent DTE bytes across peer-initiated DISC."""
        take = getattr(link, "take_release_tx_snapshot", None)
        snapshot = take() if take is not None else None
        if snapshot is None:
            return True
        if snapshot["encoded_pending"]:
            count = int(snapshot["encoded_octets"])
            self._v42_recovery_stats["discarded_encoded_octets"] += count
            link._event(
                f"V.42bis recovery: {count} encoded/unacknowledged octets discarded at DISC; "
                "application retransmission may be required"
            )
        raw = snapshot["raw"]
        if len(self._v42_hold) + len(raw) > self._v42_recovery_hold_limit:
            self._v42_recovery_fail("unsent DTE data exceeded recovery hold limit")
            return False
        if raw:
            # This queue predates bytes accepted while recovery was already
            # active, so prepend it to retain DTE stream order.
            self._v42_hold[:0] = raw
            self._v42_recovery_stats["requeued_dte_bytes"] += len(raw)
            link._event(f"V.42bis recovery: preserved {len(raw)} unsent DTE bytes")
        return True

    def _v42_recovery_fail(self, reason: str) -> None:
        link = self._v42
        if link is not None:
            link._event(f"V.42bis recovery failed: {reason}")
        self._v42_recovery_stats["failures"] += 1
        self._v42_recovery_stats["last_failure"] = reason
        self._v42_hold.clear()
        self._v42_recovery_peer_busy_at = None
        self.v42_mode = "lost"
        self._v42_recovery_stage = "failed"

    def _v42_lenient_adp(self) -> bool:
        link = self._v42
        det = self._v42_adp_detector
        if (det is None or not self._v42_adp_armed or self.v42_mode != "detect"
                or link.adp_seen or self._v42_direct
                or self._v42_bits > self._v42_detect_deadline):
            return False
        verdict = det.result
        if verdict == "no_v42":
            if self._odp_in_gap():
                self._v42_fallback()
                return True
            return False
        if verdict != "v42" or not self._odp_in_gap():
            return False
        from v42_lapm import V42Link

        rate, frame_size, window, compression, xid_fallback = self._v42_params
        link.close()
        self._v42 = V42Link(self._v42_calling, detect=False, bit_rate=rate, frame_size=frame_size, window=window,
                            compression=compression, xid_fallback=xid_fallback)
        self._v42_direct = True
        self._v42_bits = 0
        self._v42_recovery_peer_busy_at = None
        self._v42_detect_deadline = 10 ** 9
        self._v42_establish_deadline = int(self._v42_window_seconds() * rate)
        return True

    def _v42_arm_adp_detector(self) -> None:
        """Start the byte-level compatibility detector only after a full ODP prefix."""
        if self._v42_adp_detector is None or self._v42_adp_armed:
            return
        from v42_detect import ADP_ARM_BITS, AdpDetector

        if self._v42_bits < ADP_ARM_BITS:
            return

        # Clear any partial character or stale bytes accumulated before the
        # peer could legally have observed the required four ODP characters.
        self._v42_adp_framer = _Framer()
        self._v42_adp_detector = AdpDetector()
        self._v42_adp_armed = True

    def _odp_in_gap(self) -> bool:
        if self._v42_direct:
            return True
        p = self._v42_bits % 36
        return 10 <= p < 18 or 28 <= p < 36

    def _v42_fallback(self) -> None:
        self.v42_mode = "failed"
        self._plain_feed_marks(24)               # let the peer's async receiver resync
        held, self._v42_hold = bytes(self._v42_hold), bytearray()
        if held:
            self._plain_feed_bytes(held)

    # -- defaults an engine overrides ---------------------------------------------------------
    def _plain_tx_bit(self) -> int:
        return 1

    def _plain_feed_bytes(self, data: bytes) -> None:
        raise NotImplementedError

    def _plain_feed_marks(self, n: int) -> None:
        raise NotImplementedError

    def _plain_rx_bits(self, bits) -> bytes:
        raise NotImplementedError
