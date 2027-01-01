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
import re
import time
from bisect import bisect_right
from collections import deque
from functools import lru_cache

import dsp_native
from v42_detect import ADP_NO_V42, ADP_V42


# A number's eight bits, the oldest first, and back.
_LAST_BITS = [bytes(number >> place & 1 for place in range(7, -1, -1)) for number in range(256)]
_BITS_NUMBER = {bits: number for number, bits in enumerate(_LAST_BITS)}
_ADP_CHARACTERS = frozenset(ADP_V42 + ADP_NO_V42)


class _StartStopTally:
    """Counts start-stop character frames in a bit stream and how many end in a valid stop bit.

    A UART view of the line: after mark, a 0 is a start bit, eight data bits follow, then the stop bit. A frame
    whose stop bit is 0 is a framing error, and the receiver waits for mark again before the next start bit. On
    start-stop data (8N1, 7E1, 2 stop bits) almost every frame ends in mark. On bits with no framing the stop bit
    is just another bit, one with the measured ones probability of the same stream (noise can sit off
    half ones, so half is not the null). Seven-data-bit formats with no parity are not counted as framed."""

    LEAST_ONES = 0.4              # the lower edge of noise (V42Layer.RX_LOST_ONES)

    def __init__(self) -> None:
        self.reset()

    def reset(self, marked: bool = False) -> None:
        self.frames = self.framed = 0
        self.bits = self.ones = 0
        self._marked = marked     # line seen at mark since the last frame: the next 0 is a start bit
        self._left = -1           # bits still to take in the current frame (-1: between frames)
        self._data = 0            # ones among its data bits so far
        self.run = deque(maxlen=100)      # ones among the data bits of each frame since the last framing error

    def push(self, bits) -> int | None:
        """Where the first character that begins in ``bits`` has its start bit."""
        bits = dsp_native.as_bits(bits)
        first, at, end = None, 0, len(bits)
        self.bits += end
        self.ones += bits.count(1)
        while at < end:
            if self._left < 0:
                start = bits.find(0, at)                     # on to the next start bit
                if start > at or start < 0:
                    self._marked = True
                if start < 0:
                    break
                at = start + 1
                if self._marked:
                    self._left, self._data = 9, 0            # eight data bits, then the stop bit
                    first = start if first is None else first
                continue
            data = bits[at:at + self._left - 1]
            self._data += data.count(1)
            self._left -= len(data)
            at += len(data)
            if self._left == 1 and at < end:
                self.frames += 1
                if bits[at]:
                    self.framed += 1
                    self.run.append(self._data)
                else:
                    self.run.clear()
                self._marked = bits[at] == 1
                self._left = -1
                at += 1
        return first

    def z(self) -> float:
        """How far the valid-stop count sits above what unframed bits with this stream's own ones probability
        give, in binomial standard deviations. Mark idle (p near 1) and HDLC flags score at or below zero."""
        if not self.frames or not self.bits:
            return 0.0
        p = self.ones / self.bits
        if not 0.0 < p < 1.0:
            return 0.0
        return (self.framed - self.frames * p) / math.sqrt(self.frames * p * (1.0 - p))

    def run_z(self) -> float:
        """The same for the best stretch of frames up to the last one, without a framing error in it and against the
        ones among its own data bits. So nothing before a prompt counts, neither idle nor wrong bits. Wrong bits in
        marks are not text: nearly all their data bits are ones. A score of 5 takes 17 characters in capitals, 25 with
        as many ones as zeros."""
        best = ones = 0
        for count, data in enumerate(reversed(self.run), 1):
            ones += data
            p = max(ones / (8 * count), self.LEAST_ONES)
            best = max(best, count * (1.0 - p) / p)
        return math.sqrt(best)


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
        i, end = 0, len(b) - self.frame_bits + 1
        while i < end:
            if b[i]:                                        # between characters: on to the next start bit
                try:
                    i = b.index(0, i, end)
                except ValueError:
                    i = end
                    break
            if b[i + self.frame_bits - 1] == 1:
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


class PlainBits(deque):
    """The bits waiting to go out as start-stop characters, which knows where each character began.

    A training cuts the stream anywhere. Going on with the rest of the character it cut, the far end takes the first
    0 of that rest for a start bit, and with no pause in the data everything after it is read shifted as well."""

    def __init__(self) -> None:
        super().__init__()
        self._fed = 0                                       # bits queued so far
        self._runs = deque()                                # (_fed when queued, the bytes, their data bits)

    def extend(self, bits) -> None:
        bits = list(bits)
        super().extend(bits)
        self._fed += len(bits)

    def put(self, data: bytes, data_bits: int = 8) -> None:
        """Queue start-stop characters: start bit 0, data bits LSB first, stop bit 1."""
        at = self._fed - len(self)                          # the bit that goes out next
        while self._runs and self._runs[0][0] + len(self._runs[0][1]) * (self._runs[0][2] + 2) <= at:
            self._runs.popleft()
        if data:
            self._runs.append((self._fed, bytes(data), data_bits))
        for value in data:
            self.extend([0] + [(value >> i) & 1 for i in range(data_bits)] + [1])

    def whole_character(self) -> None:
        """If the next bit lies inside a character, that character goes out again from its start bit."""
        at = self._fed - len(self)
        for first, data, data_bits in self._runs:
            index, sent = divmod(at - first, data_bits + 2)
            if 0 <= index < len(data):
                if sent:
                    bits = [0] + [(data[index] >> i) & 1 for i in range(data_bits)] + [1]
                    self.extendleft(reversed(bits[:sent]))
                return


@lru_cache(maxsize=None)
def _link_class():
    """Loaded with the first call that needs it. An import in a function looks the module up every time."""
    from v42_lapm import V42Link
    return V42Link


class V42Layer:
    # Only a modulation with an owning receive loop and a bounded physical
    # retrain budget may consume an establishment recovery request.
    v42_physical_establishment_recovery = False
    # The owner runs v42_recover_peer_left (V.34 with connected rate exchanges: the peer restates its rates).
    v42_peer_left_renegotiation = False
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
    # The highest rate either direction can rise to during the call, bit/s, or None: it stays what it is.
    v42_top_rate = None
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

    def _v42_new_link(self, calling: bool, **options):
        """A LAPM link with what the call measured, whether it is the first or takes over from a failed one."""
        from v42_lapm import V42Link
        return V42Link(calling, rtt_hint=self._v42_measured_rtt(), top_rate=self.v42_top_rate,
                       receive_bit_rate=getattr(self, "v42_receive_rate", None), **options)

    def _v42_replacement_link(self, calling: bool):
        """A link that takes over from the present one, which has got no further, with the settings it was given."""
        rate, frame_size, window, compression, xid_fallback = self._v42_params
        old = self._v42
        old.close()
        return self._v42_new_link(calling, detect=False, bit_rate=rate, frame_size=frame_size, window=window,
                                  compression=compression, xid_fallback=xid_fallback,
                                  default_parameters=getattr(old, "_default_parameters", None))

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

    UNHEARD_TRAININGS = 2               # with no sign between them that the far end reads us: then V.42 ends the call
    _v42_questions = None
    _v42_unheard_times = _v42_unheard_acked = 0

    def _v42_setup(self) -> None:
        self._v42 = None
        self._v42_late_used = self._v42_late_disarmed = False
        self._v42_late_sr = self._v42_late_run = self._v42_late_since = 0
        self._v42_late_pending = []
        self._v42_protocol = "lapm"
        self._v42_establish_arg = None
        self._v42_detect_arg = 0.75
        self._v42_ever_established = False
        self._v42_peer_confirmed = False
        self._v42_establishment_request = None
        self._v42_establishment_taken = False
        self._v42_establishment_episode = 0
        self._v42_retry_link = None
        self._v42_good_mark = None
        self._v42_steady = None                         # the established link that _v42_check found nothing to do for
        self._v42_retry_seen = 0
        self._v42_est_window = None      # receive evidence window while our establishment goes unanswered
        self._v42_peer_left = None       # evidence that the ADP-confirmed peer is not running LAPM
        self._v42_rx_start_stop = _StartStopTally()   # protocol-phase receive bits read as start-stop characters
        self._v42_est_expiry_base = 0   # T401 expiries before this establishment episode
        self._v42_adp_rx_index = None    # receive-stream bit index at which the peer's ADP was recognised
        self._v42_direct_rx_index = 0       # receive-stream bit index at which a link without ODP began
        self._v42_restart_rx_index = None   # receive-stream bit index at the last physical restart
        self._v42_left_recovery = None   # peer-left evidence handed to the modulation owner for a rate exchange
        self._v42_left_recovery_taken = False
        self._v42_left_recovery_used = False
        self._v42_trained_again = False  # a full retrain has completed since V.42 began
        self._v42_peer_text = False      # the far end has sent start-stop text since V.42 or a full retrain
        self._v42_adp_tail = ''          # the last received line bits, for an ADP across two groups
        self._v42_adp_run = None         # [first, last] receive-stream index of the ADP seen last
        self._v42_lock = threading.RLock()
        self._v42_bits = 0
        self._v42_detect_deadline = 0
        self._v42_establish_deadline = 0
        self._v42_params = (0, 0, 0, None, None)
        self._v42_calling = False
        self._v42_direct = False
        self._v42_hold = bytearray()
        self._v42_unread: list[int] = []
        self._v42_detect_tally = _StartStopTally()
        self._v42_detect_text, self._v42_rx_chars = False, 0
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
    # An LAPM transmitter fills between frames with flags (V.42 8.1.5, 6 ones in 8 bits) and zero-inserts frame
    # content (at most 5 ones in 6 bits), so no LAPM bit stream carries more than 5/6 ones. A received window above
    # that is mark idle (V.42 7.2.1.3) or start-stop characters with idle between them: not LAPM.
    LAPM_MAX_ONES = 5 / 6
    # Dense start-stop text (a BBS banner at line speed) also sits near half ones, so the ones fraction alone cannot
    # tell a peer that has left V.42 from a receive path decoding noise. Stop bits can: start-stop data ends nearly
    # every character frame in mark, unframed bits end them there with the stream's own ones probability. Valid
    # stops this many binomial standard deviations above that are start-stop data (one-sided chance on unframed
    # bits about 3e-7 per judgement).
    START_STOP_Z = 5.0

    def _v42_peer_evidence_due(self) -> bool:
        """Originator, ADP seen or LAPM agreed in V.8, protocol phase, our establishment unanswered past its first
        T401 round.

        From then on our flags and XID/SABME have been on the line for at least SRTT + 4 RTTVAR, so a V.42
        answerer that decoded our ODP has had a full measured round trip to leave mark idle for flags."""
        link = self._v42
        return (link is not None and self._v42_calling and self.v42_mode == 'detect'
                and not self._v42_ever_established and getattr(link, '_phase', None) == 'protocol'
                and link.state == 'idle'
                and (getattr(link, 'adp_seen', False) or self._v42_judges_direct_peer())
                and getattr(link, 'rx_frames_ok', 1) == 0
                and link.stats.get('t401_expiries', 0) > self._v42_est_expiry_base)

    def _v42_judges_direct_peer(self) -> bool:
        """A peer that agreed LAPM in V.8 and has sent neither ADP nor flags is judged only while a retrain is left to
        help it, or when it has had one; else N400 decides. Not during a rate exchange, which restarts the
        establishment."""
        budget = self.__dict__.get('_retrain_budget')
        return (self._v42_direct and self._v42_can_renegotiate() and not self._v42_confirmed()
                and (self._v42_trained_again or budget is None or budget.used < budget.limit)
                and not self.v42_rate_exchange_active())

    def _v42_reply_due_rx_index(self, link) -> int | None:
        """Receive-stream bit index by which an ADP peer that is still in V.42 has switched to flags.

        The ODP/ADP exchange calibrates our two bit streams against each other: the peer's ADP is its answer to the
        ODP we started at transmit bit 0, recognised here at receive bit ``adp_rx``. Our flags started at transmit bit
        ``P``, so a peer answering them as it answered the ODP shows flags by receive bit ``adp_rx + P`` (rates
        converted), plus 4 RTTVAR of slack (the part of T401 beyond the measured round trip). Stream positions, not
        processing time: a receive backlog only delays when we look, never what we count. Taking ADP recognition
        rather than its first character, and transmit bit 0 for the ODP, both err late.

        After a physical restart (a connected rate exchange or a retrain) no new ODP/ADP pairs the streams. The
        restart is taken when our receiver reaches the peer's restarted data, a receive-stream position; our own
        transmit restarted within one round trip of it (the exchange's responder starts after hearing the
        initiator), and the peer's answer to our first frame takes another. So the reply is due two SRTT plus
        4 RTTVAR of receive bits after that position, again erring late. The position is snapshotted when the owner
        sees the new rate epoch after processing a receive block, so it can only fall after the peer's first new
        data bit: a late snapshot delays the judgement, it never brings stale marks into it.

        A link without ODP (LAPM agreed in V.8, or an ADP read leniently) sends flags from its first bit on: one T401
        is the round trip and its slack. The link may be younger than the last physical restart, so the later of the
        two counts."""
        effective = getattr(link, '_t401_effective_bits', None)
        if not callable(effective):
            return None                                  # not an LAPM link
        rx_rate = getattr(self, 'rx_bit_rate', None) or link.rate
        scale = rx_rate / link.rate
        direct = self._v42_direct_rx_index + int(effective() * rx_rate / link.rate) if self._v42_direct else None
        if self._v42_establishment_episode != 0:
            anchor = self._v42_restart_rx_index
            flags_tx = 0
        else:
            anchor = None if self._v42_direct else self._v42_adp_rx_index
            flags_tx = getattr(link, 'protocol_started_at', None)
        if anchor is None or flags_tx is None:
            return direct                                # None: nothing pairs the streams yet
        measured = getattr(link, '_srtt', None) is not None
        srtt = link._srtt if measured else effective()
        rttvar = link._rttvar if measured else effective() / 4
        if self._v42_establishment_episode != 0:
            return max(anchor + int((2 * srtt + 4 * rttvar) * scale), direct or 0)
        return anchor + int((flags_tx + 4 * rttvar) * scale)

    def _v42_establishment_rx(self, link, bits) -> None:
        """Classify what a V.42 peer (ADP seen, or LAPM agreed in V.8) sends while our establishment goes unanswered.

        One window is one T401 of receive bits, all at or after the stream position by which the peer's answer to
        our flags is due (_v42_reply_due_rx_index), and only once a T401 has also expired on our side. A peer idling
        in flags is running V.42 (N400 decides). Near half ones is a receive path decoding noise (v42_receive_lost
        retrains). Above LAPM_MAX_ONES no LAPM transmitter can be the source, so the peer has left V.42: record the
        evidence; _v42_check falls back to non-error-correcting operation as V.42 7.2.2 permits and as AT\\N3
        (auto-reliable) promises. A peer that agreed LAPM in V.8 and sends text instead is read well and not deaf:
        N400 decides, as before."""
        if (self._v42_direct and not self._v42_peer_text
                and self._v42_rx_start_stop.run_z() >= self.START_STOP_Z):
            self._v42_peer_text = True
        due = self._v42_reply_due_rx_index(link)
        if (due is None or not self._v42_peer_evidence_due() or getattr(link, 'peer_flag_fill', False)
                or self._v42_direct and self._v42_peer_text
                or self._v42_left_recovery is not None or self._v42_establishment_request is not None):
            self._v42_est_window = None
            return
        end = self._v42_rx_total                         # receive-stream index just past these bits
        first = max(due, end - len(bits))
        if first >= end:
            return
        window = self._v42_est_window
        if window is None or window['link'] is not link:
            t401_bits = link._t401_effective_bits()
            rx_rate = getattr(self, 'rx_bit_rate', None) or link.rate
            window = self._v42_est_window = dict(link=link, bits=0, ones=0, first_rx_index=first, due_rx_index=due,
                                                 need=max(1, int(t401_bits / link.rate * rx_rate)),
                                                 t401_bits=t401_bits)
        counted = bits[first - (end - len(bits)):] if first > end - len(bits) else bits
        window['bits'] += len(counted)
        window['ones'] += sum(counted)
        if window['bits'] < window['need'] or self._v42_frame_begun(link):
            return
        ones = window['ones'] / window['bits']
        self._v42_est_window = None      # the next group opens a fresh window
        if ones > self.LAPM_MAX_ONES and self._v42_peer_left is None:
            self._v42_peer_left = dict(ones=round(ones, 4), rx_bits=window['bits'], t401_bits=window['t401_bits'],
                                       first_rx_index=window['first_rx_index'], due_rx_index=window['due_rx_index'],
                                       tries=getattr(link, '_tries', 0),
                                       t401_expiries=link.stats.get('t401_expiries', 0),
                                       episode=self._v42_establishment_episode)

    # Two adjacent ADPs (V.42 7.2.1.2), the characters 8 to 16 marks apart, or none at all as some modems send them.
    ADP_AGAIN = re.compile('(?:0101000101(?:1{8,16})?0110000101(?:1{8,16})?){2,}')
    ADP_AGAIN_BITS = 2 * 2 * (10 + 16)

    def _v42_adp_again(self, link, bits) -> None:
        """A peer that sends an ADP again although our flags should have reached it does not read us.

        An answerer sends its ADP until it sees our flags or our first frame (V.42 7.2.1.3). End of the Line,
        2026-12-26: an ADP every second, flags between them, five times, then error control off for good at 7.9 s; none
        of our four frames was answered, and the first recovery came after 33 s, with N400. In the rate exchange it
        began itself at 8.7 s it read us again. So this is evidence as soon as it is there: first a rate exchange
        (_v42_check), and a retrain if the ADP comes again after that. An ADP counts when it begins after our flags
        have had their round trip; the rest of an earlier one does not. It is judged one longest frame after it began:
        a valid frame in that time shows that the peer does read us, or that the ADP was data inside the frame (Codex,
        2026-12-26). One that comes later still withdraws the request (_v42_peer_answered)."""
        effective = getattr(link, '_t401_effective_bits', None)
        if (not callable(effective) or not self._v42_calling or self._v42_ever_established
                or not self._v42_can_renegotiate()
                or getattr(link, '_phase', None) != 'protocol' or link.state != 'idle'
                or getattr(link, 'rx_frames_ok', 1) != 0
                or self._v42_left_recovery is not None or self._v42_establishment_request is not None):
            self._v42_adp_tail, self._v42_adp_run = '', None
            return
        text = self._v42_adp_tail + ''.join(map(str, bits))
        self._v42_adp_tail = text[-2 * self.ADP_AGAIN_BITS:]        # with what lies between two bursts
        origin = self._v42_rx_total - len(text)
        due = self._v42_reply_due_rx_index(link)
        for found in self.ADP_AGAIN.finditer(text):
            first, last = origin + found.start(), origin + found.end()
            run = self._v42_adp_run
            # One burst, with a damaged ADP in it perhaps; a flag after the last one ended that burst (7.2.1.3).
            if run is not None and first <= run[1] + self.ADP_AGAIN_BITS and (
                    '01111110' not in text[max(0, run[1] - origin):found.start()]):
                run[1] = max(run[1], last)
            elif run is None or due is None or run[0] < due:       # one that counts is kept until it is judged
                self._v42_adp_run = [first, last]
        run = self._v42_adp_run
        if run is None or due is None or run[0] < due:
            return
        from v42_lapm import DEFAULT_N401, FRAME_OVERHEAD_OCTETS
        # An XID may have DEFAULT_N401 octets whatever we offered; a fifth more with every zero stuffed.
        frame = 8 * (max(getattr(link, 'rx_n401', 0), DEFAULT_N401) + FRAME_OVERHEAD_OCTETS) * 6 // 5
        if self._v42_rx_total - run[0] < frame:
            return
        self._v42_adp_run = None
        evidence = dict(kind='adp-again', first_rx_index=run[0], due_rx_index=due, tries=getattr(link, '_tries', 0),
                        t401_expiries=link.stats.get('t401_expiries', 0), episode=self._v42_establishment_episode)
        if self._v42_left_recovery_used:
            self._v42_request_physical_recovery(link, 'ADP again after a rate exchange', peer_adp_again=True)
        else:
            self._v42_peer_left = evidence

    def v42_receive_lost(self) -> str | None:
        """A reason to retrain when the receive path is decoding noise, else None (see RX_LOST_T401); once."""
        link, mark = self._v42, self._v42_good_mark
        if self._v42_steady is not None and mark is not None and mark[0] == link.rx_frames_ok:      # nearly always
            clean, damaged = link._hdlc.continuous_flags, link.stats['fcs_errors']     # see _v42_established_receive_lost
            if 7 * clean >= self.RX_LOST_T401 * (link.rx_n401 + link.FRAME_OVERHEAD) * 8:
                self._v42_good_mark = mark[0], self._v42_rx_total, damaged
                return None
            if damaged == mark[2]:
                return None
        with self._v42_lock:
            link = self._v42
            established = self._v42_established_receive_lost(link)
            if established:
                return established
            # V.8 agreed LAPM, or the peer answered our ODP with an ADP: either way it is a V.42 peer.
            if (link is None or self.v42_mode != "detect"
                    or not (getattr(self, "_v42_direct", False) or getattr(link, "adp_seen", False))
                    or getattr(link, "rx_frames_ok", 1) != 0):
                return None
            expiries = link.stats.get("t401_expiries", 0) - self._v42_rx_lost_t401
            seen = self._v42_rx_seen
            effective = getattr(link, "_t401_effective_bits", None)
            if not self._v42_calling and callable(effective):
                # An answerer waits for the caller's first frame with no timer of its own running: count the rounds in
                # received bits. A step in the network delay just after B1 left one decoding noise; it asked for
                # nothing, and had given V.42 up when the caller's own recovery came 20 s later (2026-12-27).
                expiries = int(seen * link.rate / ((getattr(self, "rx_bit_rate", None) or link.rate) * effective()))
            # Evidence floor: at least three maximum-length frames' worth of bits over those rounds. A peer sending
            # frames would have put that much on the line; a few bits that happen to be half ones say nothing.
            from v42_lapm import FRAME_OVERHEAD_OCTETS
            floor = self.RX_LOST_T401 * (getattr(link, "rx_n401", 128) + FRAME_OVERHEAD_OCTETS) * 8
            if expiries < self.RX_LOST_T401 or seen < floor:
                return None
            ones = self._v42_rx_ones / seen
            tally = self._v42_rx_start_stop
            if (getattr(link, "adp_seen", False) and not getattr(self, "_v42_direct", False)
                    and self._v42_peer_left is None and tally.z() >= self.START_STOP_Z):
                # Our receiver decodes the peer cleanly: it is sending start-stop characters, not LAPM. An ADP peer
                # that has left V.42 (7.2.2); _v42_check falls back to non-error-correcting operation. A retrain
                # could not bring LAPM back and would lose what the peer is sending. Judged before the noise band:
                # text with idle between bursts sits well above half ones (Wizard's retrain epoch, 0.71).
                self._v42_peer_left = dict(kind='start-stop', ones=round(ones, 4), rx_bits=seen,
                                           frames=tally.frames, framed=tally.framed, z=round(tally.z(), 1),
                                           tries=getattr(link, '_tries', 0),
                                           t401_expiries=link.stats.get('t401_expiries', 0),
                                           episode=self._v42_establishment_episode)
                return None
            if (not self.RX_LOST_ONES[0] <= ones <= self.RX_LOST_ONES[1]
                    or not self._v42_calling and tally.z() >= self.START_STOP_Z):       # read well, and not LAPM
                return None
            self._v42_rx_lost_t401 = link.stats.get("t401_expiries", 0)
            self._v42_rx_seen = self._v42_rx_ones = 0
            tally.reset()
            return (f"receive path lost: no valid V.42 frame from a peer that agreed LAPM in {expiries} T401 rounds, "
                    f"received bits {ones:.2f} ones ({seen} bits)")

    def _v42_confirmed(self) -> bool:
        link = self._v42
        detector = self._v42_adp_detector
        self._v42_peer_confirmed = bool(self._v42_peer_confirmed
            or getattr(link, 'adp_seen', False) or getattr(link, 'peer_flag_fill', False)
            or (self._v42_adp_armed and getattr(detector, 'result', None) == 'v42'))
        return self._v42_peer_confirmed

    def _v42_note_retries(self, link) -> None:
        if link is not self._v42_retry_link:
            self._v42_retry_link, self._v42_retry_seen = link, 0
        expiries = getattr(link, 'stats', {}).get('t401_expiries', 0)
        ladder = self.__dict__.get('_call_ladder')
        if ladder is not None and expiries > self._v42_retry_seen:
            ladder.lapm_retries(expiries - self._v42_retry_seen,
                tx_line_bits=self._v42_bits, t401_expiries=expiries,
                protocol_state=link.state, episode=self._v42_establishment_episode)
        self._v42_retry_seen = expiries

    def _v42_unanswered_establishment(self, link) -> bool:
        """Protocol-owned exhaustion, not an extra retry count or wall timer."""
        phase = getattr(link, '_phase', None)
        passive_detection = not self._v42_calling and phase == 'detect'
        if (self.v42_mode != 'detect' or self._v42_ever_established
                or not self._v42_confirmed() or (phase != 'protocol' and not passive_detection)):
            return False
        if self._v42_establishment_request is not None:
            return True                      # owner has not completed physical recovery yet
        from v42_lapm import N400
        exhausted = (link.state == 'down' and getattr(link, '_tries', 0) > N400)
        # A passive answerer has no command retransmission timer of its own.
        expired = (not self._v42_calling and link.state in ('detect', 'idle')
                   and self._v42_bits > self._v42_establish_deadline)
        if not (exhausted or expired):
            return False
        if not self.v42_physical_establishment_recovery:
            self.v42_mode = 'lost'            # confirmed V.42 must never become raw data
            return True
        self._v42_request_physical_recovery(link, 'confirmed V.42 establishment unanswered')
        return True

    def _v42_request_physical_recovery(self, link, why, **more) -> None:
        from v42_lapm import N400
        effective = getattr(link, '_t401_effective_bits', None)
        self._v42_establishment_request = dict(why=why, episode=self._v42_establishment_episode,
            adp_seen=bool(getattr(link, 'adp_seen', False)),
            peer_flag_fill=bool(getattr(link, 'peer_flag_fill', False)),
            t401_expiries=link.stats.get('t401_expiries', 0),
            tries=getattr(link, '_tries', 0), n400=N400,
            t401_bits=effective() if callable(effective) else None,
            tx_line_bits=self._v42_bits, rx_frames=getattr(link, 'rx_frames_ok', 0),
            establishment_deadline_bits=self._v42_establish_deadline, **more)
        self._v42_establishment_taken = False
        link._event(why + '; requesting physical recovery')

    @staticmethod
    def _v42_frame_begun(link) -> bool:
        """A flag has come in, and neither seven ones nor an end of the frame since: it may be the peer's answer."""
        return bool(getattr(getattr(link, '_hdlc', None), 'active', False))

    def _v42_peer_answered(self, marks: bool) -> bool:
        """After an ADP or ``marks`` asked for a recovery, and before the owner began it, the peer has answered: a
        valid frame, or flags or text where there were marks."""
        link = self._v42
        return (getattr(link, 'rx_frames_ok', 0) > 0
                or marks and (getattr(link, 'peer_flag_fill', False) or self._v42_peer_text))

    def v42_take_establishment_recovery(self) -> dict | None:
        """One owner-side handoff per exhausted establishment episode, or earlier on what the peer sends."""
        with self._v42_lock:
            request = self._v42_establishment_request
            if request is None or self._v42_establishment_taken:
                return None
            marks = bool(request.get('peer_marks'))
            if marks or request.get('peer_adp_again'):
                if self._v42_peer_answered(marks):
                    self._v42_establishment_request = None
                    return None
                # A rate exchange restarts the establishment, and the peer is then judged afresh.
                if self.v42_rate_exchange_active() or marks and self._v42_frame_begun(self._v42):
                    return None
            self._v42_establishment_taken = True
            return dict(request)

    def v42_recover_establishment(self) -> bool:
        """Run only in the modulation owner, never from a transmit-bit callback."""
        evidence = self.v42_take_establishment_recovery()
        if evidence is None:
            return False
        reason = evidence.pop('why')
        self._ladder.establishment_recovery(reason, **evidence)
        self.request_retrain(reason)
        if getattr(self, '_phase', None) == 'failed':
            self.v42_mode = 'lost'
        return True

    def _v42_deaf_peer(self) -> bool:
        """A peer that agreed LAPM in V.8, idles in marks and has shown nothing yet that says it reads our data.

        KEEP 2026-12-30: our signal reached it 10 ms later from the middle of the training on. It still read our MP,
        but no data: only marks for 21 s, two rate changes of its own that did not help, then it hung up. We read it
        without an error, so nothing on our side asked for a retrain. An ADP is an answer to our ODP, so a peer that
        sent one has read us; this one never has. After one rate exchange, its or ours, a full retrain lets it learn
        our signal again; marks from a peer that has trained again are those of one without LAPM."""
        return (self._v42_peer_left is not None and self.v42_mode == 'detect' and self._v42_direct
                and not self._v42_ever_established and not self._v42_trained_again
                and self._v42_peer_left.get('kind') is None)

    def _v42_can_renegotiate(self) -> bool:
        """The modulation owner can run a physical rate renegotiation (V.34 11.6, else a retrain)."""
        return bool(self.v42_peer_left_renegotiation and self.v42_physical_establishment_recovery)

    def v42_rate_exchange_active(self) -> bool:
        """The owner's connected rate exchange is running (it restarts establishment when it completes)."""
        return False

    def v42_take_peer_left_recovery(self) -> dict | None:
        """One owner-side handoff of peer-idles-in-marks evidence (see _v42_check)."""
        with self._v42_lock:
            if self._v42_left_recovery is None or self._v42_left_recovery_taken:
                return None
            marks = self._v42_left_recovery.get('kind') != 'adp-again'
            if self._v42_peer_answered(marks):
                self._v42_left_recovery, self._v42_left_recovery_used = None, False
                return None
            if marks and self._v42_frame_begun(self._v42):
                return None
            self._v42_left_recovery_taken = True
            return dict(self._v42_left_recovery)

    def v42_recover_peer_left(self) -> bool:
        """Run only in the modulation owner: a connected rate exchange in which the peer restates what it can
        receive from us; a retrain when no exchange can start. Either restart re-arms establishment
        (v42_restart_establishment) and the evidence is then judged again; a second time it falls back."""
        evidence = self.v42_take_peer_left_recovery()
        if evidence is None:
            return False
        reason = ('the peer repeats its ADP, so it does not read us' if evidence.get('kind') == 'adp-again' else
                  ('ADP peer' if self._v42_confirmed() else 'far end')
                  + ' idles in marks while our establishment goes unanswered')
        if self.v42_rate_exchange_active():
            self._ev(f'{reason}: a rate exchange is already under way; it restarts establishment')
            return True
        try:
            self.request_rate_change()
            self._ev(f'{reason}: connected rate exchange so the peer can restate its receive rate')
        except (RuntimeError, ValueError) as exc:
            self._ev(f'{reason}: no connected rate exchange ({exc}); retraining')
            self.request_retrain(reason)
        if getattr(self, '_phase', None) == 'failed':
            self.v42_mode = 'lost'            # no physical recovery left: confirmed V.42 never becomes raw
        return True

    def _v42_established_receive_lost(self, link) -> str | None:
        """Established LAPM whose every received frame now fails its FCS: the receive path is lost, retrain.

        The never-a-valid-frame watch above does not cover an established link. At 9 % loss in 200 ms bursts a V.34
        retrain's phase-4 TRN was damaged, the caller's receiver came up degraded, and after 17 good I frames every
        frame from the answerer failed its FCS (87), the answerer's timer-recovery polls among them, so its frames
        stayed unacknowledged for the rest of the call (line simulator, seed 1, 2026-11-27). Frames still arriving,
        all damaged, for RX_LOST_T401 of the link's own T401 rounds of received bits is the trigger. A peer idling in
        flags sends no frames and so no FCS errors: it never triggers this. Nor does a burst that has passed: unbroken
        flags over RX_LOST_T401 maximum-length frames' worth of bits mean the receiver decodes again, however long an
        idle peer then takes to send a valid frame (Diamond Mine 2026-12-15: 5 damaged while the echo moved, then 3 s
        of clean flags and a needless retrain). A quiet time without damaged frames would not do: a peer whose window
        is full sends only its backed-off polls."""
        from v42_lapm import FRAME_OVERHEAD_OCTETS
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
        clean = getattr(getattr(link, "_hdlc", None), "continuous_flags", 0)       # 7 bits or more each
        if 7 * clean >= self.RX_LOST_T401 * (getattr(link, "rx_n401", 128) + FRAME_OVERHEAD_OCTETS) * 8:
            self._v42_good_mark = (ok, total, fcs)
            return None
        span, damaged = total - mark[1], fcs - mark[2]
        if t401 <= 0 or span < self.RX_LOST_T401 * t401 or damaged < self.RX_LOST_T401:
            return None
        self._v42_good_mark = (ok, total, fcs)          # once per episode
        return (f"receive path lost: every frame from the peer failed its FCS ({damaged}) and none was valid "
                f"for {span / max(1, link.rate):.1f} s ({self.RX_LOST_T401} T401 rounds) on an established link")

    def v42_unheard(self) -> str | None:
        """A reason to train again when the far end is read well but answers none of V.42's questions, else None; once until
        it answers, and no more than UNHEARD_TRAININGS times if no training helps.

        It does not read us then. After a gap of 0.2 to 0.4 s in the sound an original modem went on sending flags and read
        nothing for 23 s, until its own V.42 gave up and it hung up (2026-12-31). Our N400 rounds take minutes with their
        growing pauses. A question counts only if its answer cannot have been damaged on the way."""
        if not (getattr(self._v42, "_tries", 0) or self._v42_unheard_times or self._v42_questions is not None):
            return None                                         # nearly always; MNP has no _tries
        with self._v42_lock:
            link, seen = self._v42, self._v42_questions
            tries = getattr(link, "_tries", None)
            if self._v42_unheard_times and tries is not None and (
                    link.stats["wire_acked"] != self._v42_unheard_acked or not tries and link._t401_at is None):
                self._v42_unheard_times = 0                     # acknowledged or answered: it reads us
            if (not tries or self.v42_mode != "lapm" or link.state != "lapm" or link._renegotiation is not None
                    or self._v42_unheard_times >= self.UNHEARD_TRAININGS):
                self._v42_questions = None
                return None
            damaged = link.stats["fcs_errors"], link.stats["hdlc_bad"]
            if seen is None or seen["link"] is not link or tries < seen["asked"]:
                seen = self._v42_questions = dict(link=link, asked=0, ignored=0, hurt=False, damaged=damaged,
                                                  frames=link.rx_frames_ok, told=False)
            if damaged != seen["damaged"]:
                seen.update(damaged=damaged, hurt=True)
            if tries > seen["asked"]:
                seen.update(asked=tries, ignored=seen["ignored"] + (not seen["hurt"]), hurt=False)
            if (seen["told"] or tries < self.RX_LOST_T401 or seen["ignored"] < 2
                    or not (link.rx_frames_ok > seen["frames"] or link._hdlc.continuous_flags)):
                return None
            seen["told"] = True
            self._v42_unheard_times, self._v42_unheard_acked = self._v42_unheard_times + 1, link.stats["wire_acked"]
        return f"the far end is read well and left {tries} of our V.42 questions unanswered: it does not read us"

    # -- control -------------------------------------------------------------------
    # The policy asks from its own thread while the sender runs the same link's timers: each of these is one step
    # under the engine's lock, on the link the question was put to and no other.
    def v42_verify_connection(self, link, reverse_rate=None) -> float | None:
        with self._v42_lock:
            if link is None or link is not self._v42 or not hasattr(link, 'verify_connection'):
                return None
            return link.verify_connection(reverse_rate)

    def v42_verify_state(self, link) -> str | None:
        with self._v42_lock:
            return link.verify_state if link is not None and link is self._v42 else None

    def v42_cancel_verify(self, link) -> None:
        with self._v42_lock:
            if link is not None and link is self._v42:
                link.cancel_verify()

    def set_v42_rate(self, bit_rate: int) -> None:
        """Update the retained link after a retrain or a physical rate change, under its lock."""
        with self._v42_lock:
            link = self._v42
            if link is None:
                return
            # A new receiver: what the old one damaged says nothing about it. On an idle link no valid frame would
            # clear the watch, and the first bits after a retrain we had answered asked for another.
            self._v42_good_mark = None
            getattr(link, "line_began_again", lambda: None)()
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
        from v42_detect import AdpDetector

        with self._v42_lock:
            self._v42_ever_established = False
            self._v42_peer_confirmed = False
            self._v42_late_used = False                     # late LAPM entry after a raw fallback: once per call
            self._v42_late_disarmed = False                 # ... and only before raw DTE data is committed
            self._v42_late_sr = self._v42_late_run = self._v42_late_since = 0
            self._v42_late_pending = []
            self._v42_protocol = protocol
            self._v42_establish_arg = establish_seconds
            self._v42_detect_arg = detect_seconds          # before the extra allowance below is added
            self._v42_establishment_request = None
            self._v42_establishment_taken = False
            self._v42_establishment_episode = 0
            self._v42_est_window = None
            self._v42_peer_left = None
            self._v42_est_expiry_base = 0
            self._v42_adp_rx_index = None
            self._v42_restart_rx_index = None
            self._v42_direct_rx_index = 0
            self._v42_left_recovery = None
            self._v42_left_recovery_taken = False
            self._v42_left_recovery_used = False
            self._v42_trained_again = False
            self._v42_peer_text = False
            self._v42_adp_tail, self._v42_adp_run = '', None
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
                self._v42 = self._v42_new_link(calling_party, detect=detect, bit_rate=rate, frame_size=frame_size,
                                               window=window, compression=compression, t400=0.75 + extra,
                                               xid_fallback=xid_fallback, default_parameters=default_parameters)
                self._v42.detect_hold = self._v42_detect_hold
            self._v42_bits = 0
            self._v42_rx_chars = 0
            self._v42_rx_char_at = 0                        # our bit at which the last of them came
            self._v42_detect_tally = _StartStopTally()      # received bits of the detection phase,
            self._v42_detect_text = False                   # and whether they are text
            self._v42_unread = []      # from the first character after T400 on: for the terminal if there is no V.42
            self._v42_detect_deadline = int(detect_seconds * rate) if detect else 10 ** 9
            if establish_seconds is None:
                establish_seconds = self._v42_window_seconds()
            self._v42_establish_deadline = int((detect_seconds + establish_seconds) * rate)
            self._v42_direct = not detect
            self._v42_rx_seen = self._v42_rx_ones = 0       # received bits while no valid frame has arrived
            self._v42_rx_start_stop = _StartStopTally()     # the same bits, read as start-stop characters
            self._v42_rx_lost_t401 = 0                     # T401 expiries already accounted to an earlier episode
            self._v42_rx_total = 0                          # every received line bit (established-link watch)
            self._v42_questions, self._v42_unheard_times = None, 0      # what v42_unheard counts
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
        V42Link=_link_class()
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
                    left,waiting=count-len(bits),len(link._tx)
                    if waiting<left and link.queue_idle_flags(left-waiting):
                        self._v42_check()
                        waiting=left                        # at least
                    if waiting:
                        queued=link.take_queued_tx(left)
                        self._v42_bits+=len(queued)
                        bits+=queued
                        continue
                elif self.v42_mode not in ('lost','detect','lapm','recovering'):
                    bits.extend(self._plain_tx_bits(count-len(bits)))
                    continue
                bits.append(single())
                bits.extend(self._v42_same_answer(link,count-len(bits)))
        return bits

    def _v42_same_answer(self, link, limit: int) -> list[int]:
        """While the link is being established: the bits after one from ``v42_tx_bit`` that are waiting in the link
        already, or the flags it would send next. Nothing changes with them but the clocks, so ``_v42_check`` would find
        what it just found, until the time to establish runs out. Not while an ADP may still be read more leniently: that
        waits for its place in our ODP (``_v42_lenient_adp``)."""
        from v42_lapm import V42Link
        if (self.v42_mode != 'detect' or link is not self._v42 or type(link) is not V42Link or link.state != 'idle'
                or self._v42_adp_detector is not None and not (link.adp_seen or self._v42_direct)):
            return []
        if not (self._v42_calling and self._v42_confirmed()):
            limit = min(limit, int(self._v42_establish_deadline) - self._v42_bits)
        if not link._tx:
            link.queue_idle_flags(limit)
        bits = link.take_waiting(limit)
        self._v42_bits += len(bits)
        self._v42_arm_adp_detector()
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
                if (self.v42_mode == "detect" and getattr(link, "rx_frames_ok", 1) == 0
                        and (getattr(self, "_v42_direct", False)
                             or (getattr(link, "adp_seen", False) and getattr(link, "_phase", None) == "protocol"))):
                    # After an ADP, only protocol-phase bits: the ADP and the marks before it are not LAPM evidence.
                    bits = list(bits)
                    self._v42_rx_seen += len(bits)
                    self._v42_rx_ones += sum(bits)
                    self._v42_rx_start_stop.push(bits)
                if self.v42_mode == "detect" and not self._v42_direct and getattr(link, "_phase", None) == "detect":
                    bits = list(bits)
                    self._v42_listen(bits)
                elif self._v42_unread:
                    self._v42_unread = []                   # there is V.42: they were not for the terminal
                watched = (self.v42_mode == "detect" and self._v42_adp_detector is not None and self._v42_adp_armed)
                if type(link) is V42Link and getattr(link.rx_bit, '__func__', None) is V42Link.rx_bit:
                    if watched:
                        # Both look at the same characters while the link detects: at most one ends in zeros and the
                        # ones after them, so in parts like that each sees what the other has when it ends.
                        bits, at = dsp_native.as_bits(bits), 0
                        while at < len(bits):
                            end = len(bits)
                            if link._phase == "detect":
                                one = bits.find(1, at)
                                zero = bits.find(0, one) if one >= 0 else -1
                                end = zero if zero >= 0 else end
                            part = bits[at:end]
                            self._v42_adp_characters(part)
                            link.rx_bits(part)
                            at = end
                    else:
                        link.rx_bits(bits)
                else:
                    for bit in bits:
                        if watched:
                            self._v42_adp_characters([bit])
                        self._v42.rx_bit(bit)
                if self.v42_mode == "detect":
                    if self._v42_adp_rx_index is None and getattr(link, "adp_seen", False):
                        self._v42_adp_rx_index = self._v42_rx_total   # end of the group it was recognised in: late
                    self._v42_establishment_rx(link, bits)
                    self._v42_adp_again(link, bits)
                self._v42_check()
                return b""
            if self._v42_unread:
                bits, self._v42_unread = self._v42_unread + list(bits), []
            late = self._v42_late_flags(bits)
            if late is not None:
                return late
        return self._plain_rx_bits(bits)

    def _v42_adp_characters(self, bits) -> None:
        """The characters that end in ``bits``, for the lenient look for an ADP."""
        got = self._v42_adp_framer.push_with_gaps(bits)
        if not got:
            return
        # Only characters that cannot belong to an ADP mean the peer is talking without one.
        others = sum(1 for char, _gap in got if char not in _ADP_CHARACTERS)
        if others:
            self._v42_rx_chars += others
            self._v42_rx_char_at = self._v42_bits
        if self._v42_adp_trace_enabled:
            room = self.ADP_TRACE_LIMIT - len(self._v42_adp_trace_bytes)
            if room > 0:
                kept = got[:room]
                self._v42_adp_trace_bytes.extend(char for char, _gap in kept)
                self._v42_adp_trace_gaps.extend(gap for _char, gap in kept)
            if len(got) > room:
                self._v42_adp_trace_truncated = True
        for char, gap in got:                               # it only looks at the last four
            self._v42_adp_detector.feed(bytes((char,)), [gap])

    def v42_rx_groups(self, bits, ends) -> bytes:
        """``v42_rx_bits`` for every group of ``bits``, given where each of them ends; many at once where that gives the
        same."""
        out, at = b"", 0
        while at < len(bits):
            count, data = self.v42_rx_run(bits, at, ends)
            if not count:
                end = ends[bisect_right(ends, at)]
                count, data = end - at, self.v42_rx_bits(list(bits[at:end]))
            out += data
            at += count
        return out

    def v42_rx_run(self, bits, start: int, group):
        """As many of ``bits`` from ``start`` on as can be taken at once with the same result as ``v42_rx_bits`` for
        every group of them (``group``: how many bits each has, or where each ends): (how many, application bytes). None where they have to come group by group."""
        V42Link = _link_class()
        with self._v42_lock:
            link, count = self._v42, len(bits) - start
            if (self.v42_mode == 'lapm' and type(link) is V42Link and link.state == 'lapm'
                    and getattr(link.rx_bit, '__func__', None) is V42Link.rx_bit):
                count = link.rx_run(bits, start, group) - start
                self._v42_rx_total = getattr(self, "_v42_rx_total", 0) + count
                self._v42_check()
                return count, b""
        if self.v42_mode == 'off':
            return count, self.v42_rx_bits(bits[start:])
        return 0, b""

    def _v42_listen(self, bits) -> None:
        """Received bits while we wait for an ADP: are they text, and which are for the terminal if none comes?"""
        tally = self._v42_detect_tally
        frames = tally.frames
        first = tally.push(bits)
        if self._v42_unread:
            self._v42_unread += bits
        elif first is not None and self._v42_bits > self._v42_detect_deadline:
            self._v42_unread = [1] + bits[first:]
        if self._v42_rx_chars and not self._v42_detect_text and tally.frames != frames:
            self._v42_detect_text = tally.run_z() >= self.START_STOP_Z

    # Back-to-back HDLC flags that send a caller which fell back to start-stop data into LAPM after all.
    LATE_PEER_FLAG_FILL = 16

    def _plain_after_training(self, sent: PlainBits, framer: _Framer | None = None) -> bytes:
        """Start-stop data goes on after a training: both directions with a whole character. Returns what had come whole
        before it and was still held back; it goes to the DTE ahead of all that follows."""
        came = b""
        with self._v42_lock:
            sent.whole_character()
            if framer is not None:
                if self.v42_mode == "failed":
                    # The watch for late flags may hold the end of a character that came whole.
                    held = self._v42_unread + self._v42_late_pending
                    self.v42_rx_discard()
                    came = self._plain_rx_bits(held)
                framer.buf.clear()
        return came

    def v42_rx_discard(self) -> None:
        """The engine discarded its received start-stop data (a retrain's holdback, a new deframer): drop the line
        bits the late-LAPM watch was holding too, so they cannot come out as characters after the retrain."""
        lock = getattr(self, "_v42_lock", None)
        if lock is None:
            return                                          # the layer is not set up yet: nothing is held
        with lock:
            self._v42_late_pending, self._v42_unread = [], []
            self._v42_late_sr = self._v42_late_run = self._v42_late_since = 0

    def _v42_late_flags(self, bits) -> bytes | None:
        """Caller in non-error-correcting fallback: does the peer now idle in back-to-back HDLC flags?

        A V.42 answerer that never answered our ODP can still enter its protocol phase later and wait in flags for our
        XID/SABME (Heights BBS 2026-12-20: marks through our whole detection window, a V.22 bis retrain, then flags).
        Read as start-stop data its flags are a screen of '?' (0x3F). Start-stop framing cannot produce three
        back-to-back flags: two need a start bit 7 bits into the pair (an 0x7E character after one ending in five
        ones), and a third would need the next start bit 8 bits on, where the start bits are 10 apart. On 16 of them,
        once per call, begin LAPM's protocol phase directly, as the detection phase does when it sees the same fill.

        Only for a V.42 (LAPM) start, and only while no raw DTE data has been committed to the line: bytes already
        queued as start-stop characters cannot be carried into LAPM.

        Returns the start-stop data for the DTE, or None where this does not apply. From the second back-to-back flag
        on, line bits are held back from the start-stop decoder: released to it when the run breaks, discarded when it
        reaches 16. Data before the fill always reaches the DTE, and at most the fill's first two flags (a character or
        two) reach the DTE as start-stop data. Ordinary data is not delayed (one flag pattern is in every '?'), except
        that an 0x7E after a character ending in five ones (0xF8-0xFB) waits for the next 9 bits."""
        if (self.v42_mode != "failed" or not getattr(self, "_v42_calling", False) or self._v42_ever_established
                or self._v42_late_used or self._v42_late_disarmed or self._v42_protocol != "lapm"
                or getattr(self, "_v42_params", None) is None):
            if self._v42_late_pending:
                bits, self._v42_late_pending = self._v42_late_pending + list(bits), []
                return self._plain_rx_bits(bits)
            return None
        sr, run, since = self._v42_late_sr, self._v42_late_run, self._v42_late_since
        pending = self._v42_late_pending
        if run < 2 and not pending and len(bits):
            line = bytes(map(bool, bits))
            seen = _LAST_BITS[sr] + line
            if b"\0\1\1\1\1\1\1\0" not in seen[1:]:            # no flag ends here: all of it is start-stop data
                since += len(line)
                self._v42_late_sr, self._v42_late_since = _BITS_NUMBER[seen[-8:]], since
                self._v42_late_run = 0 if since > 8 else run
                return self._plain_rx_bits(list(line))
        release = []
        for i, bit in enumerate(bits):
            pending.append(1 if bit else 0)
            sr = ((sr << 1) | (1 if bit else 0)) & 0xFF
            since += 1
            if sr == 0x7E:
                run = run + 1 if since == 8 else 1
                since = 0
            elif since > 8:
                run = 0
            if run >= self.LATE_PEER_FLAG_FILL:
                # pending holds only the fill after its second flag; everything before was released
                out = self._plain_rx_bits(release) if release else b""
                old = self._v42
                note = getattr(old, "_event", None)
                if note is not None:
                    note(f"peer idles in V.42 flags after our non-error-correcting fallback ({run} back-to-back): "
                         f"beginning the LAPM protocol phase")
                rate, frame_size, window, compression, xid_fallback = self._v42_params
                self.start_v42(True, self._v42_detect_arg, rate=rate, frame_size=frame_size, window=window,
                               detect=False, establish_seconds=self._v42_establish_arg,
                               compression=compression, xid_fallback=xid_fallback,
                               compression_recovery=self._v42_compression_recovery,
                               default_parameters=getattr(old, "_default_parameters", None))
                self._v42_late_used = True
                self._v42.rx_bits(list(bits[i + 1:]))
                self._v42_check()
                return out
            if run < 2:
                release.extend(pending)                     # start-stop data can hold one or two flags: no wait
                pending.clear()
        self._v42_late_sr, self._v42_late_run, self._v42_late_since = sr, run, since
        return self._plain_rx_bits(release) if release else b""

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
            if data and self.v42_mode == "failed":
                self._v42_late_disarmed = True              # raw DTE data on the line: no late LAPM entry
            self._plain_feed_bytes(data)

    def v42_read(self) -> bytes:
        if self._v42_steady is not None and not (self._v42_rx or self._v42._out):
            return b""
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
        if (getattr(self._v42, "_renegotiation", None) is None          # that is busy on its own account; asked first,
                and getattr(self._v42, "_local_busy", busy) == busy):   # as the audio thread can end it in between
            return                              # told for every packet; nothing new, or no link to tell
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
                started = self._v42.release(ending=True)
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
        if not getattr(self._v42, "_break_events", None):
            return []                           # asked twice for every packet: no lock for what is nearly always empty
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
        steady = self._v42_steady
        if steady is not None:
            stats = link.stats
            if (steady[0] is link and state == "lapm" == self.v42_mode and stats['t401_expiries'] == steady[1]
                    and stats.get('srtt_ms') == steady[2] and not (self._v42_hold or link._compression_error)):
                return
            self._v42_steady = None
        self._v42_note_retries(link)
        srtt_ms = getattr(link, "stats", {}).get("srtt_ms") if self.call_measurements is not None else None
        if srtt_ms and srtt_ms != getattr(self, "_v42_noted_srtt_ms", None):
            self._v42_noted_srtt_ms = srtt_ms
            self._v42_note_link_rtt()
        if state == "lapm":
            self._v42_ever_established = True
            self._v42_establishment_request = None
            self._v42_establishment_taken = False
        deaf = self._v42_deaf_peer()
        if deaf and (self._v42_left_recovery_used or self._v42_establishment_episode):
            evidence, self._v42_peer_left = self._v42_peer_left, None
            self._v42_request_physical_recovery(
                link, 'far end still idles in marks after a rate exchange, so it does not read us',
                peer_marks=True, ones=evidence['ones'], rx_bits=evidence['rx_bits'])
            return
        if (self._v42_peer_left is not None and self.v42_mode == 'detect'
                and not self._v42_ever_established and not self._v42_left_recovery_used
                and self._v42_peer_left.get('kind') != 'start-stop'
                and (deaf or not self._v42_direct or self._v42_peer_left.get('kind') == 'adp-again')
                and self._v42_can_renegotiate()):
            # Marks are what a V.42 peer that left LAPM sends, and also what one that cannot decode our frames
            # idles in (Party Bowl 2026-12-12: ADP, then marks; our XID unanswered; its next MP asked us to drop
            # caller-to-answerer from 33600 to 28800). Once per call, let the peer restate the rate it can receive
            # from us (V.34 11.6) before deciding it has left; the restarted establishment is judged afresh.
            evidence = self._v42_peer_left
            self._v42_peer_left = None
            self._v42_left_recovery_used = True
            self._v42_left_recovery = dict(evidence)
            self._v42_left_recovery_taken = False
            again = evidence.get('kind') == 'adp-again'
            if again:
                link._event('the peer repeats its ADP although our flags have reached it: it does not read us; '
                            'asking it to restate its receive rate')
            else:
                link._event(f"{'far end' if deaf else 'ADP peer'} idles in marks: {evidence['ones']:.3f} ones over "
                            f"{evidence['rx_bits']} received bits while our establishment goes unanswered; asking the "
                            f"peer to restate its receive rate before any non-error-correcting fallback")
            ladder = self.__dict__.get('_call_ladder')
            if ladder is not None:
                ladder.record('renegotiate', 'peer repeats its ADP' if again else
                              'far end idles in marks' if deaf else 'ADP peer idles in marks',
                              action='rate exchange' if again else 'rate exchange before fallback', **evidence)
            return
        if (self._v42_peer_left is not None and self.v42_mode == 'detect'
                and not self._v42_ever_established):
            evidence = self._v42_peer_left
            if evidence.get('kind') == 'start-stop':
                link._event(f"ADP peer left V.42: start-stop characters, {evidence['framed']} of "
                            f"{evidence['frames']} frames with a valid stop bit ({evidence['z']} sigma above noise) "
                            f"over {evidence['rx_bits']} received bits after {evidence['tries']} T401 round(s) "
                            f"unanswered; falling back to non-error-correcting operation")
            else:
                link._event(f"peer left V.42: {evidence['ones']:.3f} ones over {evidence['rx_bits']} received "
                            f"bits (above the LAPM maximum {self.LAPM_MAX_ONES:.3f}) after {evidence['tries']} "
                            f"T401 round(s) unanswered; falling back to non-error-correcting operation")
            ladder = self.__dict__.get('_call_ladder')
            if ladder is not None:
                ladder.record('renegotiate', 'ADP peer left V.42', action='non-error-correcting fallback',
                              **evidence)
            self._v42_fallback()
            return
        if self._v42_unanswered_establishment(link):
            return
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
            if type(link) is _link_class():
                self._v42_steady = link, link.stats['t401_expiries'], link.stats.get('srtt_ms')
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
            # ADP or qualified flag fill confirms V.42. Raw data cannot recover
            # that peer; let N400 and the owning physical layer decide.
            peer_lapm = self._v42_confirmed()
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
        """T400, judged on evidence: once the peer has sent text, T400 decides as V.42 says. While it has sent only
        marks, its ADP may still be crossing a long round trip that nothing measured (V.22), so keep listening up to
        the outer round-trip bound before falling back."""
        return self._v42_bits > self._v42_detect_deadline and not self._v42_detect_hold()

    def _v42_detect_hold(self) -> bool:
        """True while a caller's peer has sent only marks and one more round trip has not passed: the measured one
        (covering its estimate error), or the outer bound where nothing measured it (V.22).

        A few characters among the marks are not text yet: a far end that begins its own data phase later than we did
        can put wrong bits on the line there, and its ADP comes after them (TuxedoCat 2026-12-30: 60 ms of wrong bits
        1.0 s after we began, the ADP 0.3 s later). T400 runs once more from the last of them, up to the outer bound,
        and without what the round trip added: our ODPs are there already. Text ends the wait at once."""
        if not self._v42_calling or self._v42_detect_text:
            return False
        rate, deadline = self._v42_params[0], self._v42_detect_deadline
        if self._v42_rx_chars:
            return self._v42_bits <= min(self._v42_rx_char_at + int(self._v42_detect_arg * rate),
                                         deadline + int(self.V42_SILENT_DETECT_BOUND_S * rate))
        rtt = self._v42_measured_rtt()
        seconds = min(self.V42_SILENT_DETECT_BOUND_S, rtt) if rtt else self.V42_SILENT_DETECT_BOUND_S
        return self._v42_bits <= deadline + int(seconds * rate)

    def v42_restart_establishment(self, *, trained: bool = False) -> bool:
        """Retry LAPM establishment after a physical-layer rate change, with a fresh N400 count and deadline.

        ``trained``: after a full retrain, whoever asked for it. The peer has learned our signal again in it, so marks
        after that are no reason for another one (_v42_deaf_peer), whatever it sent before."""
        with self._v42_lock:
            if trained:
                self._v42_trained_again, self._v42_peer_text = True, False
            link = self._v42
            if link is None or self.v42_mode != "detect":
                return False
            self._v42_unread = []                           # it may end in the middle of a character
            self._v42_rx_chars = 0                          # a few of them were the old stream's trouble; text was text
            self._v42_detect_tally.reset(marked=True)       # the first 0 of the new one begins a character
            # A new physical stream: what the old one brought says nothing about it (v42_receive_lost).
            self._v42_rx_seen = self._v42_rx_ones = 0
            self._v42_rx_start_stop.reset()
            self._v42_rx_lost_t401 = getattr(link, 'stats', {}).get('t401_expiries', 0)
            restart = getattr(link, "restart_establishment", None)
            if restart is None:
                return False
            restarted = (restart(physical_recovery=True)
                         if self.v42_physical_establishment_recovery else restart())
            if not restarted:
                return False
            self._v42_establishment_request = None
            self._v42_establishment_taken = False
            self._v42_establishment_episode += 1
            # A new physical stream: judge the peer afresh, from this episode's first T401 round.
            self._v42_est_window = None
            self._v42_peer_left = None
            self._v42_est_expiry_base = link.stats.get('t401_expiries', 0)
            self._v42_restart_rx_index = self._v42_rx_total
            self._v42_left_recovery = None
            self._v42_left_recovery_taken = False
            self._v42_adp_tail, self._v42_adp_run = '', None
            self._v42_establish_deadline = max(self._v42_establish_deadline,
                                               self._v42_bits + int(self._v42_window_seconds() * self._v42_params[0]))
            return True

    def _v42_restart_link(self, *, calling: bool) -> None:
        """Re-arm LAPM after orderly release, retaining the physical carrier."""
        rate = self._v42_params[0]
        self._v42 = self._v42_replacement_link(calling)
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
        rate = self._v42_params[0]
        self._v42 = self._v42_replacement_link(self._v42_calling)
        self._v42_direct = True
        self._v42_direct_rx_index = self._v42_rx_total   # the ADPs until now answered our ODP, not these flags
        self._v42_adp_tail, self._v42_adp_run = '', None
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
        # An orderly DISC on an established link may explicitly return to
        # raw mode. It is not failed initial establishment or a new CONNECT.
        # A confirmed V.42 peer gets no raw data, unless its own line shows it has left LAPM (_v42_peer_left).
        if not self._v42_ever_established and self._v42_confirmed() and self._v42_peer_left is None:
            self.v42_mode = 'lost'
            return
        self.v42_mode = "failed"
        if getattr(self._v42, "adp_refused", False):
            self._v42_unread = []                           # it was that ADP
        self._plain_feed_marks(24)               # let the peer's async receiver resync
        held, self._v42_hold = bytes(self._v42_hold), bytearray()
        if held:
            self._v42_late_disarmed = True                  # raw DTE data on the line: no late LAPM entry
            self._plain_feed_bytes(held)

    # -- defaults an engine overrides ---------------------------------------------------------
    def _plain_tx_bit(self) -> int:
        return 1

    def _plain_tx_bits(self, count: int) -> list[int]:
        return [self._plain_tx_bit() for _ in range(count)]

    def _plain_feed_bytes(self, data: bytes) -> None:
        raise NotImplementedError

    def _plain_feed_marks(self, n: int) -> None:
        raise NotImplementedError

    def _plain_rx_bits(self, bits) -> bytes:
        raise NotImplementedError
