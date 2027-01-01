"""V.34 answer-modem start-up and data mode (ITU-T V.34 11.2.1.2, 11.3.1.2, 11.4.1.2), the mirror of v34_call.V34Caller.

Streaming at 8 kHz like the caller: ``tx(n)`` / ``rx(x)``, events logged as (sample, text). The clock starts when V.8
has finished (CJ received); ``V34Answerer`` itself starts with the 75 ms silence that ends phase 1.

  silence75 -> INFO0a (repeat only for recovery) -> tone A -> A reversal -> (caller's B reversal) -> A reversal
  -> L1 L2 -> tone B heard -> A, A reversal, silence -> (caller's L1 L2) -> tone A -> INFO1c in -> INFO1a -> phase 3
  (S S-bar PP TRN J; caller's S->S-bar ends our J) -> read the caller's PP TRN J -> S S-bar TRN MP ... E B1 data.
"""

from __future__ import annotations

import pcm_slip
import copy
import math
import os
import threading
import time

import numpy as np
import v34_rate_select
from v34_transport import mark_lost, register_concealed_ranges
from v34_echo import FarEchoCanceller

import dsp_native
import v34_data
import v34_receive
import v34_datarx
import v34_carrier
import v34_evidence
import v34_info as vi
import v34_negotiation
import v34_mp
import v34_native
import v34_rx
import v34_tx
from v34_startup_work import SpareTime
from v34_streaming import KeptAudio
import v34_viterbi
from v34_call import (FS, WIN, l1_onset_by_spectrum, P4_MP_BURNIN_SYMBOLS, V34_DATA_RX_SYMBOL_BUDGET, RxPace, follow_echo_in_phase4, _trn_rate_ready, mp_acknowledged, p4_stall_reason, e_overdue, V34Caller, ArraySrc, Silence, ToneSrc, _QamSrc,
                     analyze_probe, freq_offset_units, offset_units, probe_echo_tones, probe_echo_window, probing_signal,
                     received_offset_hz)

# How long to hunt for the caller's L1 before giving up and proceeding anyway. The call modem sends
# L1 10 ms after its tone B phase reversal (11.2.1.1.6), so this is generous by two orders of
# magnitude; it exists only so a probing signal we cannot recognise cannot stall phase 2 forever.
PROBE_WAIT = 0.45
# The call modem's 40 +/- 1 ms response interval is specified at the line
# terminals.  The answer modem's RTD estimate is diagnostic, not a precise
# lower bound: the two modem clock/detector estimates can differ by a packet
# interval on VoIP.  Use the earliest standards-permitted local interval as a
# stale-event cutoff; the following L1/L2 probe confirms that a fresh response
# followed it.
_B_REV_MIN_AFTER_A3_S = 0.039
P4_ANSWER_TRN_INITIAL_SYMBOLS = 1500
P4_ANSWER_TRN_FILL_SYMBOLS = 128


def _comb_onset(seg: np.ndarray, block: int = 40) -> int | None:
    """Offset of the caller's L1 inside ``seg``, by a rise in power or by its spectrum.

    Returns None when nothing comb-like is present. A modest power step is tried first, at a threshold real
    peers actually meet.
    """
    n = len(seg)
    if n < block * 4:
        return None
    x = seg.astype(float)
    # 1) a level rise, as the original detector looked for, but with a threshold real peers meet
    pw = np.convolve(x ** 2, np.ones(block) / block, mode="valid")
    base = float(np.median(pw[:block])) if len(pw) > block else 0.0
    if base > 0:
        for k in range(block, len(pw) - block, block):
            if pw[k:k + block].mean() > base * 1.30:
                return int(k)
    # 2) the comb by spectrum: a line that cuts the band's edges can make L1 weaker than tone B, not stronger
    return l1_onset_by_spectrum(x)


class ToneASrc:
    """Tone A (2400 Hz, 1 dB below nominal) plus the 1800 Hz guard tone at nominal power; reversal flips only A."""

    def __init__(self, amp: float):
        self.a = ToneSrc(2400.0, amp * 10 ** (-1 / 20))
        self.g = ToneSrc(1800.0, amp)
        self.guard = True

    def read(self, n: int) -> np.ndarray:
        return self.a.read(n) + (self.g.read(n) if self.guard else 0.0)

    def reverse(self) -> None:
        self.a.reverse()


class ToneTracker:
    """Coherent windows of the received audio at ``freq`` Hz: steady tone and phase reversals (to the sample)."""

    def __init__(self, freq: float):
        self.f = freq
        self.w: list[complex] = []
        self.coh: list[float] = []
        self.lvl: list[float] = []
        self.reversals: list[float] = []
        self.cessations: list[float] = []
        self.done = 0

    def steady(self, j: int) -> bool:
        return j >= 0 and self.coh[j] > 0.45 and self.lvl[j] > 60

    def feed(self, rx: np.ndarray) -> None:
        total = len(rx) // WIN
        k = np.arange(WIN)
        while self.done < total:
            i = self.done * WIN
            z = rx[i:i + WIN] * np.exp(-2j * math.pi * self.f * (i + k) / FS)
            self.w.append(z.sum())
            self.coh.append(abs(z.sum()) / (np.abs(z).sum() + 1e-9))
            self.lvl.append(float(np.abs(z).sum() / WIN))
            self.done += 1
            self._detect(rx)

    def steady_for(self, windows: int) -> bool:
        j = self.done - 1
        return j >= windows and all(self.steady(m) for m in range(j - windows + 1, j + 1))

    def _cessation_sample(self, rx: np.ndarray, j: int) -> int | None:
        """Sample at which a previously steady tone stopped, on a 2 ms magnitude grid."""
        sub = 16                                              # 2 ms at 8 kHz
        steady = max(self.lvl[m] for m in range(j - 12, j - 2))
        if steady <= 0:
            return None
        k = np.arange(sub)
        lo = max(0, (j - 2) * WIN)
        hi = min(len(rx), (j + 1) * WIN)
        last_hi = first_lo = None
        for i in range(lo, hi - sub, sub):
            seg = rx[i:i + sub]
            mag = abs((seg * np.exp(-2j * math.pi * self.f * (i + k) / FS)).sum()) / sub
            if mag > 0.5 * steady:
                last_hi = i
            elif last_hi is not None:
                first_lo = i
                break
        if last_hi is None or first_lo is None:
            return None
        return (last_hi + first_lo) // 2

    def _detect(self, rx: np.ndarray) -> None:
        j = self.done - 1
        if j < 12:
            return
        if self.reversals and (j - 1) * WIN - self.reversals[-1] < 400:
            return
        if all(self.steady(m) for m in range(j - 11, j - 1)):
            if self.steady(j) and self.steady(j - 2) and (self.w[j] * np.conj(self.w[j - 2])).real < 0:
                i0 = (j - 2) * WIN
                n = 3 * WIN
                tt = i0 + np.arange(n)
                x = rx[i0:i0 + n]
                c = np.cos(2 * math.pi * self.f * tt / FS)
                sn = np.sin(2 * math.pi * self.f * tt / FS)
                best, at = None, WIN
                for s in range(WIN - 4, 2 * WIN + 5):
                    sg = np.where(np.arange(n) < s, 1.0, -1.0)
                    m = np.stack([sg * c, sg * sn], axis=1)
                    coef = np.linalg.lstsq(m, x, rcond=None)[0]
                    err = float(np.sum((x - m @ coef) ** 2))
                    if best is None or err < best:
                        best, at = err, s
                self.reversals.append(float(i0 + at))
                return
        # Keep loss of carrier separate: cessation alone does not prove a phase reversal.
        if all(self.steady(m) for m in range(j - 12, j - 2)) and not self.steady(j - 1) and not self.steady(j):
            at = self._cessation_sample(rx, j)
            if at is not None:
                self.cessations.append(float(at))


class V34Answerer:
    def __init__(self, rms: float = v34_tx.NOMINAL_TX_RMS, info0: dict | None = None, log=None, symbol_rates=None, data_rate: int = 4800, min_data_rate: int = 2400):
        self.rms = self._nominal_rms = rms
        self.amp = rms * math.sqrt(2)
        self.data_rate = data_rate
        self._data_rate_initial = data_rate
        self._min_data_rate = min_data_rate
        self._local_mp = v34_negotiation.offer(data_rate, minimum=min_data_rate)
        self.negotiated = None
        self.ans_rate = data_rate                            # initial transmit rate ceiling
        self.rx_rate = 0                                     # negotiated call->answer rate; 0 until MP lands
        # Phase-4 training constellation, latched when phase 4 starts (see _start_phase4).  A snapshot rather
        # than a property of data_rate: the MP exchange may lower data_rate, but the training signals already
        # on the wire stay on the constellation J announced.
        self._p4_c = v34_tx.constellation_for_rate(data_rate)
        self._rx_p4_c = self._p4_c
        self._rx_p4_c_offer = self._rx_p4_c                  # what J asks for when the line allows it
        self.symbol_rates = v34_negotiation.symbol_rates_for(self._local_mp['mask'], symbol_rates)
        self.t = 0
        self.rx_t = 0
        self._rx_media_anchor: tuple[int, float] | None = None
        self._tx_media_anchor: tuple[int, float] | None = None
        self._first_b_reversal_media_time: float | None = None
        self._retrain_first_b_retries = 0                   # 11.2.2.2.2: a missed first B reversal reconditions twice before the call fails
        self.events: list[tuple[int, str]] = []
        self._log = log
        self._info0 = info0 or dict(v34_negotiation.INFO0)
        self.stage = "silence75"
        self._queue: list = []
        self._src = Silence(int(0.075 * FS))
        self._actions: list = []
        self._rx = np.zeros(0)
        self._kept_audio = KeptAudio()
        # the far-end hybrid's echo of our own signal, cancelled once our probe has shown the path (v34_echo)
        self._ec = FarEchoCanceller() if os.environ.get('V34_ECHO_CANCEL', '1') != '0' else None
        if self._ec is not None:
            self._ec.log = self._ev
        self.lost_too_long = False
        self._freeze = None
        if os.environ.get('V34_FREEZE_GUARD') == '1':
            from v34_freeze_guard import FreezeGuard
            self._freeze = FreezeGuard()
        self.tone_b = ToneTracker(1200.0)
        self.bit_source = None
        self.bit_sink = None
        self.info0c: dict | None = None
        self.info1c: dict | None = None
        self._info_checked = 0
        self._probe_work = None                       # what INFO1a needs of both probes, done while waiting for INFO1c
        self._info0c_at = None                        # rx position of the INFO0c frame already answered
        self._info0c_rep_checked = 0
        # Pre-Phase-2 receive history from the chain (prime_info0c_history).
        self._pre_rx = None
        self._pre_rx_at = 0
        # 11.2.2.2.4: rx sample where Tone B ended our L2 (11.2.1.2.6), and the Phase 2 retrains it has started.
        self._tone_b_626_rx: int | None = None
        self._info0a_end_rx: int | None = None        # rx sample when our latest INFO0a finished (repeat window)
        self._info0a_sent = 0                           # INFO0a frames sent; only the first goes without bit 28
        self._phase2_retrains = 0
        self._no_symbol_rate_at: int | None = None          # the ranging whose INFO1c ruled out every symbol rate
        self.a_rev1_t: int | None = None
        self._wait_b_rev_rx_after: int | None = None
        self.rtd_samples: int | None = None
        self.l1_start: int | None = None
        self.probe_result: dict | None = None
        self.mp_call: dict | None = None
        self._mp_ack = 0
        self._mp_ack_sent = False
        self._mp_ack_frames = 0
        self._p4_mp_ready = False
        self._p4_trn_sc = None
        self._p4_trn_symbols_queued = 0
        self._p4_trn_symbol_limit = 0
        self.e_sent = False
        self.rx_bytes = bytearray()
        self._app = bytearray()
        self._app_bits: list[int] = []
        self._rx_state = None
        self._rx_b1 = None
        self._p3 = None
        self._p4rcv = None
        self._trn_measured = {}                              # as in V34Caller
        self._b1_shortfall = 1.0
        self._concealed = []                                 # (start sample, length) of concealed rx audio
        self._jp_scan = None
        # What the caller's phase 3 told us, learned in _p3_poll just before _start_phase4: the abs/diff
        # split (TRN end) and the J pattern, which together are what the J' search needs.
        self.call_trn_len = 0
        self.call_j_pattern = v34_tx.j_pattern_name(data_rate)
        self._p3_last = 0
        self._t_a = None
        self._tracking_packet_poll = os.environ.get('V34_TRACKING_PACKET_POLL') == '1'
        self._rx_pace = RxPace()
        self._connected_rate_enabled = os.environ.get('V34_CONNECTED_RATE') == '1'
        self._tx_lock = threading.RLock()
        if self._tracking_packet_poll:
            self._ev('packet polling enabled for acquired answerer phase-four tracking')

    def respond_to_retrain(self, info0c):
        """Fresh-core V.34 11.5.2.2 response, retaining INFO0 capabilities.

        Do not send V.8 or INFO0a again: 70 ms silence then tone A, followed
        by the ordinary 11.2.1.2.3 reversal/ranging path.
        """
        self.info0c = dict(info0c)
        self._info0c_acked = False
        self._info0a_sent = max(1, self._info0a_sent)  # INFO0a here only answers INFO0c (11.8.2): acknowledged
        # Retained capabilities came from an earlier core, not an INFO0 frame
        # in this core's PCM coordinates. Enable detection of new repetitions.
        self._info0c_at = -FS
        self._retrain_first_b_retries = 0
        self.stage = "retrain_silence"
        self._play(Silence())
        def tone_a():
            self._play(ToneASrc(self.amp))
            self._t_a = self.t
            self.stage = "toneA"
            self._ev("retrain: 70 ms silence sent, tone A")
        self._at(self.t+int(.070*FS), tone_a)

    def begin_retrain(self, info0c):
        """Initiate 11.5.2.1 on a fresh core with retained capabilities."""
        self.respond_to_retrain(info0c)

    # -- scheduling (same as the caller) ------------------------------------------------------------------
    def _ev(self, text: str) -> None:
        self.events.append((self.rx_t, text))
        from v34_evidence import semantic
        semantic(self, text)
        if self._log:
            self._log(f"[{self.rx_t / FS:7.3f}s] {text}")

    def _play(self, src, then=None) -> None:
        self._src = src
        self._queue = list(then or [])

    def _at(self, tx_sample: int, fn) -> None:
        self._actions.append((tx_sample, fn))
        self._actions.sort(key=lambda a: a[0])

    def set_rx_media_deadline(self, deadline: float) -> None:
        """Anchor the next received sample to its RTP playout time."""
        self._rx_media_anchor = (self.rx_t, float(deadline))

    def set_tx_media_deadline(self, deadline: float) -> None:
        """Anchor the next generated sample to its RTP media deadline."""
        self._tx_media_anchor = (self.t, float(deadline))

    def _rx_sample_media_time(self, sample: int) -> float | None:
        if self._rx_media_anchor is None:
            return None
        origin, deadline = self._rx_media_anchor
        return deadline + (int(sample) - origin) / FS

    def _tx_sample_for_media_time(self, media_time: float) -> int | None:
        if self._tx_media_anchor is None:
            return None
        origin, deadline = self._tx_media_anchor
        return origin + int(round((float(media_time) - deadline) * FS))

    def _tx_sample_media_time(self, sample: int) -> float | None:
        if self._tx_media_anchor is None:
            return None
        origin, deadline = self._tx_media_anchor
        return deadline + (int(sample) - origin) / FS

    def tx(self, n: int) -> np.ndarray:
        if self._connected_rate_enabled:
            with self._tx_lock:
                out = self._tx_locked(n)
        else:
            out = self._tx_locked(n)
        if self._ec is not None:
            self._ec.push_tx(out)
        return out

    def _tx_locked(self, n: int) -> np.ndarray:
        out, need = [], n
        while need > 0:
            if self._actions and self._actions[0][0] <= self.t:
                _, fn = self._actions.pop(0)
                fn()
                continue
            limit = need if not self._actions else min(need, self._actions[0][0] - self.t)
            chunk = self._src.read(limit)
            if len(chunk) < limit:
                if self._queue:
                    self._src = self._queue.pop(0)
                    if len(chunk):
                        out.append(chunk)
                        self.t += len(chunk)
                        need -= len(chunk)
                    continue
                chunk = np.concatenate([chunk, np.zeros(limit - len(chunk))])
            out.append(chunk)
            self.t += limit
            need -= limit
        return out[0] if len(out) == 1 else np.concatenate(out) if out else np.zeros(0)

    def note_concealed(self, start: int, n: int) -> None:
        from v34_transport import note_concealed
        note_concealed(self,start,n)
        self._concealed.append((int(start), int(n)))
        del self._concealed[:-256]
        v34_datarx.mark_data_state_gap(self,start,n)

    def _freeze_hold(self) -> None:
        """Hold or release equaliser adaptation as the freeze guard asks (the equaliser's own freeze: taps, carrier and timing coast)."""
        p4 = getattr(self, '_p4rcv', None)
        eq = getattr(p4, 'eq', None)
        if eq is None:
            return
        if self._freeze.holding:
            if not getattr(self, '_freeze_held', False):
                self._freeze_saved_adapt, self._freeze_held = eq.adapt, True
            eq.adapt = False
        elif getattr(self, '_freeze_held', False):
            eq.adapt, self._freeze_held = self._freeze_saved_adapt, False

    def rx(self, x) -> None:
        started = time.perf_counter()
        x = np.asarray(x, dtype=float)
        self._rx_pace.arrived(len(x))
        if self._ec is not None:
            x = self._ec.process(x, self.rx_t, data=self if getattr(self, "_rx_state", None) is not None else None)
        if self._freeze is not None and getattr(self, '_rx_state', None) is not None:
            x = self._freeze.filter(x, self.rx_t)
            event, self._freeze.pending_event = self._freeze.pending_event, None
            if event is not None:
                self._ev('carrier stream lost: repeated or all-zero audio replaced by silence, adaptation held' if event[0] == 'start'
                         else f'carrier stream resumed after {event[1]} lost blocks')
            self._freeze_hold()
            if (not self.lost_too_long and self._freeze.run_samples and self._freeze.run_samples
                    >= float(os.environ.get('V34_FREEZE_LIMIT_S', '1.0')) * FS):
                self.lost_too_long = True
                self._ev(f'carrier stream lost for more than {os.environ.get("V34_FREEZE_LIMIT_S", "1.0")} s: this data link is gone')
        if getattr(self, '_rx_state', None) is not None:
            v34_carrier.watch(self, x)          # receiver-owned carrier presence (v34_carrier)
        elif self.stage == 'data':
            v34_carrier.reference(self, x)      # the peer's E/B1, received before data: the qualified baseline
        self._rx = self._kept_audio.followed_by(self._rx, x)
        self.rx_t += len(x)
        if getattr(self,'_rx_state',None) is None and getattr(self, '_connected_rate', None) is None:
            self.tone_b.feed(self._rx)
        self._step()
        if self.stage == "wait_info1c":
            self._read_probes_ahead(len(x) / FS, time.perf_counter() - started)

    # -- phase 2 ----------------------------------------------------------------------------------------------
    def _info0a_ack(self) -> int:
        """Bit 28 of the INFO0a about to be sent.

        The first INFO0a carries 0 (11.2.1.2.1) even when INFO0c is already known from the handoff history; only an
        INFO0a answering INFO0c (11.2.2.2.1 recovery, 11.8.2 in a retrain) acknowledges it. A SmartLink caller that got
        an acknowledging first INFO0a took it as error recovery and restarted Phase 1 (2026-11-23).
        """
        return 1 if self.info0c is not None and self._info0a_sent else 0

    def _send_info0a(self) -> None:
        bits = vi.build_info0(**{**self._info0, "ack": self._info0a_ack()})
        self._info0a_sent += 1
        from v34_evidence import info_tx
        info_tx(self, bits)
        sig = vi.InfoModulator("answer", amplitude=self.amp, guard=True).modulate(bits, tail_bits=0)
        self._play(ArraySrc(sig))

    def prime_info0c_history(self, x, *, rx_at: int) -> bool:
        """Decode an INFO0c the caller sent before this core existed.

        V.8 can report completion after the caller has already begun INFO0c (it starts right after its CJ and 75 ms
        of silence). That frame is in the chain's pre-Phase-2 receive history, not in this core's buffer, and missing
        it made us take the caller's Tone B for a lost INFO0c and repeat INFO0a (11.2.2.2.1) until a reference
        SmartLink caller went into its own error recovery and the two looped (2026-11-22). The history is decoded
        in place, positioned ``rx_at`` samples before this core's receive origin; rx_t is not advanced, so round-trip
        timing is unchanged. Our first INFO0a still carries bit 28 = 0 (11.2.1.2.1, see _info0a_ack).
        """
        x = np.asarray(x, dtype=float)
        if self.info0c is not None or not len(x):
            return False
        # Kept either way: an INFO0c straddling the handoff is only whole across history and live audio.
        self._pre_rx, self._pre_rx_at = x, int(rx_at)
        frames = __import__("v34_evidence").info_decoder(self, "call", rx_at).decode(x, "info0")
        if not frames:
            return False
        frame = max(frames, key=lambda f: f["_bit_index"])
        self.info0c = frame
        self._info0c_at = int(rx_at) + (frame["_bit_index"] + frame["_phase"] / 8) * FS / vi.BAUD
        self._ev(f"INFO0c received before Phase 2 began (V.8 handoff history, ack {frame['ack']})")
        return True

    def _try_info0c(self) -> None:
        if self.rx_t < int(0.14 * FS) or self.rx_t - self._info_checked < FS // 50:
            return
        self._info_checked = self.rx_t
        lo = max(0, self.rx_t - int(1.5 * FS))
        buf, base = self._rx[lo:], lo
        if self._pre_rx is not None and lo == 0:
            buf, base = np.concatenate([self._pre_rx, self._rx]), self._pre_rx_at   # a frame across the handoff
        got = __import__("v34_evidence").info_decoder(self, "call", base).decode(buf, "info0")
        if got:
            self.info0c = got[-1]
            self._info0c_at = base + (self.info0c["_bit_index"] + self.info0c["_phase"] / 8) * FS / vi.BAUD
            self._ev(f"INFO0c received (ack {self.info0c['ack']})")

    def _info0c_repeated(self) -> bool:
        """V.34 11.2.2.2.1: a repeated INFO0c means the caller did not get our INFO0a, so repeat INFO0a.

        Only before the first Tone B reversal (the rule applies in 11.2.1.2.2-.4), once per distinct repeat, and not
        for the INFO0c already answered. V34_INFO0_RECOVERY=0 disables it.
        """
        if os.environ.get("V34_INFO0_RECOVERY", "1") == "0" or self._info0c_at is None:
            return False
        if self.rx_t < int(0.14 * FS) or self.rx_t - self._info0c_rep_checked < FS // 50:
            return False
        self._info0c_rep_checked = self.rx_t
        lo = max(0, self.rx_t - int(1.0 * FS))
        for frame in sorted(__import__("v34_evidence").info_decoder(self, "call", lo).decode(self._rx[lo:], "info0"), key=lambda f: f["_bit_index"]):
            at = lo + (frame["_bit_index"] + frame["_phase"] / 8) * FS / vi.BAUD
            if at > self._info0c_at + 0.2 * FS and at > self._info0c_repeat_after():
                self._info0c_at = at
                self.info0c = frame
                if frame["ack"]:
                    # It has our INFO0a and waits for tone A. One more INFO0a, which some callers need, and then
                    # tone A stays on: others repeat this one until they hear it, and got INFO0a every time.
                    if self._info0c_acked:
                        continue
                    self._info0c_acked = True
                self._ev("repeated INFO0c received (11.2.2.2.1)")
                return True
        return False

    _info0c_acked = False                                     # a repeated INFO0c that has our INFO0a was answered

    INFO0_FRAME_SAMPLES = int(49 * FS / vi.BAUD)              # one INFO0 frame at 600 bit/s, about 82 ms

    def _info0c_repeat_after(self) -> float:
        """Earliest start of an INFO0c that answers our latest INFO0a rather than one already in flight.

        A caller that receives INFO0a completes its current INFO0c before Tone B (11.2.2.1.1, 11.8.1). That frame
        started before our INFO0a could reach it, so it is not a repeat: only a frame starting after our INFO0a end
        plus a round trip (measured when known) and one frame of decoding is. Answering the in-flight frame sent a
        second INFO0a, which a SmartLink caller took as repeated and restarted on, in a loop (2026-11-23).
        """
        if self._info0a_end_rx is None:
            return float("-inf")
        return self._info0a_end_rx + (self.rtd_samples or 0) + self.INFO0_FRAME_SAMPLES

    def _tone_b_detected(self) -> bool:
        """Tone B, not a DPSK INFO frame on the same 1200 Hz carrier: steady (no reversal) for one INFO0 frame time.

        An INFO frame's fill and sync put reversals inside any 82 ms, while its zero runs pass a 30 ms steadiness
        test. On a first pass INFO0c is decoded before Tone B matters; in a retrain the capabilities are already
        known, and a caller's INFO1c read as Tone B gave a first reversal and a 0 ms round trip (2026-11-23).
        """
        return self.tone_b.steady_for(-(-self.INFO0_FRAME_SAMPLES // WIN))

    def _first_a_reversal_samples(self) -> int:
        """Tone A before its first reversal: V.34 sets only a 50 ms minimum (11.2.1.2.3), but the caller must decode
        our INFO0a and then lock to Tone A before it can track a reversal. With INFO0c known at once (the handoff
        history), a reversal 60-80 ms after INFO0a was missed by a SmartLink caller, which answered our second
        reversal instead, doubled the round-trip estimate, and fell into error recovery; ~180 ms worked (2026-11-22).
        Two INFO0 frame times (~164 ms) of Tone A, tied to the INFO0 signalling just sent."""
        return max(int(0.050 * FS), 2 * self.INFO0_FRAME_SAMPLES)

    def _repeat_info0a_now(self) -> bool:
        """11.2.2.2.1: a repeated INFO0c gets INFO0a again, once per distinct repeat (bit 28 set once INFO0c is
        known). A SmartLink caller sends one more INFO0c after receiving INFO0a and needs that second INFO0a; it
        only fell into error recovery when the INFO0a came back to back seven times, because its first INFO0c was
        lost at the V.8 handoff (now decoded from the handoff history), 2026-11-22."""
        if self.info0c is None or not self._info0c_repeated():
            return False
        self._ev("repeating INFO0a for the repeated INFO0c (11.2.2.2.1)")
        return True

    def _step(self) -> None:
        st = self.stage
        if st == "silence75" and self._src.done:
            self.stage = "info0a"
            self._send_info0a()
        elif st == "info0a":
            self._try_info0c()
            if self._src.done:
                self._play(ToneASrc(self.amp))
                self._t_a = self.t
                self._info0a_end_rx = self.rx_t
                self.tone_b.reversals.clear()
                self.stage = "toneA"
                self._ev("INFO0a sent: tone A")
        elif st == "toneA":
            # Duplex 11.2.1.2.3: initiate A reversal after >=50 ms of A.
            # A repeated INFO0c can restart INFO0a/Tone A while the caller's
            # response to our previous A reversal is already in flight. The
            # detector may recognize that B reversal in the same RX block
            # which reaches this transition. Consume it against the previous
            # A timestamp before the normal A-reversal path clears the history.
            if (self.a_rev1_t is not None and self._a_rev1_rx is not None
                    and self.tone_b.reversals
                    and self.t >= self._t_a + int(0.050 * FS)):
                self._accept_first_b_reversal(int(self.tone_b.reversals[0]))
                return
            if self.info0c is None:
                self._try_info0c()
                if self.info0c is None and self._tone_b_detected():
                    # 11.2.2.2.1: recover a lost INFO0c by repeating INFO0a.
                    # The caller then returns INFO0c with its acknowledgement set.
                    self.stage = "info0a"
                    self._send_info0a()
                    return
            if self._repeat_info0a_now():
                self.stage = "info0a"
                self._send_info0a()
                return
            if (self.info0c is not None and self._tone_b_detected()
                    and self.t >= self._t_a + self._first_a_reversal_samples()):
                self.tone_b.reversals.clear()
                self._src.reverse()
                self.a_rev1_t = self.t
                self._a_rev1_rx = self.rx_t
                self.stage = "wait_first_b"
                self._ev("first tone A phase reversal sent; waiting for B reversal")
        elif st == "wait_first_b":
            if not self.tone_b.reversals and self._repeat_info0a_now():
                self.stage = "info0a"
                self._send_info0a()
                return
            if self.tone_b.reversals:
                self._accept_first_b_reversal(int(self.tone_b.reversals[0]))
            elif self.rx_t - self._a_rev1_rx >= 2 * FS:
                if (hasattr(self, '_retrain_first_b_retries')
                        and self._retrain_first_b_retries < 2):
                    # 11.2.2.2.2 requires detecting B again and returning to
                    # 11.2.1.2.3, not abandoning the call after a lost reversal.
                    self._retrain_first_b_retries += 1
                    self.tone_b.reversals.clear()
                    self._t_a = self.t
                    self.stage = "toneA"
                    self._ev("first B reversal timeout: reconditioning for tone B (11.2.2.2.2)")
                else:
                    self.failed_reason = "first B reversal timeout"
                    self.stage = "failed"
        elif st == "l_tx":
            self._l_tx_poll()
        elif st in ("wait_b_rev", "probe_rx", "wait_info1c") and self._info1c_overdue():
            if st == "wait_info1c":
                self._try_info1c(now=True)                 # one that arrived since the last look counts
            if self.info1c is None and self.stage != "failed":
                self._phase2_retrain()
        elif st == "wait_b_rev":
            self._wait_b_rev()
        elif st == "probe_rx":
            self._probe_rx()
        elif st == "wait_info1c":
            self._try_info1c()
        elif st == "info1a_tx" and self._src.done and not self._queue:
            self._start_phase3()
        elif st == "v90_v34_fallback_silence" and self._src.done:
            self._start_phase3()
        elif st == "p3_tx":
            self._p3_poll()
        elif st in ("p4", "data"):
            self._p4_poll()

    PHASE2_RETRAINS = 3                                       # answerer-initiated Phase 2 retrains before the call fails

    def _info1c_overdue(self) -> bool:
        """11.2.2.2.4: no INFO1c within 2000 ms plus two round trip delays of the Tone B detected in 11.2.1.2.6."""
        if self._tone_b_626_rx is None or self.info1c is not None:
            return False
        return self.rx_t - self._tone_b_626_rx > 2 * FS + 2 * (self.rtd_samples or 0)

    def _phase2_retrain(self) -> None:
        """Initiate the 11.5.2.1 retrain that 11.2.2.2.4 calls for, with the INFO0c capabilities already received.

        Without it a caller that restarts Phase 2 after our L2 left us silent until it hung up: a SmartLink caller
        sends INFO0c again at that point on a clean first pass ("Repeated info0 is detected", the same against
        dialup.world's answerer, which recovered this way), and our own caller retrains with Tone B when it misses
        the Tone A after L2 (11.2.2.1.5). 11.5.2.1 sends 70 ms of silence and Tone A; an INFO0c heard then is
        answered with INFO0a carrying the acknowledgement (11.8.2), Tone B leads to the 11.2.1.2.3 reversal.
        """
        if self._phase2_retrains >= self.PHASE2_RETRAINS:
            self.failed_reason = "no INFO1c after Phase 2 retrains"
            self.stage = "failed"
            return
        self._phase2_retrains += 1
        self._ev(f"no INFO1c within 2000 ms + 2 RTD of tone B (11.2.2.2.4): initiating retrain "
                 f"{self._phase2_retrains} (11.5.2.1)")
        self._actions.clear()
        self._tone_b_626_rx = None
        self.a_rev1_t = None
        self._a_rev1_rx = None
        self._wait_b_rev_rx_after = None
        self.l1_start = None
        self.probe_result = None
        self.tone_b.reversals.clear()
        self.respond_to_retrain(self.info0c or {})

    def _accept_first_b_reversal(self, t_brev: int) -> None:
        """Use the first B phase reversal, including one completed during INFO0 recovery."""
        detected_at = self._rx_sample_media_time(t_brev)
        self._first_b_reversal_media_time = detected_at
        sent_a_at = (self._tx_sample_media_time(self.a_rev1_t)
                     if self.a_rev1_t is not None else None)
        if detected_at is not None and sent_a_at is not None:
            self.rtd_samples = max(0, int(round(
                (detected_at - sent_a_at - 0.040) * FS)))
        else:
            self.rtd_samples = max(0, t_brev - self._a_rev1_rx - int(0.040 * FS))
        tx_due = (self._tx_sample_for_media_time(detected_at + 0.040)
                  if detected_at is not None else None)
        if tx_due is None:
            # Legacy sample-domain mapping assumes receive and transmit sample
            # origins advance together. RTP media anchors remove that
            # assumption when the transport provides both timelines.
            delay = max(0, t_brev + int(0.040 * FS) - self.rx_t)
            tx_due = self.t + delay
        self._at(max(self.t, tx_due), self._second_a_reversal)
        self.stage = "a_rev1"
        self.tone_b.reversals.clear()
        self._ev(f"round trip delay estimate {self.rtd_samples / FS * 1000:.1f} ms")

    def _second_a_reversal(self) -> None:
        self._src.reverse()
        self._at(self.t + int(0.010 * FS), self._start_l)
        tx_media_time = self._tx_sample_media_time(self.t)
        if tx_media_time is not None and self._first_b_reversal_media_time is not None:
            interval_ms = (tx_media_time - self._first_b_reversal_media_time) * 1000.0
            self._ev(f"second tone A phase reversal sent; RTP media interval {interval_ms:.3f} ms after B reversal")
        else:
            self._ev("second tone A phase reversal sent")

    def _start_l(self) -> None:
        l1 = probing_signal(0.160, self.rms * 2.0)
        l2 = probing_signal(0.550 + (self.rtd_samples or 0) / FS, self.rms)
        self._play(ArraySrc(l1), [ArraySrc(l2), Silence()])
        self.stage = "l_tx"
        self._l_t0 = self.t
        self._l_rx0 = self.rx_t                           # the same instant on our receive counter
        self.tone_b.reversals.clear()
        self._ev("L1 then L2 started")

    def _l_tx_poll(self) -> None:
        l2_start = self._l_t0 + int(0.160 * FS)
        if self.t < l2_start + int(0.1 * FS):
            return
        if self.tone_b.steady_for(8):
            self._ev("tone B heard: ending L2, A, A reversal")
            self._l2_end_t = self.t
            self._tone_b_626_rx = self.rx_t
            tone = ToneASrc(self.amp)
            self._play(tone)
            self._at(self.t + int(0.050 * FS), self._a_rev3)
            self.stage = "wait_b_rev"
            self.tone_b.reversals.clear()
        elif self.t >= l2_start + int(0.900 * FS) + (self.rtd_samples or 0):
            # 11.2.2.2.3 says 600 ms; the rest is for tone B's packets to come late. Without this, both ends wait for ever.
            self._ev("no tone B after our L2 (11.2.2.2.3): tone A, and the ranging again")
            self._play(ToneASrc(self.amp))
            self._t_a = self.t
            self.a_rev1_t = self._a_rev1_rx = None
            self.tone_b.reversals.clear()
            self.stage = "toneA"

    def _a_rev3(self) -> None:
        self._src.reverse()
        # 11.2.1.2.6 conditions the receiver for the caller's next Tone-B
        # reversal only after this reversal is sent. Tone-B tracking continues
        # while we transmit A/L2, so a delayed earlier reversal can still be in
        # the history when this state begins. The caller's 40 +/- 1 ms interval
        # is specified at line terminals (11.2.1.1.6); RTD is not an exact
        # lower bound, so reject only reversals earlier than the minimum legal
        # interval after our A3.
        self._wait_b_rev_rx_after = (
            self.rx_t + int(_B_REV_MIN_AFTER_A3_S * FS)
        )
        self._at(self.t + int(0.010 * FS), lambda: self._play(Silence()))
        self._ev("third tone A phase reversal sent, then silence")

    def _wait_b_rev(self) -> None:
        eligible = [
            reversal for reversal in self.tone_b.reversals
            if self._wait_b_rev_rx_after is None
            or reversal >= self._wait_b_rev_rx_after
        ]
        if eligible and self.rx_t > eligible[-1] + int(0.04 * FS):
            self.probe_start = int(eligible[-1])
            self.stage = "probe_rx"
            self._ev("caller's tone B reversal: expecting L1/L2")

    def _probe_rx(self) -> None:
        """Find the caller's L1, but never let a missing L1 deadlock the call.

        L1 is the 21-tone comb of 10.1.2.4 Table 17 on a 150 Hz grid, while the caller is on a single
        1200 Hz tone B, so the comb separates from tone B by *spectrum* even when its level barely
        moves. That matters because the original test -- short-term power exceeding 2x the tone B
        background -- never fires against real peers: across the corpus the measured step is only
        1.1-1.8x, well under the 2x asked for, let alone the 6 dB (4x) 10.1.2.4 specifies. A real
        PSTN compresses a 21-tone comb hard against a single tone, so the power ratio is not a
        reliable cue and the comb/B-tone ratio is used instead.

        If nothing looks like an L1 within PROBE_WAIT we give up on measuring the channel and proceed
        anyway. 11.2.1.2.8 proceeds to tone A and waits for INFO1c, so a probing signal we
        failed to recognise must cost us a channel measurement (and therefore a lower offered rate,
        via the snr fallback in _send_info1a) rather than the whole call.
        """
        t0 = self.probe_start
        if self.l1_start is None:
            hi = min(len(self._rx), t0 + int(0.15 * FS))
            seg = self._rx[t0:hi]
            if len(seg) >= int(0.15 * FS):
                hit = _comb_onset(seg)
                if hit is not None:
                    self.l1_start = t0 + int(hit)
                    self._ev(f"caller's L1 detected at sample {self.l1_start} "
                             f"(+{hit / FS * 1000:.0f} ms)")
            if self.l1_start is None:
                if self.rx_t < t0 + int(PROBE_WAIT * FS):
                    return
                self._ev(f"no caller L1 within {PROBE_WAIT * 1000:.0f} ms; proceeding with a "
                         f"conservative rate")
                self._goto_wait_info1c()
                return
        l2_start = self.l1_start + int(0.160 * FS)
        if self.rx_t >= l2_start + int(0.30 * FS):
            self.l2 = self._rx[l2_start + int(0.03 * FS):l2_start + int(0.30 * FS)]
            self.probe_result = analyze_probe(self.l2)
            self._ev(f"probe analysis: {self.probe_result}")
            self._goto_wait_info1c()

    def _transmit_level(self, reduction_db: int = 0) -> None:
        """Transmit this far below the nominal level (V.34 10.1.2), whatever a training before asked for."""
        self.rms = self._nominal_rms / 10 ** (reduction_db / 20.0)
        self.amp = self.rms * math.sqrt(2)

    def _goto_wait_info1c(self) -> None:
        self._play(ToneASrc(self.amp))
        self.stage = "wait_info1c"
        self._info_checked = self.rx_t
        self._probe_work = None

    def _try_info1c(self, now: bool = False) -> None:
        if not now and self.rx_t - self._info_checked < FS // 5:
            return
        self._info_checked = self.rx_t
        lo = max(0, self.rx_t - int(1.2 * FS))
        got = __import__("v34_evidence").info_decoder(self, "call", lo).decode(self._rx[lo:], "info1c")
        if not got:
            return
        if self._no_symbol_rate(got[-1]["blocks"]):
            return
        self.info1c = got[-1]
        self._ev(f"INFO1c received: {[b for b in self.info1c['blocks']]}")
        # INFO1c bits 12:14 are "Minimum power reduction to be implemented by the answer modem
        # transmitter" -- they command *our* transmit level, the mirror of the INFO1a field the
        # caller applies. We parsed power_min and then ignored it, so we transmitted at nominal while
        # the caller had asked us to come down. 10.1.2: phase-3 signals use the negotiated power
        # level.
        #
        # power_min only: power_extra is what the caller's *receiver* can tolerate on top, so using it
        # as a further instruction would be second-guessing the peer with its own number.
        red_db = max(0, min(7, int(self.info1c.get("power_min", 0) or 0)))
        self._transmit_level(red_db)
        if red_db:
            self._ev(f"INFO1c requests {red_db} dB transmit power reduction; applied")
        self._send_info1a()

    @property
    def freq_offset_units(self) -> int:
        probe = getattr(self, "probe_result", None) or {}
        if "freq_offset_hz" in probe:                      # analyze_probe has measured it, on the same L2
            return offset_units(probe["freq_offset_hz"])
        return freq_offset_units(getattr(self, "l2", None))

    def _echo_end(self):
        """The receive sample up to which the echo of our probe is alone on the line; None when we don't know."""
        rtd, l2_end = getattr(self, "rtd_samples", None), getattr(self, "_l2_end_t", None)
        ends = [x for x in (getattr(self, "l1_start", None) and self.l1_start - int(0.02 * FS),
                            l2_end is not None and rtd is not None and l2_end + rtd) if x]
        return min(ends) if ends else None

    def _echo_search(self, end):
        """Where the far echo path shows in the echo of our probe (the caller is quiet then), for the canceller's
        ``fit_steps``: the receive samples, the delays, and what it says in the log. None without a canceller."""
        rtd, rx0 = getattr(self, "rtd_samples", None), getattr(self, "_l_rx0", None)
        if self._ec is None or rtd is None or rx0 is None:
            return None
        off = self._l_t0 - rx0                             # transmit counter minus receive counter
        hint = rtd - off                                   # receive index of an echo = transmit index + delay
        # (rtd has 40 ms taken off for the far modem turning round; the echo does not wait for it, so the search
        # runs 100 ms either side)
        step = rx0 + int(0.160 * FS)                       # our L1 -> L2 step on the receive counter
        lo = step + rtd - int(0.10 * FS) - int(0.160 * FS)      # samples before the step at every delay searched
        hi = min(int(end), self.rx_t) if end else self.rx_t
        if getattr(self, "_l2_end_t", None) is not None:
            hi = min(hi, self._l2_end_t - off + rtd)       # the echo of our L2 stops there
        return (lo, hi, hint - int(0.10 * FS), hint + int(0.10 * FS),
                f"window rx {lo}..{hi} (L at rx {rx0}, rtd {rtd}, tx-rx {off})")

    def _probe_steps(self, end):
        """What the two probes say of the way to us, in steps: the far echo path from the echo of ours, and what the line
        carries at each symbol rate from the caller's, with what our canceller will leave of that echo. Returns the
        path found (``FarEchoCanceller.fit_steps``) with its line for the log, the probe and the rates."""
        fit = echo = place = None
        if getattr(self, "_l_t0", None) is not None:
            rtd, step = getattr(self, "rtd_samples", None), self._l_t0 + int(0.160 * FS)
            place = self._echo_search(end)
            seg = probe_echo_window(self._rx, step, rtd, end)
            if place is not None:
                fit = yield from self._ec.fit_steps(*place[:4], (self._l_t0, getattr(self, "_l2_end_t", None) or self.t), step)
                if seg is not None and fit.get("worth"):
                    first = int(step + rtd + 0.05 * FS)    # of seg
                    start = max(first, place[0])
                    seg = np.concatenate([seg[:start - first], self._ec.residual(start, first + len(seg), fit)])
            echo = probe_echo_tones(seg) if seg is not None else None
            yield
        probe = v34_rate_select.with_echo(self.probe_result, echo)
        own = yield from v34_rate_select.project_steps(probe, self.symbol_rates)
        return fit, place and place[4], probe, own

    def _read_probes_ahead(self, packet_seconds, service_seconds) -> None:
        """INFO1a has to follow INFO1c at once, and in one packet its preparation took two to four packets' time. All it
        needs but INFO1c is known before: do that in the time the packets leave."""
        if self._probe_work is None:
            end = self._echo_end()
            if end is None or getattr(self, "_l2_end_t", None) is None or self.rx_t < end:
                return
            place = self._echo_search(end) if getattr(self, "_l_t0", None) is not None else None
            if place is not None and self._ec.sent_until < self._ec.samples_needed(*place[:4]):
                return
            self._probe_work = SpareTime(self._probe_steps(end))
        self._probe_work.after(packet_seconds, service_seconds)

    def _no_symbol_rate(self, blocks) -> bool:
        """Whether this INFO1c says that the caller can use no symbol rate at all: INFO1a can only choose one it offers.

        Our probe may have been hit on its way. Without an INFO1a, and with our tone A going on, the caller starts the
        ranging again (11.2.2.1.6), or we do (11.2.2.2.4), and measures anew. If it reads the same then, there is no V.34 on
        this line and the start-up ends."""
        if any(b["max_rate"] > 0 for b in blocks):
            return False
        before, self._no_symbol_rate_at = self._no_symbol_rate_at, self._tone_b_626_rx
        if before is None:
            self._ev("INFO1c: the caller can use no symbol rate; it has to measure again")
        elif before != self._tone_b_626_rx:
            self.failure_kind = "unsupported-symbol-rate"
            self.failed_reason = "the caller can use no symbol rate (INFO1c), measured twice"
            self.stage = "failed"
            self._ev("FAILED: " + self.failed_reason)
        return True

    def _send_info1a(self) -> None:
        blocks = self.info1c["blocks"]
        v34_negotiation.limit_to_peer(self, self.info0c)
        nominal = (2400, 2743, 2800, 3000, 3200, 3429)
        # INFO1c says what the caller can receive at each symbol rate; our own analysis of its probe says what we
        # can. One symbol rate both ways: the highest rate both directions can carry.
        work, self._probe_work = self._probe_work, None
        fit, place, probe, own = (work or SpareTime(self._probe_steps(self._echo_end()))).finish()
        if fit is not None:
            self._ev(f"far-echo canceller: {self._ec.take(fit)} {place}")
        if probe is not self.probe_result:
            self._ev(f"echo of our probe: {probe.get('echo_note')}")
        best = v34_rate_select.choose(blocks, own, self.symbol_rates)
        offered = [i for i, b in enumerate(blocks) if b["max_rate"] > 0]
        ours = [i for i in offered if self.symbol_rates is None or nominal[i] in self.symbol_rates]
        if best is None:                                  # nothing works both ways: the widest the caller offered
            best = ours[-1] if ours else 0
        self._ev(f"symbol rate choice: caller can receive {[b['max_rate'] for b in blocks]}, "
                 f"we can receive {[b['max_rate'] for b in own]} -> {nominal[best]} baud")
        exist = v34_negotiation.rates_at(v34_tx.SYMBOL_RATES[best], v34_negotiation.current_offer(self)['mask'])
        if not exist or not ours:
            # INFO1a may only name a symbol rate the caller's INFO1c offers (its bits 34:36), and one that has our rates
            self.failure_kind = "unsupported-symbol-rate"
            self.failed_reason = (f"the caller can use {[nominal[i] for i in offered]} baud and up to "
                                  f"{v34_negotiation.peer_top(self.info0c) * 2400} bit/s; we are limited to "
                                  f"{self._min_data_rate}-{self._data_rate_initial} bit/s at {self.symbol_rates or 'any'} baud")
            self.stage = "failed"
            self._ev("FAILED: " + self.failed_reason)
            return
        blk = blocks[best]
        self.sym_ans = self.sym_call = best
        self.call_baud = self.ans_baud = v34_tx.SYMBOL_RATES[best]
        self.ans_fc = v34_tx.CARRIERS[nominal[best]][blk["hi_carrier"]]            # the caller asked for this carrier
        hi_call = own[best]["hi_carrier"] if nominal[best] != 3429 else 1         # our receive carrier choice
        self.call_fc = v34_tx.CARRIERS[nominal[best]][hi_call] + received_offset_hz(getattr(self, "probe_result", None))
        max_rate = max(1, min(14, own[best]["max_rate"] or 1, self.data_rate // 2400))
        max_rate = max(exist[0], min(max_rate, exist[-1]))      # INFO1a names a rate of this symbol rate (Table 8)
        cap = v34_rate_select.receive_cap(probe, best, self.symbol_rates)
        if cap:
            # our MP says the fastest we can receive, from our analysis of the caller's probe
            self._local_mp = v34_rate_select.cap_mp(self._local_mp, "answer", cap)
            if getattr(self, "_retrain_local_mp", None) is not None:
                self._retrain_local_mp = v34_rate_select.cap_mp(self._retrain_local_mp, "answer", cap)
        self.ans_rate = 2400 * max_rate                 # bit/s we will send at; picks the phase-3 J pattern
        info = vi.build_info1a(preemph=0, max_rate=max_rate, sym_ans=best, sym_call=best, hi_carrier=hi_call,
                               freq_offset=self.freq_offset_units)
        from v34_evidence import info_tx
        info_tx(self, info)
        sig = vi.InfoModulator("answer", amplitude=self.amp, guard=True).modulate(info, tail_bits=2)
        self._play(ArraySrc(sig), [Silence(int(0.070 * FS))])
        self.stage = "info1a_tx"
        self._ev(f"INFO1a sent: {nominal[best]} baud, ans carrier {self.ans_fc:.1f}, call carrier {self.call_fc:.1f}")

    def begin_v90_v34_fallback(self, info1d: dict, symbol_rate_index: int) -> None:
        """Enter V.34 answer-side Phase 3 after V.90 INFO1a selected V.34.

        V.90 §9.2.2.1.9 has already supplied the mode-selection INFO1a, so
        sending another V.34 INFO1a here would duplicate the negotiation. Seed
        the chosen V.34 profile from the received INFO1d and begin the answer
        Phase 3 sequence after its required 70 ms silence.
        """
        if self.stage != "silence75" or self.t != 0 or self.rx_t != 0:
            raise RuntimeError("V.34 fallback must be selected before the answerer starts")
        if not isinstance(info1d, dict) or len(info1d.get("blocks", ())) != 6:
            raise ValueError("V.34 fallback requires a six-block INFO1d profile")
        if isinstance(symbol_rate_index, bool) or symbol_rate_index not in range(6):
            raise ValueError("V.34 fallback symbol-rate index must be in 0..5")
        nominal = (2400, 2743, 2800, 3000, 3200, 3429)
        block = dict(info1d["blocks"][symbol_rate_index])
        if int(block.get("max_rate", 0)) <= 0:
            raise ValueError("V.34 fallback selected an unoffered INFO1d block")
        if not v34_negotiation.rates_at(v34_tx.SYMBOL_RATES[symbol_rate_index], v34_negotiation.current_offer(self)["mask"]):
            raise ValueError(f"V.34 fallback selected {nominal[symbol_rate_index]} baud, which has none of our rates")
        self.info1c = dict(info1d)
        self.sym_ans = self.sym_call = int(symbol_rate_index)
        self.call_baud = self.ans_baud = v34_tx.SYMBOL_RATES[symbol_rate_index]
        self.ans_fc = v34_tx.CARRIERS[nominal[symbol_rate_index]][int(block.get("hi_carrier", 0))]
        hi_call = 1 if nominal[symbol_rate_index] == 3429 else 0
        self.call_fc = (v34_tx.CARRIERS[nominal[symbol_rate_index]][hi_call]
                        + received_offset_hz(getattr(self, "probe_result", None)))
        if self.probe_result is None:
            # The V.90 L2 probe has already informed the received INFO1d
            # profile; do not invent a second quality estimate here.
            self.probe_result = {"snr_db": 30.0}
        self.ans_rate = min(
            2400 * int(block["max_rate"]), self.data_rate)
        self._play(Silence(int(0.070 * FS)))
        self.stage = "v90_v34_fallback_silence"
        self._ev(f"V.90 selected V.34: answer Phase 3 starts at {nominal[symbol_rate_index]} baud after 70 ms silence")

    # -- phase 3 ----------------------------------------------------------------------------------------------
    def _start_phase3(self) -> None:
        self._qam = v34_tx.StreamQam(self.ans_baud, self.ans_fc, self.rms).follow(lambda: self.t)
        from v34_preemphasis import PreEmphasis
        index = self.info1c["blocks"][self.sym_ans].get("preemph", 0) if self.info1c else 0
        self._qam.preemphasis = PreEmphasis(self.ans_baud, self.ans_fc, index)
        trn, sc = v34_tx.trn_symbols(3000, "answer")
        last_i = v34_tx.trn_last_rotation(trn, 4)
        self._j_sc, self._j_z = sc, last_i
        self._unit_states: list = []
        self._qam.push(np.concatenate([v34_tx.s_signal(128), v34_tx.s_signal(16, True),
                                       v34_tx.pp_signal() * math.sqrt(2), trn]))
        self._qam.fill = self._fill_j
        self._play(_QamSrc(self._qam))
        self._choose_rx_p4_constellation()      # J follows ~1 s of queued S/S-bar/PP/TRN, so there is time
        self.stage = "p3_tx"
        self.p3_start = self.rx_t
        self._p3 = None
        self._flip_checked = 0
        self._p3_md_end = None
        self._ev("phase 3: sending S, S-bar, PP, TRN, J")

    def _choose_rx_p4_constellation(self) -> None:
        """Our J (sent before any of the caller's phase 3 arrives) asks for its phase-4 TRN and MP constellation. The
        caller decides from its measured phase-3 mse (v34_call._choose_rx_p4_constellation); we can only predict ours,
        by running our phase-3 trainer on the line the caller's probe measured (predicted_equalizer_mse), and ask for
        16 points only when that leaves a 16-point MP decodable (P4_16PT_MAX_MSE). On V.56bis 8a the 16-point request
        left the caller's TRN untrackable (57-94 % symbol mismatches) and its MP never decoded; 4 points connected."""
        from v34_call import P4_16PT_MAX_MSE, predicted_equalizer_mse
        self._rx_p4_c = self._rx_p4_c_offer
        if self._rx_p4_c != 16:
            return
        got = predicted_equalizer_mse(getattr(self, "probe_result", None), self.call_baud, self.call_fc, "call")
        if got is None:
            return
        mse, span = got
        how = f"predicted from the probe {mse:.3f} (span {span})"
        # The prediction knows the line's shape and noise only; jitter, offset and nonlinearity add to what the trainer
        # really reaches (V.56bis 8a at 3000 baud: predicted 0.028, measured 0.031-0.042, and every attempt asked for
        # 16 points again). On a retrain the phase-3 mse this call actually measured is known: the worse of the two.
        measured = getattr(self, "_p3_mse_measured", None)
        if measured is not None and measured > mse:
            mse, how = measured, f"measured on the previous attempt {measured:.3f}"
        if mse > P4_16PT_MAX_MSE:
            self._rx_p4_c = 4
            self._ev(f"phase-3 mse {how} > {P4_16PT_MAX_MSE:.3f}: asking for a 4-point phase-4 TRN (J_4PT)")

    def _fill_j(self, qam) -> None:
        pre = (copy.deepcopy(self._j_sc), self._j_z)
        pat = v34_tx.J["J_16PT" if self._rx_p4_c == 16 else "J_4PT"]
        sy, z = v34_tx.j_symbols(pat, 1, "answer", self._j_sc, self._j_z)
        self._j_z = z
        self._unit_states.append((qam.rendered_symbols + len(qam.queue), pre))
        if self.stage=='data' and self._rx_state is not None:
            self._unit_states=self._unit_states[-2:]
        qam.push(sy)

    def _p3_j_starts(self) -> float:
        """Samples from the start of our phase 3 to our J: S, S-bar, PP and TRN (_start_phase3)."""
        return (128 + 16 + 288 + 3000) / self.ans_baud * FS

    _qam = None               # what sends our phase 3, then phase 4
    _p3_md_end = None         # where the MD of a caller that sends one ends

    P3_STALL_S = 3.0          # beyond our own phase-3 signals and two round trips: as the phase-4 MP stall

    def _p3_stall_due(self) -> bool:
        """The caller never answered our J with its S (it missed our J: 2 % packet loss toward it in the line-simulator
        sweep, 2026-11-26, and both ends waited the whole call). A retrain (11.5) is the protocol's recovery: we return
        to tone A, which the caller answers from phase 3. Bound: our queued S, S-bar, PP and TRN, then P3_STALL_S and
        two measured round trips for the caller to find J and start."""
        if getattr(self, "p3_stalled", None) is not None:
            return False
        if self._p3 is not None:
            return self._p3_j_stall_due()
        bound = self._p3_j_starts() + self.P3_STALL_S * FS + 2 * (self.rtd_samples or 0)
        if self._p3_md_end is not None:
            bound = max(bound, self._p3_md_end - self.p3_start + self.P3_STALL_S * FS)
        if self.rx_t - self.p3_start <= bound:
            return False
        self.p3_stalled = (f"no S from the caller {(self.rx_t - self.p3_start) / FS:.1f} s after our phase 3 started "
                           f"(our J unanswered)")
        self._ev(self.p3_stalled)
        self.failed_reason = self.p3_stalled
        self.b1_failed = True                     # the wrapper's B1 path is the retrain path: same budget
        return True

    P3_J_SEARCH_SYMBOLS = 3000    # past the caller's estimated TRN end, as the caller's phase-4 MP watchdog

    def _p3_j_stall_due(self) -> bool:
        """The caller's TRN ended (by our estimate) but no J decoded long past it: our receiver lost the caller.
        A lost 20 ms frame early in the caller's TRN left a half-trained equalizer that never reacquired; the
        mismatch run read as the TRN end, J never decoded, and both ends waited out the call (line-simulator gap
        sweep, 2026-11-26). The caller repeats J until our S, so a real J decodes within a few J units of the
        real end; the bound is far beyond that. Recovery is a retrain (11.5), as for an unanswered J."""
        rcv = self._p3.get("rcv")
        end = getattr(rcv, "_end_est", None)
        if rcv is None or rcv.j is not None or end is None or len(rcv.idx) - end <= self.P3_J_SEARCH_SYMBOLS:
            return False
        self.p3_stalled = (f"caller's TRN ended at symbol {end} but no J decoded "
                           f"({len(rcv.idx) - end} symbols past it)")
        self._ev(self.p3_stalled)
        self.failed_reason = self.p3_stalled
        self.b1_failed = True                     # the wrapper's B1 path is the retrain path: same budget
        return True

    def _p3_poll(self) -> None:
        """Wait for the caller's S -> S-bar transition (it ends our J), then read its PP, TRN and J."""
        if self._p3_stall_due():
            return
        if self._p3 is None:
            # The caller sends S once it has our J (11.3.1.1.3), so none can be here before that has gone there and back.
            # What is, is ours: after a fixed 0.5 s, on a round trip above 0.45 s with an echo, we trained on our own
            # S, PP and TRN and never connected (2026-12-25).
            if (self.rx_t - self.p3_start < self._p3_j_starts() + (self.rtd_samples or 0)
                    or (self._p3_md_end is not None and self.rx_t < self._p3_md_end + 64 * FS / self.call_baud)    # half its S
                    or self.rx_t - self._flip_checked < FS // 100):
                return
            self._flip_checked = self.rx_t
            win = self._rx[-int(0.25 * FS):]
            probe = getattr(self, "probe_result", None)
            if "_probed_channel_v" not in vars(self) or self._probed_channel_for is not probe:
                from v34_call import channel_from_probe
                self._probed_channel_for, self._probed_channel_v = probe, channel_from_probe(probe)
            if self._p3_md_end is not None:
                # Only what follows the MD, whose content is the maker's own; its S lasts 128T (11.3.1.1.4).
                win = self._rx[max(len(self._rx) - len(win), self._p3_md_end):]
            res = v34_rx.detect_s_flip(win, self.call_fc, self.call_baud, channel=self._probed_channel_v)
            if res is None or res[0] != "flip":
                return
            flip_abs = len(self._rx) - len(win) + res[1]
            md_len = (self.info1c or {}).get("md_len", 0)
            if md_len and self._p3_md_end is None:
                # 11.3.1.2.4: this S -> S-bar only ends our J. The caller's MD follows, as long as its INFO1c said, in
                # units of 35 ms (Table 15), then S and S-bar again, and PP after those.
                self._play(Silence())
                self._p3_md_end = flip_abs + int(16 * FS / self.call_baud + md_len * 0.035 * FS)
                self._ev(f"caller's S -> S-bar transition: silence, waiting out its {md_len * 35} ms MD")
                return
            self._ev("caller's S -> S-bar transition: silence, reading its PP/TRN/J")
            self._play(Silence())
            self._p3 = {"flip": flip_abs, "R": None}
            return
        p3 = self._p3
        spl = FS / self.call_baud
        if p3["R"] is None:
            x0 = max(0, p3["flip"] - int(0.075 * FS))
            x = self._rx[x0:]
            if len(x) < int((144 + 288 + 780) * spl):
                return
            R = v34_rx.Phase3Rx(self.call_baud, self.call_fc, "call")
            mark_lost(R, x0, self._concealed)
            from v34_call import channel_from_probe, channel_delay_spread
            channel = channel_from_probe(self.probe_result)
            got = R.acquire(x, search=int(0.25 * FS), channel=channel)
            if got is None:
                # All of the stretch searched is in: looking again would give the same answer for ever. The caller sends
                # S and PP once, so only a retrain (11.5) brings them back.
                self.p3_stalled = "caller's S/PP not found after its S -> S-bar transition"
                self._ev(self.p3_stalled)
                self.failed_reason = self.p3_stalled
                self.b1_failed = True
                return
            # Trainer span (as the caller does, v34_call._p3): 12 symbols unless that fit is poor, then widened by
            # the probed delay distortion. Training reads PP + 700 TRN symbols plus half a span either side; the
            # fixed 780-symbol wait above is sized for 12, so a wide fit waits until the buffer holds it all.
            spread = channel_delay_spread(channel)
            wide = 12 + 2 * int(math.ceil(spread * self.call_baud))   # 12 suffices undistorted; widen by the EDD
            if wide > 12 and len(x) < got["lag"] + int((144 + 288 + 700 + wide + 8) * spl):
                if R.train_trn_auto(span=12)[0] > v34_rx.P3_WIDEN_MSE:
                    return                      # dispersive line: wait for the samples the wide fit needs
                wide = 12
            if got.get("shaped"):
                self._ev(f"caller's S/PP found on the probed channel (correlation {got['metric']:.2f}; "
                         f"{got['plain_metric']:.2f} against the ideal reference)")
            R._z = R.update_baseband(x)
            # We are the answerer receiving the *caller's* TRN, and clause 7 selects the polynomial by
            # modem role: the caller transmits GPC = 1+x^-18+x^-23, the answerer GPA = 1+x^-5+x^-23.
            # Phase3Rx was constructed with sender_role="call", so train() would already build the
            # caller's reference -- but detect it rather than trust it, for the same reason the caller
            # side does: peers in the Gough collection emit the other polynomial, and a blind
            # assumption costs us the whole phase-4 chain when it is wrong.
            mse, trn_role, span = R.train_trn_widening(wide)
            if span > 12:
                self._ev(f"phase-3 equalizer {span} symbols long (probed delay distortion {spread * 1000:.2f} ms)")
            if trn_role != R.role:
                self._ev(f"caller TRN does not match the expected {R.role} scrambler; "
                         f"using {trn_role} instead")
            p3.update(R=R, x0=x0, rcv=v34_rx.Phase3Receiver(R, 144 + 288, trn_role))
            register_concealed_ranges(self, self._concealed, p3["rcv"].eq)
            self._p3_mse_measured = float(mse)     # read by the next attempt's J choice (_choose_rx_p4_constellation)
            self._ev(f"caller's S/PP found (corr {got['metric']:.2f}); equalizer trained, mse {mse:.3f}, "
                     f"lag {got['lag']} delay {got['delay']}")
            return
        R, rcv = p3["R"], p3["rcv"]
        R._z = R.update_baseband(self._rx[p3["x0"]:])
        rcv.feed()
        if rcv.j is None:
            return
        # rcv.j[3] is the abs/differential split (the TRN end), which is what the phase-4 receive chain
        # needs; rcv.j[0] is where J starts, and on a real modem that is well past it.
        self.call_trn_len = rcv.j[3]
        self.call_j_pattern = rcv.j[2]
        wait = self._wait_after_j()
        self._ev(f"caller's TRN length {self.call_trn_len}, {rcv.j[2]} from symbol {rcv.j[0]}; "
                 f"sending S, S-bar, TRN, MP" + (f" in {wait * 1000 // FS} ms" if wait else ""))
        self._start_phase4(wait)

    # -- phase 4 ----------------------------------------------------------------------------------------------
    P4_LONGEST_WAIT_S = 0.3

    def _wait_after_j(self) -> int:
        """Samples of silence between the caller's J and our S: until a round trip after J began.

        The caller's echo canceller learns from its TRN, and what comes back of that from our end of the line is a round
        trip behind. 11.3.1.2.6 lets us wait up to 500 ms, and a caller that is still learning when our S arrives learns
        that as well: slmodemd then kept an error a hundred times what it had in phase 3, on a perfect line, and asked
        for 9600 or 12000 where it takes 33600 (2026-12-31). It waits for our S-bar for 600 ms and a round trip from the
        start of its J (11.4.2.1.1); on a longer line we wait half of those 600 ms."""
        R = self._p3["R"]
        began = self._p3["x0"] + R.lag + (R.LEAD + 144 + 288 + self.call_trn_len) * R.spl
        return max(0, int(began + min(self.rtd_samples or 0, self.P4_LONGEST_WAIT_S * FS)) - len(self._rx))

    def _start_phase4(self, wait: int = 0) -> None:
        self._qam = v34_tx.StreamQam(self.ans_baud, self.ans_fc, self.rms).follow(lambda: self.t, self._qam)
        from v34_preemphasis import PreEmphasis
        index = self.info1c["blocks"][self.sym_ans].get("preemph", 0) if self.info1c else 0
        self._qam.preemphasis = PreEmphasis(self.ans_baud, self.ans_fc, index)
        # The caller's J requests our transmit constellation (10.1.3.3).
        c = self._p4_c = 16 if self.call_j_pattern == "J_16PT" else 4
        trn, sc = v34_tx.trn_symbols(P4_ANSWER_TRN_INITIAL_SYMBOLS, "answer", constellation=c)
        last_i = v34_tx.trn_last_rotation(trn, c)
        self._mp_sc, self._mp_z = sc, last_i
        # 11.4.1.2.1 is sequential: transmit S for 128T, condition the receiver to detect J' followed by
        # TRN and turn on 107, and THEN transmit S-bar for 16T followed by TRN. S-bar is not sent now
        # because it is not ours to send until the caller's J' proves it is listening -- and a caller
        # that waits for our S->S-bar transition before sending J' would otherwise be waiting for a
        # transition we are waiting on it to cause. S alone goes out; S-bar + TRN follow once J' lands,
        # in _p4_poll.
        self._p4_trn = trn
        # The receive equalizer may need longer than this initial transmit
        # block to burn in. Preserve the TRN scrambler and refill with the
        # continuing sequence instead of letting StreamQam zero-pad the tail.
        # V.34 11.4.1.2.2 bounds answerer TRN to 2000 ms plus measured RTD.
        self._p4_trn_sc = sc
        self._p4_trn_symbols_queued = len(trn)
        rtd_seconds = max(0, self.rtd_samples or 0) / FS
        self._p4_trn_symbol_limit = max(
            len(trn), int(math.ceil((2.0 + rtd_seconds) * self.ans_baud)))
        self._p4_mp_ready = False
        # S is 4-point (10.1.3.7), like the phase-3 sequence before it, so the transmitter keeps
        # the 4-point normaliser for it.
        self._qam.push(v34_tx.s_signal(128))
        # 11.4.1.2.1 is sequential and unconditional: S for 128T, condition the receiver to detect J'
        # followed by TRN and turn on 107, and *then* transmit S-bar for 16T followed by TRN.
        #
        # S-bar used to be held back until the caller's J' arrived, on the reasoning that a caller
        # waiting for the S-to-S-bar transition would otherwise be deadlocked against us. But
        # 11.4.1.1.1 is precisely that caller -- it sends J' *after* detecting S followed by S-bar --
        # so withholding S-bar deadlocked against every conformant peer: six of the clips that stall
        # in phase 4 never produce a J' because they are still waiting for the S-bar we were waiting
        # on them for.
        self._qam.push(v34_tx.s_signal(16, True))
        self._qam.set_constellation(self._p4_c)
        self._qam.push(self._p4_trn)
        self._qam.fill = self._fill_phase4_trn
        if wait:
            self._play(Silence(wait), [_QamSrc(self._qam)])
        else:
            self._play(_QamSrc(self._qam))          # at once: a send between an empty source and its queue pads a packet
        self.stage = "p4"
        self._p4_since = self.rx_t + wait
        self._p4_state = "jprime"
        self._p4_last = self.rx_t
        # Seed the incremental J' search on the J run the caller is already transmitting.
        self._jp_scan = v34_rx.JPrimeScanner(self._p3["rcv"].idx, "call", self.call_trn_len, self.call_j_pattern)

    def _fill_mp(self, qam) -> None:
        if self.e_sent and self._mp_ack_sent:
            from v34_evidence import emit
            emit(self, "E", "tx", raw_bits=[1] * 20, timing="queued")
            sy, self._mp_z = v34_tx.bit_symbols([1] * 20, "answer", self._mp_sc, self._mp_z, constellation=self._p4_c)
            qam.push(sy)
            self._start_data_mode(qam)
            return
        # Capability fields remain stable through MP/MP'; only ACK changes.
        bits = v34_mp.build_mp(1, ack=self._mp_ack, **v34_negotiation.at_symbol_rates(
            v34_negotiation.current_offer(self), self.call_baud, self.ans_baud))
        from v34_evidence import mp
        mp(self, bits, "tx", timing="queued")
        sy, self._mp_z = v34_tx.bit_symbols(bits, "answer", self._mp_sc, self._mp_z, constellation=self._p4_c)
        qam.push(sy)
        self._mp_ack_frames = getattr(self, "_mp_ack_frames", 0) + (1 if self._mp_ack else 0)
        self._mp_ack_sent = self._mp_ack_frames >= v34_negotiation.MP_ACK_MIN_FRAMES

    def _fill_phase4_trn(self, qam) -> None:
        """Extend phase-4 TRN until RX burn-in is ready, then start MP.

        TX and RX run on separate media callbacks. The old implementation set
        ``fill`` from the RX callback while TX was draining a fixed 1500-symbol
        queue; a late burn-in could therefore let StreamQam emit zero-padded
        symbols at the TRN/MP boundary. Refill the continuing scrambled-one
        training sequence until the receive side is ready.
        """
        if self._p4_mp_ready:
            qam.fill = self._fill_mp
            self._fill_mp(qam)
            return
        remaining = self._p4_trn_symbol_limit - self._p4_trn_symbols_queued
        if remaining <= 0:
            qam.fill = None
            self.failed_reason = "phase-4 receive burn-in exceeded the V.34 TRN limit"
            self.stage = "failed"
            # We could not train on the caller within the TRN the protocol allows (11.4.1.2.2); retrain (11.5)
            # rather than end the call. A 120 ms gap toward the caller in phase 3 ended calls here (line-simulator
            # gap sweep, 2026-11-26). The wrapper's B1 path is the retrain path, sharing its budget.
            self.b1_failed = True
            self._ev(self.failed_reason)
            return
        count = min(P4_ANSWER_TRN_FILL_SYMBOLS, remaining)
        symbols, self._p4_trn_sc = v34_tx.trn_symbols(
            count, "answer", constellation=self._p4_c, scrambler=self._p4_trn_sc)
        qam.push(symbols)
        self._mp_z = v34_tx.trn_last_rotation(symbols, self._p4_c)
        self._p4_trn_symbols_queued += count

    def _p4_poll(self) -> None:
        if (self._rx_state is not None or getattr(self, '_connected_rate', None) is not None
                or getattr(self, '_b1_qualification_task', None) is not None):      # its next stage, whatever the cadence
            self._data_rx()
            return
        # Acquisition/J-prime retains its original probe cadence. Once a
        # phase-four receiver exists, avoid accumulating multiple RTP frames
        # of symbol tracking/MP work in one already-connected retrain tick.
        if (not (self._tracking_packet_poll and self._p4rcv is not None)
                and self.rx_t - self._p4_last < FS // 20):
            return
        self._p4_last = self.rx_t
        if self._rx_b1 is None and getattr(self, "p4_stalled", None) is None:
            why = e_overdue(self, self._p4_since, 3, self.info0c)
            if why:
                self.p4_stalled = self.failed_reason = why
                self._ev(why)
                self.b1_failed = True                     # the wrapper's B1 path is the retrain path: same budget
                return
        p3 = self._p3
        R, rcv3 = p3["R"], p3["rcv"]
        R._z = R.update_baseband(self._rx[p3["x0"]:])
        if self._p4_state == "jprime":
            eq = rcv3.eq
            while eq.k < eq.available():
                y = eq.step(decide=v34_rx.decide4)
                r = int(round(-math.atan2((y / v34_tx.P0).imag, (y / v34_tx.P0).real) / (math.pi / 2))) % 4
                rcv3.idx.append(r)
                # 10.1.3.4: J' is generated by the 4-point rule of 10.1.3.3 whatever J announced, which
                # is why it can be hunted on the phase-3 slicer before the phase-4 constellation is
                # known.  Checking every 8 symbols bounds the overrun: Phase4Receiver rewinds eq.k to the
                # TRN start, so running on far past J' would ask the delay line for symbols it no longer
                # holds.  The scanner keeps those repeated checks cheap - only the new symbols get
                # descrambled and only new bit positions examined - so this is no longer a full rescan.
                if len(rcv3.idx) % 8 == 0 and len(rcv3.idx) > rcv3.j[0] + 40:
                    if self._jp_scan.update(rcv3.idx) is not None:
                        break
            jp = self._jp_scan.found
            if jp is not None:
                k_trn_rel = jp + 8
                self._ev(f"caller's J' at symbol {jp}; S-bar and TRN already sent, reading its MP")
                # S-bar and TRN already went out with S in _start_phase4, per 11.4.1.2.1; there is
                # nothing left to owe the caller here, only a receiver to point at its phase-4 signal.
                # The existing fill callback extends our TRN if TX reaches its
                # queue end before this receiver is trained. It switches to MP
                # only after this phase-4 receiver reaches its burn-in target.
                # Our J requested the caller's transmit training constellation,
                # independently of the caller's request for our transmitter.
                self._p4rcv = v34_rx.Phase4Receiver(R, rcv3.k_trn + k_trn_rel, "call", eq=eq,
                                                   constellation=self._rx_p4_c)
                self._p4_state = "mp"
            return
        rcv = self._p4rcv
        from v34_evidence import phase4_state
        phase4_state(self, rcv)
        rcv.observer=getattr(self,'receive_dsp',None)
        rcv.evidence_sink = (lambda event, **details: __import__("v34_evidence").emit(self, event, "rx", **details)) if getattr(self, "_v34_event_sink", None) else None
        rcv.feed(None)
        follow_echo_in_phase4(self, rcv, self._p3['x0'])
        if not self._p4_mp_ready and len(rcv.idx) >= P4_MP_BURNIN_SYMBOLS and _trn_rate_ready(rcv):
            V34Caller._cap_mp_from_trn(self, rcv, "answer", self.call_baud)
            # Equalizer burned in on the caller's TRN, so 11.4.1.2.2 lets us stop TRN and send MP.
            # Not trn_end: that is latched from mismatches against the expected TRN index and only
            # appears once the caller sends MP, so gating on it deadlocks both sides.
            self._p4_mp_ready = True
            self._p4_mp_ready_rx = self.rx_t
            self._ev(f"trained on caller's TRN ({len(rcv.idx)} symbols); sending MP")
        if (self._p4_mp_ready and not rcv.frames and getattr(self, "p4_stalled", None) is None
                and self.rx_t - getattr(self, "_p4_mp_ready_rx", self.rx_t)
                > 3 * FS + 2 * (self.rtd_samples or 0)):
            # We are sending MP but nothing from the caller has decoded: its TRN never ended in a way we could see, or
            # it never sent MP (Astound over our SIP trunk, V.34 fallback of a V.90 call, 2026-11-24: sat out the 45 s
            # connect timeout). Waiting longer does not change that; a retrain (11.5) is the protocol's recovery.
            self.p4_stalled = (f"no MP from the caller {(self.rx_t - self._p4_mp_ready_rx) / FS:.1f} s after ours "
                               f"started (its TRN tracked for {len(rcv.idx)} symbols)")
            self._ev(self.p4_stalled)
            self.failed_reason = self.p4_stalled
            self.b1_failed = True                     # the wrapper's B1 path is the retrain path: same budget
            return
        if rcv.trn_end is None:
            return
        frames = rcv.frames
        selected_mp = v34_negotiation.final_mp(frames)
        if v34_negotiation.is_cleardown(selected_mp):      # also after an offer, and after our E
            self.failure_kind = "startup-cleardown"
            self.failed_reason = v34_negotiation.PEER_CLEARDOWN
            self.stage = "failed"
            return
        if selected_mp is not None and (self.mp_call is None or
                any(self.mp_call.get(k) != v for k, v in selected_mp.items() if k != "ack")):
            if self.e_sent:
                if (v34_negotiation.tolerate_post_e_mp_update()
                        and v34_negotiation.is_precoder_only_mp_update(self.mp_call or {}, selected_mp)):
                    if not getattr(self, "_post_e_precoder_logged", False):
                        self._post_e_precoder_logged = True
                        self._ev("peer changed MP precoder after local E; keeping negotiated profile")
                    selected_mp = None
                else:
                    self.failed_reason = "peer changed MP parameters after E"
                    self.stage = "failed"
                    return
        if selected_mp is not None and (self.mp_call is None or
                any(self.mp_call.get(k) != v for k, v in selected_mp.items() if k != "ack")):
            self.mp_call = dict(selected_mp)
            self._mp_ack = 1
            try:
                self._prepare_data_mode()
            except v34_negotiation.NoCommonRate as exc:
                self.p4_stalled = self.failed_reason = str(exc)
                self.rates_apart = exc.offers
                self.b1_failed = True                 # as above: a retrain, on the shared budget
                self._ev(self.p4_stalled)
                return
            except ValueError as exc:
                self.failed_reason = str(exc)
                self.stage = "failed"
                return
            self._ev(f"caller's MP received: {frames[0]}")
        if selected_mp is not None:
            self.mp_call = {**(self.mp_call or {}), **selected_mp}
        progress = len(frames) + (rcv.b1_symbol is not None)
        if progress != getattr(self, "_p4_progress", None):
            self._p4_progress, self._p4_progress_rx = progress, self.rx_t
        elif self.mp_call is not None and getattr(self, "p4_stalled", None) is None:
            # As the caller does: its MP' or E went by unheard and it does not repeat them.
            self.p4_stalled = p4_stall_reason(got_ack=mp_acknowledged(frames), e_sent=self.e_sent,
                                              b1_seen=rcv.b1_symbol is not None,
                                              idle_samples=self.rx_t - self._p4_progress_rx, baud=self.call_baud,
                                              rtd_samples=self.rtd_samples, frames=len(frames), peer="caller")
            if self.p4_stalled:
                self._ev(self.p4_stalled)
                self.failed_reason = self.p4_stalled
                self.b1_failed = True
                return
        if any((isinstance(f, dict) and f["ack"]) or f == "E" for f in frames) and not self.e_sent:
            self._ev("caller's MP' / E received: sending E then data")
            self.e_sent = True
        if rcv.b1_symbol is not None and self._rx_b1 is None:
            self._rx_b1 = rcv.b1_symbol
            self._ev(f"caller's E seen; B1 at symbol {self._rx_b1}")
        if self._rx_b1 is not None and self.stage == "data":
            self._data_rx()

    # -- data mode ----------------------------------------------------------------------------------------------
    def _prepare_data_mode(self) -> None:
        peer = self.mp_call
        if peer is None:
            raise ValueError('cannot enter data mode before receiving MP')
        # Minimal dictionaries used by startup tests default to enabled local features.
        peer = {**self._local_mp, **(peer or {})}
        self.negotiated = v34_negotiation.resolve(
            v34_negotiation.at_symbol_rates(v34_negotiation.current_offer(self), self.call_baud, self.ans_baud), peer, "answer", self.ans_baud, self.call_baud,
            getattr(self, "ans_fc", 0.0), getattr(self, "call_fc", 0.0))
        self.data_rate = self.negotiated.tx.rate
        self.rx_rate = self.negotiated.rx.rate
        self._ev(f"negotiated: tx={self.data_rate} rx={self.rx_rate} "
                 f"trellis tx={self.negotiated.tx.trellis} rx={self.negotiated.rx.trellis}")
        h = v34_data.precoder_from_mp(self.negotiated.tx.precoder)
        self._dtx = v34_data.DataTx(self.data_rate, self.ans_baud,
                                   expanded=self.negotiated.tx.shaping, precoder=h,
                                   nonlinear=self.negotiated.tx.nonlinear,
                                   trellis=self.negotiated.tx.trellis)
        self._dsc = v34_tx.Scrambler("answer")
        self._dscale = math.sqrt(v34_tx.constellation_power(self._p4_c) / self._dtx.avg_power)
        N = self._dtx.bits_per_data_frame
        b1 = self._dsc.run([1] * N)
        self._b1_sy = np.array(self._dtx.data_frame(b1)) * self._dscale

    def _start_data_mode(self, qam) -> None:
        qam.push(self._b1_sy)
        qam.fill = self._fill_data
        self.stage = "data"
        self._ev(f"E sent, B1 sent; data mode at {self.data_rate} bit/s ({self.ans_baud:.1f} baud)")

    def feed_bytes(self, data: bytes) -> None:
        self._app += data

    def _fill_data(self, qam) -> None:
        N = self._dtx.bits_per_data_frame
        if self.bit_source is not None:
            batch=getattr(self,'_batch_bit_source',None)
            raw = (batch[1](N) if batch is not None and batch[0] is self.bit_source
                   else [self.bit_source() for _ in range(N)])
        else:
            while len(self._app_bits) < N:
                if self._app:
                    v = self._app.pop(0)
                    self._app_bits += [0] + [(v >> i) & 1 for i in range(8)] + [1]
                else:
                    self._app_bits += [1] * 10
            raw = self._app_bits[:N]
            del self._app_bits[:N]
        qam.queue += self._dtx.data_frame(self._dsc.line(raw), self._dscale)

    def _data_rx(self) -> None:
        rate_controller = None
        if getattr(self, '_connected_rate_enabled', False):
            from v34_rate_live import controller
            rate_controller = controller(self, 'answer')
            if rate_controller is not None and rate_controller.poll():
                return
        eq = self._p4rcv.eq
        R = self._p3["R"]
        from v34_streaming import update_data_baseband, trim_data_pcm
        update_data_baseband(self,R,self._p3['x0'])
        rate = self.rx_rate
        if self._rx_state is None:
            # As the caller does: one stage per media tick, and data decoding not in the tick that ends the last one.
            staged = os.environ.get('V34_B1_QUALIFY_STAGED', '1') != '0'
            if not v34_receive.initialize(self, eq, "call", self.call_baud, staged=staged) or staged:
                return
        st = self._rx_state
        drx, vit = st["drx"], st["vit"]
        asked = st.get('asked_for')                        # by the environment: it is the same for the whole of a call
        if asked is None:
            from v34_transport import trellis_erasure_enabled
            requested = dsp_native.setting('V34_NATIVE_TRELLIS_BLOCK', '0')
            block_size = max(2, min(16, int(requested))) if requested.isdigit() and int(requested) >= 2 else 0
            asked = st['asked_for'] = (trellis_erasure_enabled(st['receiver'].profile.precoder),
                                       0 if dsp_native.setting('V34_DATA_TRACE') else block_size)
        trellis_erasure, block_size = asked
        if trellis_erasure or vit is None or vit.backend!='numba':block_size=0
        pending_intervals=[]
        def publish_decided():
            while vit.decided:
                together = (None if len(st["pend"]) + 2 * len(vit.decided) < 8 else
                            v34_datarx.take_frames(self, st, vit, drx, "call", len(vit.decided)))
                if together is not None:
                    v34_datarx.deliver(self, st, *together)
                    continue
                u0, u1 = vit.decided.pop(0)
                if vit.emit_states:
                    st.setdefault('pend_states', []).append(vit.decided_states.pop(0))
                if vit.emit_metrics:
                    st.setdefault('pend_metrics', []).append(vit.decided_metrics.pop(0))
                st["pend"] += [u0, u1]
                if len(st["pend"]) == 8:
                    states = st.pop('pend_states', None)
                    metrics = st.pop('pend_metrics', None)
                    trace_token = v34_datarx.begin_data_state_frame(self,eq,drx,states,metrics)
                    bits, _ = (drx.decode_frame(st['pend'], trellis_states=states) if states is not None
                               else drx.decode_frame(st['pend']))
                    v34_datarx.end_data_state_frame(self,trace_token,drx)
                    st["pend"] = []
                    raw = v34_datarx.descramble_stream(bits, st["hist"][-23:], "call")
                    st["hist"] = (st["hist"] + bits)[-23:]
                    v34_evidence.rx_data_bits(self, st, raw)
                    if self.bit_sink is not None:
                        self.bit_sink(raw)
                    else:
                        st["bits"] += raw
        limit = rate_controller.limit(eq.available()) if rate_controller is not None else eq.available()
        # As the caller does: what arrived while B1 was being checked is caught up with over several media ticks.
        if V34_DATA_RX_SYMBOL_BUDGET:
            limit = min(limit, eq.k + self._rx_pace.symbols(V34_DATA_RX_SYMBOL_BUDGET))
        runs = not trellis_erasure and not block_size
        while eq.k < limit:
            run = v34_native.symbols(eq, self._decide, limit) if runs else None
            if run:
                run = st["ys"] + run
                whole = len(run) & ~1
                vit.feed_symbols(run[:whole])
                st["ys"] = run[whole:]
                publish_decided()
                continue
            y = eq.step(decide=self._decide)
            st["ys"].append(y)
            if trellis_erasure:
                st.setdefault("ys_tainted",[]).append(bool(getattr(eq,"last_transport_tainted",False)))
            if len(st["ys"]) == 2:
                if trellis_erasure:
                    erasure=any(st["ys_tainted"])
                    interval=vit.m4
                    vit.feed(st["ys"][0], st["ys"][1],erasure=erasure)
                    if erasure and getattr(eq,'_transport_guard',None) is not None:
                        eq._transport_guard.record_trellis_erasure(interval)
                    st["ys_tainted"] = []
                else:
                    if block_size:
                        pending_intervals.append((st["ys"][0],st["ys"][1]))
                        if len(pending_intervals)>=block_size:
                            vit.feed_many(pending_intervals);pending_intervals=[]
                            publish_decided()
                    else:
                        vit.feed(st["ys"][0], st["ys"][1])
                        publish_decided()
                st["ys"] = []
        if pending_intervals:
            vit.feed_many(pending_intervals);publish_decided()
        if not block_size:publish_decided()
        pcm_slip.watch_v34_data(self, st, eq)
        v34_receive.observe_quality(self, st, eq)
        self._async_bytes(st)
        trim_data_pcm(self,eq,self._p3['x0'])

    def _async_bytes(self, st) -> None:
        b = st["bits"]
        i = 0
        while i + 10 <= len(b):
            if b[i] == 0 and b[i + 9] == 1:
                self.rx_bytes.append(sum(b[i + 1 + j] << j for j in range(8)))
                i += 10
            else:
                i += 1
        del b[:i]
