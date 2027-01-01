"""V.34 call-modem start-up, Phase 2 (ITU-T V.34 11.2): INFO0 exchange, tone A/B reversals, round trip delay, probing.

Streaming at 8 kHz: ``tx(n)`` returns the next n transmit samples, ``rx(x)`` takes the next block of received audio.
All timing is counted in samples. Events are logged as (sample, text). This file is built stage by stage against a real
V.34 answerer; the stages implemented so far are listed in ``stage``:

  silence75 -> info0 -> toneB -> (A reversal) -> b_reversal -> silent -> (second A reversal) -> probing -> ...
"""

from __future__ import annotations

import pcm_slip
import copy
import math
import os
import threading
import time
from functools import lru_cache

import numpy as np

import dsp_native
import v34_info as vi
from v34_echo import FarEchoCanceller
import v34_data
import v34_receive
import v34_datarx
import v34_carrier
import v34_evidence
import v34_negotiation
import v34_mp
import v34_native
import v34_rx
import v34_viterbi
import v34_tx
from v34_streaming import KeptAudio
import v34_rate_select
from v34_transport import mark_lost, register_concealed_ranges

FS = 8000
WIN = 20                                                   # analysis window: 2.5 ms = 6 cycles of 2400 Hz
# Tone A reversal detection on a distorted line: the optional 1800 Hz guard and the far hybrid's return of our own
# 1200 Hz tone B leak into each 2400 Hz window, and over 20 samples that leakage beats window to window, so the
# coherence gate never sees ten steady windows (V.56bis 8a/7a, EDD-3: tone A's reversal was sent and never
# accepted; first B reversal timeout every call). Each window is fitted jointly on all three tones and only the
# stationary 1800/1200 parts are removed before the 2400 Hz coherence is measured. The basis is fixed, so its
# pseudoinverse is computed once.
_P2_BASIS = np.column_stack([op(2 * math.pi * f * np.arange(WIN) / FS)
                             for f in (2400.0, 1800.0, 1200.0) for op in (np.cos, np.sin)])
_P2_NUISANCE = _P2_BASIS[:, 2:] @ np.linalg.pinv(_P2_BASIS)[2:]        # WIN x WIN: the 1800/1200 Hz part of a window
# L1 onset when its power step is hidden: L1/L2 leave out 900/1200/1800/2400 Hz (11.2.1.1.4), so before L1 the line
# carries only those tones (tone A, the guard, the echo of our tone B) and from L1 on most of the power is elsewhere.
# On V.56bis 8a the AD-9 channel brought L1 in only 1.4x above tone A (it is sent 6 dB up), under the power-step
# threshold, and the call never got past probing. Fixed 40-sample basis, so the projection is precomputed.
L1_WIN, L1_STEP = 40, 8
_L1_BASIS = np.column_stack([op(2 * math.pi * f * np.arange(L1_WIN) / FS)
                             for f in (2400.0, 1800.0, 1200.0, 900.0) for op in (np.cos, np.sin)])
_L1_RESIDUAL = np.eye(L1_WIN) - _L1_BASIS @ np.linalg.pinv(_L1_BASIS)   # removes everything L1 does not contain


MARKS_MIN_POWER = 60.0 ** 2                                   # as the floor for tone A (_steady)
_MARK_LINES = np.exp(-2j * math.pi * np.outer((2100.0, 2700.0, 2400.0, 1800.0), np.arange(FS // 10)) / FS)


def packets_of(x):
    """Two packets that came in one step, one at a time: a tone that begins with the second counts from there."""
    return (x[:160], x[160:]) if len(x) == 320 else (x,)


@lru_cache(maxsize=16)
def _tone_a_lines(n: int) -> np.ndarray:
    """2400 and 1800 Hz over ``n`` samples, cosine and sine of each, as ``V34Caller._is_tone_a`` compares a block with
    them."""
    angles = 2 * math.pi * np.outer((2400.0, 1800.0), np.arange(n)) / FS
    lines = np.stack([np.cos(angles[0]), np.sin(angles[0]), np.cos(angles[1]), np.sin(angles[1])])
    lines.setflags(write=False)
    return lines


def l1_onset_by_spectrum(seg) -> int | None:
    """Sample offset in ``seg`` where energy outside 900/1200/1800/2400 Hz appears (L1 onset), or None."""
    seg = np.asarray(seg, dtype=float)
    n = (len(seg) - L1_WIN) // L1_STEP + 1
    if n < 6:
        return None
    rows = np.stack([seg[m * L1_STEP:m * L1_STEP + L1_WIN] for m in range(n)])
    total = np.sum(rows ** 2, axis=1) / L1_WIN
    resid = np.sum((rows @ _L1_RESIDUAL.T) ** 2, axis=1) / L1_WIN
    base = float(np.median(resid[:3]))
    hits = np.nonzero((resid > 0.4 * total) & (resid > 4.0 * base) & (total > 5e3))[0]
    # require it to hold well beyond one window (L1 lasts 160 ms), so a click or the reversal transient, which can
    # only colour the L1_WIN // L1_STEP + 1 windows that overlap it, is not taken for it. A majority, not every
    # window: L1 repeats every 20 ms and a 40-sample window that lines up with that period can dip.
    span = 2 * (L1_WIN // L1_STEP) + 2
    need = (3 * span) // 4
    for m in hits:
        if m + span < n and sum(resid[m + q] > 0.4 * total[m + q] for q in range(1, span + 1)) >= need:
            onset = int(m * L1_STEP + L1_WIN // 2)
            return onset if l1_repeats(seg[onset:]) else None
    return None


L1_PERIOD = FS // 50                                      # 160 samples: Table 17's tones are all multiples of 50 Hz


def l1_repeats(seg) -> bool:
    """True when ``seg`` (from a candidate L1 onset) repeats every 20 ms, as L1 does on any linear channel.

    The spectral onset only shows that energy outside 900/1200/1800/2400 Hz appeared. On a VoIP path the line can
    go quiet instead (the answerer stops tone A) and the comfort noise or idle code that follows is broadband too:
    Shurato's retrain took that for L1 and probed silence. Noise does not repeat; L1 does. The tones L1 leaves out are
    removed first, and so is any DC offset (L1 has none; Shurato's idle line sat at +100), so a remnant of tone A,
    the echo of our tone B or a constant (all periodic at 20 ms too) cannot pass.
    More of what remains repeating than not decides; with fewer than two periods there is nothing to judge."""
    seg = np.asarray(seg, dtype=float)
    n = min(len(seg) - L1_PERIOD, 2 * L1_PERIOD)
    if n < L1_PERIOD:
        return False
    t = np.arange(n + L1_PERIOD)
    basis = np.column_stack([np.ones(len(t))] + [op(2 * math.pi * f * t / FS) for f in (2400.0, 1800.0, 1200.0, 900.0)
                                                 for op in (np.cos, np.sin)])
    x = seg[:n + L1_PERIOD]
    x = x - basis @ np.linalg.lstsq(basis, x, rcond=None)[0]
    a, b = x[:n], x[L1_PERIOD:]
    return float(a @ b) > 0.5 * math.sqrt(float(a @ a) * float(b @ b)) + 1e-12
L_TONES = {150: 0, 300: 180, 450: 0, 600: 0, 750: 0, 1050: 0, 1350: 0, 1500: 0, 1650: 180, 1950: 0, 2100: 0,
           2250: 180, 2550: 0, 2700: 180, 2850: 0, 3000: 180, 3150: 180, 3300: 180, 3450: 180, 3600: 0, 3750: 0}


def probing_signal(duration_s: float, rms: float) -> np.ndarray:
    """L1/L2 (10.1.2.4, Table 17): 21 cosines 150 Hz apart; ``rms`` is the rms of the whole signal."""
    t = np.arange(int(round(duration_s * FS))) / FS
    sig = sum(np.cos(2 * math.pi * f * t + math.radians(p)) for f, p in L_TONES.items())
    return sig * (rms / math.sqrt(np.mean(sig ** 2)))


class ToneSrc:
    def __init__(self, freq: float, amp: float, phase: float = 0.0):
        self.w = 2 * math.pi * freq / FS
        self.amp, self.phase = amp, phase

    def read(self, n: int) -> np.ndarray:
        ph = self.phase + self.w * np.arange(n)
        self.phase = (self.phase + self.w * n) % (2 * math.pi)
        return self.amp * np.cos(ph)

    def reverse(self) -> None:
        self.phase = (self.phase + math.pi) % (2 * math.pi)


class ArraySrc:
    def __init__(self, data: np.ndarray):
        self.data, self.pos = data, 0

    def read(self, n: int) -> np.ndarray:
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out                                          # shorter than n when exhausted

    @property
    def done(self) -> bool:
        return self.pos >= len(self.data)


class Silence(ArraySrc):
    def __init__(self, n: int | None = None):
        super().__init__(np.zeros(n if n is not None else 1))
        self.endless = n is None

    def read(self, n: int) -> np.ndarray:
        if self.endless:
            return np.zeros(n)
        return super().read(n)

    @property
    def done(self) -> bool:
        return not self.endless and self.pos >= len(self.data)


# How long after INFO1c we keep looking for the answerer's S / S-bar / PP burst. This was 2.0 s,
# which was too tight for part of the chipset set: peers that reach phase 3 briskly put S/PP about
# 0.45 s after our INFO1c, but conexant-hsfi, swann-speeddemon and conexant-rs56 put it 3.3-3.8 s
# after it, so the old window never contained their burst at all. Widening it does locate the burst
# (peak lag 26611-29479 instead of being pinned at ~11000 on our own echo) but does NOT yet complete
# acquisition for them -- the correlation there is only ~0.14-0.19 against a 0.6 threshold, versus
# ~0.68 when the same burst is scanned straight out of the capture. That gap points at a residual
# sample offset between the tx clock we derive x0 from and the rx buffer, which is still open.
# Searching longer is safe: the S reference is 432 symbols long and min_metric still gates the lock.
P3_SEARCH_SECS = 8.0
P3_GARBAGE_MSE = 0.25            # PP+TRN fit worse than this under both scramblers: not the answerer's TRN
P3_FALSE_LOCK_RETRIES = 4        # bounded re-acquisitions past a false S/PP lock
# S/S-bar/PP is 432 symbols. Including the modulator lead and the 100-sample
# acquisition guard, the correlation needs about 0.20 s even at the minimum
# V.34 symbol rate (2400 baud). Waiting 1.2 s here let a 3429-baud peer finish
# most or all of its phase-3 TRN before we attempted acquisition. With a
# bounded Phase-3 feed, that left the J detector behind real time and delayed
# our phase-4 response past the peer's wait window. Keep a small margin over
# the correlator's actual input requirement; acquire() still rejects a weak
# or incomplete S/PP match.
P3_ACQUIRE_MIN_SECS = 0.25

# How long to wait after confirming J before starting our own phase-3 S. 11.3.1.1.3 allows "up to
# 500 ms"; this is deliberately far below that, because the answerer's deadline runs on its own clock
# and we are the slow half of the path.
#
# Budget, all measured on the live TuxedoCat calls (see pcm_capture's tx_minus_rx_origin_s, without
# which these numbers cannot be separated):
#     answerer's J start                          13.719 s (rx clock)
#     our rx sees it                              +280 ms  -- Asterisk's jitter buffer is on the
#                                                                    receive side only, so our rx is
#                                                                    ~280 ms behind our tx
#     confirm J, 31 symbols                       +9 ms
#     the 500 ms wait, then 50 ms guard silence   +550 ms
#     our tx to the peer                          +6 ms
#     ------------------------------------------------------------------
#     our S -> S-bar reaches the peer              ~845 ms
#     its deadline, 600 ms + RTD (286 ms)          886 ms
#
# So the old setting landed at ~845 ms against an 886 ms deadline: inside, by 37 ms. That is the
# deadlock. It is not a large lag -- it is a 4% margin, which is why it looks intermittent and why
# every earlier attempt to reason about it from a single capture went wrong.
#
# Cutting the wait to 50 ms puts S on the line at ~395 ms after the answerer's J started and turns a
# 37 ms margin into roughly 490 ms. Per 10.1.3.3 the answerer repeats J "until interrupted", so
# overlapping its J is the intended behaviour, not a collision to be avoided by waiting.
P3_POST_J_WAIT_SECS = 0.050

# The caller's phase-3 TRN (11.3.1.1: at least 512T).
P3_CALL_TRN_SYMBOLS = 1024

# Work budget for draining a late Phase-3 equalizer backlog. The paired
# impairment runs qualified 384 symbols as the default: it keeps the measured
# catch-up batch below one 20 ms media interval while still draining faster
# than the observed symbol arrival rate. Set the environment variable to 0 to
# restore the historical drain-to-J behavior, or to another positive value
# for controlled qualification.
try:
    P3_RX_SYMBOL_BUDGET = int(os.environ.get('V34_P3_RX_SYMBOL_BUDGET', '384'))
except ValueError as exc:
    raise RuntimeError('V34_P3_RX_SYMBOL_BUDGET must be an integer') from exc
if P3_RX_SYMBOL_BUDGET < 0:
    raise RuntimeError('V34_P3_RX_SYMBOL_BUDGET must be non-negative')
try:
    P4_RX_SYMBOL_BUDGET = int(os.environ.get('V34_P4_RX_SYMBOL_BUDGET', '160'))
except ValueError as exc:
    raise RuntimeError('V34_P4_RX_SYMBOL_BUDGET must be an integer') from exc
if P4_RX_SYMBOL_BUDGET < 0:
    raise RuntimeError('V34_P4_RX_SYMBOL_BUDGET must be non-negative')

# One RTP media frame at 8 kHz. Acquired Phase-3/4 tracking is serviced once
# per frame when packet polling is on.
RTP_PACKET_SAMPLES = FS // 50


def tracking_packet_poll_enabled(environ=None) -> bool:
    """Packet polling is enabled only when explicitly set to 1.

    The engine default is off. The packaged runtime exports
    V34_TRACKING_PACKET_POLL=1 (packaging/native_runtime.py); lab DCE runs
    without that setting poll Phase 4 every 100 ms (caller) or 50 ms
    (answerer). With the 160-symbol cap that serviced 1600 or 3200 symbols/s
    against up to 3429 arriving, and the 2026-11-09 Astound calls answered the
    peer's MP about 2 s late (lab/ASTOUND_V34_PHASE4_SERVICE_RATE_2026-11-09.md).
    """
    environ = os.environ if environ is None else environ
    return environ.get('V34_TRACKING_PACKET_POLL') == '1'


def p4_feed_budget(packet_poll: bool, budget: int) -> int | None:
    """Phase-4 symbols to consume in one poll, or None to drain.

    The cap bounds work per media frame and is only fast enough at packet
    cadence. On the slower fixed cadence it would fall behind the line, so
    that path drains to the current audio as it did before the cap existed.
    """
    return (budget or None) if packet_poll else None
try:
    V34_DATA_RX_SYMBOL_BUDGET = int(os.environ.get('V34_DATA_RX_SYMBOL_BUDGET', '96'))
except ValueError as exc:
    raise RuntimeError('V34_DATA_RX_SYMBOL_BUDGET must be an integer') from exc
if V34_DATA_RX_SYMBOL_BUDGET < 0:
    raise RuntimeError('V34_DATA_RX_SYMBOL_BUDGET must be non-negative')


class RxPace:
    """The audio one receive call brings, which the limits on the work of one call have to go with.

    The limits above are for 20 ms of audio. With a far end that sends 30, 40 or 60 ms per packet, 96 symbols a call
    are fewer than arrive (3429 baud: 103, 137, 206), and the receiver fell behind for as long as the call lasted. The
    length is followed quickly upward and slowly downward, so that every steady packet length is kept up with, while one
    long block (packets joined after a stall, the filling of a gap) is still caught up with over many calls.
    """

    def __init__(self):
        self.samples = float(RTP_PACKET_SAMPLES)

    def arrived(self, n: int) -> None:
        if n > self.samples:
            self.samples = min(float(n), self.samples * 9 / 8)
        else:
            self.samples = max(float(n), self.samples * 63 / 64, float(RTP_PACKET_SAMPLES))

    def symbols(self, budget: int) -> int:
        """``budget`` symbols per 20 ms, for a call of the present length (0: no limit)."""
        return math.ceil(budget * self.samples / RTP_PACKET_SAMPLES)


# How many symbols of the answerer's phase-4 TRN to run through the equalizer before we start MP.
# 11.4.1.1.2 permits continuing TRN for up to 2000 ms before "ceasing to transmit TRN and send
# sequence MP", i.e. the wait is on our receiver converging, and 2000 ms at 3200 baud is ~6400
# symbols -- so this is a conservative fraction of the allowance. It must be a burn-in on the
# equalizer and not trn_end: trn_end is detected from mismatches against the expected TRN index,
# which only start once the *peer* sends MP, so gating on it deadlocks (both sides wait for MP
# that neither will send).
P4_MP_BURNIN_SYMBOLS = 256
def mp_clean_mse(constellation: int = 16, symbols: int = 47, p_clean: float = 0.5) -> float:
    """Equalizer mse (normalized, as Phase3Rx reports it) at which a whole MP frame of ``symbols`` symbols on the
    ``constellation``-point phase-4 set arrives without a symbol error with probability ``p_clean``. A type-1 MP is
    188 bits, 47 symbols at 16 points (10.1.3.9: MP is sent on the points J announced). Nearest-neighbour symbol error
    rate of the square 16-point set (minimum distance 2/sqrt(10) at unit power, 3 neighbours on average) or QPSK."""
    d_half, nn = (1 / math.sqrt(10), 3.0) if constellation == 16 else (1 / math.sqrt(2), 2.0)
    ser_max = 1 - p_clean ** (1 / symbols)
    lo, hi = 1e-5, 1.0
    for _ in range(60):
        mse = math.sqrt(lo * hi)
        ser = nn * 0.5 * math.erfc(d_half / math.sqrt(mse / 2) / math.sqrt(2))
        lo, hi = (mse, hi) if ser < ser_max else (lo, mse)
    return lo


# Our J asks the far end for a 16-point phase-4 TRN (and MP, sent on the same points) only when our receiver leaves
# room for 16-point decisions: phase-3 equalizer mse at most the mse at which a 16-point MP still arrives intact half
# the time (~0.030). The earlier fixed 0.05 was calibrated (linesim + offline pair, 2026-11-25: MP decoded at
# 0.021-0.045, never at 0.058-0.075) while every phase-3 fit carried a 0.021 floor from an unscaled PP reference
# (v34_rx.pp_reference); without it those calls sit at ~0.001-0.025 and ~0.038-0.055, either side of this bound.
# 4 points is always allowed (10.1.3.3) and B1/data rates are unaffected.
P4_16PT_MAX_MSE = mp_clean_mse(16)
# MP also waits for enough converged TRN to measure the receive rate on (Phase4Receiver.trn_rate_window), unless the
# peer's TRN has already ended or this many symbols have passed (TRN may run 2000 ms, 11.4.1.1.2; this is ~260 ms).
P4_MP_RATE_MAX_SYMBOLS = 896

# Maximum wait for the answerer's Phase-4 TRN and its first MP. 11.4.1.2.2
# bounds answerer TRN at 2000 ms plus round-trip delay. After that it sends MP;
# allow one complete Type-1 MP frame to arrive before diagnosing no-MP. This
# is measured from the first TRN symbol, not the inferred TRN-end estimate:
# that estimate can be a false early transition while a peer is still sending
# a clean TRN (Wizard's Rainbow, 2026-12-13).
P4_ANSWER_TRN_MAX_S = 2.0
P4_MP_TYPE1_BITS = 188


def p4_no_mp_symbol_limit(baud: float, rtd_samples: int | None, constellation: int) -> int:
    """Maximum TRN plus one Type-1 MP frame, counted from the first TRN symbol.

    Phase4Receiver.idx starts at the first TRN symbol (its equalizer starts at
    k_trn=16 after the acquired S-bar), so this is directly comparable with
    len(rcv.idx). The caller must have a measured RTD before using this bound.
    """
    if baud <= 0:
        raise ValueError("Phase-4 baud must be positive")
    if rtd_samples is None:
        raise ValueError("Phase-4 no-MP bound requires a measured round-trip delay")
    if constellation not in (4, 16):
        raise ValueError("Phase-4 constellation must be 4 or 16 points")
    rtd_s = max(0, int(rtd_samples)) / FS
    trn_symbols = math.ceil((P4_ANSWER_TRN_MAX_S + rtd_s) * baud)
    bits_per_symbol = 4 if constellation == 16 else 2
    mp_symbols = math.ceil(P4_MP_TYPE1_BITS / bits_per_symbol)
    return trn_symbols + mp_symbols


def _trn_rate_ready(rcv) -> bool:
    if not hasattr(rcv, "trn_rate_window"):
        return True
    return (rcv.trn_rate_window() is not None or rcv._end_est is not None or rcv.trn_end is not None
            or len(rcv.idx) >= P4_MP_RATE_MAX_SYMBOLS + rcv.TRN_RATE_MIN_START - v34_rx.Phase4Receiver.TRN_RATE_MIN_START)

P4_CALL_TRN_FILL_SYMBOLS = 128                           # TRN continuation block while our receiver burns in
P4_TRN_SYMBOLS = 1500                                    # the caller's phase-4 TRN (11.4.1.1.2: at least 512T, at most 2000 ms)


def p4_stall_reason(*, got_ack: bool, e_sent: bool, b1_seen: bool, idle_samples: int, baud: float,
                    rtd_samples: int | None, frames: int, peer: str = "answerer") -> str | None:
    """Why phase 4 has stalled after the answerer's MP, or None while it is still progressing.

    The answerer repeats MP back to back until it sends E, so a stream that stops decoding after its MP (no MP',
    no E) is not coming back by waiting: it has gone on to E and data we could not read (live 2026-11-24: one MP'
    frame then E, neither decoded, and the call sat out the 45 s connect timeout). The same holds once we have sent
    E: the answerer's E and B1 follow its MP' at once, so if neither has decoded a round trip later they went by
    under noise. A retrain (11.5) is the recovery the protocol has for a phase that broke. ``idle_samples``: receive
    samples since phase 4 last made progress (a new MP frame or B1)."""
    waiting_for = None if not got_ack else ("E/B1" if e_sent and not b1_seen else None)
    if got_ack and waiting_for is None:
        return None
    bound = max(int(0.5 * FS), int(16 * 188 / 4 / baud * FS)) + (int(rtd_samples or 0) if got_ack else 0)
    if idle_samples <= bound:
        return None
    missing = waiting_for or "MP' or E"
    return (f"{peer} MP stream stopped decoding after {frames} frames without {missing} "
            f"({idle_samples / FS:.2f} s)")


def e_overdue(modem, since: int, round_trips: int, peer_info0: dict | None) -> str | None:
    """11.4.2.1.2 and 11.4.2.2.2: no E 2500 ms and so many round trips after our own part of phase 4 began (30 s when the
    far end's CME bit says that something on its line takes long): retrain. ``P4_E_SLACK_S`` more for what the receiver
    takes to read it. A far end that repeats MP for ever, or sends nothing, is not coming back by waiting."""
    limit = 30.0 if (peer_info0 or {}).get("cme") else 2.5 + round_trips * (modem.rtd_samples or 0) / FS
    waited = (modem.rx_t - since) / FS
    return None if waited <= limit + P4_E_SLACK_S else f"no E from the far end {waited:.1f} s into phase 4 (11.4.2)"


P4_E_SLACK_S = 1.5


def withhold_mp(env=None) -> bool:
    """TEST HOOK ``V34_TEST_WITHHOLD_MP=1``: never send MP, so the answerer cannot enter data mode (used to ask whether a path
    fault appears without a data phase, lab/V34_QUEENS_LIVE_GUARD_CHECK.md). After the queued TRN the caller then sends silence."""
    return (os.environ if env is None else env).get("V34_TEST_WITHHOLD_MP") == "1"


def p4_trn_symbol_count(baud: float, env=None) -> int:
    """Symbols of TRN the caller sends in phase 4. ``V34_P4_TRN_SYMBOLS`` lengthens it for experiments (lab/V34_QUEENS_LIVE_GUARD_CHECK.md:
    does the Queens freeze move with the start of data?); the result is held between 512 symbols and 2000 ms of symbols.
    Without the variable it is the long-standing 1500, whatever the baud rate."""
    env = os.environ if env is None else env
    raw = env.get("V34_P4_TRN_SYMBOLS")
    if raw is None:
        return P4_TRN_SYMBOLS
    try:
        want = int(raw)
    except ValueError:
        return P4_TRN_SYMBOLS
    return max(512, min(want, int(2.0 * baud)))




def mp_acknowledged(frames) -> bool:
    """True once the answerer has acknowledged our MP: an MP' (ack 1), or an E that follows one.

    A bare E does not count: 20 ones in the descrambled stream are an E to the receiver, and a steady tone decodes to such a run
    (lab/V34_LCP1_REPLAY.md)."""
    seen = False
    for f in frames:
        if isinstance(f, dict) and f["ack"]:
            seen = True
        elif f == "E" and seen:
            return True
    return seen


def acquire_phase4(R, x, trn, channel, tried=None):
    """Find the answerer's S-bar + TRN in ``x``: the first 200 TRN symbols tell it from anything else. 20 ms lost there
    can take more than half of them at 3429 baud, and what is left is then too little to go by, so a search that failed
    over lost audio is repeated on 400. TRN is at least 512T (11.4.1.2.1), and the caller has 700 in hand already.

    Only if the audio was lost where the first search came closest, and once for each such place (``tried``): the caller
    asks again every 100 ms, and a stretch already searched whole gives the same answer."""
    def find(count):
        return R.acquire(x, search=int(3.0 * FS), seq=np.concatenate([v34_tx.s_signal(16, True), trn[:count]]),
                         min_metric=0.7, channel=channel, opening=16)

    got = find(200)
    near = getattr(R, "last_best", None)
    if got is not None or near is None or not R.lost_within(near["lag"], 416 + 2 * R.LEAD):
        return got
    if len(x) < near["lag"] + (416 + 2 * R.LEAD) * R.spl:
        return None                                     # not all of it is in yet
    tried = set() if tried is None else tried
    if near["lag"] in tried:
        return None
    tried.add(near["lag"])
    return find(400)


def follow_echo_in_phase4(engine, rcv, source):
    """Let the far-echo canceller see the decision error of the far end's TRN and MP, as in an exchange and in data.

    Our echo can move while the two sides trade MPs. Against the received signal the canceller takes seconds to find
    that; B1 comes a round trip or two later, was read over the misplaced echo and failed, and the call paid a full
    retrain (step matrix, ``before-e``). From the equalizer's burn-in, when its decisions can be trusted, to E: B1 is
    captured undecided, and data mode attaches its own."""
    eq = rcv.eq
    if rcv.b1_symbol is not None:
        eq.residual_tap = None
    elif eq.residual_tap is None and len(rcv.idx) >= P4_MP_BURNIN_SYMBOLS:
        from v34_rate_live import KnownSignalEcho
        KnownSignalEcho.attach(engine, eq, source)


class V34Caller:
    def __init__(self, rms: float = v34_tx.NOMINAL_TX_RMS, info0: dict | None = None, log=None, symbol_rates=None, data_rate: int = 4800, min_data_rate: int = 2400):
        self.data_rate = data_rate
        self._data_rate_initial = data_rate
        self._min_data_rate = min_data_rate
        self._local_mp = v34_negotiation.offer(data_rate, minimum=min_data_rate)
        self.negotiated = None
        self.rx_rate = 0
        self.call_rate = data_rate                           # initial transmit rate ceiling
        # Phase-4 training constellation, latched when phase 4 starts.  It is deliberately a snapshot and not a
        # property of data_rate: the MP exchange can lower data_rate (see _fill_mp) but the training signals
        # already on the wire stay on the constellation J announced, so it must not move mid-phase-4.
        self._p4_c = v34_tx.constellation_for_rate(data_rate)
        self._rx_p4_c = self._p4_c
        self.bit_source = None                              # optional: callable -> next line bit (V.42 layer)
        self.bit_sink = None                                # optional: callable(list of descrambled bits)
        # Low rates fit the mandatory 2400-baud channel. Prefer its narrower
        # occupied band; an explicit symbol-rate request remains available for diagnostics.
        self.symbol_rates = v34_negotiation.symbol_rates_for(
            self._local_mp['mask'], symbol_rates if symbol_rates is not None else ([2400] if data_rate <= 4800 else None))
        self.rms = self._nominal_rms = rms
        self.amp = rms * math.sqrt(2)                      # peak amplitude of a nominal-power sinusoid
        self.t = 0                                         # samples transmitted so far
        self.rx_t = 0
        self._rx_media_anchor: tuple[int, float] | None = None
        self._tx_media_anchor: tuple[int, float] | None = None
        self.events: list[tuple[int, str]] = []
        self.stage = "silence75"
        self._log = log
        self._tracking_packet_poll = tracking_packet_poll_enabled()
        self._rx_pace = RxPace()
        self._connected_rate_enabled = os.environ.get('V34_CONNECTED_RATE') == '1'
        self._data_rx_stage_profile = [] if os.environ.get(
            'V34_DATA_STAGE_PROFILE') == '1' else None
        if self._tracking_packet_poll:
            self._ev('packet polling enabled for acquired phase-three/four tracking')
        self._info0 = info0 or dict(v34_negotiation.INFO0)
        self._queue: list = []                             # sources to play after the current one
        self._src = Silence(int(0.075 * FS))
        self._actions: list[tuple[int, object]] = []       # (tx sample, callable)
        self._rx = np.zeros(0)                             # all received audio (float)
        self._kept_audio = KeptAudio()                     # where it is
        # the far-end hybrid's echo of our own signal, cancelled once our probe has shown the path (v34_echo)
        self._ec = FarEchoCanceller() if os.environ.get('V34_ECHO_CANCEL', '1') != '0' else None
        if self._ec is not None:
            self._ec.log = self._ev
        self.lost_too_long = False                         # the freeze guard saw the stream lost for longer than V34_FREEZE_LIMIT_S
        self._freeze = None
        self.answerer_retrain = False                      # data mode: the answerer sent tone A for > ANSWERER_RETRAIN_S (it initiated a retrain)
        self._tone_a_run = 0
        if os.environ.get('V34_FREEZE_GUARD') == '1':
            from v34_freeze_guard import FreezeGuard
            self._freeze = FreezeGuard()
        self._wins = 0                                     # analysis windows processed
        self._w2400: list[complex] = []                    # per-window coherent sum at 2400 Hz
        self._coh: list[float] = []
        self._lvl: list[float] = []
        self.info0a: dict | None = None
        self._peer_info0: dict | None = None               # INFO0a of the core a retrain replaced
        self._info_checked = 0
        self._info0a_last = None
        self._info0_ack_sent = False
        self._info0_repeats = 0                          # INFO0c repeats sent while INFO0a was missing (11.2.2.1.1)
        self._info0_repeat_t = None
        self.b_reversal_t: int | None = None
        self._b_reversal_rx: int | None = None
        self.rtd_samples: int | None = None
        self._a_rev_seen = 0
        self.a_reversals: list[float] = []
        self.probe_start: int | None = None
        self._toneb2_t0 = None
        self.b2_reversal_t = None
        self.l_started = False
        self.l2_start_t = 1 << 60
        self.l2_planned_end_t = 1 << 60                           # tx sample at which the planned L2 ends
        self._b2_win = None                               # receive analysis window of the second tone B reversal
        self._b2_emitted: tuple[float | None, int] | None = None   # (media time, rx sample) our second B reversal left
        self._rerange_checked: float | None = None        # the last answerer reversal judged for re-ranging
        self._p3_j_at: int | None = None             # rx_t when the peer's J was first decoded
        self.info1a = None
        self._p4_long_tried = set()                       # places acquire_phase4 has searched at length
        self._trn_measured = {}                           # symbol rate -> receive rate (x2400) its TRN last measured
        self._b1_shortfall = 1.0                          # v34_rate_live: how much worse B1 read than data mode before it
        self._concealed = []                              # (start sample, length) of concealed rx audio, in rx_t units
        self.l1_start = None
        self._probe_retries = 0
        self._info1_retries = 0
        self._info1c_signal = None                     # as last sent, for a repeat (_send_info1c_again)
        self._info1c_end = 0
        self._info1c_repeats = 0
        self._info1c_asked = 0                         # INFO1c sent again because INFOMARKSa asked for it
        self._info1c_looks = None                      # what _info1c_wander has measured since INFO1c
        self._phase_retrains = 0
        self.e_sent = False
        self._tx_underrun_seen = 0
        self._tx_lock = threading.RLock()                  # the DCE's sender thread calls tx() while rx() splices the TX queue
        self._callback_trace = None
        if os.environ.get('V34_CALLBACK_TRACE') == '1':
            from v34_evidence import CallbackTrace
            try:
                limit = int(os.environ.get('V34_CALLBACK_TRACE_MAX_RECORDS', '20000'))
            except ValueError:
                limit = 20000
            self._callback_trace = CallbackTrace(self, limit)
        # Set when the handshake cannot continue (e.g. the peer picked a symbol rate we do not
        # implement). V34Modem reads this and fails the call; nothing else should advance.
        self.failed_reason: str | None = None

    # -- helpers ----------------------------------------------------------------------------------------------
    def _ev(self, text: str) -> None:
        self.events.append((self.rx_t, text))
        from v34_evidence import semantic
        semantic(self, text)
        if self._log:
            self._log(f"[{self.rx_t / FS:7.3f}s] {text}")

    def _play(self, src, then=None) -> None:
        self._src = src
        self._queue = list(then or [])

    # -- transmit ---------------------------------------------------------------------------------------------
    def tx(self, n: int) -> np.ndarray:
        trace = getattr(self, '_callback_trace', None)
        if trace is None:
            return self._tx_callback(n)
        with trace.scope('tx', n):
            return self._tx_callback(n)

    def _tx_callback(self, n: int) -> np.ndarray:
        work = getattr(self,'_info1c_work',None) if self.stage=='info1c_preparing' else None
        started = time.perf_counter() if work is not None else None
        with self._tx_lock:
            out = self._tx_locked(n)
            u = getattr(self._qam, 'underrun_symbols', 0) if getattr(self, '_qam', None) is not None else 0
            if u > self._tx_underrun_seen:
                self._ev(f"TX underrun: {u - self._tx_underrun_seen} zero symbols rendered at stage {self.stage}")
                self._tx_underrun_seen = u
            if self._ec is not None:
                self._ec.push_tx(out)
            if work is not None:
                work.record_tx(time.perf_counter()-started,n)
            return out

    def _tx_locked(self, n: int) -> np.ndarray:
        out = []
        need = n
        while need > 0:
            if self._actions and self._actions[0][0] <= self.t:
                _, fn = self._actions.pop(0)
                fn()
                continue
            limit = need if not self._actions else min(need, self._actions[0][0] - self.t)
            chunk = self._src.read(limit)
            if len(chunk) < limit:                         # source exhausted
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

    def _at(self, tx_sample: int, fn) -> None:
        self._actions.append((tx_sample, fn))
        self._actions.sort(key=lambda a: a[0])

    def set_rx_media_deadline(self, deadline: float) -> None:
        """Anchor the next RX sample to its monotonic RTP media time."""
        self._rx_media_anchor = (self.rx_t, float(deadline))

    def set_tx_media_deadline(self, deadline: float) -> None:
        """Anchor the next generated TX sample to its RTP media deadline."""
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

    # -- receive ----------------------------------------------------------------------------------------------
    def note_concealed(self, start: int, n: int) -> None:
        """The receiver replaced ``n`` lost samples starting at ``start`` (this caller's rx_t clock) with concealment audio."""
        from v34_transport import note_concealed
        note_concealed(self,start,n)
        v34_datarx.mark_data_state_gap(self,start,n)
        self._concealed.append((int(start), int(n)))
        if len(self._concealed) > 256:
            del self._concealed[:-256]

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

    ANSWERER_RETRAIN_S = 0.080                              # 11.5.1.2: respond after more than 50 ms of tone A; 80 ms rides out one block
    TONE_A_MIN_RMS = 100.0
    TONE_A_LINE_FRACTION = 0.9

    @classmethod
    def _is_tone_a(cls, x) -> bool:
        """Tone A at 2400 Hz, with optional guard for peer interoperability.

        V.34 10.1.2.1 specifies an 1800 Hz guard. SmartLink's observed
        data-mode retrain omits it. Require a strong 2400 Hz component and
        concentrated line energy; 1800 Hz alone is never a request.
        The opt-in watcher separately requires 80 ms of consecutive blocks.
        """
        n = len(x)
        total = float(np.dot(x, x))
        if n < 80 or total < n * cls.TONE_A_MIN_RMS ** 2:
            return False
        a, b, c, d = np.dot(_tone_a_lines(n), x).tolist()
        tone, guard = (a * a + b * b) * 2.0 / n, (c * c + d * d) * 2.0 / n
        return tone > 0.1 * max(tone, guard) and tone + guard >= cls.TONE_A_LINE_FRACTION * total

    def _watch_for_answerer_retrain(self, x) -> None:
        """Data mode only (V34_ANSWERER_RETRAIN=1): tone A is how the answerer starts a retrain (11.5.2.1); data audio is broadband."""
        if self.answerer_retrain or (not getattr(self, '_connected_rate_enabled', False)
                and not dsp_native.is_on('V34_ANSWERER_RETRAIN')):
            return
        for packet in packets_of(x):
            self._tone_a_run = self._tone_a_run + len(packet) if self._is_tone_a(packet) else 0
        if self._tone_a_run >= self.ANSWERER_RETRAIN_S * FS:
            self.answerer_retrain = True
            self._ev(f'answerer sent tone A for {self._tone_a_run / FS * 1000:.0f} ms in data mode: it initiated a retrain (11.5.2.1)')

    def rx(self, x) -> None:
        trace = getattr(self, '_callback_trace', None)
        if trace is None:
            return self._rx_callback(x)
        with trace.scope('rx', len(x)):
            return self._rx_callback(x)

    def _rx_callback(self, x) -> None:
        # Preparation shares this callback with filtering and tone analysis;
        # account for that service before spending its work allowance.
        callback_started = time.perf_counter()
        startup_started = callback_started if self.stage == 'info1c_preparing' else None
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
        rate_active = getattr(self, '_connected_rate', None) is not None
        if getattr(self, '_rx_state', None) is not None or rate_active:
            self._watch_for_answerer_retrain(x)
        self._rx = self._kept_audio.followed_by(self._rx, x)
        self.rx_t += len(x)
        if getattr(self,'_rx_state',None) is None and not rate_active:
            self._analyze()
        if startup_started is None:
            self._step()
            if self.stage == 'info1c_preparing':        # begun just now, and its first step has run
                self._info1c_work.charge(time.perf_counter()-callback_started,len(x))
        else:
            self._info1c_callback_started = startup_started
            self._info1c_packet_samples = len(x)
            work = self._info1c_work
            preparation_before = work.total_seconds
            try:
                self._step()
            finally:
                # Includes publication and its logging; the final summary's
                # own serialization is outside this service-time measurement.
                work.record_callback(work.total_seconds-preparation_before,
                                     time.perf_counter()-startup_started,len(x),'core-rx-before-summary')
                self._info1c_callback_started = None
                self._info1c_packet_samples = None
                if work.done:
                    self._report_info1c_work(work)

    def _analyze(self) -> None:
        total = len(self._rx) // WIN
        k = np.arange(WIN)
        while self._wins < total:
            i = self._wins * WIN
            seg = self._rx[i:i + WIN]
            seg = seg - _P2_NUISANCE @ seg
            z = seg * np.exp(-2j * math.pi * 2400.0 * (i + k) / FS)
            w = z.sum()
            self._w2400.append(w)
            size = np.abs(z).sum()
            self._coh.append(abs(w) / (size + 1e-9))
            self._lvl.append(float(size / WIN))
            self._wins += 1
            self._detect_reversal()

    def _steady(self, j: int) -> bool:
        return j >= 0 and self._coh[j] > 0.45 and self._lvl[j] > 60

    def _detect_reversal(self) -> None:
        j = self._wins - 1
        again = self._reversal_again
        if again is not None and len(self._rx) >= again + 3 * WIN - 18:
            self._reversal_again = None
            self._consider_reversal(again - 18, last=True)
        if j < 12:
            return
        # windows j-2 and j steady and opposite in phase, window j-1 (the transition) not required to be
        if not (self._steady(j) and all(self._steady(m) for m in range(j - 11, j - 1))):
            return
        if (self._w2400[j] * np.conj(self._w2400[j - 2])).real >= 0:
            return
        self._consider_reversal((j - 2) * WIN)

    _reversal_again = None                       # where a reversal is to be fitted once more

    def _consider_reversal(self, i0: int, last: bool = False) -> None:
        """Locate the transition in the three windows from ``i0``: fit +-A cos(wt+phi) with a sign change at s, least
        squares. A line and the far end's filter smear it, mostly ahead of it, so how well the fit explains it depends on
        where it falls in the three windows: 0.07 to 0.6 for one and the same reversal. One that doesn't fit is fitted
        again with little ahead of it and more after it, where they did."""
        n = 3 * WIN
        tt = i0 + np.arange(n)
        x = self._rx[i0:i0 + n]
        c, sn = np.cos(2 * math.pi * 2400.0 * tt / FS), np.sin(2 * math.pi * 2400.0 * tt / FS)
        gc, gs = np.cos(2 * math.pi * 1800.0 * tt / FS), np.sin(2 * math.pi * 1800.0 * tt / FS)
        bc, bs = np.cos(2 * math.pi * 1200.0 * tt / FS), np.sin(2 * math.pi * 1200.0 * tt / FS)
        best, at, tone_energy = None, WIN, 0.0
        for s in range(WIN - 4 if not last else 8, 2 * WIN + 5):
            sg = np.where(np.arange(n) < s, 1.0, -1.0)
            # Neither the optional guard tone nor the echo of our own tone B reverses with tone A.
            m = np.stack([sg * c, sg * sn, gc, gs, bc, bs], axis=1)
            coef, res, *_ = np.linalg.lstsq(m, x, rcond=None)
            err = float(np.sum((x - m @ coef) ** 2))
            if best is None or err < best:
                best, at = err, s
                tone_energy = float(np.sum((m[:,:2] @ coef[:2])**2))
        t_rev = i0 + at
        # A sign change in one demodulation window can also come from INFO0
        # DPSK during peer recovery. Require the existing three-window fit to
        # explain the waveform; do not wait for additional post-reversal audio.
        # Normalize by fitted A power: a loud optional guard must not hide a
        # bad reversal fit by inflating the denominator.
        nmse = float(best / (tone_energy + 1e-9))
        if not hasattr(self, '_reversal_candidates'):
            self._reversal_candidates = []
        if len(self._reversal_candidates) < 128:
            self._reversal_candidates.append(dict(sample=t_rev, nmse=nmse, accepted=nmse<=0.2))
        if nmse > 0.2:
            if not last:
                self._reversal_again = t_rev
            return
        # Enforce the duplicate-reversal spacing against fitted transition
        # times. Using the end of the preceding analysis window can reject a
        # valid event exactly 400 samples later by up to 24 samples, depending
        # on its phase within that window (seen on the paired-DCE +100 ppm
        # capture r19, where a clean fit at Δ=400 was discarded as Δ=396).
        if self.a_reversals and t_rev - self.a_reversals[-1] < 400:
            return
        self.a_reversals.append(float(t_rev))
        self._ev(f"tone A phase reversal #{len(self.a_reversals)} at sample {t_rev}")

    def _restart_ranging(self) -> None:
        """11.2.2.1.3: no second Tone A reversal within 2000 ms; start the INFO0c/Tone B exchange again."""
        self.a_reversals.clear()
        self._reversal_again = None
        self.b_reversal_t = self._b_reversal_rx = None
        self._forget_b2()
        self._probe_retries = 0
        self._info0_ack_sent = True
        self._send_info0(ack=1)
        self.stage = "info0_ack"

    def _forget_b2(self) -> None:
        """Drop what belonged to the last second B reversal; the next probing exchange starts its own."""
        self._b2_win = self._b2_emitted = self._rerange_checked = None

    # -- the state machine ----------------------------------------------------------------------------------
    def _step(self) -> None:
        if self.failed_reason:
            return                                   # terminal: V34Modem turns this into NO CARRIER
        st = self.stage
        if st == "silence75" and self._src.done:
            self.stage = "info0"
            self._send_info0(ack=0)
        elif st in ("info0", "info0_ack"):
            self._try_info0a()
        if self.stage == "info0" and self.info0a is None and self.a_reversals:
            self._info0_recovery()
        if self.stage == "info0" and self.info0a is not None:
            # Normal 11.2.1.1.2 keeps Tone B continuous. Repeating INFO0c
            # belongs to recovery after repeated INFO0a (11.2.2.1.1).
            self.stage = "info0_ack"
            self.a_reversals.clear()
        if (self.stage == "info0_ack" and self.b_reversal_t is None
                and isinstance(self._src, ToneSrc) and self.a_reversals):
            # Duplex 11.2.1.1.3: respond to the FIRST A reversal after 40 ms.
            first = int(self.a_reversals[0])
            self._schedule_first_b(first)
        if self.stage == "b_done" and len(self.a_reversals) >= 2:
            t_ar = int(self.a_reversals[1])
            received_at = self._rx_sample_media_time(t_ar)
            emitted_at = getattr(self, '_first_b_emitted_media', None)
            self.rtd_samples = (max(0, int(round((received_at-emitted_at-.040)*FS)))
                                if received_at is not None and emitted_at is not None else
                                max(0, t_ar - self._b_reversal_rx - int(0.040 * FS)))
            self._ev(f"round trip delay estimate {self.rtd_samples / FS * 1000:.1f} ms")
            self.stage = "probing"
            self.probe_start = t_ar
            self._ranging_confirmed = False
        elif self.stage == "b_done" and self.rx_t - self._b_reversal_rx >= 2 * FS:
            self._ev("second A reversal timeout: restarting INFO0c exchange")
            self._restart_ranging()
        if self.stage == "probing":
            self._probing()
        if self.stage == "toneB2":
            self._toneB2()
        if self.stage == "info1c_preparing":
            self._advance_info1c()
        if (self.stage in self.PHASE_RETRAIN_STAGES or self._awaiting_b1_after_e()) and self._phase_retrain_due():
            return
        if self.stage != "data" or self._p4_since is not None:
            self._watch_startup()
        if self.stage == "info1c_sent":
            self._try_info1a()
        elif self.stage == "phase3":
            self._phase3_rx()
        elif self.stage == "p3_tx":
            self._phase3_wait_s()
        elif self.stage in ("p4_trn", "p4_mp"):
            self._phase4_rx()
        elif self.stage == "data":
            if self._rx_b1 is None:
                self._phase4_rx()
            else:
                self._data_rx()

    PHASE3_SLACK_S = 3.0                                       # for reading what came, as the answerer's P3_STALL_S
    _p4_since = None                                           # receive counter at our J': E is due from here

    def _watch_startup(self) -> None:
        """The far end can miss a signal of ours and stay where it is without a sign, at every step after
        INFO1c. Nothing then changes any more, so each step has its bound and a retrain (11.5.1.1) follows, on the call's
        budget of them."""
        if getattr(self, "p4_stalled", None) is not None or self.rtd_samples is None:
            return
        why, rtd = None, self.rtd_samples
        if self.stage in ("info1c_sent", "phase3") and self._info1c_signal is not None:
            # 11.3.2.1.1: J within 2800 ms and two round trips of INFO1c, and an MD before it if INFO1a said so.
            since = max(self.info1c_sent_t, self._info1c_end)
            md = 0.035 * int((self.info1a or {}).get("md_len", 0) or 0)
            if self.rx_t - since > (2.8 + md + self.PHASE3_SLACK_S) * FS + 2 * rtd:
                why = f"no {'J' if self.info1a else 'INFO1a'} {(self.rx_t - since) / FS:.1f} s after INFO1c (11.3.2.1.1)"
        elif self.stage == "p3_tx":
            # 11.4.2.1.1: the answerer's S within 600 ms and a round trip of the start of our J.
            if self.rx_t - self._p4_s_earliest > (0.6 + self.PHASE3_SLACK_S) * FS + rtd:
                why = f"no S from the answerer {(self.rx_t - self._p4_s_earliest) / FS:.1f} s after our J (11.4.2.1.1)"
        elif self._p4_since is not None and self.stage in ("p4_trn", "p4_mp", "data"):
            if self._rx_b1 is not None:
                self._p4_since = None
            else:
                why = e_overdue(self, self._p4_since, 2, self.info0a or self._peer_info0)
        if why:
            self.p4_stalled = why
            self._ev(why)

    INFO0_RECOVERY_GRACE_S = 0.15      # let a late INFO0a decode win before repeating INFO0c
    INFO0_RECOVERY_SPACING_S = 0.30    # INFO0c (82 ms) plus tone B between repeats
    INFO0_RECOVERY_MAX = 10

    def _info0_recovery(self) -> None:
        """V.34 11.2.2.1.1: Tone A detected before INFO0a was received, so repeatedly send INFO0c.

        A single-shot INFO0a that a network loss damaged leaves the caller in stage ``info0`` forever: the answerer has
        gone on to Tone A and its phase reversals, but the caller schedules its Tone B reversal only after INFO0a.
        The standard's remedy is to send INFO0c again (bit 28 stays 0, since INFO0a was not received); the answerer
        answers repeated INFO0c with a repeated INFO0a (11.2.2.2.1, Figure 18/V.34). Bounded, and only after a Tone A
        phase reversal proves the answerer is past its INFO0 and a short grace so a late decode is not pre-empted.
        Set V34_INFO0_RECOVERY=0 to disable.
        """
        if os.environ.get("V34_INFO0_RECOVERY", "1") == "0" or self._info0_repeats >= self.INFO0_RECOVERY_MAX:
            return
        if self.rx_t - self.a_reversals[0] < int(self.INFO0_RECOVERY_GRACE_S * FS):
            return
        if self._info0_repeat_t is not None and self.rx_t - self._info0_repeat_t < int(self.INFO0_RECOVERY_SPACING_S * FS):
            return
        self._info0_repeats += 1
        self._info0_repeat_t = self.rx_t
        self._ev(f"Tone A detected but no INFO0a received: repeating INFO0c (11.2.2.1.1, repeat {self._info0_repeats})")
        self._send_info0(ack=0)

    def _send_info0(self, ack: int) -> None:
        bits = vi.build_info0(**{**self._info0, "ack": ack})
        from v34_evidence import info_tx
        info_tx(self, bits)
        sig = vi.InfoModulator("call", amplitude=self.amp, guard=False).modulate(bits, tail_bits=2)
        self._play(ArraySrc(sig), [ToneSrc(1200.0, self.amp)])
        self._tone_b = None
        self._ev("sending INFO0c, then tone B")

    def _try_info0a(self) -> None:
        if self.rx_t < int(0.14 * FS) or self.rx_t - self._info_checked < FS // 50:
            return
        self._info_checked = self.rx_t
        lo = max(0, self.rx_t - int(1.5 * FS))
        got = __import__("v34_evidence").info_decoder(self, "answer", lo).decode(self._rx[lo:], "info0")
        if got:
            for frame in sorted(got, key=lambda f: f["_bit_index"]):
                at = lo + (frame["_bit_index"] + frame["_phase"] / 8) * FS / vi.BAUD
                if self._info0a_last is not None and at - self._info0a_last < 4 * FS / vi.BAUD:
                    continue  # phase searches and later polls can find the same frame
                repeated = self.info0a is not None
                self._info0a_last = at
                self.info0a = frame
                self._ev(f"INFO0a received: { {k: v for k, v in frame.items() if v and not k.startswith('_')} }")
                if (repeated and self.stage == 'probing' and self.l1_start is None
                        and at > self.probe_start):
                    # A DPSK transition can pass the short reversal fit. If no
                    # probe follows and a new valid INFO0a arrives, the peer is
                    # explicitly recovering its INFO0 exchange (11.2.2.1.1).
                    # Resume that exchange instead of waiting forever for L1.
                    self.a_reversals.clear()
                    self.b_reversal_t = self._b_reversal_rx = None
                    self.probe_start = None
                    self._probe_retries = 0
                    self._info0_ack_sent = True
                    self._send_info0(ack=1)
                    self.stage = 'info0_ack'
                    self._ev('repeated INFO0a without L1: resuming INFO0 recovery')
                    continue
                if (repeated and not frame.get('ack') and not self.a_reversals
                        and self.stage in ('info0', 'info0_ack')):
                    # 11.2.2.1.1: repeated unacknowledged INFO0a requires
                    # repeated INFO0c, including when our first reply was lost.
                    # Never splice a new reply into an in-flight INFO0c. Only
                    # replace its following Tone B, under the sender lock.
                    # One response per distinct received frame bounds the queue;
                    # acknowledged INFO0a / normal probing stops this recovery.
                    with self._tx_lock:
                        if isinstance(self._src, ToneSrc):
                            self._send_info0(ack=1)
                            self._info0_ack_sent = True

    def _schedule_first_b(self, first: int) -> None:
        # RX detection and TX generation run on different threads. The
        # desired point belongs to the shared media clock, not to whichever
        # TX cursor RX happens to observe before taking this lock.
        with self._tx_lock:
            if self.b_reversal_t is not None:
                return
            detected_at = self._rx_sample_media_time(first)
            desired = (self._tx_sample_for_media_time(detected_at + .040)
                       if detected_at is not None else None)
            self._first_b_emitted_media = None
            if desired is None:
                delay = max(0, first + int(.040*FS) - self.rx_t)
                due = self.t + delay
                self._b_reversal_rx = self.rx_t + delay
                mode = 'sample-fallback'
                self._ev('first B reversal timing fallback: missing RX or TX media anchor; using sample counters')
            else:
                due = max(self.t, desired)
                mode = 'media-clock'
            self._first_b_timing = dict(mode=mode, detected_a_media_time=detected_at,
                                        desired_tx_sample=desired)
            self.b_reversal_t = due
            self._at(due, self._do_b_reversal)
            self.stage = 'b_reversal_wait'
            self._ev(f"scheduled B reversal at tx sample {due}")
            from v34_evidence import emit
            emit(self, 'first-b-turnaround', 'tx', status='scheduled',
                 **self._first_b_timing, scheduled_tx_sample=due,
                 shortfall_samples=None if desired is None else due-desired)

    def _do_b_reversal(self) -> None:
        timing = getattr(self, '_first_b_timing', None)
        if timing is not None:
            desired = timing['desired_tx_sample']
            emitted_at = None
            if desired is not None and self._tx_media_anchor is not None:
                origin, deadline = self._tx_media_anchor
                emitted_at = deadline + (self.t-origin)/FS
                self._first_b_emitted_media = emitted_at
                # Keep the probe-ranging sample-domain consumer consistent
                # with the actual emission, including a late-target clamp.
                if self._rx_media_anchor is not None:
                    rx_origin, rx_deadline = self._rx_media_anchor
                    self._b_reversal_rx = rx_origin + int(round((emitted_at-rx_deadline)*FS))
            from v34_evidence import emit
            emit(self, 'first-b-turnaround', 'tx', status='emitted', **timing,
                 emitted_tx_sample=self.t, emitted_media_time=emitted_at,
                 shortfall_samples=None if desired is None else max(0,self.t-desired),
                 turnaround_ms=None if emitted_at is None else
                 1000*(emitted_at-timing['detected_a_media_time']))
        if isinstance(self._src, ToneSrc):
            self._src.reverse()
        else:                                              # the tone source may still be queued behind INFO0c
            for s in self._queue:
                if isinstance(s, ToneSrc):
                    s.reverse()
        self._ev("tone B phase reversal sent")
        self._at(self.t + int(0.010 * FS), self._b_silent)

    def _b_silent(self) -> None:
        self._play(Silence())
        self.stage = "b_done"
        self._ev("B finished, silent; waiting for the second A reversal")

    def _try_info1a(self) -> None:
        if (self.rx_t < self.info1c_sent_t or self._answer_infomarks() or self._send_info1c_again()
                or self.rx_t - self._info_checked < FS // 5):
            return
        self._info_checked = self.rx_t
        lo = max(0, self.info1c_sent_t - FS // 2)
        seen = __import__("v34_evidence").info_decoder(self, "answer", lo).decode_many(self._rx[lo:], ("info1a", "info0"))
        got = seen["info1a"]
        if not got and self._info0a_after_info1c(lo, seen["info0"]):
            return
        if not got and self._info1_retrain_due():
            return
        if not got and os.environ.get("V34_INFO_HOLE_TOLERANT") == "1":
            # Opt-in: a lost stretch of the single-shot INFO1a's tail (replaced by the receiver's repeat-the-last-frame
            # concealment) leaves its payload intact but fails the CRC (lab/V34_PSTN_EARLY_FAILURES.md). Accept it
            # only with the evidence recover_info1a_concealed / recover_info1a require, and say so.
            spans = [(a - lo, n) for a, n in self._concealed if a + n > lo]
            rec = vi.recover_info1a_concealed(self._rx[lo:], spans) if spans else None
            how = None
            if rec:
                how = (f"{rec['_concealed_samples'] / FS * 1000:.0f} ms of loss concealment over its CRC/fill bits")
            else:
                rec = vi.recover_info1a(self._rx[lo:])
                if rec:
                    how = f"a {rec['_dropout_ms']:.0f} ms media dropout over its CRC/fill bits"
            if rec:
                self._ev(f"INFO1a CRC failed but the frame ends in {how}; payload identical on "
                         f"{rec['_support_phases']} of 8 timing phases and plausible; accepting it UNVERIFIED "
                         f"(V34_INFO_HOLE_TOLERANT=1)")
                got = [rec]
        if got:
            self.info1a = got[0]
            # Log what the peer chose before acting on it: if the rate turns out to be one we do
            # not implement, the reason is only visible in this line.
            self._ev(f"INFO1a received: { {k: v for k, v in got[0].items() if not k.startswith('_')} }")
            if self._setup_phase3():
                self.stage = "phase3"

    INFO1_RETRY_WAIT_S = 0.700
    INFO1_RETRY_MAX = 3
    INFO1_MARKS_WAIT_S = 0.300                              # after a round trip: the far end reads INFO1c and stops asking

    INFO1A = vi.FRAME_LENGTH['info1a'] * FS // vi.BAUD                      # samples of a whole INFO1a
    # Bits an INFO1a can go without a turn of its carrier: the empty one, from the last 1 of its sync to the first of its
    # CRC, and half a bit at each end for the turns themselves. A tone steady for longer is tone A.
    INFO1A_UNTURNED = max(len(z) for z in ''.join(map(str, vi.build_info1a())).split('1')) + 1 + 1

    def _info1c_wander(self) -> int:
        """How far our two directions have shifted against each other since INFO1c went out (late and bunched packets),
        at least the spacing of our looks: so much later than planned may the next look come."""
        lead, looks = self.t - self.rx_t, self._info1c_looks
        if looks is None:
            looks = self._info1c_looks = dict(low=lead, high=lead, rx=self.rx_t, step=0)
        looks.update(low=min(looks['low'], lead), high=max(looks['high'], lead), rx=self.rx_t,
                     step=max(looks['step'], self.rx_t - looks['rx']))
        return max(looks['high'] - looks['low'], looks['step'])

    def _send_info1c_again(self) -> bool:
        """Send INFO1c once more while the answerer still listens for it, instead of the whole ranging (5 to 8 s).

        The boards of 2026-12-26 that took INFO1c ended tone A 2 to 33 ms after the echo of its last bit (38 phase 2 runs
        whose echo decodes). In 7 of the 14 runs without an answer the echo decodes too, so INFO1c reached the line whole
        and the far end was not listening. Other answerers, ours too, take longer to look, so this waits the 700 ms of
        11.2.2.1.6 where there is time for it. There may not be: the answerer listens for 2000 ms and two round trips from
        our tone B (11.2.2.2.4), so on a long path it goes out earlier: before the last moment by the length of an INFO1a and
        by what this call's timing wanders (_info1c_wander), and never before the first INFO1c has had time for a whole
        INFO1a. That time is counted in received samples: packets that come late do not make it longer.

        V.34 has us repeat INFO1c only when asked with INFOMARKSa, and take tone A for a retrain; but tone A is also what
        the answerer sends while it waits. If this is not answered either, the retrain follows."""
        sig = self._info1c_signal
        if sig is None or self._info1c_repeats or self._toneb2_t0 is None or self.rtd_samples is None:
            return False
        wander = self._info1c_wander()
        waited = self.rx_t - self.info1c_sent_t - self.rtd_samples
        latest = self._toneb2_t0 + 2 * FS + 2 * self.rtd_samples - len(sig)
        spare = latest - self.t
        if (spare < 0 or waited < self.INFO1A
                or (waited < int(self.INFO1_RETRY_WAIT_S * FS) and spare > self.INFO1A + wander)
                or not self._tone_a_unturned(self.INFO1A_UNTURNED / vi.BAUD)):
            return False
        with self._tx_lock:
            if self.t > latest:                        # the sender took a packet since: too late now
                return False
            self._info1c_repeats += 1
            self._play(ArraySrc(sig), [Silence()])
            # INFO1a and what follows are looked for from here: the answerer may be about to answer the one before.
            self.info1c_sent_t = self.t
            self._info1c_end = self.t + len(sig)
        self._ev(f"tone A goes on {waited / FS * 1000:.0f} ms past the round trip after INFO1c: sending INFO1c again")
        return True

    def _marks_on(self) -> bool:
        """INFOMARKSa (10.1.2.3.6) for the last 100 ms: ones only turn the 2400 Hz carrier at every bit, which leaves
        two lines, 300 Hz either side of it, and nothing on it. Data, tone A and the probe never look like that."""
        n = FS // 10
        if len(self._rx) < n:
            return False
        x = np.asarray(self._rx[-n:], dtype=float)
        total = float(x @ x) / n
        low, high, carrier, guard = (2 * np.abs(_MARK_LINES @ x) ** 2 / n ** 2).tolist()
        rest = total - guard
        return (total > MARKS_MIN_POWER and low + high > 0.6 * rest and carrier < 0.1 * rest
                and min(low, high) > 0.1 * (low + high))

    def _answer_infomarks(self) -> bool:
        """11.2.2.1.6: the answerer did not get INFO1c and asks for it with INFOMARKSa, for as long as it takes.

        Send it again; every time, the marks go on for a round trip and the time the far end needs to read it.
        If it still asks after INFO1_RETRY_MAX of them, measure anew, as the same clause allows."""
        sig, sent = self._info1c_signal, max(self.info1c_sent_t, self._info1c_end)
        if (sig is None or self.rx_t < sent + (self.rtd_samples or 0) + int(self.INFO1_MARKS_WAIT_S * FS)
                or not self._marks_on()):
            return False
        if self._info1c_asked >= self.INFO1_RETRY_MAX:
            if self._info1_retries >= self.INFO1_RETRY_MAX:
                return False
            self._info1_retries += 1
            self._ev(f"the far end still asks for INFO1c after {self._info1c_asked} more: retraining (11.5.1.1)")
            self._respond_to_retrain()
            return True
        self._ev("the far end asks for INFO1c (INFOMARKSa): sending it again")
        self._send_asked_info1c()
        return True

    def _info0a_after_info1c(self, lo: int, frames) -> bool:
        """The answerer went back to INFO0a (11.2.2.2.1): it took our INFO1c for something else, as one can whose
        retrain it crossed. It repeats INFO0a until it hears INFO0c and tone B: go back there with it."""
        if self._info1_retries >= self.INFO1_RETRY_MAX or not any(
                lo + (f["_bit_index"] + f["_phase"] / 8) * FS / vi.BAUD > self._info1c_end for f in frames):
            return False
        self._info1_retries += 1
        self._ev("INFO0a after our INFO1c: the far end began again, and so do we (11.2.2.1.1)")
        self._respond_to_retrain()
        return True

    def _send_asked_info1c(self) -> None:
        with self._tx_lock:
            self._info1c_asked += 1
            self._play(ArraySrc(self._info1c_signal), [Silence()])
            self.info1c_sent_t = self.t
            self._info1c_end = self.t + len(self._info1c_signal)
            self.stage = "info1c_sent"

    def _info1_retrain_due(self) -> bool:
        """V.34 11.2.2.1.6 / 11.5.1.2: no INFO1a 700 ms + RTD after INFO1c, answerer still sending Tone A.

        Tone A here means the answerer never decoded our INFO1c and is waiting for a retrain: respond as to a
        retrain, i.e. 70 ms of silence, then Tone B, and restart the ranging (the A phase reversal, RTD, L1/L2,
        INFO1c). Bounded; V34_INFO1_RETRY=0 disables. Returns True if it started the retrain.
        """
        if os.environ.get("V34_INFO1_RETRY", "1") == "0" or self._info1_retries >= self.INFO1_RETRY_MAX:
            return False
        sent = max(self.info1c_sent_t, self._info1c_end)
        wait = int(self.INFO1_RETRY_WAIT_S * FS) + (self.rtd_samples or 0)
        if self.rx_t < sent + wait or not self._tone_a_on():
            return False
        self._info1_retries += 1
        self._ev(f"no INFO1a {(self.rx_t - sent) / FS * 1000:.0f} ms after INFO1c and tone A still "
                 f"present: answering the retrain (11.5.1.2), attempt {self._info1_retries}/{self.INFO1_RETRY_MAX}")
        self._respond_to_retrain()
        return True

    def begin_retrain(self) -> None:
        """Initiate a retrain from a fresh caller (V.34 11.5.1.1): 70 ms of silence, then Tone B, then wait for the answerer's
        Tone A and its phase reversals and run the start-up again. Used by V34Modem to replace a data link that was lost."""
        self._ev("initiating a retrain (11.5.1.1): silence 70 ms, then tone B")
        self._respond_to_retrain()

    def _transmit_level(self, reduction_db: int = 0) -> None:
        """Transmit this far below the nominal level (V.34 10.1.2), whatever a training before asked for."""
        self.rms = self._nominal_rms / 10 ** (reduction_db / 20.0)
        self.amp = self.rms * math.sqrt(2)

    def _respond_to_retrain(self) -> None:
        """11.5.1.2: silence 70 ms, then tone B, and restart the ranging (A reversal, RTD, L1/L2, INFO1c)."""
        self._p4_since = None
        self._transmit_level()                             # back to before L1/L2: nominal again (10.1.2)
        self.a_reversals.clear()
        self.b_reversal_t = self._b_reversal_rx = None
        self.probe_start = self.l1_start = None
        self._toneb2_t0 = None
        self.b2_reversal_t = None
        self._forget_b2()
        self.l_started = False
        self._probe_retries = 0
        self._actions.clear()
        self._play(ArraySrc(np.zeros(int(0.070 * FS))), [ToneSrc(1200.0, self.amp)])
        self.stage = "info0_ack"

    PHASE4_TONE_SKIP_S = 0.2                                   # steady tone A this long: stop tracking phase 4 (see _phase4_rx)
    PHASE_RETRAIN_MAX = 3
    PHASE_RETRAIN_TONE_S = 0.6                                 # steady tone A this long, after phase-3/4 signals, is a retrain
    PHASE_RETRAIN_STAGES = ("phase3", "p3_tx", "p4_trn", "p4_mp")

    def _tone_a_steady(self, seconds: float) -> bool:
        """The 2400 Hz coherence windows have been steady (tone A) for the last ``seconds``."""
        n = -(-int(seconds * FS) // WIN)
        j = self._wins - 1
        return j >= n + 12 and all(self._steady(m) for m in range(j - n + 1, j + 1))

    def _tone_a_unturned(self, seconds: float) -> bool:
        """Tone A steady for the last ``seconds`` and its phase never reversed: a turn that falls between two windows
        leaves both of them steady."""
        j = self._wins - 1
        first = j - -(-int(seconds * FS) // WIN) + 1
        return self._tone_a_steady(seconds) and all(
            (self._w2400[m] * np.conj(self._w2400[k])).real > 0
            for m in range(first + 1, j + 1) for k in (m - 1, m - 2) if k >= first)

    def _awaiting_b1_after_e(self) -> bool:
        """We sent E and are in data mode, but the answerer's own E/B1 has not been found (opt-in V34_RETRAIN_AFTER_E=1).

        lab/V34_GU_BATCH.md (gu4): the answerer sent MP' for 2.2 s, got our acknowledgement late, and returned to tone A for the
        rest of the call; our E went out after that, so ``e_sent`` disabled the phase retrain and the data-mode watcher needs B1.
        """
        return (self.stage == "data" and self.e_sent and self._rx_b1 is None
                and os.environ.get("V34_RETRAIN_AFTER_E") == "1")

    def _phase_retrain_due(self) -> bool:
        """The answerer abandoned phase 3 or 4 and went back to tone A (V.34 11.5.2: it initiates a retrain).

        Tone A is narrow-band and coherent at 2400 Hz; the broadband TRN and MP of phases 3-4 are not (coherence about 0.06
        against more than 0.45). lab/V34_LCP1_REPLAY.md: after 154 unacknowledged MP frames the answerer returned to tone A for
        the last 15 s of the call and the caller never reacted. Respond as to any retrain (11.5.1.2) and restart the ranging with
        the original capabilities. Bounded; V34_PHASE_RETRAIN=0 disables. Returns True if it started the retrain.
        """
        if os.environ.get("V34_PHASE_RETRAIN", "1") == "0" or self._phase_retrains >= self.PHASE_RETRAIN_MAX:
            return False
        if self.e_sent and not self._awaiting_b1_after_e():
            return False
        marks = self._marks_on()                           # it did not get our S or J (11.3.2.2)
        if not marks and not self._tone_a_steady(self.PHASE_RETRAIN_TONE_S):
            return False
        self._phase_retrains += 1
        again = marks and self._info1c_signal is not None and not self._info1c_asked       # 11.3.2.1.1; then a retrain
        self._ev(f"answerer {'sends INFOMARKSa' if marks else 'returned to tone A'} during {self.stage} (retrain): "
                 f"{'sending INFO1c again (11.3.2.1.1)' if again else 'answering it (11.5.1.2)'}, "
                 f"attempt {self._phase_retrains}/{self.PHASE_RETRAIN_MAX}")
        # forget phase 3/4 and the MP outcome; the ranging, INFO1c/INFO1a and phase 3 run again
        self.data_rate = self._data_rate_initial
        self._local_mp = v34_negotiation.offer(self.data_rate, minimum=self._min_data_rate)
        self.negotiated = None
        self.rx_rate = 0
        self.info1a = None
        self.mp_ans = None
        self.e_sent = False
        self._rx_b1 = None
        self._rx_state = None
        self._p4rcv = None
        if again:
            self._transmit_level()
            self._actions.clear()
            self._send_asked_info1c()
        else:
            self._respond_to_retrain()
        return True

    # -- phase 3 (11.3.1.1) -------------------------------------------------------------------------------------
    def _setup_phase3(self) -> bool:
        """Adopt the peer's symbol rates. False if it chose one we do not implement.

        ``sym_call``/``sym_ans`` are 3-bit indices into the rate set, so a peer may legitimately
        answer 0-6. Index 6 is the V.90 rate (4000 baud) which V.34 does not define and we do not
        implement, and index 7 is reserved. A real dial-up bank does exactly this when it is a
        V.90 bank that ignored our lower offer, so this must end the call cleanly rather than
        raise -- an unhandled KeyError here takes the whole modem process down.
        """
        a = self.info1a
        for key, label in (("sym_call", "call"), ("sym_ans", "answer")):
            idx = a[key]
            if idx not in v34_tx.SYMBOL_RATES:
                self.failure_kind = "unsupported-symbol-rate"
                self.failed_reason = (
                    f"peer chose symbol rate index {idx} for the {label} direction "
                    f"({'V.90 4000 baud' if idx == 6 else 'reserved'}); V.34 supports 0-5 "
                    f"(2400-3429 baud, up to 33600 bit/s)")
                self._ev("FAILED: " + self.failed_reason)
                return False
        self.call_baud = v34_tx.SYMBOL_RATES[a["sym_call"]]
        self.ans_baud = v34_tx.SYMBOL_RATES[a["sym_ans"]]
        v34_negotiation.limit_to_peer(self, self.info0a or self._peer_info0)
        for baud in (self.call_baud, self.ans_baud):
            if not v34_negotiation.rates_at(baud, v34_negotiation.current_offer(self)['mask']):
                self.failure_kind = "unsupported-symbol-rate"
                self.failed_reason = f"peer chose {baud:.0f} baud, at which none of the rates we are limited to exists"
                self._ev("FAILED: " + self.failed_reason)
                return False
        # Our MP says the fastest we can receive: at the symbol rate the answerer chose, from our own analysis of
        # its probe (not the static ceiling, which asked for 33600 on lines that could not carry it).
        cap = v34_rate_select.receive_cap(getattr(self, "_probe_for_rate", None) or getattr(self, "probe_result", None),
                                          a["sym_ans"], self.symbol_rates)
        if cap:
            self._local_mp = v34_rate_select.cap_mp(self._local_mp, "call", cap)
            if getattr(self, "_retrain_local_mp", None) is not None:
                self._retrain_local_mp = v34_rate_select.cap_mp(self._retrain_local_mp, "call", cap)
            self._ev(f"receive capability from the probe: {cap * 2400} bit/s at {self.ans_baud:.0f} baud")
        # INFO1a bits 12:14 are "Minimum power reduction to be implemented by the call modem
        # transmitter" and bits 15:17 are the extra reduction the caller's receiver can tolerate --
        # i.e. these command *our* transmit level (10.1.2: "All signals in Phase 3 are transmitted
        # using the selected symbol rate, carrier frequency, pre-emphasis filter, and power level").
        # We parsed them and then ignored them, so we transmitted at nominal while the peer had asked
        # us to come down. On the live TuxedoCat call INFO1a asked for power_min 3 and we measured
        # ourselves 8.4 dB below the Courier's phase-3 level.
        #
        # Only power_min is applied. power_extra is what the *answerer's receiver* can tolerate on top
        # of that, and reading it as an instruction to reduce further would be second-guessing the
        # peer with its own number; the minimum is the explicit instruction.
        red_db = max(0, min(7, int(a.get("power_min", 0) or 0)))
        if os.environ.get("V34_NO_PWR_RED"):
            # Diagnostic only, and deliberately non-conformant: ignore the answerer's requested
            # reduction. It exists to answer one question -- whether the answerer can hear our S at
            # all while it is still transmitting its own J. At the 3 dB it asked for we sit ~14 dB
            # below it; at nominal, ~11 dB. If it has an echo canceller good enough to hear us
            # through that, it should enter phase 4; if not, no level we are permitted to use will
            # reach it and the wait has to move instead. Set V34_NO_PWR_RED=1 in the environment.
            red_db = 0
        self._transmit_level(red_db)
        if red_db:
            self._ev(f"INFO1a requests {red_db} dB transmit power reduction; applied")
        self.call_rate = 2400 * a["max_rate"]          # phase-2 rate ceiling, resolved by MP
        self.call_fc = v34_tx.CARRIERS[round(self.call_baud)][a["hi_carrier"]]
        # INFO1c told the answerer which carrier to transmit at each symbol rate (Table 10: its hi_carrier bit is the
        # answer->call direction); demodulate at the one we asked for. It used to be assumed low below 3429 baud, but
        # the probe projection asks for the high carrier where the line's top end allows (V.56bis 7a at 3200: we
        # asked high, the answerer sent 1920 Hz, we listened at 1828.6 and never found its phase 3).
        sent = getattr(self, "_info1c_blocks", None)
        hi_ans = int(sent[a["sym_ans"]].get("hi_carrier", 0)) if sent and a["sym_ans"] < len(sent) else 0
        self.ans_fc = v34_tx.CARRIERS[round(self.ans_baud)][1 if round(self.ans_baud) == 3429 else hi_ans]
        self.ans_fc += received_offset_hz(getattr(self, "probe_result", None))   # where the line delivers it
        self._p3 = v34_rx.Phase3Rx(self.ans_baud, self.ans_fc, "answer")
        self._p3_locked = False
        self._p3_trained = False
        self._p3_last = 0
        # Each phase 3 decodes the answerer's J afresh. An in-call retry (11.5.1.2, "returned to tone A") reuses this
        # object, and the latched J of the attempt before let it transmit before the new J was read and keep the old
        # pattern: on V.56bis 8a the answerer's retry asked for 4 points and we sent 16-point TRN (75 % mismatches).
        self._p3_j_at = None
        self._p4_long_tried = set()
        self.ans_j_pattern = None
        self._p3_min_metric = 0.6                      # raised past a false lock (see _phase3_rx)
        self._p3_false_locks = 0
        self.p4_trn_symbols = p4_trn_symbol_count(self.call_baud)
        self.mp_ans = None
        self.e_sent = False
        self._rx_b1 = None
        self._p4rcv = None
        dsp = getattr(self, "receive_dsp", None)
        if dsp is not None:
            dsp.new_training()
        self._p4_precoded = False
        self.rx_bytes = bytearray()
        self._ev(f"phase 3: answerer {self.ans_baud} baud @ {self.ans_fc} Hz, caller {self.call_baud} baud @ {self.call_fc} Hz")
        return True

    def _p3_search_due(self) -> bool:
        """Whether the receiver is up to date enough for another S/PP search.

        Each search correlates everything heard since INFO1c, so its cost grows with the wait. On Shurato's (a false
        lock raised the bar past what its S/PP reached) the search ran every 100 ms of audio and took far longer than
        that: the receiver fell 6 s behind and the socket dropped 488 packets. The DCE anchors each packet's samples to
        the time it arrived (the kernel's receive stamp, on the media clock), so how long ago the audio in hand arrived
        is the receive backlog. More than one search interval of it: take in the queued audio first. A search then
        never starts on a backlog, and a lasting change of network delay moves the arrivals too, so it cannot stop
        the search. Without a media clock (offline) the audio is never behind and every interval searches."""
        held = self._rx_sample_media_time(self.rx_t)
        if held is None:
            return True                                        # no media clock (offline): audio is never behind
        import media_time
        return media_time.CLOCK.now() - held <= (FS // 10) / FS   # the search interval itself (FS // 10 below)

    def _phase3_rx(self) -> None:
        if (not (getattr(self, '_tracking_packet_poll', False) and self._p3_trained)
                and self.rx_t - self._p3_last < FS // 10):
            return
        self._p3_last = self.rx_t
        x0 = self.info1c_sent_t
        x = self._rx[x0:]
        R = self._p3
        mark_lost(R, x0, self._concealed)
        timing_profile = R._startup_stage_profile is not None
        if not self._p3_locked:
            if len(x) < int(P3_ACQUIRE_MIN_SECS * FS):
                return
            if not self._p3_search_due():
                return
            wall_started = time.perf_counter_ns() if timing_profile else 0
            cpu_started = time.thread_time_ns() if timing_profile else 0
            channel = self._probed_channel()
            got = R.acquire(x, search=int(P3_SEARCH_SECS * FS), min_metric=self._p3_min_metric, channel=channel)
            if got is not None and got.get("shaped"):
                self._ev(f"S/PP found on the probed channel (correlation {got['metric']:.2f}; "
                         f"{got['plain_metric']:.2f} against the ideal reference)")
            if timing_profile:
                R.record_startup_stage('acquire', wall_started, cpu_started,
                                       input_samples=len(x), acquired=got is not None)
            if got is None:
                return
            self._p3_locked = True
            self._p3_lock_abs = x0 + got['lag']
            self._p3_lock_metric = got['metric']
            self._ev(f"S/PP found: lag {x0 + got['lag']} corr {got['metric']:.3f}")
            return
        wall_started = time.perf_counter_ns() if timing_profile else 0
        cpu_started = time.thread_time_ns() if timing_profile else 0
        R._z = R.update_baseband(x)
        if timing_profile:
            R.record_startup_stage('update_baseband', wall_started, cpu_started,
                                   input_samples=len(x), baseband_samples=len(R._z))
        spl = R.spl
        avail = int((len(x) - R.lag) / spl) - R.LEAD - 20
        if not self._p3_trained:
            if avail < 144 + 288 + 760:
                return
            wall_started = time.perf_counter_ns() if timing_profile else 0
            cpu_started = time.thread_time_ns() if timing_profile else 0
            # Trainer span from the probed dispersion: a fixed 12 (+-6 symbols) could not equalize V.56bis 8a/7a
            # (EDD-3), phase-3 mse 0.36-0.44 where 24/40 reached 0.18/0.10.
            spread = channel_delay_spread(self._probed_channel())
            wide = 12 + 2 * int(math.ceil(spread * self.ans_baud))   # 12 suffices undistorted; widen by the EDD
            mse, trn_role, span = R.train_trn_widening(wide)
            if span > 12:
                self._ev(f"phase-3 equalizer {span} symbols long (probed delay distortion {spread * 1000:.2f} ms)")
            if timing_profile:
                R.record_startup_stage('train_trn_auto', wall_started, cpu_started,
                                       available_symbols=avail)
            if mse > P3_GARBAGE_MSE and self._p3_false_locks < P3_FALSE_LOCK_RETRIES:
                # No scrambler fits: what we locked onto was not the answerer's S/PP/TRN (a weak correlation on
                # something else -- on a long, echoey path our own echo is there too). Training on it can only
                # fail phase 4, so drop this lock and search again from just past it.
                # A false lock is usually a partial match inside the real S, acquired before all of it had arrived:
                # the real start is before it, not after. Search the same stretch again, accepting only a lock that
                # clearly beats this one (a whole S/PP correlates ~0.84, a partial one ~0.6).
                self._p3_false_locks += 1
                self._p3_min_metric = max(self._p3_min_metric,
                                          p3_relock_bar(float(getattr(self, "_p3_lock_metric", 0.6))))
                self._p3 = v34_rx.Phase3Rx(self.ans_baud, self.ans_fc, "answer")
                self._p3_locked = False
                self._ev(f"phase 3 training failed (mse {mse:.3f}) at lag {getattr(self, '_p3_lock_abs', '?')}: "
                         f"false lock {self._p3_false_locks}/{P3_FALSE_LOCK_RETRIES}, searching again for a lock "
                         f"above {self._p3_min_metric:.2f}")
                return
            if trn_role != R.role:
                self._ev(f"peer TRN does not match the expected {R.role} scrambler; "
                         f"using {trn_role} instead")
            self._p3_trained = True
            self._p3_rcv = v34_rx.Phase3Receiver(R, role=trn_role)
            register_concealed_ranges(self, self._concealed, self._p3_rcv.eq)
            self._p3_mse = float(mse)
            self._ev(f"equalizer trained, mse {mse:.3f}")
        rcv = self._p3_rcv
        feed_started_symbol = rcv.eq.k
        wall_started = time.perf_counter_ns() if timing_profile else 0
        cpu_started = time.thread_time_ns() if timing_profile else 0
        rcv.feed(max_symbols=P3_RX_SYMBOL_BUDGET or None)
        if timing_profile:
            R.record_startup_stage(
                'phase3_receiver_feed', wall_started, cpu_started,
                start_symbol=feed_started_symbol, end_symbol=rcv.eq.k,
                symbols_processed=rcv.eq.k - feed_started_symbol,
                symbol_budget=P3_RX_SYMBOL_BUDGET or None,
                j_found=rcv.j is not None)
        if rcv.j is not None:
            # rcv.j[3] is the abs/differential split (the TRN end), which is what the phase-4 receive chain
            # needs; rcv.j[0] is where J starts, and on a real modem that is well past it.
            self.ans_trn_len = rcv.j[3]
            self.ans_j_seen = rcv.j[1]
            self.ans_j_pattern = rcv.j[2]
            if self._p3_j_at is None:
                self._p3_j_at = self.rx_t
            self._ev(f"TRN length {self.ans_trn_len}, {rcv.j[2]} from symbol {rcv.j[0]} "
                     f"seen for {rcv.j[1]} symbols (timing slips {rcv.eq.slips})")
        # Once J has been confirmed the deadline stands on its own. rcv.j goes back to None whenever
        # the answerer stops transmitting -- it repeats J "until interrupted" (10.1.3.3) but pauses
        # between repeats, and on the live TuxedoCat call it paused for 400 ms and then for good.
        # Returning early in that state (as this did) meant the 11.3.1.1.3 500 ms bound was only ever
        # evaluated on polls where J happened to be decodable right now, so the wait stretched to
        # whenever J next appeared: measured 2.9 s from the answerer's J start to our S on the wire,
        # against a 600 ms + RTD deadline on its side. Latch the confirmation instead.
        if self._p3_j_at is None:
            return
        # Figure 19/V.34: phase 3 is half-duplex, answerer first. The answerer keeps repeating J
        # "until interrupted" (10.1.3.3), so decoding J does NOT mean it has stopped talking -- its J
        # ran a further ~5000 symbols on the live TuxedoCat call. Starting our S on J decode put us
        # on the wire at 13.36 s while the Courier was still at full level, for 1.8 s, and it never
        # recovered (it ran its 11.3.2.2.1 phase-2 timeout instead).
        #
        # 11.3.1.1.3 bounds the wait at 500 ms after J. That bound is the whole gate.
        #
        # There used to be a second condition here: transmit only once the answerer's carrier had
        # actually dropped (_peer_silent). It was added because starting S on J decode "put us on the
        # wire at 13.36 s while the Courier was still at full level, for 1.8 s, and it never
        # recovered". The duplex timeline says that reasoning was backwards. Per 10.1.3.3 the
        # answerer repeats J *until interrupted*, and the whole point of its 11.3.2.2.1 deadline --
        # the S-to-S-bar transition within 600 ms + RTD of the start of J -- is that the caller is
        # supposed to interrupt it, not wait for it to stop. An answerer only falls silent when that
        # deadline expires, so gating on silence gates on the very timeout we are trying to beat.
        #
        # Measured on the live TuxedoCat capture, off the wire: its J started at 13.719 s and stayed
        # up to 14.78 s, paused 400 ms, resumed to 15.80 s, then went silent permanently. Our S
        # reached the line 845 ms after its J began, against its 886 ms deadline -- a 37 ms margin.
        #
        # An earlier version of this comment read "2.98 s after its J began". That was wrong: it took
        # the index of S in tx.raw and compared it to the index of J in rx.raw, and those two files
        # do not share a clock. The send loop starts before media arrives -- tx_minus_rx_origin_s
        # measures -2.132 s on this path, stable to 20 ms across calls -- so most of that 2.98 s was
        # the gap between the two files' origins. pcm_capture now records the skew and p4_duplex.py
        # applies it; see P3_POST_J_WAIT_SECS above for the budget built on the corrected figure.
        if self.rx_t - self._p3_j_at < int(P3_POST_J_WAIT_SECS * FS):
            return
        self._start_call_training()

    # _peer_silent used to live here and gated phase-3 transmit on the answerer's carrier having
    # dropped. It was removed because the capture did not establish that premise. The earlier 0.007
    # return-echo estimate compared raw TX/RX indices despite their different origins. A timeline-
    # aligned, mean-centered audit of three Astound captures found no stable delay/gain component;
    # the peer can dominate the receive signal. See the 2026-11-05 follow-up in
    # lab/V90_V34_FALLBACK_PAIRED_2026-11-04.md. Do not use the old number as line evidence. The gate
    # itself also waited for the
    # silence that the answerer only reaches by expiring its 11.3.2.2.1 deadline. See the note at the
    # 500 ms bound above.

    def _start_call_training(self) -> None:
        self._qam = v34_tx.StreamQam(self.call_baud, self.call_fc, self.rms)
        from v34_preemphasis import PreEmphasis
        self._qam.preemphasis = PreEmphasis(self.call_baud, self.call_fc, self.info1a.get("preemph", 0))
        S = v34_tx.s_signal(128)
        Sb = v34_tx.s_signal(16, True)
        PP = v34_tx.pp_signal() * math.sqrt(2)
        trn, sc = v34_tx.trn_symbols(P3_CALL_TRN_SYMBOLS, "call")
        last_i = v34_tx.trn_last_rotation(trn, 4)
        self._j_sc, self._j_z = sc, last_i
        self._unit_states: list = []
        self._qam.push(np.concatenate([S, Sb, PP, trn]))
        self._qam.fill = self._fill_j
        self._p3_tx_t0 = self.t + int(0.050 * FS)
        self._play(Silence(int(0.050 * FS)), [_QamSrc(self._qam)])
        self.stage = "p3_tx"
        self.p3_tx_started = self.rx_t
        # Earliest rx sample worth searching for the answerer's phase-4 S->S-bar: just past the
        # phase-3 S/PP we locked in phase3_rx, so the phase-3 transition itself cannot match.
        self._p3_search_lo = self.info1c_sent_t + self._p3.lag + int(0.5 * FS)
        # The answerer sends its phase-4 S only after our phase-3 J, which
        # follows our S, S-bar, PP and TRN. Nothing in the receive stream
        # before that can be its S. Without this bound the answerer's own
        # J-to-silence edge, when it stops J on hearing our S, matched as an
        # S/S-bar flip about 140 ms after we started; J-prime then cut our PP
        # and TRN short.
        self._p4_s_earliest = self.p3_tx_started + int(
            (128 + 16 + 288 + P3_CALL_TRN_SYMBOLS) / self.call_baud * FS)
        self._ev("transmitting S, S-bar, PP, TRN, J")

    def _fill_j(self, qam) -> None:
        """Queue one more 8-symbol J unit; remember the coder state so a later cut can roll back."""
        if not self._unit_states:
            self._choose_rx_p4_constellation()
        pre = (copy.deepcopy(self._j_sc), self._j_z)
        pat = v34_tx.J["J_16PT" if self._rx_p4_c == 16 else "J_4PT"]
        sy, z = v34_tx.j_symbols(pat, 1, "call", self._j_sc, self._j_z)
        self._j_z = z
        self._unit_states.append((qam.rendered_symbols + len(qam.queue), pre))
        if self.stage=='data' and getattr(self,'_rx_state',None) is not None:
            self._unit_states=self._unit_states[-2:]
        qam.push(sy)

    def _phase3_wait_s(self) -> None:
        # Test-only (V34_JPRIME_DELAY_MS): J-prime was held back after the answerer's S; the S search stays off until it goes.
        if getattr(self, '_jprime_due', None) is not None:
            if self.rx_t >= self._jprime_due:
                self._jprime_due = None
                self._send_j_prime()
            return
        if self.rx_t - self.p3_tx_started < int((144 / self.call_baud + 0.08) * FS) or self.rx_t - self._p3_last < FS // 100:
            return
        self._p3_last = self.rx_t
        # The answerer's phase-4 S/S-bar may already have gone by while we were still decoding its
        # phase-3 TRN and J: J decode completes only once the TRN end is pinned, which for a long TRN
        # is a second or more after it started. conexant-hsfi decodes J at 17.34 s but the answerer's
        # S->S-bar was at ~17.30 s, so a "look at the last 250 ms" window started after our own
        # transmit can never see it. Scan the whole span since phase 3 instead, bounded below by the
        # S/PP lock so the phase-3 S->S-bar we have already consumed cannot re-trigger this.
        lo = getattr(self, "_p3_search_lo", None)
        hi = len(self._rx)
        if lo is None:
            return
        earliest = getattr(self, "_p4_s_earliest", None)
        step = int(0.25 * FS)
        # Scan newest -> oldest so the most recent transition wins. Scanning forward would latch an
        # older match: that regressed bcm and ess, which previously took the latest flip because the
        # old code only ever looked at the final 250 ms.
        for start in range(hi - step, max(lo, hi - int(3.0 * FS)) - 1, -step):
            win = self._rx[start:start + step]
            res = v34_rx.detect_s_flip(win, self.ans_fc, self.ans_baud, channel=self._probed_channel())
            # Act on S itself, not only on the S -> S-bar transition.
            #
            # 11.4.1.2.1 is sequential and that is the whole point: "The answer modem shall transmit
            # signal S for 128T, condition its receiver to detect sequence J-prime followed by signal
            # TRN, and turn on circuit 107. The modem shall THEN transmit signal S-bar for 16T
            # followed by signal TRN." The answerer's S and S-bar are separated by *our* J-prime, and
            # 11.4.2.2.1 gives it only 100 ms + RTD to receive that J-prime before abandoning the
            # attempt. Waiting for the transition before sending J-prime is waiting for a transition
            # we are ourselves responsible for causing. 11.3.1.1.7 agrees: "condition its receiver to
            # detect signal S. After detecting signal S, the modem shall proceed to Phase 4."
            #
            # This and v34_ans._start_phase4 sending S-bar only after the caller's J' are one change.
            # The caller half alone reaches data mode but fails the loopback, because the answerer was
            # pushing S + S-bar + TRN as a single block and was not listening for J' at that point.
            if (res is not None and res[0] in ("S", "flip")
                    and (earliest is None or start + res[1] >= earliest)):
                what = "S -> S-bar transition" if res[0] == "flip" else "S"
                self._ev(f"answerer {what} detected at rx sample {start + res[1]}; "
                         f"sending J-prime then TRN")
                # The match can belong to an older search window. Preserve
                # its absolute sample coordinate rather than rebasing on hi.
                self._p4_flip_abs = start + res[1]
                # Test-only A/B knob (default 0 = unchanged): hold J-prime for this many milliseconds.
                delay = int(float(os.environ.get('V34_JPRIME_DELAY_MS', '0') or 0) * FS / 1000)
                if delay > 0:
                    self._jprime_due = self.rx_t + delay
                    self._ev(f"J' held {delay * 1000 // FS} ms (test-only V34_JPRIME_DELAY_MS)")
                    return
                self._send_j_prime()
                return

    def _probed_channel(self):
        """The line response measured from the answerer's probe (channel_from_probe), cached per probe."""
        probe = getattr(self, "probe_result", None)
        if "_probed_channel_v" not in vars(self) or self._probed_channel_for is not probe:
            self._probed_channel_for, self._probed_channel_v = probe, channel_from_probe(probe)
        return self._probed_channel_v

    def _send_j_prime(self) -> None:
        q = self._qam
        # The answerer's J requests our transmit constellation (10.1.3.3).
        c = 16 if self.ans_j_pattern == "J_16PT" else 4
        # The heavy part (modulating the whole TRN) is done BEFORE the transmit queue is touched. The DCE's sender thread keeps
        # calling tx() while this runs on the receive thread; truncating first and computing afterwards left the queue
        # empty for the whole computation and put 60 ms of exact zeros on the wire right after J-prime on the bbs-8 call
        # (lab/V34_PHASE4_TX_HOLE.md). The splice below is short and atomic with tx().
        trn, sc2 = v34_tx.trn_symbols(self.p4_trn_symbols, "call", constellation=c)
        # The differential coder for MP runs from the last TRN symbol. On the 16-point constellation the
        # rotation still takes two bits and the quarter index is separate; the last-TRN rotation index is
        # all the coder needs, as with 4-point.
        last_i = v34_tx.trn_last_rotation(trn, c)
        with self._tx_lock:
            # The chunk rendered last already contains the pulse tails of the next `span` queued symbols, so those must
            # stay as they are: keep one J unit (8 symbols = span), cut after it and roll the scrambler / differential
            # coder back to the state before the first dropped unit.
            keep = q.span
            for pos, pre in self._unit_states:
                if pos >= q.rendered_symbols + keep:
                    self._j_sc, self._j_z = pre
                    break
            q.truncate(keep)
            # 10.1.4: J' is "generated as described in 10.1.3.3" -- and 10.1.3.3 (J) is the *4-point* rule
            # (two bits I1,I2, differential Zn, point 0 rotated Zn*90 deg).  So J' is 4-point even when J
            # announced a 16-point constellation: J' is a phase-3 sequence that terminates J, which is why the
            # answerer can hunt for it on its phase-3 4-point slicer before it knows the phase-4 constellation
            # is anything but 4 or 16.  Only TRN / MP / MP' / E follow J (10.1.3.2, .8, .9).
            jp, z = v34_tx.j_symbols(v34_tx.J_PRIME, 1, "call", self._j_sc, self._j_z, constellation=4)
            self._mp_sc, self._mp_z = sc2, last_i
            self._p4_c = c
            self._mp_ack = 0
            self._mp_ack_sent = False
            self._mp_ack_frames = 0
            q.fill = None
            # MP is not queued yet. 11.4.1.1.2: "After transmitting signal TRN for a minimum of 512T, the
            # modem shall condition its receiver to receive sequence MP and may continue sending TRN for
            # up to 2000 ms. After training adequately, the call modem shall then cease transmitting TRN
            # and send sequence MP." So MP waits on *our receiver* being trained on the answerer's TRN, not
            # on our own TRN running out. Filling with MP the moment our queue drains sends it before the
            # answerer is trained, so its first MP frames are lost and it never answers with MP'.
            #
            # "Trained adequately" must NOT be read as trn_end. trn_end is latched from mismatches against
            # the expected TRN index, and those only appear once the peer starts sending MP -- so gating
            # MP on trn_end is circular and neither modem ever sends MP. It is gated on an equalizer
            # burn-in instead; see P4_MP_BURNIN_SYMBOLS.
            q.push(jp)                       # J' is 4-point even when J announced 16 points (10.1.3.4)
            q.set_constellation(c)           # rescales the queued J' so its level does not step
            q.push(trn)
            # 11.4.1.1.2 lets TRN run "for up to 2000 ms": if our receiver has not burned in when this block drains,
            # continue the scrambled TRN instead of letting the queue underrun to zeros (7a: 2 s of silence after
            # 1500 symbols, and the answerer then lost the TRN it was tracking).
            self._p4_mp_ready = False
            self._p4_trn_symbols_queued = len(trn)
            self._p4_trn_symbol_limit = max(len(trn), int(2.0 * self.call_baud))
            q.fill = self._fill_phase4_trn
            self.stage = "p4_trn"
            self._p4_last = self.rx_t
        self._p4_since = self.rx_t
        self._ev("J' queued, then TRN, then MP")


    def _fill_phase4_trn(self, qam) -> None:
        """Continue phase-4 TRN until _phase4_rx has burned in on the answerer's TRN, then MP (11.4.1.1.2). Past the
        2000 ms TRN bound MP goes out anyway: the answerer cannot finish phase 4 without it."""
        if withhold_mp():
            qam.fill = None                 # test hook: TRN, then silence
            return
        remaining = self._p4_trn_symbol_limit - self._p4_trn_symbols_queued
        if self._p4_mp_ready or remaining <= 0:
            if not self._p4_mp_ready:
                self._ev(f"phase-4 TRN reached the 2000 ms bound before our receiver trained; sending MP")
                self._p4_mp_ready = True
            qam.fill = self._fill_mp
            self._fill_mp(qam)
            return
        count = min(P4_CALL_TRN_FILL_SYMBOLS, remaining)
        symbols, self._mp_sc = v34_tx.trn_symbols(count, "call", constellation=self._p4_c, scrambler=self._mp_sc)
        qam.push(symbols)
        self._mp_z = v34_tx.trn_last_rotation(symbols, self._p4_c)
        self._p4_trn_symbols_queued += count

    def _choose_rx_p4_constellation(self) -> None:
        mse = getattr(self, "_p3_mse", None)
        if self._rx_p4_c == 16 and getattr(self, "_rx_p4_max", 16) == 4:
            self._rx_p4_c = 4
            self._ev("asking for a 4-point phase-4 TRN (J_4PT): a 16-point MP did not decode earlier in this call")
            return
        if self._rx_p4_c == 16 and mse is not None and mse > P4_16PT_MAX_MSE:
            self._rx_p4_c = 4
            self._ev(f"phase-3 mse {mse:.3f} > {P4_16PT_MAX_MSE}: asking for a 4-point phase-4 TRN (J_4PT)")

    def _cap_mp_from_trn(self, rcv, role: str, baud: float) -> None:
        """Our MP states the fastest we can receive (11.4.1.1.2 / .2.2). Before it goes out, measure that on the peer's
        TRN: without it every call offered the probe's ceiling (33600 on lines that carry 24000) and spent its first
        retrains finding the rate by B1 failures."""
        est = v34_rate_select.trn_estimate(rcv, role)
        key = "max_a2c" if role == "call" else "max_c2a"
        if est is None:
            # Nothing measured this time says nothing about the line. Offer what it last measured in this call, not
            # the most the modem can do (Level 29 2026-12-16: 33600 offered on a line that had measured 31200, B1
            # failed and the retrain cost 12 s).
            cap = self._trn_measured.get(baud)
            if cap:
                V34Caller._cap_offer(self, role, key, cap)
            self._ev("receive capability from TRN: no estimate (TRN too short)"
                     + (f"; offering at most the {cap * 2400} bit/s measured earlier in this call" if cap else ""))
            return
        nmse, floor, gap_db, kind = est
        prefix = os.environ.get("EL_MODEM_DSP_CAPTURE")
        if prefix and hasattr(rcv, "dump_trn"):
            try:
                rcv.dump_trn(f"{prefix}.trn-{role}-{len(getattr(self, '_trn_dumps', []))}.npz")
                self._trn_dumps = getattr(self, "_trn_dumps", []) + [1]
            except Exception as exc:                                       # diagnostics never end a call
                self._ev(f"TRN dump failed: {exc}")
        window = rcv.trn_rate_window()
        running = rcv.trn_nmse(*window) if kind == "fitted" else None
        cap = v34_rate_select.rate_from_trn(nmse, baud, floor, gap_db)
        if cap:
            self._trn_measured[baud] = cap
            V34Caller._cap_offer(self, role, key, cap)
        after = v34_negotiation.at_symbol_rates(
            v34_negotiation.current_offer(self), self.call_baud, self.ans_baud)[key]
        self._ev(f"receive capability from TRN: {kind} NMSE {nmse:.5g}"
                 + (f" (running {running:.5g})" if running is not None else "")
                 + f" over symbols {window[0]}-{window[1]} -> "
                 f"{cap * 2400 if cap else 'no cap'} bit/s; offering {after * 2400} bit/s")

    def _p4_unheard(self, since: int) -> None:
        """The answerer's S came but its S-bar + TRN were never found. They follow its S directly (11.4.1.2.1); the
        further 100 ms + RTD allow for one that waits for our J'. Its MP follows within p4_no_mp_symbol_limit. Past all
        of that it is waiting for an MP exchange we cannot join, and
        one lost packet over S-bar left both ends waiting for the rest of the call (training-gap matrix, 2026-12-16)."""
        if self.rtd_samples is None or getattr(self, "p4_stalled", None) is not None:
            return
        allowed = int(0.1 * FS) + self.rtd_samples + p4_no_mp_symbol_limit(
            self.ans_baud, self.rtd_samples, 16 if self._rx_p4_c == 16 else 4) / self.ans_baud * FS
        if self.rx_t - since > allowed:
            self.p4_stalled = f"answerer S-bar/TRN not found {(self.rx_t - since) / FS:.1f} s after its S"
            self._ev(self.p4_stalled)

    def _cap_offer(self, role: str, key: str, cap: int) -> None:
        before = getattr(self, "_retrain_local_mp", None) or self._local_mp
        if cap < before.get(key, 14):
            self._local_mp = v34_rate_select.cap_mp(self._local_mp, role, cap)
            if getattr(self, "_retrain_local_mp", None) is not None:
                self._retrain_local_mp = v34_rate_select.cap_mp(self._retrain_local_mp, role, cap)

    def _fill_mp(self, qam) -> None:
        """Queue one MP (MP' once the answerer's MP has been received) frame; after the answerer's MP' / E, send E and
        switch to data mode (B1, then data frames)."""
        if self.e_sent and self._mp_ack_sent:
            from v34_evidence import emit
            emit(self, "E", "tx", raw_bits=[1] * 20, timing="queued")
            sy, self._mp_z = v34_tx.bit_symbols([1] * 20, "call", self._mp_sc, self._mp_z, constellation=self._p4_c)
            qam.push(sy)
            self._start_data_mode(qam)
            return
        # Capability fields remain stable through MP/MP'; only ACK changes.
        bits = v34_mp.build_mp(1, ack=self._mp_ack, **v34_negotiation.at_symbol_rates(
            v34_negotiation.current_offer(self), self.call_baud, self.ans_baud))
        from v34_evidence import mp
        mp(self, bits, "tx", timing="queued")
        sy, self._mp_z = v34_tx.bit_symbols(bits, "call", self._mp_sc, self._mp_z, constellation=self._p4_c)
        qam.push(sy)
        self._mp_ack_frames = getattr(self, "_mp_ack_frames", 0) + (1 if self._mp_ack else 0)
        self._mp_ack_sent = self._mp_ack_frames >= v34_negotiation.MP_ACK_MIN_FRAMES

    # -- data mode transmit -------------------------------------------------------------------------------------
    def _prepare_data_mode(self) -> None:
        peer = self.mp_ans
        if peer is None:
            raise ValueError('cannot enter data mode before receiving MP')
        # Minimal dictionaries used by startup tests default to enabled local features.
        peer = {**self._local_mp, **(peer or {})}
        self.negotiated = v34_negotiation.resolve(
            v34_negotiation.at_symbol_rates(v34_negotiation.current_offer(self), self.call_baud, self.ans_baud), peer, "call", self.call_baud, self.ans_baud,
            getattr(self, "call_fc", 0.0), getattr(self, "ans_fc", 0.0))
        self.data_rate = self.negotiated.tx.rate
        self.rx_rate = self.negotiated.rx.rate
        self._ev(f"negotiated: tx={self.data_rate} rx={self.rx_rate} "
                 f"trellis tx={self.negotiated.tx.trellis} rx={self.negotiated.rx.trellis}")
        h = v34_data.precoder_from_mp(self.negotiated.tx.precoder)
        self._dtx = v34_data.DataTx(self.data_rate, self.call_baud,
                                   expanded=self.negotiated.tx.shaping, precoder=h,
                                   nonlinear=self.negotiated.tx.nonlinear,
                                   trellis=self.negotiated.tx.trellis)
        self._dsc = v34_tx.Scrambler("call")
        self._dscale = math.sqrt(v34_tx.constellation_power(self._p4_c) / self._dtx.avg_power)
        self._app = bytearray()
        self._app_bits: list[int] = []
        N = self._dtx.bits_per_data_frame
        b1 = self._dsc.run([1] * N)                         # B1: one data frame of scrambled ones
        self._b1_sy = np.array(self._dtx.data_frame(b1)) * self._dscale

    def _start_data_mode(self, qam) -> None:
        qam.push(self._b1_sy)
        qam.fill = self._fill_data
        self.stage = "data"
        self.data_start_t = self.rx_t
        self._ev(f"E sent, B1 sent; data mode at {self.data_rate} bit/s ({self.call_baud} baud, M={self._dtx.M}, b={self._dtx.b})")

    def feed_bytes(self, data: bytes) -> None:
        self._app += data

    def _fill_data(self, qam) -> None:
        N = self._dtx.bits_per_data_frame
        while self.bit_source is None and len(self._app_bits) < N:
            if self._app:
                v = self._app.pop(0)
                self._app_bits += [0] + [(v >> i) & 1 for i in range(8)] + [1]
            else:
                self._app_bits += [1] * 10                  # idle: marks
        if self.bit_source is not None:
            batch=getattr(self,'_batch_bit_source',None)
            raw = (batch[1](N) if batch is not None and batch[0] is self.bit_source
                   else [self.bit_source() for _ in range(N)])
        else:
            raw = self._app_bits[:N]
            del self._app_bits[:N]
        qam.queue += self._dtx.data_frame(self._dsc.line(raw), self._dscale)

    def _level_out_trn(self, R, x, known, points, start, mse, train):
        """Where the answerer's TRN came up in steps (v34_level), take them out of the received audio and train again:
        the new fit, False if that is not what is wrong, or None while the level still changes."""
        from v34_level import LONGEST_WAIT, LevelRamp
        here = min(LONGEST_WAIT, int((len(x) - R.lag) / R.spl) - R.LEAD - R._span - 8)
        trn = (v34_tx.trn_symbols(here, "answer", constellation=points)[0] if start is None
               else start.symbols(here, "answer", points))
        ramp = LevelRamp.measure(R, np.concatenate([known[:16], trn])[:here], v34_rx.phase4_equalizer_span())
        if ramp is None:
            return False
        if not ramp.settled and here < LONGEST_WAIT:
            return None
        before = x.copy()
        ramp.level_out(x, R)
        fit = train()
        if fit[0] >= mse / 2:
            x[:] = before
            R._bb_input_len = 0
            R._z = R.update_baseband(x)
            train()
            return False
        self._p4_trn_risen = ramp.risen
        self._ev(f"phase 4: the answerer's TRN came up from {20 * math.log10(ramp.gains.min()):.0f} dB in {ramp.risen} "
                 f"symbols; levelled out, equalizer mse {mse:.3f} -> {fit[0]:.4f}")
        return fit

    def _phase4_rx(self) -> None:
        """Follow the answerer's S-bar + TRN with the adaptive equalizer and read its MP / MP' / E."""
        if (not (getattr(self, '_tracking_packet_poll', False) and self._p4rcv is not None)
                and self.rx_t - self._p4_last < FS // 10):
            return
        self._p4_last = self.rx_t
        spl = FS / self.ans_baud
        if self._p4rcv is None:
            # Search for S-bar + TRN only, not S + S-bar + TRN. Per 11.4.1.2.1 the answerer sends S
            # for 128T, waits for *our* J-prime (100 ms + RTD, 11.4.2.2.1), and only then sends
            # S-bar for 16T followed by TRN -- so its S and S-bar are now about a J-prime exchange
            # apart, not adjacent. Anchoring on the S and expecting S-bar next would look for a
            # transition that arrives a second later than the reference allows.
            s_at = self._p4_flip_abs
            # A flip timestamp is a symbol center after the detector has
            # confirmed the inversion. Retain the S-bar pulse/filter context
            # needed by correlation, even when a whole block arrives at once.
            x0 = max(0, s_at - math.ceil(24 * spl) - 40)
            x = self._rx[x0:]
            if len(x) < int((16 + 700 + 120) * spl):
                return
            R = v34_rx.Phase3Rx(self.ans_baud, self.ans_fc, "answer")
            # This receiver's baseband buffer is self._rx[x0:], while RTP
            # concealment ranges are stored in the caller's absolute rx_t
            # coordinates. Keep the slice origin attached from construction;
            # data-phase streaming sets it later, but Phase-4 TRN needs it now.
            mark_lost(R, x0, self._concealed)
            # Our J requests the answerer's phase-4 constellation. Its J
            # independently requests ours; the two preferences may differ.
            c = self._rx_p4_c
            trn, _ = v34_tx.trn_symbols(800, "answer", constellation=c)
            channel = self._probed_channel()
            got = acquire_phase4(R, x, trn, channel, self._p4_long_tried)
            start = None
            if got is None and getattr(self, "_p3_trained", False):
                start = v34_rx.read_trn_start(self._p3, self._rx[self.info1c_sent_t:], x0 - self.info1c_sent_t, c)
                if start is not None:
                    trn = start.symbols(800, "answer", c)
                    got = acquire_phase4(R, x, trn, channel, self._p4_long_tried)
                    if got is not None:
                        self._ev("the answerer's TRN does not start as 10.1.3.8 says: "
                                 + ("scrambler carried on" if start.rotation is None else "differentially coded"))
            if got is None:
                self._p4_unheard(x0)
                return
            R._z = R.update_baseband(x)
            # k_start is the symbol index, within the matched sequence, at which ref begins. The
            # acquire reference *starts* at S-bar (that is the whole point of the reordering), so
            # S-bar is symbol 0 -- passing 16 here trains 16 symbols late and yields mse ~0.98.
            # As in phase 3: the qualified span unless that fit is poor, then the carrier fit and a span widened by
            # the probed delay distortion (a cold start on S-bar + TRN has no phase-3 equalizer to continue from).
            span = v34_rx.phase4_equalizer_span()
            wide = span + 2 * int(math.ceil(channel_delay_spread(channel) * self.ans_baud))
            known = np.concatenate([v34_tx.s_signal(16, True), trn[:700]])
            mse, used = R.train_known_widening(known, 0, span, wide)
            levelled = False
            if mse > v34_rx.P3_WIDEN_MSE:
                levelled = self._level_out_trn(R, x, known, c, start, mse, lambda: R.train_known_widening(known, 0, span, wide))
                if levelled is None:
                    return
                mse, used = levelled or (mse, used)
            if got.get("shaped") or used != span or getattr(R, "carrier_offset_hz", None):
                self._ev(f"phase 4: answerer TRN on the probed channel (plain correlation "
                         f"{got.get('plain_metric', got['metric']):.2f}), equalizer span {used}, "
                         f"carrier offset {getattr(R, 'carrier_offset_hz', 0.0) or 0.0:+.2f} Hz")
            self._p4R, self._p4_x0 = R, x0
            # TRN is 16 symbols after that, since S-bar is 16T.
            self._p4rcv = v34_rx.Phase4Receiver(R, 16, constellation=c, trn_start=start)
            if levelled:
                # The stretch that came at a part of its level came with that much more noise.
                self._p4rcv.TRN_RATE_MIN_START = max(self._p4rcv.TRN_RATE_MIN_START, self._p4_trn_risen)
            # RTP gaps can arrive during the S-bar search, before this
            # receiver (and its transport guard) exists. note_concealed()
            # retained their absolute RX sample spans; apply them before the
            # first Phase-4 TRN window can train the timing/equalizer loops.
            register_concealed_ranges(self, self._concealed)
            if self.data_rate >= 24000 and not __import__("os").environ.get("V34_NOTL"):   # dense constellations need the timing loop (see README)
                self._p4rcv.eq.ktp, self._p4rcv.eq.kti, self._p4rcv.eq.mu = 0.003, 5e-8, 0.1
            self._ev(f"phase 4: answerer S-bar/TRN found (corr {got['metric']:.2f}), equalizer mse {mse:.3f}")
        rcv = self._p4rcv
        R = self._p4R
        x = self._rx[self._p4_x0:]
        R._z = R.update_baseband(x)
        from v34_evidence import phase4_state
        phase4_state(self, rcv)
        rcv.observer=getattr(self,'receive_dsp',None)
        rcv.evidence_sink = (lambda event, **details: __import__("v34_evidence").emit(self, event, "rx", **details)) if getattr(self, "_v34_event_sink", None) else None
        if self._tone_a_steady(self.PHASE4_TONE_SKIP_S):
            # The answerer has left phase 4 for tone A (a retrain, answered by _phase_retrain_due once the tone has lasted
            # PHASE_RETRAIN_TONE_S). There is nothing to track: the decision-directed equalizer only diverges on a tone and the
            # TRN-end rescan (decode_after_trn) then dominates the CPU, which on the lcp-1/bbs-8 calls put the receive path
            # up to 3.5 s behind real time and delayed the retrain response by about 4 s (lab/V34_TUXEDOCAT_BBS8_CALL.md).
            return
        rcv.feed(None, max_symbols=p4_feed_budget(
            getattr(self, '_tracking_packet_poll', False), self._rx_pace.symbols(P4_RX_SYMBOL_BUDGET)))
        follow_echo_in_phase4(self, rcv, self._p4_x0)
        q = getattr(self, "_qam", None)      # absent in the phase-4 watchdog tests
        if (q is not None and not getattr(self, "_p4_mp_ready", False) and q.fill in (None, self._fill_phase4_trn)
                and len(rcv.idx) >= P4_MP_BURNIN_SYMBOLS and _trn_rate_ready(rcv)):
            self._cap_mp_from_trn(rcv, "call", self.ans_baud)
            if withhold_mp():
                if not getattr(self, "_mp_withheld_logged", False):
                    self._mp_withheld_logged = True
                    self._ev(f"trained on answerer TRN ({len(rcv.idx)} symbols); WITHHOLDING MP (V34_TEST_WITHHOLD_MP)")
            else:
                # Equalizer has burned in on the answerer's TRN, so 11.4.1.1.2 lets us stop TRN and send MP.
                self._p4_mp_ready = True
                q.fill = self._fill_mp
                self._ev(f"trained on answerer TRN ({len(rcv.idx)} symbols); sending MP")
        if rcv.trn_end is None:
            if self.stage == "p4_trn":
                self._ev(f"answerer TRN tracked ({len(rcv.idx)} symbols, slips {rcv.eq.slips}), waiting for its MP")
            # 11.4.1.2.2 permits the answerer to keep sending TRN for
            # 2000 ms + RTD before MP. _end_est is only a mismatch-based
            # estimate and can land early while valid TRN continues; it must
            # not be the origin of a shorter failure timeout. Count from the
            # first TRN symbol and allow one maximum-length Type-1 MP frame
            # after the legal TRN deadline. Keep the old estimate-relative
            # grace only when it would extend this standards-based deadline.
            # If RTD is unavailable, no standards-based upper bound can be
            # computed; leave cleanup to the enclosing connect timeout rather
            # than guessing a shorter peer allowance.
            no_mp_limit = None
            if self.rtd_samples is not None:
                no_mp_limit = p4_no_mp_symbol_limit(self.ans_baud, self.rtd_samples,
                                                    16 if rcv.c16 else 4)
                if rcv._end_est is not None:
                    no_mp_limit = max(no_mp_limit, rcv._end_est + 3000)
            if (no_mp_limit is not None and len(rcv.idx) >= no_mp_limit
                    and self.failed_reason is None):
                end_text = (f"estimated TRN end {rcv._end_est}" if rcv._end_est is not None
                            else "no TRN-end estimate")
                why = (f"answerer sent no decodable MP by the Phase-4 bound ({end_text}; "
                       f"{len(rcv.idx)} TRN symbols, limit {no_mp_limit}; slips {rcv.eq.slips})")
                if rcv.c16 and getattr(self, "p4_stalled", None) is None:
                    # We asked for 16 points and could not read them: phase 3 measured the line on 4 points, which a
                    # nonlinear or dispersive path flatters (V.56bis 8a at -13.5 dBm0: phase-3 mse 0.004, the cold
                    # 16-point phase-4 receiver 0.035, past the 0.030 a 16-point MP needs). Retrain asking for 4 points
                    # (V34Modem carries _rx_p4_max into the fresh caller) instead of ending the call.
                    self._rx_p4_max = 4
                    self.p4_stalled = why + "; we asked for 16 points: retraining on 4"
                    self._ev(self.p4_stalled)
                    return
                self.failure_kind = "phase4-no-mp"
                self.failed_reason = why
                self._ev("FAILED: " + self.failed_reason)
            return
        frames = rcv.frames
        selected_mp = v34_negotiation.final_mp(frames)
        if v34_negotiation.is_cleardown(selected_mp):      # also after an offer, and after our E
            self.failure_kind = "startup-cleardown"
            self.failed_reason = v34_negotiation.PEER_CLEARDOWN
            self.stage = "failed"
            return
        if selected_mp is not None and (self.mp_ans is None or
                any(self.mp_ans.get(k) != v for k, v in selected_mp.items() if k != "ack")):
            if self.e_sent:
                if (v34_negotiation.tolerate_post_e_mp_update()
                        and v34_negotiation.is_precoder_only_mp_update(
                            self.mp_ans or {}, selected_mp)):
                    self._ev("peer changed MP precoder after local E; keeping negotiated profile (opt-in)")
                    selected_mp = None
                else:
                    self.failure_kind = "phase4-mp-changed"
                    self.failed_reason = "peer changed MP parameters after E"
                    self.stage = "failed"
                    return
            else:
                self.mp_ans = dict(selected_mp)
                self._mp_ack = 1
                try:
                    self._prepare_data_mode()
                except v34_negotiation.NoCommonRate as exc:
                    # Both ends measured the line, one of them at a bad moment perhaps: measure again (11.5.1.1).
                    self.p4_stalled = str(exc)
                    self.rates_apart = exc.offers
                    self._ev(self.p4_stalled)
                    return
                except ValueError as exc:
                    self.failure_kind = "phase4-mp-unusable"
                    self.failed_reason = str(exc)
                    self.stage = "failed"
                    return
                self._ev(f"answerer TRN length {rcv.trn_end}; MP received: {frames[0]}")
                self.stage = "p4_mp"
        if selected_mp is not None:
            self.mp_ans = {**(self.mp_ans or {}), **selected_mp}
        got_ack = mp_acknowledged(frames)
        progress = len(frames) + (rcv.b1_symbol is not None)
        if progress != getattr(self, "_p4_progress", None):
            self._p4_progress, self._p4_progress_rx = progress, self.rx_t
        elif self.mp_ans is not None and getattr(self, "p4_stalled", None) is None:
            self.p4_stalled = p4_stall_reason(got_ack=got_ack, e_sent=self.e_sent, b1_seen=rcv.b1_symbol is not None,
                                              idle_samples=self.rx_t - self._p4_progress_rx, baud=self.ans_baud,
                                              rtd_samples=self.rtd_samples, frames=len(frames))
            if self.p4_stalled:
                self._ev(self.p4_stalled)
        if got_ack and not self.e_sent:
            progress_frame = v34_mp.progress_frame_name(frames)
            label = progress_frame or "MP-ACK1/E"
            self._ev(f"answerer {label} received ({len(frames)} frames); sending local E then data")
            self.e_sent = True
        if rcv.b1_symbol is not None and self._rx_b1 is None:
            self._rx_b1 = rcv.b1_symbol
            self._rx_state = None
            self._ev(f"answerer E seen; B1 at symbol {self._rx_b1}")

    def _data_rx(self) -> None:
        """Decode the caller's data frames, optionally retaining bounded timings."""
        profile_enabled = self._data_rx_stage_profile is not None
        profile_started = time.thread_time_ns() if profile_enabled else 0
        profile_stages = {}
        profile_eq = (self._p4rcv.eq if self._p4rcv is not None else None)
        profile_start_symbol = (None if profile_eq is None else profile_eq.k)

        def record_profile(outcome: str, limit_value=None) -> None:
            if not profile_enabled:
                return
            profile_stages['total_ns'] = time.thread_time_ns() - profile_started
            if profile_eq is not None and profile_start_symbol is not None:
                profile_stages['start_symbol'] = profile_start_symbol
                profile_stages['end_symbol'] = profile_eq.k
                profile_stages['symbols_processed'] = profile_eq.k - profile_start_symbol
            if limit_value is not None:
                profile_stages['symbol_limit'] = limit_value
            profile_stages['outcome'] = outcome
            self._data_rx_stage_profile.append(profile_stages)
            if len(self._data_rx_stage_profile) > 128:
                slowest = min(range(len(self._data_rx_stage_profile)),
                              key=lambda i: self._data_rx_stage_profile[i]['total_ns'])
                del self._data_rx_stage_profile[slowest]

        rate_controller = None
        if getattr(self, '_connected_rate_enabled', False):
            from v34_rate_live import controller
            rate_controller = controller(self, 'call')
            if rate_controller is not None and rate_controller.poll():
                record_profile('rate-controller-return')
                return
        b1_task_pending = getattr(self, '_b1_qualification_task', None) is not None
        if self._rx_b1 is None or (self._rx_state is None and
                self.rx_t - self._p3_last < FS // 20 and not b1_task_pending):
            record_profile('await-b1')
            return
        self._p3_last = self.rx_t
        eq = self._p4rcv.eq
        R = self._p4R
        from v34_streaming import update_data_baseband, trim_data_pcm
        stage_started = time.thread_time_ns() if profile_enabled else 0
        update_data_baseband(self,R,self._p4_x0)
        if profile_enabled:
            profile_stages['update_baseband_ns'] = time.thread_time_ns() - stage_started
        rate = self.rx_rate
        if self._rx_state is None:
            stage_started = time.thread_time_ns() if profile_enabled else 0
            if not v34_receive.initialize(self, eq, "answer", self.ans_baud,
                    capture_budget=v34_receive.configured_b1_capture_budget(),
                    staged=os.environ.get('V34_B1_QUALIFY_STAGED', '1') != '0'):
                if profile_enabled:
                    profile_stages['initialize_ns'] = time.thread_time_ns() - stage_started
                record_profile('await-b1')
                return
            if profile_enabled:
                profile_stages['initialize_ns'] = time.thread_time_ns() - stage_started
            # Leave buffered post-B1 symbols for the next media tick; staged
            # qualification and data decoding must not share one callback.
            if hasattr(self, '_b1_incremental_just_completed'):
                del self._b1_incremental_just_completed
            record_profile('b1-qualified')
            return
        st = self._rx_state
        drx = st["drx"]
        vit = st.get("vit")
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
                            v34_datarx.take_frames(self, st, vit, drx, "answer", 200 - st["frames"] % 200))
                if together is not None:
                    raw, ends = together
                    self._data_bits(st, len(ends), raw, 0.0, ends)
                    continue
                u0,u1=vit.decided.pop(0)
                if vit.emit_states:
                    st.setdefault('pend_states', []).append(vit.decided_states.pop(0))
                if vit.emit_metrics:
                    st.setdefault('pend_metrics', []).append(vit.decided_metrics.pop(0))
                st["pend"] += [u0,u1]
                if len(st["pend"])==8:
                    self._data_frame(st,st["pend"],drx);st["pend"]=[]
        limit = rate_controller.limit(eq.available()) if rate_controller is not None else eq.available()
        # Keep a receive backlog from monopolizing one caller-side data tick.
        # The qualified default is 96 symbols per 20 ms of audio; an explicit
        # zero restores the historical unbounded drain.
        if V34_DATA_RX_SYMBOL_BUDGET:
            limit = min(limit, eq.k + self._rx_pace.symbols(V34_DATA_RX_SYMBOL_BUDGET))
        stage_started = time.thread_time_ns() if profile_enabled else 0
        runs = vit is not None and not trellis_erasure and not block_size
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
            if vit is not None:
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
                            vit.feed(st["ys"][0], st["ys"][1]);publish_decided()
                    st["ys"] = []
            else:
                st["ys"].append(y)
                if len(st["ys"]) == 8:
                    self._data_frame(st, st["ys"], drx)
                    st["ys"] = []
        if pending_intervals:
            vit.feed_many(pending_intervals);publish_decided()
        if vit is not None and not block_size:publish_decided()
        pcm_slip.watch_v34_data(self, st, eq)
        if profile_enabled:
            profile_stages['equalize_and_trellis_ns'] = time.thread_time_ns() - stage_started
        stage_started = time.thread_time_ns() if profile_enabled else 0
        v34_receive.observe_quality(self, st, eq)
        self._async_bytes(st)
        trim_data_pcm(self,eq,self._p4_x0)
        if profile_enabled:
            profile_stages['postprocess_ns'] = time.thread_time_ns() - stage_started
        record_profile('data', limit)

    def _data_frame(self, st, syms, drx) -> None:
        states = st.pop('pend_states', None)
        metrics = st.pop('pend_metrics', None)
        eq=getattr(getattr(self,'_p4rcv',None),'eq',None)
        vit=st.get('vit')
        trace_token=v34_datarx.begin_data_state_frame(self,eq,drx,states,metrics) if eq is not None and vit is not None else None
        bits, worst = (drx.decode_frame(syms, trellis_states=states) if states is not None
                       else drx.decode_frame(syms))
        if trace_token is not None:v34_datarx.end_data_state_frame(self,trace_token,drx)
        raw = v34_datarx.descramble_stream(bits, st["hist"][-23:], "answer")
        st["hist"] = (st["hist"] + bits)[-23:]
        v34_evidence.rx_data_bits(self, st, raw)
        self._data_bits(st, 1, raw, worst, [len(raw)])

    def _data_bits(self, st, frames, raw, worst, ends) -> None:
        """What so many mapping frames carried: at most up to the next one that is reported."""
        st["frames"] += frames
        v34_datarx.deliver(self, st, raw, ends)
        st["ones"][0] += sum(raw)
        st["ones"][1] += len(raw)
        if st["frames"] % 200 == 0:
            self._ev(f"data rx: {st['frames']} mapping frames, ones {st['ones'][0] / max(1, st['ones'][1]):.3f}, "
                     f"worst {worst:.2f}, slips {self._p4rcv.eq.slips}, freq {self._p4rcv.eq.freq:.2e}")

    def _async_bytes(self, st) -> None:
        b = st["bits"]
        i = 0
        # skip the scrambled-ones lead-in (the first 23 descrambled bits are not yet valid) by framing on start bits
        while i + 10 <= len(b):
            if b[i] == 0 and b[i + 9] == 1:
                self.rx_bytes.append(sum(b[i + 1 + j] << j for j in range(8)))
                i += 10
            else:
                i += 1
        del b[:i]

    # -- probing (11.2.1.1.4 / 11.2.1.1.5) ----------------------------------------------------------------
    def _confirm_probe_ranging(self) -> None:
        """Commit ranging only after L1 corroborates the selected A reversal.

        The existing bounded search can replace a false second reversal. Its
        probe origin and RTT must describe the same exchange; never use the
        time this method runs as the protocol timeout origin.
        """
        origin = getattr(self, "_b_reversal_rx", None)
        if origin is None:
            return
        old = self.rtd_samples
        selected = int(self.probe_start)
        confirmed_rtd = max(0, selected - origin - int(0.040 * FS))
        self._ranging_reversal_rx, self.probe_start, self.rtd_samples, self._ranging_confirmed = (
            selected, selected, confirmed_rtd, True)
        if old != self.rtd_samples:
            self._ev(f"L1 confirmed ranging reversal at sample {self._ranging_reversal_rx}; "
                     f"round trip delay corrected from {old} to {self.rtd_samples} samples")

    def _probing(self) -> None:
        """Find where L1 starts (a 6 dB power step ~10 ms after the second A reversal), then keep L2 for a while."""
        t0 = int(self.probe_start)
        if self.l1_start is None:
            lo, hi = t0, min(len(self._rx), t0 + int(0.12 * FS))
            seg = self._rx[lo:hi]
            if len(seg) < int(0.12 * FS):
                return
            pw = np.convolve(seg ** 2, np.ones(40) / 40, mode="valid")
            base = np.median(pw[:40]) if len(pw) > 40 else 0
            idx = np.nonzero(pw > max(base * 2.0, 1e4))[0]
            if len(idx) == 0:
                onset = l1_onset_by_spectrum(seg)
                if onset is not None:
                    idx = np.array([onset])
                    self._ev("L1 found by its spectrum (its power step was under the threshold)")
            if len(idx) == 0:
                # Decode only after the complete short probe-onset window is
                # available, and only while no L1 has been found. A validated
                # repeated INFO0a is positive recovery evidence, not a timeout
                # or a relaxation of probe/qualification thresholds.
                self._try_info0a()
                if self.stage != 'probing':
                    return
                # Recovery heuristic: if the chosen reversal was an earlier
                # INFO0-repeat reversal, the actual answering reversal can be
                # just inside this 120 ms search window.  The complete window
                # has already been examined above, so any later detected A
                # reversal is now a valid bounded re-anchor candidate.
                nxt = [r for r in self.a_reversals if r > t0]
                if nxt and self._probe_retries < 3 and self.rx_t > t0 + int(0.30 * FS):
                    self._probe_retries += 1
                    self.probe_start = int(nxt[0])
                    self._ev(f"no L1 after the reversal at {t0}; retrying from {self.probe_start}")
                    return
                # A reversal L1 does not follow is not the answerer's second one (11.2.1.2.5 sends L1 10 ms after
                # it), so the bound on that second reversal still runs: 2000 ms from ours (11.2.2.1.3).
                origin = getattr(self, "_b_reversal_rx", None)
                if origin is not None and self.rx_t - origin >= 2 * FS:
                    self._ev("no L1 after any A reversal within 2000 ms of our B reversal: restarting INFO0c exchange")
                    self._restart_ranging()
                return
            self.l1_start = lo + int(idx[0])
            self._confirm_probe_ranging()
            self._ev(f"L1 detected at sample {self.l1_start}")
        l2_start = self.l1_start + int(0.160 * FS)
        if self.rx_t >= l2_start + int(0.30 * FS):
            self.l2 = self._rx[l2_start + int(0.03 * FS):l2_start + int(0.30 * FS)]
            self.l1 = self._rx[self.l1_start + int(0.02 * FS):l2_start]
            self.probe_result = analyze_probe(self.l2)
            self._ev(f"probe analysis: {self.probe_result}")
            self._play(ToneSrc(1200.0, self.amp))
            self.stage = "toneB2"
            self._ev("sending tone B after L2")

    def _toneB2(self) -> None:
        """After probing, answer Tone A; use V.34's bounded fallback if no reversal arrives."""
        if self._toneb2_t0 is None:
            self._toneb2_t0 = self.rx_t
            self._n_rev0 = len(self.a_reversals)
            self._forget_b2()
        if len(self.a_reversals) > self._n_rev0 and self.b2_reversal_t is None:
            detected_at = self._rx_sample_media_time(self.a_reversals[-1])
            due = None
            media_timing = (not getattr(self, '_first_b_only_media_timing', False)
                            and detected_at is not None and self._tx_media_anchor is not None)
            if media_timing:
                due = self._tx_sample_for_media_time(detected_at + 0.040)
                # RX may deliver the event after a TX packet has already been
                # prepared. Clamp to the first sample not yet generated.
                due = max(self.t, due)
            if due is None:
                due = self.t + int(self.a_reversals[-1]) - self.rx_t + int(0.040 * FS)
            self.b2_reversal_t = due
            self._at(due, self._do_b2_reversal)
            self._ev(f"scheduled second B reversal at tx sample {due}" +
                     (" from RTP media time" if media_timing else ""))
        elif (self.stage == "toneB2" and self.b2_reversal_t is None
              and self.probe_start is not None):
            # V.34 11.2.2.1.4: if no answering Tone A reversal follows the
            # probing exchange, do not wait forever. The 900 ms timer is
            # anchored at the second A reversal from 11.2.1.1.4, not when
            # this state happens to start after receiving L1/L2.
            deadline = int(self.probe_start) + int(0.900 * FS) + (self.rtd_samples or 0)
            if self.rx_t >= deadline:
                due = self.t + int(0.040 * FS)
                self.b2_reversal_t = due
                self._at(due, self._do_b2_reversal)
                self._ev("no Tone A reversal within 900 ms + round-trip delay; "
                         "using V.34 11.2.2.1.4 B-reversal/L1/L2 recovery")
        if self.stage == "toneB2" and self._answerer_reranged():
            return
        if self.stage == "toneB2" and self.l_started and self._a_tone_seen():
            self._begin_info1c()
        elif self.stage == "toneB2" and self.l_started and self._no_tone_a_after_l2():
            self._info1_retries += 1
            self._ev("no tone A after our L2: retraining (11.2.2.1.5)")
            self._respond_to_retrain()

    def _no_tone_a_after_l2(self) -> bool:
        """11.2.2.1.5: 650 ms and a round trip from the start of L2, and not before the echo of L2 can have ended; then
        300 ms more for packets that come late."""
        rtd, start = self.rtd_samples or 0, getattr(self, "_l2_start_rx", None)
        return (start is not None and self._info1_retries < self.INFO1_RETRY_MAX and self.rx_t >= start + int(0.300 * FS)
                + max(int(0.650 * FS) + rtd, int(0.550 * FS) + 2 * rtd))

    def _reversed_tone_a_held(self, r: int, hi: int) -> bool:
        """Whether the tone A after the reversal at ``r`` is the answerer's own, held on until ``hi``: from 5 ms past
        the reversal every window keeps at least half the level tone A had in the 20 ms before it, starts opposite in
        phase to it and never jumps phase again. A copy of the tone (an echo of the answerer's own signal, delayed and
        weaker) carries the old phase and its own copy of the reversal, and is quieter; it is not the answerer still
        sending. Windows are demodulated on one time base, so a steady tone keeps its phase window to window; a small
        frequency offset turns it by a few degrees, far from a reversal."""
        pre = [self._w2400[m] for m in range(-(-(r - int(0.020 * FS)) // WIN), (r - WIN) // WIN)]
        post = [self._w2400[m] for m in range(-(-(r + int(0.005 * FS)) // WIN), hi // WIN)]
        if len(pre) < 2 or len(post) < 2:
            return False
        level = float(np.median(np.abs(pre)))
        if min(abs(w) for w in post) < 0.5 * level:
            return False
        if (post[0] * np.conj(pre[-1])).real >= 0:
            return False
        return all((b * np.conj(a)).real > 0 for a, b in zip(post, post[1:]))

    def _answerer_reranged(self) -> bool:
        """Follow an answerer that went back to ranging instead of answering our tone B (11.2.2.2.3 -> 11.2.1.2.3).

        Its normal reversal here (11.2.1.2.6) is followed by 10 ms of tone A and then silence. When it did not hear
        our tone B in time it sends tone A, a reversal, and keeps tone A on until it hears a B reversal; then it
        ranges and probes us again (11.2.1.2.4-5). On Shurato's 1.6 s line our 11.2.2.1.4 recovery reversal left 6 ms
        after such a reversal arrived, and we sent L1/L2 while the answerer sent its own. Tone A still steady from
        20 to 40 ms after the reversal (twice the 10 ms tail and more) tells the two apart; then we range as the call
        modem does in 11.2.1.1.3-4."""
        if self._b2_emitted is None or len(self.a_reversals) <= self._n_rev0:
            return False
        r = self.a_reversals[-1]
        if r == self._rerange_checked:
            return False
        lo, hi = int(r) + int(0.020 * FS), int(r) + int(0.040 * FS)
        if self._wins * WIN < hi:
            return False                                    # not yet heard 40 ms past it
        self._rerange_checked = r
        if not all(self._steady(m) for m in range(-(-lo // WIN), hi // WIN)):
            return False
        if not self._reversed_tone_a_held(int(r), hi):
            return False
        emitted_media, emitted_rx = self._b2_emitted
        b2_t = self.b2_reversal_t
        with self._tx_lock:
            self._actions.clear()                          # our L1/L2, if not yet under way
            self.probe_start = self.l1_start = None
            self._probe_retries = 0
            self._toneb2_t0 = self.b2_reversal_t = None
            self._forget_b2()
            self.l_started = False
            self.l2_start_t = self.l2_planned_end_t = 1 << 60
            self.a_reversals[:] = [r]
            if emitted_rx >= r:
                # Our B reversal followed its reversal: the answerer takes it for the ranging one. Stop probing
                # (11.2.1.1.3: silence after the B reversal) and wait for its second reversal, as in b_done.
                self._play(Silence())
                self.b_reversal_t = b2_t
                self._b_reversal_rx, self._first_b_emitted_media = emitted_rx, emitted_media
                self.stage = "b_done"
                self._ev(f"answerer ranging again (tone A held after its reversal at {int(r)}): our B reversal at "
                         f"rx {emitted_rx} answered it; silent, waiting for its second reversal")
            else:
                # It reversed after ours: answer it with tone B and a B reversal 40 ms later (11.2.1.1.3).
                self._play(ToneSrc(1200.0, self.amp))
                self.b_reversal_t = self._b_reversal_rx = None
                self.stage = "info0_ack"
                self._ev(f"answerer ranging again (tone A held after its reversal at {int(r)}): answering it "
                         f"with tone B and a B reversal")
        return True

    def _emission_point(self) -> tuple[float | None, int]:
        """(media time, receive sample) of the transmit sample about to go out: the same instant on both timelines,
        as _do_b_reversal places the first B reversal. Without media anchors, the receive cursor now."""
        if self._tx_media_anchor is not None and self._rx_media_anchor is not None:
            origin, deadline = self._tx_media_anchor
            at = deadline + (self.t - origin) / FS
            rx_origin, rx_deadline = self._rx_media_anchor
            return at, rx_origin + int(round((at - rx_deadline) * FS))
        return None, int(self.rx_t)

    def _do_b2_reversal(self) -> None:
        self._b2_win = self._wins
        self._b2_emitted = self._emission_point()
        self._src.reverse()
        self._ev("tone B phase reversal sent (second)")
        self._at(self.t + int(0.010 * FS), self._start_l)

    def _start_l(self) -> None:
        l1 = probing_signal(0.160, self.rms * 2.0)          # +6 dB
        l2 = probing_signal(0.550 + (self.rtd_samples or 0) / FS, self.rms)
        self._play(ArraySrc(l1), [ArraySrc(l2), Silence()])
        self.l_started = True
        self.l2_start_t = self.t + len(l1)
        self.l2_planned_end_t = self.l2_start_t + len(l2)
        self._l2_start_rx = self.rx_t + len(l1)           # the same instant on our receive timeline
        self._ev(f"L1 then L2 started (tx {self.t}, rx {self.rx_t})")

    def _a_tone_seen(self) -> bool:
        j = self._wins - 1
        l2_start_rx = self.l2_start_t
        if j * WIN < l2_start_rx or j < 6:
            return False
        if not all(self._steady(m) for m in range(j - 5, j + 1)):
            return False
        if os.environ.get('V34_L2_GUARD') == '1' and self._b2_win is not None and self.t < self.l2_planned_end_t:
            # Opt-in (lab/V34_NO_INFO1A_GT1_GT6.md): the answerer's tone A pauses while it receives our L1/L2 (312-328 non-steady
            # windows between our second tone B reversal and its return in every normal call). Tone A that never paused is stale:
            # on gt6 it ended L2 after 0.04 s and the answerer never got a usable L2. Keep sending L2 until it ends.
            gap = sum(1 for m in range(self._b2_win, j - 5) if not self._steady(m))
            if gap < self.L2_GUARD_MIN_GAP_WINDOWS:
                return False
        return True

    L2_GUARD_MIN_GAP_WINDOWS = 40                           # 100 ms of 2.5 ms windows without steady tone A

    def _tone_a_on(self) -> bool:
        """Tone A solidly present, which is all 11.2.1.1.3 asks before the first tone B reversal."""
        j = self._wins - 1
        if j < 12:
            return False
        return all(self._steady(m) for m in range(j - 5, j + 1))

    def _train_echo_canceller(self):
        """Fit the far echo path on our probe's echo (the answerer is quiet then) and return the received audio
        with the echo our canceller will remove taken out, so the rate projection sees what will be left."""
        l2, rtd = getattr(self, "_l2_start_rx", None), getattr(self, "rtd_samples", None)
        if self._ec is None or l2 is None or rtd is None:
            return self._rx
        off = self.l2_start_t - l2                         # transmit counter minus receive counter
        hint = rtd - off                                   # receive index of an echo = transmit index + delay
        # (rtd has 40 ms taken off for the far modem turning round; the echo does not wait for it, so the search
        # runs 100 ms either side)
        # back far enough to hold our L1 -> L2 step with received samples before it, at the earliest delay searched
        lo = l2 + rtd - int(0.10 * FS) - int(0.160 * FS)
        hi = self.rx_t - int(0.05 * FS)
        info = self._ec.train(lo, hi, hint - int(0.10 * FS), hint + int(0.10 * FS),
                              tx_span=(self.l2_start_t - int(0.160 * FS), self.t),
                              event_tx=self.l2_start_t)
        self._ev(f"far-echo canceller: {info}")
        if not self._ec.enabled:
            return self._rx
        view = self._rx.copy()
        view[lo:self.rx_t] = self._ec.residual(lo, self.rx_t)
        return view

    def _own_probe_echo(self, rx=None):
        # Called when the answerer's tone A has come back (it pauses tone A while it receives our probe): only
        # the stretch before that is our echo alone, so the window closes 50 ms before tone A was detected.
        rx = self._rx if rx is None else rx
        l2, rtd = getattr(self, "_l2_start_rx", None), getattr(self, "rtd_samples", None)
        seg = probe_echo_window(rx, l2, rtd, self.rx_t - int(0.05 * FS))
        if seg is None or len(seg) <= 400:
            self._ev(f"no echo window for our probe (L2 at {l2}, round trip {rtd}, received {len(self._rx)})")
            return None
        return probe_echo_tones(seg)

    def _finish_l2(self) -> None:
        """Synchronous compatibility surface; runtime uses _begin_info1c."""
        work = self._info1c_steps()
        while True:
            try:
                next(work)
            except StopIteration as done:
                self._publish_info1c(done.value)
                return

    def _begin_info1c(self) -> None:
        from v34_startup_work import StartupWork
        # Bound local computation from this observed progress event, not
        # from an earlier B that may belong to an already recovered attempt.
        # 11.2.2.2.4 supplies the 2s+2RTT scale; reserve one RTT and the
        # outgoing frame. This is a local work budget, NOT a claim that we
        # know when the peer's independently restarted timer expires.
        deadline = int(self.rx_t + 2 * FS + (self.rtd_samples or 0)
                       - (vi.FRAME_LENGTH['info1c'] + 3) * FS / vi.BAUD)
        self.stage = 'info1c_preparing'
        with self._tx_lock:
            self._play(Silence())
        # Respond as early as measured packet/service headroom permits.
        # The local deadline is a guard, not a target response time.
        self._info1c_work = StartupWork(self._info1c_steps(), deadline, self.rx_t,
                                       dynamic=True)
        self._ev(f"INFO1c preparation started; deadline rx sample {deadline}")

    def _advance_info1c(self, packet_samples=None) -> None:
        work = self._info1c_work
        started = getattr(self, '_info1c_callback_started', None)
        driver_started = time.perf_counter()
        preparation_before = work.total_seconds
        work.advance(self.rx_t,packet_samples=packet_samples or getattr(self,'_info1c_packet_samples',None),
                     callback_started=started)
        if not work.done:
            self._ev(f"INFO1c preparation progress: slice {work.slices}, steps {work.steps_completed}")
            if started is None:
                work.record_callback(work.total_seconds-preparation_before,
                                     time.perf_counter()-driver_started,0,'preparation-driver-only')
            return
        # A completed measurement can legitimately report every symbol rate
        # unusable (Table 15). Preserve the synchronous path's INFO1c report
        # rather than converting that result into a local scheduler failure.
        # An expired partial checkpoint still needs at least one usable rate;
        # zero unmeasured slots are not a completed negative measurement.
        try:
            if work.result is None or (work.expired and not any(b['max_rate'] for b in work.result)):
                self.failure_kind = "info1c-no-projection"
                self.failed_reason = ('INFO1c preparation deadline: no completed usable projection' if work.expired
                                      else 'INFO1c preparation: no completed usable projection')
                self.stage = 'failed'
                self._ev('FAILED: ' + self.failed_reason)
                return
            if work.expired and work.checkpoint_step == 'projection-plan':
                self._ev("INFO1c preparation deadline: no rate tried out; what the probe's tones say goes out")
            elif work.expired and work.checkpoint_step == 'projection-widest':
                self._ev("INFO1c preparation deadline: only the widest band tried out; what the probe's tones say "
                         "goes out, with that as its limit at 3429 baud")
            if not any(b['max_rate'] for b in work.result):
                self._ev('INFO1c completed measurement: no usable symbol rate; reporting zero-rate blocks')
            self._publish_info1c(work.result)
        finally:
            if started is None:
                work.record_callback(work.total_seconds-preparation_before,
                                     time.perf_counter()-driver_started,0,'preparation-driver-only')
                self._report_info1c_work(work)

    def _report_info1c_work(self, work):
        if work.reported:
            return
        work.reported = True
        self._info1c_work_stats = work.report(self.rx_t)
        status = 'DEADLINE' if work.expired else 'complete'
        # Keep the human log compact; exact bounded per-callback measurements
        # travel once in the structured evidence event on both outcomes.
        summary = {key:value for key,value in self._info1c_work_stats.items() if key != 'callbacks'}
        self._ev(f'INFO1c preparation {status}: {summary}')
        from v34_evidence import emit
        emit(self,'info1c-preparation',status=status,statistics=self._info1c_work_stats,
             timing_scope='core RX through publication, before final summary serialization; excludes DCE/RTP threads')

    def _info1c_steps(self):
        self._ev("tone A heard; ending L2, preparing INFO1c")
        # Snapshot before the first yield: future RX callbacks must not move
        # the echo measurement's end or admit later peer tones into its fit.
        x, rx_end, tx_end = self._rx, self.rx_t, self.t
        # analyze_probe already measured this same immutable L2. Do not run
        # the 21-tone frequency fit a second time in the publication callback.
        measured_offset = (self.probe_result or {}).get('freq_offset_hz')
        self._info1c_frequency = (self.freq_offset_units if measured_offset is None
                                  else int(max(-511,min(511,round(measured_offset/.02)))))
        yield dict(step='info1c-frequency-field')
        ec = self._ec
        l2, rtd = getattr(self, '_l2_start_rx', None), self.rtd_samples
        if ec is not None and l2 is not None and rtd is not None:
            off = self.l2_start_t-l2
            hint = rtd-off
            # L1's length more than the search's own reach: samples before the step at every delay
            lo, hi = l2+rtd-int(.10*FS)-int(.160*FS), rx_end-int(.05*FS)
            def stop_search():
                work = getattr(self, '_info1c_work', None)
                # Leave 150ms of the bounded preparation window for the
                # selected fit and at least one measured rate projection.
                return work is not None and (self.rx_t >= work.deadline_sample-int(.15*FS)
                    or work.clock() >= work.wall_deadline-.15)
            info = yield from ec.train_steps(lo, hi, hint-int(.10*FS), hint+int(.10*FS),
                tx_span=(self.l2_start_t-int(.160*FS),tx_end), event_tx=self.l2_start_t,
                should_stop=stop_search)
            self._ev(f"far-echo canceller: {info}")
            if ec.enabled:
                # Avoid copying/re-filtering the whole recording; only the
                # finite spectrum-scoring window is needed below.
                window = probe_echo_window(x,l2,rtd,rx_end-int(.05*FS))
                if window is not None:
                    first = int(l2+rtd+.05*FS)
                    echo = probe_echo_tones(ec.residual(first,first+len(window)))
                else:
                    echo = None
            else:
                window = probe_echo_window(x,l2,rtd,rx_end-int(.05*FS))
                echo = probe_echo_tones(window) if window is not None and len(window)>400 else None
        else:
            echo = None
        yield dict(step='echo-spectrum')
        self._probe_for_rate = v34_rate_select.with_echo(self.probe_result,echo)
        if self._probe_for_rate is not self.probe_result:
            self._ev(f"echo of our probe: {self._probe_for_rate.get('echo_note')}")
        return (yield from v34_rate_select.project_steps(self._probe_for_rate,self.symbol_rates))

    def _publish_info1c(self, blocks) -> None:
        top = v34_negotiation.peer_top(self.info0a or self._peer_info0)
        blocks = [dict(b, max_rate=min(top, b['max_rate'])) for b in blocks]
        self._ev(f"INFO1c projection: {[(b['max_rate'], b['hi_carrier']) for b in blocks]}")
        self._info1c_blocks = blocks
        offset = getattr(self, '_info1c_frequency', None)
        if offset is None:
            offset = self.freq_offset_units
        info = vi.build_info1c(blocks=blocks, freq_offset=offset)
        from v34_evidence import info_tx
        info_tx(self, info)
        sig = vi.InfoModulator("call", amplitude=self.amp, guard=False).modulate(info, tail_bits=2)
        with self._tx_lock:
            self._play(ArraySrc(sig), [Silence()])
            self.stage = "info1c_sent"
            self.info1c_sent_t = self._info1c_end = self.t + len(sig)
            self._info1c_signal, self._info1c_repeats, self._info1c_looks = sig, 0, None
            self._info1c_asked = 0
            self._info_checked = 0

    @property
    def freq_offset_units(self) -> int:
        return freq_offset_units(getattr(self, "l2", None))


def probe_echo_window(rx: np.ndarray, l2_tx_start: int, rtd: int | None, end: int | None = None):
    """The stretch of our own received audio that is only the echo of our L2: from one round trip after our L2
    started (plus 50 ms to clear the L1/L2 step), up to 270 ms like the probe analysis -- whatever has arrived,
    since the far end may end the probe soon after (at least 150 ms). ``end`` bounds it (receive sample index):
    the far end's own L1/L2 carries the very same tones, so the window must close before it arrives and when the
    echo of our L2 stops. None when unknown or too short."""
    if rtd is None or l2_tx_start is None:
        return None
    a = int(l2_tx_start + rtd + 0.05 * FS)
    b = min(a + int(0.27 * FS), len(rx), int(end) if end is not None else len(rx))
    if a < 0 or b - a < int(0.15 * FS):
        return None
    return rx[a:b]


def probe_echo_tones(seg: np.ndarray) -> dict | None:
    """Amplitude of each probe tone in ``seg`` measured on exact bins: L1/L2 repeats every 160 samples (20 ms,
    the 150 Hz grid), so averaging whole periods and taking a 160-point DFT puts every tone -- ours, and the
    single tones A (2400 Hz) and B (1200 Hz) the far end may be sending -- on its own 50 Hz bin with no leakage.
    A plain long DFT let tone A leak ~-29 dB into the neighbouring probe bins and read as echo."""
    n = (len(seg) // 160) * 160
    if n < 160 * 4:
        return None
    per = np.asarray(seg[:n], dtype=float).reshape(-1, 160).mean(axis=0)
    X = np.fft.rfft(per)
    return {"tone_amp": {f: float(abs(X[f // 50]) * 2 / 160) for f in L_TONES}}


PROBE_OFFSET_BLOCK = 160          # one L2 period (20 ms): the tones are orthogonal over it, offsets to +-25 Hz unambiguous
PROBE_OFFSET_MAX_HZ = 20.0


@lru_cache(maxsize=None)
def _probe_period(freqs: tuple) -> np.ndarray:
    """exp(-2 pi i f n / FS) over one PROBE_OFFSET_BLOCK, a row per frequency: they all repeat after it."""
    assert not any(f * PROBE_OFFSET_BLOCK % FS for f in freqs)
    waves = np.exp(-2j * math.pi * np.outer(freqs, np.arange(PROBE_OFFSET_BLOCK)) / FS)
    waves.flags.writeable = False
    return waves


def probe_frequency_offset(l2: np.ndarray) -> float:
    """The carrier frequency offset of the far end's L2 as received (Hz; the line moved every tone by this much).
    Each strong tone's phase is read once per L2 period and its slope fitted; the median across tones is the offset.
    Without it a few Hz reads as noise in the probe and phase 3 demodulates off frequency (V.56bis allows offsets of
    several Hz; linesim 3 Hz: probe SNR 39 -> 25 dB and the phase-3 fit failed at mse 0.91, 2 Hz still trained)."""
    l2 = np.asarray(l2, dtype=float)
    nb = len(l2) // PROBE_OFFSET_BLOCK
    if nb < 3:
        return 0.0
    blocks = l2[:nb * PROBE_OFFSET_BLOCK].reshape(nb, PROBE_OFFSET_BLOCK)
    z = _probe_period(tuple(L_TONES)) @ blocks.T                            # a row for each tone, its phase at each period
    weight = np.abs(z).mean(axis=1)
    z, weight = z[weight > 0], weight[weight > 0]
    if not len(z):
        return 0.0
    at = np.arange(nb) - (nb - 1) / 2
    slope = np.unwrap(np.angle(z), axis=1) @ at / (at @ at)                 # the straight line through them
    est = slope / (2 * math.pi * PROBE_OFFSET_BLOCK / FS)
    order = np.argsort(est)
    est, weight = est[order], weight[order]
    cum = np.cumsum(weight)
    off = float(est[int(np.searchsorted(cum, cum[-1] / 2))])               # weighted median: strong tones decide
    return off if abs(off) <= PROBE_OFFSET_MAX_HZ else 0.0


def offset_units(hz: float) -> int:
    """A frequency offset as INFO1a and INFO1c say it."""
    return int(max(-511, min(511, round(hz / 0.02))))


def freq_offset_units(l2) -> int:
    """INFO1a/INFO1c frequency offset field (0.02 Hz units, 10-bit signed) for a received L2."""
    if l2 is None or len(l2) < 3 * PROBE_OFFSET_BLOCK:
        return 0
    return offset_units(probe_frequency_offset(l2))


def p3_relock_bar(lock: float) -> float:
    """The correlation a phase-3 S/PP search must beat after a lock at ``lock`` failed training: clearly above it
    (a whole S/PP correlates ~0.84, a partial one ~0.6), but never past what a correlation can reach -- a lock
    already near 1 (0.954 live, Shurato's 2026-12-18, then "above 1.05") leaves half its distance to 1 to beat."""
    return min(lock + 0.1, (lock + 1.0) / 2)


def received_offset_hz(probe: dict | None) -> float:
    """The far carrier's offset this receiver measured on its L2 (analyze_probe), to demodulate phase 3 on."""
    return float((probe or {}).get("freq_offset_hz") or 0.0)


def analyze_probe(l2: np.ndarray) -> dict:
    """Per-tone level (dB re full scale amplitude) of the 21 probing tones plus the noise at the omitted ones, read
    at the frequencies the line delivered them on (probe_frequency_offset)."""
    n = len(l2)
    out = {}
    cplx = {}
    off = probe_frequency_offset(l2)
    # The tones repeat every period: with the offset taken out, one sum of all the periods has every tone in it.
    moved = np.zeros(-(-n // PROBE_OFFSET_BLOCK) * PROBE_OFFSET_BLOCK, dtype=complex)
    moved[:n] = l2 * np.exp(-2j * math.pi * off * (np.arange(n) / FS))
    freqs = (*L_TONES, 900, 1200, 1800, 2400)
    read = _probe_period(freqs) @ moved.reshape(-1, PROBE_OFFSET_BLOCK).sum(axis=0) * 2 / n
    for f, z in zip(freqs, read.tolist()):
        out[f] = abs(z)
        if f in L_TONES:
            cplx[f] = z * (-1 if L_TONES[f] == 180 else 1)        # undo the tone's transmitted phase
    sig = np.array([out[f] for f in L_TONES])
    noise = np.array([out[f] for f in (900, 1200, 1800, 2400)])
    # each tone's own SNR against the noise at the omitted tones (capped at 60 dB: a quiet digital path has
    # almost no noise there, and then the band edges, where tones are attenuated, still decide)
    npow = max(float(np.mean(noise ** 2)), float(np.mean(sig ** 2)) * 1e-6, 1e-12)
    tone_snr = {f: float(10 * math.log10(max(out[f] ** 2, 1e-12) / npow)) for f in L_TONES}
    return {"tone_rms": float(np.sqrt(np.mean(sig ** 2) / 2)), "omitted_rms": float(np.sqrt(np.mean(noise ** 2) / 2)),
            "snr_db": float(20 * math.log10((np.mean(sig ** 2) + 1e-9) / (np.mean(noise ** 2) + 1e-9)) / 2),
            "tone_snr_db": tone_snr, "tone_amp": {f: float(out[f]) for f in L_TONES},
            "tone_response": cplx, "freq_offset_hz": off}


@lru_cache(maxsize=4)
def _delays_undone(freqs: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Every bulk delay a probe can have (L2 repeats every 20 ms), and the turn that undoes it at each frequency."""
    taus = np.arange(0, 160, 0.25) / FS
    turns = np.exp(2j * math.pi * np.outer(taus, freqs))
    turns.flags.writeable = False
    return taus, turns


def channel_from_probe(probe: dict | None) -> dict | None:
    """The far end's channel at the probe tones, as its phase-3 S/PP will see it (they cross the same path as L2):
    complex response with the bulk delay removed (the delay that best lines the tones up) and unit mean power, so only
    the line's dispersion and amplitude shape remain. None without a usable probe."""
    resp = (probe or {}).get("tone_response")
    if not resp or len(resp) < 8:
        return None
    f = np.array(sorted(resp), dtype=float)
    h = np.array([resp[k] for k in sorted(resp)], dtype=complex)
    if not np.any(np.abs(h) > 0):
        return None
    taus, turns = _delays_undone(tuple(f.tolist()))
    tau = taus[int(np.argmax(np.abs(turns @ h)))]
    h = h * np.exp(2j * math.pi * f * tau)
    h = h / np.exp(1j * np.angle(np.sum(h)))
    h = h / math.sqrt(float(np.mean(np.abs(h) ** 2)))
    return {float(a): complex(b) for a, b in zip(f, h)}


def predicted_equalizer_mse(probe: dict | None, baud: float, fc: float, role: str = "call", seed: int = 1,
                            span: int = 12):
    """Synchronous adapter for the staged probe equalizer prediction."""
    work = predicted_equalizer_mse_steps(probe, baud, fc, role, seed, span)
    while True:
        try:
            next(work)
        except StopIteration as done:
            return done.value

def predicted_equalizer_mse_steps(probe: dict | None, baud: float, fc: float, role: str = "call", seed: int = 1,
                            span: int = 12, reference_cache=None):
    """The phase-3 equalizer mse our own trainer would reach on the probed line, by running it: PP + 700 TRN
    symbols modulated at ``baud``/``fc``, passed through the probed channel response (channel_from_probe), with
    noise shaped to the probe's per-tone SNR, then acquired and fitted exactly as phase 3 does (span 12, widened by
    the probed delay distortion when that fit is poor; ``span`` is where it starts: phase 3's 12, or the data-mode
    equalizer's v34_rx.phase4_equalizer_span() when the question is what data mode carries). Probe SNR alone misses
    the residual ISI a finite equalizer
    leaves on a dispersive line (V.56bis 8a: ~20 dB by probe, ~12 dB equalized). Returns (mse, span), or None
    without a usable probe.

    ``reference_cache``: of the caller, for several predictions with this probe; what they have in common is worked out
    once."""
    cache = {} if reference_cache is None else reference_cache
    if 'channel' not in cache:
        cache['channel'] = channel_from_probe(probe)
    channel = cache['channel']
    yield {"step": "prediction-channel-estimate"}
    snr = (probe or {}).get("tone_snr_db") or {}
    if not channel or not snr:
        return None
    if ('symbols', role) not in cache:
        cache['symbols', role] = np.concatenate([v34_tx.s_signal(128), v34_tx.s_signal(16, True), v34_rx.pp_reference()[:288],
                                                 v34_tx.trn_symbols(700, role)[0]])
    seq = cache['symbols', role]
    lead = np.zeros(64, dtype=complex)
    yield {"step": "prediction-symbols"}
    # Synthetic rate prediction only: 512-sample tiles amortize pulse-vector
    # overhead without returning to the unbounded full-waveform evaluation.
    if ('waveform', role, baud) not in cache:               # the same for both carriers but for the turning
        cache['waveform', role, baud] = yield from v34_tx.qam_modulate_steps(
            np.concatenate([lead, seq, lead]), baud, 0.0, 1000.0, baseband=True, block=512)
    base = cache['waveform', role, baud]
    n = len(base)
    x = (base * np.exp(2j * math.pi * fc / FS * np.arange(n))).real
    yield {"step": "prediction-waveform"}
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    if ('line', nfft, seed) not in cache:
        cache['line', nfft, seed] = _line_and_noise(channel, snr, nfft, seed)
        yield {"step": "prediction-line"}
    h, noise = cache['line', nfft, seed]
    Y = np.fft.rfft(x, nfft) * h
    # Noise spectrum: per frequency, the received signal power over that frequency's SNR.
    near = v34_rx.sums_along(np.pad(np.abs(Y) ** 2, 32), 65)
    y = np.fft.irfft(Y + np.sqrt(near) * noise, nfft)[:n]
    yield {"step": "prediction-channel"}
    R = v34_rx.Phase3Rx(baud, fc, role)
    got = yield from R.acquire_steps(y, seq=seq[:432], channel=channel, block=512,
                                    reference_cache=reference_cache)
    if got is None:
        return None
    yield {"step": "prediction-acquire"}
    R._z = R.update_baseband(y)
    yield {"step": "prediction-baseband"}
    known = seq[144:]                                       # PP and TRN
    tiles = {}
    mse = yield from R.train_known_steps(known,144,span=span,tiles=tiles)
    yield {"step": "prediction-fit"}
    wide = span + 2 * int(math.ceil(channel_delay_spread(channel) * baud))
    if mse > v34_rx.P3_WIDEN_MSE and wide > span:
        mse_w = yield from R.train_known_steps(known,144,span=wide,tiles=tiles)
        yield {"step": "prediction-wide-fit"}
        if mse_w < mse:
            mse, span = mse_w, wide
    return float(mse), span


def _line_and_noise(channel: dict, snr: dict, nfft: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """At the frequencies of a transform: the probed line's response, and a noise that is as far below a signal as the
    probe's tones say, for a signal whose power in 65 neighbours together is 1."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(nfft, 1.0 / FS)
    fk = np.array(sorted(channel), dtype=float)
    hk = np.array([channel[k] for k in sorted(channel)], dtype=complex)
    h = np.interp(f, fk, hk.real, left=0.0, right=0.0) + 1j * np.interp(f, fk, hk.imag, left=0.0, right=0.0)
    sk = np.array([snr.get(k, max(snr.values())) for k in sorted(channel)], dtype=float)
    snr_f = 10 ** (np.interp(f, fk, sk) / 10)
    level = np.sqrt(np.where(np.abs(h) > 0, 1 / np.maximum(snr_f, 1e-3), 0.0) / 65 / 2)
    return h, level * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))


def channel_delay_spread(channel: dict | None, min_rel_amp: float = 0.3) -> float:
    """Envelope delay distortion of the probed channel, seconds: the range of group delay (phase slope between
    adjacent probe tones, as V.56bis specifies EDD) over tones within ``min_rel_amp`` of the strongest. A flat or
    linear-phase line gives ~0; V.56bis EDD-3 several ms. 0 without a channel."""
    if not channel:
        return 0.0
    f = np.array(sorted(channel), dtype=float)
    h = np.array([channel[k] for k in sorted(channel)], dtype=complex)
    a = np.abs(h)
    ok = (a[:-1] >= min_rel_amp * a.max()) & (a[1:] >= min_rel_amp * a.max())
    if ok.sum() < 3:
        return 0.0
    dphi = np.angle(h[1:] * np.conj(h[:-1]))[ok]
    # The tone step aliases group delay modulo 1/150 Hz; measure each step about the median so the distortion,
    # not the absolute delay, has to stay inside +-3.3 ms.
    mid = float(np.median(dphi))
    dphi = mid + np.angle(np.exp(1j * (dphi - mid)))
    tau = -dphi / (2 * math.pi * np.diff(f)[ok])
    return float(tau.max() - tau.min())


class _QamSrc:
    def __init__(self, qam):
        self.qam = qam
        self.done = False

    def read(self, n: int) -> np.ndarray:
        return self.qam.read(n)
