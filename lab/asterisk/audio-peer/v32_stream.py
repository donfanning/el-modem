"""Streaming V.32 caller modem in Python.

Reference-informed design choices are credited in ``docs/SOURCE_PROVENANCE.md``;
this module does not assert clean-room authorship.

``V32Modem`` has the same surface as the lab's other engines (``feed_pcm`` / ``tx_samples`` /
``feed_bytes`` / ``connected`` / ``bit_rate`` / ``pending_bits``) and runs the whole V.32 caller
sequence on a live 8 kHz (or, for the lab rig, 9.6 kHz) sample stream:

    LISTEN   ANS / AC from the answerer  ->  we send AA
    AA / CC  AC->CA reversal -> we send CC; second reversal ends the round-trip estimate
    TRAIN1   the answerer trains (S, S-bar, TRN 8044, R1) while we are silent; we locate its TRN,
             train the T/2 equaliser on it, and schedule our own training
    TX       we send S (752) S-bar (16) TRN (7424) and R2; the answerer is silent, which is when the
             echo canceller learns (delay search, then NLMS)
    TRAIN2   the answerer answers with a second S/S-bar/TRN and R3; we retrain on it, decode R3,
             pick the best common rate and send E
    DATA     wait for its E, then decode trellis/4800 data (Viterbi at 7200/9600) into bytes

Timeline constants come from measurements against the Smart Link answerer (lab/slmodem-peer).
Signal chain: real samples -> mix by the carrier -> windowed-sinc low-pass evaluated only at the
2-samples-per-symbol output instants (fractional position, so the symbol clock can be nudged) ->
echo cancel (complex NLMS on the baseband) -> T/2 LMS equaliser -> slicer/PLL -> bits.
"""

from __future__ import annotations

import cmath
import copy
import math
import os
import struct
from collections import deque
from functools import lru_cache
from itertools import zip_longest

from v32_caller import (NOMINAL_TX_RMS, is_e_word,
    A, GPA, GPC, NR_DIFF, POINTS, RATE_BITS, RATE_WORD_BASE, TCM_BITS, V32CallerTx, V32_TCM, ZTAB4,
    Scrambler,
)
from v42_layer import V42Layer
import v32_native
from v32_rate_session import RateSession, RateWatch, decoder_seed, last_bits, tone_start
from v32_rx import (
    TLEN,
    TRN_AC, Equalizer, ViterbiStream, expected_trn, slice4, slice_to,
)

BAUD = 2400
CARRIER = 1800.0
IMPLEMENTED_RATES = (14400, 12000, 9600, 7200, 4800)

# measured against the Smart Link answerer (seconds, from the detected second AC reversal)
LONGEST_S = 6000                     # symbols: a caller's S covers its round trip, here up to 2.5 s
# How much longer than any round trip the caller waits for a reversal before it acts as if one was lost. More than the
# answerer's own margin (AC2_MARGIN_S), so that of two El-Modems only one acts.
UNANSWERED_MARGIN_S = 1.0
S_AFTER_REVERSAL = 0.078             # answerer's S starts this long after the back-reversal
TRN_AFTER_S = (256 + 16) / BAUD      # its TRN follows S and S-bar
ECHO_TRAINING_MAX_S = 8192 / BAUD     # V.32 5.4 Note 3: longest echo-canceller sequence before S
# How far past the prediction to keep looking: that sequence plus a long S. A Patton dial-in pool sent
# 3.6 s of echo-canceller training and then S for more than 0.56 s (its end unseen, 2026-11-21).
# An outer safety limit, not an operating point: the search starts at the prediction from the measured round
# trip and slides on from there; this only bounds how long it slides before the call gives up.
LOCATE1_MAX_S = 8.0
# V.32 5.5 / Figure 5b: an answerer that restarts with AC wants the start-up again. While we look for its
# first TRN, AC that follows a break (silence or echo-canceller training) and lasts this long is that.
ANSWERER_RESTART_AC_S = 1.0             # only where nothing measured the round trip
ANSWERER_RESTARTS_MAX = 2
# With measurements (dynamic adaptation step 2): AC after a break longer than any path dropout, still present after
# the AC the answerer holds until it hears us stop must have ended (our second reversal + round trip + its 64T
# turnaround), and confirmed over this many detector blocks. Its S never reaches the detector (the 1800 Hz carrier
# line fails the 600/3000 Hz purity test: checked on 22 recorded Patton gateway calls), so no duration separates them.
RESTART_CONFIRM_BLOCKS = 3
RESTART_BREAK_BLOCKS = 3                 # the break before it, where nothing measured the path
# An automode answerer (a Patton dial-in pool) whose short AC window closes before our CC can reach it over a
# 1.25 s round trip moves on (V.21, then AC again ~4 s later). Its AC/CA gone longer than any dropout the path
# has shown means that attempt is over: back to AA, so its next AC starts a fresh handshake rather than reading
# as the second reversal. The bound is the path's worst measured arrival gap plus AC_GONE_BLOCKS detector blocks
# (dynamic adaptation step 2); AC_GONE_S applies only where nothing measured the path.
AC_GONE_S = 0.5
AC_GONE_BLOCKS = 2

# Tone detection is judged by what the signal is (its purity), not by how loud it arrives: V.32 bis 3.1 calls
# line-signal thresholds inapplicable, and a fixed amplitude threw away every answerer arriving below about
# -35 dBm0 per tone (a 6-9 dB trunk plus a long loop: ordinary V.56bis lines). The only absolute floor left is
# "is anything there at all", the V-series detector OFF level.
SIGNAL_FLOOR_DBM0 = -48.0
_DBM0_PEAK = 32124 / 10 ** (3.17 / 20)            # peak of a 0 dBm0 sine in 16-bit linear (G.711 mu-law)


def tone_floor(tones: int = 1) -> float:
    """Per-tone peak amplitude of ``tones`` equal tones that together sit at SIGNAL_FLOOR_DBM0."""
    return _DBM0_PEAK * 10 ** ((SIGNAL_FLOOR_DBM0 - 10 * math.log10(tones)) / 20)


TONE_FLOOR_1 = tone_floor(1)
TONE_FLOOR_2 = tone_floor(2)
LOCATE1_STEP_S = 0.6                  # slide per empty search: overlaps the +-0.5 s window by more than _trim can cut
ANS_TRN_LEN = 8044
TX_AFTER_TRN_END = 0.15              # fallback: we begin our S this long after its TRN ends
TX_AFTER_R1 = 0.137                  # we begin our S this long after the answerer's R1 starts
SECOND_TRN_AFTER_RESUME = 0.123      # answerer's second TRN starts this long after it resumes
SECOND_RESUME_SILENCE = 1.0
TRN_SETTLE = 500                     # symbols before the equaliser is trusted to spot a TRN ending
TRN_FLOOR_SPAN = 400                 # trailing window the training-error floor is measured over
TRN_CONFIRM = 200                    # symbols an error jump must persist (taps held) to be the end of TRN, not a
                                     # dropout: a lost packet over our SIP trunk (2026-11-24) "ended" TRN at 547 symbols
# Of the level this training has at the moment: below it nothing arrives, and the equaliser learns nothing (lost audio is
# played as silence). The same tenth as the equaliser's own floor for a near-silent window.
LOST_AUDIO = Equalizer.NORM_FLOOR
TRN_RECOVER_SPAN = 32                # recent symbols whose error, back near the floor, marks the jump a glitch
R3_WORD_BUDGET = 2.5                 # seconds of rate-word-only reading before giving the leg up
# Loss of receive sync in data mode (V.32 bis section 7: either modem may start a retrain). Decisions are unreliable
# once the error's rms per dimension reaches half the decision distance, i.e. mse >= 0.5 (d_min/2)^2. Live calls
# that worked sat at 0.025-0.20 of that; 1772 on 2026-11-23 sat at 0.65-0.75 for 18 s after a jump in the received
# signal and never recovered. The rise must also be several times this call's own settled level, so a line that was
# always marginal is not retrained over and over.
SYNC_LOSS_NORMALISED_MSE = 0.5
# What the error in data may be of it at a higher rate for us to go back up to that one. Measured, 2026-12-31: V.32bis
# with V.42, 69 calls with one or both ends hit at 15 to 26 dB. At .5 twelve calls carried more, at .7 sixteen, and
# none less at either.
ROOM_TO_GO_UP = 0.7
SYNC_LOSS_OVER_FLOOR = 3.0
# How far the error in data lies above the error the training ended with, until the call has measured it, and how far
# above its usual level a loss of sync is something that happened to the line rather than the line itself. Simulated
# calls 2026-12-31, 13 to 30 dB: data 1.05 to 2.7 times the training; a rate the noise was too much for was lost at 1.1
# to 1.8 times its usual level, one a burst of noise took away at 2.6 to 30 times.
DATA_OVER_TRAINING = 2.0


@lru_cache(maxsize=32)
def _decision_gate(points: tuple) -> float:
    return (min(abs(a - b) for i, a in enumerate(points) for b in points[i + 1:]) / 2) ** 2


def rate_points(rate: int):
    """The data-mode constellation at ``rate`` (4800 uncoded, 7200 and up trellis coded)."""
    if rate == 4800:
        return POINTS
    return ZTAB4 if rate == 7200 else list(V32_TCM[rate].values())


@lru_cache(maxsize=4)
def _low_pass_table(fs: float, half: int, phases: int):
    """Baseband's filter at every phase between two samples."""
    fc = 1500.0
    table = []
    for p in range(phases):
        frac = p / phases
        w = []
        for j in range(-half + 1, half + 1):
            d = j - frac
            x = 2 * fc * d / fs
            h = 2 * fc / fs if abs(x) < 1e-12 else (2 * fc / fs) * math.sin(math.pi * x) / (math.pi * x)
            ham = 0.54 + 0.46 * math.cos(math.pi * d / half)
            w.append(h * ham)
        s = sum(w)
        table.append(tuple(2.0 * v / s for v in w))  # DC gain 2: mixing halves the amplitude
    return tuple(table)


def prewarm_v32_tables(fs: int = 8000) -> None:
    """The tables a V.32 modem builds on first use, before there is a call."""
    from v32_caller import V32CallerTx
    Baseband(fs)
    V32CallerTx(sample_rate=fs, rolloff=0.3, span=12)
    for tap in (GPA, GPC):
        for count in (300, 7000):                   # to find a TRN, and to train on it
            expected_trn(count, tap)


class Baseband:
    """Real samples at ``fs`` -> complex baseband at 2 samples per symbol (4800 Hz), streaming.

    ``positions[m]`` is the absolute input-sample position (float) of output m."""

    def __init__(self, fs: float, half: int = 12, phases: int = 64):
        self.fs, self.half, self.nph = fs, half, phases
        self.step = fs / (2.0 * BAUD)
        self.table = _low_pass_table(fs, half, phases)
        self.rot = 1 + 0j
        self.w = cmath.exp(-2j * math.pi * CARRIER / fs)
        self.buf: list[complex] = []
        self.base = 0                    # absolute index of buf[0]
        self.n = 0                       # samples fed
        self.pos = float(half)
        self.out: list[complex] = []
        self._batch_fir = os.environ.get('V32_ECHO_SAFE') == '1'
        if self._batch_fir:
            import numpy as np
            self._np = np
            self._table_array = np.asarray(self.table)

    def feed(self, samples) -> list[complex]:
        rot, w, buf = self.rot, self.w, self.buf
        for v in samples:
            buf.append(v * rot)
            rot *= w
        self.rot = rot / abs(rot)
        self.n += len(samples)
        outs: list[tuple[float, complex]] = []
        half, nph, base = self.half, self.nph, self.base
        if self._batch_fir:
            positions, origins, phases = [], [], []
            # Preserve repeated-addition sample positions and phase quantisation.
            while self.pos + half < self.n:
                i0 = int(self.pos)
                positions.append(self.pos)
                origins.append(i0-half+1-base)
                phases.append(int((self.pos-i0)*nph))
                self.pos += self.step
            if positions:
                np = self._np
                first, last = origins[0], origins[-1]+2*half
                segment = np.asarray(buf[first:last],dtype=np.complex128)
                starts = np.asarray(origins)-first
                coefficients = self._table_array[phases]
                acc = np.zeros(len(positions),dtype=np.complex128)
                # Same multiply/add order as the scalar FIR, across output rows.
                for j in range(2*half):
                    acc += coefficients[:,j]*segment[starts+j]
                outs = list(zip(positions,acc.tolist()))
            drop = int(self.pos)-half-8-base
            if drop > 2048:
                del buf[:drop]
                self.base += drop
            return outs
        while self.pos + half < self.n:
            i0 = int(self.pos)
            tbl = self.table[int((self.pos - i0) * nph)]
            seg = buf[i0 - half + 1 - base: i0 + half + 1 - base]
            acc = 0j
            for a, b in zip(tbl, seg):
                acc += a * b
            outs.append((self.pos, acc))
            self.pos += self.step
        drop = int(self.pos) - half - 8 - base
        if drop > 2048:
            del buf[:drop]
            self.base += drop
        return outs

    def shift(self, delta: float) -> None:
        """Move the sampling instants by ``delta`` input samples (symbol-clock correction)."""
        self.pos += delta


def baseband(fs: float):
    """A Baseband, compiled where that is installed."""
    python, native = Baseband(fs), v32_native.module()
    return python if native is None else native.Fir(python.table, python.w, python.step)


class EchoCanceller:
    """Complex NLMS canceller on the baseband: removes ``taps`` taps of our own transmit signal
    starting ``delay`` T/2-samples back, using absolute sample indices so the alignment does not
    depend on how the audio is chopped into blocks. The transmit history is always recorded so a
    delay found later can be trained on what has already gone out."""

    def __init__(self, taps: int = 48, history: int = 12000):
        self.L = taps
        self.c = [0j] * taps
        self.delay = 0
        self.enabled = False
        self.tx: list[complex] = []
        self._tx_peak = 0.0                # peak power of our transmit samples so far (our level is fixed in a call)
        self.base = 0                      # absolute index of tx[0]
        self.keep = history
        self.p_in = 0.0
        self.p_out = 0.0
        self._reset_meters()
        self._ref = None
        self._peak_ref = 0.0
        self._cen = 0.0
        self._native_frozen = os.environ.get('V32_ECHO_SAFE') == '1'
        self._weights = None
        self._raw: deque = deque(maxlen=self.FOLLOW_LONGEST)  # what arrived before cancelling, for follow()
        self._follow_pending = {}                             # window -> the lag its last check pointed at
        self._again = []                                      # (when, samples to use) to place a moved echo again
        self.jumps: list[int] = []
        if self._native_frozen:
            import numpy as np
            self._np = np
            self._ring_capacity = 2*history
            self._ring = np.zeros(self._ring_capacity+taps-1,dtype=np.complex128)

    def _reset_meters(self) -> None:
        # Echo-only meters. p_in/p_out include the far end's signal, so they cannot show what the canceller removes.
        # Correlation with our own transmit sample at the strongest tap can: E[u x*] before and E[e x*] after.
        self.x_pow = 0.0
        self.ux = 0j
        self.ex = 0j
        self.y_pow = 0.0
        self._pk = 0
        self._pk_age = 0

    def _meter(self, u: complex, e: complex, y: complex, xp: complex) -> None:
        a, b = 0.999, 0.001
        xc = xp.conjugate()
        self.x_pow = a * self.x_pow + b * (xp.real * xp.real + xp.imag * xp.imag)
        self.ux = a * self.ux + b * (u * xc)
        self.ex = a * self.ex + b * (e * xc)
        self.y_pow = a * self.y_pow + b * (y.real * y.real + y.imag * y.imag)
        self._pk_age += 1
        if self._pk_age >= 256:                 # follow the strongest tap without an argmax per sample
            self._pk_age = 0
            peak = max(range(self.L), key=lambda i: abs(self.c[i]))
            if abs(self.c[peak]) > 0:            # untrained taps say nothing; keep the centred tap
                self._pk = peak

    def meters(self) -> dict:
        """Echo-only figures at the strongest tap: how strongly what we receive correlates with what we sent, before
        and after cancelling, and the echo return loss enhancement those imply. None until something was metered."""
        import math
        if self.x_pow <= 0 or self.p_in <= 0 or self.p_out <= 0:
            return dict(input_echo_correlation=None, residual_echo_correlation=None, erle_db=None,
                        echo_estimate_power=None)
        before = abs(self.ux) / math.sqrt(self.p_in * self.x_pow)
        after = abs(self.ex) / math.sqrt(self.p_out * self.x_pow)
        erle = 10 * math.log10(max(abs(self.ux) ** 2, 1e-30) / max(abs(self.ex) ** 2, 1e-30))
        return dict(input_echo_correlation=round(before, 4), residual_echo_correlation=round(after, 4),
                    erle_db=round(erle, 1), echo_estimate_power=self.y_pow)

    def configure(self, delay: int) -> None:
        self.delay = max(0, delay)
        self.c = [0j] * self.L
        self._ref = None
        self._cen = 0.0
        self._peak_ref = 0.0
        self.enabled = True
        self._weights = None
        self._raw.clear()
        self._follow_pending = {}
        self._again = []
        self._reset_meters()
        self._pk = self.L // 2          # the taps are centred on the detected echo; training then finds the peak

    def fit(self, rx, m: int) -> float:
        """Set the taps to what explains best the received samples ``rx``, the first of which has the index ``m``.
        Each at its own level, as in find_echo_delay: the far end's signal over some of them disturbs little, and lost
        audio nothing. The adaptive steps below learned from both.

        Returns how much of the power they take off in the 20 ms where they take off most."""
        import numpy as np
        L, first = self.L, m - self.delay - self.L + 1 - self.base
        skip = max(0, -first)
        rx = np.asarray(rx[skip: len(self.tx) - first - L + 1])
        self._raw.extend(rx.tolist())
        level = _heard_level(rx)
        # the receive filter reaches 12 input samples into a gap
        level[np.convolve(level == 0, np.ones(17), "same") > 0] = 0
        use = np.flatnonzero(level)
        if len(use) < 4 * L:
            return 0.0
        sent = np.asarray(self.tx[first + skip: first + skip + len(rx) + L - 1])
        x = np.lib.stride_tricks.sliding_window_view(sent, L)[use, ::-1] / level[use, None]     # newest first
        a = x.conj().T @ x
        a[np.diag_indices(L)] += 1e-3 * np.trace(a).real / L
        heard = rx[use] / level[use]
        c = np.linalg.solve(a, x.conj().T @ heard)
        self.c = c.tolist()
        self._weights = None
        self._pk = max(range(L), key=lambda i: abs(self.c[i]))
        whole = len(use) // 96 * 96
        before, after = (np.sum(np.abs(v[:whole].reshape(-1, 96)) ** 2, axis=1) for v in (heard, heard - x @ c))
        return float(1 - np.min(after / before))

    def recenter(self) -> None:
        """Follow whole-sample drift of the echo path (e.g. a far-end clock offset): the centroid of
        the significant taps is smoothed over time and, when it has moved two samples from where
        it settled, the bulk delay and the taps shift by one sample (two samples of hysteresis so
        noise in the taps cannot cause slips)."""
        e = [abs(c) ** 2 for c in self.c]
        peak = max(e)
        if peak <= 0:
            return
        keep = [(i, v) for i, v in enumerate(e) if v >= 0.1 * peak]
        if len(keep) > 12 or peak < 0.5 * self._peak_ref:        # taps are mostly noise: do not trust
            return
        tot = sum(v for _, v in keep)
        cen = sum(i * v for i, v in keep) / tot
        if self._ref is None:
            self._ref = cen
            self._cen = cen
            self._peak_ref = peak
            return
        self._cen += 0.1 * (cen - self._cen)
        if self._cen - self._ref >= 2.0:
            self.delay += 1
            self.c = self.c[1:] + [0j]
            self._weights = None
            self._cen -= 1.0
        elif self._cen - self._ref <= -2.0 and self.delay > 0:
            self.delay -= 1
            self.c = [0j] + self.c[:-1]
            self._weights = None
            self._cen += 1.0

    FOLLOW_WINDOW = 1200          # T/2 samples (0.25 s) of received signal each follow() check correlates
    FOLLOW_LONGEST = 4800         # and, while the receiver is in trouble, up to a second: an echo 20 dB down is as
                                  # strong as the noise of a quarter second's correlation, but not as a second's

    def follow(self, m: int, span: int, trouble: bool = False) -> int:
        """_follow() over the last quarter second and, when data is being received worse than before (``trouble``),
        over half a second and a second as well, and at least a quarter second either side: ``span`` is from the gaps
        on our own path, and the delay can change further on. (Stellar Darkness, 2026-12-31: no gap over 40 ms, so 80 ms
        was searched, and the echo had moved by 85 ms: it was never found, and retrain followed retrain.) A move is
        placed with what little had arrived since; it is placed again when there is half a second of it, and a second."""
        if self._again and m >= self._again[0][0]:
            self._place(m, 0, self._again.pop(0)[1])
        if trouble:
            span = max(span, self.FOLLOW_WINDOW)
        for window in (self.FOLLOW_WINDOW, 2 * self.FOLLOW_WINDOW, self.FOLLOW_LONGEST)[:3 if trouble else 1]:
            shift = self._follow(m, span, window)
            if shift:
                return shift
        return 0

    def _place(self, m: int, shift: int, window: int) -> None:
        """The echo has moved by about ``shift`` T/2 samples: fit its exact delay, and give the taps' trained shape
        that delay and the turn of the carrier that comes with it.

        Our signal comes back on our own carrier, so a delay that is not a whole number of its cycles (a packet or
        two are, at 1800 Hz) turns the echo as well: 11.25 ms is a quarter turn, and cancelling without it doubles
        the echo. Delay and turn are one unknown, looked for together within a sample either way."""
        import numpy as np
        L, r = self.L, np.asarray(self._raw)[-window:]
        a = m - len(r) + 1 - self.delay - L + 1 - self.base
        if a < 0 or a + len(r) + L - 1 > len(self.tx):
            return
        x, c, n = np.asarray(self.tx[a:a + len(r) + L - 1]), np.asarray(self.c), np.arange(L)
        heard = np.array([np.vdot(x[L - 1 - k:L - 1 - k + len(r)], r) for k in n])      # of each tap's input
        best = None
        for part in np.arange(-50, 51) / 50:
            taps = (np.sinc(n[:, None] - part - n) @ c) * cmath.exp(-2j * math.pi * CARRIER * (shift + part) / (2 * BAUD))
            found = np.vdot(taps, heard).real / max(float(np.linalg.norm(taps)), 1e-30)
            if best is None or found > best[0]:
                best = found, taps
        self.c = [complex(v) for v in best[1]]
        self._weights = None

    def _follow(self, m: int, span: int, window: int) -> int:
        """Follow a jump of the echo's bulk delay. A packet path moves it in whole packets when a jitter buffer
        grows or shrinks or a gap is concealed (a lab host via the lab PBX, 2026-12-02: our far echo moved 40 ms, twice,
        a few seconds into each V.32 retrain, out of the 10 ms the taps cover, and the answerer's second TRN arrived
        under an echo 13 dB below it: error floor 0.40 against 0.03-0.08 with it cancelled). recenter() follows
        drift a sample at a time; this moves the taps, trained shape and all, to where the echo now is.
        Correlates the last ``window`` received samples ``m`` back with what we sent ``span`` samples either
        side of the strongest tap; moves when a lag outside the taps correlates 2.5 times better than the tap's
        own lag and four times the median, on two checks running (replaying the lab host recordings, six times the
        median missed a jump under the answerer's TRN and three times moved on noise). Returns the shift made (0:
        none)."""
        import numpy as np
        W = window
        if not self.enabled or len(self._raw) < W:
            return 0
        c0 = self.delay + self._pk                               # the echo's lag at the strongest tap
        # As far as our transmit history goes: a wide search must not fail where a narrow one works.
        lo, hi = max(0, c0 - span, m - self.base + 1 - len(self.tx)), min(c0 + span, m - W + 1 - self.base)
        if not lo <= c0 <= hi:
            return 0
        a, b = m - W + 1 - hi - self.base, m - lo - self.base + 1   # tx list indices covering every candidate lag
        seg = np.asarray(self.tx[a:b])
        r = np.asarray(self._raw)[-W:]
        size = 1 << (len(seg) - 1).bit_length()                  # no wrapping round in the places that are kept
        found = lambda of, by: np.fft.ifft(np.fft.fft(of, size) * np.conj(np.fft.fft(by, size)))[:len(of) - len(by) + 1]
        scores = np.abs(found(seg, r))                           # scores[n]: lag hi - n
        # Lost audio says nothing about the echo: a lag is judged by what was heard, and there must be as much of that as
        # arrives between two checks. 50 ms of the caller's signal after a gap of 200 ms looked like an echo that had
        # moved by 38 ms, and it took 4 s to come back (simulated, 2026-12-26).
        heard = np.abs(r) >= DIGITAL_SILENCE
        if 2 * np.count_nonzero(heard) < W:
            return 0
        energy = found(np.abs(seg) ** 2, heard.astype(float)).real
        # A lag at which we were silent takes no part: what was heard is no echo from there.
        sent = energy > 0.01 * np.max(energy)
        if len(scores) != hi - lo + 1 or not np.any(sent):
            return 0
        scores = np.where(sent, scores / np.sqrt(np.where(sent, energy, 1.0)), 0.0)
        # Where what we send repeats, several lags are as good: the nearest of them, at its own peak.
        good = np.flatnonzero(scores >= 0.9 * np.max(scores))
        n = int(good[np.argmin(abs(good - (hi - c0)))])
        near = max(0, n - 2)
        n = near + int(np.argmax(scores[near:n + 3]))
        lag = hi - n
        here = float(scores[hi - c0])
        med = float(np.median(scores[sent])) + 1e-12
        outside = not (self.delay <= lag < self.delay + self.L)
        if not (outside and scores[n] >= 2.5 * here and scores[n] >= 4 * med):
            self._follow_pending.pop(W, None)
            return 0
        if abs(self._follow_pending.get(W, -1000) - lag) > 2:
            self._follow_pending[W] = lag
            return 0
        shift = lag - c0
        if self.delay + shift < 0:
            return 0
        self._follow_pending = {}
        self.delay += shift
        self._weights = None
        self._place(m, shift, W)
        self._again = [(m + n, n) for n in (2 * self.FOLLOW_WINDOW, self.FOLLOW_LONGEST)]
        self.jumps.append(shift)
        return shift

    REGULARISE = 0.01               # our own transmit power, relative, below which a tap window carries nothing to learn

    def push_tx(self, s: complex) -> None:
        if self._native_frozen:
            position = (self.base+len(self.tx)) % self._ring_capacity
            self._ring[position] = s
            if position < self.L-1:
                self._ring[self._ring_capacity+position] = s
        self.tx.append(s)
        p = s.real * s.real + s.imag * s.imag
        if p > self._tx_peak:
            self._tx_peak = p
        if len(self.tx) > 2 * self.keep:
            del self.tx[:self.keep]
            self.base += self.keep

    def process(self, u: complex, m: int, mu: float) -> complex:
        """Clean rx baseband sample ``m`` (absolute output index); adapt with step ``mu`` if > 0."""
        if not self.enabled:
            return u
        self._raw.append(u)
        j0 = m - self.delay - self.L + 1 - self.base          # tx index of the oldest tap input
        tx, L = self.tx, self.L
        if j0 < 0 or j0 + L > len(tx):
            return u
        if self._native_frozen and mu == 0:
            if self._weights is None:
                self._weights = self._np.asarray(self.c[::-1],dtype=self._np.complex128)
            position = (j0+self.base) % self._ring_capacity
            y = complex(self._weights @ self._ring[position:position+L])
            e = u-y
            self.p_in = .999*self.p_in+.001*(u.real*u.real+u.imag*u.imag)
            self.p_out = .999*self.p_out+.001*(e.real*e.real+e.imag*e.imag)
            self._meter(u, e, y, complex(self._ring[position+L-1-self._pk]))
            return e
        x = tx[j0:j0 + L][::-1]                                # newest first: x[i] = tx[m-delay-i]
        y = 0j
        # NLMS normalised by the taps' input energy alone runs away when our own signal there is near silence while
        # the far end's is not: a tiny input divides a full-size error (paired V.32 answerer, 2026-12-14: silent
        # between its two trainings while the caller trained, taps grew past 500 and its second training then
        # received our own estimate at 2000 times the caller's level). Regularise by our own transmit level, 20 dB
        # down: at full transmit the step changes by 1 %, in near silence adaptation all but stops.
        energy = 1e-6 + self.REGULARISE * L * self._tx_peak
        for ci, xi in zip(self.c, x):
            y += ci * xi
            energy += xi.real * xi.real + xi.imag * xi.imag
        e = u - y
        self.p_in = 0.999 * self.p_in + 0.001 * (u.real ** 2 + u.imag ** 2)
        self.p_out = 0.999 * self.p_out + 0.001 * (e.real ** 2 + e.imag ** 2)
        self._meter(u, e, y, x[self._pk])
        if mu > 0:
            self._weights = None
            g = mu * e / energy
            self.c = [ci + g * xi.conjugate() for ci, xi in zip(self.c, x)]
        return e


# Received baseband below this is no signal at all: less than a quarter of the smallest step of G.711. Lost audio, which
# is played as zeros, and an idle digital line.
DIGITAL_SILENCE = 1.0
ECHO_SEARCH = 1400                    # T/2 samples of what we sent, and came back, that an echo search wants
# The far end is silent while we train, so our echo is alone on the line at some time, and the canceller takes off most
# of what arrives: half of it if the line's noise is as loud. Where the far end's answer was the first thing heard after
# 1.8 s of digital silence, a likeness of the two signals passed for an echo at 876 ms (6.02 times chance; caller's TRN
# of 1280T, 1.2 s round trip, 2026-12-26). The canceller took off 29 % at best, and spoilt two trainings.
ECHO_ALONE = 0.5


def _heard_level(rx):
    """The level of ``rx`` around each sample (over 20 ms), 0 where there is digital silence."""
    import numpy as np
    level = np.sqrt(np.convolve(np.abs(rx) ** 2, np.ones(96) / 96, "same"))
    return np.where((level >= DIGITAL_SILENCE) & (np.abs(rx) > 0), level, 0)


def find_echo_delay(tx, rx, max_lag: int, threshold: float = 6.0):
    """Look for our signal ``tx`` in what we received from the same moment on: (lag in samples, how many times it stands
    above what two signals that have nothing to do with each other would score), or None.

    All that was sent is compared with all that arrived, each stretch at its own level. So audio lost meanwhile counts
    for nothing, and the far end, which begins when it has heard us, for no more than the quiet echo before it. With
    the first 1400 samples alone the echo of a lost stretch was missed, or our TRN found in a later part of itself.
    Each lag is judged by how much was heard for it, and must also stand out from the median: a tone scores high at
    all of them. In 69,000 simulated searches without an echo, most of them with lost audio, two were false."""
    import numpy as np
    n = min(len(tx), len(rx))
    if n < max_lag + 400:
        return None
    tx, rx = np.asarray(tx[:n]), np.asarray(rx[:n])
    level = _heard_level(rx)
    heard = level > 0
    size = min(part << max(0, math.ceil(math.log2((n + max_lag) / part))) for part in (4, 5, 6, 9))     # quick to transform

    def compare(a, b, there, back):
        return back(there(a, size) * there(b, size).conj(), size)[:max_lag]
    power = np.abs(tx) ** 2
    scores = np.abs(compare(np.where(heard, rx / np.where(heard, level, 1), 0), tx, np.fft.fft, np.fft.ifft))
    energy = compare(heard.astype(float), power, np.fft.rfft, np.fft.irfft)      # of what we sent, where its echo was heard
    enough = energy >= 400 * max(float(np.mean(power)), 1e-12) * (1 - 1e-13)      # 400 are: the transforms round by 2e-14
    if not enough.any():
        return None
    scores = np.where(enough, scores / np.sqrt(math.log(2) * np.where(enough, energy, 1)), 0)    # Rayleigh's median: 1
    best = int(np.argmax(scores))
    if scores[best] < threshold or scores[best] < 4 * np.median(scores[enough]):
        return None
    return best, float(scores[best])


class GoodStates:
    """The data receiver as it was while it worked, to go back to once a moved echo has been found again.

    Until then the decisions are wrong, and equalizer and carrier follow them: a -12 dB echo that moved by 10 ms was
    found after 0.4 s, and the call still retrained 1.5 s later (paired modems at 14400, 2026-12-25). v34_rollback is
    the same for V.34."""
    EVERY = 240                     # symbols (0.1 s) between states: more than twice what the error is averaged over
    KEEP = 40                       # about four seconds of them
    ENOUGH = 8                      # states that make a level

    def __init__(self):
        self.points = None                      # the constellation these states belong to
        self.rows = deque(maxlen=self.KEEP)     # (error, taps, their normaliser, symbol, slip, carrier phase and rate)
        self.bad = 0                            # looks in a row at which reception was worse than its level
        self.next = 0

    def limit(self) -> float:
        """The highest error the line gives while nothing is wrong: the middle of the levels kept and their spread."""
        level = sorted(r[0] for r in self.rows)
        middle = level[len(level) // 2]
        spread = sorted(abs(v - middle) for v in level)[len(level) // 2]
        return middle + max(6 * 1.4826 * spread, middle)

    def troubled(self, mse: float) -> bool:
        return len(self.rows) >= self.ENOUGH and mse > self.limit()

    def symbol(self, modem) -> None:
        if modem._dd_points is not self.points:                 # a new rate, or data after a training: a new level
            self.points = modem._dd_points
            self.rows.clear()
            self.bad = 0
            self.next = modem._sym_count + 2 * self.EVERY       # the average is still forming
        if modem._sym_count < self.next:
            return
        self.next = modem._sym_count + self.EVERY
        if self.troubled(modem._mse):
            self.bad += 1
            if self.bad >= self.KEEP:                           # not a disturbance: the line is like this now
                self.rows.clear()
                self.bad = 0
            return
        self.bad = 0
        eq = modem.eq
        self.rows.append((modem._mse, list(eq.w), eq._norm_avg, modem._k, modem._cofs, modem._ph_acc, modem._freq))

    def restore(self, modem) -> bool:
        """Not the latest state, whose average may hold the first wrong decisions, but the one before; its carrier
        carried on at the rate it had."""
        if len(self.rows) < self.ENOUGH or not (self.bad or self.troubled(modem._mse)):
            return False
        self.rows.pop()
        _, w, norm, k, cofs, phase, _ = self.rows[-1]
        rates = sorted(r[6] for r in self.rows)
        freq = rates[len(rates) // 2]
        modem.eq.w, modem.eq._norm_avg = list(w), norm
        modem._cofs, modem._freq = cofs, freq
        modem._ph_acc = phase + freq * (modem._k - k)
        return True


class V32Modem(V42Layer):
    """V.32 caller. ``my_rates`` limits what is offered (R2); ``debug`` keeps ``events``."""

    ACTIVE_FRAC = 0.3             # of the answerer's training power: far end is transmitting
    SILENT_FRAC = 0.04            # below this: silent (echo residue counts as silence)

    def __init__(self, fs: int = 8000, my_rates=(14400, 12000, 9600, 7200, 4800), amplitude: float | None = None,
                 echo: bool = True, debug: bool = False, tx_rolloff: float = 0.3, use_v8=None,
                 s_length: int = None, trn_length: int = None, capture: bool = True):
        from threading import Event, RLock
        from v32_retrain import RequestTone
        self._line_lock = RLock()
        self._sender_waits, self._sender_in = False, Event()          # see _sender_first
        self._heard_left = 0.0, 0.0     # power of the last 4 ms or so, before and after our echo is taken off
        self._request_tone = RequestTone("call", fs)
        self._retraining = False
        self._rrp = None
        self._speed_looks = None            # for the far end's request for another speed, see _speed_watch
        self._late = deque()                # bits of the last symbols at 4800, until they can be no request: no decoder holds them
        self._speed_trouble = None          # why an exchange it asked for came to nothing
        self._rate_changes_enabled = False
        self._rate_change_history = []
        self._retrain_attempts = 0
        from v34_retrain_budget import RetrainBudget
        self._retrain_budget = RetrainBudget()
        self._retrain_untrusted_samples = 0
        # A single contiguous concealed-media gap is a concrete indication of
        # an unsatisfactory receive signal.  Keep the policy configurable so
        # deployments can disable it (0) or tune it to their media path.
        self._auto_loss_retrain_ms = max(0, int(os.environ.get("V32_AUTO_LOSS_RETRAIN_MS", "160")))
        self._retrain_history = deque(maxlen=8)
        self._retrain_counts = dict(local_started=0, peer_started=0, automatic_started=0,
                                    completed=0, failed=0)
        self._retrain_rx_hold = []
        self._before_tone = None            # of those, what came before the tone
        self._event_offset = 0.0
        # loss-of-sync watch (see SYNC_LOSS_NORMALISED_MSE); all of it restarts with the line on a retrain
        self._sync_points = None
        self._sync_dmin2 = None
        self._sync_floor = None
        self._sync_data_samples = 0
        self._sync_bad = 0
        self._train_converge_symbols = None
        self.fs = fs
        self.blk = fs // 50
        self.my_rates = tuple(r for r in my_rates if r in IMPLEMENTED_RATES)
        self.my_rate_word = RATE_WORD_BASE
        for r in self.my_rates:
            self.my_rate_word |= RATE_BITS[r]
        if os.environ.get("V32_AMP"):
            amplitude = float(os.environ["V32_AMP"])
        self._tone_amp = math.sqrt(2.0) * NOMINAL_TX_RMS
        if os.environ.get("V32_RATES"):
            my_rates = tuple(int(r) for r in os.environ["V32_RATES"].split(","))
            self.my_rates = tuple(r for r in my_rates if r in IMPLEMENTED_RATES)
            self.my_rate_word = RATE_WORD_BASE
            for r in self.my_rates:
                self.my_rate_word |= RATE_BITS[r]
        self._tx_after_r1 = float(os.environ.get("V32_AFTER_R1", TX_AFTER_R1))
        s_length = s_length or int(os.environ.get("V32_SLEN", "752"))
        trn_length = trn_length or int(os.environ.get("V32_TRNLEN", "7424"))   # S + S-bar + TRN = 8192 symbols
        self._tx_train_symbols = s_length + 16 + trn_length
        self.tx = V32CallerTx(my_rates=self.my_rates, sample_rate=fs, amplitude=amplitude,
                              rolloff=tx_rolloff, span=12, s_length=s_length, trn_length=trn_length)
        self._configured_rates = self.my_rates
        self._rate_cap = None                # lowered by a step-down; held until a later training measures more
        self._far_rates = 0                  # every rate the far end's words have named in this call
        self._more_for = 0                   # samples of data in which the error has left room for a higher rate
        self._more_tries = 0                 # trainings asked for to get there, since one last held
        self._more_since = None              # the last of them: the call's seconds then, and how many it had waited for
        self._we_limit = False               # the last training gave the highest rate this side would take
        self._data_over_training = None      # the error in data over the training's, where a rate was lost in data
        self._retrain_kwargs = dict(fs=fs, echo=echo, debug=debug,
            amplitude=amplitude, tx_rolloff=tx_rolloff, s_length=s_length)
        self._native = v32_native.module() is not None
        self.bb = baseband(fs)
        self.bbtx = baseband(fs)
        self.ec = EchoCanceller()
        self.use_echo = echo
        self._echo_safe = os.environ.get('V32_ECHO_SAFE') == '1'
        self._echo_detected_delay = None
        self.debug = debug
        # The far end's symbol clock, fitted from its TRN (v32_trn_clock): V.32 allows each end +-0.01 %, and without
        # the fit +-100 ppm failed in data mode (line-simulator sweep 2026-11-26: sync lost, retrain loops). It acts
        # only on a fit of 20..500 ppm with every block correlating; V32_TRN_CLOCK=0 turns it off.
        self._trn_clock = None
        if os.environ.get('V32_TRN_CLOCK', '1') != '0':
            from v32_trn_clock import TrainingClock
            self._trn_clock = TrainingClock()
        self.events: list[tuple[float, str]] = []
        cap = os.environ.get("V32_CAPTURE") if capture else None          # prefix: writes <prefix>.rx.raw / .tx.raw (int16 LE)
        self._cap_rx = open(cap + ".rx.raw", "wb") if cap else None
        self._cap_tx = open(cap + ".tx.raw", "wb") if cap else None
        self._no_track = bool(os.environ.get("V32_NOTRACK"))
        self._no_pll = bool(os.environ.get("V32_NOPLL"))
        self._pll_kp = float(os.environ.get("V32_PLLKP", "0.002"))
        self._pll_ki = float(os.environ.get("V32_PLLKI", "0"))
        # Carrier loop on the known TRN symbols (see _train_known). Wide sweep of V.56bis 1a-16a, 2026-12-01: at
        # 0.02 / 1e-4 its phase noise cost 12000 bps on 1a, 2b and 5a; at 0.005 and below 7a was not always pulled in.
        self._trn_pll_kp = float(os.environ.get("V32_TRN_PLLKP", "0.01"))
        self._trn_pll_ki = float(os.environ.get("V32_TRN_PLLKI", "0.00003"))
        self._leak = float(os.environ.get("V32_LEAK", "0.0001"))
        self._mu_tr = float(os.environ.get("V32_MUTR", "0.05"))
        self._mu_dd = float(os.environ.get("V32_MUDD", "0.06"))
        self._track_every = int(os.environ.get("V32_TRACKN", "128"))
        self._track_gain = float(os.environ.get("V32_TRACKG", "-0.01"))
        self._ff_sign = float(os.environ.get("V32_FFSIGN", "1"))
        self._track_dead = float(os.environ.get("V32_TRACKD", "0.0"))
        self.state = "listen"
        self.connected = False
        self.bit_rate = 0
        # V.8 (call menu / joint menu) in parallel with the V.32 tone detector: modern answerers open
        # with ANSam and wait for our CM; older ones send ANS then AC and never need it
        self._v8 = None
        self._v8_status = ""
        if use_v8 is None:
            use_v8 = fs == 8000 and bool(os.environ.get("V32_V8", "1") != "0")
        if use_v8:
            try:
                from v8 import V8_MOD_V32, V8Negotiator, available
                if available():
                    self._v8 = V8Negotiator(True, modulations=V8_MOD_V32)
            except Exception as exc:        # noqa: BLE001 - V.8 is optional
                self._v8 = None
                self.events.append((0.0, f"V.8 unavailable: {exc}"))
        self.failed_reason = ""
        self._t = 0
        self._txn = 0
        self._blockbuf: list[int] = []
        self._c600 = [cmath.exp(-2j * math.pi * 600 * i / fs) for i in range(self.blk)]
        self._c1800 = [cmath.exp(-2j * math.pi * 1800 * i / fs) for i in range(self.blk)]
        self._c3000 = [cmath.exp(-2j * math.pi * 3000 * i / fs) for i in range(self.blk)]
        # Opt-in: V.32 5.4.1 has the caller send AA once it has heard the answer tone for at least 1 s,
        # before AC. A Banksia MyModem 144 does (Gough Lui's stereo V.32bis capture: AA 0.16 s before AC);
        # waiting to hear AC first missed a Patton's 0.8 s AC window over a 1.1 s round trip.
        # "during" (slmodemd's way): AA once the tone has lasted 1 s, without V.8 -- for answerers with V.8 off
        # (a Patton dial-in line, whose automode then skips its V.22bis/V.21 probing). "1": AA when the tone ends,
        # unless the answerer is sending JM (a V.8 answerer such as dialup.world: we then finish V.8 instead).
        mode = os.environ.get("EL_MODEM_V32_AA_AFTER_ANS", "")
        self._aa_after_ans = mode in ("1", "during")
        self._aa_during_ans = mode == "during"
        self._c2100 = [cmath.exp(-2j * math.pi * 2100 * i / fs) for i in range(self.blk)]
        self._c1650 = [cmath.exp(-2j * math.pi * 1650 * i / fs) for i in range(self.blk)]
        self._c1850 = [cmath.exp(-2j * math.pi * 1850 * i / fs) for i in range(self.blk)]
        self._ans_blocks = 0
        self._ans_gone = 0
        self._ac_gone = 0               # blocks without pure AC/CA while we send AA/CC
        self._far_tone = 0.0            # the power of the far end's AA/CC or AC/CA when last heard in this call
        self._maybe_s_blocks = 0        # blocks in a row that hold nothing but such tones and ours, but may be S
        self._own_echo: list[complex] = []          # our own tones as they last came back
        # Opt-in: make the AA->CC 180 degree reversal a constant-amplitude phase ramp over a few ms rather than a
        # one-sample jump. On most rounds the Patton answered our CC with 90 ms of silence (V.32 5.4.2's
        # response to an amplitude drop) instead of its CA->AC reversal, then echo-canceller training and a restart;
        # the jump passes through an envelope null (min 0.00 behind a 200 Hz filter; a 10 ms ramp keeps 0.85).
        # Experiment only: a real modem's A->C transition also crosses zero through its pulse filter.
        self._cc_ramp = int(float(os.environ.get("EL_MODEM_V32_CC_RAMP_MS", "10")) * fs / 1000) \
            if os.environ.get("EL_MODEM_V32_CC_RAMP") == "1" else 0
        self._ramp_left = 0
        self._ac_run = 0
        self._ph_hist: list[tuple[int, float, float, int]] = []     # the far end's tone: see _reversed_at
        self._turn = 0.0                # how far its phase turns in a sample: its carrier is not exactly ours
        self._held_to = 0               # until when it certainly held before the last reversal: see _reversed_at
        self._silent_at = -10 ** 9      # the last received T/2 sample with nothing in it at all
        self._lost_rx = 0               # samples lost on the way to us and filled with silence, so far
        # A reversal that never comes, see _unanswered: since when we wait, when the tone last went and the gap it left
        # (first and last sample), when we stopped without having heard the second one, and how much longer the
        # answerer's count of the round trip may be than ours.
        self._asked_at, self._gone_at, self._gap, self._quiet_at, self._s_extra = None, 0, None, None, 0
        self._tone_phase = cmath.phase(A)
        self._tone_n = 0
        self._cc_tx_at = None
        self._cc_rx_at = None           # receive-clock time of the AC->CA reversal that started our CC
        self._rx_tap = GPA              # the far end's scrambler tap (GPA from an answerer, GPC from a caller)
        self._tx_start_sample = None
        self._tx_fallback = None
        self._phase = "r1"
        self._tx_started = False
        # rx symbol stream
        self.u: list[complex] = []
        self.upos: list[float] = []
        self.ubase = 0
        self.eq = Equalizer(32)
        self._reset_training_error()
        self._rev2_at = None
        self._locate1_shift = 0.0       # how far the answerer-TRN search window has slid past the prediction
        self._restart_gap = 0           # non-tone blocks seen since the back-reversal (answerer-restart watch)
        self._restart_ac = 0            # consecutive AC blocks after such a break
        self._answerer_restarts = 0
        self._rx_mode = "idle"          # idle | locate1 | train1 | wait_resume | locate2 | train2 | dd
        self._s0 = 0
        self._ph = 0
        self._centroid0 = None
        self._cofs = 0                  # equaliser window offset (T/2 samples) from timing slips
        self._cpts: list[tuple[int, float]] = []
        self._k = 0                     # next symbol index
        self._trained = 0
        self._ph_acc = 0.0
        self._freq = 0.0
        self._rx_power = 0.0
        self._good = GoodStates()
        self._fcorr_step = 0.0
        self._phi = 0.0
        self._fcorr_total = 0.0
        self._silent_blocks = 0
        self._resume_at = None
        self._tx_tm0 = None
        self._echo_search = None
        self._quiet_blocks = 0
        self._tx_out = 0
        self._ref_from_train = True
        self._ref_power = 8.0e6
        self._trained_floor = None      # the error the last training ended with; None: it taught nothing
        self._first_training = None     # equaliser, its slip and training error, as the answerer's first TRN left them
        self._echo_state = "idle"       # idle | collect | done
        self._centroid0 = None
        self._sym_count = 0
        self._tmse = 10.0
        self._mse = 0.0
        self._dbg: list[tuple[float, float]] = []
        # decode
        self._bits: deque[int] = deque(maxlen=512)
        self._nbits = 0
        self._desc = Scrambler(GPA)
        self._prev_quad = 0
        self._r2_word = None
        self._r3 = None
        self._r3_deadline = None
        self._rate = 0
        self._e3_word = None
        self._r1 = None                     # the answerer's first rate word; None: not read, and we went on without it
        self._four_points = None             # the receiver while it reads rate words, see _not_a_rate_word
        self._e_repeated = False             # our E has been sent a second time in this training
        self._e_deadline = None              # receive sample by which the answerer's E should have arrived
        self._trellis = None
        self._dd_points = POINTS
        self._deframe = _AsyncDeframer()
        self._out = bytearray()
        self._v42_setup()
        self._connect_tx()
        self.tx.waits_for_e = True

    # -- the surface the DCE session expects from an engine ----------------------------
    is_v32 = True
    capture_detect_bits = False

    @property
    def distance_backend(self):
        """Actual data-detector backend; None until trellis data starts."""
        return self._trellis.backend if self._trellis is not None else None

    @property
    def echo_stats(self):
        return dict(requested=bool(self.use_echo), enabled=self.ec.enabled,
                    policy='training-only',
                    detection_backend='numpy',
                    frozen_backend='numpy' if self.ec._native_frozen else 'python',
                    detected_delay=self._echo_detected_delay,filter_delay=self.ec.delay,
                    delay_units='T/2 samples',taps=self.ec.L,
                    peak_tap=max(range(self.ec.L),key=lambda i:abs(self.ec.c[i])),
                    input_power=self.ec.p_in,output_power=self.ec.p_out,
                    power_scope='total received baseband, including remote signal',
                    **self.ec.meters())

    def is_settled(self) -> bool:
        return self.connected

    def feed_bits(self, bits) -> None:             # raw line bits (V.42 detection): not used
        pass

    @property
    def rx_signal_power_dbm0(self) -> float:
        return 10 * math.log10(self._rx_power / 8.0e6 + 1e-12) - 3.0 if self._rx_power > 0 else -99.0

    # -- helpers -----------------------------------------------------------------
    def _ev(self, msg: str) -> None:
        self.events.append((round(self._event_offset + self._t / self.fs, 3), msg))

    def feed_bytes(self, data: bytes) -> None:
        with self._line_lock:
            self.v42_feed_bytes(data)

    def pending_bits(self) -> int:
        return 10 * len(self.tx._tx_bytes) + self.v42_pending_bits()

    # hooks for V42Layer: the transmitter's async framing and our own descrambled-bit deframer
    def _plain_tx_bit(self) -> int:
        return self.tx._frame_bit()

    def _plain_tx_bits(self, count: int) -> list[int]:
        return self.tx._frame_bits(count)

    def _plain_feed_bytes(self, data: bytes) -> None:
        self.tx.feed_bytes(data)

    def _plain_feed_marks(self, n: int) -> None:
        self.tx.feed_marks(n)

    def _plain_rx_bits(self, bits) -> bytes:
        return self._deframe.push(list(bits))

    @property
    def training_restarts(self) -> int:
        """Full retrains and AC restarts started so far; the DCE restarts its connect deadline on each, as it does for
        V.90. Live circuit 2026-12-02: on the long-delay profiles each step down costs about 11 s, so a caller
        stepping 14400 -> 7200 was cut off by the 45 s deadline before its CONNECT (26 of 40 calls on 02/05/06)."""
        return int(getattr(self, '_retrain_attempts', 0)) + int(getattr(self, '_answerer_restarts', 0))

    @property
    def retrain_stats(self):
        return dict(active=self._retraining, attempts=self._retrain_attempts,
                    **self._retrain_counts,
                    limit=self._retrain_budget.limit, timeout_seconds=45,
                    budget=self._retrain_budget.report(), events=list(self._retrain_history))

    def request_retrain(self, cap=None):
        """Section-7 full retrain; optional cap limits this exchange, not the profile."""
        with self._line_lock:
            if not self.connected or self.state != 'data' or self._retraining or (self._rrp and self._rrp.active):
                return False
            return self._restart_line('local request', cap)

    def enable_rate_changes(self):
        """Explicit experimental LAPM controller; no DCE default enables it."""
        with self._line_lock:
            if self.state != 'data' or not self.connected or self.v42_mode != 'lapm':
                return False
            if self._rrp is None:
                self._rrp = RateSession(self)
            self._rate_changes_enabled = True
            return True

    def _speed_watch(self):
        """What looks for the far end's request for another speed (V.32bis section 8) in the data, or None. It may ask at
        any time, as our rate words say we can do that. Stellar Darkness 2026-12-31: after a retrain at 12000 it asked
        for 14400, all that followed read as damaged frames, and we went down a speed, four times over."""
        if self._retraining or not self.connected or self.state != 'data' or self._rrp:
            return None
        if self._speed_looks is None:
            self._speed_looks = v32_native.rate_watch(self._rx_tap == GPA)
        return self._speed_looks

    def _speed_asked(self) -> None:
        """The last symbols may be the beginning of such a request: a session reads on from there, and goes again when
        they were not, or when the new speed is in use."""
        if not self._holds_rx():
            self._release_rx_hold()                 # older than anything the session will hold
        self._rrp = RateSession(self, seen=self._speed_looks.take())

    def _watch_speed(self) -> None:
        """Start over when an exchange the far end asked for came to nothing: we don't know what it sends now."""
        if self._speed_trouble and self.state == 'data' and self.connected and not self._retraining:
            why, self._speed_trouble = self._speed_trouble, None
            self._rrp = None
            self._restart_line(why)

    def request_rate_change(self, rate):
        with self._line_lock:
            return bool(self._rrp and self._rrp.request(rate))

    def _swap_in_fresh_line(self, rates, **overrides) -> None:
        """Construct fresh line DSP in place, keeping the enclosing link, locks, files, application queues, the
        call's path measurements and the call ladder. No V.8/ANS, capture-file reopening or link restart.
        ``overrides`` are fields the caller sets on the fresh line (connected, retrain counters, ...)."""
        kwargs = dict(self._retrain_kwargs, my_rates=rates, use_v8=False,
                      trn_length=self.tx.trn_length, capture=False)
        fresh = type(self)(**kwargs)
        fresh.my_rates = rates  # A startup V32_RATES env override cannot enlarge the cap.
        fresh.my_rate_word = RATE_WORD_BASE
        for rate in rates:
            fresh.my_rate_word |= RATE_BITS[rate]
        fresh.tx.rate_word = fresh.my_rate_word
        if self._rrp is not None and self._rrp.active:
            self._rrp.events[-1].update(status='interrupted', reason='fresh line DSP')
            self._rrp.active = False
        keep = {k:v for k,v in self.__dict__.items() if k.startswith('_v42') or k.startswith('v42_')}
        keep.update({k:self.__dict__[k] for k in ('_line_lock','_sender_waits','_sender_in','_cap_rx','_cap_tx',
            'events','_out','_blockbuf','_configured_rates','_retrain_kwargs',
            '_retrain_history','_retrain_budget','_call_ladder','_retrain_untrusted_samples',
            '_retrain_counts', 'call_measurements', '_answerer_restarts', '_rate_cap', '_data_over_training', '_far_tone',
            '_far_rates', '_more_tries', '_more_since',
            '_rate_changes_enabled','_rate_change_history') if k in self.__dict__})
        keep['v42_mode'] = self.v42_mode
        keep['_event_offset'] = self._event_offset+self._t/self.fs
        keep.update(overrides)
        queued = deque(self.tx._tx_bytes)
        if self.tx._current_byte is not None:
            queued.appendleft(self.tx._current_byte)
        fresh.tx._tx_bytes = queued
        state = dict(fresh.__dict__)
        state.update(keep)
        self.__dict__ = state
        self._connect_tx()

    def _connect_tx(self) -> None:
        """Our transmitter takes its data from the V.42 layer."""
        self.tx.bit_source = self.v42_tx_bit
        self.tx.batch_bit_source = self.tx.bit_source, self.v42_tx_bits
        self.tx.asks_early = self._v42_asks

    def _v42_asks(self) -> bool:
        return self.v42_mode in ('detect', 'recovering')

    def _restart_line(self, reason, cap=None, connected=True, stepdown=None):
        """Full retrain on a fresh line. ``connected`` is the carrier state the fresh line keeps: True for a retrain
        from data (carrier and application link retained); a restart during initial training passes the line's
        own state so no carrier or CONNECT comes before a real E (review). ``stepdown``: a lower rate this
        receiver measured it needs (see _stepdown_rate); it caps every later training of the call, and a retrain
        that lowers the rate is admitted beyond the retrain budget because it makes progress. The peer's request
        is admitted on the same terms: it may be the peer stepping down on what its own receiver measured, which
        only the rate words that follow show (both modems count against the same number of lower rates)."""
        if stepdown is not None:
            self._rate_cap = stepdown
            if self._more_since is not None:
                at, waited = self._more_since
                if self._event_offset + self._t / self.fs - at > waited:
                    self._more_tries = 0                   # it has paid for itself
        elif reason == 'peer request' and self._rate_cap is not None and self._more_for >= self._sync_window_samples():
            self._rate_cap = self._rate_with_room() or self._rate_cap      # it trains again anyway: no need to ask for that
        for limit in (cap, self._rate_cap):
            if limit is not None:
                cap = limit if cap is None else min(cap, limit)
        rates = tuple(r for r in self._configured_rates if cap is None or r <= cap)
        if not rates:
            return False
        if reason in ('local request', 'peer request'):
            self._let_go_rx()
        from call_ladder import ladder_of
        lower = sum(1 for r in self._configured_rates if r < max(self._configured_rates))
        if ladder_of(self).admit_retrain(reason, t=self._t / self.fs,
                                         lowers_rate=stepdown is not None or reason == 'peer request',
                                         max_stepdowns=lower) is None:
            self._fail('V32 full-retrain budget exhausted')
            self.connected = False
            return False
        category = ('local_started' if reason == 'local request' else
                    'peer_started' if reason == 'peer request' else 'automatic_started')
        self._retrain_counts[category] += 1
        if self._rrp is not None and self._rrp.active:
            self._rrp.events[-1].update(status='interrupted',reason='full retrain: '+reason)
            self._rrp.active = False
        self._swap_in_fresh_line(rates, connected=bool(connected), bit_rate=self.bit_rate, _retraining=True,
                                 _retrain_attempts=self._retrain_attempts + 1)
        self._retrain_history.append(dict(reason=reason, start_seconds=self._event_offset,
                                         offered_rates=list(rates), previous_rate=self.bit_rate,
                                         attempt=self._retrain_attempts,
                                         budget_at_start=self._retrain_budget.report()))
        if self._rx_tap == GPA:
            self.state = 'aa'
        else:
            self.state = 'ac'
            self.tx.start_ac()
        self._ev('V32 full retrain: '+reason+' (carrier and application link retained)')
        return True

    def _holds_rx(self) -> bool:
        """Whether received bits wait until it is known that the far end doesn't ask to train again. Without V.42 nothing
        else keeps what is read of its tone from the terminal, so there a block that only ends in it waits for the next
        one. A tone that began later than 5 ms before the end is not in the bits yet: the decoder is further behind."""
        tone = self._request_tone
        return not self._retraining and bool(tone.run or tone.begins and self.v42_mode in ('off', 'failed'))

    def _release_rx_hold(self) -> None:
        if self._retrain_rx_hold:
            bits, self._retrain_rx_hold = self._retrain_rx_hold, []
            self._out += self.v42_rx_bits(bits)

    def _let_go_rx(self) -> None:
        """A training begins: what has come before it goes to the terminal, not what may be the far end's request."""
        if self._holds_rx():
            bits = self._bits_before_tone() if self._before_tone is None else self._before_tone
            self._retrain_rx_hold, self._before_tone = [], []
            self._out += self.v42_rx_bits(bits)
            return
        if self._rrp:
            self._rrp.let_go()
        self._release_rx_hold()
        while self._late:
            self._out += self.v42_rx_bits(self._late.popleft())

    def _bits_before_tone(self) -> list:
        """Of the bits that wait, and of those the decoder still has, what came before the far end's request to train
        again. Without V.42 nobody sends that again, and 20 ms of it at 14400 are 28 characters."""
        session, trellis, bits = self._rrp, self._trellis, list(self._retrain_rx_hold)
        if session:
            if session.mode != 'data':
                return bits
            bits += [bit for _, group in session.hold for bit in group]
            symbols = [yr for _, yr in session.history]
        else:
            symbols = self._speed_looks.symbols() if self._speed_looks is not None else []
        start = tone_start(symbols, self._rx_tap == GPA, abs(POINTS[0]) ** 2)
        if start is None:
            return bits
        tone = len(symbols) - start
        if trellis is None:
            bits += [bit for group in self._late for bit in group]
            return bits[:max(0, len(bits) - 2 * tone)]
        # The decoder is TLEN - 1 symbols behind, and what it says of the last ones was guided by the tone.
        each, wrong = trellis.rate // 2400, tone - (TLEN - 1)
        cut = min(max(0, wrong + RateSession.LAST), len(bits) // each)
        again = cut - wrong
        if again <= 0 or start < RateSession.RUN_IN + again:
            return bits[:max(0, len(bits) - max(0, wrong + 4) * each)]
        groups = last_bits(trellis.rate, self._desc.tap, symbols[start - RateSession.RUN_IN - again:start], again)
        return bits[:len(bits) - cut * each] + [bit for group in groups for bit in group]

    def _retrain_block(self, block):
        if self.state == 'data' and not self._retraining:
            asked, tone = self._request_tone.feed(block), self._request_tone
            if tone.run == 2 and self.v42_mode in ('off', 'failed'):
                self._before_tone = self._bits_before_tone()        # while the beginning of the tone is at hand
            if asked:
                self._restart_line('peer request')
            elif not tone.run:
                self._before_tone = None
                self._release_rx_hold()
        if self._retraining and self._t >= 45*self.fs:
            self._fail('V32 full retrain timed out')
            self.connected = False

    def _decision_gate(self, points) -> float:
        """(d_min / 2)^2 of a constellation: the squared error beyond which a decision is probably wrong."""
        return _decision_gate(tuple(points))

    def _sync_window_samples(self) -> int:
        """How long a loss of sync must last before it is acted on: twice the time this call's equaliser took to
        settle in training (a decision-directed equaliser that can recover will have done so by then), plus the
        longest arrival gap the path has shown (a gap is ridden out, not retrained)."""
        symbols = self._train_converge_symbols or 2400      # nothing measured: one second of symbols
        window = 2 * symbols * self.fs // 2400
        meas = getattr(self, "call_measurements", None)
        gap = getattr(meas, "max_gap", 0.0) or 0.0
        return int(window + gap * self.fs)

    def _watch_sync(self, samples: int) -> None:
        """Start a retrain when the receiver has lost sync in data mode and is not recovering by itself."""
        if (not self.connected or self.state != 'data' or self._retraining or self._rx_mode != 'dd'
                or (self._rrp and self._rrp.active)):
            self._sync_bad = 0
            return
        points = self._dd_points
        if points is not self._sync_points:                 # a new rate: a new constellation
            self._sync_points = points
            self._sync_dmin2 = self._decision_gate(points)
            self._sync_floor, self._sync_data_samples, self._sync_bad = None, 0, 0
        window = self._sync_window_samples()
        self._sync_data_samples += samples
        if self._sync_data_samples <= window:               # the decision-directed average is still forming
            return
        level = self._mse / self._sync_dmin2
        carrier = self._rx_power >= .01 * self._ref_power and not self._quiet_blocks
        # The floor is learned only while the receiver is working; with no working stretch yet (the disturbance came
        # straight after training) the absolute test decides alone. The floor keeps a marginal line from being
        # retrained over and over at the same rate; while a lower rate is left the retrain steps down, so it makes
        # progress and the absolute test decides. V.56bis 12c at 9600 sat at 0.54-0.65 for 100 s after one early
        # dip had set the floor, and V.42 never established (line simulator, 2026-12-01).
        can_step = any(r < self.bit_rate for r in self._configured_rates)
        lost = (carrier and level >= SYNC_LOSS_NORMALISED_MSE
                and (self._sync_floor is None or can_step or level >= SYNC_LOSS_OVER_FLOOR * self._sync_floor))
        if lost:
            self._more_for = 0
            self._sync_bad += samples
            if self._sync_bad >= window:
                floor = "no working stretch yet" if self._sync_floor is None else f"this call settled at {self._sync_floor:.2f}"
                lower = self._stepdown_rate(level)
                self._note_lost_in_data(level)
                self._restart_line(f"receive sync lost: error {level:.2f} of the decision distance "
                                   f"({floor}) for {self._sync_bad / self.fs:.1f} s"
                                   + (f"; offering {lower} bps and below" if lower else ""), stepdown=lower)
        else:
            self._sync_bad = 0
            if carrier:
                self._watch_for_more(samples)
            if carrier and level < SYNC_LOSS_NORMALISED_MSE:
                self._sync_floor = level if self._sync_floor is None else min(self._sync_floor, level)

    def _rate_with_room(self):
        """The highest rate, above the present one, at which the error in the data as it is now would stay well under
        what loses sync (ROOM_TO_GO_UP). None: there is none."""
        rates = [r for r in self._configured_rates if r > self.bit_rate and (self._far_rates & RATE_BITS[r] or not self._far_rates)
                 and self._mse / self._decision_gate(rate_points(r)) < SYNC_LOSS_NORMALISED_MSE * ROOM_TO_GO_UP]
        return max(rates, default=None)

    def _watch_for_more(self, samples: int) -> None:
        """Go back up when the line has room again. A step-down caps the call, and what caused it may be over in a second:
        with both ends hit, or the two trainings of a call used, 14400 stayed at 9600 to the end (simulated, 2026-12-31).

        Only where our side is what limits the rate, and only with error correction: a training in the middle of data
        costs characters without it. It has to pay: the line must have had room for as long as the higher rate takes to
        make up for a training as long as the last one, twice as long after every try that did not last. And both of the
        call's trainings must be there, here and so most likely at the far end, for the way back down."""
        rate = self._rate_with_room()
        if rate is None:
            self._more_for = 0
            return
        self._more_for += samples
        took = [h['completed_seconds'] - h['start_seconds'] for h in self._retrain_history if 'completed_seconds' in h]
        if not (took and self._we_limit and self.v42_mode == 'lapm') or self._retrain_budget.used:
            return
        pays = took[-1] * rate / (rate - self.bit_rate)
        if self._rx_tap != GPA:
            pays += took[-1]                                # of two that could ask, the calling modem does first
        pays *= 2 ** self._more_tries
        if self._more_for < pays * self.fs:
            return
        self._more_tries += 1
        self._more_since = self._event_offset + self._t / self.fs, pays
        self._rate_cap = rate if rate < max(self._configured_rates) else None
        self._restart_line(f"error {self._mse / self._sync_dmin2:.2f} of the decision distance for "
                           f"{self._more_for / self.fs:.0f} s leaves room for {rate} bps")

    def _watch_frames(self) -> None:
        """Retrain a rate lower when every frame from the peer fails its FCS on an established link (V42Layer's
        v42_receive_lost), as the V.34 modems do. The decision error can stay under the loss-of-sync level while
        the bit errors still take every frame: V.56bis 12a at 9600 delivered 768 of 4000 bytes and then nothing
        for the rest of a 90 s call, with no retrain (line simulator, 2026-12-01)."""
        if (not self.connected or self.state != 'data' or self._retraining or (self._rrp and self._rrp.active)
                or self.v42_mode != 'lapm'):
            return
        lost = self.v42_receive_lost()
        if not lost:
            deaf = self._retrain_budget.used < self._retrain_budget.limit and self.v42_unheard()
            if deaf:                                            # no reason to end the call when none is left
                self._restart_line(deaf)
            return
        level = self._mse / self._sync_dmin2 if self._sync_dmin2 else 0.0
        lower = self._stepdown_rate(level)
        self._note_lost_in_data(level)
        self._restart_line(lost + (f"; offering {lower} bps and below" if lower else ""), stepdown=lower)

    def _note_lost_in_data(self, level: float) -> None:
        """Before a step-down: how far the error in data, now ``level`` of the decision distance, lies above the error
        this rate's training ended with. That tells a later training what its own error means in data (see
        _rates_training_restores). When the level is far above what it was while the rate worked, something happened
        to the line, and the level from before counts. Frames can all fail from noise before the sync is lost, and then
        the rate is as good as lost; at less than half that level a rate holds, and the cause is another."""
        if not self._sync_dmin2 or not self._trained_floor:
            return
        trained = self._trained_floor / self._sync_dmin2
        usual = (self._sync_floor if self._sync_floor is not None
                 else (self._data_over_training or DATA_OVER_TRAINING) * trained)
        if level >= DATA_OVER_TRAINING * usual:
            level = usual
        elif level >= SYNC_LOSS_NORMALISED_MSE / 2:
            level = max(level, SYNC_LOSS_NORMALISED_MSE)
        ratio = level / trained
        self._data_over_training = max(ratio, self._data_over_training or 0.0)

    def _rates_training_restores(self):
        """The rates at which the last training's error, as much worse in data as this call has shown it to be, leaves
        sync: those worth going back up to after a step-down. The training alone can't say so: it runs on four points,
        and after noise took 14400 away in data it still read 14400 as possible, call after call (2026-12-31)."""
        if self._trained_floor is None:
            return ()
        error = self._trained_floor * (self._data_over_training or DATA_OVER_TRAINING)
        return tuple(r for r in self._configured_rates
                     if error / self._decision_gate(rate_points(r)) < SYNC_LOSS_NORMALISED_MSE)

    def _stepdown_rate(self, level: float):
        """The rate to retrain at after losing sync at this one with error ``level`` (of its decision distance):
        the highest lower rate at which that error would stay under the loss-of-sync level, else the lowest; None
        when there is no lower rate. The line sets the error, so it scales with each constellation's (d_min/2)^2:
        an ideal line measured 0.067 at 14400, 0.034 at 12000, 0.016 at 9600, 0.008 at 7200, 0.002 at 4800. Taken
        while decisions are failing the error is understated, so a predicted pass is only a candidate (a later
        loss of sync steps again) and a predicted failure is certain: those rates are skipped."""
        lower = sorted((r for r in self._configured_rates if r < self.bit_rate), reverse=True)
        if not lower:
            return None
        if not self._sync_dmin2:
            return lower[0]             # nothing measured at this rate yet (frames failing before the sync watch ran)
        noise = level * self._sync_dmin2
        for rate in lower:
            if noise / self._decision_gate(rate_points(rate)) < SYNC_LOSS_NORMALISED_MSE:
                return rate
        return lower[-1]

    def _rates_training_allows(self, rates):
        """``rates`` less those the last training shows cannot hold sync. The error on the known training symbols is
        a floor under the data-mode error at any rate (decisions and tracking only add to it), so a rate at which that
        floor alone reaches the loss-of-sync level is certain to fail. Line simulator 2026-12-02, both modems, ideal
        and V.56bis 1a, 9a, 11a: data-mode error 1.1-5.7x the training floor. Without this each such rate cost a full
        retrain (11-17 s on a long line): 9a and 11a took three to reach 7200, and two live calls ran past the 45 s
        connect deadline. The lowest rate is always kept; with nothing measured every rate is."""
        rates = tuple(rates)
        floor = getattr(self, "_trained_floor", None)
        if floor is None or not rates:
            return rates
        allowed = tuple(r for r in rates if floor / self._decision_gate(rate_points(r)) < SYNC_LOSS_NORMALISED_MSE)
        return allowed or (min(rates),)

    def _offer_trained_rates(self) -> None:
        """R2 offers only the rates our training on the answerer's first TRN leaves (see _rates_training_allows). One cut
        short by lost audio does not tell what the line can carry; the second one will."""
        if self._trn_lost:
            return
        allowed = self._rates_training_allows(self.my_rates)
        if allowed and allowed != tuple(self.my_rates):
            word = RATE_WORD_BASE
            for rate in allowed:
                word |= RATE_BITS[rate]
            self.tx.rate_word = word
            self._ev(f"R2 offers {max(allowed)} bps and below: training error {self._trained_floor:.3f} rules out more")

    def _retrain_completed(self):
        if self._retraining and self.state == 'data':
            self._retraining = False
            self.set_v42_rate(self.bit_rate)
            self._retrain_history[-1].update(completed_seconds=self._event_offset+self._t/self.fs,
                                             negotiated_rate=self.bit_rate)
            self._retrain_counts['completed'] += 1
            self._ev('V32 full retrain complete at '+str(self.bit_rate))
            if self._rate_changes_enabled:
                self._rrp = RateSession(self)

    V42_RX_LAG_MARGIN_S = 1.0                                # as V34Modem: receive path behind real time, plus slack

    def _round_trip_samples(self):
        """Our AA->CC transition to the answerer's back-reversal, in received samples, or None.

        Both ends on the receive clock: the transmit counter can run ahead of it (in --line-mode v32 the
        sender pulls samples before the first RTP packet arrives; 0.5 s on a live call made NT 670 ms
        instead of ~1.2 s, our S too short, and the answerer never trained, 2026-11-21). The interval
        still includes our transmit latency, since the reversal comes back only after CC has gone out."""
        start = self._cc_rx_at if self._cc_rx_at is not None else self._cc_tx_at
        if start is None or self._rev2_at is None:
            return None
        return max(0, self._rev2_at - self.blk // 2 - start)

    def measured_round_trip(self):
        """(seconds, source, resolution) from the AA->CC / back-reversal exchange (V.32 5.4.2), or None."""
        rtd = self._round_trip_samples()
        return (rtd / self.fs, "v32 rtd", 50 / BAUD) if rtd else None

    @property
    def v42_rtt_hint_seconds(self):
        rtd = self._round_trip_samples()
        return rtd / self.fs if rtd else None

    @property
    def v42_detect_extra_seconds(self) -> float:
        """The ADP comes back one round trip after our ODP (a Patton dial-in pool over the relay: 1.1 s, so the
        plain 0.75 s T400 expired first and the call fell to raw mode under LAPM flags, 2026-11-21).

        V42_DETECT_EXTRA_S overrides it (0 restores the plain 0.75 s T400)."""
        override = os.environ.get("V42_DETECT_EXTRA_S")
        if override is not None:
            return max(0.0, float(override))
        rtd = self._round_trip_samples()
        if rtd is None:
            return 0.0
        return rtd / self.fs + self.V42_RX_LAG_MARGIN_S

    def _set_s_length(self) -> None:
        """V.32bis 6.1: after R1 the caller sends S for NT, the round-trip estimate from its AA->CC
        transition to the second reversal, and then S for 256 more symbols. A fixed length only works when
        the path's round trip is short, so measure it (unless V32_SLEN pins the length)."""
        rtd = self._round_trip_samples()                         # the reversal fell inside its block
        if os.environ.get("V32_SLEN") or rtd is None:
            return
        nt, extra = rtd / self.fs * BAUD, self._s_extra / self.fs * BAUD
        self.tx.s_length = int(min(max(nt + 256 + 16, 256 + 64), LONGEST_S) + extra)
        self._tx_train_symbols = self.tx.s_length + 16 + self.tx.trn_length
        self._ev(f"round-trip estimate NT = {nt:.0f} symbols ({nt / BAUD * 1000:.0f} ms) -> S of {self.tx.s_length} symbols")

    def _fail(self, why: str) -> None:
        from call_ladder import ladder_of
        ladder_of(self).clear_down(why, t=self._t / self.fs)
        self.state = "failed"
        self._rx_mode = "idle"
        self.failed_reason = why
        self.connected = False
        if self._rrp is not None and self._rrp.active:
            self._rrp.events[-1].update(status='failed',reason=why)
            self._rrp.active = False
        if self._retraining:
            self._retrain_history[-1]['failure'] = why
            self._retrain_counts['failed'] += 1
            self._retraining = False
        self._ev("FAILED: " + why)

    # -- transmit ------------------------------------------------------------------
    def _sender_first(self) -> None:
        """In long work on what was received, between two symbols: let our sender have the line, if it waits for it.

        A training is found when a thousand symbols of it have come, and learning them took 45-83 ms in one go. Our
        packets left that much late, the network made up for it with more delay, and our echo came back 100 ms, or 5,
        from where the canceller had it: 14400 decoded garbage (Stellar Darkness, 2026-12-27)."""
        if self._sender_waits:
            self._line_lock.release()
            try:
                self._sender_in.wait(self.blk / self.fs)        # no longer than it has to send: the thread may be gone
            finally:
                self._line_lock.acquire()

    def tx_samples(self, count: int) -> list[int]:
        self._sender_in.clear()
        self._sender_waits = True
        with self._line_lock:
            self._sender_waits = False
            self._sender_in.set()
            if self.state == 'failed':
                return self._finish_tx([0] * count, count)
            try:
                return self._tx_samples(count)
            except TimeoutError as exc:
                exchange = self._rrp.tx if self._rrp is not None else None
                if not (self._rrp and self._rrp.active and exchange is not None
                        and exchange.state == 'failed'):
                    raise
                self._fail('V32 rate-change transmit timeout: ' + str(exc))
                return self._finish_tx([0] * count, count)

    def _tx_samples(self, count: int) -> list[int]:
        if self._v8 is not None and self.state == "listen":
            out = self._v8.tx(count)
            self._txn += 0
        elif self.state in ("aa", "cc"):
            if self.state == "cc" and self._cc_tx_at is None:
                self._cc_tx_at = self._txn                       # our AA->CC transition
            if self._ramp_left:
                # the last _ramp_left samples of the reversal still to come: phase lags the new value by
                # pi * left / ramp, so the change is spread evenly at constant amplitude
                out = []
                for i in range(count):
                    lag = math.pi * self._ramp_left / self._cc_ramp if self._ramp_left else 0.0
                    self._ramp_left = max(0, self._ramp_left - 1)
                    out.append(round(self._tone_amp * math.cos(2 * math.pi * CARRIER * (self._tone_n + i) / self.fs
                                                     + self._tone_phase - lag)))
            else:
                out = [round(self._tone_amp * math.cos(2 * math.pi * CARRIER * (self._tone_n + i) / self.fs + self._tone_phase))
                       for i in range(count)]
            self._tone_n += count
        elif self._tx_start_sample is not None and not self._tx_started \
                and self._txn + count > self._tx_start_sample:
            self._tx_started = True
            self._tx_tm0 = self._txn
            self._set_s_length()
            self.tx.start_training()
            self.state = "tx"
            self._ev("tx: starting our training (S, S-bar, TRN, R2)")
            lead = max(0, self._tx_start_sample - self._txn)
            out = [0] * lead + self.tx.tx_samples(count - lead)
        elif self._tx_started:
            out = self.tx.tx_samples(count)
        else:
            out = [0] * count
        return self._finish_tx(out, count)

    def _finish_tx(self, out: list[int], count: int) -> list[int]:
        self._txn += count
        if self._cap_tx:
            self._cap_tx.write(struct.pack(f"<{len(out)}h", *out))
        if self.use_echo:
            for _, v in self.bbtx.feed(out):
                self.ec.push_tx(v)
                self._tx_out += 1
                if self._echo_search is not None:
                    self._echo_search["tx"].append(v)
        return out

    def note_concealed_rx(self, n):
        n = max(0, int(n))
        self._lost_rx += n
        self.note_transport_discontinuity_rx(n)
        threshold = self._auto_loss_retrain_ms * self.fs // 1000
        if (threshold and n >= threshold and self.connected and self.state == 'data'
                and self.v42_mode == 'lapm' and not self._retraining
                and not (self._rrp and self._rrp.active)):
            duration_ms = 1000 * n / self.fs
            with self._line_lock:
                self._restart_line(f'concealed media gap {duration_ms:.0f} ms')

    def note_transport_discontinuity_rx(self, n=0):
        """Invalidate delivery proof on concealed, duplicate, late or reset RTP."""
        with self._line_lock:
            self._retrain_untrusted_samples = max(self._retrain_untrusted_samples, int(n)+2*self.blk)
            self._observe_retrain_budget(0, 0, untrusted=True)

    def _observe_retrain_budget(self, samples, delivered, *, untrusted=False):
        link = self._v42
        bad = (getattr(link, 'stats', None) or {}).get('hdlc_bad')
        healthy = (self.connected and self.state == 'data' and not self._retraining
                   and not (self._rrp and self._rrp.active)
                   and not untrusted and not self._retrain_untrusted_samples
                   and not self._request_tone.run and not self._quiet_blocks
                   and self._rx_power >= .01*self._ref_power
                   and self.v42_mode == 'lapm' and getattr(link, 'state', None) == 'lapm'
                   and bad is not None)
        if self._retrain_budget.observe(core=self.eq, samples=samples, fs=self.fs,
                healthy=healthy, delivered=delivered, bad_frames=bad):
            self._ev('V32 retrain budget renewed after sustained LAPM delivery')
        self._retrain_untrusted_samples = max(0, self._retrain_untrusted_samples-samples)

    # -- receive -------------------------------------------------------------------
    def feed_pcm(self, pcm: bytes) -> bytes:
        with self._line_lock:
            return self._feed_pcm(pcm)

    def _feed_pcm(self, pcm: bytes) -> bytes:
        count = len(pcm) // 2
        if self._cap_rx:
            self._cap_rx.write(pcm[:2 * count])
            self._cap_rx.flush()
            self._cap_tx.flush()
        self._blockbuf += struct.unpack(f"<{count}h", pcm[:2 * count])
        while len(self._blockbuf) >= self.blk:
            block, self._blockbuf = self._blockbuf[:self.blk], self._blockbuf[self.blk:]
            before = len(self._out)
            self._retrain_block(block)
            self._rx_block(block)
            self._watch_speed()
            self._watch_sync(len(block))
            self._retrain_completed()
            self._out += self.v42_read()
            self._watch_frames()
            self._observe_retrain_budget(len(block), len(self._out)-before)
        self._out += self.v42_read()
        out, self._out = bytes(self._out), bytearray()
        return out

    def _rx_block(self, x) -> None:
        self._t += len(x)
        if self._v8 is not None:
            self._v8_rx(x)
        waiting = False                 # not in the block in which we go quiet: our own tone is still in it
        if self.state in ("listen", "aa", "cc"):
            self._handshake_tones(x)
        else:
            waiting = (self.state == "train1" and self._rx_mode == "locate1") or self._awaiting_second_leg()
        self._feed_baseband(x)
        if waiting:
            self._watch_answerer_restart(x)
        self._step()

    def _v8_rx(self, x) -> None:
        v8 = self._v8
        v8.rx(x)
        name = v8.status_name
        if name != self._v8_status:
            self._v8_status = name
            self._ev(f"V.8: {name}")
            if v8.status == 2:                                  # negotiated
                from v8 import V8_MOD_V32
                mods = v8.result["modulations"] if v8.result else 0
                self._ev(f"V.8 joint menu: modulations 0x{mods:X}, call function {v8.result['call_function']}")
                if not mods & V8_MOD_V32:
                    self._fail("answerer's V.8 menu does not offer V.32/V.32bis")
            elif v8.status in (3, 4):
                self._v8_stop()

    def _v8_stop(self) -> None:
        if self._v8 is not None:
            self._v8.close()
            self._v8 = None

    def _ac_gone_samples(self, block: int) -> float:
        """How long AC/CA must be absent before the attempt counts as over: longer than the worst arrival gap this
        call's path has shown (a dropout is not the answerer moving on), by AC_GONE_BLOCKS detector blocks."""
        state = getattr(self, "call_measurements", None)
        if state is None or state.packets < 2:
            return AC_GONE_S * self.fs
        return state.max_gap * self.fs + AC_GONE_BLOCKS * block

    def _restart_break_blocks(self, block: int) -> int:
        """Blocks without AC that make a break: more than the worst arrival gap the path has shown, so a dropout
        inside the AC the answerer holds is not taken for the start of a new attempt."""
        state = getattr(self, "call_measurements", None)
        if state is None or state.packets < 2:
            return RESTART_BREAK_BLOCKS
        return math.ceil(state.max_gap * self.fs / block - 1e-6) + 1         # tolerance: float noise on whole blocks

    def _held_ac_end(self):
        """Receive time after which AC cannot be the AC the answerer holds until it hears our tone stop (V.32 5.4.2):
        our second reversal, when we went silent, plus the round trip it takes our silence to reach it and its AC to
        stop reaching us, plus its 64T turnaround. None where nothing measured the round trip.

        The automode chain enters our own measurement in the call's state; in a forced V.32 mode nobody does, and it
        is taken from here, by the same rule. There, a second of AC after a break was a restart until 2026-12-26: over
        a round trip of 1 s the AC it holds lasts that long, and the echo of our own last tone makes a break in it."""
        state = getattr(self, "call_measurements", None)
        rtt = state.rtt_upper() if state is not None else None
        own = self.measured_round_trip()
        if rtt is None and own:
            rtt = own[0] + 2 * (state.timing_uncertainty(own[2]) if state is not None else own[2])
        if rtt is None or self._rev2_at is None:
            return None
        return (self._quiet_at or self._rev2_at) + (rtt + 64 / BAUD) * self.fs

    def _awaiting_second_leg(self) -> bool:
        """Our training is on the line and the answerer's second transmission (S, TRN, R3) has not yet delivered R3.
        A Patton dial-in line restarted with AC here instead (2026-11-22, 1774 over a 1.35 s round trip): 4.7 s of
        AC read as its S, then searched for a TRN and a rate word that never came."""
        return (self.state == "tx" and self._r3 is None
                and (self._rx_mode in ("wait_resume", "locate2", "reread")
                     or (self._rx_mode == "dd" and self._phase == "r3")))

    def _watch_answerer_restart(self, x) -> None:
        """A Patton dial-in pool, after a silence and 3.6 s of echo-canceller training, sent AC for 5 s
        instead of S/TRN while we waited silently for its TRN (2026-11-21): answer it with AA again."""
        held_end, under_echo = self._held_ac_end(), False
        if self.ec.enabled:                 # our training is on the line, and its echo can be as loud as the AC
            tone = self._clean_tone(-1200, 1200)
        else:
            a6, a18, a30 = (sum(v * c for v, c in zip(x, ref)) / len(x) for ref in (self._c600, self._c1800, self._c3000))
            power = sum(v * v for v in x) / len(x)
            ac = 2 * (abs(a6) ** 2 + abs(a30) ** 2) if min(abs(a6), abs(a30)) * 2 > TONE_FLOOR_2 else 0
            tone = 0 < ac and ac >= .85 * power
            # The echo of our own last tone over the AC it holds is no break, nor a new AC. After a round trip that echo
            # is over, and AC with our frequency in it is the S that begins its training.
            under_echo = (0 < ac and not tone and ac >= .85 * (power - 2 * abs(a18) ** 2)
                          and (held_end is None or self._t <= held_end))
        if not tone and not under_echo:
            self._restart_gap += 1
            self._restart_ac = 0
            return
        if self._restart_gap < self._restart_break_blocks(len(x)):    # still the AC it holds until it hears us stop
            self._restart_gap = 0                                     # one break, not single lost packets added up
            # A whole round trip after that must have ended, and what an answerer that counted its own through a gap
            # waits longer (_s_extra), it is waiting for our AA, and we for its training: both did for 9 s (Stellar
            # Darkness, 2026-12-27).
            if (under_echo or held_end is None
                    or self._t <= 2 * held_end - (self._quiet_at or self._rev2_at) + self._s_extra):
                return
        if under_echo:
            self._restart_ac = 0
            return
        self._restart_ac += 1
        if held_end is None:
            if self._restart_ac * len(x) < ANSWERER_RESTART_AC_S * self.fs:
                return
        elif self._t <= held_end or self._restart_ac < RESTART_CONFIRM_BLOCKS:
            return
        if self._answerer_restarts >= ANSWERER_RESTARTS_MAX:
            return self._fail("answerer keeps restarting with AC")
        self._answerer_restarts += 1
        self._ev("answerer restarted with AC instead of training (V.32 Figure 5b): sending AA again")
        if self._tx_started:
            # our S/TRN/R2 already went out: the start-up begins again from AA on fresh line DSP
            self._swap_in_fresh_line(self.my_rates, connected=self.connected, bit_rate=self.bit_rate,
                                     _retraining=getattr(self, '_retraining', False),
                                     _retrain_attempts=getattr(self, '_retrain_attempts', 0))
            self.state = "aa"
            return
        self._new_attempt()
        self._rx_mode = "idle"
        self._locate1_shift = 0.0
        self._restart_gap = self._restart_ac = 0
        self._tone_n = 0

    def _clean_tone(self, *tones) -> bool:
        """Do the last 20 ms, with our own echo taken off, hold these tones (Hz from the carrier) and little else?"""
        import numpy as np
        heard = np.asarray(self.u[-2 * BAUD // 50:])
        power = float(np.mean(np.abs(heard) ** 2)) if len(heard) else 0.0
        levels = [abs(np.mean(heard * np.exp(-2j * np.pi * f / (2 * BAUD) * np.arange(len(heard))))) for f in tones] \
            if power else [0.0]
        return min(levels) > tone_floor(len(tones)) and sum(v * v for v in levels) >= .85 * power

    def _answer_tone_ended(self, x) -> bool:
        """True on the third block without 2100 Hz after at least 1 s of it (a phase reversal can blank
        one or two blocks, so shorter misses neither end the tone nor reset the count). In "during" mode, True
        as soon as the tone has lasted 1 s. A JM after the tone turns the option off for the call."""
        a21 = sum(v * c for v, c in zip(x, self._c2100)) / len(x)
        power = sum(v * v for v in x) / len(x)
        ans = power > 0 and abs(a21) * 2 > TONE_FLOOR_1 and 2 * abs(a21) ** 2 / power >= 0.6
        if ans:
            self._ans_blocks += 1
            self._ans_gone = 0
            return self._aa_during_ans and self._ans_blocks * len(x) >= self.fs
        if power > 0 and self._ans_blocks * len(x) >= self.fs:
            a16 = sum(v * c for v, c in zip(x, self._c1650)) / len(x)
            a18 = sum(v * c for v, c in zip(x, self._c1850)) / len(x)
            if 2 * (abs(a16) ** 2 + abs(a18) ** 2) / power >= 0.4:
                self._aa_after_ans = False                       # JM: a V.8 answerer, let V.8 finish
                self._ev("JM after the answer tone: completing V.8 instead of sending AA")
                return False
        self._ans_gone += 1
        if self._ans_gone < 3:
            return False
        if self._ans_blocks * len(x) < self.fs:
            self._ans_blocks = 0                  # under 1 s of tone: not an answer tone
            return False
        return True

    def _longest_far_s(self) -> float:
        """Seconds the S of the far end's training can last: an answerer's is 256T (V.32 5.4)."""
        return 256 / BAUD

    def _is_far_tone(self, x, tone: float, *own, turned: bool = False) -> bool:
        """Is this block the far end's AA/CC or AC/CA, whose power in it is ``tone``, and nothing else but our ``own``
        tones, which come back while we send them? The S that begins the far end's training has the tones of both ends,
        half its power in each: without ours it looks like the far end's, and a Patton that went on to its training
        without us was taken for a reversal. What tells them apart:
        - our echo was there before and stays as it is. S changes what is heard at our frequencies, by about as much
          as it brings at its own (0.7 of it from that Patton);
        - where the echo itself changes (it begins, or our own reversal comes back) the far end's level does not, and
          S has half of it;
        - S ends. A tone that outlasts it is one, whatever has changed. Until then it is in doubt (_maybe_s_blocks).
        ``turned``: we have reversed our tones, and the far end's reversal may come together with that echo.
        Blocks are 20 ms, so the V.32 tones (600, 1800 and 3000 Hz) do not leak into each other."""
        power = sum(v * v for v in x) / len(x)
        heard = [sum(v * c for v, c in zip(x, ours)) / len(x) for ours in own]
        echo = 2 * sum(abs(h) ** 2 for h in heard)
        changed = min(2 * sum(abs(h - sign * b) ** 2 for h, b in zip_longest(heard, self._own_echo, fillvalue=0))
                      for sign in ((1, -1) if turned else (1,)))
        alone = 0 < tone and tone >= .85 * (power - echo)
        present = alone and (tone >= .85 * power or changed <= .4 * tone or tone >= .8 * self._far_tone > 0)
        self._maybe_s_blocks = self._maybe_s_blocks + 1 if alone and not present else 0
        present = present or (self._maybe_s_blocks - 1) * len(x) > self._longest_far_s() * self.fs
        if present:
            self._far_tone = tone
        if present or echo >= .85 * power:              # nothing else is heard that could be taken for our echo
            self._own_echo = heard
        return present

    def _tone_goes_on(self, gap: int, lost: int) -> bool:
        """Is what we hear after a ``gap`` still the same tone, so that its phase tells of a reversal in between?
        ``lost`` samples of the gap were ours to hear. An answerer can stop its tone and begin a fresh one, whose
        phase is any: a fresh AC then "reversed" against an old CA and faked the round trip."""
        return gap - lost <= 4 * self.blk

    def _reversed_at(self, ph: float, tone: float) -> int | None:
        """When the far end's tone, heard now with the phase ``ph``, reversed (in received samples); None if it did not.
        That was before now where the first blocks after it were in doubt. ``_ph_hist`` has the blocks before this one:
        when, phase, the tone's power where it was in doubt (infinite where it was not), and ``_lost_rx`` then.

        A reversal shows against one of the three blocks before it: inside a block it leaves that one weak or split, so
        a jump from block to block can be missed. The steady turn of a carrier a few Hz off (V.32 allows 7) is taken
        off first: in two blocks it hid a reversal, and in six it looked like one.
        Blocks in doubt count if the tone outlasted S, or if they were as loud as it is now: S has half its power."""
        def turned(by):
            return abs((by + math.pi) % (2 * math.pi) - math.pi)
        outlasted, recent, at = self._maybe_s_blocks > 0, [], None
        known = [block for block in self._ph_hist if block[2] == math.inf]
        for block in (*self._ph_hist, (self._t, ph, math.inf, self._lost_rx)):
            when, phase, power, lost = block
            if not outlasted and power < .8 * tone:
                continue
            if recent and when - recent[-1][0] > 4 * self.blk:
                # What was in doubt before a gap stays so, and so does a reversal among it.
                goes_on = self._tone_goes_on(when - recent[-1][0], lost - recent[-1][3])
                recent, at, self._turn = known if goes_on else [], None, self._turn if goes_on else 0.0
            steps = [(b[1] - a[1] + math.pi) % (2 * math.pi) - math.pi for a, b in zip(recent, recent[1:])
                     if b[0] - a[0] == self.blk]
            if steps:
                self._turn = sum(steps) / len(steps) / self.blk
            if any(turned(phase - h - self._turn * (when - t)) > 2.2 for t, h, *_ in recent[-3:]):
                self._held_to = recent[-1][0]
                recent, at = [], when
            recent = recent[-7:] + [(when, phase, math.inf, lost)]
        self._ph_hist = recent
        return at

    def _handshake_tones(self, x) -> None:
        a6 = sum(v * c for v, c in zip(x, self._c600)) / len(x)
        a30 = sum(v * c for v, c in zip(x, self._c3000)) / len(x)
        # our own AA or CC left out while we send it: the answerer's tones are judged by what is not ours
        own = (self._c1800,) if self.state != "listen" else ()
        heard = abs(a6) * 2 > TONE_FLOOR_2 and abs(a30) * 2 > TONE_FLOOR_2
        tone = 2 * (abs(a6) ** 2 + abs(a30) ** 2) if heard else 0
        present = self._is_far_tone(x, tone, *own)
        in_doubt = self._maybe_s_blocks > 0 and not present
        ph = cmath.phase(a6)
        if self.state == "listen":
            if self._aa_after_ans and self._answer_tone_ended(x):
                self.state = "aa"
                self._tone_n = 0
                self._v8_stop()
                self._ev("answer tone heard for 1 s -> sending AA (V.32 5.4.1)" if self._aa_during_ans
                         else "answer tone ended after at least 1 s -> sending AA (V.32 5.4.1)")
                return
            self._ac_run = self._ac_run + 1 if present else 0
            if self._ac_run >= 3:
                self.state = "aa"
                self._tone_n = 0
                self._v8_stop()
                self._ev("heard AC -> sending AA")
                return
        else:
            # AC/CA judged by purity here: the answerer's other automode signals let stray blocks through the
            # amplitude test and keep a stale phase history alive (2026-11-21: a 4.8 s "round trip").
            if present:
                if self._asked_at is None:
                    self._asked_at = self._t
                elif self._ac_gone >= 2:
                    self._gap = (self._gone_at, self._t)
            elif not in_doubt and not self._ac_gone:
                self._gone_at = self._t - len(x)
            if not in_doubt:
                self._ac_gone = 0 if present else self._ac_gone + 1
            if (not in_doubt and self._ac_gone * len(x) >= self._ac_gone_samples(len(x))
                    and (self._ph_hist or self.state == "cc")):
                if self.state == "cc":
                    self._ev("answerer's AC/CA stopped before our CC was answered: back to AA for its next attempt")
                    self._new_attempt()
                self._ph_hist, self._turn = [], 0.0
        if self.state != "listen" and (present or in_doubt):
            if in_doubt:                    # S, or a tone: its phases count once that is known
                self._ph_hist.append((self._t, ph, tone, self._lost_rx))
                return
            if self.state == "cc" and getattr(self, "_ca_broken", False):
                # Another signal, not just a gap, broke the CA epoch: this tone is the answerer's fresh AC
                # attempt (a Patton 1771 restarting its automode, 2026-11-21), so answer it with AA again.
                self._ev("answerer's CA gave way to another signal: treating the tone as a fresh AC, back to AA")
                self._new_attempt()
                self._asked_at = self._t
            self._ca_other_blocks, self._ca_broken = 0, False
            at = self._reversed_at(ph, tone)
            if at is not None and self.state == "aa":
                self._send_cc("AC->CA reversal -> sending CC")
            elif at is not None:
                self.state = "train1"
                self._rev2_at = at
                self._rx_mode = "locate1"
                self._ev("CA->AC reversal: round trip done")
            else:
                self._unanswered()
            return
        if self.state == "cc":
            # energy that is not AC/CA (an automode answerer's other signals) vs a gap or concealed packet loss
            level = sum(v * v for v in x) / len(x) - 2 * abs(sum(v * c for v, c in zip(x, self._c1800)) / len(x)) ** 2
            self._ca_other_blocks = getattr(self, "_ca_other_blocks", 0) + 1 if level > 100.0 ** 2 else 0
            if self._ca_other_blocks > 3:
                self._ca_broken = True

    def _new_attempt(self) -> None:
        """The answerer begins anew and we answer its AC with AA again. Nothing we measured in its last attempt holds for
        this one: not its phases or its carrier, nor how long we waited, what was lost and how much longer S must be."""
        self.state = "aa"
        self._rev2_at = self._quiet_at = self._cc_rx_at = self._cc_tx_at = None
        self._ph_hist, self._turn = [], 0.0
        self._asked_at, self._gap, self._s_extra = None, None, 0

    def _send_cc(self, why: str) -> None:
        self.state = "cc"
        self._cc_rx_at, self._cc_tx_at = self._t, None
        self._tone_phase += math.pi
        self._ramp_left = self._cc_ramp
        self._asked_at, self._gap = self._t, None
        self._ev(why)

    def _unanswered(self) -> None:
        """The answerer's tone goes on without a reversal for longer than any round trip: one was lost with the audio
        around it, and each end waits for the other (V.32 names no way out). What was lost is told by the gap in what
        we heard: with one, the answerer's reversal was in it; without one it is ours that did not arrive.

        The answerer counted its round trip on through all this, and lets that time pass after our S begins before
        it looks for our training: our S must last as long (_s_extra)."""
        state = getattr(self, "call_measurements", None)
        rtt = state.rtt_upper() if state is not None else None
        waited = (self._t - (self._gap[1] if self._gap else self._asked_at)) / self.fs
        if waited <= (LONGEST_S / BAUD if rtt is None else rtt) + UNANSWERED_MARGIN_S:
            return
        if self.state == "aa" and self._gap:
            self._s_extra += self._t - self._gap[0]
            self._send_cc(f"no reversal for {waited:.1f} s after a gap: it was in the gap -> sending CC")
        elif self.state == "cc" and self._gap:
            self.state = "train1"
            self._rev2_at, self._quiet_at = self._gap[1], self._t
            self._rx_mode = "locate1"
            self._ev(f"no second reversal for {waited:.1f} s after a gap: it was in the gap, round trip done")
        elif self.state == "cc":
            self._s_extra += self._t - self._asked_at
            self._send_cc(f"our CC not answered for {waited:.1f} s: reversing again")

    def _feed_baseband(self, x) -> None:
        if not self._native:
            for pos, v in self.bb.feed(x):
                self._on_baseband(pos, v)
            return
        positions, values = self.bb.run(x)
        while values:
            done = v32_native.receive(self, positions, values)
            if not done:
                self._on_baseband(positions[0], values[0])
                done = 1
            del positions[:done], values[:done]

    SILENCE = DIGITAL_SILENCE

    ECHO_STEP = 0.1

    def _echo_learns(self) -> float | None:
        """Whether the echo canceller may adapt to samples received now: None: no; else how much of the power it may
        leave to go on."""
        if self._echo_state == "done" and self._tx_started:
            # Adapt only while nothing but our echo can arrive: our training, and one echo delay after it (the
            # answerer answers our R2 no sooner than a round trip, and a far echo is still returning our TRN until
            # then). Afterwards the far end's signal is in the error, and NLMS turns it into misadjustment noise of
            # about mu/2 of its power: the old 0.005 trickle left a paired caller's second TRN at an error floor of
            # 0.040 (-24 dB) under a -20 dB echo and its 14400 data corrupt, against 0.000 and exact data frozen
            # (2026-12-14). The echo path does not change shape in a call (one clock both ways); its bulk moves are
            # follow()'s job.
            sent = (self._txn - self._tx_tm0) / self.fs - self._tx_train_symbols / BAUD
            # An echo from further than the far end returns after its answer has begun. That is then most of what we
            # hear, and the canceller does not take it off. (Echo 150 ms late: an error of 0.1 in the second training.)
            if sent < 0:
                return math.inf
            if sent < (self._echo_detected_delay or 0) / (2 * BAUD):
                return ECHO_ALONE
        return None

    def _on_baseband(self, pos: float, v: complex) -> None:
        limit, (heard, left), mu = self._echo_learns(), self._heard_left, 0.0
        if limit is not None and abs(v) >= DIGITAL_SILENCE and (limit == math.inf or left <= limit * heard):
            mu = self.ECHO_STEP                         # lost audio is not our echo gone
        # Cancel our echo before correcting the far end's carrier offset. The offset belongs to the far transmitter;
        # our own echo comes back on our carrier, so derotating first spun the echo at the far offset and the
        # canceller chased that rotation instead of the path (NIST ACTS 2026-12-14: -0.07 Hz turned a static
        # 31 dB echo path into 2 dB of cancellation, and the answerer's second TRN trained under our own echo).
        clean = self.ec.process(v, self.ubase + len(self.u), mu) if self.ec.enabled else v
        self._heard_left = tuple(.95 * old + .05 * abs(new) ** 2 for old, new in zip(self._heard_left, (v, clean)))
        if self._fcorr_step:
            clean *= cmath.exp(-1j * self._phi)
            self._phi += self._fcorr_step
        if abs(v) < DIGITAL_SILENCE:
            clean = 0j          # lost audio: our echo is lost with it, and its estimate alone is no signal to learn from
        if self.ec.enabled and (self.ubase + len(self.u)) % 256 == 0:
            self.ec.recenter()
        if self.ec.enabled and self._echo_state == "done" and (self.ubase + len(self.u)) % (EchoCanceller.FOLLOW_WINDOW // 2) == 0:
            shift = self.ec.follow(self.ubase + len(self.u), self._echo_follow_span(), self._good.troubled(self._mse))
            if shift:
                self._ev(f"echo: moved {shift / (2 * BAUD) * 1000:+.0f} ms to {self.ec.delay / (2 * BAUD) * 1000:.0f} ms"
                         + (", receiver put back to before it did" if self._good.restore(self) else ""))
        if abs(v) < DIGITAL_SILENCE:
            self._silent_at = self.ubase + len(self.u)
        self.u.append(clean)
        self.upos.append(pos)
        self._rx_power = 0.995 * self._rx_power + 0.005 * (clean.real ** 2 + clean.imag ** 2)
        if self._echo_search is not None:
            self._echo_searched([v], [clean])

    def _echo_searched(self, heard, clean) -> None:
        """Keep what an echo search wants of these samples, before and after cancelling."""
        self._echo_search["rx"] += heard
        if self._echo_state == "done":
            check = self._echo_search["check"]
            for v, c in zip(heard, clean):
                if abs(v) >= DIGITAL_SILENCE:
                    check[0] += 1
                    check[1] += abs(v) ** 2
                    check[2] += abs(c) ** 2

    def _retune(self, df_hz: float) -> None:
        """Add ``df_hz`` to the carrier-offset correction: derotate what is already buffered from a
        little before the training start, and every later baseband sample."""
        if abs(df_hz) < 0.05:
            return
        step = 2 * math.pi * df_hz / (2 * BAUD)                       # rad per T/2 sample
        i0 = max(0, self._uidx(2 * self._s0 + self._ph) - 80)
        for j in range(i0, len(self.u)):
            self.u[j] *= cmath.exp(-1j * step * (j - i0))
        n_after = len(self.u) - i0
        # continue the same rotation for samples that arrive later
        self._fcorr_step += step
        self._phi += step * n_after
        self._fcorr_total += df_hz
        self._ev(f"carrier offset {df_hz:+.2f} Hz (total correction {self._fcorr_total:+.2f} Hz)")

    def _trim(self) -> None:
        if len(self.u) > 8192:
            drop = len(self.u) - 4096
            del self.u[:drop]
            del self.upos[:drop]
            self.ubase += drop

    def _uidx(self, m: int) -> int:
        return m - self.ubase

    def _have_m(self) -> int:
        return self.ubase + len(self.u)

    def _time_of_m(self, m: int) -> float:
        i = self._uidx(m)
        if 0 <= i < len(self.upos):
            return self.upos[i]
        return self.upos[-1] + (m - (self.ubase + len(self.upos) - 1)) * self.bb.step

    # -- state machine ---------------------------------------------------------------
    def _step(self) -> None:
        if self.state == "failed":
            return
        if self.connected and not self._retraining:
            # carrier watchdog: the far end gone quiet for a while means the line dropped
            if self._rx_power < 0.01 * self._ref_power:
                self._quiet_blocks += 1
                if self._quiet_blocks > 150:                    # 3 s
                    self.connected = False
                    self.state = "down"
                    self._ev("carrier lost")
            else:
                self._quiet_blocks = 0
        self._echo_step()
        mode = self._rx_mode
        if mode == "locate1":
            self._locate1()
        elif mode == "train1":
            self._train_known(self._rx_tap, 7000, next_mode="dd1")
        elif mode == "wait_resume":
            self._wait_resume()
        elif mode == "locate2":
            self._locate2()
        elif mode == "train2":
            self._train_known(self._rx_tap, 7000, next_mode="dd")
        elif mode == "reread":
            self._begin_reread()
        elif mode == "dd":
            self._dd()
        self._trim()

    def _locate(self, predicted_s: float, window_s: float, tap: int):
        """Correlate against the expected TRN around ``predicted_s`` (seconds, input time)."""
        pred_m = int(predicted_s * 2 * BAUD)
        need_m = int((predicted_s + window_s) * 2 * BAUD) + 2 * 320
        if self._have_m() < need_m:
            return "wait"
        ref = expected_trn(300, tap)
        lo = max((self.ubase + 4) // 2, pred_m // 2 - int(window_s * BAUD))
        hi = pred_m // 2 + int(window_s * BAUD)
        nb, bl = 6, 50                       # six 50-symbol blocks, combined non-coherently
        # Same candidates and six non-coherent block correlations as the scalar
        # search. NumPy correlation avoids holding the sender lock for ~250 ms
        # while Python scans a one-second TRN window during full retrain.
        import numpy as np
        samples = np.asarray(self.u, dtype=np.complex128)
        reference = np.asarray(ref, dtype=np.complex128)
        best = None
        for ph in (0, 1):
            first = max(lo, math.ceil((self.ubase-ph)/2))
            stop = min(hi, (self.ubase+len(self.u)-600-ph)//2+1)
            if first >= stop:
                continue
            i = self._uidx(2*first+ph)
            sequence = samples[i:i+2*(stop-first+299):2]
            count = stop-first
            correlations = np.empty((nb, count), dtype=np.complex128)
            for b in range(nb):
                correlations[b] = np.correlate(
                    sequence[b*bl:b*bl+count+bl-1],
                    reference[b*bl:(b+1)*bl], mode='valid')
            energy = np.correlate(sequence.real**2+sequence.imag**2,
                                  np.ones(300), mode='valid')
            scores = np.sum(np.abs(correlations), axis=0)/(np.sqrt(energy*3000.)+1e-9)
            winner = int(np.argmax(scores))
            score = float(scores[winner])
            if best is None or score > best[0]:
                best = (score, first+winner, ph, correlations[:, winner].tolist())
        if best is None:
            return None
        score, k0, ph, cs = best
        # carrier offset from the block-to-block phase progression (rad per 50-symbol block)
        acc = sum(cs[j + 1] * cs[j].conjugate() for j in range(nb - 1))
        f_hz = cmath.phase(acc) * BAUD / (2 * math.pi * bl) if abs(acc) > 0 else 0.0
        return (score, k0, ph, f_hz)

    def _locate1(self) -> None:
        # V.32 5.4.2: the answerer holds AC until it hears our tone stop, so its S is a round trip after
        # the back-reversal. That round trip is the measured AA->CC to second-reversal time less the answerer's
        # 64T turnaround; S_AFTER_REVERSAL alone only fits short paths (a 1.3 s VoIP round trip missed it).
        rtd = self._round_trip_samples()
        extra = max(0.0, rtd / self.fs - 64 / BAUD) if rtd is not None else 0.0
        predicted = (self._quiet_at or self._rev2_at) / self.fs + S_AFTER_REVERSAL + extra + TRN_AFTER_S
        loc = self._locate(predicted + self._locate1_shift, 0.5, GPA)
        if loc == "wait":
            return
        if loc is None or loc[0] < 0.5:
            # V.32 5.4 Note 3: the answerer may precede S with up to 8192T of echo-canceller training of its own
            # (a Patton dial-in pool did, 2026-11-21), so slide the window on, overlapping, before giving up.
            if self._locate1_shift + LOCATE1_STEP_S <= LOCATE1_MAX_S:
                self._locate1_shift += LOCATE1_STEP_S
                return
            # A burst can take the answerer's training (9 % loss in 200 ms bursts, seed 3, 2026-11-28: a retrain's TRN
            # was lost and the call cleared down with retrain budget left, the answerer still training). Restart
            # through the call ladder like any lost training; carrier stays as it was, and an exhausted budget ends it.
            return self._begin_again("answerer TRN not found")
        if self._locate1_shift:
            self._ev(f"answerer TRN found {self._locate1_shift:.1f} s past the prediction (echo-canceller training first)")
        score, self._s0, self._ph, f_hz = loc
        self._k = self._s0
        self._trained = 0
        self._centroid0 = None
        self._reset_training_error()
        self._retune(f_hz)
        self._ev(f"answerer TRN located (corr {score:.2f}) at {self._time_of_m(2 * self._s0 + self._ph) / self.fs:.3f}s")
        # fallback only: the blob's TRN length; the real trigger is the answerer's R1 (see _scan_words)
        m_end = 2 * (self._s0 + ANS_TRN_LEN) + self._ph
        self._tx_fallback = int(self._time_of_m(m_end) + 1.5 + TX_AFTER_TRN_END * self.fs)
        self._rx_mode = "train1"

    def _begin_again(self, why: str) -> None:
        """This start-up leads nowhere any more: another one, if the call's ladder has one left. Carrier and CONNECT
        stay as they are."""
        if not self._restart_line(why, connected=self.connected) and self.state != "failed":
            self._fail(why)

    def _reset_training_error(self) -> None:
        """Clear the training-error average and the trailing floor it is judged against."""
        self._tmse = 10.0
        self._tmse_min = 1e9
        self._tmse_hist = deque(maxlen=TRN_FLOOR_SPAN)
        self._tmse_hot = 0
        self._tmse_traj = []            # (symbols, training error) every 100 symbols: how fast this equaliser settles
        self._trn_jump = None           # an error jump waiting to be confirmed as the end of TRN (see _train_known)
        self._trn_ph = 0.0              # carrier loop on the known TRN: phase (rad) and frequency (rad per symbol)
        self._trn_freq = 0.0
        self._trn_lost = 0              # symbols of it that did not arrive
        self.eq._norm_avg = None        # the level of this training, not of the one before

    def _train_known(self, tap: int, upto: int, next_mode: str) -> None:
        trn = expected_trn(upto, tap)
        n = self.eq.n
        c = self._ph + n // 2 + self._cofs
        if getattr(self, "_train_acquire", False) and self._k == self._s0:
            # The answerer restarts its transmitter for its second sequence, so its carrier phase and level start
            # afresh against the taps trained on the first. Left to the training loops, a large rotation makes LMS
            # shrink the taps while the phase loop turns (NIST ACTS 2026-12-14: 171 degrees; the gain fell to
            # 0.15 and the equaliser retrained from scratch, ending the minimum 1280-symbol TRN at a floor of
            # 0.23). Measure the one complex gain of the reused taps on the known AC segment and remove it first.
            span = min(TRN_AC, upto)
            if self._uidx(c + 2 * (self._s0 + span)) >= len(self.u):
                return                                   # wait until the AC segment has arrived
            # Fit the correction itself, c = sum(conj(y) trn) / sum(|y|^2), not the gain to divide by: a concealed
            # packet loss inside the segment gives y = 0, which then adds nothing to either sum, where dividing by a
            # gain fitted against every reference symbol attenuated the estimate (a paired call with 90 ms concealed at the
            # start of a paired second TRN measured |g| 0.15 and the caller decoded 1855 bytes of 21).
            import numpy as np
            newest = self._uidx(c + 2 * self._s0)
            early = max(0, -(-(n - 1 - newest) // 2))        # symbols whose window begins before the buffer
            y = np.zeros(max(0, span - early), dtype=complex)
            if len(y):
                heard = np.array(self.u[newest + 2 * early - n + 1: newest + 2 * span - 1], dtype=complex)
                y = np.lib.stride_tricks.sliding_window_view(heard, n)[::2] @ np.array(self.eq.w[::-1])
            num, den = complex(np.vdot(y, trn[span - len(y):span])), float(np.vdot(y, y).real)
            self._train_acquire = False
            corr = num / den if den > 0 else 0j
            if corr != 0 and math.isfinite(abs(corr)):
                self.eq.w = [w * corr for w in self.eq.w]
                g = 1 / corr
                self._ev(f"second TRN: reused taps rescaled by measured gain {abs(g):.2f} at "
                         f"{math.degrees(cmath.phase(g)):+.0f} degrees over {span} symbols")
        if self.eq._norm_avg is None:
            # Its level, from where it was found: loudest where part of that is lost. Judged by its first window only, a
            # training that began in a gap had the level of silence, and the taps blew up.
            import numpy as np
            i = max(0, self._uidx(2 * self._s0 + self._ph))
            found = np.abs(self.u[i:i + 600]) ** 2
            if len(found) >= n:
                self.eq._norm_avg = float(np.quantile(found[:len(found) // n * n].reshape(-1, n).sum(axis=1), .9))
        while self._k - self._s0 < upto:
            self._sender_first()
            if self._native and v32_native.train(self, trn):
                continue
            c = self._ph + n // 2 + self._cofs
            end = self._uidx(c + 2 * self._k)
            if end >= len(self.u):
                return
            x = self.u[max(0, end - n + 1): end + 1][::-1]
            pending = getattr(self, "_trn_jump", None)
            if not self._arrived(x):
                # The far end's clock runs on, so the training goes on where it is after the gap.
                self._trn_ph += self._trn_freq
                self._trn_lost += 1
                self._k += 1
                if pending is not None:
                    pending["at"] += 1
                continue
            y = self.eq.filter(x)
            # The carrier offset measured where TRN was located is biased on a strongly distorted line: ISI enters
            # the block correlations it is taken from. V.56bis 7a and 8a (AD-9 with EDD-3) read 0.4 Hz where there
            # was none, and the equaliser, left to follow that rotation alone, diverged through training (error
            # 1.2 rising to 1.9; with the offset set right it fell to 0.3). The TRN symbols are known, so a carrier
            # loop on them locks whatever that estimate was; data mode carries its phase and frequency on.
            want = trn[self._k - self._s0]
            rot = cmath.exp(-1j * self._trn_ph)
            err = (want - y * rot) / rot
            if pending is None:
                self.eq.adapt(x, err, self._mu_tr)
                perr = (y * rot * want.conjugate()).imag / (abs(want) ** 2 + 1e-9)
                self._trn_freq += self._trn_pll_ki * perr
                self._trn_ph += self._trn_pll_kp * perr + self._trn_freq
            else:
                # Taps held while we find out whether the jump was the end of TRN or a dropout.
                pending["recent"].append(abs(err) ** 2)
                held = self._k + 1 - pending["at"]
                recent = pending["recent"]
                if len(recent) == recent.maxlen and sum(recent) / len(recent) < 3.0 * pending["floor"] + 0.5:
                    self._trn_jump = None                     # error back near the floor: a glitch; train on
                    self._tmse = pending["floor"]
                    self._tmse_hot = 0
                    self._trn_glitches = getattr(self, "_trn_glitches", 0) + 1
                    self._ev(f"   training error jumped at {pending['at'] - self._s0} symbols and recovered after "
                             f"{held} (a dropout, not the end of TRN)")
                elif held >= TRN_CONFIRM:
                    done = pending["at"] - self._s0
                    self._trn_jump = None
                    self._ev(f"   TRN ended after {done} symbols (training error jumped)")
                    self._k = pending["at"] - 40          # the jump lags the end by about the averaging span
                    break
            self._k += 1
            done = self._k - self._s0
            self._tmse = 0.98 * self._tmse + 0.02 * abs(err) ** 2
            # A peer's training sequence need not be as long as we assume, so measure the error
            # against a *trailing* floor. A fixed window opening later (it used to start at symbol
            # 2500) is too late for a short TRN: by the time it opens the error is already huge,
            # the floor is pinned at the corrupted value and the jump test can never fire.
            self._tmse_hist.append(self._tmse)
            self._tmse_min = min(self._tmse_hist)
            self._tmse_hot = self._tmse_hot + 1 if self._tmse > 5.0 * self._tmse_min + 1.0 else 0
            self._watch_trn_end(done)
            self._look_at_training(done)
        self._trained_floor = self._tmse_min if self._tmse_min < 1e8 else None
        self._ev("equaliser trained" + (f" (error floor {self._trained_floor:.3f})" if self._trained_floor is not None else "")
                 + (f", {self._trn_lost} symbols of it did not arrive" if self._trn_lost else ""))
        if self._trn_lost and next_mode == "dd" and self._first_training is not None:
            # The second training, partly lost: if it rules out rates that the first one did not, the first one's taps
            # are the better ones, and read on.
            second = self._rates_training_allows(self._configured_rates) if self._trained_floor is not None else ()
            learned = self.eq.w, self._cofs, self._trained_floor
            self.eq.w, self._cofs, self._trained_floor = self._first_training
            if len(self._rates_training_allows(self._configured_rates)) > len(second):
                return self._reread(2 * self._k + self._ph, "too little of the second TRN arrived")
            self.eq.w, self._cofs, self._trained_floor = learned
        if not self._learned():
            # Taps from a lost training are worse than none: the next one started from them and failed as well.
            self._ev("   nothing learned from it: beginning with a fresh equaliser")
            self.eq, self._cofs, self._centroid0, self._trained_floor = Equalizer(n), 0, None, None
            if next_mode != "dd1":              # the caller's first one: it goes by the prediction, and trains again
                return self._begin_again("training lost")
        elif self._ref_from_train:
            # The far end's level, from its training: of what the equaliser was trained on. The level at this moment
            # can be that of a gap, and then our own echo was "the far end is transmitting" for the rest of the call.
            self._ref_power = self.eq._norm_avg / n
            self._ref_from_train = False
        if self._tmse_traj:
            # symbols until the training error first came within 2x of its floor: this call's equaliser settling time
            floor = min(v for _, v in self._tmse_traj)
            settled = next(d for d, v in self._tmse_traj if v <= 2.0 * floor)
            self._train_converge_symbols = max(self._train_converge_symbols or 0, settled)
        if self._trn_clock is not None:
            self._trn_clock.release()
        if next_mode in ("dd", "dd1", "dd2"):
            self._begin_dd()
            self._ph_acc, self._freq = self._trn_ph, self._trn_freq
            self._phase = {"dd1": "r1", "dd2": "r2"}.get(next_mode, "r3")
            if next_mode == "dd1":
                self._offer_trained_rates()
            self._rx_mode = "dd"
            if self._phase == "r3" and self._r3 is None and self._r3_deadline is None:
                # trained on its second TRN: R3 follows at once, so it gets the same rate-word budget as an answerer
                # that sent no second TRN. Without one a missed R3 left us, and the answerer waiting for our E,
                # silent for the rest of the call (40 ms packet-loss bursts, line-simulator sweep 2026-11-26).
                self._r3_deadline = self._t + R3_WORD_BUDGET * self.fs
                self._r3_after_trn = True
        else:
            self._rx_mode = next_mode

    def _look_due(self, done: int) -> bool:
        """Whether ``_look_at_training`` has something to do after this symbol."""
        return (not all(done % every for every in (100, 256, self._track_every))
                or done >= 1500 and self._centroid0 is None)

    def _look_at_training(self, done: int) -> None:
        """After a training symbol that arrived: the far end's clock, the error, and where the taps are."""
        if self._trn_clock is not None:
            fit = self._trn_clock.feed(self, done)
            if fit is not None and fit['applied']:
                self._ev(f"TRN clock correction {fit['residual_clock_ppm']:+.2f} ppm")
        if done % 100 == 0:
            self._tmse_traj.append((done, self._tmse))
        if self.debug and done % 1000 == 0:
            self._ev(f"   training {done}: mse {self._tmse:.3f} centroid {self._centroid():.2f}")
        if done >= 1500 and self._centroid0 is None:
            self._centroid0 = self._centroid()          # reference once the taps have formed
        elif done > 1500 and done % self._track_every == 0:
            self._track_timing()

    def _watch_trn_end(self, done: int) -> None:
        if self._tmse_hot >= 2 and done > TRN_SETTLE and getattr(self, "_trn_jump", None) is None:
            self._trn_jump = {"at": self._k, "floor": self._tmse_min, "recent": deque(maxlen=TRN_RECOVER_SPAN)}

    def _arrived(self, x) -> bool:
        """Is this equaliser window whole? Not where it reaches back before the buffer (that left the equaliser without
        taps for the rest of the call), nor where lost audio, which arrives as silence, fills its newest or its oldest
        quarter: a window halfway into a gap teaches as little as one inside it."""
        if len(x) < self.eq.n:
            return False
        level, part = self.eq._norm_avg, self.eq.n // 4
        return level is None or min(sum(abs(v) ** 2 for v in x[:part]),
                                    sum(abs(v) ** 2 for v in x[-part:])) >= LOST_AUDIO * level / 4

    def _learned(self) -> bool:
        """Did the last training teach the equaliser anything? Not if its error rules out the lowest rate too."""
        return (self._trained_floor is not None
                and self._trained_floor / self._decision_gate(POINTS) < SYNC_LOSS_NORMALISED_MSE)

    def _centroid(self) -> float:
        e = [abs(w) ** 2 for w in self.eq.w]
        tot = sum(e) + 1e-12
        return sum(i * v for i, v in enumerate(e)) / tot

    def _wait_resume(self) -> None:
        # the answerer is silent while we train; it transmits again once our TRN has ended
        if not self._tx_started:
            return
        if self.debug and (self._t // self.blk) % 25 == 0:
            self._ev(f"   wait_resume: rx power {self._rx_power:.3g}, silent blocks {self._silent_blocks}, ec in {self.ec.p_in:.3g} out {self.ec.p_out:.3g}")
        tx_len, sent = self._tx_train_symbols / BAUD, (self._txn - self._tx_tm0) / self.fs
        trip = self._round_trip_samples()
        # It answers our R2 after a round trip. An answerer that has lost our training begins again with AC, and
        # that we follow; only one that waits as well leaves us here. Longer than such an answerer waits (below).
        if sent > tx_len + (LONGEST_S / BAUD if trip is None else trip / self.fs) + ECHO_TRAINING_MAX_S \
                + R3_WORD_BUDGET + UNANSWERED_MARGIN_S:
            return self._begin_again("answerer did not come back after our training")
        if self._rx_power < self.SILENT_FRAC * self._ref_power:
            self._silent_blocks += 1
            return
        if self._rx_power > self.ACTIVE_FRAC * self._ref_power:
            ready = sent >= tx_len - 0.3
            if ready and self._silent_blocks >= 10:
                self._resume_at = self._t / self.fs
                self._ev("answerer's second transmission started")
                self._rx_mode = "locate2"
            self._silent_blocks = 0

    def _locate2(self) -> None:
        predicted = self._resume_at - 0.05 + SECOND_TRN_AFTER_RESUME
        loc = self._locate(predicted, 0.4, GPA)
        if loc == "wait":
            return
        if loc is None or loc[0] < 0.5:
            # Not every answerer trains a second time. NIST ACTS resumes with a
            # *repeated rate word*: measured 0.976 correlation at a one-bit lag and a
            # training-sequence score no better than the noise after a TRN (7.6 against 14.3).
            # That word is R3, which is the only thing this leg has to deliver, so read it the
            # same way R1 is read instead of giving up on a sequence that was never sent.
            #
            # There is no TRN to correlate against, but the repeated word is self-delimiting: nine
            # consecutive identical 16-bit words can only start on a symbol boundary inside the
            # region, and the descrambler is self-synchronising too, so bit phase does not matter.
            # What does matter is *where* we start reading. _k is still pointing at the first
            # leg's TRN, five seconds and one silent gap back, so re-anchor it on the prediction
            # _locate just searched around -- the rate word starts within a few tens of ms of the
            # line coming back up.
            return self._reread(int(predicted * 2 * BAUD), "no second TRN")
        score, self._s0, self._ph, f_hz = loc
        self._k = self._s0
        self._centroid0 = None
        self._reset_training_error()
        self._retune(f_hz)
        self._ev(f"second TRN located (corr {score:.2f})")
        self._train_acquire = True          # reused taps meet a restarted transmitter (_train_known)
        if self._trained_floor is not None:      # else it taught nothing, and there is nothing to go back to
            self._first_training = list(self.eq.w), self._cofs, self._trained_floor
        self._rx_mode = "train2"

    def _reread(self, m: int, why: str) -> None:
        """Read R3 from T/2 sample ``m`` on with the equaliser the answerer's first training left."""
        self._read_from = m
        self._r3_deadline = self._t + R3_WORD_BUDGET * self.fs
        self._rx_mode = "reread"
        self._ev(f"{why}: reading R3 from the rate word from {self._time_of_m(m) / self.fs:.3f}s")
        self._begin_reread()

    def _begin_reread(self) -> None:
        """Begin a whole number of symbols after ``m`` or after the T/2 sample next to it, whichever the taps read better,
        and take the gain and the turn of the answerer's new transmission out of them. It repeats R3 until it has our E:
        there is time to hear enough, and the newest of it will do, whatever gaps have left waiting.

        Half a symbol off, they read the four points of a rate word and nothing denser: a caller that had lost the
        answerer's second training connected at 14400 and decoded garbage until it retrained (simulated, 2026-12-26)."""
        import numpy as np
        n, w = self.eq.n, np.asarray(self.eq.w)
        four = np.asarray(POINTS)
        turn, size = np.angle(np.mean(four ** 4)), np.mean(np.abs(four))
        found = []
        for m in (self._read_from, self._read_from + 1):
            at = self._uidx(m + n // 2 + self._cofs) - n + 1    # where the first window begins
            if at < 0:                                          # it has left the buffer: whole symbols on
                at, m = at % 2, m + at % 2 - at
            heard = np.asarray(self.u[at:])
            seen = np.lib.stride_tricks.sliding_window_view(heard, n)[::2, ::-1] if len(heard) >= n else np.empty((0, n))
            power, part = np.abs(seen) ** 2, n // 4          # which of them are whole: see _arrived
            whole = np.flatnonzero(np.minimum(power[:, :part].sum(axis=1), power[:, -part:].sum(axis=1))
                                   >= LOST_AUDIO * (self.eq._norm_avg or 0) / 4)[-TRN_AC:]
            if len(whole) < TRN_AC or whole[-1] < len(seen) - 1:    # too few yet, or it is missing just now
                if self._t > self._r3_deadline:
                    self._begin_again("answerer's rate word R3 did not arrive")
                return
            y = seen[whole] @ w                              # few enough for the carrier not to turn meanwhile
            gain = size / max(np.mean(np.abs(y)), 1e-9) * cmath.exp(1j * (turn - np.angle(np.sum(y ** 4))) / 4)
            error = float(np.mean(np.min(np.abs(y[:, None] * gain - four) ** 2, axis=1)))
            breaks = np.flatnonzero(np.diff(whole) > 1)      # read on from the last of them: nothing waits but what
            start = whole[breaks[-1] + 1 if len(breaks) else 0]     # is measured here, however long the gaps were
            found.append((error, m + 2 * int(start), gain))
        error, m, gain = min(found, key=lambda f: f[0])
        if error / self._decision_gate(POINTS) < SYNC_LOSS_NORMALISED_MSE:
            self.eq.w = [complex(v * gain) for v in self.eq.w]
        else:
            m = found[0][1]
        self._k, self._ph = m // 2, m % 2
        self._centroid0 = None
        self._reset_training_error()
        self._begin_dd()
        self._phase = "r3"
        self._rx_mode = "dd"

    # -- decision-directed decode -------------------------------------------------------
    def _begin_dd(self) -> None:
        self._ph_acc, self._freq = 0.0, 0.0
        self._prev_quad = slice4(POINTS[0])
        self._desc = Scrambler(self._rx_tap)
        self._bits.clear()
        self._nbits = 0
        self._dd_points = POINTS
        self._trellis = None
        self._rate = 0
        self._sym_count = 0
        self._late.clear()

    def _dd(self) -> None:
        if self._phase == "r1" and self._tx_start_sample is None and self._tx_fallback is not None \
                and self._t >= self._tx_fallback:
            self._ev("R1 not recognised in time: starting our training from the prediction")
            self._start_tx(self._t)
            return
        n = self.eq.n
        c = self._ph + n // 2 + self._cofs
        while True:
            c = self._ph + n // 2 + self._cofs
            end = self._uidx(c + 2 * self._k)
            if end >= len(self.u):
                if self._e_deadline is not None and self._t > self._e_deadline:
                    self._e_overdue()
                return
            if not (self._native and v32_native.symbols(self, end)):
                self._symbol_at(end)
            if self._rx_mode != "dd":                # a state change inside _symbol (e.g. R1 seen)
                return
            if self._sym_count % self._track_every == 0:
                self._track_timing()
            if self.debug and self._sym_count % 600 == 0:
                if self._dbg:
                    am = sum(a for a, _ in self._dbg) / len(self._dbg)
                    asd = math.sqrt(sum((a - am) ** 2 for a, _ in self._dbg) / len(self._dbg))
                    rm = sum(r for _, r in self._dbg) / len(self._dbg)
                    self._ev(f"   phase err mean {am:+.3f} sd {asd:.3f} rad, radial {rm:.3f}")
                    self._dbg = []
                self._ev(f"dd: {self._sym_count} symbols, mse {self._mse:.3f}, centroid drift "
                         f"{(self._centroid() - (self._centroid0 or 0)):+.2f}, freq {self._freq:+.5f}, ec in {self.ec.p_in:.2g} out {self.ec.p_out:.2g} D {self.ec.delay}")
            if self.state == "failed":
                return

    def _symbol_at(self, end: int) -> None:
        """One symbol, whose newest equaliser input is ``u[end]``: equalise, decide, follow, decode."""
        x = self.u[end - self.eq.n + 1: end + 1][::-1]
        y = self.eq.filter(x)
        yr = y * cmath.exp(-1j * self._ph_acc)
        gain = self._rrp.gain if self._rrp else 1
        if self._rrp:
            yr /= gain
        trellis_metrics = None
        if self._rrp and self._rrp.mode in ('control', 'cleardown'):
            points = POINTS
            d = slice_to(yr, POINTS)
        elif self._trellis is not None and self._trellis.backend == "numpy":
            points = self._dd_points
            trellis_metrics, d = self._trellis.metrics_and_decision(yr)
        else:
            points = self._dd_points
            d = slice_to(yr, self._dd_points)
        perr = (yr * d.conjugate()).imag / (abs(d) ** 2 + 1e-9)
        held = self._not_a_rate_word(yr, abs(d - yr) ** 2)          # sets the carrier phase itself when it is
        if held:
            pass
        elif not self._no_pll:
            self._freq += self._pll_ki * perr
            self._ph_acc += self._pll_kp * perr + self._freq
        self._mse = 0.99 * self._mse + 0.01 * abs(d - yr) ** 2
        if self.state == 'data':
            self._good.symbol(self)
        if self.debug:
            a_err = cmath.phase(yr * d.conjugate()) if abs(d) > 0 else 0.0
            self._dbg.append((a_err, abs(yr) / (abs(d) + 1e-9)))
        # Adapt only on decisions that are probably right: an error past half the decision distance means the
        # decision itself is likely wrong, and adapting on it drags the taps away. Without this gate a 60 ms
        # noise burst left the equaliser at 0.7 of the decision distance for good (2026-11-23, the 1772 failure
        # signature); with it, bursts up to 300 ms are ridden out. The loss-of-sync watch covers what is left.
        if not held and abs(d - yr) ** 2 < self._decision_gate(points):
            self.eq.adapt(x, (d - yr) * gain * cmath.exp(1j * self._ph_acc), self._mu_dd, self._leak)
        self._k += 1
        self._sym_count += 1
        if self._rrp:
            self._rrp.symbol(yr, self._k-1, trellis_metrics)
            return
        self._symbol(yr, trellis_metrics)
        if self.state == 'data' and self._rx_mode == 'dd' and (watch := self._speed_watch()) is not None:
            if watch.feed(yr, decoder_seed(self._trellis)):
                self._speed_asked()

    def _not_a_rate_word(self, yr: complex, error: float) -> bool:
        """Waiting for E, and what arrives are not the four points of a rate word: audio was lost, or the far end's E was
        and its data has begun. It sends E again when it hears that we go on (_e_overdue), and 50 ms of decisions
        between four points on 14400's 128 turned the equaliser so far that the data after that E was lost too. So go
        back to how it was while the rate words were read, and learn nothing until rate words are read again: that, and
        not how near to the points they are, as the level may have changed meanwhile and has to be learnt. The
        carrier phase, which may have changed too, is that of the last word's length of points: their fourth power has it
        without a decision, and data in between leaves nothing behind in it."""
        if self.state == "data" or self._e_deadline is None and self._phase != "e":
            self._four_points = None
            return False
        gate, eq = self._decision_gate(POINTS), self.eq
        if self._four_points is None:                       # eight equal words have just been read
            self._four_points = dict(saved=[], next=0, gone=False, near=deque(maxlen=8), recent=deque(maxlen=8))
        four = self._four_points
        if error > gate:                                    # noise alone does not reach that
            if not four["gone"] and four["saved"]:
                w, norm, k, cofs, phase, self._freq, _ = four["saved"][0]
                eq.w, eq._norm_avg, self._cofs = list(w), norm, cofs
                yr *= cmath.exp(1j * self._ph_acc)
                self._ph_acc = phase + self._freq * (self._k - k)
                yr *= cmath.exp(-1j * self._ph_acc)
                four["gone"], four["turn"] = True, 0.0
                four["recent"].clear()
        elif not four["gone"] and self._sym_count >= four["next"]:
            four["next"] = self._sym_count + GoodStates.EVERY
            # The one before the latest: that may hold the first wrong decisions.
            four["saved"] = four["saved"][-1:] + [(list(eq.w), eq._norm_avg, self._k, self._cofs, self._ph_acc, self._freq,
                                                   self._mse)]
        turned = (yr / POINTS[0]) ** 4                      # 1 on a point's angle, -1 where two decisions meet
        four["near"].append(turned.real / abs(turned) if turned else 0.0)
        if four["gone"]:
            four["recent"].append((yr * cmath.exp(1j * four["turn"])) ** 4 / POINTS[0] ** 4)
            turn = cmath.phase(sum(four["recent"])) / 4 if any(four["recent"]) else 0.0
            turn += round((four["turn"] - turn) / (math.pi / 2)) * math.pi / 2      # known to a quarter turn: the nearest
            self._ph_acc += self._freq + turn - four["turn"]
            four["turn"] = turn
        return four["gone"]

    def _rate_words_back(self) -> None:
        """Rate words are read again after _not_a_rate_word, or one and E: go on learning."""
        four, word, before = self._four_points, self._word_at_end(), self._word_at_end(16)
        if before is None or before & 0xF111 != 0x0111:
            return
        if word != before:                                  # scrambled data gives two equal ones once in 2^25
            # E is one word with nine fixed bits, which lost audio gives now and then. Its symbols lie on the points
            # (a mean of 1), those of lost audio anywhere (0); in angle, as a louder or weaker one is still that symbol.
            if not is_e_word(word, self._rate) or sum(four["near"]) <= len(four["near"]) / 2:
                return
        four["gone"], self._mse = False, four["saved"][0][-1]
        # Data may have taken the phase whole quarter turns away. The words are read all the same, the first symbol of
        # the data after E is not: back to the nearest one to where the carrier was.
        quarters = round(four["turn"] / (math.pi / 2))
        self._ph_acc -= quarters * math.pi / 2
        self._prev_quad = slice4(POINTS[self._prev_quad] * 1j ** (quarters % 4))

    def _reads_rate_words(self) -> bool:
        """What was read last can be an E: not lost audio or data."""
        return self._four_points is None or not self._four_points["gone"]

    def _slip(self, d: int) -> None:
        """Re-centre the equaliser by whole T/2 samples (fisher's every-2-seconds timing slip)."""
        self._cofs -= d         # a larger centroid = pulse older = move the window end earlier
        w = self.eq.w
        self.eq.w = (w[1:] + [0j]) if d > 0 else ([0j] + w[:-1])

    def _track_timing(self) -> None:
        """The equaliser follows fractional drift by itself; here only whole-sample drift of its tap
        energy (centroid vs where it was when training settled) is removed, by sliding the window."""
        if self._centroid0 is None or self._no_track:
            return
        drift = self._centroid() - self._centroid0
        if drift >= 1.0:
            self._slip(+1)
        elif drift <= -1.0:
            self._slip(-1)

    def _symbol(self, yr: complex, trellis_metrics=None) -> None:
        if self._trellis is not None:
            g = self._trellis.push(yr, metrics=trellis_metrics)
            if g is not None:
                nb = TCM_BITS.get(self._rate, 3)
                bits = [self._desc.rev((g >> sh) & 1) for sh in range(nb - 1, -1, -1)]
                self._emit(bits)
            return
        # 4800-style stream: rate words, E, and (at 4800) data
        quad = slice4(yr)
        d = NR_DIFF[(self._prev_quad << 2) | quad]
        self._prev_quad = quad
        bits = [self._desc.rev((d >> 1) & 1), self._desc.rev(d & 1)]
        for b in bits:
            self._bits.append(b)
            self._nbits += 1
        if self._rate == 4800 and self.state == 'data':
            self._late.append(bits)
            if len(self._late) > RateWatch.FITS:
                self._emit(self._late.popleft())
            return
        if self._four_points is not None and self._four_points["gone"]:
            self._rate_words_back()
        self._scan_words()                       # the word can end on any symbol boundary

    def _word_at_end(self, back: int = 0):
        b = list(self._bits)
        if len(b) < 16 + back:
            return None
        seg = b[len(b) - 16 - back: len(b) - back]
        return int("".join(map(str, seg)), 2)

    def _repeated_rate_word(self):
        """A rate word (matches 0x0111 pattern) repeated 8 times back-to-back at the end of the bits."""
        if len(self._bits) < 9 * 16:
            return None
        w = self._word_at_end()
        if w is None or (w & 0xF111) != 0x0111:
            return None
        return w if all(self._word_at_end(16 * i) == w for i in range(1, 8)) else None

    def _still_r3(self) -> bool:
        """The last eight whole words received are R3, wherever in the next one we are."""
        return any(all(self._word_at_end(part + 16 * i) == self._r3 for i in range(8)) for part in range(0, 16, 2))

    def _start_tx(self, at_sample: int) -> None:
        # at_sample is on the receive clock; the transmit counter can run ahead of it (see
        # _round_trip_samples), so move it onto the transmit clock or our training starts early.
        ahead = self._txn - self._t
        if ahead <= self.blk:
            ahead = 0                                                # aligned within a block (chain mode)
        self._tx_start_sample = max(at_sample + ahead, self._txn)
        self._phase = "wait"
        self._rx_mode = "wait_resume"
        self._resume_at = None
        self._silent_blocks = 0

    def _scan_words(self) -> None:
        if self._phase == "r1":
            w = self._repeated_rate_word()
            if w is None:
                return
            self._r1 = w
            self._far_rates |= w
            self._ev(f"R1 = 0x{w:04X}")
            # eight words (64 symbols) have gone by since the first one began
            r1_start = self._t - int(64 * self.fs / BAUD)
            self._start_tx(r1_start + int(self._tx_after_r1 * self.fs))
            return
        if self._r3 is None:
            w = self._repeated_rate_word()
            if w is None:
                if self._r3_deadline is not None and self._t > self._r3_deadline:
                    self._r3_deadline = None
                    if getattr(self, "_r3_after_trn", False):
                        return self._begin_again("answerer's rate word R3 did not decode after its second training")
                    return self._begin_again("answerer sent no second training sequence and its "
                                             "repeated rate word did not decode")
                return
            self._r3 = w
            agreed = w & self.my_rate_word
            rate = next((r for r in IMPLEMENTED_RATES if agreed & RATE_BITS[r]), 0)
            self._ev(f"R3 = 0x{w:04X}")
            if not rate:
                return self._fail("no common rate")
            self._rate = rate
            self._we_limit = not any(self.tx.rate_word & RATE_BITS[r] for r in IMPLEMENTED_RATES if r > rate)
            self._e3_word = 0xF000 | RATE_WORD_BASE | RATE_BITS[rate]
            self.tx.request_e(rate)
            self._ev(f"sending E for {rate} bps")
            # The answerer answers our E with its own E (one 16-bit word) and then scrambled binary ones before
            # data (V.32 5.4). A burst can take that single word: at 9 % loss in 200 ms bursts the caller sat for
            # the rest of the call with the answerer already connected (line simulator, seed 3, 2026-11-27).
            self._e_deadline = self._t + self._e_wait_samples()
            return
        if self._e3_word is None:
            return
        # The answerer finishes its current R3 word and then sends its single E (V.32bis 5.4), so a real E follows
        # an R3 word. Without that check the structural match (9 fixed bits and the rate bit) passes a random word
        # about once in 2^10; read every 2 bits at 4800 bit/s, the answerer's scrambled data after a lost E gave a
        # false E within 0.14-0.68 s (line simulator, answerer's E packet dropped, shipped runtime, 2026-11-28).
        if (is_e_word(self._word_at_end(), self._rate) and self._nbits % 2 == 0
                and self._word_at_end(16) == self._r3 and self._reads_rate_words()):
            from call_ladder import ladder_of
            ladder = ladder_of(self)
            allowed = self._rates_training_allows(r for r in self.my_rates if r <= self._rate)
            if allowed and self._rate not in allowed:
                # Our training on the answerer's second TRN, with our own signal on the line, rules this rate out:
                # retrain at once to the rate it allows instead of connecting and waiting for the loss of sync, a full
                # retrain per rate (see _rates_training_allows). Carrier and CONNECT stay as they were; the answerer,
                # which has our E, joins the retrain from data.
                self._e_deadline = None
                if self._trn_lost and ladder.budget.used < ladder.budget.limit:
                    # Part of it was lost: that is the gap's error, not the line's, and no reason for a lower rate.
                    self._restart_line(f"training error {self._trained_floor:.3f} cannot hold sync at {self._rate} bps, "
                                       f"and {self._trn_lost} symbols of the training did not arrive: training again",
                                       connected=self.connected)
                    return
                self._restart_line(f"training error {self._trained_floor:.3f} cannot hold sync at {self._rate} bps; "
                                   f"offering {max(allowed)} bps and below", connected=self.connected,
                                   stepdown=max(allowed))
                return
            # A cap set by an earlier step-down holds only until a later training measures otherwise. This one's own
            # error on the answerer's second TRN (our echo on the line) allows more than the cap and the rate just
            # agreed: the cap was a transient's verdict, not the line's (NIST ACTS 2026-12-14: one training right
            # after a 160 ms media gap read 0.737 and capped the call at 4800; the next read 0.004, good for 14400,
            # but its R2 could offer only 4800). Lift the cap and retrain at what was measured, on the ordinary
            # retrain budget only, so a line that keeps failing still settles through the step-downs. Not for a rate
            # the answerer's R1 left out, nor for one our R2 had and its R3 didn't take: training again would end here.
            cap = self._rate_cap
            restored = self._rates_training_restores() if cap is not None else ()
            measured = [r for r in restored
                        if (self._r1 is None or self._r1 & RATE_BITS[r]) and not self.tx.rate_word & RATE_BITS[r]]
            if measured and max(measured) > self._rate and ladder.budget.used < ladder.budget.limit:
                self._rate_cap = max(restored) if max(restored) < max(self._configured_rates) else None
                self._e_deadline = None
                self._restart_line(f"training error {self._trained_floor:.3f} allows {max(measured)} bps, above the "
                                   f"{self._rate} bps left by an earlier step-down to {cap}; retraining at the measured "
                                   f"rates", connected=self.connected)
                return
            self._connect_after_e(f"E received: connected at {self._rate} bps")

    def _e_overdue(self) -> None:
        """No E from the answerer in all the audio there is, and its time is up (_e_wait_samples)."""
        if not self._e_repeated and self._still_r3():
            # We read its R3 all along: it is our E, a single word, that was lost, and both trainings still hold. Send
            # R2 and E again (Stellar Darkness, 2026-12-28: two of five trainings, 10 s and one of the call's retrains
            # each). Not sooner: nothing in the call says how long this answerer takes to answer an E, and one that had
            # ours would get R2 in its data. By now it cannot have it: it may only complete its current word before
            # its own E (V.32 5.4.2), and every one recorded had answered 0.48 to 0.88 s after ours, round trip included.
            self._ev("the answerer still sends R3: our E was lost, sending R2 and E again")
            self._e_repeated = True
            self.tx.repeat_rate_signal()
            self._e_deadline = self._t + self._e_wait_samples()
            return
        # The burst left our receiver unable to decode it (decision error stayed ~3x the constellation scale after the
        # 60 ms burst above), or the answerer cannot read ours. The receive rate is only established by the
        # answerer's E (V.32bis 5.3.2, 6.2), so ones without it are no grounds to connect. Restart training
        # (section 7, through the call ladder); the answerer joins it from data. The line was never connected,
        # so the restart keeps carrier and CONNECT off until a real E; an exhausted budget clears down.
        self._e_deadline = None
        self._restart_line("answerer's E not decoded after ours (receive lost in the R3/E exchange)",
                           connected=self.connected)

    def _e_wait_samples(self) -> int:
        """How long after we queue E the answerer's E can still arrive (review, V.32bis 5.3.2/6.2): the
        measured round trip (receive clock, so our transmit latency and the answerer's nominal turnaround are in it,
        fixed delays once), our E reaching the line and the answerer's reply, two detector blocks, and the worst
        arrival gap this call's path has shown (playout variation), where anything measured it.

        The answerer's reply is not the spec minimum (finish its R3 word, then E: 16T): a recorded ACTS answerer
        sent E 0.88 s after our E against a 0.53 s round trip, ~350 ms more (test_v32_capture SecondTrainingTests);
        RTD + 32T fired 0.3 s early there. Its allowance is a second round trip plus 64T, which that call needed.
        Without a measured round trip, the R3 word budget stands in.

        Nor is the answerer's turnaround proportional to the round trip, and nothing in the call measures it: an
        El-Modem answerer on a local line (50 ms round trip) sent its E 0.64 s after ours, so the 0.17 s the formula
        gave restarted every training until the budget ran out (setup test call, a lab host, 2026-12-03). The R3 word
        budget, how long this same exchange may go on before the leg is given up, is therefore the least we wait;
        a longer path's formula raises it. A real lost E costs that much more before the retrain; a false E is still
        kept out by the R3-then-E check."""
        floor = int(R3_WORD_BUDGET * self.fs)
        rtd = self._round_trip_samples()
        if not rtd:
            return floor
        state = getattr(self, "call_measurements", None)
        variation = state.max_gap * self.fs if state is not None and state.packets >= 2 else 0.0
        return max(floor, int(2 * rtd + 64 * self.fs / BAUD + 2 * self.blk + variation))

    def _connect_after_e(self, why: str) -> None:
        self._e_deadline = None
        self.bit_rate = self._rate
        self.connected = True
        self.tx.far_e_read()
        self._ev(why)
        if self._rate == 7200 or self._rate in TCM_BITS:
            self._trellis = ViterbiStream(self._rate)
            self._ev(f"V32 data distance backend: {self._trellis.backend}")
            self._dd_points = ZTAB4 if self._rate == 7200 else list(V32_TCM[self._rate].values())
        self._deframe = _AsyncDeframer()
        self.v42_rx_discard()                               # nor may the V.42 layer's held line bits
        self.state = "data"

    def _emit(self, bits) -> None:
        if self.state != 'data':
            return
        if self._rrp:
            self._rrp.emit(bits)
            return
        if self._holds_rx():
            self._retrain_rx_hold.extend(bits)
            return
        data = self.v42_rx_bits(bits)
        if data:
            self._out += data

    def _emit_run(self, bits, group: int) -> None:
        """_emit for every ``group`` of these bits, one symbol's."""
        at = 0
        if self.state == 'data' and not self._rrp and self._holds_rx():
            self._retrain_rx_hold.extend(bits)
            return
        while at < len(bits):
            count, data = 0, b""
            if self.state == 'data' and not self._rrp and not self._holds_rx():
                count, data = self.v42_rx_run(bits, at, group)
                if data:
                    self._out += data
            if not count:
                count = group
                self._emit(bits[at:at + group])
            at += count

    # -- echo canceller training ---------------------------------------------------------
    def _echo_search_lags(self) -> int:
        """How far back (T/2 samples) the echo search looks: 1500 (312 ms) for a near echo, and, once the round trip
        is measured (V.32 5.4.2), out to it plus its resolution and the path's worst arrival gap. A far modem on an
        analogue line returns our signal from its hybrid about a round trip later. Line simulator 2026-12-02, V.56bis
        9a and 11a: echo at 700 and 1180 ms, never found by the 312 ms search; the caller's receive was 10-15x noisier
        once it transmitted and settled at 7200, and at 12000 with the far echo cancelled."""
        near = 1500
        rtd = self._round_trip_samples()
        if not rtd:
            return near
        meas = getattr(self, "call_measurements", None)
        gap = getattr(meas, "max_gap", 0.0) or 0.0
        return max(near, int((rtd / self.fs + 2 * 50 / BAUD + gap) * 2 * BAUD))

    def _echo_follow_span(self) -> int:
        """How far (T/2 samples) either side of the echo follow() looks: twice the worst arrival gap this call's path
        has shown, at least four tap windows; 125 ms until the path is measured (six 20 ms packets each way)."""
        meas = getattr(self, "call_measurements", None)
        gap = (meas.max_gap or 0.0) if meas is not None and meas.packets >= 2 else 0.125 / 2
        return max(4 * self.ec.L, int(2 * gap * 2 * BAUD))

    def _echo_step(self) -> None:
        if not self.use_echo or not self._tx_started:
            return
        if self._echo_state == "done":
            if self._echo_search is not None:
                self._echo_check()
            return
        elapsed = (self._txn - self._tx_tm0) / self.fs
        if self._echo_state == "idle" and elapsed > (self.tx.s_length + 16) / BAUD + 0.1:
            self._echo_search = {"tx": [], "rx": [], "tx0": self._tx_out, "rx0": self.ubase + len(self.u),
                                 "lags": self._echo_search_lags()}
            self._echo_state = "collect"
        elif self._echo_state == "collect":
            search = self._echo_search
            tx, rx, want = search["tx"], search["rx"], ECHO_SEARCH + search["lags"]
            alone = self._rx_mode in ("wait_resume", "wait_caller")     # the far end is silent until it answers
            if search.get("again") and alone:
                return
            if len(rx) < want or len(tx) < want:
                return
            import numpy as np
            silent = np.abs(np.asarray(rx)) < DIGITAL_SILENCE
            if len(rx) - np.count_nonzero(silent) < ECHO_SEARCH and len(rx) < 2 * want:
                return                                  # audio was lost, or there is no echo: listen on
            # the two arrays start at different absolute output indices
            found, offset = find_echo_delay(tx, rx, search["lags"]), search["rx0"] - search["tx0"]
            if found is not None:
                lag = found[0] + offset
                # taps centred on the peak: a far echo has come through the trunk's and the far hybrid's
                # filters and spreads both sides of it
                self.ec.configure(max(0, lag - self.ec.L // 2))
                # on what we recorded: the canceller holds what we sent
                if self.ec.fit(rx, search["rx0"]) < ECHO_ALONE:
                    found = None
            if found is None:
                self.ec.enabled = False
                self._echo_detected_delay = None
                if not search.get("again"):
                    self._ev("echo: none detected")
                if alone and silent.any():
                    # Audio was lost, and with it perhaps our echo. As long as the far end is silent there is more of it
                    # to hear: look once more, in all of it, when it is not.
                    search["again"] = True
                    return
            else:
                self._echo_detected_delay = lag
                self._ev(f"echo: delay {lag / (2 * BAUD) * 1000:.0f} ms ({found[1]:.0f} times chance)")
            self._echo_state = "done"
            search["check"] = [0, 0.0, 0.0]
            if not alone:
                self._echo_search = None

    def _echo_check(self) -> None:
        """While the far end is silent all we hear is our echo: does the canceller take it off? If not, look for it again
        in what came since the last check, as far back as we have sent. S sounds the same at many delays, and the
        path may have grown since its round trip was measured: an echo at 791 ms was taken for one at 645 ms and 14400
        decoded garbage under all of it (Stellar Darkness, 2026-12-27)."""
        search = self._echo_search
        if self._rx_mode not in ("wait_resume", "wait_caller"):
            self._echo_search = None
            return
        heard, before, after = search["check"]
        if heard < ECHO_SEARCH:
            return
        search["check"] = [0, 0.0, 0.0]
        since, search["checked"] = search.get("checked", max(0, len(search["rx"]) - ECHO_SEARCH)), len(search["rx"])
        if after <= ECHO_ALONE * before:
            return
        rx, first = search["rx"], search["rx0"] + since
        found = find_echo_delay(search["tx"], [0j] * since + rx[since:], len(rx) - ECHO_SEARCH)
        if found is None:
            return
        lag = found[0] + search["rx0"] - search["tx0"]
        again = copy.copy(self.ec)
        again._raw = deque(maxlen=again._raw.maxlen)
        again.configure(max(0, lag - again.L // 2))
        if again.fit(rx[since:], first) < ECHO_ALONE:
            return
        self.ec, self._echo_detected_delay = again, lag
        self._ev(f"echo: not cancelled, looked for again: delay {lag / (2 * BAUD) * 1000:.0f} ms "
                 f"({found[1]:.0f} times chance)")


class _AsyncDeframer:
    """Incremental async framing: start 0, 8 data LSB first, stop 1; idle ones.

    Starts unarmed: a start bit counts only after a full character time of idle marks (IDLE_TO_ARM ones), as an
    async receiver does on a line it has just joined. The first symbols of data mode are the trellis decoder's
    start-up (its paths have not yet converged), and framing them made junk characters ('?' x8 at the start of a
    V.32 call over a 100 ms round trip in the line-simulator sweep, 2026-11-26)."""

    IDLE_TO_ARM = 10

    def __init__(self):
        self.buf: list[int] = []
        self.armed = False
        self._ones = 0

    def push(self, bits) -> bytes:
        b = self.buf
        if not self.armed:
            for k, bit in enumerate(bits):
                self._ones = self._ones + 1 if bit else 0
                if self._ones >= self.IDLE_TO_ARM:
                    self.armed = True
                    bits = list(bits)[k + 1:]
                    break
            else:
                return b""
        b += bits
        out = bytearray()
        i = 0
        while i + 10 <= len(b):
            if b[i] == 0 and b[i + 9] == 1:
                out.append(sum(b[i + 1 + j] << j for j in range(8)))
                i += 10
            else:
                i += 1
        del b[:i]
        return bytes(out)
