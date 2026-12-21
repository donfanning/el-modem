"""Far-echo canceller for V.34: removes the echo of our own transmission that a far-end hybrid returns.

A V.34 modem shares the band with its own transmit, so on a line with a 2-wire far end (a hybrid at the far
office) our own signal comes back about one round trip later, attenuated by the trans-hybrid loss. Without a
canceller that echo is noise to our receiver: on V.56bis 1c it held our receive rate to 19200, and with a 20 dB
hybrid on a long round trip it cost the short signalling events (MP, E, B1) outright.

How it learns the echo path, with no knob that depends on the line:

* It keeps every sample we transmitted (``push_tx``) and every raw sample received (``process``), each on its own
  counter; the echo of transmit sample k arrives at receive sample k + D.
* While only our own probe can come back (our L1/L2, the far end silent), ``train`` fits the path by least squares.
  L1/L2 repeat every 160 samples, so a fit on them alone cannot tell D from D +- 160: the window therefore includes
  the L1 -> L2 step (L2 is 6 dB below L1), and of the delays the correlation allows, the one whose fit leaves the
  least residual is taken. The canceller only switches on when that fit removes at least ``MIN_ERLE_DB`` of the
  echo window's power; with no echo worth cancelling it stays out of the way.
* From then on ``process`` subtracts the modelled echo from every received block, and keeps checking where the
  echo is: a VoIP-attached modem's transmit and receive counters can slip against each other mid-call (a transmit
  stall, a playout adjustment), which moves the echo on our counters while the path itself is unchanged. Every
  ``TRACK_EVERY`` samples, while our transmit is broadband (scrambled data or TRN, not a tone or S, which could
  correlate with the far end's), the modelled echo of that block is correlated with what arrived over
  +-``TRACK_RANGE``, and the last ``TRACK_BLOCKS`` blocks' correlations are kept. The echo is moved only when,
  over the last 4, 8, 16 or all of them, another offset stands ``Z_MOVE`` noise widths above the rest and
  ``Z_GAP`` above where the echo is now; the noise width is measured from the correlation at every other
  offset, so it follows how loud the far end is against our echo. Live, the far end's data stood about 33 dB
  above our echo: a half-second check is then noise, two overlapping checks share that noise, and the old
  rule (a better offset seen twice) moved the canceller where no echo was, doubling the echo instead of
  removing it (dialup.world B1s at NMSE 0.002 right after "echo moved"; on the line the echo had not moved).
  A clear slip with a quiet far end is followed within a few blocks; against a loud far end the evidence
  takes longer to build, and until it does the canceller stays where training put it. An estimate that
  matches nothing puts it in bypass until it matches again. The path is not adapted during
  the call: our transmit and receive run on one clock, so the echo path does not drift, and every retrain trains
  it afresh on its own probe. During data, a parallel short search scores the reduction in residual
  power over progressively longer packet suffixes. It can repair samples that are still waiting
  in the connected-rate lookahead before a delay step corrupts decision feedback. Continuous adaptation is available (``mu``) but off: in phase 3 both modems send
  narrowband S at nearly the same frequency, the far signal correlates with ours over any short block, and the
  update learns to cancel part of the far end (live in the simulator: caller B1 30 dB static, 14 dB adapting).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FS = 8000
MIN_ERLE_DB = 6.0
RIDGE = 1e-6                       # Tikhonov weight, relative to the mean regressor energy (only numerical: a
                                   # stronger one stops the compact path interpolating between the probe's tones)
TRACK_EVERY = 2000                 # receive samples per echo-position block
TRACK_BLOCKS = 24                  # blocks of evidence kept (6 s)
TRACK_SPANS = (4, 5, 6, 7, 8, 10, 12, 14, 16, 20, TRACK_BLOCKS)   # the latest blocks tested together: a fresh slip shows in the short
                                   # spans first, a weak echo under a loud far end only in the long ones
Z_MOVE = 6.0                       # noise widths a new offset must stand above the rest (1281 offsets:
                                   # chance alone reaches this about once in 10^6 tests)
Z_GAP = 4.0                        # noise widths it must stand above the offset in use
BYPASS_BLOCKS = 8                   # blocks before an estimate that matches nothing is bypassed
MATCH = (0.5, 2.0)                  # strength of the echo at a new place, as a share of the fitted one: a moved echo
                                   # keeps its size. Short spans cannot place a weak echo at all, and what passes the
                                   # noise test there is something else (a "move" of 18 times the echo lost B1)
MIN_SPREAD = 0.2                    # see broadband
TRACK_RANGE = 640                  # +-80 ms of counter slip followed
KNOWN_BLOCKS = 32                  # residual batches kept while the far end's signal is known (track_known)
PERIOD = 160                       # L1/L2 repeat every 20 ms


EVENT_SIDE = 2 * PERIOD              # received samples needed on each side of the probe's level step to place it

CUT_SIDE = PERIOD                    # after a cut, delays searched on both sides of the best one before it is believed:
                                     # on the way to the echo the fit already rises, and the last delays tried look best

TONES_HZ = (1200.0, 2400.0)        # tones B and A: all the far end may send during our probe, and both are
                                   # frequencies the probe leaves out


NOTCH_WARM = 400                   # samples run through the notches before the part that is used


def broadband(u) -> bool:
    """Whether our transmit ``u`` can place an echo: data or TRN, not silence, a tone, S or the probe.

    What counts is how many frequencies share the power. A flatness over the whole 0-4 kHz band also drops for a
    signal that is merely narrower than the band: 2400-baud data reads 0.03 there, below any limit that rejects the
    probe, and an echo was never followed at that rate. The share of bins in use is 0.29-0.34 for 2400-baud data,
    0.39-0.48 at 3429, and at most 0.14 for silence, tones, S, the probe and windows that hold part of them."""
    spec = np.abs(np.fft.rfft(u * np.hanning(len(u)))) ** 2
    total = float(spec.sum())
    return total > 0 and total ** 2 > MIN_SPREAD * len(spec) * float(np.dot(spec, spec))


def _notch(x) -> np.ndarray:
    """The same zero-state two-biquad notch, evaluated by FFT convolution.

    At radius .985 the impulse tail after 4096 samples is below 2e-27.
    Zero padding prevents circular wrap; truncation is far below float64
    rounding on modem PCM. This keeps Python per-sample work off startup RX.
    """
    y = np.asarray(x, dtype=np.float64)
    if not len(y):
        return y
    kernels = _notch_kernels()
    size = 1 << (len(y) + 2 * (len(kernels[0]) - 1) - 1).bit_length()
    spectrum = np.fft.rfft(y, size)
    for h in kernels:
        spectrum *= np.fft.rfft(h, size)
    return np.fft.irfft(spectrum, size)[:len(y)][NOTCH_WARM:]


from functools import lru_cache


@lru_cache(maxsize=1)
def _notch_kernels():
    kernels = []
    for f in TONES_HZ:
        w0, r = 2 * math.pi * f / FS, 0.985
        b1, a1, a2 = -2 * math.cos(w0), -2 * r * math.cos(w0), r * r
        g = (1 + a1 + a2) / (2 + b1)
        h = np.zeros(4096)
        h[0] = g
        h[1] = g * b1 - a1 * h[0]
        h[2] = g - a1 * h[1] - a2 * h[0]
        for i in range(3, len(h)):
            h[i] = -a1 * h[i - 1] - a2 * h[i - 2]
        h.flags.writeable = False
        kernels.append(h)
    return tuple(kernels)


class _History:
    """Samples on an absolute counter, appended in blocks; keeps at least the last ``keep`` (amortised O(1))."""

    def __init__(self, keep: int):
        self.keep = keep
        self.buf = np.zeros(4 * keep)
        self.n = 0                          # samples held
        self.base = 0                       # absolute index of buf[0]

    @property
    def end(self):
        return self.base + self.n

    def append(self, x) -> None:
        if self.n + len(x) > len(self.buf):
            drop = max(0, self.n - self.keep)
            self.buf[:self.n - drop] = self.buf[drop:self.n]
            self.n -= drop
            self.base += drop
            if self.n + len(x) > len(self.buf):
                self.buf = np.concatenate([self.buf[:self.n], np.zeros(self.n + 2 * len(x))])
        self.buf[self.n:self.n + len(x)] = x
        self.n += len(x)

    def restart(self, at: int) -> None:
        self.n, self.base = 0, at

    def segment(self, lo: int, hi: int) -> np.ndarray:
        out = np.zeros(max(0, hi - lo))
        a, b = max(lo, self.base), min(hi, self.end)
        if a < b:
            out[a - lo:b - lo] = self.buf[a - self.base:b - self.base]
        return out


class FarEchoCanceller:
    def __init__(self, taps: int = 128, pre: int = 24, keep_s: float = 12.0, mu: float = 0.0):
        _notch_kernels()  # prepare once when the core starts, outside INFO1c
        self.L = int(taps)
        self.pre = int(pre)                 # taps before the correlation peak (the path's leading edge)
        self.keep = int(keep_s * FS)
        self.mu = float(mu)
        self.w = np.zeros(self.L)
        self.d0 = 0                         # receive n's newest tap is transmit n - d0
        self.enabled = False
        self._tx = _History(self.keep)
        self._rx = _History(self.keep)
        self.erle_db = 0.0
        self.trainings = 0
        self.log = None                     # callable(str) for the modem's event log
        self.bypass = False                 # enabled, but the estimate matches nothing: leave the signal alone
        self._next_check = None
        self._blocks = []                   # [(correlation, energy)] per tracked block, relative to d0
        self._recent = deque()
        self._known = deque(maxlen=KNOWN_BLOCKS)     # (d0, correlation, first and end valid index)
        self.moves = 0
        self.held_blocks = 0

    # -- history ---------------------------------------------------------------------------------------------
    def push_tx(self, samples) -> None:
        self._tx.append(np.asarray(samples, dtype=np.float64))

    def tx_segment(self, lo: int, hi: int) -> np.ndarray:
        """Transmit samples lo..hi-1 (zeros where we have none)."""
        return self._tx.segment(lo, hi)

    def rx_segment(self, lo: int, hi: int) -> np.ndarray:
        """Raw received samples lo..hi-1 (zeros where we have none)."""
        return self._rx.segment(lo, hi)

    def _regressors(self, n0: int, n: int, d0: int) -> np.ndarray:
        """Rows for receive samples n0..n0+n-1: transmit n-d0, n-d0-1, ... (newest first)."""
        seg = self.tx_segment(n0 - d0 - self.L + 1, n0 - d0 + n)
        return sliding_window_view(seg, self.L)[:, ::-1]

    # -- learning the path -----------------------------------------------------------------------------------
    def train(self, rx_lo: int, rx_hi: int, d_lo: int, d_hi: int, tx_span: tuple | None = None,
              event_tx: int | None = None) -> dict:
        """Synchronous adapter for callers without cooperative scheduling."""
        steps = self.train_steps(rx_lo, rx_hi, d_lo, d_hi, tx_span, event_tx)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def train_steps(self, rx_lo: int, rx_hi: int, d_lo: int, d_hi: int, tx_span: tuple | None = None,
              event_tx: int | None = None, should_stop=None) -> dict:
        """Fit the echo path on raw receive samples within rx_lo..rx_hi-1 (only our own echo there), for an echo
        delay between d_lo and d_hi, from our transmitted probe ``tx_span`` = (first, end) on the transmit counter.
        Switches the canceller on when the fit is worth having. Returns what was found, for the log.

        A periodic probe cannot place the path: any ``rank`` contiguous taps reproduce its tones, wherever they
        sit, and every delay fits the steady part equally well. Only the echo of a non-periodic event --
        ``event_tx``, the L1 -> L2 step -- shows where the path is, so the delay is the one whose fit best explains
        the rows around that event (a grid over the range, then refined), and the final fit at that delay is
        robust to anything the far end starts sending in the window.

        A delay counts only with ``EVENT_SIDE`` samples received on both sides of where it puts the event: with one
        side missing, only steady tone is scored and any delay fits. ``d_lo``..``d_hi`` is where the search starts,
        not a limit. While the best delay lies within ``EVENT_SIDE`` of an end, the search goes on past that end as
        far as the received samples reach (an echo can move further from the round-trip estimate than expected).
        The echo is not located, and the canceller stays off, when the best delay is still at the end of
        what was searched, or when the rows around it are explained better by L2 going on steadily, with no event:
        neither test needs a threshold. They catch the wrong delays seen so far; they do not prove a delay right."""
        t0, t1 = tx_span if tx_span is not None else (self._tx.base, self._tx.end)
        t0, t1 = int(t0), int(t1)
        ev = int(event_tx) if event_tx is not None else None
        P = PERIOD
        self.enabled = False                                         # an earlier fit does not outlive a new attempt
        if rx_hi - rx_lo < 4 * self.L or d_hi < d_lo or t1 - t0 < 4 * self.L:
            return {"enabled": self.enabled, "why": f"window too short (rx {rx_lo}..{rx_hi}, tx {t0}..{t1})"}
        w_lo, w_hi = d_lo, d_hi                                      # the widest range the search may reach
        if ev is not None:
            first_d, last_d = rx_lo + EVENT_SIDE - ev, rx_hi - EVENT_SIDE - ev
            w_lo, w_hi = max(first_d, d_lo - (d_hi - d_lo)), min(last_d, d_hi + (d_hi - d_lo))
            d_lo, d_hi = max(d_lo, w_lo), min(d_hi, w_hi)
            if d_hi < d_lo:
                return {"enabled": self.enabled, "why": f"probe step not inside the window (rx {rx_lo}..{rx_hi})"}
        rxn = _notch(self.rx_segment(rx_lo - NOTCH_WARM, rx_hi))     # rxn[i] <-> receive rx_lo + i
        yield {"step": "receive-notch"}
        # every row any candidate can use, built once: row j's newest tap is transmit base + L - 1 + j
        base = rx_lo - (w_hi - self.pre) - self.L + 1
        end = rx_hi - (w_lo - self.pre)
        raw_tx = self.tx_segment(base, end)
        x_all = sliding_window_view(_notch(self.tx_segment(base - NOTCH_WARM, end)), self.L)[:, ::-1]

        yield {"step": "transmit-notch"}

        def design(d, lo, hi, cols=None):
            j0 = lo - (d - self.pre) - base - self.L + 1
            X = x_all[j0:j0 + hi - lo]
            return (X if cols is None else cols[j0:j0 + hi - lo]), rxn[lo - rx_lo:hi - rx_lo]

        def rows(d, around_event):
            d0 = d - self.pre
            lo, hi = max(rx_lo, t0 + d0 + self.L - 1), min(rx_hi, t1 + d0)
            if around_event and ev is not None:
                e = ev + d
                lo, hi = max(lo, e - 6 * P), min(hi, e + 6 * P)
            return lo, hi

        sub = None
        lo, hi = rows(d_lo, False)
        if ev is not None:
            lo = max(lo, ev + d_lo - self.pre + self.L)              # L2 alone: the step would raise the rank
        if hi - lo < 4 * self.L or not np.any(rxn):
            return {"enabled": self.enabled, "why": f"window too short (rx {rx_lo}..{rx_hi})"}
        j0 = lo - (d_lo - self.pre) - base - self.L + 1
        X = sliding_window_view(raw_tx, self.L)[:, ::-1][j0:j0 + hi - lo]
        # A probe is a few dozen tones: it determines only as many taps as it has degrees of freedom (two per
        # tone) -- where the eigenvalues fall off a cliff, 42 for the 21-tone L2. Fit that many contiguous taps
        # (a compact path, smooth between the tones) and leave the rest at zero for the tracker.
        gram = np.zeros((self.L,self.L))
        for start in range(0,len(X),256):
            block = np.ascontiguousarray(X[start:start+256])
            gram += block.T @ block
            yield {"step": "rank-gram"}
        evs = np.sort(np.linalg.eigvalsh(gram))[::-1]
        yield {"step": "rank-spectrum"}
        evs = evs[evs > 1e-10 * evs[0]]
        gaps = np.log10(evs[:-1]) - np.log10(evs[1:])
        rank = int(np.argmax(gaps)) + 1 if len(gaps) and gaps.max() >= 1.0 else len(evs)
        n = max(8, min(self.L, rank))
        first = max(0, min(self.L - n, self.pre - n // 4))
        sub = slice(first, first + n)
        xs_all = np.empty((len(x_all),n))
        for start in range(0,len(x_all),256):
            xs_all[start:start+256] = x_all[start:start+256,sub]
            yield {"step": "echo-design"}

        def solve(Xs, r):
            A = Xs.T @ Xs
            return np.linalg.solve(A + RIDGE * np.trace(A) / A.shape[0] * np.eye(A.shape[0]), Xs.T @ r)

        def event_score(d):
            lo, hi = rows(d, True)
            if hi - lo < 2 * n:
                return -99.0
            Xs, r = design(d, lo, hi, xs_all)
            e = (r - Xs @ solve(Xs, r)) ** 2
            if ev is not None:
                a, b = max(0, ev + d - lo - 2 * P), min(len(r), ev + d - lo + 2 * P)
                e, r = e[a:b], r[a:b]
            return 10 * math.log10(max(float(np.mean(r ** 2)), 1e-12) / max(float(np.mean(e)), 1e-12))

        def has_event(d):
            """Do the rows around the event fit our probe's step at ``d`` better than L2 repeated, without one?"""
            lo, hi = rows(d, True)
            at = ev + d
            steady = at - self.pre + self.L                          # the first row that holds only L2
            if hi - lo < 2 * n or steady + P > hi:
                return False, None, None
            X, r = design(d, lo, hi, xs_all)
            k = np.arange(lo, hi)
            Y = X[np.where(k < steady, steady + (k - steady) % P, k) - lo]
            near = slice(max(0, at - EVENT_SIDE - lo), at + EVENT_SIDE - lo)
            step, level = (float(np.mean((r - M @ solve(M, r))[near] ** 2)) for M in (X, Y))
            return step < level, step, level

        coarse_scores = []
        candidates, stopped, coarse_cut = deque(range(d_lo, d_hi + 1, 16)), False, False
        s_lo, s_hi = d_lo, d_lo                                      # searched so far
        while candidates:
            if coarse_scores and should_stop is not None and should_stop():
                stopped = coarse_cut = True
                break
            candidate = candidates.popleft()
            score = event_score(candidate)
            coarse_scores.append((score, candidate))
            s_lo, s_hi = min(s_lo, candidate), max(s_hi, candidate)
            yield {"step": "coarse-delay", "delay": candidate, "score": score}
            if not candidates and ev is not None:
                best = max(coarse_scores, key=lambda item: item[0])[1]
                if best - s_lo < EVENT_SIDE and s_lo - 16 >= w_lo:
                    candidates.append(s_lo - 16)
                elif s_hi - best < EVENT_SIDE and s_hi + 16 <= w_hi:
                    candidates.append(s_hi + 16)
        # max(key=...) keeps the first candidate on ties.
        coarse = max(coarse_scores, key=lambda item: item[0])[1]
        # Every placement whose taps cover the whole path explains the event equally well (a plateau as wide as
        # the slack); take the middle of it, so the path sits well inside the taps rather than at an edge.
        fine = []
        for candidate in range(max(s_lo, coarse - 32), min(s_hi, coarse + 32) + 1, 2):
            if should_stop is not None and should_stop():
                stopped, fine = True, []                             # part of the scan may lack the peak: keep coarse
                break
            score = event_score(candidate)
            fine.append((score, candidate))
            yield {"step": "fine-delay", "delay": candidate, "score": score}
        if not fine:
            fine = [(event_score(coarse), coarse)]
        top = max(f for f, _ in fine)
        plateau = [x for f, x in fine if f >= top - 0.5]
        d = plateau[len(plateau) // 2]
        lo, hi = rows(d, False)
        Xs, r = design(d, lo, hi, xs_all)
        keep = np.ones(len(r), dtype=bool)
        for _ in range(2):
            # whatever the far end starts sending inside the window (a tone's onset, a reversal, a burst) is not
            # our echo: blocks the fit cannot explain are left out and the fit is redone
            indices = np.flatnonzero(keep)
            normal, rhs = np.zeros((n,n)), np.zeros(n)
            for start in range(0,len(indices),256):
                selected = indices[start:start+256]
                block, target = Xs[selected], r[selected]
                normal += block.T @ block
                rhs += block.T @ target
                yield {"step": "robust-normal"}
            ws = np.linalg.solve(normal + RIDGE*np.trace(normal)/n*np.eye(n),rhs)
            err = (r - Xs @ ws) ** 2
            yield {"step": "robust-fit"}
            nb = len(r) // P
            blk = err[:nb * P].reshape(nb, P).mean(axis=1)
            ok = blk <= 3.0 * np.median(blk)
            if ok.sum() < max(4, nb // 2):
                break
            keep = np.zeros(len(r), dtype=bool)
            keep[:nb * P] = np.repeat(ok, P)
        p_in = float(np.mean(r[keep] ** 2))
        erle = 10 * math.log10(max(p_in, 1e-12) / max(float(np.mean(err[keep])), 1e-12))
        self.trainings += 1
        w = np.zeros(self.L)
        w[sub] = ws
        why, event = None, {}
        if ev is not None:
            seen, with_step, steady_only = has_event(d)
            event = {"event_rx": ev + d, "step_error": with_step and round(with_step, 1),
                     "steady_error": steady_only and round(steady_only, 1)}
            if plateau[0] <= s_lo or plateau[-1] >= s_hi - (s_hi - s_lo) % 2:
                why = "best delay at the end of the search"
            elif coarse_cut and min(s_hi - d, d - s_lo) < CUT_SIDE:          # either side may be unfinished
                why = "search cut too close to the best delay"
            elif not seen:
                why = "probe step not seen at the best delay"
        info = {"delay": d, "path_peak": d - self.pre + int(np.argmax(np.abs(w))), "erle_db": round(erle, 1), "event_fit_db": round(event_score(d), 1), "taps_fitted": n,
                "rows": int(keep.sum()), "echo_power": round(p_in, 1)}
        info["searched"] = (s_lo, s_hi)
        info.update(event)
        if stopped:
            info["stopped"] = "out of time"
        if why is not None:
            info["why"] = why
        elif erle >= MIN_ERLE_DB:
            self.w, self.d0, self.enabled, self.erle_db = w, d - self.pre, True, erle
            self.bypass, self._blocks, self._next_check = False, [], None
        info["enabled"] = self.enabled
        return info

    def residual(self, lo: int, hi: int) -> np.ndarray:
        """Raw receive lo..hi-1 less the modelled echo (no adaptation): what the receiver is left with."""
        r = self.rx_segment(lo, hi)
        if not self.enabled or not len(r):
            return r
        return r - self._regressors(lo, len(r), self.d0) @ self.w

    # -- following the echo ------------------------------------------------------------------------------------
    def _track_data(self, x, n0, engine):
        """Search recent packet suffixes, stopping at the first supported delay.

        A candidate must explain more received power than both the current
        filter and no cancellation. Estimate the correlation noise floor
        across lags, so weak echoes need more evidence.
        """
        end = n0 + len(x)
        R = TRACK_RANGE
        u = self.tx_segment(n0 - self.d0 - R - self.L + 1, end - self.d0 + R)
        y = np.convolve(u, self.w, 'valid')
        c = np.correlate(y, x, 'valid')
        e = np.r_[0., np.cumsum(y*y)]
        energy = e[len(x):] - e[:-len(x)]
        self._recent.append((n0, c, energy))
        while self._recent and self._recent[0][0] < end - TRACK_EVERY:
            self._recent.popleft()
        C, E = np.zeros_like(c), np.zeros_like(c)
        for count, (start, corr, en) in enumerate(reversed(self._recent), 1):
            C += corr
            E += en
            if count & (count - 1):
                continue
            # Only complete TX windows count. Zero padding beyond the TX
            # cursor would depress the noise estimate on short RTTs.
            left = max(0, self._tx.base - start + self.d0 + R + self.L - 1)
            right = min(len(C), self._tx.end - end + self.d0 + R + 1)
            if not left <= R < right:
                continue
            valid = C[left:right]
            improvement = 2*C - E
            m = left + int(np.argmax(improvement[left:right]))
            shift = R - m
            if abs(shift) <= 2 or improvement[m] <= max(0., improvement[R]):
                continue
            # The noise of a correlation grows with the transmit behind it. Compare the offsets per root energy: when
            # part of the searched transmit is silent (our own retrain, a turnaround), its offsets have next to no
            # noise and would pass for the floor of the others (Level 29 2026-12-16: 475 and 288 samples, both false,
            # at 7 sigma that way and under 3 this way). Offsets with no transmit to speak of say nothing at all.
            en = E[left:right]
            heard = en > 1e-3 * float(en.max())
            if not (heard[m-left] and heard[R-left]):
                continue
            score = valid[heard] / np.sqrt(en[heard])
            med = np.median(score)
            sigma = 1.4826 * np.median(abs(score - med))
            there, here = C[m] / np.sqrt(E[m]), C[R] / np.sqrt(E[R])
            if (sigma <= 0 or there-med < Z_MOVE*sigma or there-here < Z_GAP*sigma
                    or not MATCH[0]*E[m] <= C[m] <= MATCH[1]*E[m]):
                continue
            # Locate the step over all retained contiguous evidence. Only
            # revise pending audio inside the existing data lookahead.
            start = max(self._recent[0][0], self._tx.base + self.d0 + max(shift, 0) + self.L - 1)
            wave = self.tx_segment(start - self.d0 - self.L + 1, end - self.d0)
            if not broadband(wave):
                continue
            raw = self.rx_segment(start, end)
            old = self._regressors(start, len(raw), self.d0) @ self.w
            new = self._regressors(start, len(raw), self.d0+shift) @ self.w
            delta = (raw-old)**2 - (raw-new)**2
            edge = int(np.argmax(np.cumsum(delta[::-1]))) + 1
            boundary = end - edge
            repaired = self._repair_pending(engine, n0, boundary, raw, old, new, start)
            self.d0 += shift
            self.moves += 1
            self._next_check = end + TRACK_EVERY
            self._blocks.clear()
            self._recent.clear()
            self._say(f"far-echo canceller: data echo moved {shift:+d} samples at RX {end}, "
                      f"residual power {np.mean((raw-old)[-edge:]**2):.1f} -> "
                      f"{np.mean((raw-new)[-edge:]**2):.1f} over {edge} samples, "
                      f"estimated detection latency {edge} samples, repaired {repaired}")
            return boundary, old[-len(x):]

    def track_known(self, r, n0: int) -> int:
        """Find a moved echo from the error of symbols the receiver can decide (an 11.6 exchange's, or data).

        ``r`` is the receiver's decision error projected back through its equalizer to receive samples n0...: the far
        end is gone from it, so what correlates with our own transmit is echo the canceller missed. Against the raw
        signal the same evidence takes seconds, longer than an exchange lasts: TuxedoCat and Party Bowl (2026-12)
        moved the echo by 560 and 239 samples just before one, the canceller added the echo a second time at the old
        place, and B1 failed at NMSE 0.0022 and 0.0105 (0.0003 and 0.0007 with the delay right). The same
        significance rule as ``_track``, and one more sign of a real move: the canceller subtracts an echo that is no
        longer at the old place, so the correlation there is as negative as it is positive at the new one (at least
        half, for noise; wrong decisions shrink both alike). Shifts within the length of the fitted path are left to
        ``_track``: there the remainder of an imperfect fit looks the same (Diamond Mine 2026-12-15: +24 samples at
        6.1 sigma, and back). Returns the shift applied, 0 for none."""
        if not self.enabled or not len(r):
            return 0
        R, n = TRACK_RANGE, len(r)
        u = self.tx_segment(n0 - self.d0 - R - self.L + 1, n0 + n - self.d0 + R)
        if not broadband(u):
            return 0                                    # silence, a tone or S: its correlation cannot be trusted
        c = np.correlate(np.convolve(u, self.w, "valid"), r, "valid")        # c[m]: offset R - m
        left = max(0, self._tx.base - n0 + self.d0 + R + self.L - 1)         # only offsets we have transmit for
        right = min(len(c), self._tx.end - (n0 + n) + self.d0 + R + 1)
        self._known.append((self.d0, c, left, right))
        path = np.flatnonzero(self.w)
        span = int(path[-1] - path[0]) + 1 if len(path) else self.L
        C, left, right = np.zeros_like(c), 0, len(c)
        for count, (d0, corr, lo, hi) in enumerate(reversed(self._known), 1):
            if d0 != self.d0:
                break                                   # measured against an earlier position
            C += corr
            left, right = max(left, lo), min(right, hi)
            if count & (count - 1):
                continue
            if not left <= R < right:
                break
            valid = C[left:right]
            med = float(np.median(valid))
            sigma = 1.4826 * float(np.median(np.abs(valid - med)))
            m = left + int(np.argmax(valid))
            shift = R - m
            if (sigma <= 0 or abs(shift) < span or C[m] - med < Z_MOVE * sigma or C[m] - C[R] < Z_GAP * sigma):
                continue
            if C[m] - med > -2 * (C[R] - med):
                continue
            self.d0 += shift
            self.moves += 1
            self.bypass = False
            self._recent.clear()
            self._known.clear()
            self._blocks = []
            self._say(f"far-echo canceller: echo moved {shift:+d} samples, found in the decision error of a known "
                      f"signal ({(C[m] - med) / sigma:.1f} sigma over {count} blocks); following")
            return shift
        return 0

    @staticmethod
    def _repair_pending(engine, n0, boundary, raw, old, new, start):
        eq = engine._p4rcv.eq
        guard = max(0, eq._filter_future - 40)
        count = min(n0 - boundary, guard, len(engine._rx))
        if count <= 0:
            return 0
        pending = engine._rx[-count:]
        section = slice(n0 - count - start, n0 - start)
        if not np.allclose(pending, raw[section] - old[section]):
            return 0
        pending[:] = raw[section] - new[section]
        R = eq.R
        if hasattr(R, '_bb_input_len'):
            R._bb_input_len = max(0, R._bb_input_len - count)
        return count

    def _track(self, end: int) -> None:
        n1, R, L = end - TRACK_EVERY, TRACK_RANGE, self.L
        lo_tx = n1 - self.d0 - R - L + 1
        u = self.tx_segment(lo_tx, end - self.d0 + R)
        if not np.any(u):
            return
        if not broadband(u):
            return                          # a tone, S or the probe: its correlation cannot be trusted
        x = self.rx_segment(n1, end)
        if not np.any(x):
            return                          # lost audio: no evidence either way
        y = np.convolve(u, self.w)[L - 1:len(u)]                    # y[k]: estimate with newest tap lo_tx + L - 1 + k
        c = np.correlate(y, x, mode="valid")                        # c[m]: offset R - m
        e = np.cumsum(np.concatenate([[0.0], y ** 2]))
        en = e[len(x):len(x) + len(c)] - e[:len(c)]
        self._blocks.append((c, en, float(np.dot(x, x))))
        del self._blocks[:-TRACK_BLOCKS]
        full = None
        for k in TRACK_SPANS:
            if len(self._blocks) < k:
                break
            C = sum(b[0] for b in self._blocks[-k:])
            E = sum(b[1] for b in self._blocks[-k:])
            rho = C / np.maximum(E, 1e-9)
            med = float(np.median(rho))
            sig = 1.4826 * float(np.median(np.abs(rho - med))) + 1e-12
            m = int(np.argmax(rho))
            shift, best, here = R - m, float(rho[m]), float(rho[R])
            z, gap = (best - med) / sig, (best - here) / sig
            full = (best, shift, z, here, gap)
            if abs(shift) <= 2:
                if self.bypass and z >= Z_MOVE:
                    self.bypass = False
                    self._say(f"far-echo canceller: echo found again in place ({best:.2f}, {z:.0f} sigma); active")
                continue
            if z >= Z_MOVE and gap >= Z_GAP and MATCH[0] <= best <= MATCH[1]:
                self.d0 += shift
                self.moves += 1
                self.bypass = False
                self._recent.clear()
                self._blocks = []                                   # kept correlations are relative to the old d0
                self._say(f"far-echo canceller: echo moved {shift:+d} samples on our counters "
                          f"(match {here:.2f} -> {best:.2f}, {z:.1f} sigma over {k} blocks); following")
                return
        if full is not None and len(self._blocks) >= BYPASS_BLOCKS and not self.bypass:
            best, _, z, here, gap = full
            # nothing like it anywhere; or clearly somewhere else, and not at its strength (the path changed too)
            if best < 0.25 or (here < 0.25 and z >= Z_MOVE and gap >= Z_GAP and not MATCH[0] <= best <= MATCH[1]):
                self.bypass = True
                self._say(f"far-echo canceller: estimate matches nothing here ({here:.2f}, best {best:.2f}); bypassed")

    def time_to_find(self, seconds: float, nmse: float):
        """Seconds of evidence a search for a moved echo needs, or None when that is not what ails the receiver.

        Asked ``seconds`` into a stretch of bad reception at decision error ``nmse``. A moved echo says so before its
        new place stands out of the noise: our estimate, matched until then, is no longer in what arrives. It must
        also be able to do the damage: subtracted in the wrong place, the echo is there twice. How long the search
        takes follows from how far one block's correlation scatters."""
        k = int(seconds * FS / TRACK_EVERY)
        if not self.enabled or self.bypass or k < 2 or len(self._blocks) < k:
            return None
        blocks = self._blocks[-k:]
        C, E, power = (sum(b[i] for b in blocks) for i in range(3))
        here = float(E[TRACK_RANGE])
        if here <= 0 or 2 * here < 0.5 * nmse * power:
            return None
        rho = C / np.maximum(E, 1e-9)
        scatter = 1.4826 * float(np.median(np.abs(rho - np.median(rho))))
        if rho[TRACK_RANGE] > 0.5:
            return None                                             # still where it was
        return (Z_MOVE * scatter) ** 2 * k * TRACK_EVERY / FS

    def follow(self, shift: int, why: str) -> None:
        """Move the estimate by ``shift`` samples on evidence found elsewhere (the receiver's own, see pcm_slip)."""
        self.d0 += int(shift)
        self.moves += 1
        self.bypass = False
        self._recent.clear()
        self._known.clear()
        self._blocks = []
        self._say(f"far-echo canceller: echo moved {int(shift):+d} samples, {why}; following")

    def _say(self, text: str) -> None:
        if self.log is not None:
            self.log(text)

    # -- running ---------------------------------------------------------------------------------------------
    def process(self, x, n0: int, *, data=None) -> np.ndarray:
        """Receive block ``x`` starting at receive sample ``n0``: kept raw, returned with the echo removed."""
        x = np.asarray(x, dtype=np.float64)
        if n0 != self._rx.end:                                      # keep the raw history on the receive counter
            self._recent.clear()
            if n0 > self._rx.end:
                self._rx.append(np.zeros(n0 - self._rx.end))
            else:
                self._rx.restart(n0)
        self._rx.append(x)
        if not self.enabled or not len(x):
            return x
        end = n0 + len(x)
        change = None
        if data is not None and not self.bypass and np.any(x):
            change = self._track_data(x, n0, data)
        else:
            self._recent.clear()
        if self._next_check is None:
            self._next_check = end + TRACK_EVERY
        elif end >= self._next_check:
            self._next_check = end + TRACK_EVERY
            self._track(end)
        if self.bypass or not np.any(x):
            return x                        # an all-zero block is lost audio: leave it for the freeze guard
        X = self._regressors(n0, len(x), self.d0)
        est = X @ self.w
        pe, px = float(np.dot(est, est)), float(np.dot(x, x))
        if pe > 0.25 * px and float(np.dot(x, est)) < 0.5 * pe:
            # An estimate this large that is not in what arrived is not our echo: an estimate that big and right
            # would leave little else in the block, so it would correlate (x.est ~ est.est). Subtracting it would
            # bury the far end (live: our INFO1c modelled on top of the answerer's S); leave the block alone. Small
            # estimates are let through even when wrong: they cannot do that, and under double talk their per-block
            # correlation is too noisy to judge.
            self.held_blocks += 1
            return x
        if change is not None:
            boundary, old = change
            cut = max(0, boundary - n0)
            est[:cut] = old[:cut]
        e = x - est
        nrm = float(np.mean(np.einsum("ij,ij->i", X, X))) if self.mu else 0.0
        if nrm > 1e-3 * self.L:
            self.w += (self.mu / nrm) * (X.T @ e)
        return e
