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
  it afresh on its own probe. Continuous adaptation is available (``mu``) but off: in phase 3 both modems send
  narrowband S at nearly the same frequency, the far signal correlates with ours over any short block, and the
  update learns to cancel part of the far end (live in the simulator: caller B1 30 dB static, 14 dB adapting).
"""
from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FS = 8000
MIN_ERLE_DB = 6.0
RIDGE = 1e-6                       # Tikhonov weight, relative to the mean regressor energy (only numerical: a
                                   # stronger one stops the compact path interpolating between the probe's tones)
TRACK_EVERY = 2000                 # receive samples per echo-position block
TRACK_BLOCKS = 24                  # blocks of evidence kept (6 s)
TRACK_SPANS = (4, 8, 16, TRACK_BLOCKS)   # the latest blocks tested together: a fresh slip shows in the short
                                   # spans first, a weak echo under a loud far end only in the long ones
Z_MOVE = 6.0                       # noise widths a new offset must stand above the rest (1281 offsets:
                                   # chance alone reaches this about once in 10^6 tests)
Z_GAP = 4.0                        # noise widths it must stand above the offset in use
TRACK_RANGE = 640                  # +-80 ms of counter slip followed
PERIOD = 160                       # L1/L2 repeat every 20 ms


TONES_HZ = (1200.0, 2400.0)        # tones B and A: all the far end may send during our probe, and both are
                                   # frequencies the probe leaves out


NOTCH_WARM = 400                   # samples run through the notches before the part that is used


def _notch(x) -> np.ndarray:
    """Remove tones A and B with narrow biquad notches (pole radius 0.985: a probe tone 150 Hz away is barely
    touched), dropping the first NOTCH_WARM samples of start-up. Applied to both our transmit and the received
    signal, it leaves the echo path between them unchanged."""
    y = np.asarray(x, dtype=np.float64)
    for f in TONES_HZ:
        w0, r = 2 * math.pi * f / FS, 0.985
        b1, a1, a2 = -2 * math.cos(w0), -2 * r * math.cos(w0), r * r
        g = (1 + a1 + a2) / (2 + b1)                         # unity gain at DC
        out = np.empty_like(y)
        x1 = x2 = y1 = y2 = 0.0
        for i, v in enumerate(y.tolist()):
            o = g * (v + b1 * x1 + x2) - a1 * y1 - a2 * y2
            x2, x1, y2, y1 = x1, v, y1, o
            out[i] = o
        y = out
    return y[NOTCH_WARM:]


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
        """Fit the echo path on raw receive samples within rx_lo..rx_hi-1 (only our own echo there), for an echo
        delay between d_lo and d_hi, from our transmitted probe ``tx_span`` = (first, end) on the transmit counter.
        Switches the canceller on when the fit is worth having. Returns what was found, for the log.

        A periodic probe cannot place the path: any ``rank`` contiguous taps reproduce its tones, wherever they
        sit, and every delay fits the steady part equally well. Only the echo of a non-periodic event --
        ``event_tx``, the L1 -> L2 step -- shows where the path is, so the delay is the one whose fit best explains
        the rows around that event (a grid over the range, then refined), and the final fit at that delay is
        robust to anything the far end starts sending in the window."""
        t0, t1 = tx_span if tx_span is not None else (self._tx.base, self._tx.end)
        t0, t1 = int(t0), int(t1)
        ev = int(event_tx) if event_tx is not None else None
        P = PERIOD
        if rx_hi - rx_lo < 4 * self.L or d_hi < d_lo or t1 - t0 < 4 * self.L:
            return {"enabled": self.enabled, "why": f"window too short (rx {rx_lo}..{rx_hi}, tx {t0}..{t1})"}
        rxn = _notch(self.rx_segment(rx_lo - NOTCH_WARM, rx_hi))     # rxn[i] <-> receive rx_lo + i
        # every row any candidate can use, built once: row j's newest tap is transmit base + L - 1 + j
        base = rx_lo - (d_hi - self.pre) - self.L + 1
        end = rx_hi - (d_lo - self.pre)
        raw_tx = self.tx_segment(base, end)
        x_all = sliding_window_view(_notch(self.tx_segment(base - NOTCH_WARM, end)), self.L)[:, ::-1]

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
        if hi - lo < 4 * self.L or not np.any(rxn):
            return {"enabled": self.enabled, "why": f"window too short (rx {rx_lo}..{rx_hi})"}
        j0 = lo - (d_lo - self.pre) - base - self.L + 1
        X = sliding_window_view(raw_tx, self.L)[:, ::-1][j0:j0 + hi - lo]
        # A probe is a few dozen tones: it determines only as many taps as it has degrees of freedom (two per
        # tone) -- where the eigenvalues fall off a cliff, 42 for the 21-tone L2. Fit that many contiguous taps
        # (a compact path, smooth between the tones) and leave the rest at zero for the tracker.
        evs = np.sort(np.linalg.eigvalsh(X.T @ X))[::-1]
        evs = evs[evs > 1e-10 * evs[0]]
        gaps = np.log10(evs[:-1]) - np.log10(evs[1:])
        rank = int(np.argmax(gaps)) + 1 if len(gaps) and gaps.max() >= 1.0 else len(evs)
        n = max(8, min(self.L, rank))
        first = max(0, min(self.L - n, self.pre - n // 4))
        sub = slice(first, first + n)
        xs_all = np.ascontiguousarray(x_all[:, sub])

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

        coarse = max(range(d_lo, d_hi + 1, 16), key=event_score)
        # Every placement whose taps cover the whole path explains the event equally well (a plateau as wide as
        # the slack); take the middle of it, so the path sits well inside the taps rather than at an edge.
        fine = [(event_score(x), x) for x in range(max(d_lo, coarse - 32), min(d_hi, coarse + 32) + 1, 2)]
        top = max(f for f, _ in fine)
        plateau = [x for f, x in fine if f >= top - 0.5]
        d = plateau[len(plateau) // 2]
        lo, hi = rows(d, False)
        Xs, r = design(d, lo, hi, xs_all)
        keep = np.ones(len(r), dtype=bool)
        for _ in range(2):
            # whatever the far end starts sending inside the window (a tone's onset, a reversal, a burst) is not
            # our echo: blocks the fit cannot explain are left out and the fit is redone
            ws = solve(Xs[keep], r[keep])
            err = (r - Xs @ ws) ** 2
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
        info = {"delay": d, "path_peak": d - self.pre + int(np.argmax(np.abs(w))), "erle_db": round(erle, 1), "event_fit_db": round(event_score(d), 1), "taps_fitted": n,
                "rows": int(keep.sum()), "echo_power": round(p_in, 1)}
        if erle >= MIN_ERLE_DB:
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
    def _track(self, end: int) -> None:
        n1, R, L = end - TRACK_EVERY, TRACK_RANGE, self.L
        lo_tx = n1 - self.d0 - R - L + 1
        u = self.tx_segment(lo_tx, end - self.d0 + R)
        if not np.any(u):
            return
        spec = np.abs(np.fft.rfft(u * np.hanning(len(u)))) ** 2 + 1e-9
        if float(np.exp(np.mean(np.log(spec))) / np.mean(spec)) < 0.05:
            return                          # a tone, S or the probe: its correlation cannot be trusted
        x = self.rx_segment(n1, end)
        if not np.any(x):
            return                          # lost audio: no evidence either way
        y = np.convolve(u, self.w)[L - 1:len(u)]                    # y[k]: estimate with newest tap lo_tx + L - 1 + k
        c = np.correlate(y, x, mode="valid")                        # c[m]: offset R - m
        e = np.cumsum(np.concatenate([[0.0], y ** 2]))
        en = e[len(x):len(x) + len(c)] - e[:len(c)]
        self._blocks.append((c, en))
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
            full = (best, shift, z)
            if abs(shift) <= 2:
                if self.bypass and z >= Z_MOVE:
                    self.bypass = False
                    self._say(f"far-echo canceller: echo found again in place ({best:.2f}, {z:.0f} sigma); active")
                continue
            if z >= Z_MOVE and gap >= Z_GAP:
                self.d0 += shift
                self.moves += 1
                self.bypass = False
                self._blocks = []                                   # kept correlations are relative to the old d0
                self._say(f"far-echo canceller: echo moved {shift:+d} samples on our counters "
                          f"(match {here:.2f} -> {best:.2f}, {z:.1f} sigma over {k} blocks); following")
                return
        if full is not None and len(self._blocks) >= TRACK_SPANS[1] and full[0] < 0.25 and not self.bypass:
            self.bypass = True
            self._say(f"far-echo canceller: estimate matches nothing (best {full[0]:.2f}); bypassed")

    def _say(self, text: str) -> None:
        if self.log is not None:
            self.log(text)

    # -- running ---------------------------------------------------------------------------------------------
    def process(self, x, n0: int) -> np.ndarray:
        """Receive block ``x`` starting at receive sample ``n0``: kept raw, returned with the echo removed."""
        x = np.asarray(x, dtype=np.float64)
        if n0 != self._rx.end:                                      # keep the raw history on the receive counter
            if n0 > self._rx.end:
                self._rx.append(np.zeros(n0 - self._rx.end))
            else:
                self._rx.restart(n0)
        self._rx.append(x)
        if not self.enabled or not len(x):
            return x
        end = n0 + len(x)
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
        e = x - est
        nrm = float(np.mean(np.einsum("ij,ij->i", X, X))) if self.mu else 0.0
        if nrm > 1e-3 * self.L:
            self.w += (self.mu / nrm) * (X.T @ e)
        return e
