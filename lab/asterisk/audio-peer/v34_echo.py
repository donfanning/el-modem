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
from functools import lru_cache
from itertools import islice

import dsp_native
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


def spread(values) -> tuple[float, float]:
    """The median, and the standard deviation of noise whose median distance from it is that of ``values``."""
    native = dsp_native.module("V34_NATIVE", "v34_spread")
    if native is not None:
        middle, distance = native.v34_spread(np.ascontiguousarray(values, dtype=float))
    else:
        middle = float(np.median(values))
        distance = float(np.median(np.abs(values - middle)))
    return middle, 1.4826 * distance


@lru_cache(maxsize=16)
def _hann(length: int) -> np.ndarray:
    window = np.hanning(length)
    window.setflags(write=False)
    return window


def extent(w) -> int:
    """The length of a path between its first and last tap in use."""
    used = np.flatnonzero(w)
    return int(used[-1] - used[0]) + 1 if len(used) else len(w)


def core(w, share=.9) -> int:
    """The length of the shortest stretch of a path that holds ``share`` of its energy."""
    total = np.r_[0., np.cumsum(np.square(w))]
    ends = np.searchsorted(total, total[:-1] + share * total[-1])
    reached = ends < len(total)
    return int(np.min((ends - np.arange(len(w)))[reached])) if reached.any() else len(w)


def broadband(u) -> bool:
    """Whether our transmit ``u`` can place an echo: data or TRN, not silence, a tone, S or the probe.

    What counts is how many frequencies share the power. A flatness over the whole 0-4 kHz band also drops for a
    signal that is merely narrower than the band: 2400-baud data reads 0.03 there, below any limit that rejects the
    probe, and an echo was never followed at that rate. The share of bins in use is 0.29-0.34 for 2400-baud data,
    0.39-0.48 at 3429, and at most 0.14 for silence, tones, S, the probe and windows that hold part of them."""
    native = dsp_native.module("V34_NATIVE", "v34_broadband")
    if native is not None and len(u):
        return native.v34_broadband(np.ascontiguousarray(u, dtype=float), _hann(len(u)), MIN_SPREAD)
    total, squares = _power_sums(u * _hann(len(u)))
    return total > 0 and total ** 2 > MIN_SPREAD * (len(u) // 2 + 1) * squares


def _power_sums(x):
    """The sums of the power spectrum of ``x`` and of its square, over the frequencies of ``rfft``.

    Lengths here are often prime, which makes that transform slow. Then the same sums come from the circular
    autocorrelation, found with a padded transform of a fast length."""
    size = _padded(len(x))
    if size is None:
        spec = np.abs(np.fft.rfft(x)) ** 2
        return float(spec.sum()), float(np.dot(spec, spec))
    n, spec = len(x), np.fft.rfft(x, size)
    around = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, size)[:n]
    power = n * float(around[0])
    around[1:] += around[:0:-1].copy()
    ends = [float(x.sum()) ** 2]                           # the frequencies without a mirror image: 0 and 4 kHz
    if n % 2 == 0:
        ends.append(float(x[::2].sum() - x[1::2].sum()) ** 2)
    return (power + sum(ends)) / 2, (n * float(np.dot(around, around)) + sum(e * e for e in ends)) / 2


@lru_cache(maxsize=64)
def _padded(n: int):
    """None if ``n`` has only small prime factors, else a fast length of at least twice ``n``."""
    def largest(m):
        factor = 1
        for p in range(2, m + 1):
            if p * p > m:
                break
            while m % p == 0:
                factor, m = p, m // p
        return max(factor, m)
    if n < 256 or largest(n) < 100:
        return None
    size = 2 * n
    while size % 2 or largest(size) > 5:
        size += 1
    return size


def _notch(x) -> np.ndarray:
    """The same zero-state two-biquad notch, evaluated by FFT convolution.

    At radius .985 the impulse tail after 4096 samples is below 2e-27.
    Zero padding prevents circular wrap; truncation is far below float64
    rounding on modem PCM. This keeps Python per-sample work off startup RX.
    """
    y = np.asarray(x, dtype=np.float64)
    if not len(y):
        return y
    size = 1 << (len(y) + 2 * (len(_notch_kernels()[0]) - 1) - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(y, size) * _notch_spectrum(size), size)[:len(y)][NOTCH_WARM:]


@lru_cache(maxsize=2)
def _notch_spectrum(size):
    first, second = (np.fft.rfft(h, size) for h in _notch_kernels())
    return first * second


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

    def view(self, lo: int, hi: int) -> np.ndarray:
        """Samples lo..hi-1, all of them held; not a copy, so for use before the next ``append``."""
        return self.buf[lo - self.base:hi - self.base]

    def segment(self, lo: int, hi: int) -> np.ndarray:
        out = np.zeros(max(0, hi - lo))
        a, b = max(lo, self.base), min(hi, self.end)
        if a < b:
            out[a - lo:b - lo] = self.buf[a - self.base:b - self.base]
        return out


class PathLearner:
    """Learns the echo that is left from the error of symbols the receiver can decide.

    The probe cannot show every echo. A line with an echo canceller of its own takes the probe's few tones out within a
    tenth of a second, and is left with an estimate of the path that is right at those tones only: data then comes back
    through the difference. KEEP BBS 2026-12-30: an echo 19 dB below the far end, 500 samples long with a peak at 2100 Hz,
    where the probe had shown next to nothing; receive 14400 on a line that carries 33600.

    ``add`` takes the decision error projected back to the line (v34_rate_live.KnownSignalEcho). Its correlation with our
    transmit at a delay is the right side of the least squares problem; the matrix follows from our transmit's spectrum
    and the equalizer's response. The path covers the delays at which it holds more than noise would. It is used only
    after batches it was not made from say that it takes echo away."""
    SIZE = 4096                          # of the transforms: the delays searched and a batch
    TEST = 8                             # batches before a path can be confirmed
    KEPT = 256                           # batches (10 s) after which the older half of the evidence counts half
    MOST = SIZE - 640                    # delays; the longest batch is 128 symbols at 2400 baud and the equalizer
    ROUNDS = 40                          # of conjugate gradients

    def __init__(self, first: int, count: int):
        self.first, self.count = first, count                        # the delays searched
        self.clear()

    def clear(self, doubted: bool = False) -> None:
        self.doubted = doubted                                       # the last path found looked like a moved echo
        self.searched = False                                        # KEPT batches, and no path confirmed
        self.b = np.zeros(self.SIZE // 2 + 1, complex)               # the correlation, as a spectrum
        self.sent = np.zeros(self.SIZE // 2 + 1)                     # our transmit's power spectrum
        self.batches, self.symbols, self.power, self.next = 0, 0, 0., self.TEST
        self.path, self.gains = None, (0, 0., 0.)                    # of what: batches, mean, squares about it

    def add(self, wave, sent, power: float, symbols: int, response):
        """One batch: the projected error, our transmit for it (from ``first + count - 1`` samples before it on), the
        error's power summed over its ``symbols``, and what gives the equalizer's power response. Returns a
        confirmed path as (first delay, taps), else None."""
        gain = self._gather(wave, sent)
        if gain is not None:
            at, taps, _ = self.path
            n, mean, squares = self.gains
            n, off = n + 1, gain[0] - .5 * symbols * gain[1] - mean
            mean += off / n
            squares += off * off * (n - 1) / n
            self.gains = n, mean, squares
            if n >= self.TEST and mean > 0 and mean * math.sqrt(n) > Z_MOVE * math.sqrt(squares / (n - 1)):
                self.clear(self.doubted)
                return at, taps
        self.batches += 1
        self.symbols += symbols
        self.power += power
        if self.batches >= self.next:
            self.next *= 2
            self._solve(response())
            if self.batches >= self.KEPT:
                self.searched = True
                self.b *= .5
                self.sent *= .5
                self.batches, self.symbols, self.power = self.batches // 2, self.symbols / 2, self.power / 2
                self.next = self.KEPT
        return None

    def _gather(self, wave, sent):
        """Adds the batch to the evidence. Where there is a path to confirm: twice what its echo has in common with the
        error, and the mean power it brings to a symbol, both for this batch."""
        native = dsp_native.module("V34_NATIVE", "v34_echo_batch")
        path = None
        if self.path is not None:
            at, taps, heard = self.path
            path = self.first + self.count - at - len(taps), taps, heard
        if native is not None:
            return native.v34_echo_batch(wave, sent, self.b, self.sent, path)
        spectrum, gain = np.fft.rfft(sent, self.SIZE), None
        own = abs(spectrum) ** 2 / len(sent)
        if path is not None:
            skip, taps, heard = path
            echo = np.convolve(sent[skip:skip + len(wave) + len(taps) - 1], taps, 'valid')
            gain = 2 * float(wave @ echo), float(np.mean(_two_sided(own * heard)))
        # at delay d, wave[n] goes with sent[n + first + count - 1 - d]
        self.b += np.fft.rfft(wave, self.SIZE) * np.conj(spectrum)
        self.sent += own
        return gain

    def _solve(self, response) -> None:
        size, symbols, self.path, self.gains = self.SIZE, self.symbols, None, (0, 0., 0.)
        curve = .5 * symbols * self.sent / self.batches * response               # the matrix's spectrum
        noise = self.power / symbols / 2                                         # of the real part of one error
        if not (noise > 0 and curve.max() > 0):
            return
        native = dsp_native.module("V34_NATIVE", "v34_echo_path")
        if native is not None:
            found = native.v34_echo_path(self.b, curve, self.count, noise, self.ROUNDS)
            if found is not None:
                start, x, power = found
                self.path = self.first + start, x, power * response
            return
        # the correlation by delay: first, first + 1, ...
        c = np.roll(np.fft.irfft(self.b, size), self.count - 1)[:self.count]
        # 15 dB down is where the equalizer hears nothing of the echo any more: only noise would grow there
        rough = np.fft.irfft(np.fft.rfft(c, size) / (curve + 3e-2 * curve.max()), size)[:self.count] ** 2
        worth = rough - 2 * float(np.median(rough)) / .455                       # what a tap has to hold: twice its noise
        total = np.cumsum(worth)
        low = np.minimum.accumulate(np.r_[0., total[:-1]])
        end = int(np.argmax(total - low))
        if total[end] <= low[end]:
            return
        start = int(np.argmin(np.r_[0., total[:-1]][:end + 1]))
        rhs = c[start:end + 1]
        n = len(rhs)
        held = max(float(np.sum(worth[start:end + 1])) / n, 1e-300)
        curve = curve + noise / held
        # conjugate gradients on the Toeplitz matrix
        x, r = np.zeros(n), rhs.copy()
        d, rr = r.copy(), float(r @ r)
        goal = 1e-6 * rr
        for _ in range(self.ROUNDS):
            q = np.fft.irfft(np.fft.rfft(d, size) * curve, size)[:n]
            a = rr / float(d @ q)
            x += a * d
            r -= a * q
            rr, before = float(r @ r), rr
            if rr <= goal:
                break
            d = r + rr / before * d
        self.path = self.first + start, x, abs(np.fft.rfft(x, size)) ** 2 * response


def _two_sided(half):
    """A power spectrum over all frequencies from its non-negative half."""
    return np.r_[half, half[1:-1]]


class FarEchoCanceller:
    def __init__(self, taps: int = 128, pre: int = 24, keep_s: float = 12.0, mu: float = 0.0):
        _notch_kernels()  # prepare once when the core starts, outside INFO1c
        self.taps = taps                    # of a path the probe shows
        self.L = int(taps)
        self.pre = int(pre)                 # taps before the correlation peak (the path's leading edge)
        self.keep = int(keep_s * FS)
        self.mu = float(mu)
        self.w = np.zeros(self.L)
        self.d0 = 0                         # receive n's newest tap is transmit n - d0
        self.enabled = False
        self._tx = _History(self.keep)
        self._rx = _History(self.keep)
        self._echo = _History(FS)           # our transmit as it comes through the path, by transmit sample (_modelled)
        self._echo_of = b""                 # the taps that was worked out with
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
        self.reach = None                   # how far a learned path's likeness of itself goes; None: its whole length
        self.learner = None                 # set where ``train`` has looked for the echo
        self._learned = 0                   # received samples before this still hold what the path now takes out

    # -- history ---------------------------------------------------------------------------------------------
    def push_tx(self, samples) -> None:
        self._tx.append(np.asarray(samples, dtype=np.float64))

    def tx_segment(self, lo: int, hi: int) -> np.ndarray:
        """Transmit samples lo..hi-1 (zeros where we have none)."""
        return self._tx.segment(lo, hi)

    @property
    def sent_until(self) -> int:
        """The transmit counter's value after the last sample we know of."""
        return self._tx.end

    def rx_segment(self, lo: int, hi: int) -> np.ndarray:
        """Raw received samples lo..hi-1 (zeros where we have none)."""
        return self._rx.segment(lo, hi)

    def _modelled(self, lo: int, hi: int) -> np.ndarray:
        """Our transmit samples lo..hi-1 as they come through the path: what is taken out of receive samples d0 later.

        Every search looks at a second or so of it, and moves on by a packet at a time: what was worked out is kept."""
        taps, L, sent = self.w.tobytes(), self.L, self._tx
        known = self._echo
        gone = 0 < sent.base > lo - L + 1                    # what we sent then is forgotten: nothing comes of it
        if gone or taps != self._echo_of or lo < known.base or lo > known.end + known.keep:
            self._echo_of = taps
            known.restart(lo)
        until = min(hi, sent.end)                            # after that it depends on what is sent next
        if until > known.end and known.end - lo <= known.keep:      # what goes on from further back would not be held
            known.append(self._through_path(known.end, until))
        now = min(hi, max(lo, known.end))
        echo = np.zeros(hi - lo)
        echo[:now - lo] = known.view(lo, now)
        last = min(hi, sent.end + L - 1)
        if last > now:
            echo[now - lo:last - lo] = self._through_path(now, last)
        return echo

    def _through_path(self, lo: int, hi: int) -> np.ndarray:
        native = dsp_native.module("V34_NATIVE", "v34_echo")
        sent = self.tx_segment(lo - self.L + 1, hi)
        return native.v34_echo(sent, self.w) if native is not None else np.convolve(sent, self.w, 'valid')

    def estimate(self, n0: int, n: int, d0: int) -> np.ndarray:
        """The echo in receive samples n0..n0+n-1 with our transmit ``d0`` samples back."""
        return self._modelled(n0 - d0, n0 - d0 + n)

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
        """Look for the echo path (``fit_steps``) and switch the canceller on when what is found is worth having.
        Returns what was found, for the log."""
        self._forget(d_lo, d_hi)
        fit = yield from self.fit_steps(rx_lo, rx_hi, d_lo, d_hi, tx_span, event_tx, should_stop)
        return self.take(fit)

    def _forget(self, d_lo: int, d_hi: int) -> None:
        self.enabled = False                                         # an earlier fit does not outlive a new attempt
        self.reach = None
        if self.L != self.taps:                                      # a learned path may be longer
            self.w, self.L = np.zeros(self.taps), self.taps
        self._search_from(int(d_lo), int(d_hi))

    def samples_needed(self, rx_lo: int, rx_hi: int, d_lo: int, d_hi: int) -> int:
        """The transmit samples ``fit_steps`` may look at end here: with less it would take silence for the rest."""
        return rx_hi - (2 * d_lo - d_hi - self.pre)

    def take(self, fit: dict) -> dict:
        """Go on with what ``fit_steps`` found in place of any path from before. Returns it, for the log."""
        info = dict(fit["info"])
        self._forget(*fit["asked"])
        if "searched" in fit:
            self.trainings += 1
            self._search_from(*fit["searched"])
            if fit["worth"]:
                self.w, self.d0, self.enabled, self.erle_db = fit["taps"], fit["first"], True, fit["erle_db"]
                self.bypass, self._blocks, self._next_check = False, [], None
        info["enabled"] = self.enabled
        return info

    def fit_steps(self, rx_lo: int, rx_hi: int, d_lo: int, d_hi: int, tx_span: tuple | None = None,
              event_tx: int | None = None, should_stop=None) -> dict:
        """Fit the echo path on raw receive samples within rx_lo..rx_hi-1 (only our own echo there), for an echo
        delay between d_lo and d_hi, from our transmitted probe ``tx_span`` = (first, end) on the transmit counter.
        Changes nothing: ``take`` uses what this returns.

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
        L = self.taps
        fit = {"asked": (d_lo, d_hi)}
        if rx_hi - rx_lo < 4 * L or d_hi < d_lo or t1 - t0 < 4 * L:
            return dict(fit, info={"enabled": False, "why": f"window too short (rx {rx_lo}..{rx_hi}, tx {t0}..{t1})"})
        asked = w_lo, w_hi = d_lo, d_hi                              # the widest range the search may reach
        if ev is not None:
            first_d, last_d = rx_lo + EVENT_SIDE - ev, rx_hi - EVENT_SIDE - ev
            w_lo, w_hi = max(first_d, d_lo - (d_hi - d_lo)), min(last_d, d_hi + (d_hi - d_lo))
            d_lo, d_hi = max(d_lo, w_lo), min(d_hi, w_hi)
            if d_hi < d_lo:
                return dict(fit, info={"enabled": False, "why": f"probe step not inside the window (rx {rx_lo}..{rx_hi})"})
        rxn = _notch(self.rx_segment(rx_lo - NOTCH_WARM, rx_hi))     # rxn[i] <-> receive rx_lo + i
        yield {"step": "receive-notch"}
        # every row any candidate can use, built once: row j's newest tap is transmit base + L - 1 + j
        base = rx_lo - (w_hi - self.pre) - L + 1
        end = rx_hi - (w_lo - self.pre)
        raw_tx = self.tx_segment(base, end)
        notched = np.ascontiguousarray(_notch(self.tx_segment(base - NOTCH_WARM, end)), dtype=float)
        x_all = sliding_window_view(notched, L)[:, ::-1]

        yield {"step": "transmit-notch"}

        def design(d, lo, hi):
            j0 = lo - (d - self.pre) - base - L + 1
            return np.ascontiguousarray(xs_all[j0:j0 + hi - lo]), rxn[lo - rx_lo:hi - rx_lo]

        def rows(d, around_event):
            d0 = d - self.pre
            lo, hi = max(rx_lo, t0 + d0 + L - 1), min(rx_hi, t1 + d0)
            if around_event and ev is not None:
                e = ev + d
                lo, hi = max(lo, e - 6 * P), min(hi, e + 6 * P)
            return lo, hi

        sub = None
        lo, hi = rows(d_lo, False)
        if ev is not None:
            lo = max(lo, ev + d_lo - self.pre + L)                   # L2 alone: the step would raise the rank
        if hi - lo < 4 * L or not np.any(rxn):
            return dict(fit, info={"enabled": False, "why": f"window too short (rx {rx_lo}..{rx_hi})"})
        j0 = lo - (d_lo - self.pre) - base - L + 1
        X = sliding_window_view(raw_tx, L)[:, ::-1][j0:j0 + hi - lo]
        # A probe is a few dozen tones: it determines only as many taps as it has degrees of freedom (two per
        # tone) -- where the eigenvalues fall off a cliff, 42 for the 21-tone L2. Fit that many contiguous taps
        # (a compact path, smooth between the tones) and leave the rest at zero for the tracker.
        # A row holds the samples of the one before it, one tap on. So does a column, and each product follows from the
        # one up and left of it: a sample more at one end, one less at the other.
        at = j0 + np.arange(L - 1, -1, -1)                           # the first sample of each column
        gram = np.empty((L, L))
        gram[0] = gram[:, 0] = raw_tx[at[0]:at[0] + len(X)] @ X
        more, less = raw_tx[at[1:]], raw_tx[at[1:] + len(X)]
        for i in range(1, L):
            gram[i, 1:] = gram[i - 1, :-1] + more[i - 1] * more - less[i - 1] * less
        yield {"step": "rank-gram"}
        evs = np.sort(np.linalg.eigvalsh(gram))[::-1]
        yield {"step": "rank-spectrum"}
        evs = evs[evs > 1e-10 * evs[0]]
        gaps = np.log10(evs[:-1]) - np.log10(evs[1:])
        rank = int(np.argmax(gaps)) + 1 if len(gaps) and gaps.max() >= 1.0 else len(evs)
        n = max(8, min(L, rank))
        first = max(0, min(L - n, self.pre - n // 4))
        sub = slice(first, first + n)
        native = dsp_native.module("V34_NATIVE", "v34_echo_scores")
        xs_all = x_all[:, sub]
        if native is None:                                           # else only the best delay's rows are needed
            xs_all = np.ascontiguousarray(xs_all)
        yield {"step": "echo-design"}

        def solve(Xs, r):
            A = Xs.T @ Xs
            return np.linalg.solve(A + RIDGE * np.trace(A) / A.shape[0] * np.eye(A.shape[0]), Xs.T @ r)

        def event_scores(delays):
            """How well the best path at each of these delays explains the rows around the event, in dB."""
            found, places = {d: -99.0 for d in delays}, {}
            for d in delays:
                lo, hi = rows(d, True)
                a, b = 0, hi - lo                                    # the rows that count
                if ev is not None:
                    a, b = max(a, ev + d - lo - 2 * P), min(b, ev + d - lo + 2 * P)
                if hi - lo < 2 * n or b <= a:
                    continue
                at = lo - (d - self.pre) - base - first - n + 1      # the oldest sample of the first row
                places[d] = at, lo - rx_lo, hi - lo, a, b
            if native is not None:
                powers = native.v34_echo_scores(notched, rxn, n, RIDGE, list(places.values()))
            else:
                powers = []
                for d, (_, at, count, a, b) in places.items():
                    Xs, r = design(d, rx_lo + at, rx_lo + at + count)
                    e = r - Xs @ solve(Xs, r)
                    powers.append((float(np.mean(r[a:b] ** 2)), float(np.mean(e[a:b] ** 2))))
            for d, (heard, left) in zip(places, powers):
                found[d] = 10 * math.log10(max(heard, 1e-12) / max(left, 1e-12))
            return found

        scored = {}

        def event_score(d, following=()):
            if d not in scored:                                      # compiled, those that follow cost little more
                scored.update(event_scores([d] if native is None else [d, *following]))
            return scored[d]

        def has_event(d):
            """Do the rows around the event fit our probe's step at ``d`` better than L2 repeated, without one?"""
            lo, hi = rows(d, True)
            at = ev + d
            steady = at - self.pre + L                          # the first row that holds only L2
            if hi - lo < 2 * n or steady + P > hi:
                return False, None, None
            X, r = design(d, lo, hi)
            k = np.arange(lo, hi)
            Y = X[np.where(k < steady, steady + (k - steady) % P, k) - lo]
            near = slice(max(0, at - EVENT_SIDE - lo), at + EVENT_SIDE - lo)
            step, level = (float(np.mean((r - M @ solve(M, r))[near] ** 2)) for M in (X, Y))
            return step < level, step, level

        best = None                                                  # (its score, the coarse delay)
        candidates, stopped, coarse_cut = deque(range(d_lo, d_hi + 1, 16)), False, False
        s_lo, s_hi = d_lo, d_lo                                      # searched so far
        while candidates:
            if best is not None and should_stop is not None and should_stop():
                stopped = coarse_cut = True
                break
            candidate = candidates.popleft()
            ahead = -16 if candidate < s_lo else 16                  # past an end: those the search would come to next
            following = list(islice(candidates, 7)) or [
                d for d in range(candidate + ahead, candidate + 8 * ahead, ahead) if w_lo <= d <= w_hi]
            score = event_score(candidate, following)
            if best is None or score > best[0]:                      # the first of those as good
                best = score, candidate
            s_lo, s_hi = min(s_lo, candidate), max(s_hi, candidate)
            yield {"step": "coarse-delay", "delay": candidate, "score": score}
            if not candidates and ev is not None:
                if best[1] - s_lo < EVENT_SIDE and s_lo - 16 >= w_lo:
                    candidates.append(s_lo - 16)
                elif s_hi - best[1] < EVENT_SIDE and s_hi + 16 <= w_hi:
                    candidates.append(s_hi + 16)
        coarse = best[1]
        # Every placement whose taps cover the whole path explains the event equally well (a plateau as wide as
        # the slack); take the middle of it, so the path sits well inside the taps rather than at an edge.
        fine = []
        around = range(max(s_lo, coarse - 32), min(s_hi, coarse + 32) + 1, 2)
        for at, candidate in enumerate(around):
            if should_stop is not None and should_stop():
                stopped, fine = True, []                             # part of the scan may lack the peak: keep coarse
                break
            score = event_score(candidate, around[at + 1:at + 8])
            fine.append((score, candidate))
            yield {"step": "fine-delay", "delay": candidate, "score": score}
        if not fine:
            fine = [(event_score(coarse), coarse)]
        top = max(f for f, _ in fine)
        plateau = [x for f, x in fine if f >= top - 0.5]
        d = plateau[len(plateau) // 2]
        lo, hi = rows(d, False)
        Xs, r = design(d, lo, hi)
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
        w = np.zeros(L)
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
        return dict(fit, info=info, searched=(min(asked[0], s_lo), max(asked[1], s_hi), d), taps=w, first=d - self.pre,
                    erle_db=erle, worth=why is None and erle >= MIN_ERLE_DB)

    def _search_from(self, lo: int, hi: int, best: int | None = None) -> None:
        """Let the learner look for paths that begin at the delays ``lo`` to ``hi``, and around ``best`` if that is more
        than it can take."""
        self.learner = None
        if hi > lo:
            first, last = int(lo) - self.pre, int(hi) + self.L
            most = PathLearner.MOST
            if last - first > most:
                middle = (first + last) // 2 if best is None else int(best)
                first = min(max(first, middle - most // 2), last - most)
                last = first + most
            self.learner = PathLearner(first, last - first)

    def _move(self, shift: int) -> None:
        self.d0 += int(shift)
        self.moves += 1
        if self.learner is not None:                                 # what it looks for has moved as well
            self.learner.first += int(shift)
            self.learner.clear()

    def residual(self, lo: int, hi: int, fit: dict | None = None) -> np.ndarray:
        """Raw receive lo..hi-1 less the modelled echo (no adaptation): what the receiver is left with, or would be with
        the path of this ``fit``."""
        r = self.rx_segment(lo, hi)
        on, first, taps = (self.enabled, self.d0, self.w) if fit is None else (fit.get("worth"), fit.get("first"), fit.get("taps"))
        if not on or not len(r):
            return r
        sent = self.tx_segment(lo - first - len(taps) + 1, lo - first + len(r))
        return r - sliding_window_view(sent, len(taps))[:, ::-1] @ taps

    # -- following the echo ------------------------------------------------------------------------------------
    @staticmethod
    def _lags(y, x):
        """The correlation of ``x`` with our echo ``y`` at each offset, and that echo's energy."""
        native = dsp_native.module("V34_NATIVE", "v34_echo_lags")
        if native is not None:
            return native.v34_echo_lags(y, np.ascontiguousarray(x))
        e = np.r_[0., np.cumsum(y*y)]
        return np.correlate(y, x, 'valid'), e[len(x):] - e[:-len(x)]

    @staticmethod
    def _place(C, E, left, right):
        """The offset at which an echo of the known size explains most of what arrived, if that is not the one in use
        and stands out from the noise."""
        R = TRACK_RANGE
        improvement = 2*C - E
        if not np.isfinite(improvement[left:right]).all():
            return None
        m = left + int(np.argmax(improvement[left:right]))
        if abs(R - m) <= 2 or improvement[m] <= max(0., improvement[R]) or not MATCH[0]*E[m] <= C[m] <= MATCH[1]*E[m]:
            return None
        # The noise of a correlation grows with the transmit behind it. Compare the offsets per root energy: when
        # part of the searched transmit is silent (our own retrain, a turnaround), its offsets have next to no
        # noise and would pass for the floor of the others (Level 29 2026-12-16: 475 and 288 samples, both false,
        # at 7 sigma that way and under 3 this way). Offsets with no transmit to speak of say nothing at all.
        en = E[left:right]
        heard = en > 1e-3 * float(en.max())
        if not (heard[m-left] and heard[R-left]):
            return None
        there, here = C[m] / np.sqrt(E[m]), C[R] / np.sqrt(E[R])
        med, sigma = spread(C[left:right][heard] / np.sqrt(en[heard]))
        return m if sigma > 0 and there-med >= Z_MOVE*sigma and there-here >= Z_GAP*sigma else None

    def _supported(self, end):
        """The places other than the one in use that the latest 1, 2, 4... packets, up to ``end``, speak for."""
        R, packets = TRACK_RANGE, list(reversed(self._recent))
        # Only complete TX windows count. Zero padding beyond the TX
        # cursor would depress the noise estimate on short RTTs.
        lefts = [max(0, self._tx.base - start + self.d0 + R + self.L - 1) for start, _, _ in packets]
        right = min(len(packets[0][1]), self._tx.end - end + self.d0 + R + 1)
        native = dsp_native.module("V34_NATIVE", "v34_echo_moved")
        if native is not None:
            common, energy = [c for _, c, _ in packets], [en for _, _, en in packets]
            found = 0, None
            while right > R and (found := native.v34_echo_moved(common, energy, lefts, right, R, MATCH, (Z_MOVE, Z_GAP),
                                                                found[0])) is not None:
                yield found[1]
            return
        C, E = (np.zeros_like(v) for v in packets[0][1:])
        for count, ((_, corr, en), left) in enumerate(zip(packets, lefts), 1):
            C += corr
            E += en
            if not count & (count - 1) and left <= R < right:
                m = self._place(C, E, left, right)
                if m is not None:
                    yield m

    def _track_data(self, x, n0, engine):
        """Search recent packet suffixes, stopping at the first supported delay.

        A candidate must explain more received power than both the current
        filter and no cancellation. Estimate the correlation noise floor
        across lags, so weak echoes need more evidence.
        """
        end = n0 + len(x)
        R = TRACK_RANGE
        self._recent.append((n0, *self._lags(self._modelled(n0 - self.d0 - R, end - self.d0 + R), x)))
        while self._recent and self._recent[0][0] < end - TRACK_EVERY:
            self._recent.popleft()
        if not self._recent:
            return
        for m in self._supported(end):
            shift = R - m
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
            self._move(shift)
            self._next_check = end + TRACK_EVERY
            self._blocks.clear()
            self._recent.clear()
            self._say(f"far-echo canceller: data echo moved {shift:+d} samples at RX {end}, "
                      f"residual power {np.mean((raw-old)[-edge:]**2):.1f} -> "
                      f"{np.mean((raw-new)[-edge:]**2):.1f} over {edge} samples, "
                      f"estimated detection latency {edge} samples, repaired {repaired}")
            return boundary, old[-len(x):]

    def track_known(self, r, n0: int, symbols: int = 0, response=None) -> int:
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
        6.1 sigma, and back). Of a path that is being learned, the part not found yet can look the same at any distance:
        there the move also has to take error away, which ``_moving_helps`` tells from the ``symbols`` behind ``r`` and
        what gives the equalizer's power ``response``. Returns the shift applied, 0 for none."""
        if not self.enabled or not len(r):
            return 0
        R, n = TRACK_RANGE, len(r)
        if not broadband(self.tx_segment(n0 - self.d0 - R - self.L + 1, n0 + n - self.d0 + R)):
            return 0                                    # silence, a tone or S: its correlation cannot be trusted
        c = self._lags(self._modelled(n0 - self.d0 - R, n0 + n - self.d0 + R), r)[0]                # c[m]: offset R - m
        left = max(0, self._tx.base - n0 + self.d0 + R + self.L - 1)         # only offsets we have transmit for
        right = min(len(c), self._tx.end - (n0 + n) + self.d0 + R + 1)
        self._known.append((self.d0, c, left, right))
        for count, m, gain, height in self._missed():
            shift = R - m
            if self.reach and not self._moving_helps(gain, shift, n0, n, count * symbols, response):
                continue
            self._move(shift)
            self.bypass = False
            self._recent.clear()
            self._known.clear()
            self._blocks = []
            self._say(f"far-echo canceller: echo moved {shift:+d} samples, found in the decision error of a known "
                      f"signal ({height:.1f} sigma over {count} blocks); following")
            return shift
        return 0

    def _missed(self):
        """Where the decision error of the latest 1, 2, 4... batches shows an echo that is not where it is taken out: how
        many batches, the offset, how much more correlation it has than the one in use, and its height in sigma."""
        R, span, batches = TRACK_RANGE, self.reach or extent(self.w), []
        for d0, *batch in reversed(self._known):
            if d0 != self.d0:
                break                                   # measured against an earlier position
            batches.append(batch)
        native = dsp_native.module("V34_NATIVE", "v34_echo_missed")
        if native is not None:
            common, places = [c for c, _, _ in batches], [(left, max(right, 0)) for _, left, right in batches]
            found = 0,
            while (found := native.v34_echo_missed(common, places, R, span, (Z_MOVE, Z_GAP), found[0])) is not None:
                yield found
            return
        C = np.zeros_like(batches[0][0])
        left, right = 0, len(C)
        for count, (corr, lo, hi) in enumerate(batches, 1):
            C += corr
            left, right = max(left, lo), min(right, hi)
            if count & (count - 1):
                continue
            if not left <= R < right:
                return
            valid = C[left:right]
            m = left + int(np.argmax(valid))
            if abs(R - m) < span:
                continue
            med, sigma = spread(valid)
            if (sigma <= 0 or C[m] - med < Z_MOVE * sigma or C[m] - C[R] < Z_GAP * sigma
                    or C[m] - med > -2 * (C[R] - med)):
                continue
            yield count, m, C[m] - C[R], (C[m] - med) / sigma

    def _moving_helps(self, gain, shift, n0, n, symbols, response) -> bool:
        """Whether the error loses power when the estimate moves by ``shift``: ``gain`` is what the two places differ in
        correlation with it."""
        response = response()
        size = 2 * (len(response) - 1)
        sent = np.fft.rfft(self.tx_segment(n0 - self.d0, n0 - self.d0 + n), size)
        turn = 2 * np.pi * shift / size * np.arange(len(sent))
        moved = abs(sent * np.fft.rfft(self.w, size)) ** 2 / n * response * (1 - np.cos(turn))
        return gain > .5 * symbols * float(np.mean(_two_sided(moved)))

    def learn(self, wave, n0: int, power: float, symbols: int, response) -> bool:
        """Take the projected error of ``track_known`` as evidence of what echo is left; True when that changed the path."""
        learner = self.learner
        if learner is None or n0 < self._learned or len(wave) + learner.count > learner.SIZE:
            return False
        sent = self.tx_segment(n0 - learner.first - learner.count + 1, n0 - learner.first + len(wave))
        if not broadband(sent):
            return False
        found = learner.add(wave, sent, power, symbols, response)
        if found is None:
            return False
        at, taps = found
        if self.enabled and not self.bypass:                         # what is left, on top of what is taken out
            used = np.flatnonzero(self.w)
            lo, hi = (self.d0 + int(used[0]), self.d0 + int(used[-1]) + 1) if len(used) else (at, at)
            first, last = min(lo, at), max(hi, at + len(taps))
            w, more = np.zeros(last - first), np.zeros(last - first)
            w[lo - first:hi - first] = self.w[lo - self.d0:hi - self.d0]
            more[at - first:at - first + len(taps)] = taps
            if float(w @ more) < -.1 * float(w @ w) and not learner.doubted:
                # It takes back some of what is there. That is what an echo that moved a moment ago leaves (Magnum,
                # 2026-12-29), and evidence from both sides of the move makes neither path: following it is for the
                # trackers. What new evidence shows after this is right, whatever its cause.
                learner.clear(doubted=True)
                return False
            w += more
            self.reach = max(self.reach or extent(self.w), core(w))  # a long weak tail does not hide a move
        else:
            first, w = at, taps
            self.reach = core(w)
        self.w, self.L, self.d0 = w, len(w), first
        self.enabled, self.bypass = True, False
        self.trainings += 1
        self._learned = self._rx.end
        learner.clear()
        self._recent.clear()
        self._known.clear()
        self._blocks = []
        self._say(f"far-echo canceller: echo learned from the decision error, {len(taps)} taps at {at}, "
                  f"peak {float(np.max(np.abs(taps))):.4f}; path now {len(w)} taps")
        return True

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
        n1, R = end - TRACK_EVERY, TRACK_RANGE
        u = self.tx_segment(n1 - self.d0 - R - self.L + 1, end - self.d0 + R)
        if not np.any(u):
            return
        if not broadband(u):
            return                          # a tone, S or the probe: its correlation cannot be trusted
        x = self.rx_segment(n1, end)
        if not np.any(x):
            return                          # lost audio: no evidence either way
        c, en = self._lags(self._modelled(n1 - self.d0 - R, end - self.d0 + R), x)                  # c[m]: offset R - m
        self._blocks.append((c, en, float(np.dot(x, x))))
        del self._blocks[:-TRACK_BLOCKS]
        spans = [k for k in TRACK_SPANS if k <= len(self._blocks)]

        def stands_out(rho, best, here):                            # by how many sigma: above the rest, above the one in use
            med, sig = spread(rho)
            sig += 1e-12
            return (best - med) / sig, (best - here) / sig

        for k, rho in zip(spans, self._shares(spans)):
            m = int(np.argmax(rho))
            shift, best, here = R - m, float(rho[m]), float(rho[R])
            if abs(shift) <= 2:
                if self.bypass and (z := stands_out(rho, best, here)[0]) >= Z_MOVE:
                    self.bypass = False
                    self._say(f"far-echo canceller: echo found again in place ({best:.2f}, {z:.0f} sigma); active")
                continue
            if not MATCH[0] <= best <= MATCH[1]:
                continue
            z, gap = stands_out(rho, best, here)
            if z >= Z_MOVE and gap >= Z_GAP:
                self._move(shift)
                self.bypass = False
                self._recent.clear()
                self._blocks = []                                   # kept correlations are relative to the old d0
                self._say(f"far-echo canceller: echo moved {shift:+d} samples on our counters "
                          f"(match {here:.2f} -> {best:.2f}, {z:.1f} sigma over {k} blocks); following")
                return
        if spans and len(self._blocks) >= BYPASS_BLOCKS and not self.bypass:                # by the longest span
            # nothing like it anywhere; or clearly somewhere else, and not at its strength (the path changed too)
            nowhere = best < 0.25
            if not nowhere and here < 0.25 and not MATCH[0] <= best <= MATCH[1]:
                z, gap = stands_out(rho, best, here)
                nowhere = z >= Z_MOVE and gap >= Z_GAP
            if nowhere:
                self.bypass = True
                self._say(f"far-echo canceller: estimate matches nothing here ({here:.2f}, best {best:.2f}); bypassed")

    def _shares(self, spans):
        """How much of the known echo there is at each offset over the latest ``spans`` blocks, one row for each."""
        native = dsp_native.module("V34_NATIVE", "v34_echo_shares")
        latest = self._blocks[::-1]
        if native is not None and spans:
            return native.v34_echo_shares([b[0] for b in latest], [b[1] for b in latest], spans)
        return [sum(b[0] for b in latest[:k]) / np.maximum(sum(b[1] for b in latest[:k]), 1e-9) for k in spans]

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
        E, power = (sum(b[i] for b in blocks) for i in (1, 2))
        here = float(E[TRACK_RANGE])
        if here <= 0 or 2 * here < 0.5 * nmse * power:
            return None
        rho = self._shares([k])[0]
        scatter = spread(rho)[1]
        if rho[TRACK_RANGE] > 0.5:
            return None                                             # still where it was
        return (Z_MOVE * scatter) ** 2 * k * TRACK_EVERY / FS

    def follow(self, shift: int, why: str) -> None:
        """Move the estimate by ``shift`` samples on evidence found elsewhere (the receiver's own, see pcm_slip)."""
        self._move(shift)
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
        heard = bool(x.any())
        if data is not None and not self.bypass and heard:
            change = self._track_data(x, n0, data)
        else:
            self._recent.clear()
        if self._next_check is None:
            self._next_check = end + TRACK_EVERY
        elif end >= self._next_check:
            self._next_check = end + TRACK_EVERY
            self._track(end)
        if self.bypass or not heard:
            return x                        # an all-zero block is lost audio: leave it for the freeze guard
        est = self._modelled(n0 - self.d0, end - self.d0)
        pe, px = float(est.dot(est)), float(x.dot(x))
        if pe > 0.25 * px and float(x.dot(est)) < 0.5 * pe:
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
            est = np.concatenate([old[:cut], est[cut:]])
        e = x - est
        if self.mu:
            X = self._regressors(n0, len(x), self.d0)
            nrm = float(np.mean(np.einsum("ij,ij->i", X, X)))
            if nrm > 1e-3 * self.L:
                self.w += (self.mu / nrm) * (X.T @ e)
        return e
