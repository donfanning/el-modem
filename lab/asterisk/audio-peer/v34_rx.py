"""V.34 Phase 3 receiver pieces: locate S/S-bar/PP, train a T/2 equalizer on the known PP and TRN, find the end of TRN
and decode J (ITU-T V.34 10.1.3, 11.3.1.1).

Block oriented (works on a buffer of 8 kHz audio); the streaming caller calls it as audio arrives.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from functools import lru_cache
from statistics import NormalDist

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import dsp_native
import v34_tx as tx
from v34_transport import FeedbackValidity

FS = 8000

# Cadence for the live Phase-4 MP-boundary search. Scanning every 64 symbols
# avoids rechecking the same 48 candidate boundaries on every 8-symbol step.
# Paired 28.8 kb/s fallback runs with 15 ms one-way delay and 5 ms jitter
# passed exact 16 KiB duplex transfers at this cadence. The measured Phase-4
# scan cost fell from about 6.9 ms (32-symbol cadence) to 3.8 ms. Detection can
# be deferred by at most 64 symbols (18.7 ms at 3429 baud); keep the override
# for controlled comparisons.
try:
    P4_TRN_SCAN_INTERVAL = int(os.environ.get('EL_MODEM_P4_TRN_SCAN_INTERVAL', '64'))
except ValueError as exc:
    raise RuntimeError('EL_MODEM_P4_TRN_SCAN_INTERVAL must be an integer') from exc
if not 1 <= P4_TRN_SCAN_INTERVAL <= 256:
    raise RuntimeError('EL_MODEM_P4_TRN_SCAN_INTERVAL must be in 1..256')


class _SymbolEqStepProfile:
    """Bounded sampled timings for optional equalizer-stage attribution."""
    _STAGES = ('window', 'pre_projection', 'projection', 'projection_dot',
               'derotation', 'decision', 'feedback', 'timing_state', 'total')

    def __init__(self, capacity=4096):
        self.capacity = capacity
        self.rows = {name: deque(maxlen=capacity) for name in self._STAGES}
        self.grid_rows = deque(maxlen=128)
        self.feed_rows = deque(maxlen=128)
        self.phase4_feed_rows = deque(maxlen=128)
        self.count = 0

    def add(self, elapsed_ns):
        self.count += 1
        for name, value in zip(self._STAGES, elapsed_ns):
            self.rows[name].append(value)

    def report(self):
        result = {'sample_count': self.count, 'sample_every_symbols': 256,
                  'capacity': self.capacity, 'stages': {}}
        for name, samples in self.rows.items():
            ordered = sorted(samples)
            if not ordered:
                continue
            n = len(ordered)
            result['stages'][name] = {
                'mean_us': sum(ordered) / n / 1000.0,
                'p50_us': ordered[int(.50 * (n - 1))] / 1000.0,
                'p95_us': ordered[int(.95 * (n - 1))] / 1000.0,
                'p99_us': ordered[int(.99 * (n - 1))] / 1000.0,
                'max_us': ordered[-1] / 1000.0,
                'retained_samples': n,
            }
        if self.grid_rows:
            result['grid_builds'] = list(self.grid_rows)
        if self.feed_rows:
            result['phase3_feed_batches'] = list(self.feed_rows)
        if self.phase4_feed_rows:
            result['phase4_feed_batches'] = list(self.phase4_feed_rows)
        return result

    def add_grid_build(self, row):
        self.grid_rows.append(row)

    def add_feed_batch(self, row):
        self.feed_rows.append(row)

    def add_phase4_feed_batch(self, row):
        self.phase4_feed_rows.append(row)


def pp_reference() -> np.ndarray:
    """PP as transmitted: tx.pp_signal() is unit-magnitude, and every V.34 phase-3 transmitter here (v34_ans, v34_call,
    v90_analogue_phase3_tx) sends it scaled by sqrt(2), the power of the 4-point S/TRN points it sits between
    (|point 0|^2 = 2). Training against the unscaled PP asked one linear equalizer for two gains, PP at 1/sqrt(2) of
    TRN, which floors the PP + 700 TRN fit at mse 0.0207 on a perfect line (an ideal pair measured 0.021)."""
    return tx.pp_signal() * math.sqrt(2)


def phase4_equalizer_span() -> int:
    """Qualified Phase 4 equalizer support; span 12 remains a rollback option.

    Span 24 reduced B1 errors on retained hardware captures, passed the local
    independent-peer matrix in both roles at 24K and 33.6K, and showed no
    measurable DSP-time increase. Keep the shorter span selectable for
    diagnostics and rollback with ``V34_PHASE4_EQ_SPAN=12``.
    """
    import os
    span = int(os.environ.get('V34_PHASE4_EQ_SPAN', '24'))
    if span not in (12, 24):
        raise ValueError('V34_PHASE4_EQ_SPAN must be 12 or 24')
    return span


@lru_cache(maxsize=32)
def _low_pass(bw: float, taps: int) -> np.ndarray:
    k = np.arange(taps) - taps // 2
    h = np.sinc(2 * bw / FS * k) * np.hamming(taps)
    h /= h.sum()
    h.setflags(write=False)
    return h


def _native_baseband(x, first: int, fc: float, bw: float, taps: int):
    """``x`` from sample number ``first`` on, mixed down and filtered in the compiled module; None without it."""
    native = dsp_native.module("V34_NATIVE", "v34_baseband")
    if native is None or not taps % 2:
        return None
    return native.v34_baseband(np.ascontiguousarray(x, dtype=float), first, 2 * math.pi * fc / FS, _low_pass(bw, taps))


def to_baseband(x: np.ndarray, fc: float, bw: float = 1700.0, taps: int = 81) -> np.ndarray:
    native = _native_baseband(x, 0, fc, bw, taps) if len(x) >= taps else None
    if native is not None:
        return native
    n = np.arange(len(x))
    z = x * np.exp(-2j * math.pi * fc * n / FS)
    k = np.arange(taps) - taps // 2
    h = np.sinc(2 * bw / FS * k) * np.hamming(taps)
    h /= h.sum()
    return np.convolve(z, h, mode="same")


@lru_cache(maxsize=8)
def _grid_places(count: int, before: int) -> np.ndarray:
    """The entries of a timing grid, counted from the symbol it is built at."""
    places = np.arange(count) - before
    places.setflags(write=False)
    return places


def sums_along(power: np.ndarray, count: int) -> np.ndarray:
    """The sum of every ``count`` neighbours: ``np.convolve(power, np.ones(count), "valid")``, which adds them all up
    again at each place, for a ``power`` that is nowhere negative.

    ``count`` neighbours are the end of one stretch of that length and the start of the next. Only sums from the two ends
    of each stretch are needed for that, and nothing is subtracted: a running total would lose what is faint after
    something loud."""
    places = len(power) - count + 1
    if count < 2 or places < 1:
        return np.convolve(power, np.ones(count), mode="valid")
    table = np.zeros((-(-len(power) // count), count))
    table.reshape(-1)[:len(power)] = power
    ahead = np.cumsum(table, axis=1).reshape(-1)[count - 1:len(power)].copy()
    ahead[::count] = 0.0                                    # there the first stretch is all there is to it
    return np.cumsum(table[:, ::-1], axis=1)[:, ::-1].reshape(-1)[:places] + ahead


def normal_equations(rows: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``rows^H rows`` and ``rows^H wanted`` for rows from ``_design``: each is the one before, moved on by two samples.

    Two places further down and to the right the same products are added up, less those of the first row and with those of
    the row after the last. So only the first two lines take all the rows; a wide equalizer has 150 of them."""
    width = rows.shape[1]
    first = np.column_stack((rows[:, 0], rows[:, 1], wanted)).conj().T @ rows
    normal = np.empty((width, width), dtype=complex)
    normal[:2] = first[:2]
    normal[2:, :2] = first[:2, 2:].conj().T
    begin, end = rows[0, :width - 2], rows[-1, 2:]
    moved = np.outer(end.conj(), end) - np.outer(begin.conj(), begin)
    for line in range(2, width):
        normal[line, 2:] = normal[line - 2, :width - 2] + moved[line - 2]
    return normal, first[2].conj()


def interp(z: np.ndarray, pos: np.ndarray, half: int = 6) -> np.ndarray:
    """Windowed-sinc interpolation of complex baseband ``z`` at fractional indices ``pos`` (vectorized over taps)."""
    native = dsp_native.module("V34_NATIVE", "v34_grid")
    if native is not None and half == 6 and len(z):
        return native.v34_grid(np.ascontiguousarray(z, dtype=complex), np.ascontiguousarray(pos, dtype=float))[0]
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    m = np.arange(-half + 1, half + 1)
    idx = i0[:, None] + m[None, :]
    np.clip(idx, 0, len(z) - 1, out=idx)
    d = m[None, :] - frac[:, None]
    w = np.sinc(d) * (0.5 + 0.5 * np.cos(math.pi * d / half))
    return np.einsum("ij,ij->i", z[idx], w)


def native_interpolator():
    """The compiled ``interp`` for the few symbols read one at a time: our module's, else the one Numba makes."""
    own = dsp_native.without_numba("V34_NATIVE", "interpolate")
    if own is not None:
        return own.interpolate
    from v34_interp_native import interpolate
    return interpolate


def interp_pair(z: np.ndarray, pos: np.ndarray, half: int = 6, second: bool = False):
    """``interp`` and its derivative(s) with respect to position, sharing one gather.

    The window weights need sin/cos of pi*(m - f) and pi*(m - f)/half for integer taps m and per-row fraction
    f, so they are formed from per-row sin/cos of pi*f and pi*f/half with the angle-difference identities
    (4 trigonometric evaluations per row instead of per weight). With ``second`` the second derivative is
    returned as a third value.
    """
    native = dsp_native.module("V34_NATIVE", "v34_grid")
    if native is not None and half == 6 and len(z):
        return native.v34_grid(np.ascontiguousarray(z, dtype=complex), np.ascontiguousarray(pos, dtype=float)
                               )[:3 if second else 2]
    i0 = np.floor(pos).astype(np.int64)
    f = pos - i0
    m = np.arange(-half + 1, half + 1)
    idx = i0[:, None] + m[None, :]
    np.clip(idx, 0, len(z) - 1, out=idx)
    sf, cf = np.sin(math.pi * f)[:, None], np.cos(math.pi * f)[:, None]
    sa, ca = np.sin(math.pi * f / half)[:, None], np.cos(math.pi * f / half)[:, None]
    sign = np.where(m % 2 == 0, 1.0, -1.0)[None, :]
    spm, cpm = np.sin(math.pi * m / half)[None, :], np.cos(math.pi * m / half)[None, :]
    d = m[None, :] - f[:, None]
    zero = np.abs(d) < 1e-12
    safe = np.where(zero, 1.0, d)
    sinpd, cospd = -sign * sf, sign * cf                      # sin(pi*d), cos(pi*d)
    sinc = np.where(zero, 1.0, sinpd / (math.pi * safe))
    dsinc = np.where(zero, 0.0, (cospd - sinc) / safe)         # d/dd of sinc(d)
    cos_a = cpm * ca + spm * sa                                # cos(pi*d/half)
    sin_a = spm * ca - cpm * sa                                # sin(pi*d/half)
    window = 0.5 + 0.5 * cos_a
    dwindow = -0.5 * math.pi / half * sin_a                    # d/dd of the window
    zv = z[idx]
    value = np.einsum("ij,ij->i", zv, sinc * window)
    derivative = -np.einsum("ij,ij->i", zv, dsinc * window + sinc * dwindow)
    if not second:
        return value, derivative
    d2sinc = np.where(zero, -math.pi ** 2 / 3, (-math.pi * sinpd - 2 * dsinc) / safe)
    d2window = -0.5 * (math.pi / half) ** 2 * cos_a
    # d^2/dp^2 = d^2/dd^2 (two sign flips)
    curvature = np.einsum("ij,ij->i", zv, d2sinc * window + 2 * dsinc * dwindow + sinc * d2window)
    return value, derivative, curvature


# Phase-3 carrier-offset correction: tried when the static PP+TRN fit is worse than CARRIER_FIT_MIN_MSE.
CARRIER_FIT_MIN_MSE = 0.02
CARRIER_FIT_ROUNDS = 3
CARRIER_FIT_MAX_HZ = 10.0
# The least TRN there is, in phase 3 (11.3.1.1.6, 11.3.1.2.3) and phase 4 (11.4.1.1.2, 11.4.1.2.2). Our fits read 700
# symbols; from a far end that stops at the least, the last 188 are not TRN.
TRN_MIN_SYMBOLS = 512
# Widen the phase-3 trainer beyond 12 symbols only when the 12-symbol PP+TRN fit is worse than this.
P3_WIDEN_MSE = 0.05


class Phase3Rx:
    """Receiver for the answer modem's S, S-bar, PP, TRN, J at ``baud`` with carrier ``fc`` (sender role 'answer')."""

    LEAD = 8                                                # pulse lead-in symbols used by tx.qam_modulate

    def __init__(self, baud: float, fc: float, sender_role: str = "answer"):
        self.baud, self.fc, self.role = baud, fc, sender_role
        self.spl = FS / baud
        self.bw = max(1700.0, 0.62 * baud)                  # baseband low-pass cut-off
        self._startup_stage_profile = (
            deque(maxlen=64) if os.environ.get('V34_EQ_STEP_PROFILE') == '1' else None)
        self.lag = self.delay = None
        self.gain = None
        self.taps = None

    def record_startup_stage(self, stage: str, wall_started: int,
                             cpu_started: int, **details) -> None:
        if self._startup_stage_profile is None:
            return
        self._startup_stage_profile.append({
            'stage': stage,
            'wall_us': (time.perf_counter_ns() - wall_started) / 1000.0,
            'thread_cpu_us': (time.thread_time_ns() - cpu_started) / 1000.0,
            **details,
        })

    def update_baseband(self, x: np.ndarray, *, origin: int = 0) -> np.ndarray:
        """Mix/filter an append-only audio buffer, revising the centered FIR's trailing edge.

        Old samples need no further work once the filter has its future
        context. The storage grows geometrically; callers retain the same
        absolute sample coordinates used by acquisition and the equalizer.
        """
        self._bb_x, self._bb_x_origin = x, origin       # kept (by reference) so a carrier correction can remix
        previous, old_origin, held = self.__dict__.get("_bb_input_len", 0), self.__dict__.get('_bb_origin', 0), len(x)
        if origin < old_origin or origin > old_origin + previous:
            raise ValueError('baseband input origin must advance inside retained PCM')
        drop = origin - old_origin
        if drop:
            self._bb_storage = self._bb_storage[drop:previous].copy()
            previous -= drop
        self._bb_origin = origin
        if held == 0:
            self._bb_input_len = 0
            return np.zeros(0, dtype=complex)
        if held < previous:
            previous = 0
        storage = self.__dict__.get("_bb_storage")
        if held == previous and storage is not None:
            return storage[:held]
        taps = 81
        half = taps // 2
        start = max(0, previous - 2 * half)
        filtered = _native_baseband(x[start:], start + origin, self.fc, self.bw, taps)
        if filtered is None:
            n = np.arange(start, len(x)) + origin
            z = x[start:] * np.exp(-2j * math.pi * self.fc * n / FS)
            filtered = np.convolve(z, _low_pass(self.bw, taps), mode="full")[half:half + len(z)]
        output_start = max(0, previous - half)
        if storage is None or len(storage) < held:
            expanded = np.empty(max(held, 2 * len(storage) if storage is not None else 1024), dtype=complex)
            if storage is not None and output_start:
                expanded[:output_start] = storage[:output_start]
            self._bb_storage = storage = expanded
        storage[output_start:held] = filtered[output_start - start:]
        self._bb_input_len = held
        return storage[:held]

    # -- acquisition -----------------------------------------------------------------------------------------------
    def acquire(self, x: np.ndarray, search: int | None = None, delays=(0.0, 0.25, 0.5, 0.75), seq=None,
                min_metric: float = 0.6, channel: dict | None = None, opening: int = 0) -> dict | None:
        """Synchronous acquisition with the original waveform tile size."""
        work = self.acquire_steps(x, search, delays, seq, min_metric, channel, block=8192, opening=opening)
        while True:
            try:
                next(work)
            except StopIteration as done:
                return done.value

    def acquire_steps(self, x: np.ndarray, search: int | None = None, delays=(0.0, 0.25, 0.5, 0.75), seq=None,
                min_metric: float = 0.6, channel: dict | None = None, block=256, reference_cache=None,
                opening: int = 0):
        """Find the start of S (128T) + S-bar (16T) + PP (288T) in x by correlation. Returns lag/delay/gain or None.

        ``channel`` (passband frequency -> complex response, bulk delay removed; v34_call.channel_from_probe): when the
        ideal reference misses on a dispersive line, the reference passed through the probed channel is correlated
        too. That lock is accepted only where the ideal correlation also peaks (within two symbols), and lag/delay/gain
        come from that ideal peak, so everything downstream is aligned exactly as before.

        ``opening``: how many leading symbols of ``seq`` other signals start with too (see ``_scores``)."""
        z = to_baseband(x, self.fc, self.bw)
        if seq is None:
            opening = 128 + 16                                  # S and S-bar; what follows is the signal's own
            seq = np.concatenate([tx.s_signal(128), tx.s_signal(16, True), pp_reference()])
        tell = int((self.LEAD + opening) * self.spl) if opening else 0
        best = None
        n_ref = int((len(seq) + 2 * self.LEAD) * self.spl)
        if len(z) < n_ref + 100:
            return None
        zz = z[:search] if search else z
        arrived = self._arrived(len(zz))
        if arrived is not None:
            zz = zz * arrived
        plain_metrics = {}
        heard = {}                                              # of ``zz``: the same for every reference as long as this
        for d in delays:
            ref = yield from self._acquisition_reference_steps(seq,d,block,reference_cache)
            whole, ref = ref, ref[:n_ref]
            nfft, spectrum, e = self._heard(zz, len(ref), heard)
            c = np.fft.ifft(spectrum * np.conj(self._spectrum(whole, n_ref, nfft, reference_cache)))[:len(e)]
            m = self._scores(zz, ref, c, e, arrived, tell, min_metric)
            yield {"step": "prediction-correlation"}
            plain_metrics[d] = (m, c, np.sum(np.abs(ref) ** 2))
            i = int(np.argmax(m))
            if best is None or m[i] > best[0]:
                best = (float(m[i]), i, d, c[i] / np.sum(np.abs(ref) ** 2))
        if (best is None or best[0] < min_metric) and channel and best is not None:
            shaped = yield from self._acquire_shaped_steps(zz, seq, n_ref, delays, channel, plain_metrics, block,
                                                         reference_cache, tell, min_metric, heard)
            if shaped is not None and shaped[0] >= min_metric:
                metric, (pm, i, d, g) = shaped[0], shaped[1]
                self.lag, self.delay, self.gain, self.metric = i, d, g, metric
                self._z = z
                return {"metric": metric, "lag": i, "delay": d, "gain": abs(g), "shaped": True, "plain_metric": pm}
        if best is None or best[0] < min_metric:
            # Keep the best correlation we saw even when we reject it, so a peer we fail to acquire
            # can be diagnosed (how far below the threshold, and at which delay) instead of the
            # acquire simply reporting nothing.
            self.last_best = None if best is None else {"metric": best[0], "lag": best[1], "delay": best[2]}
            return None
        self.lag, self.delay, self.gain = best[1], best[2], best[3]
        self.metric = best[0]
        self._z = z
        return {"metric": best[0], "lag": self.lag, "delay": self.delay, "gain": abs(self.gain)}

    @staticmethod
    def _heard(zz, length: int, known: dict):
        """The transform length for a reference of ``length`` samples, and with it ``zz``'s spectrum and its power under
        the reference at every lag where it lies within ``zz``: what a transform of ``zz``'s length wraps round to its
        start belongs to later lags."""
        if length not in known:
            nfft = 1 << int(math.ceil(math.log2(len(zz))))
            known[length] = nfft, np.fft.fft(zz, nfft), sums_along(np.abs(zz) ** 2, length)
        return known[length]

    @staticmethod
    def _spectrum(ref, count: int, nfft: int, cache):
        """The transform of a reference's first ``count`` samples, kept in ``cache`` as long as the reference is."""
        if cache is None:
            return np.fft.fft(ref[:count], nfft)
        key = id(ref), count, nfft
        if key not in cache:
            cache[key] = np.fft.fft(ref[:count], nfft)
        return cache[key]

    def _arrived(self, count: int) -> np.ndarray | None:
        """Baseband samples 0..count-1 that owe nothing to made-up audio (1.0) or do (0.0); None when all arrived."""
        lost, offset = getattr(self, "lost_ranges", None), getattr(self, "_pcm_source_offset", None)
        if not lost or offset is None:
            return None
        arrived = np.ones(count)
        for start, size in lost:
            arrived[max(0, start - offset - 40):max(0, start + size - offset + 40)] = 0.0       # the 81-tap filter
        return None if arrived.all() else arrived

    def lost_within(self, lag: int, symbols: float) -> bool:
        """Whether audio was lost in the ``symbols`` from buffer sample ``lag`` on."""
        offset = getattr(self, "_pcm_source_offset", 0) + lag
        return any(start < offset + symbols * self.spl and start + size > offset
                   for start, size in getattr(self, "lost_ranges", None) or ())

    def _scores(self, zz, ref, c, e, arrived, tell: int, min_metric: float) -> np.ndarray:
        """The normalised correlation of ``ref`` at every lag; where audio was lost, of the part that arrived.

        A signal with 20 ms missing then scores as well as a whole one. But what is left must say which signal it is:
        S opens many things, so the part of ``ref`` from sample ``tell`` on (PP, or TRN) has to match by itself, with
        at least half of it heard. S and S-bar with no PP behind them otherwise passed for S/PP (Codex, 2026-12-16)."""
        power = np.abs(ref) ** 2
        whole = np.abs(c) / np.sqrt(e * np.sum(power) + 1e-9)
        if arrived is None:
            return whole
        # At least half of that part is heard wherever the score below applies, so it cannot exceed this. While the
        # signal has not come, no lag gets near the threshold and the rest need not be worked out.
        least = 0.5 * np.sum(power[tell:])
        if not np.any(np.abs(c) >= min_metric * np.sqrt(e * least)):
            return whole
        # By transform: direct sums over a 3 s search cost more than the 100 ms until the next one.
        nfft = 1 << int(math.ceil(math.log2(len(zz) + len(ref))))
        lags = len(whole)
        present = np.fft.rfft(arrived, nfft)
        late = np.r_[np.zeros(tell), power[tell:]]
        heard, tail_heard = (np.maximum(np.fft.irfft(present * np.conj(np.fft.rfft(p, nfft)), nfft)[:lags], 0.0)
                             for p in (power, late))
        tail = np.r_[np.zeros(tell), ref[tell:]]
        match = np.fft.ifft(np.fft.fft(zz, nfft) * np.conj(np.fft.fft(tail, nfft)))[:lags]
        total = np.r_[0.0, np.cumsum(np.abs(zz) ** 2)]
        energy = (total[len(ref):] - total[tell:len(total) - len(ref) + tell])[:lags]
        known = ((tail_heard >= least)
                 & (np.abs(match) >= min_metric * np.sqrt(energy * tail_heard + 1e-9)))
        return np.where(known, np.maximum(whole, np.abs(c) / np.sqrt(e * np.maximum(heard, 1e-9) + 1e-9)), whole)

    def _acquire_shaped(self, zz, seq, n_ref, delays, channel, plain):
        work = self._acquire_shaped_steps(zz, seq, n_ref, delays, channel, plain, 8192)
        while True:
            try:
                next(work)
            except StopIteration as done:
                return done.value

    def _acquisition_reference_steps(self, seq, delay, block, cache):
        """Optional caller-owned reuse of invariant, unshaped baseband only.

        The synthetic projection owns one cache for its finite carrier set.
        Received samples, channel shaping, correlations and receiver state
        never enter it; ordinary acquisition supplies no cache.
        """
        key = None
        if cache is not None:
            key = (float(self.baud),float(delay),int(block),np.asarray(seq,dtype=complex).tobytes())
            if key in cache:
                yield dict(step='prediction-reference-cache-hit')
                return cache[key]
        ref = yield from tx.qam_modulate_steps(seq,self.baud,0,1,delay=delay,baseband=True,block=block)
        if cache is not None:
            ref.flags.writeable = False
            cache[key] = ref
        return ref

    def _acquire_shaped_steps(self, zz, seq, n_ref, delays, channel, plain, block, reference_cache=None,
                              tell=0, min_metric=0.6, heard=None):
        """Correlate against the reference passed through ``channel``; return (metric, (plain metric, lag, delay,
        gain)) with lag/delay/gain from the ideal correlation's own peak within two symbols, or None."""
        fk = np.array(sorted(channel), dtype=float)
        hk = np.array([channel[k] for k in sorted(channel)], dtype=complex)
        best = hb = None
        heard = {} if heard is None else heard
        for d in delays:
            ref = yield from self._acquisition_reference_steps(seq,d,block,reference_cache)
            count = min(n_ref, len(ref))
            nfft, spectrum, e = self._heard(zz, count, heard)
            if hb is None:
                wide = 1 << int(math.ceil(math.log2(len(zz) + count)))
                fb = np.fft.fftfreq(wide, 1.0 / FS) + self.fc
                hb = (np.interp(fb, fk, hk.real, left=0.0, right=0.0)
                      + 1j * np.interp(fb, fk, hk.imag, left=0.0, right=0.0))
            shaped = np.fft.ifft(self._spectrum(ref, n_ref, wide, reference_cache) * hb)[:count]
            c = np.fft.ifft(spectrum * np.conj(np.fft.fft(shaped, nfft)))[:len(e)]
            m = self._scores(zz, shaped, c, e, self._arrived(len(zz)), tell, min_metric)
            yield {"step": "prediction-shaped-correlation"}
            i = int(np.argmax(m))
            if best is None or m[i] > best[0]:
                best = (float(m[i]), i, d)
        if best is None:
            return None
        metric, i_s, d_s = best
        pm, pc, pe = plain[d_s]
        span = int(2 * self.spl)
        lo, hi = max(0, i_s - span), min(len(pm), i_s + span + 1)
        if lo >= hi:
            return None
        i_p = lo + int(np.argmax(pm[lo:hi]))
        if i_p in (lo, hi - 1) and hi - lo > 2:
            return None                                          # the ideal peak must be a real local peak
        return metric, (float(pm[i_p]), i_p, d_s, pc[i_p] / pe)

    # -- symbol sampling (two samples per symbol) ------------------------------------------------------------------
    def samples(self, k0: int, count: int) -> np.ndarray:
        """T/2-spaced samples for symbols k0..k0+count-1 (shape count x 2)."""
        k = np.arange(k0, k0 + count)
        t = self.lag + (self.LEAD + k + self.delay) * self.spl
        origin = getattr(self, '_bb_origin', 0)
        s0 = interp(self._z, t-origin)
        s1 = interp(self._z, t + self.spl / 2-origin)
        return np.stack([s0, s1], axis=1)

    # -- equalizer --------------------------------------------------------------------------------------------------
    def train(self, n_pp: int = 288, n_trn: int = 700, span: int = 12, reg: float = 1e-3) -> float:
        """Least-squares T/2 equalizer from PP and the first TRN symbols (known). Returns the normalized final MSE."""
        k_start = 128 + 16                                  # PP begins after S + S-bar
        n = n_pp + n_trn
        trn, _ = tx.trn_symbols(n_trn, self.role)
        known = np.concatenate([pp_reference()[:n_pp], trn])
        L = 2 * span
        self._span, self._L = span, L
        A = self._design(k_start, n)
        G, wanted = normal_equations(A, known)
        self.taps = np.linalg.solve(G + reg * np.eye(L) * np.trace(G).real / L, wanted)
        err = A @ self.taps - known
        return float(np.mean(np.abs(err) ** 2) / np.mean(np.abs(known) ** 2))

    def train_trn_auto(self, n_trn: int = 700, span: int = 12, reg: float = 1e-3,
                       bad_mse: float = 0.25) -> tuple[float, str]:
        """Train from PP + TRN, detecting which scrambler polynomial the peer actually used.

        Clause 7 gives each transmission direction its own polynomial: the answer modem uses
        GPA = 1 + x^-5 + x^-23, the call modem GPC = 1 + x^-18 + x^-23. As the caller we expect
        GPA on the answerer's phase-3 TRN, so we try that first and only fall back to GPC if the
        fit is poor.

        The fallback exists because several real peers in the Gough collection (conexant-hsfi,
        swann-speeddemon, conexant-rs56, intel-ham) put out a phase-3 TRN that correlates with
        GPC at mse ~0.01 and with GPA at mse ~0.93, while others (bcm, ageresv92pp, ess) match GPA
        at ~0.025. PP trains cleanly in both groups (mse 0.001-0.014), so this is specific to the
        scrambled TRN and not a timing or alignment problem.

        Why those peers do it is not established -- it may be a genuine deviation, or their
        recordings may have the stereo channels swapped relative to the rest of the collection.
        Either way the receiver can decide from the signal rather than assume, which is why this
        detects rather than hardcodes. Returns (mse, role_used).
        """
        k_start = 128 + 16
        pp = pp_reference()[:288]
        order = [self.role] + [r for r in ("answer", "call") if r != self.role]
        best: tuple[float, str] | None = None
        last = None
        for role in order:
            trn, _ = tx.trn_symbols(n_trn, role)
            mse = self.train_known(np.concatenate([pp, trn]), k_start, span=span, reg=reg)
            last = role
            if best is None or mse < best[0]:
                best = (mse, role)
            if mse <= bad_mse:
                break                       # conformant fit: stop, do not second-guess the peer
        if best[0] > CARRIER_FIT_MIN_MSE:
            known = np.concatenate([pp, tx.trn_symbols(n_trn, best[1])[0]])
            if last != best[1]:
                self.train_known(known, k_start, span=span, reg=reg)     # the taps in place are the losing role's
            known, k_start, mse = self._fit_trn_part(known, k_start, len(pp), span, reg, best[0])
            best = (mse, best[1])
            if mse <= CARRIER_FIT_MIN_MSE:
                return best
            got = self._correct_carrier(known, k_start, span, reg, best[0])
            if got is not None:
                best = (got, best[1])
        elif last != best[1]:
            self.train_known(np.concatenate([pp, tx.trn_symbols(n_trn, best[1])[0]]), k_start, span=span, reg=reg)
        return best

    def _fit_trn_part(self, known, k_start, head, span, reg, mse):
        """A poor fit of ``known`` (``head`` symbols of PP or S-bar, then TRN) may come from the far end and not from
        the line. Its TRN may stop at the least there is, or be turned against the symbols before it, by
        180 degrees; most receivers take no notice (all that follows TRN is coded differentially). So fit
        the parts that hold in those cases, and use the best where it is clearly better. Returns the symbols fitted,
        the number of the first, and their mse."""
        least = head + TRN_MIN_SYMBOLS
        best = (known, k_start, mse)
        for a, b in ((0, least), (head, len(known)), (head, least)):
            try:
                got = self.train_known(known[a:b], k_start + a, span=span, reg=reg)
            except np.linalg.LinAlgError:                    # silence: lost, or the far end sent nothing
                continue
            if got < min(mse, best[2]) / 2:
                best = (known[a:b], k_start + a, got)
        self.train_known(best[0], best[1], span=span, reg=reg)
        return best

    def train_trn_widening(self, wide_span: int, poor_mse: float = P3_WIDEN_MSE) -> tuple[float, str, int]:
        """train_trn_auto at the standard 12-symbol span; only if that fit is poor (a dispersive line) and
        ``wide_span`` is wider, train again at ``wide_span`` and keep whichever fits better. A good fit still gets the
        longer span that improves it (_lengthen). Returns (mse, role, span)."""
        mse, role = self.train_trn_auto(span=12)
        if mse <= poor_mse or wide_span <= 12:
            return self._lengthen(mse), role, self._span
        mse_w, role_w = self.train_trn_auto(span=wide_span)
        if mse_w < mse:
            return mse_w, role_w, wide_span
        mse, role = self.train_trn_auto(span=12)
        return mse, role, 12

    LONGER_SPANS = (16, 24)
    LONGER_SPAN_GAIN = 0.8           # a longer equalizer costs CPU for the whole call: only for 1 dB less error
    G711_ERROR = 1e-4                # and never below what the coding of a telephone line leaves

    def _lengthen(self, mse: float) -> float:
        """Fit what was fitted last with longer equalizers, as long as that helps; returns the mse of the one in place.

        Some transmitters ring for longer than 12 symbols: on a clean line that left 7.7e-4 where 16
        leave 2.4e-4, and at 33600 a fifth of the frames came damaged. Others gain nothing. Compared per
        degree of freedom: more taps always fit the training itself better."""
        known, k_start, reg = self._fitted
        def error(mse):
            return mse * len(known) / (len(known) - self._L)
        kept = error(mse), mse, self._span, self.taps
        for span in self.LONGER_SPANS if kept[0] > self.G711_ERROR else ():
            mse = self.train_known(known, k_start, span=span, reg=reg)
            if error(mse) >= self.LONGER_SPAN_GAIN * kept[0]:
                break
            kept = error(mse), mse, span, self.taps
        _, mse, self._span, self.taps = kept
        self._L = 2 * self._span
        return mse

    def train_known_widening(self, known: np.ndarray, k_start: int, span: int, wide_span: int,
                             poor_mse: float = P3_WIDEN_MSE, reg: float = 1e-3) -> tuple[float, int]:
        """train_known at ``span``; a fit above CARRIER_FIT_MIN_MSE also gets the carrier fit, and one still above
        ``poor_mse`` (a dispersive line) is retrained at ``wide_span`` if that is wider, keeping the better.
        The phase-4 counterpart of train_trn_widening for a receiver that starts cold on S-bar + TRN. Returns (mse, span)."""
        def fit(sp):
            used, at, mse = known, k_start, self.train_known(known, k_start, span=sp, reg=reg)
            if mse > CARRIER_FIT_MIN_MSE:
                used, at, mse = self._fit_trn_part(known, k_start, 16, sp, reg, mse)      # 16: S-bar
            if mse > CARRIER_FIT_MIN_MSE:
                got = self._correct_carrier(used, at, sp, reg, mse)
                if got is not None:
                    mse = got
            return mse, used, at

        def report(offset):
            if offset is not None:
                self.carrier_offset_hz = offset
            elif hasattr(self, "carrier_offset_hz"):
                del self.carrier_offset_hz
        fc0, off0 = self.fc, getattr(self, "carrier_offset_hz", None)
        mse, used, at = fit(span)
        if mse <= poor_mse or wide_span <= span:
            return mse, span
        fc_n, off_n = self.fc, getattr(self, "carrier_offset_hz", None)
        if fc_n != fc0:
            self._remix(fc0, self._bb_x, getattr(self, "_bb_x_origin", 0))
        report(off0)
        mse_w, _, _ = fit(wide_span)
        if mse_w < mse:
            return mse_w, wide_span
        if self.fc != fc_n:
            self._remix(fc_n, self._bb_x, getattr(self, "_bb_x_origin", 0))
        report(off_n)
        return self.train_known(used, at, span=span, reg=reg), span

    def _correct_carrier(self, known, k_start, span, reg, mse0):
        """Remove a carrier frequency offset the static fit cannot follow (V.56bis allows several Hz; 7a has 0.8 Hz,
        84 degrees across PP + 700 TRN symbols). The phase slope of the fitted output against ``known`` is the offset;
        move the demodulation carrier by it, remix, refit, and keep the change only if the fit improves. Returns the
        new mse, or None (carrier and taps restored)."""
        x, origin = getattr(self, "_bb_x", None), getattr(self, "_bb_x_origin", 0)
        if x is None:
            return None
        fc0, taps0, z0 = self.fc, self.taps.copy(), self._z
        mse, shift = mse0, 0.0
        for _ in range(CARRIER_FIT_ROUNDS):
            A = self._design(k_start, len(known))
            k = np.arange(len(known))
            rows = self._received_rows(k_start, len(known))
            if rows is not None:
                k = k[rows]
            ph = np.unwrap(np.angle((A[k] @ self.taps) * np.conj(known[k])))
            df = float(np.polyfit(k, ph, 1)[0]) * self.baud / (2 * math.pi)
            if abs(df) < 0.02 or abs(shift + df) > CARRIER_FIT_MAX_HZ:
                break
            shift += df
            self._remix(fc0 + shift, x, origin)
            mse = self.train_known(known, k_start, span=span, reg=reg)
        if shift and mse < 0.9 * mse0:
            self.carrier_offset_hz = shift
            return mse
        self._remix(fc0, x, origin)
        self.taps, self._z = taps0, z0
        return None

    def _remix(self, fc, x, origin):
        self.fc = fc
        for k in ("_bb_storage", "_bb_input_len", "_bb_origin"):
            if hasattr(self, k):
                delattr(self, k)
        self._z = self.update_baseband(x, origin=origin)

    def train_known(self, known: np.ndarray, k_start: int, span: int = 12, reg: float = 1e-3) -> float:
        """Least-squares T/2 equalizer from an arbitrary known symbol sequence starting at symbol ``k_start``."""
        n = len(known)
        L = 2 * span
        self._span, self._L = span, L
        self._fitted = known, k_start, reg
        A = self._design(k_start, n)
        rows = self._received_rows(k_start, n)
        if rows is None:
            G, wanted = normal_equations(A, known)
        else:
            A, known = A[rows], known[rows]
            G, wanted = A.conj().T @ A, A.conj().T @ known
        self.taps = np.linalg.solve(G + reg * np.eye(L) * np.trace(G).real / L, wanted)
        err = A @ self.taps - known
        return float(np.mean(np.abs(err) ** 2) / np.mean(np.abs(known) ** 2))

    def _received_rows(self, k0: int, count: int) -> np.ndarray | None:
        """Which of symbols k0..k0+count-1 were read from audio that all arrived; None for every one of them.

        Audio made up for lost packets is not the far end's signal. Fitted as if it were, 40 ms of it at the start of
        TRN left the equalizer at mse 0.243 where the line gives 0.001, and the call waited 11 s for the far end to
        give up (Level 29 2026-12-16). None as well when too few rows are left to determine the taps."""
        lost, offset = getattr(self, "lost_ranges", None), getattr(self, "_pcm_source_offset", None)
        if not lost or offset is None:
            return None
        center = offset + self.lag + (self.LEAD + np.arange(k0, k0 + count) + self.delay) * self.spl
        reach = self._span * self.spl / 2 + 46                  # the taps, then the 12-tap sinc and the 81-tap filter
        good = np.ones(count, dtype=bool)
        for start, size in lost:
            good &= (center + reach < start) | (center - reach >= start + size)
        if good.all() or good.sum() < Phase4Receiver.TRN_FIT_ROWS_PER_UNKNOWN * self._L:
            return None
        return good

    def train_known_steps(self, known, k_start, span=12, reg=1e-3, tiles=None):
        """Cooperative synthetic-probe fit; real receive training stays unchanged.

        ``tiles``: of the caller, for several fits of the same samples."""
        count, width = len(known), 2*span
        self._span, self._L = span, width
        tiles = {} if tiles is None else tiles
        first = k_start-span
        needed = range(first//256,(first+count+width+1)//256+1)
        for tile in needed:
            if tile not in tiles:
                tiles[tile] = self.samples(256*tile,256).reshape(-1)
                yield dict(step='prediction-samples')
        begin = 2*(first-256*needed[0])+span
        rows = sliding_window_view(np.concatenate([tiles[tile] for tile in needed]),width)[begin:begin+2*count:2].copy()
        yield dict(step='prediction-rows')
        normal, wanted = normal_equations(rows,known)
        yield dict(step='prediction-normal')
        self.taps = np.linalg.solve(normal + reg*np.eye(width)*np.trace(normal).real/width,wanted)
        yield dict(step='prediction-solve')
        return float(np.mean(np.abs(rows@self.taps-known)**2))/float(np.mean(np.abs(known)**2))

    def _design(self, k0: int, count: int) -> np.ndarray:
        span, L = self._span, self._L
        flat = self.samples(k0 - span, count + 2 * span + 2).reshape(-1)
        return sliding_window_view(flat, L)[span:span + 2 * count:2].copy()

    def equalize(self, k0: int, count: int) -> np.ndarray:
        return self._design(k0, count) @ self.taps


def slice4(y: np.ndarray) -> np.ndarray:
    """Rotation index (clockwise quarter turns of point 0) of each equalized symbol."""
    ang = np.angle(y / tx.P0)                               # y = P0 * (-j)^n  ->  angle = -n * 90 degrees
    n = np.round(-ang / (math.pi / 2)).astype(int) % 4
    return n


def descramble_tap(role: str) -> int:
    """Descrambler tap: the answerer's polynomial is GPa (tap 5), the caller's is GPC (tap 18)."""
    return 5 if role == "answer" else 18


def descramble(bits: list[int], role: str) -> list[int]:
    tap = descramble_tap(role)
    out = []
    for i, y in enumerate(bits):
        a = bits[i - tap] if i >= tap else 0
        b = bits[i - 23] if i >= 23 else 0
        out.append(y ^ a ^ b)
    return out


TRN_SCRAMBLER_MIN_AGREE = 0.9                                # of the bits a carried-on scrambler must explain


def scrambler_before(bits: np.ndarray, role: str) -> list[int] | None:
    """The scrambler state that turned ones into ``bits``, or None when they are not scrambled ones.

    TRN starts with the scrambler cleared (10.1.3.8), but some far ends carry it on from phase 3. The bits themselves
    hold the state: any 23 right ones in a row give all the others, before and after. A wrong bit spoils the windows it is
    in, so several are tried."""
    bits = np.asarray(bits, dtype=np.int64)
    n, tap = len(bits), descramble_tap(role)
    if n < 4 * 23 or np.mean(_descramble_np(bits, tap)[23:]) < 0.75:       # one wrong bit costs three ones
        return None
    for at in range(0, n - 23, 23):
        line = [0] * 23 + [0] * n                                           # line[23 + i] is bit i; before it, the state
        line[23 + at:46 + at] = [int(b) for b in bits[at:at + 23]]
        for i in range(46 + at, 23 + n):
            line[i] = 1 ^ line[i - tap] ^ line[i - 23]
        for i in range(22 + at, -1, -1):
            line[i] = 1 ^ line[i + 23] ^ line[i + 23 - tap]
        if np.mean(np.array(line[23:]) == bits) >= TRN_SCRAMBLER_MIN_AGREE:
            return line[22::-1]
    return None


class TrnStart:
    """How a far end that doesn't start its phase-4 TRN as 10.1.3.8 says does start it: the scrambler carried on, and
    (some of them) the rotations coded differentially, as in J and MP, from ``rotation``. None: absolute."""

    def __init__(self, scrambler: list[int], rotation: int | None = None):
        self.scrambler, self.rotation = scrambler, rotation

    def symbols(self, count: int, role: str, constellation: int) -> np.ndarray:
        sc = tx.Scrambler(role)
        sc.reg = list(self.scrambler)
        if self.rotation is None:
            return tx.trn_symbols(count, role, constellation, scrambler=sc)[0]
        return tx.bit_symbols([1] * count * (4 if constellation == 16 else 2), role, sc, self.rotation, constellation)[0]

    @classmethod
    def read(cls, idx: np.ndarray, qidx, role: str, c16: bool, before: int = 0) -> 'TrnStart | None':
        """From the decided symbols ``idx``/``qidx``, of which the first is TRN symbol number ``before``."""
        idx, quarter = np.asarray(idx, dtype=np.int64), np.asarray(qidx, dtype=np.int64)
        per, tap = 4 if c16 else 2, descramble_tap(role)
        for coded in (idx, _differential(idx)[1:]):
            skipped = len(idx) - len(coded)
            state = scrambler_before(_interleave4(coded, quarter[skipped:]) if c16 else _interleave(coded), role)
            if state is None:
                continue
            for _ in range((before + skipped) * per):                       # back to the first TRN symbol
                state = state[1:] + [1 ^ state[0] ^ state[tap]]
            if not skipped:
                return cls(state)
            sent = cls(state, 0).symbols(before + len(idx), role, 16 if c16 else 4)[before:]
            turned = (idx - np.array([slice16(v)[1] if c16 else slice4(v) for v in sent])) % 4
            return cls(state, int(np.argmax(np.bincount(turned, minlength=4))))
        return None


def read_trn_start(R: "Phase3Rx", x: np.ndarray, since: int, constellation: int) -> TrnStart | None:
    """How the far end started its phase-4 TRN, read with phase 3's equalizer ``R``.

    ``x`` is R's audio, ``since`` a sample at or a little before its S, or before the end of it: we go back by the length of
    S, because S-bar is found only after enough of S. S-bar is where the alternation of S turns over, and
    TRN follows it by 16T. None while it isn't all in, or when there is no such signal. Each end's symbol clock may be
    0.01 % off (5.2), so since phase 3 the symbols may have moved: they are read where they were, then ever further away."""
    R._z = R.update_baseband(x)
    k0 = max(0, int((since - R.lag) / R.spl) - R.LEAD - 128)
    count = min(int((len(x) - R.lag) / R.spl) - R.LEAD - 20, k0 + int(3.0 * R.baud)) - k0
    if count < 16 + 64 + 200:
        return None
    eighths = math.ceil(2e-4 * k0 * 8)
    delay = R.delay
    try:
        for shift in sorted(range(-eighths, eighths + 1), key=abs):
            R.delay = delay + shift / 8
            got = _read_trn_start(R.equalize(k0, count), R.role, constellation)
            if got is not None:
                return got
    finally:
        R.delay = delay
    return None


def _read_trn_start(y: np.ndarray, role: str, constellation: int) -> TrnStart | None:
    agree = np.real(y[2:] * np.conj(y[:-2])) > 0
    swing = np.imag(y[1:] * np.conj(y[:-1]))                                # S turns one way, then back
    back = swing[1:] * swing[:-1] < 0
    # y[turn] is the first symbol of S-bar: two symbols disagree with those two before them, the others don't
    agreed, backs = np.concatenate([[0], np.cumsum(agree)]), np.concatenate([[0], np.cumsum(back)])
    turn = np.arange(48, len(y) - 16 - 200)
    turn = turn[~agree[turn - 2] & ~agree[turn - 1] & (agreed[turn - 2] - agreed[turn - 34] == 32)
                & (agreed[turn + 13] - agreed[turn] == 13) & (backs[turn - 2] - backs[turn - 32] == 30)]
    for turn in turn:
        level = np.sqrt(np.mean(np.abs(y[turn - 32:turn + 16]) ** 2))
        trn = y[turn + 16:turn + 16 + 200] * abs(tx.P0) / level
        early = 0 if swing[turn - 32] > 0 else 1                             # point 0, then the one 90 degrees on
        steady = tx.P0 * np.where(np.arange(32) % 2 == early, 1.0, 1j)
        phase = np.angle(np.sum(y[turn - 32:turn] * np.conj(steady)))
        trn = trn * np.exp(-1j * phase)
        if constellation == 16:
            quarter, idx = zip(*(slice16(v) for v in trn * math.sqrt(_C16_MEAN_SQ) / abs(tx.P0)))
        else:
            quarter, idx = np.zeros(len(trn)), slice4(trn)
        got = TrnStart.read(idx, quarter, role, constellation == 16)
        if got is not None:
            return got
    return None


def _interleave(vals: np.ndarray) -> np.ndarray:
    """Turn one 2-bit value per symbol into the descrambler's bit stream (I1 then I2)."""
    b = np.empty(2 * vals.size, dtype=np.int64)
    b[0::2] = vals & 1
    b[1::2] = vals >> 1
    return b


def _interleave4(rot: np.ndarray, qv: np.ndarray) -> np.ndarray:
    """Turn per-symbol rotation (I) and quarter (Q) values into the 16-point descrambler's bit stream,
    four bits per symbol, ordered I1, I2, Q1, Q2."""
    b = np.empty(4 * rot.size, dtype=np.int64)
    b[0::4] = rot & 1
    b[1::4] = rot >> 1
    b[2::4] = qv & 1
    b[3::4] = qv >> 1
    return b


def _descramble_np(bits: np.ndarray, tap: int) -> np.ndarray:
    """Vectorized ``descramble``: the recursion is memoryless (each output reads the *input* taps),
    so this is an exact, allocation-cheap equivalent of the loop above."""
    d = bits.copy()
    if tap:
        d[tap:] ^= bits[:-tap]
    d[23:] ^= bits[:-23]
    return d


def trn_end_from_mismatch(mismatch, min_run: int = 64, last: bool = False) -> int | None:
    """Symbol index just past the last long run of agreement with the known TRN sequence.

    ``mismatch[k]`` is 0 when received index k equals the expected TRN index. Those agree essentially
    perfectly for the whole TRN and only sporadically afterwards, so the end of the longest run of
    agreements is the transition, pinned to the exact symbol - which matters, because the descrambler
    needs the split right: a couple of symbols out corrupts the first dozen or so descrambled bits of J
    and loses the match outright.

    A sliding-window mismatch test cannot do this. After TRN the signal is 4-point differentially coded
    and matches a known index a quarter of the time, so the mismatch rate approaches a 75% ceiling rather
    than 100%, and the rate right at the boundary averages somewhere below that - no fixed threshold
    separates them. Agreement has no such ceiling: the odds of 64 consecutive agreements after TRN are
    25**-64.

    Limitation: a timing slip *inside* the TRN would cut the run short. The reference capture has none,
    and bridging them would mean walking every mismatch on every call, which is far too slow for a
    scan that runs every eight symbols.

    ``last`` selects the end of the *last* run of at least ``min_run`` agreements instead of the longest.
    It is the recovery for a burst of decision errors inside the TRN (a real peer under drift and delay):
    the burst splits the TRN's run, the first fragment is the longest, and the longest-run rule then pins
    the end to the burst. After the TRN, agreement of ``min_run`` symbols is essentially impossible, so the
    last long run is the TRN's tail and its end is the true end. See ``Phase4Rx._rearm_end_estimate``.
    """
    m = np.asarray(mismatch)
    erased = m == TRN_ERASED
    if erased.any():
        # Erased symbols (decided while the input guard held a lost frame) are evidence of neither sign: drop them,
        # find the run on what was observed, and report the end just past the last observed agreement. Counted as
        # agreement, an erasure after the true end manufactured a later run (true 1000, hold [1050,1150) -> 1150;
        # review-11-27).
        keep = np.flatnonzero(~erased)
        end = trn_end_from_mismatch(m[keep], min_run, last)
        return None if end is None else int(keep[end - 1]) + 1
    n = m.size
    if n == 0:
        return None
    ok = (m == 0).astype(np.int64)
    d = np.diff(np.concatenate(([0], ok, [0])))             # +1 opens a run of agreements, -1 closes it
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    lens = ends - starts
    if lens.size == 0 or int(lens.max()) < min_run:
        return None
    if last:
        return int(ends[np.flatnonzero(lens >= min_run)[-1]])
    return int(ends[int(np.argmax(lens))])                 # first of the longest: the TRN, not a later echo


# Symbols after an estimated TRN end that decide it: still matching TRN there means it was not the end.
TRN_END_CONFIRM = 128
# A TRN mismatch-list entry for a symbol decided while the input guard held (a lost frame): neither agreement nor
# mismatch. The known sequence and the symbol clock still advance past it.
TRN_ERASED = 2


_MP_SYNC, _MP_ONES = [1] * 17 + [0], [1] * 18              # the start of an MP; of an E, or of ones before an MP
_TRN_POINTS = [[complex(*point) * tx.ROT_CW[turn] for turn in range(4)] for point in tx.C16]


def trn_errors(window) -> int:
    """Observed TRN mismatches in a mismatch-list slice (erasures are not errors)."""
    return window.count(1) if type(window) is list else sum(1 for m in window if m == 1)


def trn_change_point(mismatch, lo: int, hi: int, p_trn: float = 0.05, p_after: float = 0.75) -> int | None:
    """Most likely symbol in [lo, hi] where the TRN decisions (mismatch rate ~p_trn) give way to symbols that are
    not TRN (~3/4 mismatch for 4-point): argmax of the cumulative log-likelihood ratio. None when [lo, hi) is empty."""
    m = np.asarray(mismatch[lo:hi], dtype=float)
    if m.size == 0:
        return None
    agree, disagree = math.log((1 - p_trn) / (1 - p_after)), math.log(p_trn / p_after)
    step = np.where(m == TRN_ERASED, 0.0, np.where(m > 0, disagree, agree))   # an erasure moves neither way
    c = np.concatenate(([0.0], np.cumsum(step)))
    return lo + int(np.argmax(c))


class TrnEndTracker:
    """Incrementally track the end of the longest exact-TRN agreement run.

    Phase 3 examines the growing mismatch history every few symbols. Re-running
    ``trn_end_from_mismatch`` on that full history at each scan makes the work
    quadratic in the TRN length. This keeps the same first-longest-run rule in
    O(1) work per received symbol.
    """

    def __init__(self, min_run: int = 64):
        self.min_run = int(min_run)
        self.count = 0
        self.current_run = 0
        self.longest_run = 0
        self.longest_end: int | None = None

    def append(self, mismatch: int) -> int | None:
        """Append one 0/1 mismatch (or TRN_ERASED: no evidence) and return the current qualifying end, if any."""
        self.count += 1
        if mismatch == TRN_ERASED:
            pass                                             # neither extends nor breaks the run
        elif mismatch == 0:
            self.current_run += 1
            # np.argmax chooses the first run on ties. Replace only when this
            # run becomes strictly longer, including while it is still open.
            if self.current_run > self.longest_run:
                self.longest_run = self.current_run
                self.longest_end = self.count
        else:
            self.current_run = 0
        if self.longest_run < self.min_run:
            return None
        return self.longest_end


def find_trn_end(idx: np.ndarray, expected: np.ndarray) -> int | None:
    """First symbol index where the received rotation indices stop following the expected TRN sequence."""
    idx = np.asarray(idx)
    expected = np.asarray(expected)
    n = min(idx.size, expected.size)
    if n == 0:
        return None
    return trn_end_from_mismatch((idx[:n] != expected[:n]).astype(np.int64))


J_PATTERNS = ("J_4PT", "J_16PT")                # phase 3 J, named for the constellation phase 4 will use
# The abs/differential split is latched from a 16-symbol mismatch test, so it is only good to a few
# symbols. Getting it a little early corrupts the first ~23 descrambled bits after it; a little late
# is worse, because the symbols it wrongly calls absolute poison everything from there on. So the
# search tries a short ladder of splits instead of trusting the estimate exactly.
_SPLIT_LADDER = (0, -8, 8, -16, 16)


def _pattern_starts(bits: np.ndarray, pat: np.ndarray) -> list[int]:
    """Symbol offsets into a descrambled bit run where ``pat`` matches exactly, in ascending order."""
    if bits.size < pat.size:
        return []
    win = sliding_window_view(bits, pat.size)[::2]            # candidates are symbol aligned, so every other offset
    return np.flatnonzero((win == pat).all(axis=1)).tolist()


def decode_j(idx: np.ndarray, trn_end_estimate: int, role: str = "answer", reps: int = 3, lead: int = 128,
             patterns: tuple[str, ...] = J_PATTERNS, mismatch=None):
    """Find the J sequence after TRN.

    Returns ``(j_start, symbols_of_j_seen, pattern_name, split)`` or None. ``j_start`` is where J
    begins - which on a real modem is *not* the TRN end: the Conexant answerer at 33600 switches to
    differential coding at its own TRN end and only reaches J about 46 symbols later. ``split`` is the
    abs/differential transition the descrambler should use, which is what the phase-4 receive chain
    needs and is not the same number. Passing ``mismatch`` (against the known TRN) refines the
    transition to the exact symbol instead of the caller's coarse estimate.

    Both J patterns are tried, because J announces the constellation phase 4 will use and that is the
    16-point one at every rate above 2400 bps. Searching one pass per split and sliding over all
    candidate starts within it keeps the cost flat in the number of candidates.
    """
    if mismatch is not None:
        refined = trn_end_from_mismatch(mismatch)
        if refined is not None:
            trn_end_estimate = refined
    pats = [(name, np.array(getattr(tx, name) * reps, dtype=np.int64)) for name in patterns]
    span = max(p.size for _, p in pats)
    idx = np.asarray(idx, dtype=np.int64)
    lo = max(trn_end_estimate - 12, 24)
    hi = min(trn_end_estimate + lead, idx.size - 1)
    if hi <= lo:
        return None
    # A 48-bit exact match cannot happen by accident, so any candidate is real and the earliest one
    # across the ladder is the true J start. It is always found under a split close enough to the truth
    # that its bits are clean there, which is also the split its run length is measured with.
    best = None
    for off in _SPLIT_LADDER:
        split = trn_end_estimate + off
        if split < 24 or split >= idx.size:
            continue
        b = _descrambled_run(idx, role, split, hi - split + 1)
        for name, pat in pats:
            for j in _pattern_starts(b, pat):
                n = split + j
                if lo <= n <= hi and (best is None or n < best[0]):
                    best = (n, name, split)
    if best is None:
        return None
    n, name, split = best
    return n, _count_j_symbols(idx, role, n, getattr(tx, name), split), name, split


def _count_j_symbols(idx: np.ndarray, role: str, n: int, pattern, split: int | None = None) -> int:
    """How many consecutive symbols after the J start still match the repeated ``pattern``."""
    d = _full_descramble(idx, role, n if split is None else split)
    start = 2 * n
    pat = np.array(list(pattern) * 200, dtype=np.int64)
    m = min((d.size - start) // 2, pat.size // 2)
    if m <= 0:
        return 0
    got = d[start:start + 2 * m].reshape(m, 2)
    at = (2 * np.arange(m)) % pat.size
    bad = np.flatnonzero(~np.all(got == np.stack([pat[at], pat[at + 1]], axis=1), axis=1))
    return int(bad[0]) if bad.size else m


# Normalised correlation an S must reach. 0.65 sits between the false-alarm edge and the weakest real S:
# on the corpus (12.7 min of answering-lane audio away from any S) hits are identical at 0.70, 0.65 and 0.60
# and only grow below 0.60; the weakest real S on a clean local path scores 0.76, but on a live PSTN call
# the answerer's own phase-3 S scored 0.712 and its phase-4 S 0.713 against the 40-symbol reference, so the
# old 0.70 left 0.012 of margin (see lab/V34_PHASE3_STALL_DIAGNOSIS.md).
S_FLIP_THRESHOLD = 0.65


@lru_cache(maxsize=32)
def _s_flip_reference(baud, ref_len):
    """Immutable pulse reference; independent of PCM, carrier phase and gain."""
    lead = 8
    n_ref = int((ref_len + 2 * lead) * (FS / baud))
    ref = tx.qam_modulate(tx.s_signal(ref_len), baud, 0, 1,
                          delay=0.0, baseband=True)[:n_ref]
    ref.flags.writeable = False
    return ref


def detect_s_flip(x: np.ndarray, fc: float, baud: float, ref_len: int = 40, threshold: float = S_FLIP_THRESHOLD,
                  *, channel: dict | None = None):
    """Look for S (alternating point 0 / point 0 + 90 degrees) followed by the inversion that starts S-bar.

    Returns None when no S is found, ("S", sample_index_where_S_starts) while S is still running, or
    ("flip", sample_index_of_the_transition) once S-bar has begun. ``x`` is recent audio (a few hundred ms).

    ``threshold`` is a normalised correlation against ``s_signal(ref_len)``, so it is already
    amplitude-invariant. It is ``S_FLIP_THRESHOLD`` (0.65); it was 0.70, which matches the min_metric
    phase-3 S/PP acquisition uses, and before that 0.75, which is what hid the real Courier's
    phase-4 S on the live TuxedoCat call: the burst begins at 14.500 s and the best correlation was
    0.744 at 14.538 s -- and 128T at 3428.57 baud is 37.3 ms, so 14.538 is exactly the S-to-S-bar
    transition. The peer sent S then S-bar and we discarded it for being 0.006 short.

    res[1] is a sample index into ``x`` in both cases, so a caller that acts on either can use it as
    the anchor for the phase-4 receive chain. On a live dialup.world call (2026-10-07) 0.70 hid the answerer's
    phase-4 S as well: its onset scored 0.713 in an aligned window but 0.698 in the live caller's windows, and the
    S/S-bar pair matched the same call's phase-3 S/S-bar (0.712/0.574) to three digits. Replayed at 0.65 the
    production detector returns a flip 0.465 s after our J. That matters for the "S" case: 11.4.1.2.1 has the answer
    modem send S for 128T, then condition to detect J-prime, and only then send S-bar -- so the
    S-to-S-bar transition is separated by the *caller's* J-prime. A caller that waits for the flip
    before sending J-prime is waiting for a transition it is itself responsible for causing.

    ``channel`` (v34_call.channel_from_probe): S is three tones, fc and fc +/- baud/2, and a dispersive line (V.56bis
    7a/8a: AD-9 + EDD-3) changes their relative level and phase enough that the ideal reference scores ~0.57. When the
    ideal correlation misses, the reference passed through the probed channel is tried, and the S-bar inversion is then
    judged against the received S itself (each symbol against the mean of the S symbols of the same parity), since the
    ideal S points no longer describe what arrives. Without a channel, or when the ideal reference already matches,
    nothing changes.
    """
    return _s_flip_in(to_baseband(x, fc, max(1700.0, 0.62 * baud)), fc, baud, ref_len, threshold, channel)


def no_s_since(R, seen: int) -> bool:
    """There is no S in the first ``seen`` samples of ``R._z``. Is there none with what has come since either?

    The last 40 of those were filtered without what came after them, and an S may have begun within the length of its
    reference of the end."""
    if R.bw != max(1700.0, 0.62 * R.baud):
        return False
    first = seen - 40 - int((40 + 2 * 8) * R.spl)
    return first >= 0 and _s_flip_in(R._z[first:], R.fc, R.baud) is None


def _s_flip_in(z: np.ndarray, fc: float, baud: float, ref_len: int = 40, threshold: float = S_FLIP_THRESHOLD,
               channel: dict | None = None):
    """``detect_s_flip`` in audio that is mixed down already."""
    spl = FS / baud
    lead = 8
    n_ref = int((ref_len + 2 * lead) * spl)
    if len(z) < n_ref + 50:
        return None
    best = None
    ref = _s_flip_reference(baud, ref_len)
    native = dsp_native.module("V34_NATIVE", "v34_first_match")
    if native is not None:
        found = native.v34_first_match(z, ref, threshold)
    else:
        nfft = 1 << int(math.ceil(math.log2(len(z) + len(ref))))
        c = np.fft.ifft(np.fft.fft(z, nfft) * np.conj(np.fft.fft(ref, nfft)))[:len(z) - len(ref) + 1]
        e = sums_along(np.abs(z) ** 2, len(ref))
        m = np.abs(c) / np.sqrt(e * np.sum(np.abs(ref) ** 2) + 1e-9)
        good = np.nonzero(m > threshold)[0]
        found = (int(good[0]), c[good[0]]) if len(good) else None
    if found is None:
        if not channel:
            return None
        return _detect_s_flip_shaped(z, fc, baud, ref_len, threshold, channel, ref, lead)
    L0 = found[0]
    g = found[1] / np.sum(np.abs(ref) ** 2)
    # symbols after the reference: compare with the continued S pattern
    pattern = tx.s_signal(2)
    k = ref_len
    run = 0
    while True:
        t = L0 + (lead + k) * spl
        if t + 8 >= len(z):
            break
        s = interp(z, np.array([t]))[0]
        expect = g * pattern[k % 2]
        r = (s * np.conj(expect)).real / (abs(expect) ** 2 + 1e-9)
        run = run + 1 if r < 0 else 0
        if run >= 3:
            return ("flip", int(L0 + (lead + k - 2) * spl))
        k += 1
    return ("S", int(L0 + lead * spl))


_S_SHAPED_CACHE: dict = {}


def _shaped_reference(ref: np.ndarray, fc: float, channel: dict) -> np.ndarray:
    """``ref`` (baseband) passed through ``channel`` (passband frequency -> complex response), linear convolution."""
    key = (len(ref), round(fc, 3), tuple(sorted((float(f), complex(h)) for f, h in channel.items())))
    got = _S_SHAPED_CACHE.get(key)
    if got is not None:
        return got
    fk = np.array(sorted(channel), dtype=float)
    hk = np.array([channel[k] for k in sorted(channel)], dtype=complex)
    nfft = 1 << int(math.ceil(math.log2(2 * len(ref))))
    fb = np.fft.fftfreq(nfft, 1.0 / FS) + fc
    hb = np.interp(fb, fk, hk.real, left=0.0, right=0.0) + 1j * np.interp(fb, fk, hk.imag, left=0.0, right=0.0)
    shaped = np.fft.ifft(np.fft.fft(ref, nfft) * hb)[:len(ref)]
    shaped.flags.writeable = False
    if len(_S_SHAPED_CACHE) > 16:
        _S_SHAPED_CACHE.clear()
    _S_SHAPED_CACHE[key] = shaped
    return shaped


def _detect_s_flip_shaped(z, fc, baud, ref_len, threshold, channel, ref, lead):
    """detect_s_flip against the channel-shaped S reference; see detect_s_flip."""
    spl = FS / baud
    shaped = _shaped_reference(ref, fc, channel)
    nfft = 1 << int(math.ceil(math.log2(len(z) + len(shaped))))
    c = np.fft.ifft(np.fft.fft(z, nfft) * np.conj(np.fft.fft(shaped, nfft)))[:len(z) - len(shaped) + 1]
    e = sums_along(np.abs(z) ** 2, len(shaped))
    m = np.abs(c) / np.sqrt(e * np.sum(np.abs(shaped) ** 2) + 1e-9)
    good = np.nonzero(m > threshold)[0]
    if len(good) == 0:
        return None
    L0 = int(good[0])
    # The received S template: S has period 2, so after the channel each parity is one fixed complex point.
    # Use the second half of the matched span, clear of the onset's channel transient.
    ks = np.arange(ref_len // 2, ref_len)
    pts = interp(z, L0 + (lead + ks) * spl)
    tmpl = [np.mean(pts[ks % 2 == p]) for p in (0, 1)]
    if min(abs(t) for t in tmpl) < 1e-9:
        return None
    k = ref_len
    run = 0
    while True:
        t = L0 + (lead + k) * spl
        if t + 8 >= len(z):
            break
        s = interp(z, np.array([t]))[0]
        expect = tmpl[k % 2]
        r = (s * np.conj(expect)).real / (abs(expect) ** 2 + 1e-9)
        run = run + 1 if r < 0 else 0
        if run >= 3:
            return ("flip", int(L0 + (lead + k - 2) * spl))
        k += 1
    return ("S", int(L0 + lead * spl))


def _differential(idx: np.ndarray) -> np.ndarray:
    """Each symbol's value relative to its own predecessor (the first symbol relative to itself)."""
    d = np.empty(idx.size, dtype=np.int64)
    d[0] = idx[0]
    d[1:] = (idx[1:] - idx[:-1]) % 4
    return d


def _descrambled_run(idx: np.ndarray, role: str, split: int, n_sym: int, c16: bool = False,
                     qidx=None) -> np.ndarray:
    """Descrambled bits for symbols ``split`` .. ``split + n_sym - 1``, in one vectorized pass.

    Symbols before ``split`` carry absolute rotation indices and those from ``split`` on are
    differentially encoded (the quarter index is always absolute), so the descrambler's 23-bit lookback
    reaches back across the transition - which is why the window has to start before it.  Building the
    whole run in one call is what lets a J search slide over many candidate starts for the price of a
    single pass.

    16-point (``c16``): per symbol the four scrambled bits are I1,I2 (rotation) and Q1,Q2 (quarter,
    from ``qidx``)."""
    tap = descramble_tap(role)
    pad = 24                                   # leading zero bits so the 23-bit lookback is always in range
    s0 = max(split - 12, 0)
    s1 = min(split + n_sym, idx.size)
    if s1 <= s0:
        return np.zeros(0, dtype=np.int64)
    k = np.arange(s0, s1)
    dv = idx[k].copy()
    if dv.size > 1:
        dv[1:] = (idx[k[1:]] - idx[k[:-1]]) % 4
    cut = 4 * (split - s0) if c16 else 2 * (split - s0)   # bit offset where the diff region starts in the window
    if c16:
        # Candidate searches need only this bounded window. Converting the
        # whole growing quarter-index list for every candidate made a short
        # MP search scale with the entire TRN history.
        qv = np.asarray(qidx[s0:s1], dtype=np.int64)
        buf = np.concatenate((np.zeros(pad, dtype=np.int64),
                              _interleave4(idx[k], qv)[:cut], _interleave4(dv, qv)[cut:]))
    else:
        buf = np.concatenate((np.zeros(pad, dtype=np.int64),
                              _interleave(idx[k])[:cut], _interleave(dv)[cut:]))
    d = _descramble_np(buf, tap)
    return d[pad + cut:pad + cut + (4 if c16 else 2) * (s1 - split)]


def _descramble_at(idx: np.ndarray, role: str, n: int, span: int, abs_end: int | None = None,
                   c16: bool = False, qidx=None) -> np.ndarray:
    """Descrambled bits ``[bpn, bpn+span)`` (bpn = 4n if ``c16`` else 2n) of the stream where symbols before
    ``abs_end`` are absolute and symbols from ``abs_end`` on are differential. Only the window needed for those
    bits is built, so cost does not grow with the length of ``idx``; the result may be shorter than ``span``
    near the end.

    ``abs_end`` defaults to ``n``, which says the transition into differential coding happens exactly
    where the bits we want begin. That is only true when ``n`` really is the TRN end. When the bits of
    interest start later - J does, on a real modem - the transition has to be passed separately, or the
    23-bit descrambler lookback reaches back into symbols that are themselves differential and the
    first 23 bits come out wrong.
    """
    bpn = 4 if c16 else 2
    a_end = n if abs_end is None else max(0, min(int(abs_end), n))
    b = _descrambled_run(idx, role, a_end, n + span // bpn + 1 - a_end, c16=c16, qidx=qidx)
    at = bpn * (n - a_end)
    return b[at:at + span]


def _full_descramble(idx: np.ndarray, role: str, n: int, c16: bool = False, qidx=None) -> np.ndarray:
    """Whole descrambled stream for the abs/differential split at ``n`` (used once, on a match)."""
    if c16:
        qv = np.asarray(qidx, dtype=np.int64)
        vals_rot = np.concatenate((idx[:n], _differential(idx)[n:]))
        return _descramble_np(_interleave4(vals_rot, qv), descramble_tap(role))
    vals = np.concatenate((idx[:n], _differential(idx)[n:]))
    return _descramble_np(_interleave(vals), descramble_tap(role))


def decode_after_trn(idx: np.ndarray, end_estimate: int, role: str, sync_ones: int = 17,
                     c16: bool = False, qidx=None, coded: bool = False):
    """Find where the TRN really ends: the descrambled bits there begin an MP frame (17 sync ones, a 0 start bit,
    a type bit, and a valid CRC).  Returns (trn_length, descrambled_bits_from_there) or None.

    Only the ``sync_ones + 1`` descrambled bits at each candidate end are inspected first, and the
    descrambler is memoryless with a 23-bit lookbehind, so a short window of raw symbols around the
    candidate range is enough. Search both the estimated boundary and the latest batch.
    Failed scans cost the same regardless of the length of the preceding training.

    The 4-point TRN's descramble noise can spuriously produce ``sync_ones`` ones followed by a 0, so a
    candidate is only accepted once it parses as a whole MP frame (CRC and all) - which a shifted
    estimate never does.  ``c16`` selects the 16-point constellation (4 scrambled bits per symbol:
    I1,I2,Q1,Q2), in which case ``qidx`` supplies the quarter-superconstellation index per symbol
    (rotation bits in ``idx`` are differential after the TRN).  ``coded``: they are in the TRN as well (TrnStart)."""
    idx = np.asarray(idx, dtype=np.int64)
    n_sym = idx.size
    span = sync_ones + 1
    cands = [n for n in range(max(end_estimate - 24, 2), end_estimate + 24) if n < n_sym]
    if not cands:
        return None
    sync = np.array([1] * sync_ones + [0], dtype=np.int64)
    import v34_mp
    bpn = 4 if c16 else 2
    before = 13 if coded else 0                  # the descrambler looks back over 12 symbols at most

    def rest(n):
        return _full_descramble(idx, role, 0 if coded else n, c16=c16, qidx=qidx)[bpn * n:].tolist()
    for n in cands:
        seg = _descramble_at(idx, role, n, span, abs_end=n - before, c16=c16, qidx=qidx)
        if seg.size != span or not np.array_equal(seg, sync):
            continue
        # A sync hit is necessary but not sufficient: parse a full MP frame (up to 188 bits) at this
        # offset so a spurious run of ones in the TRN descramble cannot be mistaken for the boundary.
        frame_bits = _descramble_at(idx, role, n, 188 + 4, abs_end=n - before, c16=c16, qidx=qidx)
        if frame_bits.size >= 88 and v34_mp.parse_mp(frame_bits) is not None:
            return n, rest(n)
    # The first MP frame after TRN can be damaged -- by our own echo landing on it (a far-end hybrid and a long
    # round trip: V.56bis 1c-like lines failed exactly here), or by a burst -- while the repeats behind it are
    # clean. MP frames follow each other back to back, so accept the estimated boundary once any frame within
    # the next few frame lengths parses with a valid CRC. The descrambler resynchronises on its own and the
    # frame parser resyncs on the sync pattern; B1/E positions are counted from this boundary, so they stay
    # consistent with it.
    n = min(max(end_estimate, 2), n_sym - 1)
    window = 4 * (188 + 4)
    # The first complete MP may arrive well after this window. Also scan
    # the newest batch, overlapping by a full Type 1 frame so no frame can
    # straddle scans unseen. Keep enough differential history for both
    # descrambler taps. The original split still anchors E and B1.
    windows = [(n, window)]
    tail = max(n, n_sym - P4_TRN_SCAN_INTERVAL - 188 // bpn)
    if (n_sym - n) * bpn > window:
        windows.append((tail, (n_sym - tail) * bpn))
    for start, size in windows:
        bits = _descramble_at(idx, role, start, size, abs_end=max(n - before, start - 12),
                               c16=c16, qidx=qidx)
        if bits.size < 88:
            continue
        candidates = sliding_window_view(bits[:bits.size - 88 + span], span)
        for p in np.flatnonzero((candidates == sync).all(axis=1)):
            if v34_mp.parse_mp(bits[p:p + 188]) is not None:
                return n, rest(n)
    return None


class InputPowerGuard:
    """Preserve feedback state across input fades; power return is not lock qualification."""
    ENTER_RATIO = 1e-4
    EXIT_RATIO = 4e-4
    RETURN_SYMBOLS = 8
    MIN_REFERENCE_SAMPLES = 32
    DATA_WINDOWS = 128, 1024        # data windows the expected spread counts for, and over how many it is measured
    NORMAL_HOLD = 12_000_000        # symbols of normal data between two windows as low as the band: about an hour

    def __init__(self, mode='silence'):
        if mode not in ('silence', 'fade'):
            raise ValueError('unknown input power guard mode')
        self.mode = mode
        if mode == 'fade':
            self.ENTER_RATIO, self.EXIT_RATIO = .25, .5
        self.training = deque(maxlen=128)
        self.reference = None
        self.reference_samples = 0
        self.armed = False
        self.holding = False
        self.release_enabled = True
        self.return_count = 0
        self.events = self.held_symbols = self.longest_hold = self.current_hold = 0
        self.power_returns = 0
        self.edge_band = False      # training receivers: hold band from the reference's own measured spread
        self.edge_floor = None
        self.rereferences = 0
        self._data = None           # what the data's own power does, once it is data: begin_data
        self._steady = []           # energies of a hold that sees steady, non-silent power (a level step, not a loss)

    def use_edge_band(self, window_symbols):
        """Hold on any window the silence has reached, not only a fully silent one.

        The band stays on into data mode. Going back to the silence thresholds there (release 8 symbols after
        4e-4 power) let edge windows adapt on a data-mode gap and the caller decoded noise for the rest of the
        call (gaps at 7-8 s: 115 -> 100/115; 2 % loss 12 -> 7/12; 2026-11-27).
        A training signal (phase-3/4 TRN, J) arrives at a steady power. A window straddling a lost frame's edge is
        part silence: far above the ~-40 dB silence ratio, so the decision-directed update ran on it, the normalised
        step swung the taps, and the centroid loop then slipped the clock by whole symbols (4-7 per loss, seed 6 at
        2 % loss toward the caller, 2026-11-27). With the band taken from the TRN's own clean power spread, hold
        below half that floor and release only once the whole window has been back at the floor.
        """
        self.edge_band = True
        self.RETURN_SYMBOLS = max(type(self).RETURN_SYMBOLS, int(window_symbols))
        if self.reference is not None:
            self._set_edge_ratios()

    def _set_edge_ratios(self):
        if self.edge_floor is None:
            self.edge_floor = float(min(self._reference_samples)) / self.reference
        self.ENTER_RATIO = 0.5 * self.edge_floor
        self.EXIT_RATIO = 0.9 * self.edge_floor

    def begin_data(self):
        """The signal is data from here on, or data of another constellation. TRN arrives at an even power, data does
        not: over the 12 symbols of the answerer's window it falls below half the training's several times a minute.
        Each time the receiver held, a quality window was lost, and some holds took the dip for a new level (answered
        calls of 2026-12-23: 36 holds in one of them). So measure how far the data's own power spreads, and open the
        band as far as that takes, starting from the power of a constellation that fills a disc evenly: a variance of
        1/3 for each symbol. A window long enough to even it out (the caller's) keeps the band of the TRN."""
        if self.edge_band and self.reference:
            self._data = dict(windows=self.DATA_WINDOWS[0], mean=self.reference,
                              var=self.reference ** 2 / (3 * self.RETURN_SYMBOLS), skip=0)
            self._set_data_ratios()

    def _learn_data(self, energy):
        """One symbol of data that is not held. Windows a whole window apart are independent."""
        d = self._data
        d['skip'] += 1
        if d['skip'] < self.RETURN_SYMBOLS or not energy > 0:
            return
        d['skip'] = 0
        d['windows'] += 1
        weight = 1 / min(d['windows'], self.DATA_WINDOWS[1])
        off = min(energy, 2 * d['mean']) - d['mean']    # as far up as silence is down: a click is loud
        d['mean'] += weight * off
        d['var'] += weight * (off * off - d['var'])
        if d['windows'] % 16 == 0:
            self._set_data_ratios()

    def _set_data_ratios(self):
        self._set_edge_ratios()
        enter = self._lowest_normal(self.NORMAL_HOLD / self.RETURN_SYMBOLS)
        if enter < self.ENTER_RATIO:
            self.ENTER_RATIO = max(enter, type(self).ENTER_RATIO)
            # Back once a window is as high as all but one in a thousand: asking for more only makes the hold longer.
            self.EXIT_RATIO = max(min(self._lowest_normal(1000), self.EXIT_RATIO), type(self).EXIT_RATIO)

    def _lowest_normal(self, windows):
        """How low, against the reference, one in ``windows`` data windows gets if their power is normally distributed.
        The power of a constellation has no longer tail downwards than that, so this errs towards not holding."""
        d = self._data
        return (d['mean'] - NormalDist().inv_cdf(1 - 1 / windows) * math.sqrt(d['var'])) / self.reference

    def ready(self):
        """Enough input-power samples for a reference: arming now gives a guard that can hold."""
        return len(self.training) >= self.MIN_REFERENCE_SAMPLES

    def observe_training(self, energy):
        if not self.armed and math.isfinite(energy) and energy > 0:
            self.training.append(float(energy))

    def arm(self, *, hold=False):
        if self.armed:
            return
        self.armed = True
        self.reference_samples = len(self.training)
        if len(self.training) >= self.MIN_REFERENCE_SAMPLES:
            self.reference = float(np.median(self.training))
            self._reference_samples = tuple(self.training)
            if self.edge_band and self.reference > 0:
                # A lost frame during collection must not set the floor (or, with enough of it, the reference):
                # keep the samples near the median. Clean TRN windows sit at 0.95-1.08 of it.
                kept = [x for x in self.training if 0.5 * self.reference <= x <= 2.0 * self.reference]
                if len(kept) >= self.MIN_REFERENCE_SAMPLES // 2:
                    self.reference = float(np.median(kept))
                    self._reference_samples = tuple(kept)
            if self.edge_band and self.reference > 0:
                self._set_edge_ratios()
        self.training.clear()
        self.holding = bool(hold)
        self.release_enabled = not hold
        if hold:
            self.events += 1

    def enable_release(self):
        """Permit an explicitly held feedback loop to recover on signal return."""
        self.release_enabled = True
        # A CRC-valid protocol frame is stronger evidence of signal return
        # than a power measurement when no training reference was available.
        if self.reference is None:
            self.holding = False

    def hold(self, energy):
        if self.reference is None:
            return self.holding
        if not self.holding and (not math.isfinite(energy) or energy < self.ENTER_RATIO*self.reference):
            self.holding = True
            self.events += 1
            self.current_hold = 0
        if self.holding and self.edge_band and self.release_enabled and self._level_step(energy):
            return self.holding
        if self.holding:
            if not self.release_enabled:
                self.current_hold += 1
                self.held_symbols += 1
                self.longest_hold = max(self.longest_hold, self.current_hold)
                return True
            self.return_count = (self.return_count+1 if math.isfinite(energy)
                                 and energy >= self.EXIT_RATIO*self.reference else 0)
            if self.return_count >= self.RETURN_SYMBOLS:
                self.holding = False
                self.return_count = 0
                self.power_returns += 1
                self.current_hold = 0
            else:
                self.current_hold += 1
                self.held_symbols += 1
                self.longest_hold = max(self.longest_hold, self.current_hold)
        elif self._data is not None:
            self._learn_data(energy)
        return self.holding

    def _level_step(self, energy):
        """True after re-referencing: the hold has seen steady, non-silent power for longer than any lost-frame edge.

        A lost frame takes the window to silence within half a window; a window straddling its edge ramps. Power that
        stays above the silence ratio and within a factor of 1.5 of itself for two half-windows is the line at a new
        level; without this a lasting drop of more than ~3 dB would hold the receiver for the rest of the call."""
        if not math.isfinite(energy) or energy < type(self).EXIT_RATIO * self.reference:
            self._steady = []
            return False
        self._steady.append(float(energy))
        mid = float(np.median(self._steady))
        if not all(mid / 1.5 <= x <= mid * 1.5 for x in self._steady):
            self._steady = [float(energy)]
            return False
        if len(self._steady) < 2 * self.RETURN_SYMBOLS:
            return False
        self.reference = mid
        if self._data is not None:
            self.begin_data()
        self._steady = []
        self.rereferences += 1
        self.holding = False
        self.return_count = 0
        self.power_returns += 1
        self.current_hold = 0
        return True

    def report(self):
        return dict(mode=self.mode, armed=self.armed, reference_window_energy=self.reference,
            reference_samples=self.reference_samples,
            reference_source='median positive pre-data adaptive window energy',
            reference_available=self.reference is not None, feedback_held=self.holding,
            edge_band=self.edge_band, edge_floor=self.edge_floor, rereferences=self.rereferences,
            release_enabled=self.release_enabled,
            events=self.events, held_symbols=self.held_symbols, longest_hold_symbols=self.longest_hold,
            power_returns=self.power_returns, entry_ratio=self.ENTER_RATIO,
            exit_ratio=self.EXIT_RATIO, return_symbols=self.RETURN_SYMBOLS,
            recovery_scope='input power restored; carrier/timing/payload reacquisition not qualified')


class SymbolEq:
    """Streaming adaptive T/2 equalizer with carrier PLL and tap-centroid timing slips.

    Window for symbol k: samples of the complex baseband ``R._z`` at t_k + (j - span) * T/2, j = 0..2*span-1, with
    t_k = lag + (LEAD + k + delay) * spl + dt. The taps start from the least-squares solution (``R.train*``); every
    symbol they are adapted with NLMS against a known or decided symbol, the phase of the output is tracked by a
    second-order PLL, and when the energy centroid of the taps walks away from the centre by more than ~1 sample the
    window moves by half a symbol (taps shifted) - which follows a sample clock offset of any size.
    """

    decision_stats = None                 # set by begin_data_tracking
    residual_tap = None                   # KnownSignalEcho: gets every decided symbol's error (v34_rate_live)

    def __init__(self, R: Phase3Rx, k_start: int, mu: float | None = None, kp: float | None = None, ki: float | None = None,
                 timing_mode: str | None = None):
        import os
        kp_explicit = kp is not None or 'V34_KP' in os.environ
        ki_explicit = ki is not None or 'V34_KI' in os.environ
        mu = float(os.environ.get('V34_MU', 0.2)) if mu is None else mu
        kp = float(os.environ.get('V34_KP', 0.01)) if kp is None else kp
        ki = float(os.environ.get('V34_KI', 5e-6)) if ki is None else ki
        # Data mode tracks timing from the decision gradient (data-gradient): the tap-centroid loop follows
        # noise-driven tap wander below ~22 dB SNR and walks the window off the symbol (V34_CLOCK_ISOLATION.md,
        # 2026-11-25 addendum). Acquisition still uses the centroid loop in both modes.
        requested_mode = timing_mode or os.environ.get('V34_TIMING_MODE', 'data-gradient')
        if requested_mode not in ('centroid','gradient','data-gradient'):
            raise ValueError('unknown timing mode')
        self.data_timing_mode = requested_mode
        self.timing_mode = 'centroid' if requested_mode == 'data-gradient' else requested_mode
        if self.timing_mode == 'gradient':
            # Preserve the tested gradient defaults, but let explicit loop-gain
            # overrides isolate timing recovery from carrier-loop behavior.
            if not kp_explicit:
                kp = max(kp, .03)
            if not ki_explicit:
                ki = max(ki, 5e-5)
        self.R = R
        self.span = R._span
        self.L = 2 * self.span
        self.h = np.array(R.taps, dtype=complex)
        self.k = k_start
        self.dt = 0.0
        self.phase = 0.0
        self.freq = 0.0
        self.mu, self.kp, self.ki = mu, kp, ki
        self.adapt = True
        self.last_window: np.ndarray | None = None
        # V.90's known upstream B1 may freeze feedback while still integrating
        # a stale carrier-frequency estimate. Its complex gain fit can absorb
        # a fixed phase, but not that artificial phase ramp across the burst.
        self.hold_carrier_phase = False
        from v34_equalizer_backend import selected
        arithmetic=selected()
        self._rust_interp=arithmetic.interpolate if arithmetic is not None else None
        self._rust_feedback=arithmetic.feedback if arithmetic is not None else None
        self._rust_centroid=arithmetic.centroid if arithmetic is not None else None
        self.arithmetic_backend='rust' if arithmetic is not None else 'legacy'
        if (os.environ.get('V34_NATIVE_DECISION_FEEDBACK')=='1'
                and self._rust_feedback is not None):
            raise ValueError('V34_NATIVE_DECISION_FEEDBACK requires the legacy equalizer backend')
        # Clock correction can require a fresh sinc window every symbol.
        # Preserve the NumPy reference/default; warm this opt-in in the DCE.
        self._native_interp = False
        self._native_trajectory_window = None
        # Our compiled module has these pieces as well. With it nothing here needs Numba: a second and 100 MB to load.
        self._own = dsp_native.without_numba('V34_NATIVE', 'interpolate') is not None
        if os.environ.get('V34_SYMBOL_INTERP_NATIVE') == '1' and self._own:
            self._native_interp = True
        elif os.environ.get('V34_SYMBOL_INTERP_NATIVE') == '1':
            from v34_interp_native import njit, trajectory_window
            self._native_interp = njit is not None
            if self._native_interp:
                self._native_trajectory_window = trajectory_window
        guard_mode = os.environ.get('V34_INPUT_POWER_GUARD')
        self._input_guard = (InputPowerGuard('fade' if guard_mode == 'fade' else 'silence')
                             if guard_mode in ('1', 'fade') else None)
        self.last_input_power = None
        # Keep the historical combined NLMS/PLL switch, and provide a separate
        # tap switch for diagnostics and controlled adaptation experiments.
        self.adapt_nlms = True
        self.adapt_taps = True
        self._tap_update_error_threshold = None
        self._tap_update_error_stats = None
        self.slips = 0
        # Rare-event trace for diagnosing large timing corrections. Disabled by
        # default; when enabled it records only actual half-symbol slips.
        self._timing_slip_trace = (deque(maxlen=256)
                                   if os.environ.get('V34_TIMING_SLIP_TRACE') == '1'
                                   else None)
        self._timing_state_trace = (deque(maxlen=512)
                                    if os.environ.get('V34_TIMING_SLIP_TRACE') == '1'
                                    else None)
        self._timing_anomaly_trace = (deque(maxlen=64)
                                      if os.environ.get('V34_TIMING_SLIP_TRACE') == '1'
                                      else None)
        self._timing_low_power_trace = (deque(maxlen=64)
                                       if os.environ.get('V34_TIMING_SLIP_TRACE') == '1'
                                       else None)
        self._timing_previous_tap_energy = None
        self._timing_data_window_reference = None
        self.kff = float(os.environ.get('V34_KFF', 0.0))
        self.cf = 0.0
        self.cdead = float(os.environ.get('V34_CDEAD', 0.15))
        self.calpha = float(os.environ.get('V34_CALPHA', 0.03))
        self.c0 = None
        self.vel = 0.0                                      # window velocity, samples per symbol
        self.ktp = float(os.environ.get('V34_KTP', 0.0))
        self.kti = float(os.environ.get('V34_KTI', 0.0))
        self._n = 0
        self._gradient_rows = []
        self._gradient_error = 0.0
        self._gradient_information = 0.0
        self._offs = (np.arange(self.L) - self.span) * R.spl / 2
        self._interp_spl = R.spl
        self._interp_offs = self._offs.copy()
        self._grid = None
        self._g_zlen = -1
        self._g_k0 = 0
        self._g_shift = 0
        self._g_dt = 0.0
        self._g_spl = R.spl
        # Opt-in: keep the batched interpolation grid valid while the timing NCO moves at a learned velocity.
        self._traj = os.environ.get('V34_TRAJECTORY_GRID') == '1'
        self._native_feedback = os.environ.get('V34_NATIVE_FEEDBACK') == '1'
        self._native_decision_feedback = os.environ.get('V34_NATIVE_DECISION_FEEDBACK') == '1'
        if self._native_decision_feedback and not self._native_feedback:
            raise ValueError('V34_NATIVE_DECISION_FEEDBACK requires V34_NATIVE_FEEDBACK=1')
        self._native_feedback_kernel = None
        self._native_window_energy = None
        self._step_profile = (_SymbolEqStepProfile()
                              if os.environ.get('V34_EQ_STEP_PROFILE') == '1' else None)
        self._g_vel = 0.0
        self._dgrid = None
        self._g_traj = False
        self._g_built_k = -10**9
        self._res_key = None
        self._res = None
        self._d2grid = None
        self._tj_k = -1                                    # symbol whose window the trajectory grid served
        self._tj_i = 0
        self._tj_dev = 0.0
        self._g_origin = 0
        self._g_zlen = -1
        from v34_transport import gap_recovery_enabled
        combined_recovery=gap_recovery_enabled()
        if combined_recovery:
            gap_mode,erasure_mode,traceback_hold='hold','1','1'
        else:
            gap_mode=os.environ.get('V34_GAP_FEEDBACK','0')
            erasure_mode=os.environ.get('V34_GAP_TRELLIS_ERASURE','0')
            traceback_hold=os.environ.get('V34_GAP_TRELLIS_HOLD','0')
        if erasure_mode not in ('0','1'):
            raise ValueError('V34_GAP_TRELLIS_ERASURE must be 0 or 1')
        if traceback_hold not in ('0','1'):
            raise ValueError('V34_GAP_TRELLIS_HOLD must be 0 or 1')
        if traceback_hold=='1' and erasure_mode!='1':
            raise ValueError('V34_GAP_TRELLIS_HOLD requires V34_GAP_TRELLIS_ERASURE=1')
        if erasure_mode=='1' and gap_mode=='0':gap_mode='observe'
        self._transport_guard=FeedbackValidity(gap_mode) if gap_mode!='0' else None
        self.last_transport_tainted=False

    GRID = 128                                            # symbols interpolated per batch
    DATA_GRID = 192                                       # in data, where two packets come at a time: 40 ms and some
    MARGIN = 6                                            # spare T/2 samples either side for slips

    def _build_grid(self, trajectory: bool = False) -> None:
        """Interpolate the baseband once onto the T/2 grid for the next GRID symbols (windows overlap heavily).

        With ``trajectory`` the grid follows the predicted timing path dt + vel*(symbols ahead), and a derivative
        grid is kept so each window can add its exact first-order residual (see ``window``)."""
        profile = self._step_profile
        if profile is not None:
            wall_started = time.perf_counter_ns()
            cpu_started = time.thread_time_ns()
        if self.decision_stats is not None:
            self.GRID = self.DATA_GRID
        R = self.R
        half = R.spl / 2
        t0 = R.lag + (R.LEAD + self.k + R.delay) * R.spl + self.dt
        most, before = 2 * self.GRID + self.L + 2 * self.MARGIN, self.MARGIN + self.span
        native = None
        if trajectory and profile is None and not getattr(self, '_clock_capture', False) and len(R._z):
            native = dsp_native.module("V34_NATIVE", "v34_grid_along")
        if native is not None:                             # the same places as below, worked out over there
            step, origin = half + self.vel / 2, getattr(R, '_bb_origin', 0)
            self._grid, self._dgrid, self._d2grid = native.v34_grid_along(
                np.ascontiguousarray(R._z, dtype=complex), t0 - before * step - origin, step, len(R._z) - 1 - 6,
                self.L + 2 * self.MARGIN + 2, most)
            if not (self.timing_mode == 'gradient' or self.data_timing_mode == 'data-gradient'):
                self._d2grid = None
            self._grid_built(trajectory)
            return
        x = _grid_places(most, before)
        pos = t0 + x * half
        if trajectory:
            pos = pos + self.vel * x / 2
            # Buffered data ends soon after the current symbol (the buffer is rebuilt every chunk), so interpolate
            # only the entries the data can serve; keep at least one full window plus margins.
            last = len(R._z) - 1 - 6 + getattr(R, '_bb_origin', 0)
            keep = max(self.L + 2 * self.MARGIN + 2, int(np.searchsorted(pos, last, side='right')))
            pos = pos[:keep]
        origin = getattr(R, '_bb_origin', 0)
        self._d2grid = None
        if trajectory:
            if self.timing_mode == 'gradient' or self.data_timing_mode == 'data-gradient':
                self._grid, self._dgrid, self._d2grid = interp_pair(R._z, pos-origin, second=True)
            else:
                self._grid, self._dgrid = interp_pair(R._z, pos-origin)
        else:
            self._grid = (self._rust_interp(R._z,pos-origin) if self._rust_interp is not None
                          else interp(R._z, pos-origin))
            self._dgrid = None
        self._grid_built(trajectory)
        if getattr(self, '_clock_capture', False):
            lo = int(np.floor(pos.min()))-8
            hi = int(np.ceil(pos.max()))+9
            indices = np.clip(np.arange(lo, hi)-self._g_origin, 0, len(R._z)-1)
            self._clock_grid_source = (lo, R._z[indices].copy(), pos)
        if profile is not None:
            profile.add_grid_build({
                'wall_us': (time.perf_counter_ns() - wall_started) / 1000.0,
                'thread_cpu_us': (time.thread_time_ns() - cpu_started) / 1000.0,
                'input_samples': len(R._z),
                'position_count': len(pos),
                'equalizer_span': self.span,
                'trajectory': bool(trajectory),
            })

    def _grid_built(self, trajectory: bool) -> None:
        """The grid begins at the present symbol and its timing."""
        self._g_traj = trajectory
        self._g_vel = self.vel if trajectory else 0.0
        self._g_built_k = self._g_k0 = self.k
        self._g_origin = getattr(self.R, '_bb_origin', 0)
        self._g_shift = 0
        self._g_dt = self.dt
        self._g_spl = self.R.spl

    TRAJECTORY_TOLERANCE = .02                            # samples; beyond this the first-order residual is not used
    TRAJECTORY_REBUILD_SPACING = 16                       # symbols between rebuilds before falling back to direct windows

    def _rebuild_trajectory(self) -> bool:
        """Cut a new trajectory grid at the current symbol. False: use exact windows for now."""
        if self.k - self._g_built_k < self.TRAJECTORY_REBUILD_SPACING and self._g_traj:
            return False                                   # timing is moving faster than the grid can follow: stay exact
        self._g_zlen = len(self.R._z)
        self._build_grid(trajectory=True)
        if not self._g_traj or self._dgrid is None:
            return False                                   # a diagnostic hook replaced the batch with an exact one
        self._g_k0, self._g_shift, self._g_dt, self._g_spl = self.k, 0, self.dt, self.R.spl
        return True

    def _trajectory_window(self, k: int):
        """Window for symbol ``k`` from the trajectory grid, or None to use the exact per-window path.

        The grid holds the baseband on the T/2 grid along dt0 + vel*(symbols ahead). Window ``k`` needs the same
        positions shifted by r_m = -vel*(shift + m - span)/2 plus the deviation of the live dt from the predicted
        one, both small, so ``grid + shift * dgrid`` is exact to second order (relative error below 1e-5 for the
        velocities a sampling-clock drift produces).
        """
        R = self.R
        half = R.spl / 2
        # Lean fast path: valid trajectory grid on unchanged buffered data and a deviation within tolerance.
        if self._g_traj and self._g_zlen == len(R._z) and self._g_origin == getattr(R, '_bb_origin', 0):
            j = k - self._g_k0
            if 0 <= j < self.GRID:
                deviation = self.dt - (self._g_dt + self._g_shift * half + self._g_vel * j)
                if -self.TRAJECTORY_TOLERANCE <= deviation <= self.TRAJECTORY_TOLERANCE:
                    i = 2 * j + self._g_shift + self.MARGIN
                    if i >= 0 and i + self.L <= len(self._grid):
                        if self._res_key != (self._g_shift, self._g_vel):
                            self._res_key = (self._g_shift, self._g_vel)
                            self._res = -self._g_vel * (self._g_shift + np.arange(self.L) - self.span) / 2
                        self._tj_k, self._tj_i, self._tj_dev = k, i, deviation
                        if self._native_trajectory_window is not None:
                            return self._native_trajectory_window(
                                self._grid[i:i + self.L], self._dgrid[i:i + self.L],
                                self._res, deviation)
                        return self._grid[i:i + self.L] + (self._res + deviation) * self._dgrid[i:i + self.L]
        rebuild = (self._grid is None or not self._g_traj or self._g_zlen != len(self.R._z)
                   or getattr(self, '_g_origin', 0) != getattr(self.R, '_bb_origin', 0)
                   or not (0 <= k - self._g_k0 < self.GRID))
        deviation = None
        if not rebuild:
            predicted = self._g_dt + self._g_shift * half + self._g_vel * (k - self._g_k0)
            deviation = self.dt - predicted
            rebuild = abs(deviation) > self.TRAJECTORY_TOLERANCE
        if rebuild:
            if not self._rebuild_trajectory():
                return None
            deviation = 0.0
        i = 2 * (k - self._g_k0) + self._g_shift + self.MARGIN
        if i < 0 or i + self.L > len(self._grid):
            return None
        key = (self._g_shift, self._g_vel)
        if getattr(self, '_res_key', None) != key:
            self._res_key = key
            self._res = -self._g_vel * (self._g_shift + np.arange(self.L) - self.span) / 2
        grid = self._grid[i:i + self.L]
        derivative = self._dgrid[i:i + self.L]
        self._tj_k, self._tj_i, self._tj_dev = k, i, deviation
        if self._native_trajectory_window is not None:
            return self._native_trajectory_window(grid, derivative, self._res, deviation)
        return grid + (self._res + deviation) * derivative

    def _interpolate(self, positions):
        if self._rust_interp is not None:
            return self._rust_interp(self.R._z,positions)
        if getattr(self, '_native_interp', False):
            return native_interpolator()(self.R._z, positions)
        return interp(self.R._z, positions)

    def window(self, k: int) -> np.ndarray:
        # Integer half-symbol slips are represented by _g_shift. Any remaining
        # fractional correction must reach interpolation immediately, including
        # while taps are frozen. A stale batch otherwise silently delays the NCO.
        represented_dt = self._g_dt + self._g_shift * self.R.spl / 2
        self._tj_k = -1
        if (self._traj and not getattr(self, '_clock_capture', False)
                and (abs(self.vel) > 1e-12 or (self._g_traj and abs(self._g_vel) > 1e-12))
                and self.R.spl == self._g_spl):
            window = self._trajectory_window(k)
            if window is not None:
                return window
        if abs(self.dt - represented_dt) > 1e-12 or self.R.spl != self._g_spl:
            # Interpolate only this window while the fractional NCO moves.
            # Rebuilding all 128 symbols for each feedback update wastes most
            # of the batch and can delay real-time media processing.
            center = self.R.lag + (self.R.LEAD+k+self.R.delay)*self.R.spl+self.dt
            if self._interp_spl != self.R.spl:
                self._interp_spl = self.R.spl
                self._interp_offs = (np.arange(self.L)-self.span)*self.R.spl/2
            return self._interpolate(center+self._interp_offs
                          -getattr(self.R, '_bb_origin', 0))
        if (self._grid is None or not (0 <= k - self._g_k0 < self.GRID)
                or self._g_zlen != len(self.R._z)
                or getattr(self, '_g_origin', 0) != getattr(self.R, '_bb_origin', 0)):
            self._g_zlen = len(self.R._z)
            self._grid = None
        if self._grid is None:
            self._build_grid()
        i = 2 * (k - self._g_k0) + self._g_shift + self.MARGIN
        if i < 0 or i + self.L > len(self._grid):
            # Timing slips can exhaust the spare samples before GRID symbols
            # have been consumed. Rebase at the current timing position so
            # NumPy never returns a truncated (or negative-indexed) window.
            self._build_grid()
            i = self.MARGIN
        return self._grid[i:i + self.L]

    def timing_snapshot(self) -> dict:
        """Internal trace in recording samples; no expected symbols required."""
        energy = abs(self.h)**2
        centroid = float(np.dot(np.arange(self.L), energy)/max(energy.sum(), 1e-30)-self.span)
        held = self._input_guard is not None and self._input_guard.holding
        result = dict(symbol=self.k, sample_position=float(self.R.lag +
            (self.R.LEAD+self.k+self.R.delay)*self.R.spl+self.dt),
            samples_per_symbol=float(self.R.spl+self.vel), timing_offset_samples=float(self.dt),
            timing_velocity=float(self.vel), tap_centroid=centroid, slips=self.slips,
            carrier_phase=float(self.phase), carrier_radians_per_symbol=float(self.freq),
            carrier_phase_held=bool(self.hold_carrier_phase),
            tap_adaptation=bool(self.adapt and self.adapt_nlms and self.adapt_taps and not held),
            tap_update_error_threshold=self._tap_update_error_threshold,
            carrier_tracking=bool(self.adapt and self.adapt_nlms and not held),
            timing_feedback=bool(self.adapt and not held),
            timing_mode=self.timing_mode, timing_gradient_error=self._gradient_error,
            timing_gradient_information=self._gradient_information)
        if self._input_guard is not None:
            result['input_power_guard'] = self._input_guard.report()
        return result

    def begin_data_tracking(self, precoded: bool) -> None:
        """Activate data timing after B1, preserving oscillator position/state.

        Precoder decision feedback amplifies erroneous phase targets, so retain
        the conservative carrier gains there. Clear observations from the old
        constellation and gain domain when B1 normalization changes the taps.
        """
        self._gradient_rows=[]
        # Data-mode decision error, in B1's held-out domain (taps normalized by B1's gain): the live line quality
        # the rate ladder reads (v34_quality). Symbols the input guard holds are left out.
        self.decision_stats=[0.0,0.0,0]       # sum |decision - output|^2, sum |decision|^2, symbols
        if self._input_guard is not None:
            self._input_guard.arm()
            self._input_guard.begin_data()
        # The centered 81-tap input FIR revises its last 40 samples when
        # another packet arrives. Data decisions must use settled filtered
        # samples, so changing packet/poll cadence cannot change their input.
        self._filter_future=40
        # B1 refinement can reshape the taps. The training centroid is then
        # an obsolete timing reference: treating that fit change as clock drift
        # drives the sampling window away from an already qualified boundary.
        # Rebase the measurement without moving the NCO or either oscillator.
        energy=abs(self.h)**2
        self.c0=float(np.dot(np.arange(self.L),energy)/max(float(energy.sum()),1e-30)-self.span)
        self.cf=0.
        guard=getattr(self,'_transport_guard',None)
        if precoded and guard is not None:guard.precoded_data()
        if self._timing_anomaly_trace is not None:
            # Ignore the expected B1-refinement tap change; measure growth from
            # the stable data-phase starting solution instead.
            self._timing_previous_tap_energy = float(energy.sum())
            initial_window = self.window(self.k)
            self._timing_data_window_reference = float(np.vdot(initial_window, initial_window).real)
        if self.data_timing_mode == 'data-gradient':
            self.timing_mode='gradient'
            if not precoded:self.kp,self.ki=max(self.kp,.03),max(self.ki,5e-5)

    def tracking_state(self) -> dict:
        """What the loops have learned, as of symbol ``k`` (v34_rollback)."""
        return dict(k=self.k, h=self.h.copy(), phase=self.phase, freq=self.freq, vel=self.vel, dt=self.dt,
                    c0=self.c0, cf=self.cf, slips=self.slips)

    def restore_tracking(self, state: dict, freq: float, vel: float) -> None:
        """Go back to ``state`` between symbols, its carrier and clock carried forward to the current symbol at
        ``freq`` and ``vel`` (as ``step`` advances them). The symbol counter, guards and statistics run on."""
        ahead = self.k - state['k']
        R = self.R
        self.h[:] = state['h']
        self.c0, self.cf = state['c0'], state['cf']
        self.freq, self.vel = freq, vel
        self.phase = state['phase'] + freq * ahead
        feed_forward = self.kff * (freq * R.baud / (2 * math.pi)) / R.fc * R.spl
        self.dt = state['dt'] + (vel + feed_forward) * ahead
        self._gradient_rows = []
        self._gradient_error = self._gradient_information = 0.0
        # every interpolation batch was cut along the old clock
        self._grid = self._dgrid = self._d2grid = self._res_key = None
        self._g_traj, self._g_shift, self._g_vel, self._tj_k = False, 0, 0.0, -1

    def available(self) -> int:
        """Number of symbols for which the whole window lies inside the baseband buffer."""
        R = self.R
        last = (len(R._z) + getattr(R, '_bb_origin', 0) - getattr(self,'_filter_future',0)
                - 8 - R.lag - self._offs[-1] - self.dt) / R.spl - R.LEAD - R.delay
        return int(last)

    def step(self, desired: complex | None = None, decide=None, *, _window=None) -> complex:
        profile = self._step_profile
        sampled = profile is not None and self.k % 256 == 0
        sampled_timing_state = self._timing_state_trace is not None and self.k % 1024 == 0
        t0 = time.perf_counter_ns() if sampled else 0
        # The diagnostic observer may supply the window it just obtained for
        # this step, before any adaptation. Avoid interpolating it twice.
        w = self.window(self.k) if _window is None else _window
        self.last_window = w                               # what this symbol was read from (Phase4Receiver.trn_rows)
        if (self._timing_low_power_trace is not None and
                self._timing_data_window_reference is not None):
            input_power = float(np.vdot(w, w).real)
            if input_power < self._timing_data_window_reference * InputPowerGuard.ENTER_RATIO:
                R = self.R
                center = float(R.lag + (R.LEAD + self.k + R.delay) * R.spl + self.dt)
                positions = center + (np.arange(self.L) - self.span) * R.spl / 2
                origin = int(getattr(R, '_bb_origin', 0))
                direct_window = self._interpolate(positions - origin)
                direct_power = float(np.vdot(direct_window, direct_window).real)
                lo = max(0, int(math.floor(positions[0] - origin)))
                hi = min(len(R._z), int(math.ceil(positions[-1] - origin)) + 1)
                buffered = R._z[lo:hi]
                self._timing_low_power_trace.append(dict(
                    symbol=int(self.k), input_window_power=input_power,
                    data_reference_window_power=float(self._timing_data_window_reference),
                    sample_position=center, window_sample_start=float(positions[0]),
                    window_sample_end=float(positions[-1]), baseband_origin=origin,
                    baseband_sample_end=origin + len(R._z),
                    buffer_slice_power=float(np.vdot(buffered, buffered).real),
                    direct_interpolated_power=direct_power,
                    live_vs_direct_window_relative_error=float(np.linalg.norm(w-direct_window) /
                        math.sqrt(max(input_power,direct_power,1e-30)))))
        t1 = time.perf_counter_ns() if sampled else 0
        power = None
        held = False
        if self._input_guard is not None:
            if self._native_feedback and not self._own:
                if self._native_window_energy is None:
                    from v34_feedback_native import window_energy
                    self._native_window_energy = window_energy
                power = self._native_window_energy(w)
            else:
                power = float(np.vdot(w, w).real)
            if self._input_guard.armed:
                held = self._input_guard.hold(power)
                if held:
                    # Do not mix derivative observations from either side of a fade.
                    self._gradient_rows = []
            elif self.adapt and self.k % getattr(self, '_guard_sample_every', 16) == 0:
                self._input_guard.observe_training(power)
        self.last_input_power = power
        transport=getattr(self,'_transport_guard',None)
        tainted=False
        if transport is not None:
            tainted=transport.tainted(self)
            self.last_transport_tainted=bool(tainted)
        before=(self.h.copy(),self.phase,self.freq,self.vel) if tainted else None
        hold_carrier=bool(tainted and transport.hold_carrier)       # taps + carrier loop
        hold_timing=bool(tainted and transport.hold_timing)         # sampling-window recovery
        transport_held=hold_carrier or hold_timing
        if hold_timing:self._gradient_rows=[]
        tracking = self.adapt and not held and not hold_carrier
        tracking_timing = self.adapt and not held and not hold_timing
        tracking_nlms = tracking and self.adapt_nlms
        tracking_taps = tracking_nlms and self.adapt_taps
        tap = self.residual_tap if desired is None else None
        if tap is not None:
            tap.before()
        t2 = time.perf_counter_ns() if sampled else 0
        y = complex(w @ self.h)
        t3_dot = time.perf_counter_ns() if sampled else 0
        yr = y * complex(math.cos(-self.phase), math.sin(-self.phase))
        t3 = time.perf_counter_ns() if sampled else 0
        fused_decision_feedback=False
        owner=getattr(decide,'__self__',None) if desired is None and decide is not None else None
        gradient_update=(tracking_timing and self.timing_mode=='gradient' and self.k%2==0)
        if (desired is None and tracking_taps and self._tap_update_error_threshold is None
                and self._native_decision_feedback
                and not gradient_update and owner is not None
                and hasattr(owner,'decide_and_feedback')):
            known_energy=-1.0 if power is None else power
            d,self.phase,self.freq=owner.decide_and_feedback(self,w,yr,self.phase,self.freq,known_energy)
            fused_decision_feedback=True
        else:
            d = desired if desired is not None else decide(yr)
        if tap is not None:
            tap.after(0j if held or tainted else yr - d)
        stats = self.decision_stats
        if stats is not None and desired is None and not held:
            stats[0] += (d.real - yr.real) ** 2 + (d.imag - yr.imag) ** 2
            stats[1] += d.real * d.real + d.imag * d.imag
            stats[2] += 1
        t4 = time.perf_counter_ns() if sampled else 0
        if tracking_timing and self.timing_mode == 'gradient' and self.k % 2 == 0:
            self._gradient_timing(yr,d)
        if tracking_nlms:
            if fused_decision_feedback:
                pass
            elif tracking_taps and self._tap_update_error_threshold is None and self._rust_feedback is not None:
                self.phase,self.freq=self._rust_feedback(self.h,w,yr,d,self.mu,self.kp,self.ki,self.phase,self.freq)
            elif tracking_taps and self._tap_update_error_threshold is None and self._native_feedback and self._own:
                self.phase,self.freq=dsp_native.load('feedback').feedback(self.h,w,yr,d,self.mu,self.kp,self.ki,self.phase,self.freq)
            elif tracking_taps and self._tap_update_error_threshold is None and self._native_feedback:
                if self._native_feedback_kernel is None:
                    from v34_feedback_native import feedback
                    self._native_feedback_kernel = feedback
                known_energy=-1.0 if power is None else power
                self.phase,self.freq=self._native_feedback_kernel(
                    self.h,w,yr,d,self.mu,self.kp,self.ki,self.phase,self.freq,known_energy)
            else:
                e = d - yr
                rot = complex(math.cos(self.phase), math.sin(self.phase))
                threshold = self._tap_update_error_threshold
                if tracking_taps and threshold is not None:
                    normalized_error = float(abs(e) ** 2 / max(abs(d) ** 2, 1e-30))
                    if self._tap_update_error_stats is None:
                        self._tap_update_error_stats = dict(
                            threshold=float(threshold), samples=0, held_steps=0,
                            first_held_symbol=None, maximum_error=0.0)
                    stats = self._tap_update_error_stats
                    stats['samples'] += 1
                    stats['maximum_error'] = max(stats['maximum_error'], normalized_error)
                    if normalized_error > threshold:
                        stats['held_steps'] += 1
                        if stats['first_held_symbol'] is None:
                            stats['first_held_symbol'] = int(self.k)
                        tracking_taps = False
                if tracking_taps:
                    self.h += self.mu * np.conj(w) * (e * rot) / ((float(np.vdot(w, w).real) if power is None else power) + 1e-9)
                if abs(d) > 0:
                    perr = math.atan2((yr * d.conjugate()).imag, (yr * d.conjugate()).real)
                    self.freq += self.ki * perr
                    self.phase += self.kp * perr + self.freq
        elif not tracking and not self.hold_carrier_phase:
            self.phase += self.freq                          # keep rotating at the learned carrier offset
        decision_error = (float(abs(d - yr) ** 2 / max(abs(d) ** 2, 1e-30))
                          if sampled_timing_state else None)
        if self._timing_anomaly_trace is not None:
            tap_energy = float(np.vdot(self.h, self.h).real)
            previous_energy = self._timing_previous_tap_energy
            if (previous_energy is not None and
                    (not math.isfinite(tap_energy) or
                     (previous_energy > 1e-30 and tap_energy > previous_energy * 10.0))):
                input_power = float(np.vdot(w, w).real)
                R = self.R
                center = float(R.lag + (R.LEAD + self.k + R.delay) * R.spl + self.dt)
                first = center - self.span * R.spl / 2
                last = center + (self.L - 1 - self.span) * R.spl / 2
                origin = int(getattr(R, '_bb_origin', 0))
                positions = center + (np.arange(self.L) - self.span) * R.spl / 2
                direct_window = self._interpolate(positions - origin)
                direct_power = float(np.vdot(direct_window, direct_window).real)
                compare_power = max(input_power, direct_power, 1e-30)
                lo = max(0, int(math.floor(first - origin)))
                hi = min(len(R._z), int(math.ceil(last - origin)) + 1)
                buffered = R._z[lo:hi]
                self._timing_anomaly_trace.append(dict(
                    symbol=int(self.k), reason='tap_energy_jump',
                    previous_tap_energy=float(previous_energy), tap_energy=tap_energy,
                    input_window_power=input_power, output_power=float(abs(yr) ** 2),
                    desired_power=float(abs(d) ** 2),
                    decision_error_normalized=float(abs(d - yr) ** 2 / max(abs(d) ** 2, 1e-30)),
                    carrier_phase=float(self.phase), carrier_frequency=float(self.freq),
                    timing_offset_samples=float(self.dt), timing_velocity=float(self.vel),
                    sample_position=center, window_sample_start=first, window_sample_end=last,
                    baseband_origin=origin, baseband_sample_end=origin + len(R._z),
                    buffer_slice_power=float(np.vdot(buffered, buffered).real),
                    direct_interpolated_power=direct_power,
                    live_vs_direct_window_relative_error=float(
                        np.linalg.norm(w - direct_window) / math.sqrt(compare_power))))
            self._timing_previous_tap_energy = tap_energy
        t5 = time.perf_counter_ns() if sampled else 0
        if tracking_timing:
            # Timing recovery must keep running even when the NLMS tap update is frozen, otherwise a
            # sampling-clock offset drifts the window off the symbol over a long 4-point run.
            self._n += 1
            if self._n % 4 == 0 and self.timing_mode == 'centroid':
                self._timing()
        # Feed-forward timing: the remote carrier and symbol clock come from one oscillator, so a carrier offset of
        # f_off Hz at carrier fc means the symbol clock is off by f_off / fc; follow it with the sampling window.
        R = self.R
        # The learned sampling-clock velocity continues during B1 qualification,
        # even when feedback and tap adaptation are frozen.
        self.dt += self.vel
        self.dt += self.kff * (self.freq * R.baud / (2 * math.pi)) / R.fc * R.spl
        if before is not None:transport.record(before,self,transport_held)
        if sampled_timing_state:
            energy = np.abs(self.h) ** 2
            total_energy = max(float(energy.sum()), 1e-30)
            centroid = float(np.dot(np.arange(self.L), energy) / total_energy - self.span)
            edge = max(1, self.L // 4)
            self._timing_state_trace.append(dict(
                symbol=int(self.k), tap_centroid=centroid,
                centroid_offset=float(centroid - (self.c0 or 0.0)),
                filtered_centroid=float(self.cf), tap_energy=total_energy,
                left_edge_energy_fraction=float(energy[:edge].sum() / total_energy),
                right_edge_energy_fraction=float(energy[-edge:].sum() / total_energy),
                decision_error_normalized=decision_error,
                timing_offset_samples=float(self.dt), timing_velocity=float(self.vel),
                grid_shift=int(self._g_shift), carrier_phase=float(self.phase),
                carrier_frequency=float(self.freq),
                sample_position=float(self.R.lag +
                    (self.R.LEAD + self.k + self.R.delay) * self.R.spl + self.dt)))
        t6 = time.perf_counter_ns() if sampled else 0
        self.k += 1
        if sampled:
            profile.add((t1-t0, t2-t1, t3-t2, t3_dot-t2, t3-t3_dot,
                         t4-t3, t5-t4, t6-t5, t6-t0))
        return yr

    def _gradient_derivative(self) -> complex:
        """d(output)/d(sampling position) of the window just taken, before the carrier rotation.

        When the trajectory grid served this symbol's window, the derivative comes from the grid's derivative and
        curvature (exact to second order in the window's tiny residual shift), with no interpolation at all.
        Otherwise it is the central difference of two interpolations (+-0.05 sample).
        """
        if self._tj_k == self.k and self._d2grid is not None and self._g_traj:
            i = self._tj_i
            window = self._dgrid[i:i + self.L] + (self._res + self._tj_dev) * self._d2grid[i:i + self.L]
            return complex(window @ self.h)
        R = self.R
        center = R.lag + (R.LEAD + self.k + R.delay) * R.spl + self.dt
        offs = (np.arange(self.L) - self.span) * R.spl / 2
        origin = getattr(R, '_bb_origin', 0)
        return complex(((self._interpolate(center + offs + .05 - origin)
                         - self._interpolate(center + offs - .05 - origin)) / .1) @ self.h)

    def _gradient_timing(self, y: complex, desired: complex) -> None:
        """Timing error with constant complex gain/phase projected out.

        Accumulate 16 observations over 32 symbols. A complex gain nuisance
        parameter removes the carrier-phase direction from the timing score;
        clock velocity and the carrier PLL remain independent estimates.
        """
        R=self.R
        derivative=self._gradient_derivative()*np.exp(-1j*self.phase)
        self._gradient_rows.append((derivative,y,desired-y))
        if len(self._gradient_rows)<16:return
        deriv,value,error=np.array(self._gradient_rows).T
        energy=float(np.vdot(value,value).real)+1e-12
        cross=np.vdot(value,deriv)
        information=float(np.vdot(deriv,deriv).real-abs(cross)**2/energy)
        score=(np.vdot(deriv,error)-cross.conjugate()*np.vdot(value,error)/energy).real
        correction=float(np.clip(score/max(information,1e-12),-.1,.1))
        self._gradient_error=correction
        self._gradient_information=information/energy
        self._gradient_rows=[]
        if information>energy*.01:
            self.dt+=.3*correction
            self.vel=float(np.clip(self.vel+.0005*correction,-R.spl*.001,R.spl*.001))

    def _timing(self) -> None:
        """Timing loop from the energy centroid of the taps (in T/2 samples, 0 = centre): the sampling window follows
        the signal (proportional + integral action, so a constant clock offset becomes a constant velocity); large
        excursions are still handled by shifting the taps by whole half-symbols."""
        if self._rust_centroid is not None:
            c=self._rust_centroid(self.h,self.span)
        elif self._native_feedback and self._own:
            c=dsp_native.load('centroid').centroid(self.h,self.span)
        elif self._native_feedback:
            from v34_feedback_native import centroid
            c=centroid(self.h,self.span)
        else:
            e = np.abs(self.h) ** 2
            c = float(np.sum(np.arange(self.L) * e) / (np.sum(e) + 1e-12)) - self.span
        tap_centroid = float(c)
        if self.c0 is None:
            self.c0 = c                                       # the trained taps define the reference position
        c -= self.c0
        centroid_offset = float(c)
        self.cf += self.calpha * (c - self.cf)                # the instantaneous centroid is noisy: low-pass it
        filtered_centroid = float(self.cf)
        c = self.cf
        dead = self.cdead                                     # dead band: stay quiet unless the taps really moved
        c = 0.0 if abs(c) <= dead else c - math.copysign(dead, c)
        deadband_error = float(c)
        dt_before, vel_before = self.dt, self.vel
        half = self.R.spl / 2
        # c > 0 means the taps reach later than the window centre; the window must then move EARLIER (the equalizer
        # taps shift to follow the signal, and the loop pulls the window after them): negative feedback needs this sign
        self.vel -= self.kti * c * half
        self.dt -= self.ktp * c * half * 4                     # velocity advances every symbol
        if c > 1.5:
            shift_before = self._g_shift
            self.h = np.concatenate([self.h[1:], [0j]])
            self.dt += half
            self._g_shift += 1
            self.slips += 1
            if self._timing_slip_trace is not None:
                self._timing_slip_trace.append(dict(
                    symbol=int(self.k), direction='early', tap_centroid=tap_centroid,
                    centroid_offset=centroid_offset, filtered_centroid=filtered_centroid,
                    deadband_error=deadband_error, dt_before=float(dt_before),
                    dt_after=float(self.dt), velocity_before=float(vel_before),
                    velocity_after=float(self.vel), grid_shift_before=int(shift_before),
                    grid_shift_after=int(self._g_shift), carrier_phase=float(self.phase),
                    carrier_frequency=float(self.freq)))
        elif c < -1.5:
            shift_before = self._g_shift
            self.h = np.concatenate([[0j], self.h[:-1]])
            self.dt -= half
            self._g_shift -= 1
            self.slips += 1
            if self._timing_slip_trace is not None:
                self._timing_slip_trace.append(dict(
                    symbol=int(self.k), direction='late', tap_centroid=tap_centroid,
                    centroid_offset=centroid_offset, filtered_centroid=filtered_centroid,
                    deadband_error=deadband_error, dt_before=float(dt_before),
                    dt_after=float(self.dt), velocity_before=float(vel_before),
                    velocity_after=float(self.vel), grid_shift_before=int(shift_before),
                    grid_shift_after=int(self._g_shift), carrier_phase=float(self.phase),
                    carrier_frequency=float(self.freq)))


def decide4(y: complex) -> complex:
    """Nearest point of the 4-point training constellation (point 0 rotated by multiples of 90 degrees)."""
    n = int(round(-math.atan2((y / tx.P0).imag, (y / tx.P0).real) / (math.pi / 2))) % 4
    return tx.P0 * tx.ROT_CW[n]


_C16_Q = [complex(*q) for q in tx.C16]                     # the four quarter-superconstellation points, unrotated
# The 16 points in (quarter, rotation) order, q outer / n inner, so argmin's first-wins tie-break matches a
# plain double loop. The fixed constellation is also kept below as Python complex
# values for the low-allocation per-symbol nearest-point scan.
_C16_PTS = np.array([_C16_Q[q] * tx.ROT_CW[n] for q in range(4) for n in range(4)], dtype=np.complex128)
_C16_PTS_TUPLE = tuple(complex(point) for point in _C16_PTS)
_C16_QN = [(q, n) for q in range(4) for n in range(4)]
_C16_MEAN_SQ = float(np.mean(np.abs(_C16_PTS) ** 2))         # the scale decide16 assumes (10.0)


def _nearest16_index(y: complex) -> int:
    """Return the first nearest point, matching NumPy argmin's tie rule.

    This runs once or twice per received symbol. Building a NumPy temporary and
    dispatching abs/argmin costs more here than a fixed 16-point scalar scan.
    Keep the points as Python complex values so the loop avoids NumPy scalar
    arithmetic as well.
    """
    best_index = 0
    best_distance = abs(_C16_PTS_TUPLE[0] - y)
    for index in range(1, 16):
        distance = abs(_C16_PTS_TUPLE[index] - y)
        if distance < best_distance:  # strict: preserve first-wins ties
            best_index = index
            best_distance = distance
    return best_index


def slice16(y: complex) -> tuple[int, int]:
    """Nearest 16-point constellation point as its (quarter index q, rotation n): the point is C16[q] rotated CW n*90.

    The 16 points are C16[q] for q in 0..3, each rotated by 0/90/180/270 degrees. Every symbol is read as one of
    those (q, n) pairs, so the slicer returns the closest one."""
    k = _nearest16_index(y)
    return _C16_QN[k]


def decide16(y: complex) -> complex:
    """Nearest point of the 16-point training constellation (labels 0..3, each rotated by multiples of 90 degrees)."""
    return _C16_PTS_TUPLE[_nearest16_index(y)]


def _training_run(eq, sliced16, limit):
    """``v34_native.training``, None without the compiled module."""
    if dsp_native.module('V34_NATIVE', 'v34_training') is None:
        return None
    import v34_native
    return v34_native.training(eq, sliced16, limit)


class Phase4Receiver:
    """Follow the answerer's phase-4 S-bar + TRN, find where TRN ends and read MP / MP' / E.

    The phase-4 TRN and MP/MP'/E are on the constellation announced by the phase-3 J: 4-point at 2400 bps,
    16-point above it (10.1.3.8 / 10.1.3.9).  Each 16-point symbol carries four scrambled bits
    (I1, I2, Q1, Q2); the rotation bits I1/I2 are absolute in TRN and differentially coded in MP/J'/E
    (the differential coder is initialized by the last TRN symbol), while the quarter-superconstellation
    bits Q1/Q2 are always absolute.

    ``R`` is a trained Phase3Rx, ``k_trn`` the symbol index of the first TRN symbol. ``feed()`` processes
    every symbol available; it stops (and adaptation is frozen) as soon as E has been read, leaving
    ``b1_symbol`` set."""

    def __init__(self, R: Phase3Rx, k_trn: int, role: str = "answer", eq: 'SymbolEq | None' = None,
                 constellation: int = 4, trn_start: TrnStart | None = None):
        if eq is None:
            eq = SymbolEq(R, k_trn)
        else:
            eq.k = k_trn                                    # continue with an already running equalizer
            if constellation == 16:
                # The running equalizer was trained on phase 3's 4-point signals; a transmitter keeps the phase-4
                # TRN at the same power (StreamQam.set_constellation), so the 16-point set arrives scaled by
                # sqrt(P4/P16) relative to that training. Step the taps by the known ratio instead of leaving the
                # decision-directed loop to learn sqrt(5) from wrong decisions: on a dispersive line (V.56bis 8a at
                # 2800 baud, span 46, phase-3 mse 0.021) that ramp smeared the equalizer and the caller's 16-point
                # TRN was never tracked (50 % mismatches); undistorted lines got through the ramp.
                eq.h = eq.h * math.sqrt(tx.constellation_power(16) / tx.constellation_power(4))
        if getattr(eq, "_input_guard", None) is None:
            eq._input_guard = InputPowerGuard("silence")   # as in phase 3: a lost frame must not blow up the taps
        eq._guard_sample_every = P3_GUARD_SAMPLE_EVERY
        if not eq._input_guard.armed:
            eq._input_guard.use_edge_band(eq.L // 2)
        self.eq = eq
        self.k_trn = k_trn
        self.role = role
        self.c16 = constellation == 16
        self.idx: list[int] = []                            # rotation index n per symbol
        self._idx_np = np.empty(1024, dtype=np.int64)      # mirrored copy of idx, grown geometrically
        self.qidx: list[int] = []                           # quarter-superconstellation index q per symbol (0 for 4-point)
        self.trn_end: int | None = None
        self.trn_start = trn_start                          # None: as 10.1.3.8 says
        self._begin_expected()
        self.mismatch: list[int] = []
        self._end_est: int | None = None
        self._next_trn_scan = 0
        self.bits: list[int] = []                           # descrambled bits after the TRN end
        self.hist: list[int] = []                           # scrambled bits (descrambler history)
        self.pos = 0
        self.frames: list = []
        self.b1_symbol: int | None = None
        self.e_span = None
        self.mp_spans = []
        # Per TRN symbol: (symbol index, |output - known TRN point|^2 / constellation power), the a-priori error of the
        # equalizer on symbols whose value we know -- the same kind of measure as B1's held-out NMSE, available before
        # MP is sent (trn_nmse()).
        self.trn_errors: list[tuple[int, float]] = []
        # Per TRN symbol while there is room: (symbol index, equalizer input window derotated by the carrier phase the
        # symbol was read with, known TRN point). trn_fitted_nmse() fits fixed taps to these, as data mode's B1 refit does.
        self.trn_rows: list[tuple[int, np.ndarray, complex]] = []
        # With a DSP capture armed, also the running taps and loop state per kept TRN symbol (dump_trn()).
        self._trn_state: list | None = [] if os.environ.get('EL_MODEM_DSP_CAPTURE') else None
        self._trn_scan_profile_enabled = os.environ.get(
            'V34_DATA_STAGE_PROFILE') == '1'
        self._trn_scan_profile_calls = 0
        self._trn_scan_profile_cpu_ns = 0
        # Slicer scale tracking, see _rescale. _last holds the most recent rescaled symbol so the
        # (q, n) extraction and the NLMS decision see the same value.
        self._sq: float | None = None
        self._last: complex = 0j
        self._near = 0                                      # which of the 16 points that is
        self._dec = self._decide16 if self.c16 else decide4

    # Slicer gain tracking. decide16/slice16 are absolute nearest-neighbour decisions against a fixed
    # point set (three radii, |s|^2 = 2 / 10 / 18), so they only read correctly when the equalizer
    # output sits at the nominal scale. eq.step is decision-directed -- d = decide(yr), e = d - yr --
    # which makes a gain error self-fulfilling: under-read the radius and the slicer returns an inner
    # point (q=0), and NLMS then converges the gain onto the inner ring, after which no radius can be
    # read again. The equalizer arrives from phase 3 carrying the phase-3 gain, so any level change
    # at the phase-4 boundary triggers exactly this, and it is why the loopback only ever locked on
    # the transmitter's 7 dB phase-4 over-transmit.
    #
    # Tracking the mean square of y and rescaling to the constellation's own mean makes the slicer
    # scale-invariant, so the decision stops depending on the gain and NLMS is left free to correct
    # the gain to match. The average is slow and spans many symbols on purpose: the radius difference
    # between constellation points is what carries q, so it has to survive the averaging.
    AGC_ALPHA = 0.02

    def _rescale(self, y: complex) -> complex:
        p = float(y.real * y.real + y.imag * y.imag)
        self._sq = p if self._sq is None else (1.0 - self.AGC_ALPHA) * self._sq + self.AGC_ALPHA * p
        if self._sq <= 1e-9:
            self._last = y
            return y
        self._last = y * math.sqrt(_C16_MEAN_SQ / self._sq)
        return self._last

    def _decide16(self, y: complex) -> complex:
        self._near = _nearest16_index(self._rescale(y))
        return _C16_PTS_TUPLE[self._near]

    def _push(self, r: int, q: int = 0) -> None:
        """Append one symbol as its rotation index ``r`` and quarter index ``q``, keeping the numpy mirror
        in step (amortized O(1), so the TRN-end rescan does not rebuild the array from the Python list)."""
        k = len(self.idx)
        if k >= self._idx_np.size:
            grown = np.empty(max(1024, 2 * self._idx_np.size), dtype=np.int64)
            grown[:k] = self._idx_np[:k]
            self._idx_np = grown
        self._idx_np[k] = r
        self.idx.append(r)
        self.qidx.append(q)

    def _begin_expected(self) -> None:
        self.sc, self._rotation = tx.Scrambler(self.role), None
        if self.trn_start is not None:
            self.sc.reg, self._rotation = list(self.trn_start.scrambler), self.trn_start.rotation
        self._ahead = iter(())                                 # expected symbols already worked out, _expected()

    def known_trn(self, count: int) -> np.ndarray:
        """The first ``count`` symbols of the far end's TRN."""
        c = 16 if self.c16 else 4
        return (tx.trn_symbols(count, self.role, c)[0] if self.trn_start is None
                else self.trn_start.symbols(count, self.role, c))

    TRN_START_CHECK = 64

    def _check_trn_start(self) -> None:
        """The TRN isn't the one 10.1.3.8 gives: see whether it is one all the same (TrnStart)."""
        n, span = len(self.idx), self.TRN_START_CHECK
        if self.trn_start is not None or trn_errors(self.mismatch[-span:]) < span // 2:
            return
        start = TrnStart.read(self._idx_np[n - span:n], self.qidx[-span:], self.role, self.c16, before=n - span)
        if start is None:
            return
        self.trn_start = start
        self._begin_expected()
        expected = [self._expected() for _ in range(n)]
        self.mismatch = [m if m == TRN_ERASED else int((r, q) != e)
                         for m, r, q, e in zip(self.mismatch, self.idx, self.qidx, expected)]
        self.trn_errors = []                                                 # measured against the wrong points
        self.trn_rows = [(k, window, complex(self._trn_point(*expected[k]))) for k, window, _ in self.trn_rows]
        self._end_est = None

    def _trn_point(self, rotation: int, quarter: int) -> complex:
        return _TRN_POINTS[quarter if self.c16 else 0][rotation]

    def _expected(self) -> tuple[int, int]:
        """The rotation (I) and quarter (Q) bit values the known TRN scrambler produces next."""
        found = next(self._ahead, None)
        if found is None:
            self._ahead = iter(self._expect(64))
            found = next(self._ahead)
        return found

    def _expect(self, count: int) -> list[tuple[int, int]]:
        """``_expected`` for the next ``count`` symbols the scrambler has not been run for."""
        width = 4 if self.c16 else 2
        bits = self.sc.run([1] * (count * width))
        turns = [2 * i2 + i1 for i1, i2 in zip(bits[::width], bits[1::width])]
        if self._rotation is not None:
            for n, turn in enumerate(turns):
                turns[n] = self._rotation = (self._rotation + turn) % 4
        if not self.c16:
            return [(turn, 0) for turn in turns]
        return [(turn, 2 * q2 + q1) for turn, q1, q2 in zip(turns, bits[2::width], bits[3::width])]

    def feed(self, parse_mp, *, max_symbols: int | None = None) -> None:
        if max_symbols is not None and max_symbols < 1:
            raise ValueError('Phase-4 symbol budget must be positive')
        profile = self.eq._step_profile
        start_symbol = self.eq.k
        if profile is not None:
            wall_started = time.perf_counter_ns()
            cpu_started = time.thread_time_ns()
        started = time.perf_counter()
        self._feed(parse_mp, max_symbols=max_symbols)
        observer=getattr(self,'observer',None)
        if observer is not None:observer.after_feed(self,time.perf_counter()-started)
        if profile is not None:
            profile.add_phase4_feed_batch({
                'wall_us': (time.perf_counter_ns() - wall_started) / 1000.0,
                'thread_cpu_us': (time.thread_time_ns() - cpu_started) / 1000.0,
                'start_symbol': start_symbol,
                'end_symbol': self.eq.k,
                'symbols_processed': self.eq.k - start_symbol,
                'symbol_budget': max_symbols,
                'b1_found': self.b1_symbol is not None,
            })

    def _feed(self, parse_mp, *, max_symbols: int | None = None) -> None:
        start_symbol = self.eq.k
        while (self.b1_symbol is None and self.eq.k < self.eq.available()
               and (max_symbols is None or self.eq.k - start_symbol < max_symbols)):
            if (self.trn_end is None and self._end_est is not None
                    and len(self.idx) >= self._next_trn_scan):
                self._next_trn_scan = len(self.idx) + P4_TRN_SCAN_INTERVAL
                scan_started = (time.thread_time_ns()
                                if self._trn_scan_profile_enabled else 0)
                found = decode_after_trn(self._idx_np[:len(self.idx)], self._end_est, self.role,
                                         c16=self.c16, qidx=self.qidx, coded=self._rotation is not None)
                if self._trn_scan_profile_enabled:
                    self._trn_scan_profile_cpu_ns += (
                        time.thread_time_ns() - scan_started)
                    self._trn_scan_profile_calls += 1
                if found is not None:
                    self.trn_end = found[0]
                    self._start_bits(found[1])
                    continue
                self._rearm_end_estimate()
            observer=getattr(self,'observer',None)
            if self._trn_state is None:
                if max_symbols is None:
                    limit = self.eq.available()
                else:
                    limit = min(self.eq.available(), start_symbol + max_symbols)
                if self._take_run(observer, limit, parse_mp):
                    continue
            window = None if observer is None else observer.before_symbol(self)
            keep = self.trn_end is None and len(self.trn_rows) < self.TRN_ROWS_MAX
            derot = complex(math.cos(-self.eq.phase), math.sin(-self.eq.phase)) if keep else 0j
            guard = getattr(self.eq, "_input_guard", None)
            if guard is not None and not guard.armed and guard.ready():
                guard.arm()
            y = (self.eq.step(decide=self._dec) if window is None
                 else self.eq.step(decide=self._dec, _window=window))
            if self.c16:
                q, r = _C16_QN[self._near]
            else:
                q, r = 0, int(round(-math.atan2((y / tx.P0).imag, (y / tx.P0).real) / (math.pi / 2))) % 4
            self._push(r, q)
            if self.trn_end is None:
                exp_i, exp_q = self._expected()
                # A symbol decided while the input guard holds (a lost frame) is an erasure, not evidence that the
                # TRN ended or how good the line is: count it as agreement and keep it out of the error and
                # training rows. The clock is kept through the hold, so the TRN carries on in step after it.
                # The same for a gap that was filled with likely audio, which no power guard can see.
                erased = (guard is not None and guard.holding) or getattr(self.eq, 'last_transport_tainted', False)
                self.mismatch.append(TRN_ERASED if erased else 0 if (r == exp_i and q == exp_q) else 1)
                if erased:
                    continue
                ref = self._trn_error(exp_i, exp_q, self._last if self.c16 else y)
                if keep and self.eq.last_window is not None:
                    self.trn_rows.append((len(self.idx) - 1, self.eq.last_window * derot, complex(ref)))
                    if self._trn_state is not None:
                        self._trn_state.append((self.eq.h.copy(), self.eq.dt, self.eq.phase, self.eq.freq,
                                                complex(y), complex(self._last)))
                self._look_for_trn_end()
                continue
            self._add_symbol(r, q)
            self._parse(parse_mp)

    def _trn_error(self, rotation: int, quarter: int, out: complex) -> complex:
        """Note how far ``out``, the last symbol as sliced, is from the known point; returns that point."""
        ref = self._trn_point(rotation, quarter)
        scale = _C16_MEAN_SQ if self.c16 else abs(tx.P0) ** 2
        self.trn_errors.append((len(self.idx) - 1, abs(out - ref) ** 2 / scale))
        return ref

    def _look_for_trn_end(self) -> None:
        if len(self.idx) % self.TRN_START_CHECK == 0:
            self._check_trn_start()
        if self._end_est is None and len(self.mismatch) >= 16 and trn_errors(self.mismatch[-16:]) >= 8:
            # Only a real run of agreements may set this. The old fallback took
            # len(idx) - 16 whenever trn_end_from_mismatch found no run of min_run
            # agreements -- which is exactly the state during the acquisition transient at
            # the start of TRN, while the equalizer is still converging. That latched a
            # garbage estimate which was never revised, so decode_after_trn went on
            # searching +/-24 of the wrong symbol for the rest of the call and trn_end
            # never appeared. TRN runs at least 512T (11.3.1.1.2), so a conforming peer
            # always leaves a real run to find; the fallback is kept only for a peer that
            # breaks that, and then only once that many symbols have been seen.
            est = trn_end_from_mismatch(self.mismatch)
            self._end_est = est if est is not None else (
                len(self.idx) - 16 if len(self.idx) >= 512 else None)

    def _take_run(self, observer, limit: int, parse_mp) -> bool:
        """The symbols of TRN, or of MP and E, before ``limit`` with the compiled loop, up to the first one that has to
        be read differently. False: the next one is for ``SymbolEq.step``."""
        if observer is not None and not (hasattr(observer, 'takes_runs') and observer.takes_runs(self)):
            return False
        guard = self.eq._input_guard
        if guard is not None and not guard.armed and guard.ready():
            guard.arm()
        run = _training_run(self.eq, (_C16_PTS_TUPLE, _C16_MEAN_SQ, self.AGC_ALPHA, self._sq) if self.c16 else None,
                            limit)
        if run is None:
            return False
        count, in_trn = len(run), self.trn_end is None
        for n in range(count):
            if not in_trn:
                q, r = _C16_QN[run.which[n]] if self.c16 else (0, run.which[n])
                self._push(r, q)
                self._add_symbol(r, q)
                self.eq.k = run.first + n + 1                # E and MP are noted with the symbol they were read at
                self._parse(parse_mp)
                if self.b1_symbol is not None:
                    count = n + 1
                    break
                continue
            if n and (self._end_est is not None and len(self.idx) >= self._next_trn_scan
                      or observer is not None and observer.gradient_due(self)):
                count = n
                break
            which = run.which[n]
            q, r = _C16_QN[which] if self.c16 else (0, which)
            self._push(r, q)
            expected = self._expected()
            self.mismatch.append(0 if (r, q) == expected else 1)
            ref = self._trn_error(*expected, run.sliced[n])
            if len(self.trn_rows) < self.TRN_ROWS_MAX:
                self.trn_rows.append((len(self.idx) - 1, run.turned[n], ref))
            self._look_for_trn_end()
        if observer is not None and in_trn:
            observer.training_symbols(self, run, count)
        run.back_to(count)
        if self.c16:
            self._sq, self._last, self._near = run.mean_power(count), run.sliced[count - 1], run.which[count - 1]
        return True

    TRN_RATE_MIN_START = 384                                   # the equalizer is still converging before this
    TRN_RATE_MIN_SYMBOLS = 384                                 # fewer TRN symbols than this: no rate estimate
    TRN_RATE_MARGIN = 32                                       # symbols kept clear of the estimated TRN end

    def trn_rate_window(self) -> tuple[int, int] | None:
        """The TRN stretch the rate estimate uses: the second half of the TRN seen so far (the equalizer has
        converged), ending clear of the peer's MP if its TRN has ended. None while it is too short."""
        hi = len(self.idx) if self._end_est is None else min(len(self.idx), self._end_est)
        if self.trn_end is not None:
            hi = min(hi, self.trn_end)
        hi -= self.TRN_RATE_MARGIN
        lo = max(self.TRN_RATE_MIN_START, hi // 2)
        return (lo, hi) if hi - lo >= self.TRN_RATE_MIN_SYMBOLS else None

    def trn_nmse(self, start: int, stop: int | None = None) -> float | None:
        """Mean a-priori TRN error over symbols start..stop-1 (None when there are none)."""
        vals = [e for k, e in self.trn_errors if k >= start and (stop is None or k < stop)]
        return float(np.mean(vals)) if vals else None

    def dump_trn(self, path: str) -> None:
        """Write the kept TRN rows (and, with a DSP capture armed, taps and loop state) for offline analysis."""
        arrays = dict(k=np.array([x[0] for x in self.trn_rows]), rows=np.array([x[1] for x in self.trn_rows]),
                      ref=np.array([x[2] for x in self.trn_rows]), c16=np.array(self.c16),
                      running=np.array([e for _, e in self.trn_errors]), mismatch=np.array(self.mismatch))
        if self._trn_state:
            arrays.update(taps=np.array([x[0] for x in self._trn_state]),
                          loop=np.array([x[1:4] for x in self._trn_state]),
                          y=np.array([x[4] for x in self._trn_state]), y_scaled=np.array([x[5] for x in self._trn_state]))
        np.savez(path, **arrays)

    TRN_ROWS_MAX = 6144                                        # TRN symbols kept for the fitted measure
    TRN_FIT_SKIP = 64                                          # timing and carrier still settling before this
    TRN_FIT_HOLD_EVERY = 4                                     # every 4th TRN symbol is held out of the fit
    TRN_FIT_ROWS_PER_UNKNOWN = 3                               # fewer fitted rows per unknown than this: no estimate
    TRN_FIT_RIDGE = 1e-4

    def trn_fitted_nmse(self, start: int, stop: int | None = None) -> float | None:
        """The TRN error of the line rather than of our running equalizer: taps that vary linearly over the TRN
        (h0 + t*h1, least squares on symbols TRN_FIT_SKIP..stop-1), error on every TRN_FIT_HOLD_EVERY-th symbol,
        which the fit never saw.

        trn_nmse() is the running decision-directed equalizer's own a-priori error. Phase 4 does not track timing,
        so on a line whose far-end clock is off the taps chase that drift and lag it; data mode then removes the
        drift (the TRN clock fit) and is judged on refitted taps (B1 held-out NMSE). dialup.world 2026-11-26, a
        3.1e-04 sample/symbol clock offset: running 0.0043-0.0046, static least-squares taps 0.0044, these
        time-linear taps 0.0003-0.0004, B1 then 0.0003-0.0005; the running error had capped receive at 21600.
        ``start`` is not used: the fit wants every settled TRN symbol. None when too few rows were kept."""
        rows = [x for x in self.trn_rows if x[0] >= self.TRN_FIT_SKIP and (stop is None or x[0] < stop)]
        if len(rows) < 2:
            return None
        A = np.array([x[1] for x in rows])
        t = np.array([x[2] for x in rows])
        k = np.array([x[0] for x in rows], dtype=float)
        tau = (k - k.mean()) / max(float(k.max() - k.min()), 1.0)
        X = np.hstack([A, A * tau[:, None]])
        unknowns = X.shape[1]
        held = (np.arange(len(rows)) % self.TRN_FIT_HOLD_EVERY) == self.TRN_FIT_HOLD_EVERY - 1
        fit = ~held
        if int(fit.sum()) < self.TRN_FIT_ROWS_PER_UNKNOWN * unknowns or not held.any():
            return None
        normal = X[fit].conj().T @ X[fit]
        ridge = self.TRN_FIT_RIDGE * float(np.trace(normal).real) / unknowns
        c = np.linalg.solve(normal + ridge * np.eye(unknowns), X[fit].conj().T @ t[fit])
        return float(np.mean(np.abs(X[held] @ c - t[held]) ** 2) / np.mean(np.abs(t[held]) ** 2))

    def trn_fitted_taps(self) -> np.ndarray | None:
        """Fixed taps fitted to the settled part of the TRN (least squares on trn_rate_window()), for data mode to
        start from; None when too few symbols were kept.

        The running equalizer ends the TRN with the noise of its own steps on its taps. As the caller, which trains
        from nothing in phase 4, that read B1 at 0.0005-0.0009 on lines these taps read at 0.00017 (simulated,
        2026-12-24), and the 60 symbols B1 has for a refit cannot take it off again."""
        window = self.trn_rate_window()
        rows = [x for x in self.trn_rows if window[0] <= x[0] < window[1]] if window else []
        if not rows or len(rows) < self.TRN_FIT_ROWS_PER_UNKNOWN * len(rows[0][1]):
            return None
        A = np.array([x[1] for x in rows])
        t = np.array([x[2] for x in rows])
        normal = A.conj().T @ A
        ridge = self.TRN_FIT_RIDGE * float(np.trace(normal).real) / len(normal)
        if not 0 < ridge < math.inf:                           # silence, or not numbers: nothing to fit to
            return None
        return np.linalg.solve(normal + ridge * np.eye(len(normal)), A.conj().T @ t)

    REARM_AFTER = 300                                          # symbols past the estimate with no MP frame parsed

    def _rearm_end_estimate(self) -> None:
        """Recover from a TRN-end estimate that never produces an MP frame.

        A burst of decision errors inside the TRN splits the run of agreements with the known sequence, and the
        longest-run rule can then latch an estimate in the middle of the TRN; the search window around it never
        finds an MP frame. When ``REARM_AFTER`` symbols have passed without one, re-estimate from the last long
        run of agreements; it follows the TRN's tail and closes at the true end. Does nothing when the first
        estimate was right (an MP frame is found well before ``REARM_AFTER``).
        """
        if self._end_est is None or len(self.idx) - self._end_est <= self.REARM_AFTER:
            return
        est = trn_end_from_mismatch(self.mismatch, last=True)
        if est is not None and est != self._end_est:
            self._end_est = est

    def _start_bits(self, bits: list[int]) -> None:
        # Acquisition already descrambled the whole run. Rebuild only the
        # 23 raw history bits needed for the next symbol. Even a Type 0 MP
        # supplies more than that many differentially encoded bits.
        rot = _differential(self._idx_np[len(self.idx) - 13:len(self.idx)])
        raw = _interleave4(rot, np.asarray(self.qidx[-13:])) if self.c16 else _interleave(rot)
        self.hist = raw[-23:].tolist()
        self.bits = bits
        # E cannot precede the first MP. Skip fill in one pass while keeping
        # all positions relative to the original training boundary.
        self.pos = bytes(bits).index(b"\x01" * 17 + b"\x00")
        self._parse(None)

    def _add_symbol(self, r: int, q: int = 0) -> None:
        i_k = (r - self.idx[-2]) % 4
        symbits = [i_k & 1, i_k >> 1]
        if self.c16:
            symbits += [q & 1, q >> 1]
        tap = 5 if self.role == "answer" else 18
        for b in symbits:
            h = self.hist
            self.bits.append(b ^ (h[-tap] if len(h) >= tap else 0) ^ (h[-23] if len(h) >= 23 else 0))
            self.hist = (h + [b])[-23:]

    def _mp_acknowledged(self) -> bool:
        return any(isinstance(f, dict) and f.get("ack") for f in self.frames)

    def _parse(self, parse_mp) -> None:
        import v34_mp
        b = self.bits
        while True:
            avail = len(b) - self.pos
            if avail < 18:
                return
            sync = b[self.pos:self.pos + 18]
            if sync != _MP_SYNC and sync != _MP_ONES:
                self.pos += 1                                # resync
                continue
            if sync == _MP_SYNC and (avail < 19 or avail < (188 if b[self.pos + 18] else 88)):
                return                                       # frame not complete yet
            seg = b[self.pos:self.pos + 256]                # bounded window: MP frames are <=188 bits
            if sync == _MP_ONES:
                if avail < 20:
                    return
                if seg[:20] == [1] * 20 and self._mp_acknowledged():
                    # E: B1 starts with the next symbol. E only follows an acknowledged MP (MP', 11.4.1); without that guard
                    # any 20 ones in the descrambled stream is an E, and a steady tone A decodes to such a run
                    # (lab/V34_LCP1_REPLAY.md: a false E inside tone A started a bogus B1 on a real call).
                    sink = getattr(self, "evidence_sink", None)
                    if sink is not None:
                        sink("E", raw_bits=[1] * 20, start_bit=int(self.pos),
                             processing_symbol=int(self.eq.k))
                    self.frames.append("E")
                    start_bit = self.pos
                    self.pos += 20
                    bits_per_symbol = 4 if self.c16 else 2
                    # Parsing may be retrospective: eq.k is the processing cursor,
                    # not the symbol containing the final E bit.
                    self.b1_symbol = self.k_trn + self.trn_end + (self.pos + bits_per_symbol - 1)//bits_per_symbol
                    self.e_span = dict(start_bit=start_bit,end_bit=self.pos,
                                       b1_symbol=self.b1_symbol,processing_symbol=self.eq.k)
                    return
                self.pos += 1
                continue
            mp = v34_mp.parse_mp(seg)
            sink = getattr(self, "evidence_sink", None)
            if sink is not None:
                size = 188 if seg[18] else 88
                sink("MP", raw_bits=[int(v) for v in seg[:size]], fields=mp,
                     crc_ok=mp is not None, start_bit=int(self.pos),
                     end_bit=int(self.pos + size), processing_symbol=int(self.eq.k),
                     trn_end=int(self.trn_end), k_trn=int(self.k_trn))
            if mp is None:
                self.pos += 1                                # resync
                continue
            self.frames.append(mp)
            start_bit = self.pos
            self.pos += 88 if mp["type"] == 0 else 188
            self.mp_spans.append(dict(start_bit=start_bit,end_bit=self.pos,fields=dict(mp)))


# The phase-3/4 training receivers arm their silence hold as soon as the guard has its power reference, sampled on
# every symbol here. A fixed 512-symbol arm point sampled every 16 symbols left the guard one sample short of its
# reference (31 of 32, because the equalizer starts mid-count), so it armed unable to hold, and a frame lost early in
# TRN blew up the taps on every retrain (2 % loss toward the caller, line-simulator seed 6, 2026-11-27).
P3_GUARD_SAMPLE_EVERY = 1


class Phase3Receiver:
    """Follow the answerer's TRN (known) after PP with the adaptive equalizer and read J."""

    def __init__(self, R: Phase3Rx, k_trn: int = 144 + 288, role: str = "answer"):
        self.eq = SymbolEq(R, k_trn)
        if self.eq._input_guard is None:
            # Phase 3 adapts on decisions throughout. A lost frame played as silence makes the normalised update
            # divide by almost nothing and the taps blow up, so J after it never decodes and both ends wait out
            # the call (2 % packet loss toward the caller, line-simulator sweep 2026-11-26). Hold on silence,
            # as the V.90 upstream receiver does; the reference is the TRN's own power.
            self.eq._input_guard = InputPowerGuard("silence")
        self.eq._guard_sample_every = P3_GUARD_SAMPLE_EVERY
        if not self.eq._input_guard.armed:
            self.eq._input_guard.use_edge_band(self.eq.L // 2)
        self.k_trn, self.role = k_trn, role
        self.idx: list[int] = []
        self._idx_np = np.empty(1024, dtype=np.int64)
        self.sc = tx.Scrambler(role)
        self.mismatch: list[int] = []
        self._trn_end_tracker = TrnEndTracker()
        self.j: tuple[int, int, str, int] | None = None
        self._end_est: int | None = None
        self._false_ends = 0          # estimates that TRN agreement carried on past (an error burst, not the end)
        self._min_end = 0

    def feed(self, max_symbols: int | None = None) -> None:
        if max_symbols is not None and max_symbols < 1:
            raise ValueError('Phase-3 symbol budget must be positive')
        profile = self.eq._step_profile
        start_symbol = self.eq.k
        if profile is not None:
            wall_started = time.perf_counter_ns()
            cpu_started = time.thread_time_ns()
        while (self.j is None and self.eq.k < self.eq.available()
               and (max_symbols is None or self.eq.k - start_symbol < max_symbols)):
            guard = getattr(self.eq, "_input_guard", None)
            if guard is not None and not guard.armed and guard.ready():
                guard.arm()
            limit = self.eq.available()
            if max_symbols is not None:
                limit = min(limit, start_symbol + max_symbols)
            run = _training_run(self.eq, None, limit)
            if run is not None:
                count = len(run)
                for n, r in enumerate(run.which, 1):
                    self._take(r, False)
                    if self.j is not None:
                        count = n
                        break
                run.back_to(count)
                continue
            y = self.eq.step(decide=decide4)
            r = int(round(-math.atan2((y / tx.P0).imag, (y / tx.P0).real) / (math.pi / 2))) % 4
            # Decided while the input guard held (a lost frame): an erasure, not a TRN-end mismatch. Counted as one,
            # ~100 garbage symbols per loss latched the TRN end at the loss and kept the false-end check (<= 1/4
            # mismatches) from ever re-arming, so the J search window passed long before J (seed 6, 2 % loss).
            self._take(r, (guard is not None and guard.holding) or getattr(self.eq, 'last_transport_tainted', False))
        if profile is not None:
            profile.add_feed_batch({
                'wall_us': (time.perf_counter_ns() - wall_started) / 1000.0,
                'thread_cpu_us': (time.thread_time_ns() - cpu_started) / 1000.0,
                'start_symbol': start_symbol,
                'end_symbol': self.eq.k,
                'symbols_processed': self.eq.k - start_symbol,
                'available_symbol': self.eq.available(),
                'j_found': self.j is not None,
            })

    def _take(self, r: int, erased: bool) -> None:
        """One more symbol, by its rotation index: does it still follow TRN, and is there a J by now?"""
        k = len(self.idx)
        if k >= self._idx_np.size:
            grown = np.empty(max(1024, 2 * self._idx_np.size), dtype=np.int64)
            grown[:k] = self._idx_np[:k]
            self._idx_np = grown
        self._idx_np[k] = r
        self.idx.append(r)
        i1, i2 = self.sc.step(1), self.sc.step(1)
        mismatch = TRN_ERASED if erased else 0 if r == 2 * i2 + i1 else 1
        self.mismatch.append(mismatch)
        tracked_end = self._trn_end_tracker.append(mismatch)
        n = len(self.idx)
        window = self.mismatch[self._end_est:self._end_est + TRN_END_CONFIRM] if self._end_est is not None else ()
        observed = sum(1 for m in window if m != TRN_ERASED)
        if (self._end_est is not None and n - self._end_est >= TRN_END_CONFIRM
                and observed >= TRN_END_CONFIRM // 2 and trn_errors(window) <= observed // 4):
            # The peer was still sending TRN well past this "end" (data or J after TRN disagrees with the TRN
            # sequence on ~3/4 of symbols): it was an error burst inside TRN, which on a dispersive line with
            # sparse decision errors also ends the longest clean run. Re-arm past it.
            self._false_ends += 1
            self._min_end = n - TRN_END_CONFIRM // 2
            self._end_est = None
        if self._end_est is None and n > 316 and trn_errors(self.mismatch[-16:]) >= 8:
            if self._false_ends:
                self._end_est = trn_change_point(self.mismatch, self._min_end, n)
            else:
                # The TRN is a known sequence, so pin the transition to the exact symbol rather than
                # leaving it at the granularity of the 16-symbol window that first noticed it.
                self._end_est = tracked_end or (n - 16 if n >= 512 else None)
        elif self._end_est is not None and tracked_end is not None and not self._false_ends:
            # Keep following a longer agreement run if the early estimate
            # landed on a burst of errors inside the peer's TRN.
            self._end_est = tracked_end
        if self._end_est is not None and n % 8 == 0:
            got = decode_j(self._idx_np[:n], self._end_est, self.role)
            if got is not None and got[1] >= 16:
                self.j = got


def find_jprime(idx, n_trn: int, role: str, j_pattern: str = "J_4PT"):
    """After TRN (length ``n_trn``) and a run of J, find J': returns the symbol index where J' starts, or None.
    J' is one 16-bit pattern at a J-aligned position of the descrambled bits (the J pattern has period 16 bits).

    ``j_pattern`` is the name of the J pattern that ran before it, which is the one phase 3 negotiated -
    above 2400 bps that is ``J_16PT``, and requiring ``J_4PT`` there would miss every J'.

    The descrambled bits are needed from ``2 * n_trn`` to the end of the stream, so this cannot be done
    with a bounded per-candidate window like ``_descramble_at``: the scan is inherently over the whole
    remaining stream. It is therefore built once with the vectorized descrambler rather than a per-bit
    Python loop. For a stream that grows while it is being searched - which is what a modem waiting for
    J' actually has - use ``JPrimeScanner`` below, which keeps that rescanning linear.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size <= n_trn + 8:
        return None
    d = _full_descramble(idx, role, n_trn)[2 * n_trn:]
    pat16 = np.array(tx.J_PRIME, dtype=np.int64)
    run16 = np.array(getattr(tx, j_pattern), dtype=np.int64)
    hit = np.flatnonzero(d[:d.size - 15] == pat16[0])
    for p in hit.tolist():
        if d[p:p + 16].tolist() == pat16.tolist() and p >= 16 and p % 16 == 0 \
                and d[p - 16:p].tolist() == run16.tolist():
            return n_trn + p // 2
    return None


def jprime_search(bits: np.ndarray, n_trn: int, start_bit: int = 16, j_pattern: str = "J_4PT"):
    """Find J' in the *already-descrambled* stream, scanning only from ``start_bit`` onwards.

    ``bits`` is what ``_full_descramble(idx, role, n_trn)`` returns (the whole descrambled stream, not
    sliced). Positions are counted *relative to the end of TRN* - the first bit after the TRN is
    position 0 - so J' can only start on a 16-bit boundary of that grid, exactly as ``find_jprime``
    requires. ``start_bit`` is where to resume, so a caller rescanning a growing stream can pass the
    cursor from last time and inspect only new bits, keeping a repeated rescan linear rather than
    quadratic. ``j_pattern`` is the J pattern that ran before J' (see ``find_jprime``).
    Returns ``(symbol_index_or_None, next_start_bit)``; the cursor is always advanced past
    every position examined, so a position is never examined twice.
    """
    b = np.asarray(bits, dtype=np.int64)
    pat16 = np.array(tx.J_PRIME, dtype=np.int64)
    run16 = np.array(getattr(tx, j_pattern), dtype=np.int64)
    base = 2 * n_trn                                  # first bit after TRN, in absolute coordinates
    tail = b[base:]
    # J' immediately follows a J unit (11.4.1.1.1: the caller stops sending J, sends one J', then
    # TRN), so a candidate is J_PRIME preceded by a J unit.
    #
    # Positions are stepped by 2 bits -- one symbol -- rather than by a whole 16-bit J unit. The
    # absolute bit origin here is 2*n_trn, and n_trn is only ever an *estimate* of where the caller's
    # TRN ended, so the caller's J/J' run can sit a few symbols off this grid. Measured across the
    # corpus the miss was 12 bits (3com-messagemodem) and 2 bits (agere1648c): both carry a textbook
    # J-PRIME straight after a J unit, and a 16-bit step skipped over both, which is why six clips
    # never reported a J'. A random 32-bit match has probability 2**-32 per position, so scanning
    # every symbol rather than every eighth costs a factor of 8 and costs no false positives.
    start = max(start_bit, 16)
    start -= start % 2
    found = None
    p = start
    while p + 16 <= tail.size:
        if np.array_equal(tail[p:p + 16], pat16) and np.array_equal(tail[p - 16:p], run16):
            found = n_trn + p // 2
            break
        p += 2
    return found, max(p, start)


class JPrimeScanner:
    """Incremental J' search over a growing 4-point phase-3 symbol stream.

    ``find_jprime`` descrambles and rescans the whole symbol history on every call. That is fine once,
    but the answerer polls for J' every 8 symbols while it waits, so a J' that has not arrived yet turns
    the wait into an O(n^2) CPU sink - tens of thousands of symbols rebuilt per poll, on a live call.
    This seeds itself once from the stream as it stands when phase 4 starts (the J run is normally
    already there, so almost all the work happens in that one pass) and thereafter extends only the new
    symbols. The descrambler is memoryless - ``_descramble_np`` reads the *input* taps, not its own
    output - so extending it costs just the new bits plus their 23-bit lookbehind. Combined with
    ``jprime_search``'s 16-bit cursor the total cost is linear in the number of symbols seen.

    ``update`` returns the J' symbol index once it appears and ``None`` until then; it keeps returning
    that same index afterwards so a caller need not remember it found it.

    ``idx`` may be a plain list - which is what the answerer's phase-3 receiver keeps - so only the newly
    appended tail is read, and the raw / descrambled buffers double rather than being reallocated per
    poll. Both of those matter as much as the descrambler itself: converting the list or concatenating
    the buffers once per poll would put the O(n) right back and make the wait quadratic again.
    """

    def __init__(self, idx, role: str, n_trn: int, j_pattern: str = "J_4PT"):
        self.role = role
        self.tap = descramble_tap(role)
        self.n_trn = int(n_trn)
        self.j_pattern = j_pattern
        self.found: int | None = None
        self._cursor = 16
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size < self.n_trn:
            raise ValueError(f"JPrimeScanner must start past the TRN end: {idx.size} symbols < n_trn={self.n_trn}")
        # Same split _full_descramble uses: absolute up to the TRN end, differentially coded after it.
        raw = np.concatenate((_interleave(idx[:self.n_trn]), _interleave(_differential(idx)[self.n_trn:])))
        dec = _descramble_np(raw, self.tap)
        self._nsym = int(idx.size)
        self._nraw = self._ndec = raw.size
        self._cap = max(1024, 2 * raw.size)
        self._raw = np.zeros(self._cap, dtype=np.int64)
        self._dec = np.zeros(self._cap, dtype=np.int64)
        self._raw[:self._nraw] = raw
        self._dec[:self._ndec] = dec
        self.found, self._cursor = self._search()

    def _search(self):
        return jprime_search(self._dec[:self._ndec], self.n_trn, self._cursor, self.j_pattern)

    def _reserve(self, extra: int) -> None:
        if self._nraw + extra <= self._cap:
            return
        cap = max(self._nraw + extra, 2 * self._cap)
        self._raw = np.concatenate((self._raw[:self._nraw], np.zeros(cap - self._nraw, dtype=np.int64)))
        self._dec = np.concatenate((self._dec[:self._ndec], np.zeros(cap - self._ndec, dtype=np.int64)))
        self._cap = cap

    def _raw_at(self, start: int, count: int) -> np.ndarray:
        """Raw (pre-descramble) bits at absolute positions, zero-filled outside the known range."""
        out = np.zeros(count, dtype=np.int64)
        lo, hi = max(start, 0), min(start + count, self._nraw)
        if hi > lo:
            out[lo - start:hi - start] = self._raw[lo:hi]
        return out

    def _extend(self, raw_new: np.ndarray) -> None:
        """Append raw bits and their descrambled values, matching ``_descramble_np`` exactly."""
        m = raw_new.size
        lo = self._nraw
        self._reserve(m)
        # Append before gathering the taps: for the last `tap` positions of the new run the tap reads
        # raw bits that are themselves new, so they have to be in place first.
        self._raw[lo:lo + m] = raw_new
        self._nraw = lo + m
        d = raw_new.copy()
        if self.tap:
            d ^= self._raw_at(lo - self.tap, m)
        d ^= self._raw_at(lo - 23, m)
        self._dec[lo:lo + m] = d
        self._ndec = lo + m

    def update(self, idx) -> int | None:
        """Consume any symbols appended to ``idx`` and return the J' symbol index, or None while it is
        still absent."""
        if self.found is not None:
            return self.found
        n = len(idx)
        if n <= self._nsym:
            return None
        k0 = self._nsym
        # Everything from the TRN end on is differentially coded, and the scanner starts after that, so
        # each new symbol's value is its difference from *its own* predecessor - the last symbol already
        # consumed for the first one, and the preceding element of the chunk for the rest.
        new = np.asarray(idx[k0:], dtype=np.int64)
        prev = np.empty_like(new)
        prev[0] = idx[k0 - 1]
        prev[1:] = new[:-1]
        self._extend(_interleave((new - prev) % 4))
        self._nsym = n
        self.found, self._cursor = self._search()
        return self.found
