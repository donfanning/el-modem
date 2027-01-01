"""V.34 data mode with the compiled receiver (V34_NATIVE=1): runs of ordinary symbols.

``SymbolEq`` keeps the state. A run covers the symbols for which ``SymbolEq.step`` would only do its ordinary work: every
loop running, no lost audio in the window, enough power, and the window on the trajectory grid. The caller takes any
other symbol with ``step``, and tries again.
"""
from __future__ import annotations

import functools
import math

import numpy as np

import dsp_native
import v34_receive
import v34_rx
import v34_viterbi


def _own_step() -> bool:
    """Whether one symbol at a time would go through ``SymbolEq.step`` itself. A diagnostic replaces it; the recorder
    (v34_diagnostic) only looks at the symbols of training, B1 and what else it was asked for, and says when."""
    step = v34_rx.SymbolEq.step
    return step.__module__ == 'v34_rx' or getattr(step, 'passes_through', bool)()


def _ordinary(eq, receiver) -> bool:
    """Whether the next symbols can be ordinary ones at all."""
    R, guard = eq.R, eq._input_guard
    return (type(eq) is v34_rx.SymbolEq and _own_step()
            and eq.timing_mode == 'gradient' and eq.adapt and eq.adapt_nlms and eq.adapt_taps
            and eq._tap_update_error_threshold is None and eq._native_feedback and not eq._native_decision_feedback
            and eq._rust_feedback is None and not eq.kff and eq._step_profile is None
            and eq._timing_state_trace is None and not getattr(eq, '_clock_capture', False)
            and not (receiver is not None and receiver.profile.nonlinear)
            and (guard is None or guard.armed and not guard.holding)
            and (eq.residual_tap is None or hasattr(eq.residual_tap, 'after_run'))
            and eq._traj and eq._g_traj and eq._g_spl == R.spl)


def _gridded(eq) -> bool:
    """The trajectory grid covers the audio there is now; each packet of audio needs a new one."""
    R = eq.R
    if eq._g_zlen != len(R._z) or eq._g_origin != getattr(R, '_bb_origin', 0):
        # with no clock drift at all SymbolEq.window takes its exact grid
        if abs(eq.vel) <= 1e-12 and abs(eq._g_vel) <= 1e-12 or not eq._rebuild_trajectory():
            return False
    return eq._d2grid is not None


def _heard(eq, count: int) -> bool:
    """No made-up audio in the windows of the next ``count`` symbols (v34_transport.feedback_support, a little wider)."""
    guard, R = eq._transport_guard, eq.R
    if guard is None or not guard.ranges or not hasattr(R, '_pcm_source_offset'):
        return True
    at = R._pcm_source_offset + R.lag + (R.LEAD + eq.k + R.delay) * R.spl + eq.dt
    reach = eq.span * R.spl / 2 + 60
    first, last = at - reach, at + (count - 1) * (R.spl + abs(eq.vel)) + reach
    return not any(start <= last and end > first for start, end in guard.ranges)


def symbols(eq, decide, limit: int, heard=None) -> list[complex]:
    """``eq.step(decide=decide)`` for the ordinary symbols before ``limit``; empty where the next one is not.

    ``heard``: told of every symbol in turn, and the one it returns True for is the last."""
    native = dsp_native.module('V34_NATIVE', 'v34_symbols')
    if native is None or dsp_native.setting('V34_DATA_TRACE'):
        return []
    receiver = None if decide is v34_rx.decide4 else getattr(decide, '__self__', None)
    if receiver is not None and (type(receiver) is not v34_receive.Receiver
                                 or decide.__func__ is not v34_receive.Receiver.decide):
        return []
    if receiver is None and decide is not v34_rx.decide4 or not _ordinary(eq, receiver):
        return []
    count, tap, guard, stats = limit - eq.k, eq.residual_tap, eq._input_guard, eq.decision_stats
    if tap is not None:
        count = min(count, tap.BATCH - tap.count)
    if count <= 0 or not _heard(eq, count) or not _gridded(eq):
        return []
    if tap is not None:
        tap.before()
    least = learning = None
    if guard is not None:
        least, data = -math.inf, guard._data              # without a reference: no bar, but the power is measured
        if guard.reference is not None:
            least = guard.ENTER_RATIO * guard.reference
        if data is not None and guard.reference is not None:
            learning = (data['windows'], data['mean'], data['var'], data['skip'], guard.RETURN_SYMBOLS,
                        guard.DATA_WINDOWS[1])
    if receiver is None:
        points, slicer = v34_viterbi.compiled_points(4), None              # its own four points, as decide4
    else:
        points = v34_viterbi.compiled_points(len(receiver.drx._pts))
        slicer = receiver.h, receiver.slicer_hist, 2. ** receiver.tx.w

    def run(count):
        return native.v34_symbols(
            points, eq.h, (eq._grid, eq._dgrid, eq._d2grid),
            (eq._g_k0, eq._g_shift, eq._g_dt, eq._g_vel, eq.R.spl / 2, eq.MARGIN, eq.GRID, eq.TRAJECTORY_TOLERANCE),
            (eq.k, eq.dt, eq.vel, eq.phase, eq.freq), (eq.mu, eq.kp, eq.ki, eq.R.spl * .001), eq._gradient_rows,
            slicer, (stats[0], stats[1]) if stats else (0., 0.), least, learning, count,
            None if tap is None else (float(eq.R.lag), float(eq.R.LEAD + eq.k + eq.R.delay), eq.R.spl))

    taps = None if heard is None else eq.h.copy()
    result = run(count)
    if not result[0]:
        return []
    if heard is not None:
        last = next((i for i, y in enumerate(result[0], 1) if heard(y)), None)
        if last is not None and last < len(result[0]):
            eq.h[:] = taps                          # nothing but the taps has changed yet: again, up to that symbol
            result = run(last)
    (out, (k, eq.dt, eq.vel, eq.phase, eq.freq), eq._gradient_rows, timing, past, sums, learning, power, traced,
     band_due) = result
    eq._n += len(out)
    eq._tj_k = -1
    eq.last_transport_tainted = False
    eq.last_input_power = power
    if timing is not None:
        eq._gradient_error, eq._gradient_information = timing
    if receiver is not None:
        receiver.slicer_hist, receiver._native_hist_synced = past, False
    if stats is not None:
        stats[0], stats[1] = sums
        stats[2] += len(out)
    if learning is not None:
        guard._data.update(zip(('windows', 'mean', 'var', 'skip'), learning))
        if band_due:
            guard._set_data_ratios()
    eq.k = k
    if tap is not None:
        tap.after_run(traced)
    return out



class TrainingRun:
    """Symbols of TRN that ``SymbolEq.step`` would have read one by one. The equalizer is behind the last of them;
    ``back_to(n)`` puts it behind the first ``n``."""

    def __init__(self, eq, result, points):
        self.eq, self.first, self._taken, self._points = eq, eq.k, eq._n, points
        self.outputs, self.sliced, self.which, self.states, windows, taps, self.energies, self.slip = result
        self.windows = windows.reshape(-1, eq.L)
        self.taps = taps.reshape(-1, eq.L)
        self._shift, self._slips = eq._g_shift, eq.slips

    def __len__(self):
        return len(self.outputs)

    @functools.cached_property
    def turns(self):
        """What turns each symbol back by the carrier phase it was read with."""
        return np.exp([-1j * state[0] for state in self.states[:-1]])

    @functools.cached_property
    def turned(self):
        """The windows turned back so."""
        return self.windows * self.turns[:, None]

    def mean_power(self, count: int) -> float | None:
        """What the 16-point slicer goes by after ``count`` symbols."""
        mean = self.states[count][6]
        return None if math.isnan(mean) else mean

    def back_to(self, count: int) -> None:
        eq = self.eq
        eq.phase, eq.freq, eq.dt, eq.vel, eq.cf, c0, _mean = self.states[count]
        eq.c0 = None if math.isnan(c0) else c0
        eq.h[:] = self.taps[count]
        eq.k, eq._n = self.first + count, self._taken + count
        slipped = self.slip if count == len(self) else 0      # a slip is the last thing a run does
        eq._g_shift = self._shift + slipped
        eq.slips = self._slips + abs(slipped)
        eq.last_window, eq.last_input_power = self.windows[count - 1], self.energies[count - 1]
        guard = eq._input_guard
        if guard is not None and not guard.armed:
            every = eq._guard_sample_every
            for i in range(-self.first % every, count, every):
                guard.observe_training(self.energies[i])
        if eq.residual_tap is not None and count:
            R, states = eq.R, np.array([(state[2], state[0]) for state in self.states[:count]])
            error = np.array([y - self._points[which] for y, which in zip(self.outputs[:count], self.which)])
            place = R.lag + (R.LEAD + self.first + np.arange(count) + R.delay) * R.spl + states[:, 0]
            eq.residual_tap.after_run(np.column_stack((place, states[:, 1], error.real, error.imag)))


FOUR = tuple(v34_rx.decide4(complex(*quarter)) for quarter in ((1, 1), (1, -1), (-1, -1), (-1, 1)))   # as ``which``


def training(eq, sliced16, limit: int) -> TrainingRun | None:
    """The symbols before ``limit``, as many as are ordinary ones of TRN. None: the next one is for ``SymbolEq.step``.

    ``sliced16``: the 16 points, their mean power, the weight of a new symbol in the measured one and that power so far
    (None: none yet), or None for the four points of ``decide4``. The caller settles where it leaves off:
    ``back_to`` has to be called once, with how many of them it takes. The windows are interpolated exactly, as ``step``
    does while the clock fit listens; its trajectory grid is up to some 1e-4 off."""
    native = dsp_native.module('V34_NATIVE', 'v34_training')
    if native is None or type(eq) is not v34_rx.SymbolEq or not _own_step():
        return None
    guard, R = eq._input_guard, eq.R
    if (eq.timing_mode != 'centroid' or not (eq.adapt and eq.adapt_nlms and eq.adapt_taps)
            or eq._tap_update_error_threshold is not None or not eq._native_feedback or eq._native_decision_feedback
            or eq._rust_feedback is not None or eq.kff or eq._step_profile is not None
            or eq._timing_state_trace is not None or eq.decision_stats is not None):
        return None
    tap = eq.residual_tap
    if tap is not None and not hasattr(tap, 'after_run'):
        return None
    count, least = min(limit - eq.k, 4096), -math.inf         # a whole recording may be waiting
    if tap is not None:
        count = min(count, tap.BATCH - tap.count)
    if guard is not None:
        if guard.holding or guard._data is not None:
            return None
        if guard.armed:
            least = guard.ENTER_RATIO * guard.reference if guard.reference is not None else least
        else:                                                 # up to the window it can be armed after
            missing = guard.MIN_REFERENCE_SAMPLES - len(guard.training)
            every = getattr(eq, '_guard_sample_every', 16)
            if missing <= 0:
                return None
            count = min(count, -eq.k % every + (missing - 1) * every + 1)
    if count <= 0 or not _heard(eq, count):
        return None
    place = R.lag + (R.LEAD + eq.k + R.delay) * R.spl - getattr(R, '_bb_origin', 0)
    room = (len(R._z) + getattr(R, '_bb_origin', 0) - getattr(eq, '_filter_future', 0) - 8 - R.lag - eq._offs[-1],
            R.LEAD + R.delay + eq.k)                          # as in SymbolEq.available
    points, mean = (None, None) if sliced16 is None else (sliced16[:3], sliced16[3])
    taps = eq.h.copy()
    result = native.v34_training(
        taps, np.ascontiguousarray(R._z, dtype=complex), place, R.spl,
        (eq.phase, eq.freq, eq.dt, eq.vel, eq.cf, math.nan if eq.c0 is None else eq.c0,
         math.nan if mean is None else mean),
        (eq.mu, eq.kp, eq.ki, eq.ktp, eq.kti, eq.calpha, eq.cdead), eq._n, points, least, room, count)
    if not result[0]:
        return None
    eq.last_transport_tainted = False
    if tap is not None:
        tap.before()
    return TrainingRun(eq, result, FOUR if sliced16 is None else sliced16[0])
