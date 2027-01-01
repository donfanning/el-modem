"""Bounded data-only observations; these are not a rate-selection rule.

The detector's accumulated minimum survivor cost is in squared forward-waveform
grid units, using its own decision-directed precoder history. It is not error
probability or a residual against known transmitted symbols. A wrong surviving
path can have a small cost. Divide by two symbols per 4D interval, not by signal
energy: the latter would reintroduce the density-dependent NMSE comparison.
Nonlinear profiles have nonuniform waveform spacing; no universal threshold is
implied by this report. Sample once per receive batch, without tracing symbols.
"""
from collections import deque
import math

import numpy as np


def _wrapped_variance(sigma):
    """Per-dimension variance of N(0, sigma^2) folded into one decision cell [-1, 1): the error a nearest-point
    decision on a spacing-2 grid reports when the noise is Gaussian."""
    if sigma <= 0:
        return 0.0
    n = 200
    x = -1 + 2 * (np.arange(n) + .5) / n
    folded = np.exp(-(x + 2 * np.arange(-4, 5)[:, None]) ** 2 / (2 * sigma * sigma)).sum(axis=0)
    return float(x * x @ folded) * 2 / n / (sigma * math.sqrt(2 * math.pi))


def _fold_table():
    rows, sigma = [], 0.01
    hi = 3 * _wrapped_variance(sigma)
    while True:
        frac = hi                                               # reported error / ceiling
        rows.append((frac, 3 * sigma * sigma))                  # true noise / ceiling
        hi = 3 * _wrapped_variance(sigma * 1.01)
        # Stop where the reported error stops following the noise: a log-slope of 1/2 turns a 10 % error in
        # what is measured into ~20 % (0.8 dB) in the estimate, under half a V.34 rate step. That is at about
        # 0.77 of the ceiling (sigma ~ 0.58 per dimension); beyond it the reading is only a floor.
        if (math.log(hi) - math.log(frac)) / (2 * math.log(1.01)) < 0.5:
            return rows
        sigma *= 1.01


_FOLD = _fold_table()
MEASURABLE_FRACTION = _FOLD[-1][0]


def unfolded_nmse(nmse, ceiling):
    """The line's NMSE from a decision NMSE and its ceiling, undoing the fold of noise into the decision cell
    (a reading of 0.65 of the ceiling is 0.75 of it in truth). None beyond MEASURABLE_FRACTION: the line is
    worse than this constellation's decisions can say."""
    if nmse is None:
        return None
    if ceiling is None or ceiling <= 0:
        return nmse
    frac = nmse / ceiling
    if frac > MEASURABLE_FRACTION:
        return None
    lo = (0.0, 0.0)
    for row in _FOLD:
        if row[0] >= frac:
            (f0, t0), (f1, t1) = lo, row
            return ceiling * (t0 + (t1 - t0) * (frac - f0) / max(f1 - f0, 1e-12))
        lo = row
    return None


class DataQuality:
    def __init__(self, detector, profile, baud, min_symbols=512, history=32, held_symbols=0):
        if min_symbols < 2 or history < 1:
            raise ValueError('positive batch size and history required')
        self.detector = detector
        self.profile = dict(rate=profile.rate, baud=baud,
                            nonlinear=bool(profile.nonlinear),
                            precoded=bool(any(detector.h)),
                            constellation_points=len(detector.pts))
        self.min_symbols = min_symbols
        self.windows = deque(maxlen=history)
        self._interval = detector.m4
        self._cost = detector.metric_offset
        self.symbols = self.window_count = self.discarded_symbols = 0
        self.invalid_batches = 0
        self.total_cost = 0.0
        self._held_symbols = held_symbols
        self._decision = None              # equalizer decision-error totals at the last window edge
        self.restores = 0                  # times the receiver was put back to an earlier state (v34_rollback)

    def _decision_delta(self, decision):
        """(decision NMSE, its ceiling) since the last window edge, in B1's held-out domain; move the edge.

        Decisions sit on a grid of spacing 2, so a nearest-point error can never exceed the cell's: 2/3 grid
        units squared per symbol when the noise fills the cell. The ceiling is that over the measured mean
        decision energy. Near it the NMSE no longer measures the line, it only says the line is at least that
        bad (live-simulated 24 dB and 28 dB at 33600 both read ~0.001; their B1s were 0.004 and 0.002)."""
        if decision is None:
            return None
        now, last = tuple(decision), self._decision
        self._decision = now
        if last is None or now[2] <= last[2] or now[1] <= last[1]:
            return None
        energy = (now[1] - last[1]) / (now[2] - last[2])
        return (now[0] - last[0]) / (now[1] - last[1]), (2.0 / 3.0) / energy

    def receiver_restored(self, decision):
        """The equalizer was put back to an earlier state: what is pending was measured before that."""
        self.restores += 1
        self.sample(suspended=True, decision=decision)

    def sample(self, *, suspended=False, held_symbols=None, decision=None):
        """Observe accumulated data cost. Holds discard the whole pending batch.

        A new detector requires a new collector, as production initialization
        does on every B1/core/rate epoch. Never difference costs across detectors.
        """
        interval = self.detector.m4
        cost = float(self.detector.metric_offset)
        symbols = 2 * (interval - self._interval)
        loss = cost - self._cost
        if held_symbols is not None:
            suspended = suspended or held_symbols != self._held_symbols
            self._held_symbols = held_symbols
        if symbols < 0 or not math.isfinite(loss) or loss < -1e-8:
            self.invalid_batches += 1
            self._interval, self._cost = interval, cost
            self._decision_delta(decision)
            return None
        if suspended:
            self.discarded_symbols += symbols
            self._interval, self._cost = interval, cost
            self._decision_delta(decision)
            return None
        if symbols < self.min_symbols:
            if self._decision is None and decision is not None:
                self._decision = tuple(decision)
            return None
        loss = max(0.0, loss)
        row = dict(end_interval=interval, symbols=symbols,
                   path_cost_per_symbol=loss / symbols)
        measured = self._decision_delta(decision)
        if measured is not None:
            row['decision_nmse'], row['decision_ceiling'] = measured
        self.windows.append(row)
        self.window_count += 1
        self.symbols += symbols
        self.total_cost += loss
        self._interval, self._cost = interval, cost
        return row

    def report(self):
        return dict(domain='squared forward-waveform grid units per symbol',
                    reference='minimum survivor path; decision-directed feedback',
                    selection_enabled=False, profile=dict(self.profile),
                    symbols=self.symbols, windows=self.window_count,
                    discarded_symbols=self.discarded_symbols,
                    invalid_batches=self.invalid_batches, receiver_restores=self.restores,
                    path_cost_per_symbol=(self.total_cost / self.symbols
                                          if self.symbols else None),
                    recent=[dict(row) for row in self.windows])


def observe(engine, state, eq):
    monitor = state.get('quality')
    if monitor is not None:
        guard = getattr(eq, '_input_guard', None)
        from v34_transport import held_symbols
        row = monitor.sample(suspended=bool(getattr(guard, 'holding', False)),
                             held_symbols=held_symbols(eq), decision=getattr(eq, 'decision_stats', None))
        import v34_rollback
        v34_rollback.observe(engine, state, eq, row)
