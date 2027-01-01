"""Put the data-mode equalizer back to its last good state once a moved echo has been found.

While the echo is in the wrong place the decisions are wrong, and the loops follow them: on Level 29 (2026-12-16) the
echo moved by 170 samples, the canceller found it after about a second, and by then the clock velocity had gone from
-1.2e-4 to -0.3e-4 samples per symbol. With the echo right again the error stayed at its ceiling until a full retrain.
Taps, carrier and clock from before the step, carried forward at the rates measured there, were clean within 0.1 s.

Nothing is rewound: the symbol counter, the trellis, the precoder, the descrambler and LAPM run on. Everything is
judged against this data epoch's own measured level (v34_quality windows), and nothing is done unless the canceller
has applied a move while the receiver was measurably worse than that. Off unless V34_ECHO_ROLLBACK=1.
"""
from collections import deque
import math

import numpy as np

import dsp_native

FS = 8000
MIN_ROWS = 8                # good windows that make a level and a rate estimate
MAX_ROWS = 64               # about 10 s of them
SIGMAS = 6.0                # a window this far above the level is worse than the line was
MIN_PARTIAL = 128           # symbols of an unfinished window that can be judged


def enabled():
    value = dsp_native.setting('V34_ECHO_ROLLBACK', '0')
    if value not in ('0', '1'):
        raise ValueError('V34_ECHO_ROLLBACK must be 0 or 1')
    return value == '1'


def median(values) -> float:
    """``numpy.median`` for the few numbers there are here, in a tenth of the time. None of them is NaN."""
    ordered, half = sorted(values), len(values) // 2
    return float(ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2)


class StateHistory:
    """Equalizer states at the end of good quality windows, for one data epoch (one DataQuality)."""

    def __init__(self, canceller, rates=None, min_rows=MIN_ROWS, patience=MAX_ROWS):
        self.ec = canceller
        self.min_rows = min_rows
        self.patience = patience
        self.moves = getattr(canceller, 'moves', 0)
        self.rows = deque(maxlen=MAX_ROWS)      # (nmse, symbols, state)
        # (symbol, carrier rate, clock rate) at the same moments. A rate change starts a new epoch, with its own
        # level and taps, but the line's clocks run on: these are kept for as long as the equalizer is.
        self.rates = deque(maxlen=MAX_ROWS) if rates is None else rates
        self.bad = 0                            # windows worse than the level since the last good one
        self.edge = None                        # decision totals at the last window edge
        self.restores = self.skipped = 0
        self.discarded = 0                      # symbols the monitor threw away (holds, lost audio)

    def limit(self, symbols):
        """The highest NMSE ``symbols`` decisions give on the line as it was: the level plus its own spread, which
        is never less than that of so many squared errors (relative 1/sqrt(n))."""
        level = [r[0] for r in self.rows]
        mid = median(level)
        return self._limit(symbols, level, mid)

    def _limit(self, symbols, level, mid):
        typical = median([r[1] for r in self.rows])
        spread = 1.4826 * median([abs(value - mid) for value in level]) * math.sqrt(max(typical / symbols, 1.0))
        return mid + SIGMAS * max(spread, mid / math.sqrt(symbols))

    def _above(self, nmse, symbols):
        """``nmse > self.limit(symbols)``, sooner where it is near the level anyway."""
        level = [r[0] for r in self.rows]
        mid = median(level)
        return nmse > mid + SIGMAS * mid / math.sqrt(symbols) and nmse > self._limit(symbols, level, mid)

    def window(self, eq, row):
        """A finished quality window."""
        nmse = row.get('decision_nmse')
        if nmse is None or not math.isfinite(nmse):
            return
        if len(self.rows) >= self.min_rows and self._above(nmse, row['symbols']):
            self.bad += 1
            if self.bad >= self.patience:       # not a disturbance: this is what the line is like now
                self.rows.clear()
                self.bad = 0
            return
        self.bad = 0
        self.rows.append((nmse, row['symbols'], eq.tracking_state()))
        self.rates.append((eq.k, eq.freq, eq.vel))

    def displaced(self, shift, turn):
        """The receiver now reads ``shift`` samples further on, its carrier turned back by ``turn`` (pcm_slip). Every
        state kept goes along: put back as it was, it would read where the stream no longer is."""
        for _, _, state in self.rows:
            state['dt'] += shift
            state['phase'] -= turn

    def degraded(self, stats):
        if len(self.rows) < self.min_rows:
            return False
        if self.bad:
            return True
        if stats is None or self.edge is None:
            return False
        count, energy = stats[2] - self.edge[2], stats[1] - self.edge[1]
        return count >= MIN_PARTIAL and energy > 0 and (stats[0] - self.edge[0]) / energy > self.limit(count)

    def restore(self, eq):
        """True when the state was put back. The last good window may already hold the start of the disturbance, so
        the one before it is used; never further forward than the stretch its rates were measured over."""
        rows = list(self.rows)[:-1]
        if len(rows) < self.min_rows - 1:
            return False
        state = rows[-1][2]
        ahead = eq.k - state['k']
        rates = [r for r in self.rates if r[0] <= state['k']]
        if state['slips'] != eq.slips or ahead <= 0 or not rates or ahead > state['k'] - rates[0][0]:
            return False                        # a slip renumbers the taps
        freq, vel = (float(np.mean([r[i] for r in rates])) for i in (1, 2))
        eq.restore_tracking(state, freq, vel)
        return True


def observe(engine, state, eq, row):
    """Once per receive batch, between symbols, after the quality monitor. ``row``: the window it finished, or None."""
    history = state.get('rollback')
    if history is None and not enabled():
        return
    canceller, monitor = getattr(engine, '_ec', None), state.get('quality')
    if canceller is None or monitor is None or getattr(monitor, 'profile', {}).get('precoded'):
        return                                  # with a precoder, what decisions fed back is not restored: untested
    if history is None or history.ec is not canceller:
        kept = getattr(eq, '_rate_history', None)
        history = state['rollback'] = StateHistory(canceller, kept)
        eq._rate_history = history.rates
        if getattr(canceller, 'trained_in', None) is None:      # this core's sample count at its first data
            canceller.trained_in = getattr(engine, 'rx_t', 0) / FS
    stats = getattr(eq, 'decision_stats', None)
    if monitor.discarded_symbols != history.discarded:      # a hold or lost audio: judge neither side with the other
        history.discarded = monitor.discarded_symbols
        history.edge = None
        history.bad = 0
    if row is not None:
        history.window(eq, row)
    moved, history.moves = canceller.moves != history.moves, canceller.moves
    if moved:
        guard = getattr(eq, '_input_guard', None)
        exchange = getattr(getattr(engine, '_connected_rate', None), 'exchange', None)
        if (history.degraded(stats) and not getattr(guard, 'holding', False) and exchange is None
                and not getattr(eq, 'last_transport_tainted', False)):
            if history.restore(eq):
                history.restores += 1
                engine._ev('receiver state from before the echo moved restored')
            else:
                # Found later than the rates reach (early in a call): pcm_slip puts the receiver back within a few
                # windows if its decisions bear that out. What came before the move says nothing about the line now;
                # the rate policy asked for a retrain on it in the very tick the echo was found.
                history.skipped += 1
            monitor.receiver_restored(stats)
            history.discarded, history.edge = monitor.discarded_symbols, None
        else:
            history.skipped += 1
    if row is not None or history.edge is None:
        history.edge = None if stats is None else tuple(stats)
