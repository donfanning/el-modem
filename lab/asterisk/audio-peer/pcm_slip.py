"""Recover a V.90/V.92 receiver after the network changed its delay in the middle of a call.

A digital telephone network carries G.711 in blocks of 10 ms, and a jitter buffer on the way that grows or shrinks
inserts or removes whole blocks of it. The codewords around the change are untouched; the stream is only displaced.
Two-way recordings of our own calls on 2026-12-16 (nibbler -> voip.ms -> Telnyx -> arecibo) show steps of 10, 20 and
70 ms while every RTP packet arrived in order and on time. A displaced stream decodes as garbage for ever: one such
step ended a 48000 bit/s V.90 transfer (upstream unreadable for 96 s) and stalled a V.92 start-up for 36 s.

``UpstreamSlip`` is for the analogue-modulated upstream (V.34 QAM): a displacement by N samples moves the sampling
instant by N and turns the carrier by 2*pi*fc*N/8000, and nothing else. ``FrameSlip`` is for the PCM downstream: a
displacement moves the boundary of the six-codeword data frames.

Both act only when the stream has become measurably worse than it was on this line and one displacement makes it as
good as before; otherwise they change nothing and the caller decides about a retrain.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from v34_rollback import StateHistory
from v34_rx import interp

FS = 8000
BLOCK = 80                      # G.711 networks move audio in 10 ms blocks (RFC 3551: 10 ms multiples; G.711 itself 125 us)
FRAME = 6


def delay_steps(session) -> list:
    """The delay steps a V.90 or V.92 session followed, for the call report."""
    side = getattr(session, "_p4", None)
    data = getattr(side, "data_rx", None)
    holders = (getattr(session, "upstream", None), getattr(side, "_decoder", None), data,
               getattr(getattr(data, "new_receiver", data), "rx", None))
    return [step for holder in holders for step in (getattr(holder, "delay_steps", None) or ())]


class UpstreamSlip:
    """Watches the decided symbols of a qualified V.34-modulated data stream (``v34_rx.SymbolEq``)."""

    WINDOW = 128                # symbols per quality window, and per displacement test
    SCREEN = 32                 # symbols for the first look at every displacement
    REACH = 24                  # blocks either way. At 3429 baud / 1959 Hz timing and carrier repeat after 49 blocks,
    #                             so a wider search could not tell the displacements apart
    ALIAS = 0.05                # of a symbol, and of a quarter turn: two displacements closer than this look the same

    MIN_GOOD = 3                # windows (0.1 s) that say what this line is like; B1 has already qualified the state
    GARBAGE = 1 / 3             # mean squared distance to the odd-integer grid. A symbol that has nothing to do with
    #                             the grid gives 2/3; at half of that no code in V.34 decodes

    def __init__(self, eq):
        self.eq = eq
        self.history = StateHistory(None, min_rows=self.MIN_GOOD)
        self.garbage_since: int | None = None
        self.edge = tuple(eq.decision_stats)
        self.bad_since: int | None = None       # first symbol of the current run of bad windows
        self.slips: list[dict] = []
        self.searches = 0
        # Two displacements d apart give the same decisions when d is a whole number of symbols and turns the carrier
        # by whole quarter turns (the grid is symmetric under them). Within the reach that holds only at 3429 baud;
        # at the other rates (2400 and 3000 every block, 3200 every 5 or 7) no displacement can be told from its
        # aliases, so none is searched for and the caller retrains as before.
        self.alias_blocks = self.alias_period(eq.R.spl, eq.R.fc)
        self.searchable = self.alias_blocks > 2 * self.REACH
        # A step on the way to us moves our echo with the far signal, and until the canceller finds it (seconds
        # under a far signal 25 dB stronger) the misplaced echo hides the displacement. ``echo(shift, lo, hi)``: what
        # moving the canceller's estimate by ``shift`` samples adds to the baseband at indices lo..hi, or None;
        # ``echo_moved(shift)`` moves it. Set by watch_v34_data where a canceller runs.
        self.echo = self.echo_moved = None
        self.echo_reach = 0                     # blocks
        self._ring, self._ring_for = 0, None    # which ring of the joint search comes next, in which bad episode

    @classmethod
    def alias_period(cls, spl: float, fc: float) -> int:
        """The fewest blocks by which two displacements alias, up to 2 * REACH + 1 (none within the reach)."""
        for blocks in range(1, 2 * cls.REACH + 1):
            symbols = blocks * BLOCK / spl
            quarters = 4 * fc * blocks * BLOCK / FS
            if abs(symbols - round(symbols)) < cls.ALIAS and abs(quarters - round(quarters)) < cls.ALIAS:
                return blocks
        return 2 * cls.REACH + 1

    @property
    def unreadable_symbols(self) -> int:
        """Length of the current run of symbols that cannot be decoded at all (worse than usual is not enough)."""
        return 0 if self.garbage_since is None else self.eq.k - self.garbage_since

    def after_feed(self) -> dict | None:
        """Call between symbols. Returns the displacement that was corrected, or None."""
        eq, stats = self.eq, self.eq.decision_stats
        count = stats[2] - self.edge[2]
        if count < self.WINDOW:
            return None
        energy = stats[1] - self.edge[1]
        nmse = (stats[0] - self.edge[0]) / energy if energy > 0 else math.inf
        if (stats[0] - self.edge[0]) / count < self.GARBAGE:
            self.garbage_since = None
        elif self.garbage_since is None:
            self.garbage_since = eq.k - count
        self.edge = tuple(stats)
        self.history.window(eq, dict(decision_nmse=nmse, symbols=count))
        if not self.history.bad:
            self.bad_since = None
            return None
        if self.bad_since is None:
            self.bad_since = eq.k - count
        return self._search(nmse)

    def _projected(self):
        """The last good state (not the very last: it may hold the start of the change) with its measured rates."""
        rows = list(self.history.rows)[:-1]
        if len(rows) < self.MIN_GOOD - 1:
            return None
        state = rows[-1][2]
        rates = [r for r in self.history.rates if r[0] <= state['k']]
        if not rates:
            return None
        return state, float(np.mean([r[1] for r in rates])), float(np.mean([r[2] for r in rates]))

    def _turn(self, blocks):
        return 2 * math.pi * self.eq.R.fc * blocks * BLOCK / FS

    def _nmse(self, state, freq, vel, blocks, symbols, echo=False):
        """Decision error of the newest audio if the stream is displaced by each of ``blocks`` (and with ``echo``, our
        echo by as much: both came over the same path)."""
        eq, R = self.eq, self.eq.R
        base = R.lag + (R.LEAD + R.delay) * R.spl - getattr(R, '_bb_origin', 0)
        newest = len(R._z) - 1 - getattr(eq, '_filter_future', 0) - 8 - eq.span * R.spl / 2
        shift = np.asarray(blocks, dtype=float) * BLOCK
        k0, rate = state['k'], R.spl + vel
        last = np.floor((newest - base - state['dt'] - shift + vel * k0) / rate)
        k = last[:, None] - np.arange(symbols)[None, :]
        centre = base + k * R.spl + state['dt'] + vel * (k - k0) + shift[:, None]
        offsets = (np.arange(eq.L) - eq.span) * R.spl / 2
        where = centre[:, :, None] + offsets
        if echo:
            # Each candidate reads its own corrected copy of the newest baseband; all go to the receiver's own
            # interpolator in one call, laid end to end.
            parts, at, missing = [], [], []
            start = 0
            for i, b in enumerate(blocks):
                lo, hi = int(np.floor(where[i].min())) - 8, int(np.ceil(where[i].max())) + 8
                fix = self._echo_fix(int(b), lo, hi)
                if fix is None:                             # no history to judge this one by
                    missing.append(i)
                    fix = np.zeros(hi - lo, dtype=complex)
                z = R._z[max(lo, 0):hi]
                local = np.zeros(hi - lo, dtype=complex)
                local[max(lo, 0) - lo:max(lo, 0) - lo + len(z)] = z
                parts.append(local + fix)
                at.append(where[i] - lo + start)
                start += hi - lo + 16                       # a gap wider than the interpolator's reach
                parts.append(np.zeros(16, dtype=complex))
            window = _interpolate_on(eq, np.concatenate(parts), np.concatenate(at).reshape(-1))
            window = window.reshape(len(shift), symbols, eq.L)
            window[missing] = math.nan
        else:
            window = eq._interpolate(where.reshape(-1)).reshape(len(shift), symbols, eq.L)
        phase = state['phase'] + freq * (k - k0) - self._turn(np.asarray(blocks, dtype=float))[:, None]
        y = (window @ state['h']) * np.exp(-1j * phase)
        point = 2 * np.floor(y.real / 2) + 1 + 1j * (2 * np.floor(y.imag / 2) + 1)      # V.34 points: odd, odd
        error = np.abs(y - point) ** 2
        nmse = error.sum(axis=1) / np.maximum((np.abs(point) ** 2).sum(axis=1), 1e-30)
        return np.where(np.isfinite(nmse), nmse, math.inf)

    def _echo_fix(self, blocks, lo, hi):
        """The echo correction for one candidate, computed once per search over the widest span asked for."""
        kept = self._echo_cache.get(blocks)
        if kept is None or kept[0] > lo or kept[1] < hi:
            wide = (min(lo, kept[0]), max(hi, kept[1])) if kept is not None else (lo - self.WINDOW * 3, hi)
            kept = self._echo_cache[blocks] = (*wide, self.echo(blocks * BLOCK, *wide))
        if kept[2] is None:
            return None
        return kept[2][lo - kept[0]:hi - kept[0]]

    def _search(self, live) -> dict | None:
        self._echo_cache = {}
        if not self.searchable:
            return None
        found = self._projected()
        if found is None:
            return None
        state, freq, vel = found
        self.searches += 1
        blocks = np.arange(-self.REACH, self.REACH + 1)
        screen = self._nmse(state, freq, vel, blocks, self.SCREEN)
        best = blocks[np.argsort(screen)[:4]]
        nmse = self._nmse(state, freq, vel, best, self.WINDOW)
        order = np.argsort(nmse)
        limit = self.history.limit(self.WINDOW)
        echo = False
        if nmse[order[0]] > limit and self.echo is not None and self.echo_reach:
            # None fits as the echo now is: try each displacement with the echo moved by as much. Each try needs the
            # echo estimate moved and filtered, so one ring of ECHO_RING blocks either way is screened per search,
            # nearest first; the search repeats every few tens of ms while the stream stays bad. The Diamond Mine
            # call (2026-12-16) had 190 ms of zeros inserted towards us, 19 blocks.
            if self._ring_for != self.bad_since:
                self._ring, self._ring_for = 0, self.bad_since
            rings = max(1, -(-self.echo_reach // ECHO_RING))
            lo, hi = self._ring * ECHO_RING, min(self.echo_reach, (self._ring + 1) * ECHO_RING)
            self._ring = (self._ring + 1) % rings
            blocks = np.array([b for b in range(-hi, hi + 1) if lo < abs(b) <= hi])
            screen = self._nmse(state, freq, vel, blocks, self.SCREEN, echo=True)
            best = blocks[np.argsort(screen)[:4]]
            nmse = self._nmse(state, freq, vel, best, self.WINDOW, echo=True)
            order = np.argsort(nmse)
            echo = True
        # One must fit, the next must not, and the two must stand apart by more than the line's own tolerance (the
        # limit's margin over the level): two within it cannot be told apart. With our echo misplaced and the far
        # signal where it was, every displacement decodes alike and one dips under the limit by chance (a forward
        # 20 ms step in the step matrix took a -23 block "repair" at 0.00066 against 0.00073; true ones stand 2-3x
        # apart). The separation is judged within the shortlist this search screened.
        level = float(np.median([row[0] for row in self.history.rows]))
        if nmse[order[0]] > limit or nmse[order[1]] <= max(limit, nmse[order[0]] + (limit - level)):
            return None                                     # none fits, or more than one does
        move = int(best[order[0]])
        if move == 0 and self.garbage_since is None:
            return None                                     # not displaced, only noisier for a moment
        shift, turn = move * BLOCK, self._turn(move)
        eq = self.eq
        eq.restore_tracking(state, freq, vel)
        eq.slips = state['slips']
        eq.dt += shift
        eq.phase -= turn
        if echo:
            self.echo_moved(shift)                          # after the shift: it re-cancels from where reading resumes
        for _, _, row in self.history.rows:                 # the good states belong to the displaced stream now
            row['dt'] += shift
            row['phase'] -= turn
        self.history.bad = 0
        result = dict(samples=shift, symbol=int(eq.k), late_symbols=int(eq.k - self.bad_since),
                      nmse=float(nmse[order[0]]), nmse_before=float(live), echo=echo)
        self.bad_since = self.garbage_since = None
        self.slips.append(result)
        return result


def _interpolate_on(eq, z, positions):
    """The equalizer's own interpolator (native where it has one) on another array."""
    native = getattr(eq, '_rust_interp', None)
    if native is not None:
        return native(z, positions)
    if getattr(eq, '_native_interp', False):
        from v34_interp_native import interpolate
        return interpolate(z, positions)
    return interp(z, positions)


def watch_v34_data(engine, state: dict, eq) -> dict | None:
    """Watch an ordinary V.34 data receiver for a network delay step; call after each batch of symbols.

    The same QAM stream as V.90's upstream, so the same repair: where one displacement brings the equaliser back to
    how this line decoded before, it resumes there, the symbol count and so the framing intact; the symbols decoded
    in between are lost to V.42, which resends them. Elsewhere nothing changes and a retrain decides as before.
    """
    slip = state.get('slip', False)
    if slip is False:
        precoded = any(getattr(state.get('drx'), 'h', ()) or ())
        slip = state['slip'] = None if precoded or eq.decision_stats is None else UpstreamSlip(eq)
        canceller = getattr(engine, '_ec', None)
        if slip is not None and canceller is not None:
            slip.echo = lambda shift, lo, hi: _echo_change(engine, canceller, eq.R, shift, lo, hi)
            slip.echo_moved = lambda shift: _follow(engine, canceller, state, eq, shift)
            slip.echo_reach = UpstreamSlip.REACH
    if slip is None:
        return None
    moved = slip.after_feed()
    if moved is not None:
        engine._ev(f"data rx: network delay step of {moved['samples']} samples repaired after "
                   f"{moved['late_symbols']} symbols (decision NMSE {moved['nmse_before']:.3g} -> {moved['nmse']:.3g})"
                   + (", our echo moved with it" if moved.get('echo') else ""))
    return moved


ECHO_RING = 8               # blocks of the joint search screened per search (the cost stage two measured for one)
_BASEBAND_TAPS = 81         # v34_rx.Receiver.update_baseband's low-pass


def _held(canceller, first, count, delays):
    """Do the canceller's transmit and receive histories hold receive samples first..first+count-1 at every delay?"""
    tx, rx = canceller._tx, canceller._rx
    return (rx.base <= first and first + count <= rx.end
            and all(tx.base <= first - d - canceller.L + 1 and first + count - d <= tx.end for d in delays))


def _retained(engine, first, count):
    """What the receiver holds for receive samples first..first+count-1 (after cancellation), or None."""
    buffer, origin = engine._rx, getattr(engine, '_rx_origin', 0)
    if len(buffer) == getattr(engine, 'rx_t', -1) and origin:          # an offline replay's full PCM (v34_streaming)
        origin = 0
    lo = first - origin
    return buffer[lo:lo + count] if lo >= 0 and lo + count <= len(buffer) else None


def _baseband(R, x, first):
    """``x`` (receive samples from ``first``) as update_baseband makes it: mixed from the source offset, low-passed."""
    half = _BASEBAND_TAPS // 2
    n = np.arange(first, first + len(x)) - R._pcm_source_offset
    k = np.arange(_BASEBAND_TAPS) - half
    h = np.sinc(2 * R.bw / FS * k) * np.hamming(_BASEBAND_TAPS)
    h /= h.sum()
    return np.convolve(x * np.exp(-2j * math.pi * R.fc * n / FS), h, mode='same')


def _echo_change(engine, canceller, R, shift, lo, hi):
    """What the receiver's baseband at indices lo..hi would gain if our echo were ``shift`` samples later than the
    canceller has it: the raw signal less the moved estimate, against what the receiver actually holds (the canceller
    may have bypassed, held or adapted on the way). None where the histories do not cover it."""
    if not canceller.enabled or canceller.bypass or getattr(R, '_pcm_source_offset', None) is None:
        return None
    half = _BASEBAND_TAPS // 2
    first = R._pcm_source_offset + getattr(R, '_bb_origin', 0) + lo - half          # absolute receive sample
    count = hi - lo + 2 * half
    held = _retained(engine, first, count)
    if held is None or not _held(canceller, first, count, (canceller.d0 + shift,)):
        return None
    moved = canceller.rx_segment(first, first + count) - canceller._regressors(first, count, canceller.d0 + shift) @ canceller.w
    return _baseband(R, moved - held, first)[half:half + hi - lo]


def _follow(engine, canceller, state, eq, shift):
    """Move the canceller with the far signal, and cancel again what the receiver has not read yet."""
    canceller.follow(shift, "with the far signal (a network delay step towards us)")
    rollback = state.get('rollback')
    if rollback is not None:
        rollback.moves = canceller.moves        # already handled: not a move to roll the receiver back for
    R = eq.R
    end = getattr(engine, 'rx_t', None)
    if end is None or getattr(R, '_pcm_source_offset', None) is None:
        return
    # From the oldest sample the equalizer may still read (its span behind the current symbol) to the newest.
    reading = (R._pcm_source_offset + R.lag + (R.LEAD + eq.k + R.delay) * R.spl + eq.dt
               - (eq.span + 2) * R.spl / 2 - _BASEBAND_TAPS)
    first = max(int(reading), canceller._rx.base, getattr(engine, '_rx_origin', 0))
    count = end - first
    if count <= 0 or not _held(canceller, first, count, (canceller.d0,)) or _retained(engine, first, count) is None:
        return
    held = _retained(engine, first, count)
    held[:] = canceller.rx_segment(first, end) - canceller._regressors(first, count, canceller.d0) @ canceller.w
    if hasattr(R, '_bb_input_len'):              # update_baseband recomputes from here, its filter edge included
        R._bb_input_len = max(0, min(R._bb_input_len, first - R._pcm_source_offset - getattr(R, '_bb_origin', 0)))


class FrameSlip:
    """Finds the data-frame boundary of a PCM downstream again.

    ``faults(frame) -> True`` when the mapper cannot have sent this frame. With ``hdlc`` a run of seven ones counts
    too: V.42's zero insertion never sends one. ``idle`` is for the time before that, when the line carries ones with a
    few start-stop characters between them (V.42 7.2.1): far more ones than the half a wrong boundary gives. A wrong
    boundary makes these faults common, the right one has none.
    """

    SPAN = 48                   # frames examined (36 ms)
    IDLE_ONES = 0.62            # ADP and ODP with the least marks between them send 0.7 ones or more

    def __init__(self, make_receiver, hdlc: bool = False, frame: int = FRAME, span: int = SPAN):
        self.make, self.hdlc, self.frame, self.span = make_receiver, hdlc, frame, span
        self.recent: deque = deque(maxlen=frame * span + frame - 1)
        self._faults = 0                        # since the last examination
        self.waiting: int | None = None         # codewords still to see before the next examination
        self.moves: list[int] = []
        self._fruitless = 0
        self._pending: int | None = None        # a boundary that won once, to be confirmed
        self._ones = 0
        self.idle = False
        self._idle: deque = deque(maxlen=span)

    def feed(self, frame) -> None:
        """A frame as it was cut, good or bad."""
        self.recent.extend(frame)
        if self.waiting is not None:
            self.waiting -= len(frame)

    def bits(self, bits) -> None:
        """The frame just fed decoded to these. At some rates every frame decodes on every boundary."""
        if self.idle:
            self._idle.append((sum(bits), len(bits)))
            if len(self._idle) == self.span and self._low(self._idle):
                self._idle.clear()
                self.fault(2)
            return
        if not self.hdlc:
            return
        for bit in bits:
            self._ones = self._ones + 1 if bit else 0
            if self._ones == 7:
                self.fault()

    def _low(self, rows) -> bool:
        return sum(r[0] for r in rows) < self.IDLE_ONES * sum(r[1] for r in rows)

    def fault(self, count: int = 1) -> None:
        """The frame just fed cannot have been sent."""
        self._faults += count
        if self.waiting is None:
            # the whole span must lie behind the change; after looks that found nothing, look less and less often
            self.waiting = self.recent.maxlen << min(self._fruitless, 6)

    def _count(self, data, offset) -> int:
        receiver = self.make()
        faults = ones = 0
        settled = 0
        rows = []
        for at in range(offset, len(data) - self.frame + 1, self.frame):
            try:
                bits = receiver.decode_codewords(data[at:at + self.frame])
            except ValueError:
                receiver.discard_frame()
                faults += 1
                ones = settled = 0
                continue
            settled += len(bits)
            if self.idle and settled > 24 + len(bits):
                rows.append((sum(bits), len(bits)))
            if not self.hdlc or settled <= 24 + len(bits):      # the descrambler is still filling
                continue
            for bit in bits:
                ones = ones + 1 if bit else 0
                if ones == 7:
                    faults += 1
        return faults + (2 if rows and self._low(rows) else 0)

    def look(self) -> int | None:
        """Codewords to skip so that the next frame starts on the boundary, or None: not yet, or nothing better."""
        if self.waiting is None or self.waiting > 0:
            return None
        self.waiting = None
        seen, self._faults = self._faults, 0
        if seen < 2:                            # a displaced boundary gives them all the time: this was a line error
            self._pending = None
            return None
        data = list(self.recent)
        # ``recent`` ends on the boundary in use, so that boundary sits at len % frame
        use = len(data) % self.frame
        counts = [self._count(data, (use + move) % self.frame) for move in range(self.frame)]
        move = min(range(self.frame), key=counts.__getitem__)
        others = sorted(count for at, count in enumerate(counts) if at != move)
        # The right boundary has no faults but the line's own: a quarter at most of what a wrong one typically gives,
        # and half of what the luckiest wrong one gave.
        if (move == 0 or counts[0] < 2 or others[0] <= 2 * counts[move]
                or others[len(others) // 2] < 4 * counts[move]):
            self._fruitless = 0 if counts[0] == 0 else self._fruitless + 1
            self._pending = None
            return None
        if self._pending != move:
            # Noise can suit a wrong boundary for a while, even without a single fault where every codeword is valid
            # and only V.42's flags can show one. The same boundary must win again on codewords that come after these
            # before any are skipped. The boundary in use does not change meanwhile, so the same ``move`` names it.
            self._pending = move
            self.recent.clear()
            self.waiting = self.recent.maxlen
            return None
        self._pending = None
        self._fruitless = 0
        self.recent.clear()
        self._idle.clear()
        self._ones = 0
        self.moves.append(move)
        return move
