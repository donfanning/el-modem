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

import cmath
from collections import deque
import math

import numpy as np

import dsp_native
from v34_data import TABLE13
from v34_rollback import StateHistory, median
from v34_rx import _low_pass, _native_baseband, interp, native_interpolator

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


class FrameSync:
    """Finds V.34's data framing again where a displacement leaves every decision as good as before.

    At 2400 and 3000 baud one network block is a whole number of symbols and of quarter carrier turns (at the other
    rates 3, 5 or 7 blocks are): the receiver goes on deciding perfectly, but it counts the symbols wrong, and every
    frame it hands up is garbage until a retrain. The framing is on the line, though. The trellis code ties each 4D
    symbol to the ones before it, and the bit inversions of 9.6.3 break that tie at places that repeat only every
    superframe (280 ms, 28 blocks). With the encoder of Figure 10 written as a parity check over the labels of the
    received points, a clean line gives 1 where an inversion is 0, 3 or 4 intervals back and 0 elsewhere -- wherever
    our count stands, whatever quarter turn the carrier took, and after a wrong decision again within five intervals.
    So the pattern itself says how far the count is off, among the displacements the decisions cannot tell apart.
    """

    SUPERFRAMES = 8                         # kept (2.2 s): what a line near its limit needs, see ODDS
    ODDS = math.log(1e6)                    # the evidence for a new place over any other, per look (one in 20-50 ms).
    #                                         After a wrong move the next looks would say so and move back
    TOUCHED = 6                             # parity checks one wrongly decided pair can disturb
    _NIBBLE = np.array([TABLE13[a] for a in range(8)])

    def __init__(self, detector, alias, reach):
        self.detector = detector
        self.half = 2 * detector.P          # 4D intervals per half data frame: where inversions may be
        inversions = np.asarray(detector._inv)
        self.period = self.half * len(inversions)
        v = np.zeros(self.period, dtype=np.int64)
        v[::self.half] = np.roll(inversions, -detector.inv_offset)
        self.pattern = v ^ np.roll(v, 3) ^ np.roll(v, 4)       # on a clean line, displaced by nothing
        # The displacements to tell apart, one for each place in the superframe, the shortest first.
        each = self.period / 28             # 4D intervals per block of 10 ms
        places = {}
        for blocks in sorted(range(-(reach // alias) * alias, reach + 1, alias), key=lambda b: (abs(b), -b)):
            places.setdefault(round(blocks * each) % self.period, blocks)
        self.blocks = np.array(list(places.values()))
        # what the checks give at each place of our own count, for a stream displaced by each of them
        self.expected = np.array([np.roll(self.pattern, at) for at in places], dtype=np.int8)
        self.keep = self.SUPERFRAMES * self.period
        self.in_place = np.tile(self.pattern, self.SUPERFRAMES + 1).astype(np.int8)
        detector.heard = deque(maxlen=self.keep)
        self.checks = np.zeros(0, dtype=np.int8)        # the parity checks of consecutive intervals ...
        self.next = None                                # ... up to this one
        self._last = []                                 # the pairs the next check looks back on

    def restart(self):
        self.detector.heard.clear()
        self.checks, self.next, self._last = self.checks[:0], None, []

    def _parity(self, rows):
        """The checks of ``rows`` (consecutive intervals); the first four only look back."""
        native = dsp_native.module("V34_NATIVE", "v34_parity")
        checks = native.v34_parity(rows) if native is not None else None
        if checks is not None:
            return checks
        y = np.array([row[1:] for row in rows])
        a, b = np.floor(y.real / 2).astype(np.int64), np.floor(y.imag / 2).astype(np.int64)     # point 2a+1, 2b+1
        f = lambda t: ((t + 1) >> 1) & 1
        label = ((f(a) ^ f(b)) << 2) | ((a & 1) << 1) | ((a + b) & 1)                           # Figure 9
        odd = (a + b) & 1                                                                       # odd quarter turns
        nibble = self._NIBBLE[label[:, 0], label[:, 1]]
        y1, y2, u0 = nibble & 1, (nibble >> 1) & 1, odd[:, 0] ^ odd[:, 1]
        return (u0[4:] ^ u0[1:-3] ^ u0[:-4] ^ y1[3:-1] ^ y2[2:-2] ^ y2[1:-3]).astype(np.int8)

    def _clear(self):
        """Which displacement the newest checks speak for, and how many of them that takes; None: for none."""
        native = dsp_native.module("V34_NATIVE", "v34_framing")
        if native is not None and len(self.expected) > 1:
            return native.v34_framing(self.expected, self.checks, (self.next - 1) % self.period, self.half,
                                      self.ODDS * self.TOUCHED)
        spans = self.half * np.arange(1, len(self.checks) // self.half + 1)    # over so many of the newest checks
        back = np.arange(spans[-1])
        wrong = self.expected[:, (self.next - 1 - back) % self.period] ^ self.checks[::-1][back]
        counts = np.cumsum(wrong.reshape(len(wrong), len(spans), self.half).sum(axis=2), axis=1)
        # the fewest checks that go against a displacement, the next fewest, and which has the fewest
        (first, second), place = np.partition(counts, 1, axis=0)[:2], np.argmin(counts, axis=0)
        noise = (first + 1) / (spans + 2)
        odds = (second - first) * np.log(np.maximum(1 / noise - 1, 1.0))
        clear = np.flatnonzero(odds >= self.ODDS * self.TOUCHED)
        return (int(place[clear[0]]), int(spans[clear[0]])) if len(clear) else None

    def look(self) -> tuple | None:
        """(blocks the stream is displaced by, symbols that say so), or None: in place, or not known."""
        heard = self.detector.heard
        if len(heard) < self.half:
            return None
        rows = [*self._last, *heard]
        heard.clear()
        if rows[-1][0] - rows[0][0] != len(rows) - 1:       # an interval is missing: begin again after the last gap
            rows = rows[max(i for i in range(1, len(rows)) if rows[i][0] != rows[i - 1][0] + 1):]
            self.checks = self.checks[:0]
        if len(rows) > 4:
            self.checks = np.concatenate([self.checks, self._parity(rows)])[-self.keep:]
        self._last, self.next = rows[-4:], rows[-1][0] + 1
        n = len(self.checks)
        if n < self.half:
            return None
        begin = (self.next - n) % self.period
        if np.array_equal(self.checks, self.in_place[begin:begin + n]):
            return None                                 # in place, and nothing is wrong anywhere
        clear = self._clear()
        if clear is None:
            return None
        blocks = int(self.blocks[clear[0]])
        return (blocks, 2 * clear[1]) if blocks else None


class UpstreamSlip:
    """Watches the decided symbols of a qualified V.34-modulated data stream (``v34_rx.SymbolEq``)."""

    WINDOW = 128                # symbols per quality window, and per displacement test
    SCREEN = 32                 # symbols for the first look at every displacement
    REACH = 24                  # blocks either way. At 3429 baud / 1959 Hz timing and carrier repeat after 49 blocks,
    #                             so a wider search could not tell the displacements apart
    ALIAS = 0.05                # of a symbol, and of a quarter turn: two displacements closer than this look the same

    MIN_GOOD = 3                # windows (0.1 s) that say what this line is like; B1 has already qualified the state
    PATIENCE = 256              # bad windows (10 to 14 s) before they are what the line is like: the echo canceller can
    #                             take 4 s to find where our echo went, and only then can the good state be confirmed
    GARBAGE = 1 / 3             # mean squared distance to the odd-integer grid. A symbol that has nothing to do with
    #                             the grid gives 2/3; at half of that no code in V.34 decodes

    def __init__(self, eq, detector=None):
        """``detector``: the trellis detector ``eq``'s data symbols go to, where it can find the framing (FrameSync)."""
        self.eq = eq
        self.history = StateHistory(None, min_rows=self.MIN_GOOD, patience=self.PATIENCE)
        self.garbage_since: int | None = None
        self.edge = tuple(eq.decision_stats)
        self.bad_since: int | None = None       # first symbol of the current run of bad windows
        self.slips: list[dict] = []
        self.searches = 0
        # Two displacements d apart give the same decisions when d is a whole number of symbols and turns the carrier
        # by whole quarter turns (the grid is symmetric under them). Within the reach that never happens at 3429 baud
        # only (2400 and 3000: every block, 3200 every 5 or 7). At the others the decisions name one displacement of
        # each such class, the shortest, and the framing says which of them it was; without a framing to ask, none
        # is searched for and the caller retrains.
        self.alias_blocks = self.alias_period(eq.R.spl, eq.R.fc)
        unique = self.alias_blocks > 2 * self.REACH
        self.reach = min(self.REACH, (self.alias_blocks - 1) // 2)
        # what is left once the decisions have named the shortest of the class, for any step within the reach
        self.framing = (None if unique or detector is None
                        else FrameSync(detector, self.alias_blocks, self.REACH + self.reach))
        self.searchable = unique or self.framing is not None
        # A step on the way to us moves our echo with the far signal, and until the canceller finds it (seconds
        # under a far signal 25 dB stronger) the misplaced echo hides the displacement. ``echo(shift, lo, hi)``: what
        # moving the canceller's estimate by ``shift`` samples adds to the baseband at indices lo..hi, or None;
        # ``echo_moved(shift)`` moves it. Set by watch_v34_data where a canceller runs.
        self.echo = self.echo_moved = None
        self.displaced = None                   # ``displaced(shift, turn, since)``: told of every step, see _displace
        self.echo_reach = 0                     # blocks
        self._put_back = None                   # the good state last returned to in place, by its symbol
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
        found = None if self.framing is None else self.framing.look()
        if found is not None:
            return self._reframe(*found)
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

    def _displace(self, blocks, since=None):
        """Read on where the stream has gone. The symbol count stays the far end's; the good states kept go along.
        ``since``: the symbol of the state the receiver went back to first, if it did."""
        shift, turn = blocks * BLOCK, self._turn(blocks)
        self.eq.dt += shift
        self.eq.phase -= turn
        self.history.displaced(shift, turn)
        if blocks and self.displaced is not None:
            self.displaced(shift, turn, since)
        if self.framing is not None:
            self.framing.restart()
        return shift

    def _reframe(self, blocks, symbols):
        eq = self.eq
        eq.restore_tracking(eq.tracking_state(), eq.freq, eq.vel)       # as it is, but no interpolation kept
        nmse = self.history.rows[-1][0] if self.history.rows else math.nan
        result = dict(samples=self._displace(blocks), symbol=int(eq.k), late_symbols=int(symbols), nmse=float(nmse),
                      nmse_before=float(nmse), echo=False, framing=True)
        self.slips.append(result)
        return result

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

    def _nmse(self, state, freq, vel, blocks, symbols, echo=None):
        """Decision error of the newest audio if the stream is displaced by each of ``blocks`` (and with ``echo``, our
        echo by the blocks given there for each)."""
        eq, R = self.eq, self.eq.R
        base = R.lag + (R.LEAD + R.delay) * R.spl - getattr(R, '_bb_origin', 0)
        newest = len(R._z) - 1 - getattr(eq, '_filter_future', 0) - 8 - eq.span * R.spl / 2
        shift = np.asarray(blocks, dtype=float) * BLOCK
        k0, rate = state['k'], R.spl + vel
        last = np.floor((newest - base - state['dt'] - shift + vel * k0) / rate)
        offsets = (np.arange(eq.L) - eq.span) * R.spl / 2
        turn = self._turn(np.asarray(blocks, dtype=float))
        fixes = None
        if echo is not None:                                    # from the first tap of the first symbol to the last of the last
            first, final = (base + k * R.spl + state['dt'] + vel * (k - k0) + shift for k in (last - symbols + 1, last))
            fixes = []
            for b, lo, hi in zip(echo, np.floor(first + offsets[0]) - 8, np.ceil(final + offsets[-1]) + 8):
                fix = self._echo_fix(int(b), int(lo), int(hi))
                fixes.append(None if fix is None else (int(lo), fix))
        native = dsp_native.module("V34_NATIVE", "v34_displaced")
        if native is not None and getattr(eq, '_rust_interp', None) is None:
            return native.v34_displaced(np.ascontiguousarray(R._z, dtype=complex), offsets,
                                        np.ascontiguousarray(state['h'], dtype=complex), (base, R.spl),
                                        (k0, state['dt'], state['phase']), (vel, freq), newest, shift.tolist(),
                                        turn.tolist(), symbols, fixes)
        k = last[:, None] - np.arange(symbols)[None, :]
        centre = base + k * R.spl + state['dt'] + vel * (k - k0) + shift[:, None]
        if echo is not None:
            # Each candidate reads its own corrected copy of the newest baseband; all go to the receiver's own
            # interpolator in one call, laid end to end.
            parts, at, missing = [], [], []
            start = 0
            for i, found in enumerate(fixes):
                if found is None:                           # no history to judge this one by
                    missing.append(i)
                    at.append(np.zeros(symbols))
                    continue
                lo, fix = found
                hi = lo + len(fix)
                z = R._z[max(lo, 0):hi]
                local = np.zeros(hi - lo, dtype=complex)
                local[max(lo, 0) - lo:max(lo, 0) - lo + len(z)] = z
                parts.append(local + fix)
                at.append(centre[i] - lo + start)
                start += hi - lo + 16                       # a gap wider than the interpolator's reach
                parts.append(np.zeros(16, dtype=complex))
            if not parts:
                return np.full(len(shift), math.inf)
            heard = _equalized(eq, np.concatenate(parts), np.concatenate(at), offsets, state['h'])
            heard = heard.reshape(len(shift), symbols)
            heard[missing] = math.nan
        else:
            heard = _equalized(eq, R._z, centre.reshape(-1), offsets, state['h']).reshape(len(shift), symbols)
        phase = state['phase'] + freq * (k - k0) - turn[:, None]
        y = heard * np.exp(-1j * phase)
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
        self._echo_cache, self._echo_parts = {}, {}
        if not self.searchable:
            return None
        found = self._projected()
        if found is None:
            return None
        state, freq, vel = found
        self.searches += 1
        limit = self.history.limit(self.WINDOW)
        level = median([row[0] for row in self.history.rows])
        echo = None
        blocks, _, nmse = self._shortlist(state, freq, vel, np.arange(-self.reach, self.reach + 1))
        if not blocks[0]:
            if self.garbage_since is not None and self._put_back != state['k']:         # once from each good state
                # In its place, but the receiver has lost it. The good state may lie seconds back by now (our echo
                # moved, and the canceller has just found it), and projected that far it is a little off, which the
                # loops soon take out: it need only be nearer, in dB, to what the line was than to what the receiver
                # makes of it.
                limit = max(limit, math.sqrt(level * live))
            elif nmse[0] <= limit:
                return None                     # not displaced: only noisier for a moment, or it did not last there
        if nmse[0] > limit and self.echo is not None and self.echo_reach:
            # None fits as the echo now is: try the echo moved, by itself (audio inserted or lost on the way to the
            # far end, or behind it) and with the stream (on the way to us). Each place needs the echo estimate moved
            # and filtered, so one ring of ECHO_RING blocks either way is screened per search, nearest first; the
            # search repeats every few tens of ms while the stream stays bad. The Diamond Mine call (2026-12-16) had
            # 190 ms of zeros inserted towards us, 19 blocks.
            limit = self.history.limit(self.WINDOW)
            if self._ring_for != self.bad_since:
                self._ring, self._ring_for = 0, self.bad_since
            rings = max(1, -(-self.echo_reach // ECHO_RING))
            lo, hi = self._ring * ECHO_RING, min(self.echo_reach, (self._ring + 1) * ECHO_RING)
            self._ring = (self._ring + 1) % rings
            self._echo_parts['reach'] = hi * BLOCK
            places = [b for b in range(-hi, hi + 1) if lo < abs(b) <= hi]
            # Where the stream's own displacement would not show, the framing finds it afterwards.
            pairs = [(0, b) for b in places] + [(b, b) for b in places if b % self.alias_blocks]
            blocks, echo, nmse = self._shortlist(state, freq, vel, *np.array(pairs).T)
        # One must fit, the next must not, and the two must stand apart by more than the line's own tolerance (the
        # limit's margin over the level): two within it cannot be told apart. With our echo misplaced and the far
        # signal where it was, every displacement decodes alike and one dips under the limit by chance (a forward
        # 20 ms step in the step matrix took a -23 block "repair" at 0.00066 against 0.00073; true ones stand 2-3x
        # apart). The separation is judged within the shortlist this search screened.
        if nmse[0] > limit or (len(nmse) > 1 and nmse[1] <= max(limit, nmse[0] + (limit - level))):
            return None                                     # none fits, or more than one does
        move, echo_move = int(blocks[0]), 0 if echo is None else int(echo[0])
        eq = self.eq
        eq.restore_tracking(state, freq, vel)
        eq.slips = state['slips']
        shift = self._displace(move, state['k'])
        if not move and not echo_move:
            self._put_back = state['k']
        if echo_move:                                       # after the shift: it re-cancels from where reading resumes
            self.echo_moved(echo_move * BLOCK, bool(move))
        self.history.bad = 0
        result = dict(samples=shift, symbol=int(eq.k), late_symbols=int(eq.k - self.bad_since),
                      nmse=float(nmse[0]), nmse_before=float(live), echo=bool(echo_move))
        if echo_move:
            result['echo_samples'] = echo_move * BLOCK
        self.bad_since = self.garbage_since = None
        self.slips.append(result)
        return result

    def _shortlist(self, state, freq, vel, blocks, echo=None):
        """The four likeliest of these displacements, best first, with their decision error over a full window."""
        best = np.argsort(self._nmse(state, freq, vel, blocks, self.SCREEN, echo))[:4]
        blocks, echo = blocks[best], None if echo is None else echo[best]
        nmse = self._nmse(state, freq, vel, blocks, self.WINDOW, echo)
        order = np.argsort(nmse)
        return blocks[order], None if echo is None else echo[order], nmse[order]


def _equalized(eq, z, centres, offsets, taps):
    """What an equalizer with ``taps`` at ``offsets`` gives at these places of ``z``."""
    window = _interpolate_on(eq, z, (centres[:, None] + offsets).reshape(-1))
    return window.reshape(len(centres), len(offsets)) @ taps


def _interpolate_on(eq, z, positions):
    """The equalizer's own interpolator (native where it has one) on another array."""
    native = getattr(eq, '_rust_interp', None)
    if native is not None:
        return native(z, positions)
    if getattr(eq, '_native_interp', False):
        return native_interpolator()(z, positions)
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
        slip = state['slip'] = (None if precoded or eq.decision_stats is None
                                else UpstreamSlip(eq, state.get('vit')))
        canceller = getattr(engine, '_ec', None)
        if slip is not None:
            slip.displaced = lambda *step: _displace_kept(state, *step)
        if slip is not None and canceller is not None:
            slip.echo = lambda shift, lo, hi: _echo_change(engine, canceller, eq.R, shift, lo, hi, slip._echo_parts)
            slip.echo_moved = lambda shift, stream: _follow(engine, canceller, state, eq, shift, stream)
            slip.echo_reach = UpstreamSlip.REACH
    if slip is None:
        return None
    restores = getattr(state.get('quality'), 'restores', 0)
    if restores != state.get('slip_restores', 0):       # put back by the canceller's find (v34_rollback): what was
        state['slip_restores'] = restores               # decided before does not count against what it decides now
        slip.edge = tuple(eq.decision_stats)
    moved = slip.after_feed()
    if moved is None:
        return None
    late, change = moved['late_symbols'], f"(decision NMSE {moved['nmse_before']:.3g} -> {moved['nmse']:.3g})"
    if moved.get('framing'):
        engine._ev(f"data rx: network delay step of {moved['samples']} samples found in the framing over {late} "
                   f"symbols (decision NMSE {moved['nmse']:.3g} throughout); reading on in step")
        _judge_afresh(state, eq)
    elif moved['samples']:
        engine._ev(f"data rx: network delay step of {moved['samples']} samples repaired after {late} symbols {change}"
                   + (", our echo moved with it" if moved.get('echo') else ""))
    elif moved.get('echo'):
        engine._ev(f"data rx: our echo moved by {moved['echo_samples']} samples, found in the decisions after {late} "
                   f"symbols {change}")
        _judge_afresh(state, eq)
    else:
        # Nothing moved now, so there is nothing to ask the far end: the question holds our own data back for a second
        # (a 60 ms hole in the audio cost busy traffic that). Where the canceller found a moved echo first, v34_rollback
        # has asked.
        engine._ev(f"data rx: receiver put back where it was {late} symbols ago; the stream is not displaced {change}")
    return moved


def _displace_kept(state, shift, turn, since):
    """The states v34_rollback keeps are its own, and go along with a step as ours do. The canceller often finds our
    echo soon after one, and a rollback to where the stream had been would undo the repair."""
    kept = state.get('rollback')
    if kept is None:
        return
    while since is not None and kept.rows and kept.rows[-1][2]['k'] > since:
        kept.rows.pop()                         # later than the state gone back to: it may hold the start of the step
    kept.displaced(shift, turn)
    kept.edge, kept.bad = None, 0               # what was decided out of place says nothing about the line now


def _judge_afresh(state, eq):
    """As after the canceller's own find (v34_rollback): the rate policy judges the line from here on, and asks
    whether the far end still hears us -- what moved our echo may have displaced what it receives, and an answer to a
    question asked before could not be read."""
    monitor = state.get('quality')
    if monitor is not None:
        monitor.receiver_restored(eq.decision_stats)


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
    native = _native_baseband(x, first - R._pcm_source_offset, R.fc, R.bw, _BASEBAND_TAPS)
    if native is not None:
        return native
    n = np.arange(first, first + len(x)) - R._pcm_source_offset
    h = _low_pass(R.bw, _BASEBAND_TAPS)
    return np.convolve(x * np.exp(-2j * math.pi * R.fc * n / FS), h, mode='same')


def _echo_change(engine, canceller, R, shift, lo, hi, kept=None):
    """What the receiver's baseband at indices lo..hi would gain if our echo were ``shift`` samples later than the
    canceller has it: the raw signal less the moved estimate, against what the receiver actually holds (the canceller
    may have bypassed, held or adapted on the way). None where the histories do not cover it.

    ``kept``: a dictionary for the calls of one search, with the largest shift there will be as ``reach``. The raw signal
    less what is held is the same for all of them, and the moved estimate is the same echo, read elsewhere and turned
    with the carrier: each is brought to the baseband once."""
    if not canceller.enabled or canceller.bypass or getattr(R, '_pcm_source_offset', None) is None:
        return None
    half, zero = _BASEBAND_TAPS // 2, R._pcm_source_offset + getattr(R, '_bb_origin', 0)      # receive sample of index 0
    if (_retained(engine, zero + lo - half, hi - lo + 2 * half) is None
            or not _held(canceller, zero + lo - half, hi - lo + 2 * half, (canceller.d0 + shift,))):
        return None
    kept = {} if kept is None else kept

    def part(name, lo, hi, wave, more=0):
        """Indices lo..hi of the baseband of ``wave(first, end)`` (receive samples), worked out for ``more`` around them."""
        begin, z = kept.get(name, (hi, ()))
        if lo < begin or hi > begin + len(z):
            begin, end = lo - more, hi + more
            z = _baseband(R, wave(zero + begin - half, zero + end + half), zero + begin - half)[half:half + end - begin]
            kept[name] = begin, z
        return z[lo - begin:hi - begin]

    raw = part('raw', lo, hi, lambda first, end: canceller.rx_segment(first, end) - _retained(engine, first, end - first))
    # the ends of what is asked for differ by a symbol
    echo = part('echo', lo - shift, hi - shift, lambda first, end: canceller._modelled(first - canceller.d0, end - canceller.d0),
                abs(shift) + max(abs(shift), kept.get('reach', 0)) + 8)
    return raw - echo * cmath.exp(-2j * math.pi * R.fc * shift / FS)


def _follow(engine, canceller, state, eq, shift, stream=True):
    """Move the canceller, with the far signal (``stream``) or alone, and cancel again what the receiver has not read
    yet."""
    canceller.follow(shift, "with the far signal (a network delay step towards us)" if stream else
                     "found in the receiver's decisions")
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
        if type(bits) in (bytes, list) and self.clean(bytes(bits)):
            return
        for bit in bits:
            self._ones = self._ones + 1 if bit else 0
            if self._ones == 7:
                self.fault()

    def clean(self, bits: bytes) -> bool:
        """``bits`` where HDLC could have sent them. False, and nothing done: they are for ``bits``."""
        if self.idle or not self.hdlc or self._ones >= 7:
            return False
        line = b"\1" * self._ones + bits
        if b"\1" * 7 in line:
            return False
        self._ones = len(line) - len(line.rstrip(b"\1"))
        return True

    def run(self, data, bits: bytes, size: int, silent: int) -> None:
        """``feed`` and ``bits`` for several frames in a row, too few to look at the boundary in between: what was cut, and
        what it decoded to, ``size`` bits a frame. The first ``silent`` frames gave nothing yet, the last maybe neither."""
        if not self.idle and (not self.hdlc or self._ones < 7 and b"\1" * 7 not in b"\1" * self._ones + bits):
            self.feed(data)
            self.bits(bits)
            return
        for at in range(len(data) // self.frame):
            self.feed(data[at * self.frame:(at + 1) * self.frame])
            decoded = bits[(at - silent) * size:(at - silent + 1) * size] if at >= silent else b""
            if decoded:
                self.bits(decoded)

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
        at_once = None if self.idle else getattr(receiver, 'faults', None)
        if at_once is not None:
            found = at_once(data[offset:], self.hdlc)
            if found is not None:
                return found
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
