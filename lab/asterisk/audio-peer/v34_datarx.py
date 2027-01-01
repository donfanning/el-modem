"""V.34 data mode receiver pieces: inverse shell mapper, mapping-frame decoder (hard decisions with trellis-state
tracking) and an incremental symbol sampler / equalizer for the stream after B1.

The mapping decoder accepts decided mapper points. Precoder state is reconstructed with
the normative rounding rules; trellis detection is implemented in v34_viterbi.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from functools import lru_cache
from itertools import chain

import numpy as np

import dsp_native
import v34_data as vd
import v34_rx

FS = 8000

# Bounded opt-in trace for diagnosing post-B1 transport gaps. It stores decoder
# coordinates/states and error deltas, never payload bits or audio samples.
DATA_STATE_TRACE_ENABLED = os.environ.get('V34_DATA_STATE_TRACE') == '1'


class _DataStateTrace:
    PRE_FRAMES = 32
    POST_FRAMES = 256
    MAX_GAPS = 8

    def __init__(self):
        self.recent = deque(maxlen=self.PRE_FRAMES)
        self.gaps = []
        self.active = None

    def mark_gap(self, start, count, core):
        event = dict(receive_sample=int(start), concealed_samples=int(count),
                     rx_sample_at_mark=int(getattr(core, 'rx_t', 0)),
                     pre_frames=list(self.recent), post_frames=[])
        if len(self.gaps) >= self.MAX_GAPS:
            self.gaps.pop(0)
        self.gaps.append(event)
        self.active = event

    def record(self, row):
        self.recent.append(row)
        if self.active is not None:
            self.active['post_frames'].append(row)
            if len(self.active['post_frames']) >= self.POST_FRAMES:
                self.active = None

    def report(self):
        return dict(enabled=True, coordinate='V.34 receive symbol / core PCM sample',
                    payload_or_audio_captured=False, pre_frames=self.PRE_FRAMES,
                    post_frames=self.POST_FRAMES, gaps=self.gaps)


def mark_data_state_gap(core, start, count):
    if DATA_STATE_TRACE_ENABLED:
        trace = getattr(core, '_data_state_trace', None)
        if trace is None:
            trace = core._data_state_trace = _DataStateTrace()
        trace.mark_gap(start, count, core)


def begin_data_state_frame(core, eq, drx, states, trellis_quality=None):
    if not DATA_STATE_TRACE_ENABLED:
        return None
    if getattr(core, '_data_state_trace', None) is None:
        core._data_state_trace = _DataStateTrace()
    eq_state = eq.timing_snapshot() if hasattr(eq, 'timing_snapshot') else None
    return dict(rx_sample=int(getattr(core, 'rx_t', 0)), symbol=int(eq.k),
                equalizer_state=eq_state,
                mapping_frame=int(drx.frame_pos),
                mapper_m4=int(drx.m4), mapper_rotation=int(drx.z),
                precoder_history=[[float(complex(x).real), float(complex(x).imag)] for x in drx.x_hist],
                viterbi_emission_quality=trellis_quality,
                mapper_state_before=list(drx.conv.d), mapper_errors_before=int(drx.errors),
                survivor_states=None if states is None else [int(s) for s in states])


def end_data_state_frame(core, token, drx):
    if token is None:
        return
    token.update(mapper_state_after=list(drx.conv.d), mapper_errors_after=int(drx.errors),
                 mapper_m4_after=int(drx.m4), mapper_rotation_after=int(drx.z),
                 precoder_history_after=[[float(complex(x).real), float(complex(x).imag)] for x in drx.x_hist])
    core._data_state_trace.record(token)


def inverse_shell(sm: vd.ShellMapper, rings: list[int]) -> int:
    """R0 from the eight ring indices (inverse of ShellMapper.indices)."""
    M = sm.M
    (m00, m01, m10, m11, m20, m21, m30, m31) = rings
    C = m00 + m01
    Bc = m10 + m11                                            # = B - C
    D = m20 + m21
    Ad = m30 + m31                                            # = A - B - D
    B = C + Bc
    A = B + D + Ad
    E = m00 if C < M else M - 1 - m01
    F = m10 if Bc < M else M - 1 - m11
    G = m20 if D < M else M - 1 - m21
    H = m30 if Ad < M else M - 1 - m31
    g2, g4 = sm._g2, sm._g4
    R4 = E + g2(C) * F
    R5 = G + g2(D) * H
    R2 = R4 + sm.g2_prefix[B][C]
    R3 = R5 + sm.g2_prefix[A - B][D]
    R1 = R2 + g4(B) * R3
    return sm.z8[A] + sm.g4_prefix[A][B] + R1


@lru_cache(maxsize=64)
def _constellation_tables(M: int, q: int):
    """Immutable receive point lookup tables shared by profiles with same M/q."""
    L = 4 * M * 2 ** q
    points = tuple((vd.rotate_cw(vd.QUARTER[qi], r), qi, r)
                   for qi in range(L // 4) for r in range(4))
    pts = np.array([p[0] for p in points])
    pts.setflags(write=False)
    exact = {complex(point): (qi, r, 0.) for point, qi, r in points}
    return points, pts, exact


def prewarm_v34_receive_tables() -> int:
    """Build supported V.34 point tables before an RTP call can need them."""
    import v34_negotiation as negotiation
    bauds = (2400, 2743, 2800, 3000, 3200, 3429)
    prepared = set()
    for rate in range(2400, 33601, 2400):
        for baud in bauds:
            for expanded in (False, True):
                if not negotiation.supported(rate, baud, expanded):
                    continue
                fp = vd.frame_params(rate, baud)
                mp = vd.mapping_params(fp['b'], expanded)
                key = (mp['M'], mp['q'])
                if key not in prepared:
                    _constellation_tables(*key)
                    prepared.add(key)
    return len(prepared)


class DataRx:
    """Decode mapping frames of 2D symbols back to the scrambled primary bits."""

    def __init__(self, rate: int, baud: int, expanded: bool = False, precoder=None):
        profile = os.environ.get('V34_EQ_STEP_PROFILE') == '1'
        timing = {}
        started = time.thread_time_ns() if profile else 0
        # The receive mapper needs only framing and mapping parameters. Avoid
        # constructing DataTx here: its fixed-seed average-power estimate
        # simulates random frames and is unrelated to receive decisions.
        fp = vd.frame_params(rate, baud)
        mp = vd.mapping_params(fp['b'], expanded)
        if profile:
            timing['framing_ns'] = time.thread_time_ns() - started
            started = time.thread_time_ns()
        self.b, self.P, self.J = fp['b'], fp['P'], fp['J']
        self.K, self.M, self.q = mp['K'], mp['M'], mp['q']
        self.swp = vd.swp_pattern(self.P, fp['r'])
        self.shell = vd._shell_mapper(self.M) if self.K else None
        if profile:
            timing['shell_mapper_ns'] = time.thread_time_ns() - started
            started = time.thread_time_ns()
        self.N = fp['N']
        self._avg_power_args = (rate, baud, expanded)
        self._avg_power = None
        self.points, self._pts, self._exact_points = _constellation_tables(
            self.M, self.q)
        if profile:
            timing['constellation_tables_ns'] = time.thread_time_ns() - started
        self.z = 0
        self.conv = vd.ConvEncoder16()
        self.h = list(precoder) if precoder is not None else [0j] * 3
        self.x_hist = [0j] * 3
        self.w = 1 if self.b < 56 else 2
        self.m4 = 0
        self.frame_pos = 0                                    # index into the SWP pattern
        self._inv = vd.INVERSION[self.J]
        self.inv_offset = 2 * self.J - 2
        self.errors = 0
        if profile:
            timing['total_ns'] = sum(timing.values())
            self.construction_timing_cpu_ns = timing

    @property
    def avg_power(self) -> float:
        """Compatibility diagnostic, computed only when a caller requests it."""
        if self._avg_power is None:
            self._avg_power = vd.DataTx._estimate_power(*self._avg_power_args)
        return self._avg_power

    def nearest(self, y: complex) -> tuple[int, int, float]:
        exact=self._exact_points.get(y)
        if exact is not None:return exact
        d = np.abs(self._pts - y)
        i = int(np.argmin(d))
        return self.points[i][1], self.points[i][2], float(d[i])

    def nearest_point(self, y: complex) -> complex:
        """Exact nearest mapper point, with a constant-time interior-grid path.

        Every point has odd integer coordinates. If the nearest point of the
        infinite grid belongs to this finite constellation, it is also the
        nearest permitted point. Preserve the reference first-wins search on
        cell boundaries (including floating-point near ties) and outside the
        constellation, where independent coordinate rounding is insufficient.
        """
        if math.isfinite(y.real) and math.isfinite(y.imag):
            point = complex(2 * math.floor(y.real / 2) + 1,
                            2 * math.floor(y.imag / 2) + 1)
            if (abs(y.real - point.real) < 1 - 1e-10
                    and abs(y.imag - point.imag) < 1 - 1e-10
                    and point in self._exact_points):
                return point
        return complex(self._pts[int(np.argmin(np.abs(self._pts - y)))])

    def decode_frame(self, symbols, *, trellis_states=None) -> tuple[list[int], float]:
        """Eight symbols (on the odd-integer grid) -> the b or b-1 bits of one mapping frame, and the worst distance."""
        if trellis_states is not None:
            if len(trellis_states) != 4 or any(not isinstance(s, (int, np.integer)) or not 0 <= s < 16 for s in trellis_states):
                raise ValueError('four 16-state survivor states required')
        high = bool(self.swp[self.frame_pos % self.P])
        self.frame_pos += 1
        native = vd.native_frames(self)
        if native is not None and len(symbols) == 8:
            got = native.receive(symbols, high, (self.z, self.conv.d, self.m4, self.x_hist), self.h, 2.0 ** self.w,
                                 self.inv_offset, trellis_states)
            if got is not None:                               # None: not every symbol is a point, look for the nearest
                bits, (self.z, delays, self.m4, self.x_hist), broken = got
                self.conv.d = list(delays)
                self.errors += broken
                return list(bits), 0.0
        q = self.q
        groups, rings, worst = [], [], 0.0
        for j in range(4):
            if trellis_states is not None:
                # Bounded traceback decisions may switch survivor histories.
                # Interpret this interval using the state of its chosen path.
                s = int(trellis_states[j])
                self.conv.d = [(s >> shift) & 1 for shift in (3, 2, 1, 0)]
            qa, ra, da = self.nearest(symbols[2 * j])
            qb, rb, db = self.nearest(symbols[2 * j + 1])
            worst = max(worst, da, db)
            z_new = ra
            i_val = (z_new - self.z) % 4
            self.z = z_new
            m4 = self.m4
            self.m4 += 1
            v_inv = 0
            if m4 % (2 * self.P) == 0:
                v_inv = self._inv[(m4 // (2 * self.P) + self.inv_offset) % len(self._inv)]
            # Reconstruct c from decided mapper points, never warped line symbols.
            u0p = vd.rotate_cw(vd.QUARTER[qa], ra)
            u1p = vd.rotate_cw(vd.QUARTER[qb], rb)
            if not any(self.h):
                # Zero MP coefficients imply exactly zero p and c; retain the
                # same reconstructed history without running their quantizers.
                cs=[0j,0j]
                self.x_hist=[u1p,u0p,self.x_hist[0]]
            else:
                cs = []
                for u in (u0p, u1p):
                    p = vd._round_complex(sum(x*h for x,h in zip(self.x_hist, self.h)), 2**-7)
                    c = vd._round_complex(p, 2**self.w)
                    self.x_hist = [u+c-p] + self.x_hist[:2]
                    cs.append(c)
            u0_bit = self.conv.y0 ^ v_inv ^ vd.modulo_bit(*cs)
            diff = (rb - z_new - u0_bit) % 4
            if diff % 2:
                self.errors += 1
            i1 = diff // 2 % 2
            u0p = vd.rotate_cw(vd.QUARTER[qa], ra)
            u1p = vd.rotate_cw(vd.QUARTER[qb], rb)
            self.conv.step(vd.TABLE13[vd.subset_label(u0p + cs[0])][vd.subset_label(u1p + cs[1])])
            mask = (1 << q) - 1
            qbits_a = [(qa >> t) & 1 for t in range(q)]
            qbits_b = [(qb >> t) & 1 for t in range(q)]
            rings += [qa >> q, qb >> q]
            groups.append((i1, i_val & 1, i_val >> 1, qbits_a, qbits_b))
        bits: list[int] = []
        if self.K:
            r0 = inverse_shell(self.shell, rings)
            sb = [(r0 >> t) & 1 for t in range(self.K)]
            bits += sb if high else sb[:-1]
            for g in groups:
                bits += [g[0], g[1], g[2]] + g[3] + g[4]
        else:
            n = self.b if high else self.b - 1
            for j, g in enumerate(groups):
                bits += [g[0], g[1]] + ([g[2]] if j < n - 8 else [])
        return bits, worst


def descramble_stream(bits: list[int], hist: list[int], role: str = "answer") -> list[int]:
    """Self-synchronizing descrambler; ``hist`` carries the previous received (scrambled) bits."""
    tap = 5 if role == "answer" else 18
    native = dsp_native.module("V34_NATIVE", "v34_descramble")
    if native is not None and len(hist) <= 23:
        return list(native.v34_descramble(dsp_native.as_bits(bits), dsp_native.as_bits(hist), tap))
    allb = hist + bits
    n0 = len(hist)
    out = []
    for i in range(n0, len(allb)):
        a = allb[i - tap] if i >= tap else 0
        b = allb[i - 23] if i >= 23 else 0
        out.append(allb[i] ^ a ^ b)
    return out


_DECODE_FRAME = DataRx.decode_frame                       # a diagnostic may replace it, and then wants every frame


def take_frames(core, st, vit, drx, role: str, most: int):
    """The mapping frames ``vit`` has decided, up to ``most``, decoded and descrambled in one go: their bits, and where
    those of each frame end. None where they have to go one by one: compiled code is off, somebody looks at every frame, there is not one
    whole frame, or a point is none of the constellation."""
    if (DATA_STATE_TRACE_ENABLED or vit.emit_metrics or 'pend_metrics' in st
            or type(drx) is not DataRx or DataRx.decode_frame is not _DECODE_FRAME
            or not getattr(core, '_rx_bit_capture_off', False)):
        return None
    pending, decided = st['pend'], vit.decided
    frames = min((len(pending) + 2 * len(decided)) // 8, most)
    if frames < 1 or len(st['hist']) > 23:
        return None
    native = vd.native_frames(drx)
    if native is None:
        return None
    pairs = 4 * frames - len(pending) // 2                # of ``decided``: before them come those still pending
    states = None
    if vit.emit_states:
        states = st.get('pend_states', []) + vit.decided_states[:pairs]
        if len(states) != 4 * frames:
            return None
    elif 'pend_states' in st:
        return None
    points = [*pending, *chain.from_iterable(decided[:pairs])]
    at, period = drx.frame_pos % drx.P, drx.P
    high = drx.swp[at:at + frames]
    if len(high) < frames or at + frames > period:
        high = [drx.swp[(at + i) % period] for i in range(frames)]
    got = native.receive_many(points, high,
                              (drx.z, drx.conv.d, drx.m4, drx.x_hist), drx.h, 2.0 ** drx.w, drx.inv_offset, states,
                              bytes(st['hist']), 5 if role == 'answer' else 18)
    if got is None:
        return None
    raw, last, (drx.z, delays, drx.m4, drx.x_hist), broken = got
    drx.conv.d = list(delays)
    drx.frame_pos += frames
    drx.errors += broken
    st['pend'], st['hist'] = [], list(last)
    st.pop('pend_states', None)
    del decided[:pairs]
    if vit.emit_states:
        del vit.decided_states[:pairs]
    ends, end = [], 0
    for whole in high:
        end += drx.b if whole else drx.b - 1
        ends.append(end)
    return raw, ends


def deliver(core, st, raw, ends) -> None:
    """Hand on the bits of some mapping frames: the taker sees them frame by frame, unless it can tell that that makes no
    difference (``_frames_sink``, which belongs to one ``bit_sink``)."""
    whole = getattr(core, '_frames_sink', None)
    if core.bit_sink is None:
        st["bits"] += raw
    elif whole is not None and whole[0] is core.bit_sink:
        whole[1](raw, ends)
    else:
        for start, end in zip([0, *ends], ends):
            core.bit_sink(list(raw[start:end]))
