"""16-state Viterbi detector for V.34 data mode (with optional precoder and nonlinear projection), working on pairs of equalized 2D symbols.

Per 4D interval m the two symbols (u0, u1) are constrained by the trellis: u1's rotation r1 must have the parity
r0 + U0 where U0 = Y0(state) xor V0(m), and the next state follows from the subset labels of u0 and u1 (Table 13 ->
Y2, Y1). For every received pair the detector keeps, for each state, the best path; the best point per
(subset label, rotation parity) class is found once per symbol, so the branch search costs 16 x 8 x 8 and not L^2.
"""

from __future__ import annotations

import numpy as np
import os
from functools import lru_cache

import dsp_native
import v34_data as vd


@lru_cache(maxsize=16)
def _trellis_geometry(L: int):
    """Build immutable constellation and transition tables once per size."""
    turns = np.array([vd.rotate_cw(1, r) for r in range(4)])
    pts = (np.array(vd.QUARTER[:L // 4])[:, None] * turns).ravel()
    lab, par = vd.subset_labels(pts), np.arange(L) & 1
    cls = [[np.nonzero((lab == subset) & (par == parity))[0]
            for parity in (0, 1)] for subset in range(8)]
    order, starts, cls_ids = [], [], []
    for subset in range(8):
        for parity in (0, 1):
            indices = cls[subset][parity]
            if len(indices):
                starts.append(len(order))
                order.extend(indices)
                cls_ids.append((subset, parity))
    order, starts = np.asarray(order), np.asarray(starts)
    cls_s = np.asarray([item[0] for item in cls_ids])
    cls_p = np.asarray([item[1] for item in cls_ids])

    state = np.arange(16)[:, None, None]
    d1, d2, d3, d4 = (state >> 3) & 1, (state >> 2) & 1, (state >> 1) & 1, state & 1
    nib = np.array([vd.TABLE13[s0] for s0 in range(8)])
    y2, y1 = (nib >> 1) & 1, nib & 1
    next_states = (d4 << 3) | ((d1 ^ y2 ^ d4) << 2) | ((d2 ^ y2) << 1) | (d3 ^ y1)
    flat_next = next_states.reshape(-1)
    incoming = np.asarray([np.nonzero(flat_next == target)[0]
                           for target in range(16)])
    incoming_prev = incoming // 64
    incoming_s0 = (incoming % 64) // 8
    incoming_s1 = incoming % 8
    y0 = np.arange(16, dtype=int) & 1

    arrays = [pts, lab, par, order, starts, cls_s, cls_p, next_states,
              incoming, incoming_prev, incoming_s0, incoming_s1, y0]
    arrays.extend(indices for row in cls for indices in row)
    for array in arrays:
        array.setflags(write=False)
    cls = tuple(tuple(row) for row in cls)
    return (pts, lab, par, cls, tuple(cls_ids), order, starts, cls_s, cls_p,
            next_states, incoming, incoming_prev, incoming_s0, incoming_s1,
            y0)


@lru_cache(maxsize=16)
def _native_trellis_layouts(L: int):
    """Cache the native kernel's immutable labels by constellation size."""
    from v34_trellis_native import layouts
    labels = layouts(_trellis_geometry(int(L))[0])
    labels.setflags(write=False)
    return labels


@lru_cache(maxsize=16)
def compiled_points(L: int):
    return dsp_native.load('V34Points').V34Points(vd.QUARTER[:L // 4])


class TrellisDetector:
    def __init__(self, L: int, J: int, P: int, depth: int = 24, start_state=(0, 0, 0, 0), m4_start: int = 0, precoder=None, w=1, nonlinear=False, energy=1.0, x_hist=None, trace=False, backend=None, erasure_hold=False):
        self.backend=backend or ('numba' if os.environ.get('V34_NATIVE_TRELLIS')=='1' else 'python')
        if self.backend not in ('python','numba'):raise ValueError('unknown trellis backend')
        (self.pts, self.lab, self.par, self.cls, self.cls_ids,
         self._order, self._starts, self._cls_s, self._cls_p,
         self.next, self._cand, self._cand_prev, self._cand_s0,
         self._cand_s1, self.y0) = _trellis_geometry(int(L))
        self.J, self.P = J, P
        self._inv = vd.INVERSION[J]
        self.inv_offset = 2 * J - 2
        self.m4 = m4_start
        self.depth = depth
        # State tables are immutable and shared; survivor and metric state below
        # remains private to this detector instance.
        s0 = (start_state[0] << 3) | (start_state[1] << 2) | (start_state[2] << 1) | start_state[3]
        self.metric = np.full(16, 1e18)
        self.metric[s0] = 0.0
        self.hist: list[dict] = []
        self.erasure_hold = bool(erasure_hold)
        self._gap_hold_active = False
        self._gap_hold_base_depth = depth
        self._gap_erased_intervals = 0
        self._gap_clean_intervals = 0
        self._gap_hold_capacity = 512
        self._gap_hold_limited = False
        self.decided: list[tuple[complex, complex]] = []
        self.emit_states = False
        self.decided_states: list[int] = []
        self.emit_metrics = False
        self.decided_metrics: list[dict] = []
        self.snapshots: list[dict] = []     # per decided interval: surviving state + metric, for offline reachability checks
        self.record_snapshots=True
        self.trace = [] if trace else None  # opt-in; retained even after flush
        self.metric_offset = 0.0
        self.erased_intervals=0
        self.heard = None                   # deque of (interval, y0, y1) before decisions, for pcm_slip.FrameSync
        self.h = list(precoder) if precoder is not None else [0j]*3
        self.x_hist = list(x_hist) if x_hist is not None else [0j]*3
        self.w, self.nonlinear, self.energy = w, nonlinear, energy
        self._layouts = {}
        self._kept = None                   # with V34_NATIVE: the intervals not decided yet; hist stays empty
        if self.backend=='numba':
            if not dsp_native.numba_there() and dsp_native.load('V34Points') is None:
                raise RuntimeError('native trellis requires Numba')
            # The njit kernel reimplements the production detector (unprecode and its
            # x_hist update, label layout, distances, best-point selection) and never
            # calls these methods. A subclass that overrides any of them would silently
            # be decoded under production semantics instead, so refuse rather than
            # decode under the wrong detector. Attributes a subclass reassigns after
            # __init__ (pts, lab, par) cannot be detected here; such a subclass must
            # pin backend='python' as ChannelOutputDetector does.
            overridden=sorted(n for n,v in vars(TrellisDetector).items()
                if callable(v) and n!='__init__' and getattr(type(self),n,None) is not v)
            if overridden:
                raise ValueError('native trellis cannot honour overridden detector methods: '
                                 +', '.join(overridden)+'; use backend=\'python\'')
            capacity = self._gap_hold_capacity if self.erasure_hold else self.depth + 1
            self._native_previous=np.empty((max(self.depth+1,capacity),16),np.int64)

    @property
    def _native_labels(self):
        """What the Numba kernel reads the points by; the compiled module has its own."""
        return _native_trellis_layouts(len(self.pts))

    def _layout(self, c):
        # Figure 9 repeats every eight coordinate units.
        key = (int(c.real) % 8, int(c.imag) % 8)
        if key not in self._layouts:
            lab = np.array([vd.subset_label(p + c) for p in self.pts])
            cls = [[np.nonzero((lab == s) & (self.par == p))[0] for p in (0,1)] for s in range(8)]
            order, starts, ids = [], [], []
            for s in range(8):
                for p in (0,1):
                    ix = cls[s][p]
                    if len(ix):
                        starts.append(len(order)); order.extend(ix); ids.append((s,p))
            self._layouts[key] = cls, np.array(order), np.array(starts), np.array(ids)
        return self._layouts[key]

    def _distances(self, y, delta):
        x = self.pts+delta
        if self.nonlinear:
            z=.3125*np.abs(x)**2/self.energy
            x=x*(1+z/6+z*z/120)
        return np.abs(x-y)**2

    def _best(self, y, c=0j, wave=None, delta=0j):
        cls, order, starts, ids = self._layout(c)
        distance = np.abs(self.pts-y)**2 if wave is None else self._distances(wave,delta)
        mins = np.minimum.reduceat(distance[order], starts)
        best = np.full((8,2), 1e18)
        best[ids[:,0], ids[:,1]] = mins
        return best

    def _argbest(self, y, s, p, c=0j, wave=None, delta=0j):
        ix = self._layout(c)[0][s][p]
        distance = np.abs(self.pts-y)**2 if wave is None else self._distances(wave,delta)
        return complex(self.pts[ix[int(np.argmin(distance[ix]))]])

    def _unprecode(self, y):
        from v34_receive import inverse_projection
        x = complex(inverse_projection(y, self.energy)) if self.nonlinear else y
        p = vd._round_complex(sum(x*h for x,h in zip(self.x_hist,self.h)), 2**-7)
        c = vd._round_complex(p, 2**self.w)
        # Decision feedback avoids changing c at a quantizer tie solely because
        # of line noise. Histories contain reconstructed x, not noisy samples.
        u = complex(self.pts[int(np.argmin(np.abs(self.pts-(x+p-c))))])
        self.x_hist = [u+c-p] + self.x_hist[:2]
        return x+p-c, c, c-p

    def feed(self, y0: complex, y1: complex, *, erasure: bool = False) -> None:
        if self.erasure_hold:
            self._update_erasure_hold(bool(erasure))
        interval = self.m4
        # Streaming data receivers disable retained survivor snapshots. Keep
        # the diagnostic copies only when a trace/snapshot consumer will read
        # them; the ordinary hot path does not use either copy for decoding.
        keep_metrics = self.record_snapshots or self.trace is not None
        metric_before = self.metric.copy() if keep_metrics else None
        history_before = list(self.x_hist) if self.trace is not None else None
        if erasure and any(self.h):
            raise ValueError('trellis erasure experiment requires a zero precoder')
        if self._compiled():
            return self._run((y0, y1), bool(erasure))
        v0 = 0
        P2 = 2 * self.P
        if self.m4 % P2 == 0:
            v0 = self._inv[(self.m4 // P2 + self.inv_offset) % len(self._inv)]
        self.m4 += 1
        if self.backend=='numba':
            return self._native_feed(y0,y1,interval,v0,metric_before,history_before,erasure)
        wave0,wave1=y0,y1
        y0, c0, delta0 = self._unprecode(y0)
        y1, c1, delta1 = self._unprecode(y1)
        b0 = self._best(y0, c0, wave0, delta0)
        b1 = self._best(y1, c1, wave1, delta1)
        cost = np.zeros((2, 8, 8))
        reachable = np.zeros((2, 8, 8),dtype=bool) if erasure else None
        par0 = np.zeros((2, 8, 8), dtype=int)
        for U in (0, 1):
            a = b0[:, 0][:, None] + b1[:, 0 ^ U][None, :]
            b = b0[:, 1][:, None] + b1[:, 1 ^ U][None, :]
            par0[U] = (b < a)
            cost[U] = np.minimum(a, b)
            # Keep constellation-impossible subset/parity transitions out of
            # an erasure. A neutral observation metric is zero only where at
            # least one symbol-pair parity has actual constellation points.
            if erasure:reachable[U]=(a<1e18)|(b<1e18)
        observation_cost=cost.copy() if erasure else None
        if erasure:
            cost=np.where(reachable,0.0,cost)
            self.erased_intervals+=1
        Us = self.y0 ^ v0 ^ vd.modulo_bit(c0, c1)                                   # U0 for each state
        flat = (self.metric[:, None, None] + cost[Us]).reshape(-1)
        cand_cost = flat[self._cand]                        # (16, 64)
        k = np.argmin(cand_cost, axis=1)
        rows = np.arange(16)
        new = cand_cost[rows, k]
        prev = self._cand_prev[rows, k]
        bs0 = self._cand_s0[rows, k]
        bs1 = self._cand_s1[rows, k]
        bp0 = par0[Us[prev], bs0, bs1]
        normalization = float(new.min())
        new = new - normalization
        self.metric_offset += normalization
        self.metric = new
        h = {"prev": prev, "s0": bs0, "s1": bs1, "p0": bp0, "y0": y0, "y1": y1, "U": Us, "c0": c0, "c1": c1, "wave0":wave0,"wave1":wave1,"delta0":delta0,"delta1":delta1,
             "erasure":bool(erasure), "interval": interval}
        if keep_metrics:
            h['metric_before'] = metric_before
            h['metric_after'] = new.copy()
        self.hist.append(h)
        if self.heard is not None and not erasure:
            self.heard.append((interval, y0, y1))
        if self.trace is not None:
            self.trace.append(dict(h, branch_cost=cost.copy(), observation_branch_cost=observation_cost,
                parity_choice=par0.copy(),
                best0=b0.copy(), best1=b1.copy(), inversion_bit=v0,
                x_hist_before=history_before, metric_normalization=normalization,
                cumulative_metric_offset=self.metric_offset))
        if len(self.hist) > self.depth:
            self._decide()

    def feed_many(self, pairs) -> None:
        """Feed consecutive clean intervals, batching the native detector call.

        Diagnostic consumers and erasure recovery retain the original per-
        interval path. Streaming production has no snapshots or trace and can
        safely defer Python traceback publication until the block is complete.
        """
        pairs=np.asarray(pairs,dtype=np.complex128)
        if pairs.ndim!=2 or pairs.shape[1]!=2:
            raise ValueError('trellis block must have shape (intervals, 2)')
        if not len(pairs):return
        if self._compiled():
            return self._run(pairs.ravel().tolist())
        if (self.backend!='numba' or self.record_snapshots or self.trace is not None
                or self.emit_states or self.emit_metrics or self.erasure_hold
                or len(pairs)>=len(self._native_previous)):
            for row in pairs:self.feed(row[0],row[1])
            return
        from v34_trellis_native import advance_block
        start=self.m4;period=2*self.P
        inversions=np.zeros(len(pairs),dtype=np.int64)
        for j in range(len(pairs)):
            interval=start+j
            if interval%period==0:
                inversions[j]=self._inv[(interval//period+self.inv_offset)%len(self._inv)]
        result=advance_block(self,pairs,inversions,self._native_labels)
        ys,cs,deltas,history,metric,indices,prevs,s0s,s1s,p0s,uss,norms,metrics=result
        self.x_hist=list(history);self.m4=start+len(pairs)
        for j in range(len(pairs)):
            self.metric=metrics[j]
            interval=start+j
            self.metric_offset+=float(norms[j])
            h=dict(prev=prevs[j],s0=s0s[j],s1=s1s[j],p0=p0s[j],y0=ys[j,0],y1=ys[j,1],
                U=uss[j],c0=cs[j,0],c1=cs[j,1],wave0=complex(pairs[j,0]),
                wave1=complex(pairs[j,1]),delta0=deltas[j,0],delta1=deltas[j,1],
                interval=interval,native_indices=indices[j],erasure=False)
            self.hist.append(h)
            if self.heard is not None:self.heard.append((interval,ys[j,0],ys[j,1]))
            self._native_previous[interval%len(self._native_previous)]=prevs[j]
            if len(self.hist)>self.depth:self._decide()
        self.metric=metric

    def feed_symbols(self, symbols: list[complex]) -> None:
        """``feed`` for an even number of consecutive clean symbols."""
        if self._compiled():
            self._run(symbols)
        else:
            self.feed_many(np.array(symbols, dtype=complex).reshape(-1, 2))

    def _compiled(self) -> bool:
        """Whether this detector runs in the compiled module: settled by the first interval, for all of them."""
        if self._kept is None and not self.hist:
            ordinary = (dsp_native.without_numba('V34_NATIVE', 'V34Points') is not None and self.backend == 'numba'
                        and type(self) is TrellisDetector and TrellisDetector.feed.__module__ == __name__
                        and len(self.h) == 3
                        and not (self.nonlinear or self.record_snapshots or self.emit_metrics or self.erasure_hold)
                        and self.trace is None and not os.environ.get('V34_DATA_TRACE'))
            self._kept = b'' if ordinary else None
            if not ordinary and self.backend == 'numba' and not dsp_native.numba_there():
                self.backend = 'python'         # one for diagnosis: the compiled module has no part for it
        return self._kept is not None

    def _run(self, symbols, erasure: bool = False) -> None:
        """``feed`` for these symbols, two at a time."""
        first, half, count = self.m4, 2 * self.P, len(symbols) // 2
        inversions = bytearray(count)
        for m4 in range(first + -first % half, first + count, half):
            inversions[m4 - first] = self._inv[(m4 // half + self.inv_offset) % len(self._inv)]
        points, states, self.metric, self.metric_offset, self.x_hist, self._kept, heard = compiled_points(len(self.pts)).detect(
            symbols, bytes(inversions), erasure, self.metric, self.metric_offset, (self.h, self.x_hist, 2. ** self.w),
            self._kept, self.depth, self.heard is not None and not erasure)
        self.m4 += count
        self._decided(points, states)
        if erasure:
            self.erased_intervals += count
        elif self.heard is not None:
            self.heard.extend(zip(range(first, self.m4), heard[::2], heard[1::2]))

    def _decided(self, points, states) -> None:
        self.decided += zip(points[::2], points[1::2])
        if self.emit_states:
            self.decided_states += states

    def _native_feed(self,wave0,wave1,interval,v0,metric_before,history_before,erasure=False):
        from v34_trellis_native import advance
        ys,cs,delta,history,best,indices,cost,parity,Us,new,prev,s0,s1,p0,normalization=advance(
            self,wave0,wave1,v0,self._native_labels,erasure=erasure)
        if erasure:self.erased_intervals+=1
        self.x_hist=list(history);self.metric=new;self.metric_offset+=normalization
        h=dict(prev=prev,s0=s0,s1=s1,p0=p0,y0=ys[0],y1=ys[1],U=Us,
            c0=cs[0],c1=cs[1],wave0=wave0,wave1=wave1,delta0=delta[0],delta1=delta[1],
             interval=interval,native_indices=indices,
             erasure=bool(erasure))
        if self.record_snapshots or self.trace is not None:
            h['metric_before']=metric_before
            h['metric_after']=new.copy()
        self.hist.append(h)
        if self.heard is not None and not erasure:self.heard.append((interval,ys[0],ys[1]))
        self._native_previous[interval%len(self._native_previous)]=prev
        if self.trace is not None:
            self.trace.append(dict(h,branch_cost=cost.copy(),parity_choice=parity.copy(),
                best0=best[0].copy(),best1=best[1].copy(),inversion_bit=v0,
                x_hist_before=history_before,metric_normalization=normalization,
                cumulative_metric_offset=self.metric_offset))
        if len(self.hist)>self.depth:self._decide()

    def _update_erasure_hold(self, erasure: bool) -> None:
        """Delay traceback commits across an erased span and a clean recovery tail."""
        if erasure:
            if not self._gap_hold_active:
                self._gap_hold_active = True
                self._gap_hold_base_depth = self.depth
                self._gap_erased_intervals = 0
                self._gap_clean_intervals = 0
            self._gap_erased_intervals += 1
            self._gap_clean_intervals = 0
        elif self._gap_hold_active:
            self._gap_clean_intervals += 1

        if not self._gap_hold_active:
            return
        base = self._gap_hold_base_depth
        if self._gap_clean_intervals >= base:
            # The enlarged traceback now contains the complete erased span plus
            # one ordinary depth of post-gap observations. Retain that buffered
            # history and return the configured depth for subsequent episodes.
            self.depth = base
            self._gap_hold_active = False
            self._gap_erased_intervals = 0
            self._gap_clean_intervals = 0
        else:
            # Keep the full post-gap lookahead while clean observations rebuild
            # enough evidence to disambiguate the erased path.
            requested = base + self._gap_erased_intervals + base
            maximum = self._gap_hold_capacity - 1
            if requested > maximum:
                self._gap_hold_limited = True
            self.depth = min(requested, maximum)

    def _chosen_pair(self,h,s0,s1,p0,U0):
        if 'native_indices' in h:
            return (complex(self.pts[h['native_indices'][0,s0,p0]]),
                    complex(self.pts[h['native_indices'][1,s1,p0^U0]]))
        return (self._argbest(h['y0'],s0,p0,h['c0'],h['wave0'],h['delta0']),
                self._argbest(h['y1'],s1,p0^U0,h['c1'],h['wave1'],h['delta1']))

    def _path(self, steps: int, with_states=False):
        """Trace back from the best state; returns decisions for the oldest of the last ``steps`` intervals."""
        st = int(np.argmin(self.metric))
        if self.backend=='numba':
            from v34_trellis_native import traceback
            before,after=traceback(self._native_previous,self.hist[-1]['interval'],steps,st)
            h=self.hist[len(self.hist)-steps]
            last=(h,int(h['s0'][after]),int(h['s1'][after]),int(h['p0'][after]),int(h['U'][before]))
            return last+(int(before),int(after)) if with_states else last
        for t in range(len(self.hist) - 1, len(self.hist) - 1 - steps, -1):
            h = self.hist[t]
            s0, s1, p0, U = h["s0"][st], h["s1"][st], h["p0"][st], None
            pst = h["prev"][st]
            U0 = int(h["U"][pst])
            last = (h, int(s0), int(s1), int(p0), U0)
            states = (int(pst), st)
            st = int(pst)
        return last + states if with_states else last

    def _decide(self) -> None:
        h, s0, s1, p0, U0, before, after = self._path(len(self.hist), with_states=True)
        self.decided.append(self._chosen_pair(h,s0,s1,p0,U0))
        if self.emit_states:
            self.decided_states.append(before)
        if self.emit_metrics:
            ordered = np.partition(self.metric, 1)
            self.decided_metrics.append(dict(
                decision_interval=int(h['interval']), lookahead_interval=int(self.m4 - 1),
                survivor_gap=float(ordered[1] - ordered[0]),
                metric_spread=float(ordered[-1] - ordered[0])))
        if self.record_snapshots:
            self.snapshots.append(self._snapshot(h, s0, s1, p0, U0, before, after))
        self.hist.pop(0)

    def flush(self) -> None:
        if self._kept:
            self._decided(*compiled_points(len(self.pts)).finish(self.metric, self._kept))
            self._kept = b''
        while self.hist:
            n = len(self.hist)
            h, s0, s1, p0, U0, before, after = self._path(n, with_states=True)
            self.decided.append(self._chosen_pair(h,s0,s1,p0,U0))
            if self.emit_states:
                self.decided_states.append(before)
            if self.emit_metrics:
                ordered = np.partition(self.metric, 1)
                self.decided_metrics.append(dict(
                    decision_interval=int(h['interval']), lookahead_interval=int(self.m4 - 1),
                    survivor_gap=float(ordered[1] - ordered[0]),
                    metric_spread=float(ordered[-1] - ordered[0])))
            if self.record_snapshots:
                self.snapshots.append(self._snapshot(h, s0, s1, p0, U0, before, after))
            self.hist.pop(0)

    def _snapshot(self, h, s0, s1, p0, U0, before, after):
        """Per-decided-interval record of what the trellis survived to, for offline reachability checks."""
        return dict(
            s0=int(s0), s1=int(s1), p0=int(p0), U0=int(U0),
            c0=[h["c0"].real, h["c0"].imag], c1=[h["c1"].real, h["c1"].imag],
            y0=[h["y0"].real, h["y0"].imag], y1=[h["y1"].real, h["y1"].imag],
            wave0=[h["wave0"].real, h["wave0"].imag], wave1=[h["wave1"].real, h["wave1"].imag],
            delta0=[h["delta0"].real, h["delta0"].imag], delta1=[h["delta1"].real, h["delta1"].imag],
            interval=h["interval"], state_before=before, state_after=after,
            metric_before=h["metric_before"].tolist(), metric=h["metric_after"].tolist(),
            decision_interval=self.m4-1, decision_metric=self.metric.tolist())
