"""Opt-in connected V.34 exchange on the existing channel/equalizer.

V34_CONNECTED_RATE=1 enables the bounded S/S-bar watcher. No startup fitting,
application reset or DCE reconnect is used. Independent-peer qualification is
still required before enabling this path by default.
"""
import copy
import math
import os
import sys
import time
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

import v34_datarx
import v34_evidence
import v34_negotiation
import v34_receive
import v34_rx
import v34_tx as tx
from v34_rate_change import RateExchange, RateQamBridge
from v34_streaming import update_data_baseband, trim_data_pcm


class KnownSignalEcho:
    """Feeds the far-echo canceller the receiver's decision error (FarEchoCanceller.track_known), as the equalizer's
    ``residual_tap``: during an exchange's four-point signal and in data mode. In data the echo can keep moving after
    an exchange, as the far side's buffer settles (Diamond Mine 2026-12-15: +160 and +240 samples in 10 ms steps
    within 0.5 s, which doubled the error and cost a full retrain).

    The error of symbol k is e = y - d with y = exp(-j phase) sum_j h_j z(p_j); its gradient with respect to the
    receive samples puts conj(e) exp(-j phase) h_j at p_j, mixed back up to the line."""
    BATCH = 128                              # symbols per correlation (about 40 ms)

    def __init__(self, canceller, eq, source):
        self.ec, self.eq, self.source = canceller, eq, source
        self.rows = []
        self.generation = canceller.moves, canceller.trainings, canceller.bypass

    @classmethod
    def attach(cls, engine, eq, source):
        """Start afresh on this equalizer: the evidence kept is in the units of its taps, which B1 rescales."""
        canceller = getattr(engine, '_ec', None)
        if canceller is None or not canceller.enabled:
            eq.residual_tap = None
            return
        canceller._known.clear()
        eq.residual_tap = cls(canceller, eq, source)

    def before(self):
        eq, generation = self.eq, (self.ec.moves, self.ec.trainings, self.ec.bypass)
        if generation != self.generation:        # the estimate was moved, refitted or bypassed
            self.generation = generation
            self.rows = []
            self.ec._known.clear()
        if not self.rows:
            self.h = eq.h.copy()
        self.state = eq.R.lag + (eq.R.LEAD + eq.k + eq.R.delay) * eq.R.spl + eq.dt, eq.phase

    def after(self, error):
        self.rows.append((*self.state, error))
        if len(self.rows) < self.BATCH:
            return 0
        center, phase, error = (np.array(v) for v in zip(*self.rows))
        self.rows = []
        position = (center[:, None] + self.eq._offs).ravel()
        weight = ((error.conj() * np.exp(-1j * phase))[:, None] * self.h).ravel()
        index = np.floor(position).astype(np.int64)
        part = position - index
        first = int(index.min())
        length = int(index.max()) + 2 - first
        total = np.zeros(length, complex)
        for at, w in ((index - first, weight * (1 - part)), (index - first + 1, weight * part)):
            total += np.bincount(at, w.real, length) + 1j * np.bincount(at, w.imag, length)
        total *= np.exp(-2j * math.pi * self.eq.R.fc * (np.arange(length) + first) / tx.FS)
        return self.ec.track_known(total.real, first + self.source)


class DataMeasure:
    """What data mode measured of the line over the rate policy's last few windows (v34_auto_rate).

    An engine without one has not been read in data mode since its latest B1, which then speaks for the line.
    NOT_MEASURED says that B1 no longer does either."""

    def __init__(self, nmse, damaged):
        self.nmse = nmse                         # the worst window; inf: beyond what its decisions can measure
        self.damaged = damaged                   # frames with errors in them

    def expected_b1(self, engine):
        """The NMSE the B1 after an exchange will read. It read 1.2 to 2.1 times worse than the mean of the windows
        before it in 10 of the 11 exchanges recorded on real lines in December 2026. Much of that was our own refit of the
        taps (v34_receive._tap_correction), since mended; what is left differs from call to call, so each exchange of
        a call teaches the next (ConnectedRate._learn_shortfall)."""
        return self.nmse * getattr(engine, '_b1_shortfall', 1.0)


NOT_MEASURED = DataMeasure(math.inf, False)      # what was measured is out of date: nothing to raise a rate on


def receive_ceiling(engine, offered):
    """The fastest we may offer to receive, in units of 2400 bit/s: what this modem was configured for. The probe's and
    the TRN's caps lowered ``offered`` for one training, and ``data_rate`` is our transmit rate once connected."""
    return max(offered, (getattr(engine, '_data_rate_initial', 0) or 0) // 2400)


class ConnectedRate:
    LOOKAHEAD = 160

    def __init__(self, engine, role):
        self.engine, self.role = engine, role
        self.eq = engine._p4rcv.eq
        self.source = engine._p4_x0 if role == 'call' else engine._p3['x0']
        self.exchange = None
        self.stop = self.origin = None
        self.boundary_gain = None
        self.phase = 'idle'
        self.completed = deque(maxlen=8)
        self.mp_spans = deque(maxlen=32)
        self._guard()
        KnownSignalEcho.attach(engine, self.eq, self.source)
        self._warm_transmit_scales()

    def _warm_transmit_scales(self):
        """Once per call, in the background: the precoder-free transmit power for every rate this symbol rate can
        carry, so a later exchange's B1 never simulates on the transmit thread (v34_rate_change.zero_precoder_power)."""
        from v34_rate_change import warm_zero_precoder_powers
        p = getattr(self.engine, 'negotiated', None)
        tx_p = getattr(p, 'tx', None)
        if tx_p is None:
            return
        rates = [r for r in range(2400, 33601, 2400) if v34_negotiation.supported(r, tx_p.baud, tx_p.shaping)]
        warm_zero_precoder_powers(tx_p.baud, tx_p.shaping, tx_p.nonlinear, tx_p.trellis, rates)

    def _guard(self):
        self.eq._filter_future = 40 + math.ceil(self.LOOKAHEAD * self.eq.R.spl)

    def request(self, cap=None, *, resync=False, rates=None):
        if self.exchange is not None:
            raise RuntimeError('rate exchange already active')
        self._start(True, cap, resync=resync, rates=rates)

    def _start(self, initiating, cap=None, *, resync=False, rates=None):
        e = self.engine
        local = copy.deepcopy(e._local_mp)
        self._offer_measured(local, named=cap is not None or rates is not None, asked=rates[1] if rates else 0)
        if sum((cap is not None, resync, rates is not None)) > 1:
            raise ValueError('choose scalar cap, resync, or directional rates')
        if cap is not None:
            requested = v34_negotiation.offer(cap)
            for key in ('max_c2a', 'max_a2c', 'mask'):
                local[key] = min(local[key], requested[key]) if key != 'mask' else requested[key] & local[key]
            if cap > max(e._local_mp['max_c2a'], e._local_mp['max_a2c']) * 2400:
                raise ValueError('requested rate exceeds original offer')
        if rates is not None:
            tx_rate, rx_rate = rates
            local = v34_negotiation.directional_offer(local,self.role,rates)
            p = e.negotiated
            peer = e.mp_ans if self.role == 'call' else e.mp_call
            if (not v34_negotiation.supported(tx_rate, p.tx.baud, peer.get('shaping', 0))
                    or not v34_negotiation.supported(rx_rate, p.rx.baud, local.get('shaping', 0))):
                raise ValueError('directional rate unsupported at current symbol rate')
        if resync:
            if cap is not None:
                raise ValueError('resync cannot also request a new ceiling')
            p = e.negotiated
            call_rate, answer_rate = ((p.tx.rate, p.rx.rate) if self.role == 'call'
                                     else (p.rx.rate, p.tx.rate))
            local['max_c2a'], local['max_a2c'] = call_rate // 2400, answer_rate // 2400
            local['mask'] &= v34_negotiation.offer(max(call_rate, answer_rate))['mask']
        peer = e.mp_ans if self.role == 'call' else e.mp_call
        p = e.negotiated
        self.exchange = RateExchange(local, peer, role=self.role, initiating=initiating,
            tx_baud=p.tx.baud, rx_baud=p.rx.baud, tx_carrier=p.tx.carrier,
            rx_carrier=p.rx.carrier, rtd=(e.rtd_samples or 0) / tx.FS,
            cme=bool((getattr(e, 'info0a' if self.role == 'call' else 'info0c', None) or {}).get('cme')))
        self._before = getattr(e, '_data_measure', None), getattr(e, 'rx_t', 0)
        bridge = RateQamBridge(e._qam, self.exchange, self._fill_data)
        e._src = bridge
        e._queue = []
        self.phase = 'await_s'
        self._peer_mp_logged = False
        e._ev('connected rate exchange started (11.6)')
        e._ev(f'connected rate local MP: {local}')

    def _offer_measured(self, local, named=False, asked=0):
        """An exchange restates what we can receive: the rate in use, or more if the line was measured to carry it.

        Not the offer from before the call. A TRN read 1.5-5x worse than B1 on Astound (2026-11-25), and its cap held
        the whole call (B1 0.00037 at 26400 after an exchange). And one that was not capped still says 33600 when the
        line has since shown that it carries 28800: the far end takes it at its word, whoever asked for the exchange.
        ``named``: the exchange asks for given rates, which the offer has to have room for; it is raised, not cut.
        ``asked``: the receive rate our own request names. Whoever asks has weighed what the line carries (v34_auto_rate)."""
        e = self.engine
        key = 'max_a2c' if self.role == 'call' else 'max_c2a'
        offered = local[key]
        # What we receive at now needs no evidence: an earlier exchange may have raised it past the TRN's cap, and a
        # step down from there has to fit in the offer (v34_negotiation.directional_offer).
        now = (getattr(e.negotiated.rx, 'rate', 0) or 0) // 2400 or offered
        units, source = self._measured_units()
        if asked // 2400 > units:
            units, source = asked // 2400, 'our own request'
        new = max(now, min(receive_ceiling(e, offered), units), offered if named else 0)
        if new != offered:
            e._ev(f'connected rate offer: receive {new * 2400} bit/s from {source}, was {offered * 2400}')
        local[key] = new

    def _measured_units(self):
        """(the receive rate in units of 2400 bit/s that the next B1 can be expected to carry, what says so); 0 when
        nothing does.

        Once data mode has been measured for a while (v34_auto_rate), that replaces the one short B1, and by the worst
        of it, not the best; damaged frames say the line has nothing to spare. And only while a failed B1 can still be
        paid for with a retrain: Level 29 (2026-12-24) asked for an exchange, we raised 31200 to 33600, its B1 failed,
        and after two retrains the next raise ended a call that was running well at 28800."""
        import v34_rate_select
        e = self.engine
        if not getattr(e, '_retrain_left', lambda: True)():
            return 0, 'the rate in use (no retrain left)'
        if getattr(e, '_rate_held', lambda: False)():
            return 0, 'the rate in use (a higher one was given up a short while ago)'
        nmse = (getattr(e, 'rx_qualification', None) or {}).get('held_out_nmse')
        source = f'the latest B1 (NMSE {nmse:.3g})' if nmse is not None else 'the rate in use (no B1)'
        data = getattr(e, '_data_measure', None)
        if data is not None:
            if data.damaged:
                return 0, 'the rate in use (damaged frames)'
            if not math.isfinite(data.nmse):
                return 0, 'the rate in use (the line is to be measured again)'
            nmse = data.expected_b1(e)
            source = f'data mode (NMSE {data.nmse:.3g}, B1 expected at {nmse:.3g})'
        return v34_rate_select.units_supported_by_b1(nmse, e.negotiated.rx.baud), source

    def _learn_shortfall(self):
        """B1 has been read, qualified or not: how much worse than data mode was just before (DataMeasure)?"""
        e = self.engine
        data, began = self._before
        b1 = (getattr(e, 'rx_qualification', None) or {}).get('held_out_nmse')
        if data is None or not b1 or not math.isfinite(b1) or not 0 < data.nmse < math.inf:
            return
        if any(start + length > began for start, length in getattr(e, '_concealed', ())):
            return                               # audio lost on the way says nothing about the next exchange
        e._b1_shortfall = max(1.0, b1 / data.nmse)

    def _fill_data(self, qam, exchange):
        e = self.engine
        e._dtx, e._dsc = exchange.data_tx, exchange.data_sc
        e._dscale = math.sqrt(qam.power / e._dtx.avg_power)
        e._fill_data(qam)

    def limit(self, available):
        return min(available, self.stop) if self.phase == 'drain' else available

    def _boundary(self):
        e, eq = self.engine, self.eq
        origin = getattr(e, '_rx_origin', 0)
        lo = max(origin, e.rx_t - 800)
        result = v34_rx.detect_s_flip(e._rx[lo-origin:], eq.R.fc, eq.R.baud)
        if result is None or result[0] != 'flip':
            return None
        update_data_baseband(e, eq.R, self.source)
        base = eq.R.lag + (eq.R.LEAD + eq.R.delay) * eq.R.spl
        estimate = round((lo + result[1] - self.source - base - eq.dt) / eq.R.spl)
        template = np.r_[tx.s_signal(16), tx.s_signal(16, True)]
        best = None
        for k in range(estimate - 8, estimate + 9):
            indices = np.arange(k - 16, k + 16)
            centers = base + indices * eq.R.spl + eq.dt + (indices - eq.k) * eq.vel
            positions = centers[:, None] + eq._offs
            bb_origin = getattr(eq.R, '_bb_origin', 0)
            if positions.min() - 6 < bb_origin or positions.max() + 46 >= bb_origin + len(eq.R._z):
                continue
            windows = v34_rx.interp(eq.R._z, positions.ravel() - bb_origin).reshape(len(indices), eq.L)
            phase = eq.phase + (indices - eq.k) * eq.freq
            observed = (windows @ eq.h) * np.exp(-1j * phase)
            gain = np.vdot(template, observed) / np.vdot(template, template).real
            error = float(np.sum(abs(observed - gain * template)**2) / max(float(np.sum(abs(observed)**2)), 1e-30))
            if best is None or error < best[0]:
                best = error, k, gain
        if best is None or best[0] > .15 or abs(best[2]) < 1e-9:
            return None
        return best

    def _flush_old(self):
        e, st = self.engine, self.engine._rx_state
        vit = st['vit']
        vit.flush()
        while vit.decided:
            pair = vit.decided.pop(0)
            if vit.emit_states:
                st.setdefault('pend_states', []).append(vit.decided_states.pop(0))
            if vit.emit_metrics:
                st.setdefault('pend_metrics', []).append(vit.decided_metrics.pop(0))
            st['pend'].extend(pair)
            if len(st['pend']) == 8:
                states = st.pop('pend_states', None)
                metrics = st.pop('pend_metrics', None)
                eq = getattr(getattr(e, '_p4rcv', None), 'eq', None)
                trace_token = (v34_datarx.begin_data_state_frame(e, eq, st['drx'], states, metrics)
                               if eq is not None else None)
                bits, _ = (st['drx'].decode_frame(st['pend'], trellis_states=states) if states is not None
                           else st['drx'].decode_frame(st['pend']))
                v34_datarx.end_data_state_frame(e, trace_token, st['drx'])
                raw = v34_datarx.descramble_stream(bits, st['hist'][-23:], 'answer' if self.role == 'call' else 'call')
                st['hist'] = (st['hist'] + bits)[-23:]
                v34_evidence.rx_data_bits(e, st, raw)
                if e.bit_sink is not None:
                    e.bit_sink(raw)
                else:
                    st['bits'].extend(raw)
                st['pend'] = []
        e._async_bytes(st)

    def _enter_mp(self):
        e, old = self.engine, self.eq
        self._flush_old()
        eq = copy.copy(old)
        eq.h = old.h.copy() / self.boundary_gain
        delta = self.origin - old.k
        eq.k = self.origin
        eq.dt += delta * eq.vel
        eq.phase += delta * eq.freq
        eq._grid = None
        eq._g_zlen = -1
        eq._gradient_rows = []
        eq._filter_future = 40
        eq.adapt = True
        self.eq = eq
        KnownSignalEcho.attach(e, eq, self.source)
        e._p4rcv = SimpleNamespace(eq=eq, k_trn=self.origin)
        e._rate_capture_epoch = getattr(e, '_rate_capture_epoch', 0) + 1
        cap = self._capture()
        if cap is not None:
            cap.adopt_core(e)
        e._rate_local_mp = copy.deepcopy(self.exchange.local)
        self.mp_spans.clear()
        e._rx_state = None
        e.rx_qualification = {}
        e._connected_rate_b1 = True
        self.phase = 'mp'

    @staticmethod
    def _capture():
        module = sys.modules.get('v34_diagnostic')
        return module._current() if module is not None else None

    def _failed(self, reason):
        # The wrapper owns bounded retrains and retained link-layer state.
        # Do not turn an 11.6 failure into terminal startup failure.
        self.phase = 'failed'
        if self.exchange is not None:
            with self._shared():
                self.exchange.failed = reason
        self.engine._rate_retrain_reason = reason
        # A cleardown (11.7) ends the call; it is not a reason to retrain. That includes its bounded timeout.
        self.engine._rate_cleardown = bool(self.exchange is not None and self.exchange.cleardown)
        self.engine.failed_reason = None
        return True

    def _shared(self):
        """The transmit lock, for what the sender uses too: the exchange, and where the engine transmits from.

        Not for the receiver's own work. Held over a whole poll it kept the sender waiting for the search for S-bar and
        the symbols that had piled up since: at every exchange packets left 18 to 43 ms late. On Level 29 (2026-12-24)
        the audio reached the far end 50 ms later from then on; it lost our signal in mid exchange and retrained."""
        return getattr(self.engine, '_tx_lock', None) or nullcontext()

    def poll(self):
        """Receive what has arrived. True while the exchange has the receiver."""
        e, eq = self.engine, self.eq
        if self.phase not in ('idle', 'await_s'):
            update_data_baseband(e, eq.R, self.source)
        if self.phase in ('idle', 'await_s'):
            found = self._boundary()
            if found is not None:
                score, sbar, self.boundary_gain = found
                self.stop, self.origin = sbar - 128, sbar + 16
                if self.stop < eq.k:
                    return self._failed('connected-rate S was detected after data consumed its boundary')
                with self._shared():
                    if self.exchange is None:
                        self._start(False)
                    self.exchange.receive_s()
                    self.phase = 'drain'
                e._ev(f'connected rate S-bar at symbol {sbar}, fit {score:.6g}')
        if self.exchange is not None and self.exchange.failed:
            return self._failed(self.exchange.failed)
        if self.phase == 'drain':
            if eq.k < self.stop:
                return False
            self._enter_mp()
            eq = self.eq
        if self.phase == 'mp':
            cap = self._capture()
            with cap.phase('phase4') if cap is not None else nullcontext():
                while eq.k < eq.available():
                    y = eq.step(decide=v34_rx.decide4)
                    rotation = tx.rotation_of(v34_rx.decide4(y))
                    with self._shared():
                        events = self.exchange.feed_rotation(rotation)
                    self.mp_spans.extend(dict(start_bit=event['start'], end_bit=event['end'], fields=event['mp'])
                        for event in events if event['kind'] == 'mp')
                    if not getattr(self, '_peer_mp_logged', True):
                        first = next((event['mp'] for event in events if event['kind'] == 'mp'), None)
                        if first is not None:
                            self._peer_mp_logged = True
                            e._ev(f'connected rate peer MP: {first}')
                    if self.exchange.failed:
                        return self._failed(self.exchange.failed)
                    if self.exchange.peer_e:
                        if self.exchange.scanner.e_end % 2:
                            return self._failed('connected rate E ends between symbols')
                        e._rx_b1 = self.origin + self.exchange.scanner.e_end // 2
                        e.negotiated = self.exchange.negotiated
                        if cap is not None:
                            end = self.exchange.scanner.e_end
                            cap.phase4 = dict(k_trn=self.origin, trn_end=None, b1_symbol=e._rx_b1,
                                constellation=4, mp_spans=list(self.mp_spans),
                                e_span=dict(start_bit=end-20, end_bit=end, b1_symbol=e._rx_b1,
                                            processing_symbol=eq.k), procedure='connected-rate-11.6')
                        eq.residual_tap = None          # B1 is captured undecided, then rescales the taps
                        self.phase = 'b1'
                        break
        if self.phase == 'b1':
            # Staged like the startup data path: one bounded qualification stage per poll, and without the transmit
            # lock. The whole search run at once under it blocked the sender right as our own B1 went out (live Astound
            # 2026-11-25: 128-202 ms holes in our TX stream at every exchange; Astound rejected B1).
            if v34_receive.initialize(e, eq, 'answer' if self.role == 'call' else 'call', eq.R.baud,
                                      capture_budget=v34_receive.configured_b1_capture_budget(),
                                      staged=os.environ.get('V34_B1_QUALIFY_STAGED', '1') != '0'):
                self._learn_shortfall()
                with self._shared():
                    self.exchange.receive_b1(qualified=True)
                KnownSignalEcho.attach(e, eq, self.source)
                self.phase = 'ready'
            elif getattr(e, 'failed_reason', None):
                reason = e.failed_reason
                self._learn_shortfall()
                with self._shared():
                    self.exchange.receive_b1(qualified=False)
                return self._failed(reason)
        if self.phase == 'ready' and self.exchange.tx_ready:
            p = self.exchange.negotiated
            e.data_rate, e.rx_rate = p.tx.rate, p.rx.rate
            e._rate_epoch = getattr(e, '_rate_epoch', 0) + 1
            if self.role == 'call':
                e.mp_ans = copy.deepcopy(self.exchange.peer)
            else:
                e.mp_call = copy.deepcopy(self.exchange.peer)
            e._connected_rate_b1 = False
            self.completed.append(dict(tx_rate=p.tx.rate, rx_rate=p.rx.rate,
                origin='local' if self.exchange.initiating else 'peer',
                completed_monotonic=time.monotonic(),
                b1_symbol=e._rx_b1, local_mp=copy.deepcopy(self.exchange.local),
                peer_mp=copy.deepcopy(self.exchange.peer), qualification=copy.deepcopy(e.rx_qualification)))
            e._ev(f'connected rate exchange complete: tx={p.tx.rate} rx={p.rx.rate} '
                  f'(our B1 transmitter built in {getattr(self.exchange, "b1_build_ms", float("nan")):.1f} ms, '
                  f'{getattr(self.exchange, "b1_power_source", "?")} power)')
            with self._shared():                         # the next request may come from another thread
                self.exchange = None
                self.phase = 'idle'
                self.stop = self.origin = None
            self._guard()
            return False
        if self.phase == 'mp':
            trim_data_pcm(e, eq, self.source, tracking=True)
        return self.phase not in ('idle', 'await_s', 'drain')


def controller(engine, role):
    current = getattr(engine, '_connected_rate', None)
    if current is None and getattr(engine, '_rx_state', None) is not None:
        current = engine._connected_rate = ConnectedRate(engine, role)
    return current


def request(engine, role, cap=None, *, resync=False, rates=None):
    if not getattr(engine, '_connected_rate_enabled', False):
        raise RuntimeError('connected rate changes are opt-in')
    current = controller(engine, role)
    if current is None:
        raise RuntimeError('not in qualified data mode')
    with getattr(engine, '_tx_lock', nullcontext()):
        current.request(cap, resync=resync, rates=rates)
