"""Bounded per-call TRN-only clock/tap fit; opt-in and ordinary-detector handoff."""
from collections import deque
import math
import os
import time
import numpy as np
import dsp_native
import v34_tx as tx
from v34_duplex_model import bootstrap_benefit
from v34_startup_work import SpareTime

MAX_ROWS = 4096
# A fitted clock slope this large (samples per 1000 symbols) is a drift of about 20 ppm or more; undrifted lanes,
# including noise-limited ones, fitted at most 0.007 in the lane studies (lab/V34_CLOCK_ACCEPT_LANE.md).
MIN_SLOPE_PER_1000 = 0.05


def fit_validation_ranges(end):
    """Return (fit_start, fit_stop, hold_start, hold_stop) for a TRN capture.

    The normal layout keeps the established late fit/holdout windows. The
    recorded short Phase-4 TRN does not contain enough rows for that layout.
    For shorter captures, use a middle fit and final holdout of up to 500
    symbols each, with 100-symbol warm-up/end guards and at least a 150-symbol
    separation. The independent PCM-support check in after_feed() remains
    authoritative; this index-space gap alone is not treated as proof of
    independence.
    """
    if end >= 2400:
        return end-1600, end-1100, end-600, end-100
    # With shorter training, retain a 150-symbol separation and 100-symbol
    # warm-up/end guards, reducing both blocks together only when necessary.
    # Below 300 rows per block the four-parameter fit and block validation are
    # too weak to use as an automatic correction.
    count = min(500, (end-350)//2)
    if count >= 300:
        fit_start = max(100, end-(2*count+350))
        return fit_start, fit_start+count, end-100-count, end-100
    raise ValueError('insufficient guarded TRN')


def decide(improvement, bounds, slope_per_symbol):
    """TRN-only acceptance of the fitted clock; returns (accepted, reason).

    Primary rule: at least 10% frozen-continuation validation improvement and positive 1% block-bootstrap bounds.
    Supplementary rule: a clearly non-zero fitted slope with a positive improvement. At moderate drift the
    validation blocks span too little time for the improvement to stand out, but the slope extrapolated to the
    data phase matters (lab/V34_CLOCK_SLOPE_GATE.md). Neither rule reads B1 symbols, errors or payload.
    """
    if improvement >= .1 and all(v[0] > 0 for v in bounds.values()):
        return True, 'validation'
    if improvement > 0 and abs(slope_per_symbol)*1000 >= MIN_SLOPE_PER_1000:
        return True, 'slope'
    return False, None

def windows(source, positions, rotation, shift):
    source, positions = np.asarray(source), np.asarray(positions)
    compiled = os.environ.get('V34_TRN_CLOCK_NATIVE') == '1'
    native = (dsp_native.without_numba if compiled else dsp_native.module)("V34_NATIVE", "v34_windows")
    if native is not None:
        kinds = zip((source, positions, rotation, shift), (complex, float, complex, float))
        return native.v34_windows(*(np.ascontiguousarray(value, dtype=kind) for value, kind in kinds)
                                  ).reshape(positions.shape)
    if compiled:
        from v34_interp_native import windows as native_windows
        return native_windows(source, positions, np.asarray(rotation), np.asarray(shift))
    p = positions+np.asarray(shift)[:, None]
    whole = np.floor(p).astype(int)
    offsets = np.arange(-5, 7)
    ids = whole[:, :, None]+offsets
    if ids.min() < 0 or ids.max() >= source.shape[1]:
        raise ValueError('timing intervention exceeds retained interpolation support')
    distance = offsets-(p-whole)[:, :, None]
    weights = np.sinc(distance)*(.5+.5*np.cos(np.pi*distance/6))
    values = source[np.arange(len(source))[:, None, None], ids]
    return np.sum(values*weights, axis=2)*np.asarray(rotation)[:, None]


def in_one_go(steps):
    """The result of work written in steps."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def fit_clock(source, positions, rotation, live_dt, indices, wanted, prior, fit):
    return in_one_go(fit_clock_steps(source, positions, rotation, live_dt, indices, wanted, prior, fit))


def fit_clock_steps(source, positions, rotation, live_dt, indices, wanted, prior, fit):
    """The fit, a generator that stops between its interpolations."""
    anchor = float(np.mean(indices[fit]))
    time = (indices-anchor)/1000
    beta = float(live_dt[np.flatnonzero(fit)[0]])
    rate = 0.; iterations = []
    # The normal equations use only fit rows. Validation rows are evaluated
    # once afterward with the finished model, not during these iterations.
    source, positions, rotation, live_dt, wanted, time = (
        value[fit] for value in (source, positions, rotation, live_dt, wanted, time))
    for _ in range(5):
        shift = beta+rate*time-live_dt
        value = windows(source, positions, rotation, shift)@prior
        yield
        after = windows(source, positions, rotation, shift+.05)
        yield
        derivative = ((after-windows(source, positions, rotation, shift-.05))@prior/.1)
        yield
        basis = np.column_stack((wanted, 1j*wanted, derivative, derivative*time))
        matrix = np.vstack((basis.real, basis.imag))
        if np.linalg.matrix_rank(matrix) != 4:
            raise ValueError('timing/gain fit is rank deficient')
        coefficients = np.linalg.lstsq(matrix, np.r_[value.real, value.imag], rcond=None)[0]
        beta -= float(np.clip(coefficients[2], -.2, .2))
        rate -= float(np.clip(coefficients[3], -.5, .5))
        iterations.append(dict(offset=beta, samples_per_1000_symbols=rate,
                               proposed_step=coefficients[2:].tolist()))
    return dict(anchor_trn_symbol=anchor, offset_samples=beta,
                samples_per_symbol_correction=rate/1000, iterations=iterations,
                fit_uses_b1=False, finite_difference_samples=.05)


def clock_shift(model, indices, live_dt):
    return (model['offset_samples']+model['samples_per_symbol_correction']
            *(np.asarray(indices)-model['anchor_trn_symbol'])-live_dt)


def ridge_taps(matrix, wanted):
    gram = matrix.conj().T@matrix
    ridge = .001*np.trace(gram).real/len(gram)
    return np.linalg.solve(gram+ridge*np.eye(len(gram)), matrix.conj().T@wanted)



def _nominal_carrier(baud, fc):
    """The V.34 carrier (Table 2) a receive carrier ``fc`` was offset from: the nearest for this symbol rate. Measured
    offsets are a few Hz; the carriers of one symbol rate lie 70 Hz or more apart."""
    try:
        options = tx.CARRIERS[round(float(baud))]
    except (KeyError, TypeError, AttributeError):
        return fc
    return float(min(options, key=lambda c: abs(c - fc)))


class TrnClock:
    def __init__(self):
        self.rows = deque(maxlen=MAX_ROWS)
        self.model = None
        self.taps = None
        self.applied = False
        self.peak_rows = 0
        self._work = None                # the fit while it is going on (after_feed)

    def before_symbol(self, receiver):
        """Keep what the fit needs of the next symbol. Returns its window, if it was worked out: `SymbolEq.step` takes it."""
        if self.model is not None or receiver.trn_end is not None:
            return
        eq = receiver.eq
        eq._clock_capture = True
        window = eq.window(eq.k)
        half = eq.R.spl/2
        center = eq.R.lag+(eq.R.LEAD+eq.k+eq.R.delay)*eq.R.spl+eq.dt
        positions = center+(np.arange(eq.L)-eq.span)*half
        origin, source = getattr(eq.R, '_bb_origin', 0), eq.R._z
        direct = abs(eq.dt-(eq._g_dt+eq._g_shift*half)) > 1e-12 or eq.R.spl != eq._g_spl
        if not direct:
            if not hasattr(eq, '_clock_grid_source'):
                return window
            origin, source, grid_positions = eq._clock_grid_source
            first = 2*(eq.k-eq._g_k0)+eq._g_shift+eq.MARGIN
            positions = grid_positions[first:first+eq.L]
        lo = math.floor(positions[0])-8
        width = math.ceil((eq.L-1)*half)+19
        first = lo-origin
        if first < 0 or first+width > len(source):
            self.model = dict(accepted=False, reason='incomplete interpolation support')
            self.rows.clear()
            eq._clock_capture = False
            return
        rotation = np.exp(-1j*eq.phase)
        self.rows.append(dict(index=eq.k-receiver.k_trn, source=source[first:first+width].copy(),
                              positions=positions-lo, origin=lo, rotation=rotation, dt=eq.dt,
                              taps=eq.h.copy(), window=window*rotation))
        self.peak_rows = max(self.peak_rows, len(self.rows))
        return window

    def training_symbols(self, receiver, run, count):
        """``before_symbol`` for the first ``count`` symbols of a run read by the compiled loop (v34_native.training)."""
        if self.model is not None or receiver.trn_end is not None:
            return
        eq = receiver.eq
        eq._clock_capture = True
        half = eq.R.spl/2
        dts = np.array([state[2] for state in run.states[:count]])
        positions = (eq.R.lag+(eq.R.LEAD+run.first+np.arange(count)+eq.R.delay)*eq.R.spl+dts)[:, None] \
            + (np.arange(eq.L)-eq.span)*half
        lows = np.floor(positions[:, 0]).astype(int)-8
        start, width = lows-getattr(eq.R, '_bb_origin', 0), math.ceil((eq.L-1)*half)+19
        if start.min() < 0 or start.max()+width > len(eq.R._z):
            self.model = dict(accepted=False, reason='incomplete interpolation support')
            self.rows.clear()
            eq._clock_capture = False
            return
        positions -= lows[:, None]
        base = int(start.min())
        source = eq.R._z[base:int(start.max())+width].copy()
        index = run.first-receiver.k_trn
        self.rows.extend(
            dict(index=index+n, source=source[at:at+width], positions=positions[n], origin=low, rotation=turn, dt=dt,
                 taps=run.taps[n], window=run.turned[n])
            for n, (at, low, turn, dt) in enumerate(zip((start-base).tolist(), lows.tolist(), run.turns, dts.tolist())))
        self.peak_rows = max(self.peak_rows, len(self.rows))

    def after_feed(self, receiver, packet_seconds=None, service_seconds=0.):
        """After each packet: once TRN has ended, fit what it said of the far end's clock.

        In one go the fit held our own audio back by 40-95 ms, just before the first data block. ``packet_seconds`` is
        the length of the packet and ``service_seconds`` what the receiver took for it: the fit uses what they are
        measured to leave, at least one step a packet. ``apply`` needs the result and does what is left. Without
        ``packet_seconds``: all of it now."""
        if self.model is not None or receiver.trn_end is None:
            return
        if self._work is None:
            rows, self.rows = list(self.rows), deque(maxlen=MAX_ROWS)
            self._work = SpareTime(self._fit_steps(receiver, rows, self.carrier_derived_velocity(receiver.eq)))
            receiver.eq._clock_capture = False
            receiver.eq.__dict__.pop('_clock_grid_source', None)
        if packet_seconds is None:
            self._work.finish()
        else:
            self._work.after(packet_seconds, service_seconds)

    def finish(self):
        """Do what is left of the fit: its result is needed now."""
        if self.model is None and self._work is not None:
            self._work.finish()

    def _fit_steps(self, receiver, captured, expected):
        started = time.monotonic()
        end = receiver.trn_end
        try:
            decided = None
            try:
                fit_start, fit_stop, hold_start, hold_stop = fit_validation_ranges(end)
            except ValueError as error:
                try:
                    decided, last = self._decided(receiver, captured, end)
                    fit_start, fit_stop, hold_start, hold_stop = fit_validation_ranges(last)
                except ValueError as other:
                    raise ValueError(f'{error} (end={end}, captured={len(captured)} rows); {other}') from error
            rows = [r for r in captured if fit_start <= r['index'] < hold_stop]
            ids = np.array([r['index'] for r in rows])
            fit = (ids >= fit_start) & (ids < fit_stop)
            hold = (ids >= hold_start) & (ids < hold_stop)
            if (not np.array_equal(ids[fit], np.arange(fit_start, fit_stop))
                    or not np.array_equal(ids[hold], np.arange(hold_start, hold_stop))):
                raise ValueError('missing guarded TRN symbols')
            rotation, dt = (np.array([r[k] for r in rows]) for k in ('rotation', 'dt'))
            tables = []
            for k in ('source', 'positions', 'window'):
                yield
                tables.append(np.concatenate([r[k] for r in rows]).reshape(len(rows), -1))
            source, positions, original = tables
            # Retained rows have absolute positions reconstructed from the actual
            # cached interpolation operator, plus complete 81-tap FIR support.
            centers = np.array([r['origin'] for r in rows])
            gap = float((centers[hold]-40).min()-(centers[fit]+source.shape[1]-1+40).max())
            if gap <= 0:
                raise ValueError('TRN PCM support overlaps')
            yield
            desired = receiver.known_trn(end)[ids] if decided is None else decided[ids]
            self._dump_inputs(receiver, end, ids, fit, hold, source, positions, rotation, dt, original, desired, rows[0]['taps'])
            yield
            zero = windows(source, positions, rotation, np.zeros(len(ids)))
            yield
            apart, power = (float(np.max(z.real**2+z.imag**2)) for z in (zero-original, original))
            if apart > 1e-20*max(1., power):
                raise ValueError('zero-shift interpolation parity failed')
            yield
            result = yield from fit_clock_steps(source, positions, rotation, dt, ids, desired, rows[0]['taps'], fit)
            corrected = windows(source, positions, rotation, clock_shift(result, ids, dt))
            yield
            baseline_h = ridge_taps(zero[fit], desired[fit])
            candidate_h = ridge_taps(corrected[fit], desired[fit])
            baseline = abs(zero[hold]@baseline_h-desired[hold])**2
            candidate = abs(corrected[hold]@candidate_h-desired[hold])**2
            improvement = 1-float(candidate.mean())/max(float(baseline.mean()), 1e-30)
            yield
            bounds = bootstrap_benefit(baseline-candidate)
            yield
            accepted, accepted_by = decide(improvement, bounds, result['samples_per_symbol_correction'])
            # It also has to read the training, and not only better than no fit does. Sound lost within TRN gave fits that
            # were 1 % better than one as useless, taken for a slope, and B1 was lost. Two signs of it: 3 dB
            # worse than the running equalizer read the same block (67 fits of real calls: at most 1.3 times), or half
            # of the training's power unexplained, where the running one had lost its place as well.
            taps = np.concatenate([r['taps'] for r, held in zip(rows, hold) if held]).reshape(int(hold.sum()), -1)
            running = float(np.mean(abs(np.einsum('ij,ij->i', original[hold], taps)-desired[hold])**2))
            power = float(np.mean(abs(desired[hold])**2))
            unread = bool(candidate.mean() > min(2*running, power/2))
            if unread:                                  # nor is its offset any good: no fallback in apply()
                accepted, accepted_by = False, None
            result.update(accepted=accepted, accepted_by=accepted_by, unread=unread, uses_mp=decided is not None,
                          native_windows=os.environ.get('V34_TRN_CLOCK_NATIVE') == '1',
                          validation_improvement=improvement, running_mse=running, validation_power=power, benefit_block_bootstrap_1_99=bounds,
                          fit_symbols=[fit_start,fit_stop], validation_symbols=[hold_start,hold_stop],
                          pcm_support_gap_samples=gap, uses_b1_symbols=False, uses_b1_errors=False)
            # The carrier loop's frequency implies a clock velocity too (carrier_derived_velocity). Score it on the same
            # held-out block with its own taps, so the gate in apply() can choose by measurement rather than by trust.
            self.carrier_taps = None
            try:
                alt = dict(result, samples_per_symbol_correction=expected)
                alt_windows = windows(source, positions, rotation, clock_shift(alt, ids, dt))
                alt_h = ridge_taps(alt_windows[fit], desired[fit])
                alt_err = abs(alt_windows[hold]@alt_h-desired[hold])**2
                result.update(carrier_velocity_at_fit=expected, validation_mse=float(candidate.mean()),
                              carrier_validation_mse=float(alt_err.mean()))
                self.carrier_taps = alt_h
            except (ValueError, np.linalg.LinAlgError):
                pass                                   # no comparison: apply() keeps its plain gate
            self.model, self.taps = result, candidate_h
        except (ValueError, np.linalg.LinAlgError) as error:
            self.model = dict(accepted=False, reason=str(error))
        finally:
            if self.model is not None:                 # None: given up half way, with the call
                self.model['fit_seconds'] = time.monotonic()-started

    @staticmethod
    def _decided(receiver, captured, end):
        """(symbols by index, their number): TRN and the MP after it, for a TRN too short to fit.

        A far end that is content sooner sends less: as few as 768 symbols, and with its clock 100 ppm
        off data was lost a second after every start. MP and MP' have the same points, and the running
        equalizer reads them beyond doubt or the line would not be offered a rate: its decisions are what was sent.
        Refused where the noise comes near the middle between two points (3 standard deviations)."""
        points = np.array([complex(*q)*r for q in (tx.C16 if receiver.c16 else [(tx.P0.real, tx.P0.imag)])
                           for r in tx.ROT_CW.values()])
        rows = [r for r in captured if r['index'] >= end]
        if not rows:
            raise ValueError('nothing captured after it')
        last = rows[-1]['index']+1
        heard = np.array([r['window']@r['taps'] for r in rows])
        nearest = points[np.argmin(abs(heard[:, None]-points), axis=1)]
        if 9*np.mean(abs(heard-nearest)**2) > 1:                            # neighbours are 2 apart
            raise ValueError('MP too noisy to stand in for it')
        symbols = np.full(last, np.nan+0j)
        symbols[:end] = receiver.known_trn(end)
        symbols[[r['index'] for r in rows]] = nearest
        return symbols, last

    @staticmethod
    def _dump_inputs(receiver, end, ids, fit, hold, source, positions, rotation, dt, window, desired, taps0):
        """Opt-in (V34_CLOCK_FIT_DUMP=<path prefix>): save the fit inputs so a call's fit can be redone offline with
        fit_clock(source, positions, rotation, dt, ids, desired, taps0, fit) and other gates, whether or not the call connected."""
        prefix = os.environ.get('V34_CLOCK_FIT_DUMP')
        if not prefix:
            return
        try:
            np.savez_compressed(prefix+'.trnfit.npz', source=source, positions=positions, rotation=rotation, dt=dt, window=window,
                                ids=ids, fit=fit, hold=hold, desired=desired, taps0=taps0, trn_end=end,
                                role=str(receiver.role), c16=bool(receiver.c16))
        except Exception:
            pass     # diagnostics must never affect the call

    GATE_RELATIVE = float(os.environ.get("V34_CLOCK_FIT_GATE_REL", "0.15"))   # fitted velocity may differ from the carrier-derived value by this fraction ... (env: test-only tolerance)
    GATE_ABSOLUTE = 5e-5       # ... or by this many samples per symbol, whichever is larger

    @staticmethod
    def carrier_derived_velocity(eq):
        """Timing velocity (samples/symbol) implied by the carrier loop's frequency offset.

        A sampling-clock error moves the carrier and the symbol rate by the same fraction, so the carrier's offset fixes
        the timing drift: v = -offset_hz / fc * samples-per-symbol. The offset is the carrier loop's frequency (radians
        per symbol) plus however far the receiver already moved its demodulation carrier off the nominal V.34 carrier
        (the offset measured on the probe, or phase 3's carrier fit): on dialup.world the probe took up -0.23 Hz of the
        130 ppm clock's 0.25 Hz, the loop then read only -1e-5 and the carrier-derived velocity lost the drift."""
        fc = float(eq.R.fc)
        nominal = _nominal_carrier(eq.R.baud, fc)
        offset_hz = eq.freq*(eq.R.baud/(2*math.pi)) + (fc - nominal)
        return -offset_hz/nominal*eq.R.spl

    FALLBACK_MIN_VELOCITY = 1e-4   # carrier-derived |velocity| below this (about 30 ppm) means no correction is needed

    def _gate_fallback(self, eq):
        """Opt-in (V34_CLOCK_FIT_GATE=1): a fit that validation rejected is still applied, with the carrier-derived velocity,
        when the carrier loop shows a real clock offset and the fit's own velocity agrees with it (lab/V34_DIALUP_CLOCK_FIT_SWEEP.md:
        dialup.world gs3 was rejected at -48% yet decoded cleanly once applied, and failed B1 with 25 errors without it).
        Every rejected fit on Queens and TuxedoCat has a carrier-derived velocity below 3e-6, so those calls are untouched.
        Not for a fit that did not read the training at all: the offset it would be applied with means nothing."""
        m = self.model
        if os.environ.get('V34_CLOCK_FIT_GATE') != '1' or not m or m.get('accepted') or m.get('unread'):
            return None
        if 'offset_samples' not in m or 'samples_per_symbol_correction' not in m or 'anchor_trn_symbol' not in m:
            return None
        expected = self.carrier_derived_velocity(eq)
        fitted = m['samples_per_symbol_correction']
        if abs(expected) < self.FALLBACK_MIN_VELOCITY:
            return None
        if abs(fitted-expected) > max(self.GATE_RELATIVE*abs(expected), self.GATE_ABSOLUTE):
            return None
        return expected

    def apply(self, eq, k_trn):
        self.finish()
        if self.applied or not self.model:
            return
        if not self.model.get('accepted'):
            velocity = self._gate_fallback(eq)
            if velocity is None:
                return
            eq.dt = self.model['offset_samples']+velocity*(eq.k-k_trn-self.model['anchor_trn_symbol'])
            eq.vel = velocity                       # the rejected fit's taps are not used
            eq._grid = None
            self.applied = True
            self.model.update(gate='fallback', gate_carrier_velocity=velocity, applied_at_symbol=eq.k,
                              applied_timing_offset=eq.dt, applied_velocity=eq.vel)
            return
        velocity = self.model['samples_per_symbol_correction']
        taps = self.taps
        if os.environ.get('V34_CLOCK_FIT_GATE') == '1':
            # Plausibility gate (lab/V34_DIALUP_CLOCK_FIT_SWEEP.md): on dialup.world try1 the accepted fit came out 27%
            # below the carrier-derived value and the data phase never locked, while 15 other fits agreed within 10%.
            # But the carrier loop's frequency is not the whole carrier offset -- the equalizer taps absorb part of the
            # rotation, and a trunk frequency offset moves the carrier without the clock -- so the carrier-derived
            # velocity reads low on short TRNs: linesim with the far clock 100 ppm off fitted 2.2e-4 (right) and the
            # gate replaced it by 9e-5, after which data mode never locked. When both were scored on the held-out TRN
            # (after_feed), the one that validates better is applied, with its own taps.
            m = self.model
            expected = m.get('carrier_velocity_at_fit', self.carrier_derived_velocity(eq))
            if abs(velocity-expected) > max(self.GATE_RELATIVE*abs(expected), self.GATE_ABSOLUTE):
                measured = 'carrier_validation_mse' in m and 'validation_mse' in m
                if not measured or m['carrier_validation_mse'] < m['validation_mse']:
                    m.update(gate='replaced', gate_fitted_velocity=velocity, gate_carrier_velocity=expected)
                    velocity = expected
                    if measured and getattr(self, 'carrier_taps', None) is not None:
                        taps = self.carrier_taps
                else:
                    m.update(gate='kept', gate_fitted_velocity=velocity, gate_carrier_velocity=expected)
            else:
                m.update(gate='passed', gate_carrier_velocity=expected)
        override = os.environ.get('V34_CLOCK_VELOCITY_OVERRIDE')
        if override:
            # Test-only intervention (lab/V34_NEG_DRIFT_MINUS250_2026_10_12.md): apply this slope instead of the fitted one.
            velocity = float(override)
            self.model.update(velocity_override=velocity)
        eq.dt = self.model['offset_samples']+velocity*(
            eq.k-k_trn-self.model['anchor_trn_symbol'])
        eq.vel = velocity
        eq.h = taps.copy()
        eq._grid = None
        self.applied = True
        self.model.update(applied_at_symbol=eq.k, applied_timing_offset=eq.dt, applied_velocity=eq.vel)

    def report(self):
        return dict(model=self.model, applied=self.applied, retained_rows=len(self.rows),
                    peak_rows=self.peak_rows, maximum_rows=MAX_ROWS)
