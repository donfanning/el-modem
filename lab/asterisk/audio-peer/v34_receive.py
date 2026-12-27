"""Shared V.34 16-state receive calibration and B1 qualification.

Waveform symbols x' and mapper points u are separate domains. Calibration uses
only the first half of B1; held-out decisions never receive expected symbols.
"""
from dataclasses import asdict, dataclass, replace
import math
import os
import time
import numpy as np
import v34_data as vd
import v34_datarx as vr
import v34_b1_reference
import v34_viterbi as vv
from v34_quality import DataQuality, observe as observe_quality


DUAL_CONVENTION='dual-convention'
CONTINUED_STATE=(0,1,0,0)


@dataclass(frozen=True)
class SearchPolicy:
    """Independent offline hypotheses; the default is the normative B1 check."""
    label: str = 'standard'
    rate_search: bool = False
    initial_states: tuple = ((0, 0, 0, 0),)
    boundary_offsets: tuple = (0,)

    def __post_init__(self):
        if not self.initial_states or any(len(s)!=4 or any(b not in (0,1) for b in s)
                                          for s in self.initial_states):
            raise ValueError('initial states must be four binary delay elements')
        max_offset = 128 if self.label.endswith('-diagnostic') else 0
        if not self.boundary_offsets or any(not isinstance(k,int) or abs(k)>max_offset for k in self.boundary_offsets):
            raise ValueError(f'boundary offsets exceed the {max_offset}-symbol policy limit')
        if self.label=='standard' and (self.rate_search or self.initial_states!=((0,0,0,0),) or self.boundary_offsets!=(0,)):
            raise ValueError('standard policy fixes negotiated rate, zero resets and E boundary')

    @classmethod
    def dual_convention(cls):
        """Live B1 policy: accept either differential-encoder start convention.

        10.1.3.1 zeroes the differential encoder before B1 (convention 'reset'). Some
        transmitters (observed in the Rockwell/Conexant-hardware family, see
        lab/V34_B1_INITIAL_ROTATION.md) instead continue it from the last E symbol, so Z0 is
        odd about half the time. With the trellis state zero, an odd Z0 equals initial state
        [0,1,0,0] up to a quarter turn that the complex B1 gain absorbs, so the second state is
        the 'continued' convention. Only these two states are searched, the rate and boundary stay
        normative, and the choice is ranked on first-half calibration alone (ties go to zero),
        never on B1 bit errors or held-out data.
        """
        return cls(DUAL_CONVENTION, False, ((0,0,0,0),(0,1,0,0)), (0,))

    @classmethod
    def diagnostic(cls, axis='combined', boundary_radius=8):
        if axis not in ('rate','reset','boundary','combined'):
            raise ValueError('unknown diagnostic axis')
        if not isinstance(boundary_radius, int) or not 0 <= boundary_radius <= 128:
            raise ValueError('diagnostic boundary radius must be an integer in 0..128')
        states=tuple(tuple((s>>k)&1 for k in range(4)) for s in range(16))
        return cls(axis+'-diagnostic', axis in ('rate','combined'),
                   states if axis in ('reset','combined') else ((0,0,0,0),),
                   tuple(range(-boundary_radius,boundary_radius+1)
                         ) if axis in ('boundary','combined') else (0,))


def projection(x, energy):
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError('nonlinear energy must be finite and positive')
    z = .3125 * np.abs(x)**2 / energy
    return x * (1 + z/6 + z*z/120)


def inverse_projection(y, energy):
    """Invert the strictly increasing radial polynomial, preserving phase."""
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError('nonlinear energy must be finite and positive')
    if np.ndim(y) == 0:
        r = abs(y)
        if not r:
            return 0j
        a = .3125/(6*energy); b = .3125**2/(120*energy**2)
        x = min(r,(r/a)**(1/3),(r/b)**.2)
        for _ in range(10):
            x -= (x + a*x**3 + b*x**5-r)/(1+3*a*x*x+5*b*x**4)
        return y*(x/r)
    r = np.abs(y)
    a = .3125/(6*energy); b = .3125**2/(120*energy**2)
    x = np.minimum(r,np.minimum((r/a)**(1/3),(r/b)**.2))
    for _ in range(10):
        x -= (x+a*x**3+b*x**5-r)/(1+3*a*x*x+5*b*x**4)
    return y*np.divide(x,r,out=np.ones_like(r),where=r!=0)


def calibrate(observed, linear, nonlinear, *, fit_indices=None):
    """Fit positive nonlinear energy and complex gain on the training half only."""
    n = len(linear)//2
    indices = np.arange(n) if fit_indices is None else np.asarray(fit_indices)
    if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= len(linear))
            or len(np.unique(indices)) != len(indices)):
        raise ValueError('calibration indices must be distinct symbols inside B1')
    x,y = np.asarray(linear)[indices],np.asarray(observed)[indices]
    def fit(log_energy):
        e = math.exp(log_energy)
        ref = projection(x,e) if nonlinear else x
        g = np.vdot(ref,y)/np.vdot(ref,ref)
        return float(np.mean(np.abs(y-g*ref)**2)), complex(g), e
    if not nonlinear:
        _,g,e = fit(0)
    else:
        # Wide physical search relative to the measured known-sequence energy.
        # Refuse boundary solutions rather than quietly assuming our TX estimate.
        center = math.log(float(np.mean(np.abs(x)**2)))
        lo,hi = center-12,center+12
        ratio = (math.sqrt(5)-1)/2
        a,b = hi-ratio*(hi-lo),lo+ratio*(hi-lo)
        fa,fb = fit(a)[0],fit(b)[0]
        for _ in range(90):
            if fa < fb:
                hi,b,fb = b,a,fa; a=hi-ratio*(hi-lo); fa=fit(a)[0]
            else:
                lo,a,fa = a,b,fb; b=lo+ratio*(hi-lo); fb=fit(b)[0]
        _,g,e = fit((lo+hi)/2)
        if abs(math.log(e)-center)>11.9:
            raise ValueError('B1 nonlinear normalization is not identifiable')
    if abs(g)<1e-12 or not np.isfinite(g):
        raise ValueError('invalid B1 gain')
    ref = projection(np.asarray(linear),e) if nonlinear else np.asarray(linear)
    nmse = float(np.mean(np.abs(observed[n:]/g-ref[n:])**2)/np.mean(np.abs(ref[n:])**2))
    return g,e,nmse,ref


def _align_b1(eq, windows, centers, phase, freq, prior, receiver):
    """Fit one static sample offset, preserving the TRN filter and clock rate.

    One number, so half a B1 gives it well at any equalizer length. It was once fitted only where the taps could not
    be: 48 taps then had to make up for the timing themselves (Level 29 2026-12-24: 26 bit errors, none this way).

    Project out complex gain before fitting delay. Use the same interpolator
    as SymbolEq, including the absolute origin of its trimmed baseband. Never
    search a different symbol or use qualification bits to select timing.
    """
    n = len(receiver.linear) // 2
    offsets = (np.arange(len(prior)) - eq.span) * eq.R.spl / 2
    positions = np.asarray(centers)[:, None] - getattr(eq.R, '_bb_origin', 0) + offsets
    # A trimmed capture cannot support this fit. Avoid extrapolating either edge.
    if positions.min() < 6 or positions.max() >= len(eq.R._z) - 7:
        return windows, 0.
    rotation = np.exp(-1j * (phase + freq * np.arange(len(windows))))[:, None]

    def sample(delta, rows):
        z = eq._interpolate((positions[rows] + delta).ravel())
        return z.reshape(-1, len(prior)) * rotation[rows]

    y = windows[:n] @ prior
    x = receiver.linear[:n]
    if receiver.profile.nonlinear:
        try:
            _, _, _, x = calibrate(y, x, True, fit_indices=np.arange(n))
        except ValueError:
            return windows, 0.
    power = np.vdot(x, x).real

    def residual(values):
        return values - x * (np.vdot(x, values) / power)

    # Same central difference as data-mode gradient timing. The linear
    # estimate is local. Reject large steps rather than clipping to a limit.
    fit = slice(0, n)
    slope = residual((sample(.05, fit) - sample(-.05, fit)) @ prior / .1)
    energy = np.vdot(slope, slope).real
    error = residual(y)
    if not energy > 0:
        return windows, 0.
    delta = float(-np.vdot(slope, error).real / energy)
    if not 0 < abs(delta) <= .25:
        return windows, 0.
    # A single extra real parameter must pay for itself (BIC) and improve
    # both quarters of the fit. No held-out rows enter either comparison.
    aligned = sample(delta, fit)
    new = aligned @ prior

    def loss(values):
        return abs(residual(values))**2 / max(np.vdot(values, values).real, 1e-30)

    old_loss, new_loss = loss(y), loss(new)
    if not (new_loss.sum() * (2*n)**(1/(2*n)) < old_loss.sum()
            and all(new_loss[s].sum() < old_loss[s].sum()
                    for s in (slice(None, n//2), slice(n//2, None)))):
        return windows, 0.
    return np.vstack((aligned, sample(delta, slice(n, None)))), delta


def _tap_correction(A, prior, blocks=4):
    """How far to move ``prior`` towards the taps that fit the rows of ``A``: a function of the wanted outputs that
    returns (error, taps), the error being that of each block of rows predicted from the others.

    The strength of the ridge that holds the taps to ``prior`` is the one that predicts best; keeping ``prior`` as it
    is competes too. A fixed weak ridge moved 48 taps on 60 rows whatever the line said. That is right when the
    prior is off (Level 29 2026-12-24, at the connect: 0.0058 -> 0.0005) and fits noise when it is good (the same
    call after an exchange: the fitted half read 0.00015 and the other 0.00105, with 137 bit errors where the prior
    had none).

    Blocks, not single rows: a row and the next share all but two of their samples, and with them the noise, so a
    single row is predicted from its neighbours better than any other symbol will be."""
    ridges=max(float(np.linalg.norm(A,2))**2,1e-300)*10.**np.arange(-6,1.5,.5)
    base=A@prior
    parts=[]
    for held in np.array_split(np.arange(len(A)),min(blocks,len(A))):
        rest=np.setdiff1d(np.arange(len(A)),held)
        U,s,Vh=np.linalg.svd(A[rest],full_matrices=False)
        parts.append((held,rest,U.conj().T,A[held]@Vh.conj().T,s[:,None]/(s[:,None]**2+ridges)))   # [.., ridge]
    U,s,Vh=np.linalg.svd(A,full_matrices=False)
    def fit(target):
        missing=target-base
        errors=np.zeros(len(ridges))
        for held,rest,Uh,seen,weight in parts:
            errors+=np.sum(abs(missing[held,None]-seen@(weight*(Uh@missing[rest])[:,None]))**2,axis=0)
        errors/=len(A)
        stay=float(np.mean(abs(missing)**2))
        best=int(np.argmin(errors))
        if not errors[best]<stay:
            return stay,prior.copy()
        return float(errors[best]),prior+Vh.conj().T@(s/(s*s+ridges[best])*(U.conj().T@missing))
    return fit


def refine_taps(receiver, windows, observed, prior, *, fit_symbols=None):
    """Refine equalizer taps against known B1 waveform observations. Returns (calibration NMSE, taps).

    Offline state comparisons must call this for every hypothesis, rather than
    reusing outputs that were fitted against a different B1 reference. The
    default remains the established half-B1 fit; V.90 may request a shorter
    explicitly qualified training prefix.
    """
    first=(len(receiver.linear)//2 if fit_symbols is None else int(fit_symbols))
    if not 1 <= first <= len(receiver.linear):
        raise ValueError('tap-refinement fit_symbols must be inside B1')
    A=np.asarray(windows)[:first]
    prior=np.asarray(prior)
    # Half a B1 is 60-64 symbols. With fewer rows than taps (an equalizer widened for a dispersive line: span 62 is
    # 124 taps) the least-squares refit is underdetermined and only a ridge holds it: it reproduced the fitted
    # half and was wrong everywhere else (V.56bis 7a: phase-4 TRN NMSE 0.010, B1 held-out 0.18 with 153 errors). There
    # the phase-4 taps, trained on ~1500 TRN symbols, keep their shape and only one complex gain is refitted.
    gain_only=A.shape[0]<=A.shape[1]
    if gain_only:
        Ap=A@prior
    else:
        correct=_tap_correction(A,prior)
    def fit(log_energy):
        energy=math.exp(log_energy)
        ref=projection(receiver.linear,energy) if receiver.profile.nonlinear else receiver.linear
        g=np.vdot(ref[:first],observed[:first])/np.vdot(ref[:first],ref[:first])
        target=g*ref[:first]
        power=float(np.mean(abs(target)**2))
        if not power>0:                                              # silence: nothing to fit to
            return math.inf,prior.copy()
        if gain_only:
            c=np.vdot(Ap,target)/max(float(np.vdot(Ap,Ap).real),1e-30)
            taps=c*prior
            error=float(np.mean(abs(A@taps-target)**2))
        else:
            error,taps=correct(target)
        return error/power,taps
    if not receiver.profile.nonlinear:
        return fit(0)
    center=math.log(float(np.mean(abs(receiver.linear)**2)))
    lo,hi=center-4,center+4
    ratio=(math.sqrt(5)-1)/2
    a,b=hi-ratio*(hi-lo),lo+ratio*(hi-lo)
    fa,fb=fit(a)[0],fit(b)[0]
    for _ in range(48):
        if fa<fb:
            hi,b,fb=b,a,fa; a=hi-ratio*(hi-lo); fa=fit(a)[0]
        else:
            lo,a,fa=a,b,fb; b=lo+ratio*(hi-lo); fb=fit(b)[0]
    return fit((lo+hi)/2)


def _delayed(taps, delay):
    """The same equalizer reading ``delay`` tap spacings later: its taps, moved by a windowed sinc."""
    at=np.arange(len(taps))
    t=at-(at[:,None]+delay)
    return (np.sinc(t)*np.cos(np.pi*np.clip(t/20,-.5,.5))**2)@taps


def _trn_taps(engine, length):
    """Taps fitted to the phase-4 TRN just before this B1 (Phase4Receiver.trn_fitted_taps), or None. After an
    exchange in a connected call there was no TRN: the equalizer has followed the line since the one long ago.

    None as well once the clock fit has moved the timing: these belong to the timing before it. An accepted fit gives
    the equalizer taps fitted to the TRN as moved; the gate's fallback keeps the running ones. Over the 8 such B1s recorded on real lines (2026-12-24) these read
    1.8 times worse, and B1's calibration half, too short to tell, took them twice."""
    fitted=getattr(getattr(engine,'_p4rcv',None),'trn_fitted_taps',None)
    clock=getattr(getattr(engine,'receive_dsp',None),'clock',None)
    if fitted is None or getattr(engine,'_connected_rate_b1',False) or getattr(clock,'applied',False):
        return None
    taps=fitted()
    return taps if taps is not None and len(taps)==length and np.all(np.isfinite(taps)) else None


def _best_taps(receiver, windows, observed, running, trained):
    """refine_taps() from the running equalizer's taps and from those fitted to the TRN, whichever B1's calibration
    half shows to be better: the fit averages over the TRN, the running taps carry the noise of their own steps."""
    best=refine_taps(receiver,windows,observed,running)
    if trained is not None:
        other=refine_taps(receiver,windows,np.asarray(windows)@trained,trained)
        receiver.diagnostics.update(taps_from='trn fit' if other[0]<best[0] else 'equalizer',
                                    tap_calibration_nmse_both=(best[0],other[0]))
        if other[0]<best[0]:
            best=other
    return best


def calibration_scores(observed, linear, nonlinear):
    """Score all state/boundary hypotheses on their first halves, in parallel.

    Returns [state, boundary]. Broadcasting avoids thousands of Python golden
    searches when a recorded peer's rate and effective state are unknown.
    """
    n=linear.shape[1]//2
    x=np.asarray(linear[:,:n])[:,None,:]
    y=np.asarray(observed[:,:n])[None,:,:]
    center=np.log(np.mean(abs(x)**2,axis=-1))
    shape=(x.shape[0],y.shape[1])
    def fit(log_energy):
        energy=np.exp(log_energy)[...,None]
        z=.3125*abs(x)**2/energy
        ref=x*(1+z/6+z*z/120) if nonlinear else np.broadcast_to(x,shape+(n,))
        gain=np.sum(ref.conj()*y,axis=-1)/np.sum(abs(ref)**2,axis=-1)
        mse=np.mean(abs(y-gain[...,None]*ref)**2,axis=-1)
        return mse,gain
    if nonlinear:
        lo=np.broadcast_to(center-12,shape).copy();hi=np.broadcast_to(center+12,shape).copy()
        ratio=(math.sqrt(5)-1)/2
        a=hi-ratio*(hi-lo);b=lo+ratio*(hi-lo)
        fa,fb=fit(a)[0],fit(b)[0]
        for _ in range(90):
            left=fa<fb
            old_a,old_b,old_fa,old_fb=a,b,fa,fb
            lo=np.where(left,lo,old_a);hi=np.where(left,old_b,hi)
            next_a=hi-ratio*(hi-lo);next_b=lo+ratio*(hi-lo)
            # Golden-section search retains one old interior point after each
            # bracket shrink. Select the one new point per state/boundary and
            # reuse the old score, avoiding a second vectorized calibration
            # fit on every iteration without changing the iteration count or
            # the search interval.
            candidate=np.where(left,next_a,next_b)
            next_f=fit(candidate)[0]
            a=np.where(left,next_a,old_b);b=np.where(left,old_a,next_b)
            fa=np.where(left,next_f,old_fb);fb=np.where(left,old_fa,next_f)
        optimum=(lo+hi)/2
        mse,gain=fit(optimum)
        invalid=abs(optimum-center)>11.9
    else:
        mse,gain=fit(np.zeros(shape));invalid=np.zeros(shape,dtype=bool)
    scores=mse/np.mean(abs(y)**2,axis=-1)
    scores[invalid | (abs(gain)<1e-12) | ~np.isfinite(gain) | ~np.isfinite(scores)]=np.inf
    return scores


class _ReceiverTxState:
    """Small transmit-side state retained by the B1 receive/qualification path.

    Receiver only needs the trellis start state and precoder quantization
    width. A full DataTx also performs a 40-frame power simulation at
    construction, which is not needed on the receive path. Keep the old
    private power diagnostic available lazily for analysis tools/tests.
    """

    def __init__(self, rate, baud, expanded, precoder):
        fp = vd.frame_params(rate, baud)
        self.w = 1 if fp['b'] < 56 else 2
        self.conv = vd.ConvEncoder16()
        self._power_args = (rate, baud, expanded, precoder)
        self._linear_power_value = None

    @property
    def _linear_power(self):
        if self._linear_power_value is None:
            self._linear_power_value = vd.DataTx._estimate_power(
                *self._power_args)
        return self._linear_power_value

    @property
    def avg_power(self):
        return self._linear_power


class Receiver:
    def __init__(self, profile, remote_role, initial_state=(0,0,0,0)):
        timing_enabled = os.environ.get('V34_EQ_STEP_PROFILE') == '1'
        timing_start = time.thread_time_ns() if timing_enabled else 0
        construction_timing = {}
        if profile.trellis != 0:
            raise ValueError('unsupported receive trellis: only 16-state is qualified')
        self.profile, self.role = profile, remote_role
        self.initial_state=tuple(initial_state)
        self.h = vd.precoder_from_mp(profile.precoder)
        self.tx = _ReceiverTxState(profile.rate, profile.baud,
                                   profile.shaping, self.h)
        self.drx = vr.DataRx(profile.rate,profile.baud,expanded=profile.shaping,
                             precoder=self.h)
        if timing_enabled:
            construction_timing['data_rx_ns'] = self.drx.construction_timing_cpu_ns['total_ns']
            construction_timing['data_rx_shell_mapper_ns'] = self.drx.construction_timing_cpu_ns['shell_mapper_ns']
            construction_timing['data_rx_constellation_tables_ns'] = self.drx.construction_timing_cpu_ns['constellation_tables_ns']
            construction_timing['transmit_state_and_data_rx_ns'] = time.thread_time_ns() - timing_start
            timing_start = time.thread_time_ns()
        self.tx.conv.d=list(initial_state)
        self.drx.conv.d=list(initial_state)
        expected_bits, expected_mapper, linear_reference = (
            v34_b1_reference.standard_sequences(
                profile.rate, profile.baud, remote_role, profile.shaping,
                profile.precoder, initial_state))
        self.expected = list(expected_bits)
        self.expected_mapper = np.asarray(expected_mapper)
        self.linear = np.asarray(linear_reference)
        if timing_enabled:
            construction_timing['b1_reference_ns'] = time.thread_time_ns() - timing_start
        self.energy=1.; self.slicer_hist=[0j]*3
        self._native_decision_kernel=None
        self._native_slicer_hist=None
        self._native_precoder=None
        self._native_points=None
        self._native_point_grid=None
        self._native_grid_origin=None
        self._native_hist_synced=False
        self.diagnostics={'profile':asdict(profile),'qualified':False,'initial_trellis_state':list(initial_state),'standard_initialization':not any(initial_state)}
        if timing_enabled:
            self.diagnostics['construction_timing_cpu_ns'] = construction_timing

    def detector(self, start=False, trace=False):
        d=self.drx
        from v34_transport import (gap_recovery_enabled,
                                   per_survivor_precoder_erasure_enabled,
                                   trellis_hold_enabled)
        if (start and any(self.profile.precoder) and gap_recovery_enabled()
                and per_survivor_precoder_erasure_enabled()):
            from v34_noise_kernel import available
            if not available():
                raise RuntimeError('per-survivor precoder erasure requires the Numba backend')
            import numpy as np
            from v34_noise_stream import PredictiveTrellisDetector
            detector=PredictiveTrellisDetector(self,np.zeros(3,np.complex128),
                                               np.zeros(3,np.complex128))
        else:
            detector=vv.TrellisDetector(4*d.M*2**d.q,d.J,d.P,
                start_state=tuple(d.conv.d) if start else self.initial_state,
                m4_start=d.m4 if start else 0,precoder=self.h,w=self.tx.w,
                nonlinear=self.profile.nonlinear,energy=self.energy,
                erasure_hold=trellis_hold_enabled(self.profile.precoder),
                x_hist=d.x_hist if start else None,trace=trace)
        if start and not trace:
            detector.record_snapshots=False
        if start:
            detector.emit_states = os.environ.get('V34_SURVIVOR_STATE_SYNC') == '1'
            detector.emit_metrics = os.environ.get('V34_DATA_STATE_TRACE') == '1'
        return detector

    def qualify(self, observed, *, trace=False):
        timing_enabled = (os.environ.get('V90_B1_QUALIFY_TRACE') == '1'
                          or os.environ.get('V34_EQ_STEP_PROFILE') == '1')
        timing_started = time.thread_time_ns() if timing_enabled else 0
        timings = {}
        stage_started = time.thread_time_ns() if timing_enabled else 0
        g,self.energy,nmse,ref=calibrate(np.asarray(observed),self.linear,self.profile.nonlinear)
        if timing_enabled:
            timings['calibration_ns'] = time.thread_time_ns() - stage_started
        self.b1_gain=g
        # B1 qualification is on the live receive path too. Retaining a Python
        # dict snapshot for every trellis interval is diagnostic-only work and
        # can stall the RTP sender while qualification holds the DCE lock.
        # Keep snapshots for explicit traces or when a diagnostic run opts in.
        retain_qualification_snapshots = (
            trace or os.environ.get('V34_B1_QUALIFICATION_SNAPSHOTS') == '1')
        stage_started = time.thread_time_ns() if timing_enabled else 0
        det=self.detector(trace=trace)
        det.record_snapshots = retain_qualification_snapshots
        self.b1_detector=det
        if timing_enabled:
            timings['detector_construct_ns'] = time.thread_time_ns() - stage_started
        stage_started = time.thread_time_ns() if timing_enabled else 0
        for a,b in np.asarray(observed).reshape(-1,2)/g:
            det.feed(a,b)
        det.flush()
        if timing_enabled:
            timings['trellis_and_flush_ns'] = time.thread_time_ns() - stage_started
        stage_started = time.thread_time_ns() if timing_enabled else 0
        points=[x for pair in det.decided for x in pair]
        bits=[]
        for i in range(0,len(points),8):
            bits.extend(self.drx.decode_frame(points[i:i+8])[0])
        errors=sum(a!=b for a,b in zip(bits,self.expected)) + abs(len(bits)-len(self.expected))
        # Mapper disagreements must compare mapper u with mapper u, not
        # nonlinear/precoded waveform x'. Distances below use the detector's
        # actual feedback history and forward projection for both candidates.
        # A locally closer point alone does not prove a path-metric bug.
        _n=min(len(points),len(self.expected_mapper))
        _bad=[i for i in range(_n) if points[i]!=self.expected_mapper[i]]
        _obs=np.asarray(observed).reshape(-1)
        _ev=[]
        snapshots = getattr(det, 'snapshots', ())
        if retain_qualification_snapshots:
            for i in _bad[:8]:
                if i // 2 >= len(snapshots):
                    break
                rcv=complex(_obs[i]/g) if i < len(_obs) else 0j
                sn=snapshots[i//2]
                delta=complex(*sn['delta'+str(i%2)])
                true_candidate=self.expected_mapper[i]+delta
                decided_candidate=points[i]+delta
                if self.profile.nonlinear:
                    true_candidate=complex(projection(true_candidate,self.energy))
                    decided_candidate=complex(projection(decided_candidate,self.energy))
                _ev.append(dict(symbol=i, received=[rcv.real,rcv.imag],
                    true=[self.expected_mapper[i].real,self.expected_mapper[i].imag],
                    decided=[points[i].real,points[i].imag],
                    true_candidate_waveform=[true_candidate.real,true_candidate.imag],
                    decided_candidate_waveform=[decided_candidate.real,decided_candidate.imag],
                    d_true=float(abs(rcv-true_candidate)), d_decided=float(abs(rcv-decided_candidate)),
                    d_expected_waveform=float(abs(rcv-ref[i]))))
        # At the first divergence, what did the trellis survive to, and were the true label/parity
        # admissible? snapshots[i//2] is the interval that produced symbol i.
        first_div = None
        if _bad and snapshots:
            i = _bad[0]
            sn = snapshots[i // 2] if i // 2 < len(snapshots) else None
            if sn is not None:
                first_div = dict(symbol=i, interval=i // 2, snapshot=sn)
        # Positions of the individual bit errors, so a failure can be read by shape as well as by
        # count. A count alone cannot separate a decision path that is wrong from the first symbol
        # (rotation, mapping convention, differential offset) from one that degrades as the burst
        # proceeds (precoder inverse truncation, nonlinear calibration drift), which is the
        # difference between correcting the frontend and correcting a filter.
        self.diagnostics.update(qualified=errors==0,bit_errors=errors,bit_count=len(self.expected),
            held_out_nmse=nmse,energy=self.energy,gain_real=g.real,gain_imag=g.imag,
            error_bit_indices=[i for i in range(min(len(bits),len(self.expected))) if bits[i]!=self.expected[i]],
            length_mismatch=abs(len(bits)-len(self.expected)),
            first_decoded_point_deltas=_ev,
            point_distance_domain='forward waveform with detector feedback history',
            mapper_symbol_errors=len(_bad),first_divergence=first_div,
            qualification_snapshots_retained=bool(snapshots))
        self.bits=bits
        self.slicer_hist=list(self.drx.x_hist)
        if timing_enabled:
            timings['qualification_analysis_ns'] = time.thread_time_ns() - stage_started
        stage_started = time.thread_time_ns() if timing_enabled else 0
        self.vit=self.detector(start=True)
        if timing_enabled:
            timings['data_detector_construct_ns'] = time.thread_time_ns() - stage_started
            timings['total_ns'] = time.thread_time_ns() - timing_started
            self.diagnostics['qualification_timing_cpu_ns'] = timings
        return g,ref

    def start_from_known(self, candidates):
        """Take up data after a B1 with bit errors, from what is known to have been sent instead of what was decoded.

        ``candidates``: (taps, windows, timing offset) of equalizers to choose from. Returns the one that reads all of
        B1 with the least noise, and its gain; None when no data can be received this way. The noise is told by the
        median, so that a click on a few symbols does not count as noise, and symbols far outside of it do not enter
        the gain. The limit is where data mode could not measure the line either (v34_quality) and would retrain: B1
        read at a wrong place or in a wrong state is far beyond it. A click is over when data begins; after a step of
        the delay nothing fits any more, however well B1 read until then. So the last frame must fit throughout."""
        from v34_quality import _FOLD
        best=None
        for taps,W,delta in candidates:
            y=np.asarray(W)@taps
            use=np.arange(len(y))
            try:
                for _ in range(8):
                    g,energy,_,ref=calibrate(y,self.linear,self.profile.nonlinear,fit_indices=use)
                    error=abs(y/g-ref)**2
                    noise=float(np.median(error))/math.log(2)
                    fits=error<=2*math.log(len(y))*noise                      # beyond it: one symbol in len(y)**2
                    kept=np.flatnonzero(fits)
                    if len(kept)==len(use):
                        break
                    use=kept
            except ValueError:
                continue
            if math.isfinite(noise) and (best is None or noise<best[0]):
                best=noise,g,energy,(taps,W@taps,delta),len(y)-len(use),float(np.mean(abs(ref)**2)),fits[-8:].all()
        if best is None or not best[0]<_FOLD[-1][1]*2/3 or not best[-1]:
            return None
        noise,g,self.energy,chosen,hit,power,_=best
        self.b1_gain=g
        self.drx=vr.DataRx(self.profile.rate,self.profile.baud,expanded=self.profile.shaping,precoder=self.h)
        self.drx.conv.d=list(self.initial_state)
        bits=[]
        for i in range(0,len(self.expected_mapper),8):
            bits.extend(self.drx.decode_frame(list(self.expected_mapper[i:i+8]))[0])
        if bits!=self.expected:
            raise RuntimeError('the B1 reference does not decode to itself')
        self.bits=bits
        self.slicer_hist=list(self.drx.x_hist)
        self._native_hist_synced=False
        self.vit=self.detector(start=True)
        self.diagnostics.update(started_with_errors=True,symbols_hit=hit,energy=self.energy,gain_real=g.real,
            gain_imag=g.imag,held_out_nmse_as_read=self.diagnostics['held_out_nmse'],held_out_nmse=noise/power)
        return (*chosen,g)

    def start_from_decisions(self, windows, taps, states):
        """Take up data after a B1 that is not the standard sequence all through, from what the far end did send.

        Real modems garble the start of B1 and are right by the end of it (2026-12-26): Basement BBS sends one mapping
        frame of filler first, Shurato's starts from another encoder state after a retrain, and Magnum, Heights and
        Absolute Oldschool send 35 to 65 right bits, then others, then right ones again. All of it is on the grid and
        in step with the frames, so it is no trouble to a receiver that does not insist on the first bits: a
        descrambler finds its place by itself within 23.

        The block is decided without a reference, and its second half has to be the scrambled ones to the last bit: what
        the standard check asks of the half it was not fitted to, and proof of rate, frames, trellis, scrambler and a
        line that carries them. (All ones before descrambling as well prove nothing: a steady tone reads like that.)

        ``taps``: equalizers to choose from; without a reference to fit it to, the timing is searched for as well. A
        generator, so that a caller with a call to serve does a few milliseconds per step; its value is (taps, outputs,
        0., gain) as start_from_known returns, or None. For the plain profile only, which is what we ask for: elsewhere
        the points sent are not on the grid."""
        if any(self.h) or self.profile.nonlinear:
            return None
        A=np.asarray(windows);n=len(A)
        grid=lambda z:2*np.round((z.real-1)/2)+1+1j*(2*np.round((z.imag-1)/2)+1)
        reach=float(max(abs(self.drx._pts.real).max(),abs(self.drx._pts.imag).max()))
        power=float(np.mean(abs(self.linear)**2))
        def gain(y):
            """(miss, gain): the level of one block tells the gain to some percent only, the grid tells it exactly.
            Steps small enough that the outermost points stay well inside their cells."""
            level=math.sqrt(float(np.mean(abs(y)**2))/power)
            if not (math.isfinite(level) and level>0):
                return math.inf,0j
            gains=level*(1+np.arange(-.2,.2,.25/reach))
            z=y/gains[:,None]
            g=complex(gains[int(np.argmin(np.mean(abs(z-grid(z))**2,axis=1)))])
            for _ in range(3):
                u=grid(y/g)
                g=complex(np.vdot(u,y)/np.vdot(u,u))
            return float(np.mean(abs(y/g-grid(y/g))**2)),g
        best=(math.inf,)
        delays=np.arange(-10,11)*.02                                            # half symbols; _align_b1's range
        pauses=delays[6::7]
        for h in taps:
            for delay in delays:
                moved=_delayed(h,delay)
                miss,g=gain(A@moved)
                if miss<best[0]:
                    best=miss,g,moved
                if delay in pauses:
                    yield
        if not math.isfinite(best[0]):
            return None
        _,g,h=best
        def decisions(y,g,state):
            initial,self.initial_state=self.initial_state,tuple(state)
            try:
                det=self.detector()
            finally:
                self.initial_state=initial
            det.record_snapshots=False
            det.feed_many((y/g).reshape(-1,2))
            det.flush()
            u=np.array([x for pair in det.decided for x in pair])
            return abs(y/g-u)**2,u
        chosen=None
        for state in states:
            error,u=decisions(A@h,g,state)
            if chosen is None or error.sum()<chosen[0].sum():
                chosen=error,u,tuple(state)
            yield
        error,u,state=chosen
        nmse=float(np.mean(error)/np.mean(abs(u)**2))
        if n>A.shape[1]:                                         # as in refine_taps: enough symbols to fit the taps to
            missed,h=_tap_correction(A,h)(g*u)
            nmse=missed/float(np.mean(abs(g*u)**2))
            _,g=gain(A@h)
            yield
            u=decisions(A@h,g,state)[1]
        drx=vr.DataRx(self.profile.rate,self.profile.baud,expanded=self.profile.shaping,precoder=self.h)
        drx.conv.d=list(state)
        bits=[]
        for i in range(0,n,8):
            bits.extend(drx.decode_frame(list(u[i:i+8]))[0])
        plain=vr.descramble_stream(bits,[0]*23,self.role)
        first=max((i+1 for i,bit in enumerate(plain) if not bit),default=0)
        if first>len(bits)//2 or all(bits[first:]):
            return None
        self.initial_state,self.drx,self.bits,self.b1_gain=state,drx,bits,g
        self.slicer_hist=list(drx.x_hist)
        self._native_hist_synced=False
        self.vit=self.detector(start=True)
        self.diagnostics.update(started_with_errors=True,started_from='decisions',right_from_bit=first,
            gain_real=g.real,gain_imag=g.imag,initial_trellis_state=list(state),
            differential_convention='continued' if any(state) else 'reset',
            held_out_nmse_as_read=self.diagnostics['held_out_nmse'],held_out_nmse=nmse)
        return h,A@h,0.,g

    def decide(self, y):
        """Forward waveform target for NLMS/PLL; separate from delayed trellis decisions."""
        x=inverse_projection(y,self.energy) if self.profile.nonlinear else y
        if any(self.h):
            p=vd._round_complex(sum(x*h for x,h in zip(self.slicer_hist,self.h)),2**-7)
            c=vd._round_complex(p,2**self.tx.w)
        else:p=c=0j
        u=self.drx.nearest_point(x+p-c)
        target=u+c-p
        self.slicer_hist=[target]+self.slicer_hist[:2]
        self._native_hist_synced=False
        return complex(projection(target,self.energy)) if self.profile.nonlinear else target

    def decide_and_feedback(self, eq, window, yr, phase, freq, known_energy=-1.):
        """Experimental fused data-mode decision plus equalizer feedback."""
        if self._native_decision_kernel is None:
            from v34_decision_feedback_native import step
            self._native_decision_kernel=step
            self._native_slicer_hist=np.zeros(3,dtype=np.complex128)
            self._native_precoder=np.asarray(self.h,dtype=np.complex128)
            self._native_points=np.asarray(self.drx._pts,dtype=np.complex128)
            xs=self._native_points.real.astype(np.int64);ys=self._native_points.imag.astype(np.int64)
            x0=int(xs.min());y0=int(ys.min())
            self._native_grid_origin=(x0,y0)
            self._native_point_grid=np.zeros(((int(xs.max())-x0)//2+1,
                                               (int(ys.max())-y0)//2+1),dtype=np.bool_)
            self._native_point_grid[((xs-x0)//2),((ys-y0)//2)]=True
        if not self._native_hist_synced:self._native_slicer_hist[:]=self.slicer_hist
        d,phase,freq=self._native_decision_kernel(
            eq.h,window,yr,phase,freq,self._native_slicer_hist,self._native_precoder,
            self._native_points,self._native_point_grid,*self._native_grid_origin,
            bool(self.profile.nonlinear),float(self.energy),float(2.**self.tx.w),
            float(eq.mu),float(eq.kp),float(eq.ki),float(known_energy))
        self.slicer_hist[0]=complex(self._native_slicer_hist[0])
        self.slicer_hist[1]=complex(self._native_slicer_hist[1])
        self.slicer_hist[2]=complex(self._native_slicer_hist[2])
        self._native_hist_synced=True
        return complex(d),float(phase),float(freq)


def live_policy():
    """Default for live calls: both differential-encoder conventions. V34_B1_CONVENTIONS=standard
    restores the zero-reset-only policy."""
    if os.environ.get('V34_B1_CONVENTIONS','dual')=='standard':
        return SearchPolicy()
    return SearchPolicy.dual_convention()


def b1_capture_pending(engine):
    """Whether bounded live B1 window acquisition is in progress."""
    return getattr(engine, '_b1_capture_job', None) is not None


def configured_b1_capture_budget():
    budget=int(os.environ.get('V34_B1_CAPTURE_SYMBOL_BUDGET','0'))
    if budget < 0:
        raise RuntimeError('V34_B1_CAPTURE_SYMBOL_BUDGET must be non-negative')
    return budget


def _capture_b1_incremental(engine, eq, remote_role, baud, policy, n, margin, budget):
    """Collect the ordinary B1 windows over bounded media polls.

    The equalizer is rewound and frozen once, then advanced by at most
    ``budget`` symbols per call. Qualification still uses the exact captured
    windows and observed symbols used by the synchronous path.
    """
    key=(id(eq),int(engine._rx_b1),remote_role,int(baud),n,margin,repr(policy))
    job=getattr(engine,'_b1_capture_job',None)
    if job is None:
        dsp=getattr(engine,'receive_dsp',None)
        if dsp is not None and hasattr(dsp,'before_b1') and not getattr(engine,'_connected_rate_b1',False):
            dsp.before_b1(eq,engine._p4rcv.k_trn)
        snapshot=eq.__dict__.copy()
        timing_state_start=eq.timing_snapshot()
        eq.adapt=False
        eq.k=engine._rx_b1-margin
        eq.phase-=margin*eq.freq
        # update_baseband uses a centered 81-sample FIR and revises its last
        # 40 outputs on every media append. Do not capture windows whose
        # interpolation support can still touch that mutable tail.
        eq._filter_future=40
        job=dict(key=key,snapshot=snapshot,timing_state_start=timing_state_start,
            samples=[],windows=[],centers=[],capture_cpu_ns=0,polls=0,
            max_symbols_per_poll=0)
        engine._b1_capture_job=job
    elif job['key'] != key:
        raise RuntimeError('B1 qualification inputs changed while incremental capture was pending')

    started=time.thread_time_ns()
    done=0
    job['polls']+=1
    while (done < budget and len(job['samples']) < n+2*margin
            and eq.k < eq.available()-8):
        center=eq.R.lag+(eq.R.LEAD+eq.k+eq.R.delay)*eq.R.spl+eq.dt
        window=eq.window(eq.k).copy()*np.exp(-1j*eq.phase)
        job['centers'].append(center)
        job['windows'].append(window)
        job['samples'].append(eq.step(decide=lambda y:y))
        done+=1
    job['capture_cpu_ns']+=time.thread_time_ns()-started
    job['max_symbols_per_poll']=max(job['max_symbols_per_poll'],done)
    if len(job['samples']) < n+2*margin:
        return None
    del engine._b1_capture_job
    return dict(snapshot=job['snapshot'],timing_state_start=job['timing_state_start'],
        samples=np.asarray(job['samples']),windows=np.asarray(job['windows']),
        centers=job['centers'],capture_cpu_ns=job['capture_cpu_ns'],
        polls=job['polls'],max_symbols_per_poll=job['max_symbols_per_poll'])


def initialize(engine, eq, remote_role, baud, policy=None, capture_budget=None,
               staged=None):
    """Acquire and qualify B1; optionally spread identical work over media ticks.

    If ``staged`` is omitted, this function's standalone environment default
    is synchronous; ``V34_B1_QUALIFY_STAGED=1`` opts into one bounded stage
    per call. The V.34 caller, answerer and rate exchange pass this argument
    explicitly and default it to staged unless ``V34_B1_QUALIFY_STAGED=0``.
    Staging preserves the captured B1
    observations and acceptance rule while allowing PCM buffering between
    stages.
    """
    recorded=getattr(engine,'_recorded_receive',False)
    effective_policy=(policy or getattr(engine,'_receive_search_policy',None)
                      or (SearchPolicy.diagnostic() if recorded else live_policy()))
    effective_budget=(configured_b1_capture_budget() if capture_budget is None
                      else int(capture_budget))
    if staged is None:
        staged = os.environ.get('V34_B1_QUALIFY_STAGED') == '1'
    if not staged:
        steps = _initialize_steps(engine, eq, remote_role, baud,
                                  effective_policy, effective_budget)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return bool(done.value)

    key=(id(eq),int(getattr(engine,'_rx_b1',-1)),str(remote_role),int(baud),
         repr(getattr(engine,'negotiated',None)),repr(effective_policy),
         effective_budget)
    task=getattr(engine,'_b1_qualification_task',None)
    if task is not None and task['key'] != key:
        task['generator'].close()
        del engine._b1_qualification_task
        task=None
    if task is None:
        task=dict(key=key,generator=_initialize_steps(
            engine,eq,remote_role,baud,effective_policy,effective_budget))
        engine._b1_qualification_task=task
    try:
        next(task['generator'])
    except StopIteration as done:
        del engine._b1_qualification_task
        return bool(done.value)
    except Exception:
        task['generator'].close()
        del engine._b1_qualification_task
        raise
    return False


def _initialize_steps(engine, eq, remote_role, baud, policy, capture_budget):
    """Generator for the synchronous-compatible B1 qualification stages."""
    timing_enabled = os.environ.get('V34_EQ_STEP_PROFILE') == '1'
    init_timing = {}

    def record_total_timing():
        # A staged qualification spans multiple media callbacks. Use the sum
        # of explicitly measured work, not the thread clock delta across the
        # intervening RTP receive/transmit work.
        init_timing['total_ns'] = sum(value for name, value in init_timing.items()
                                      if name.endswith('_ns') and name != 'total_ns')

    if getattr(engine,"rx_qualification",{}).get("reason") or getattr(engine,"failed_reason",None):
        return False
    profile=engine.negotiated.rx
    if profile.trellis != 0:
        reason='unsupported receive trellis: only 16-state is qualified'
        engine.rx_qualification={'profile':asdict(profile),'qualified':False,'reason':reason}
        engine.failed_reason=reason
        return False
    # Legacy simulated replay remains compatible; passive observation passes an
    # explicit policy and never uses this switch to select its qualification.
    profiles=[profile]
    if policy.rate_search:
        mask=engine._local_mp['mask'] & (getattr(engine,'mp_ans',None) or getattr(engine,'mp_call',None))['mask']
        profiles=[replace(profile,rate=rate) for rate in range(2400,profile.rate+1,2400)
                  if mask & (1 << (rate//2400-1)) and __import__('v34_negotiation').supported(rate,profile.baud,profile.shaping)]
    margin=max(abs(k) for k in policy.boundary_offsets)
    n=max(8*vd.frame_params(p.rate,p.baud)["P"] for p in profiles)
    capture_budget=int(capture_budget)
    if capture_budget < 0:
        raise RuntimeError('V34_B1_CAPTURE_SYMBOL_BUDGET must be non-negative')
    if capture_budget:
        capture=_capture_b1_incremental(engine,eq,remote_role,baud,policy,n,margin,capture_budget)
        if capture is None:
            return False
        snapshot=capture['snapshot']
        timing_state_start=capture['timing_state_start']
        observed_all=capture['samples']
        windows=capture['windows']
        centers=capture['centers']
        capture_cpu_ns=capture['capture_cpu_ns']
        engine._ev(f"B1 windows captured over {capture['polls']} media polls "
                   f"({len(observed_all)} symbols; max {capture['max_symbols_per_poll']} per poll)")
    else:
        if eq.available()<engine._rx_b1+n+margin+8:
            return False
        dsp=getattr(engine,'receive_dsp',None)
        if dsp is not None and hasattr(dsp,'before_b1') and not getattr(engine, '_connected_rate_b1', False):
            dsp.before_b1(eq, engine._p4rcv.k_trn)
        snapshot=eq.__dict__.copy()
        timing_state_start=eq.timing_snapshot()
        eq.adapt=False; eq.k=engine._rx_b1-margin; eq.phase-=margin*eq.freq
        samples,windows,centers=[],[],[]
        capture_started=time.thread_time_ns() if timing_enabled else 0
        for _ in range(n+2*margin):
            centers.append(eq.R.lag+(eq.R.LEAD+eq.k+eq.R.delay)*eq.R.spl+eq.dt)
            windows.append(eq.window(eq.k).copy()*np.exp(-1j*eq.phase))
            samples.append(eq.step(decide=lambda y:y))
        observed_all=np.array(samples)
        capture_cpu_ns=time.thread_time_ns()-capture_started if timing_enabled else 0
    windows=np.asarray(windows)
    if timing_enabled:
        init_timing['b1_window_capture_ns'] = capture_cpu_ns
    source_offset=getattr(engine,'_p4_x0',None)
    if source_offset is None:
        source_offset=engine._p3['x0']
    if getattr(engine,'_receive_trace',False):
        bb_origin=getattr(eq.R, '_bb_origin', 0)
        pcm_origin=getattr(engine, '_rx_origin', 0)
        lo=max(bb_origin,int(np.floor(min(centers)-eq.span*eq.R.spl/2))-48)
        hi=min(bb_origin+len(eq.R._z),int(np.ceil(max(centers)+eq.span*eq.R.spl/2))+49)
        engine._b1_inputs=dict(windows=windows,observed_before=observed_all,
            centers=np.array(centers)+source_offset,taps_before=snapshot['h'].copy(),
            raw=engine._rx[source_offset+lo-pcm_origin:source_offset+hi-pcm_origin].copy(),
            baseband=eq.R._z[lo-bb_origin:hi-bb_origin].copy(),baseband_offset=lo,
            source_offset=source_offset,frequency=eq.R.fc,baud=eq.R.baud,
            lag=eq.R.lag,delay=eq.R.delay,dt=snapshot['dt'],phase=snapshot['phase'],
            frequency_loop=snapshot['freq'],b1_symbol=engine._rx_b1,margin=margin)
        engine._b1_inputs['timing_start']=np.array([timing_state_start['sample_position'],
            timing_state_start['samples_per_symbol'],timing_state_start['timing_velocity'],timing_state_start['carrier_phase']])
    yield False
    stage_started = time.thread_time_ns() if timing_enabled else 0      # not the calls between two stages
    candidates=[]
    states=policy.initial_states
    candidate_scores=[]
    for candidate_profile in profiles:
        linear=np.asarray([v34_b1_reference.build(candidate_profile.rate,
            candidate_profile.baud,remote_role,candidate_profile.shaping,
            candidate_profile.precoder,state)['x'] for state in states])
        length=linear.shape[1]
        observations=np.asarray([observed_all[margin+offset:margin+offset+length]
            for offset in policy.boundary_offsets])
        scores=calibration_scores(observations,linear,candidate_profile.nonlinear)
        state_index,offset_index=(int(v) for v in np.unravel_index(np.argmin(scores),scores.shape))
        shift=margin+policy.boundary_offsets[offset_index]
        candidates.append((float(scores[state_index,offset_index]),candidate_profile,
            states[state_index],shift,observations[offset_index]))
        candidate_scores.append(dict(rate=candidate_profile.rate,
            scores=[[float(v) if np.isfinite(v) else None for v in row] for row in scores]))
    if timing_enabled:
        init_timing['candidate_search_ns'] = time.thread_time_ns() - stage_started
    search_evidence=dict(search_policy=asdict(policy),normative_rate=profile.rate,
        rate_rule='V.34 11.4.1.1.3 / 11.4.1.2.3: highest mutually enabled rate',
        calibration_candidates=candidate_scores,selection_uses_held_out=False)
    yield False
    if not candidates or not np.isfinite(min(c[0] for c in candidates)):
        engine.rx_qualification={'profile':asdict(profile),'qualified':False,'reason':'no identifiable B1 profile',**search_evidence}
        engine._b1_linear=np.asarray(v34_b1_reference.build(profiles[-1].rate,
            baud,remote_role,profile.shaping,profile.precoder)['x'])
        engine._b1_observed=observed_all[margin:margin+len(engine._b1_linear)]
        engine.failed_reason='no identifiable B1 profile'
        return False
    # Every allowed rate gets the same state/boundary search, ranked only on
    # calibration samples. Expected held-out bits never select a candidate.
    score,selected_profile,state,shift,observed=min(candidates,key=lambda q:q[0])
    from v34_transport import gap_recovery_enabled
    if (not gap_recovery_enabled() and os.environ.get('V34_GAP_TRELLIS_ERASURE')=='1'
            and any(selected_profile.precoder)):
        reason='V34_GAP_TRELLIS_ERASURE requires a zero precoder; use V34_GAP_RECOVERY for safe profile fallback'
        engine.rx_qualification={'profile':asdict(selected_profile),'qualified':False,
            'reason':reason,'search_evidence':search_evidence}
        engine.failed_reason=reason
        return False
    stage_started = time.thread_time_ns() if timing_enabled else 0
    receiver=Receiver(selected_profile,remote_role,state)
    if timing_enabled:
        init_timing['receiver_construct_ns'] = time.thread_time_ns() - stage_started
    yield False
    receiver.diagnostics.update(search_evidence)
    receiver.diagnostics.update(differential_convention='continued' if any(state) else 'reset',
        convention_policy=policy.label,boundary_offset=shift-margin,calibration_nmse=score,
        rate_candidates=len(profiles),state_candidates=len(states),boundary_candidates=len(policy.boundary_offsets))
    refined_h=trained=None
    timing_delta=0.
    stage_started = time.thread_time_ns() if timing_enabled else 0
    if score>1e-4:
        # Train taps on the calibration half only. Re-fit radial energy jointly
        # with the linear channel; a channel mismatch must not masquerade as
        # nonlinear expansion. Held-out windows are never used in the fit.
        W=windows[shift:shift+len(receiver.linear)]
        W,timing_delta=_align_b1(eq,W,centers[shift:shift+len(W)],
            snapshot['phase']+(shift-margin)*snapshot['freq'],snapshot['freq'],snapshot['h'],receiver)
        receiver.diagnostics['b1_timing_delta_samples']=timing_delta
        if timing_delta:
            observed=W@snapshot['h']
            if getattr(engine,'_receive_trace',False):
                engine._b1_inputs.update(aligned_windows=W,timing_delta_samples=timing_delta)
        trained=_trn_taps(engine,len(snapshot['h']))
        refined_score,refined_h=_best_taps(receiver,W,observed,snapshot['h'],trained)
        observed=W@refined_h
        receiver.diagnostics['tap_calibration_nmse']=refined_score
    if timing_enabled:
        init_timing['tap_refinement_ns'] = time.thread_time_ns() - stage_started
    yield False
    engine._b1_observed=observed
    engine._b1_linear=receiver.linear
    if getattr(engine,'_receive_trace',False):
        engine._b1_inputs.update(observed_after=observed,linear=receiver.linear,
            chosen_shift=shift,taps_after=refined_h if refined_h is not None else snapshot['h'])
    try:
        stage_started = time.thread_time_ns() if timing_enabled else 0
        g,ref=receiver.qualify(observed)
        if timing_enabled:
            init_timing['qualification_ns'] = time.thread_time_ns() - stage_started
        dsp=getattr(engine,'receive_dsp',None)
        if dsp is not None:dsp.qualify(receiver,observed,g)
    except ValueError as exc:
        if timing_enabled:
            record_total_timing()
            receiver.diagnostics['initialization_timing_cpu_ns'] = init_timing
        engine.rx_qualification={**receiver.diagnostics,'reason':str(exc)}
        engine.b1_failed=True
        engine.failed_reason=str(exc)
        return False
    yield False
    started=None
    if (not receiver.diagnostics['qualified'] and policy.label in ('standard',DUAL_CONVENTION)
            and selected_profile.rate==profile.rate and shift==margin):
        plain=windows[shift:shift+len(receiver.linear)]
        if getattr(engine,'_connected_rate_b1',False):
            # After an exchange the equalizer has already received data and nothing was trained: a full retrain (about
            # ten seconds) would only find the same line. B1's errors say that something hit it, or that this rate is
            # too much for the line. Data mode tells which, and the way back from there is another exchange
            # (v34_auto_rate).
            started=receiver.start_from_known([(snapshot['h'],plain,0.)]
                +([(refined_h,W,timing_delta)] if refined_h is not None else []))
        if started is None:
            search=receiver.start_from_decisions(plain,[h for h in (snapshot['h'],trained) if h is not None],states)
            spent=0
            while True:
                stage_started = time.thread_time_ns() if timing_enabled else 0
                try:
                    next(search)
                except StopIteration as done:
                    started=done.value
                    break
                finally:
                    if timing_enabled:
                        spent += time.thread_time_ns() - stage_started
                        init_timing['decision_search_ns'] = spent
                yield False
        yield False
    # Restore and advance exactly to the selected B1/data boundary.
    eq.__dict__.update(snapshot)
    eq.adapt=False; eq.k=engine._rx_b1-margin; eq.phase-=margin*eq.freq
    for _ in range(shift+len(receiver.linear)):
        eq.step(decide=lambda y:y)
    if policy.rate_search and receiver.diagnostics['qualified']:
        engine.rx_rate=receiver.profile.rate
        engine.negotiated=replace(engine.negotiated,rx=receiver.profile)
    if timing_enabled:
        record_total_timing()
        receiver.diagnostics['initialization_timing_cpu_ns'] = init_timing
    engine.rx_qualification=receiver.diagnostics
    engine.rx_qualification['standard_qualification']=bool(receiver.diagnostics['qualified']
        and policy.label in ('standard',DUAL_CONVENTION) and selected_profile.rate==profile.rate
        and not any(state) and shift==margin)
    engine._dbg_b1=(observed.copy(),ref.copy(),g)
    engine._ev(f"B1: errors={receiver.diagnostics['bit_errors']} held-out NMSE={receiver.diagnostics.get('held_out_nmse_as_read',receiver.diagnostics['held_out_nmse']):.6g}")
    rcv = getattr(engine, "_p4rcv", None)
    if rcv is not None and getattr(rcv, "trn_errors", None):
        end = rcv.trn_end if rcv.trn_end is not None else None
        windows = [(a, b, rcv.trn_nmse(a, b)) for a, b in ((128, 384), (384, 768), (768, end)) if b is None or a < b]
        engine._ev("phase-4 TRN NMSE (calibration, symbols): "
                   + ", ".join(f"{a}-{b or 'end'} {v:.5g}" for a, b, v in windows if v is not None))
    if started is not None:
        refined_h,observed,timing_delta,g=started
        q=receiver.diagnostics
        if q.get('started_from')=='decisions':
            engine._ev(f"B1 is not the standard one but right from bit {q['right_from_bit']} of {q['bit_count']} on "
                       f"(NMSE {q['held_out_nmse']:.6g}): data starts from what was sent")
        else:
            engine._ev(f"B1 had {q['bit_errors']} errors: data starts from the known sequence "
                       f"(NMSE {q['held_out_nmse']:.6g}, {q['symbols_hit']} symbols hit)")
    if not (receiver.diagnostics['qualified'] or receiver.diagnostics.get('started_with_errors')):
        engine.b1_failed=True                 # V34Modem retrains on this (11.5.1.1) instead of ending the call
        engine.failed_reason='B1 receive qualification failed'
        return False
    eq.h=(refined_h if refined_h is not None else eq.h)/g
    eq.dt += timing_delta  # once, after restoring and advancing the frozen oscillator
    eq.begin_data_tracking(precoded=bool(any(receiver.h)))
    engine._decide=receiver.decide
    eq.adapt=True
    receiver.diagnostics['timing_at_data_start']=eq.timing_snapshot()
    engine._rx_state={'drx':receiver.drx,'receiver':receiver,'vit':receiver.vit,
        'hist':receiver.bits[-23:],'bits':[],'ys':[],'ys_tainted':[],
        'pend':[],'frames':0,'ones':[0,0]}
    if os.environ.get('V34_QUALITY_MONITOR') == '1' or os.environ.get('V34_AUTO_RATE') == '1':
        from v34_transport import held_symbols
        engine._rx_state['quality'] = DataQuality(receiver.vit, receiver.profile, baud,
            held_symbols=held_symbols(eq))
    if capture_budget:
        engine._b1_incremental_just_completed=True
    return True
