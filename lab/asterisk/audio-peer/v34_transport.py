"""Opt-in validity of equalizer feedback on known concealed input samples.

Coordinates are this receive core's raw PCM sample clock, not RTP timestamps.
The decoder and both NCOs still consume all samples/symbols. No payload truth.
"""
from collections import deque
import math
import os


def gap_recovery_enabled():
    """Return whether the combined concealed-media experiment is requested.

    The combined mode coordinates equalizer/carrier/timing hold with neutral
    trellis metrics and delayed traceback. Keep the older individual switches
    available for controlled A/B work.
    """
    value=os.environ.get('V34_GAP_RECOVERY','0')
    if value not in ('0','1'):
        raise ValueError('V34_GAP_RECOVERY must be 0 or 1')
    return value=='1'


def per_survivor_precoder_erasure_enabled():
    """Select the experimental per-survivor erasure detector for paired tests."""
    value=os.environ.get('V34_GAP_PRECODER_TRELLIS','0')
    if value not in ('0','1'):
        raise ValueError('V34_GAP_PRECODER_TRELLIS must be 0 or 1')
    if value=='1' and not gap_recovery_enabled():
        raise ValueError('V34_GAP_PRECODER_TRELLIS requires V34_GAP_RECOVERY=1')
    return value=='1'


def trellis_erasure_enabled(precoder):
    """Use erased trellis metrics when enabled and supported by the profile."""
    per_survivor=per_survivor_precoder_erasure_enabled()
    if gap_recovery_enabled():
        return not any(precoder) or (any(precoder) and per_survivor)
    return os.environ.get('V34_GAP_TRELLIS_ERASURE')=='1'


def trellis_hold_enabled(precoder):
    """Keep extended traceback for the combined or legacy erasure mode."""
    per_survivor=per_survivor_precoder_erasure_enabled()
    if gap_recovery_enabled():
        return not any(precoder) or (any(precoder) and per_survivor)
    return os.environ.get('V34_GAP_TRELLIS_HOLD')=='1'


def feedback_support(eq):
    """Conservative inclusive raw-input support of the just-served window.

    81-tap centered FIR, 12-tap sinc interpolation, all T/2 equalizer taps.
    Include +/-0.05-sample direct timing derivatives. Trajectory derivatives
    use the original grid's source support, not its corrected virtual position.
    """
    R=eq.R
    offset=R._pcm_source_offset
    if eq._tj_k==eq.k and eq._g_traj:
        x=eq._tj_i-eq.MARGIN-eq.span
        first=R.lag+(R.LEAD+eq._g_k0+R.delay)*R.spl+eq._g_dt+x*(R.spl+eq._g_vel)/2
        last=first+(eq.L-1)*(R.spl+eq._g_vel)/2
    else:
        center=R.lag+(R.LEAD+eq.k+R.delay)*R.spl+eq.dt
        first=center-eq.span*R.spl/2
        last=first+(eq.L-1)*R.spl/2
    origin=getattr(R,'_bb_origin',0)
    left=max(origin,math.floor(min(first,last)-.05)-5)
    right=min(origin+len(R._z)-1,math.floor(max(first,last)+.05)+6)
    return offset+left-40,offset+right+40


class FeedbackValidity:
    MAX_RANGES=128

    def __init__(self,mode):
        if mode not in ('observe','hold','hold-dsp','hold-quality','hold-carrier','hold-timing'):raise ValueError('unknown V34_GAP_FEEDBACK mode')
        self.mode=mode
        # hold = both; hold-dsp holds only equalizer/carrier/timing feedback; hold-quality only makes the
        # data-quality monitor discard the tainted batch (DSP feedback runs as in observe). Lab split of 'hold'.
        self.hold_dsp=mode in ('hold','hold-dsp')
        self.hold_carrier=mode in ('hold','hold-dsp','hold-carrier')   # taps + carrier loop
        self.hold_timing=mode in ('hold','hold-dsp','hold-timing')     # sampling-window recovery
        self.discard_quality=mode in ('hold','hold-quality')
        self.discard_marks=0
        self.ranges=deque()
        self.registered_gaps=self.registered_samples=0
        self.tainted_symbols=self.held_symbols=0
        self.tap_updates=self.phase_updates=self.velocity_updates=0
        self.tap_delta_squared=0.
        self.first_tainted=self.last_tainted=None
        self.trellis_erasure_intervals=0
        self.first_trellis_erasure=self.last_trellis_erasure=None

    def precoded_data(self):
        """Data with a precoder: the product's plain ``hold`` was measured without one only, so it just observes.
        The combined recovery and the split modes are asked for by name and stay."""
        if self.mode=='hold' and not gap_recovery_enabled():
            self.hold_dsp=self.hold_carrier=self.hold_timing=self.discard_quality=False

    def add(self,start,count):
        if not isinstance(start,int) or not isinstance(count,int) or start<0 or count<=0:
            raise ValueError('positive raw PCM concealment range required')
        self.registered_gaps+=1;self.registered_samples+=count
        end=start+count
        if self.ranges and start<=self.ranges[-1][1]:
            old=self.ranges.pop();start=min(start,old[0]);end=max(end,old[1])
        self.ranges.append((start,end))
        # Overflow is conservative: retain all invalid samples inside an envelope,
        # never silently drop a still-live gap when the receiver is backlogged.
        if len(self.ranges)>self.MAX_RANGES:
            a=self.ranges.popleft();b=self.ranges.popleft()
            self.ranges.appendleft((a[0],max(a[1],b[1])))

    def prune(self,first_raw_sample):
        while self.ranges and self.ranges[0][1]<first_raw_sample-81:
            self.ranges.popleft()

    def tainted(self,eq):
        if not self.ranges or not hasattr(eq.R,'_pcm_source_offset'):return False
        left,right=feedback_support(eq)
        bad=any(start<=right and end>left for start,end in self.ranges)
        if bad:
            self.tainted_symbols+=1
            if self.first_tainted is None:self.first_tainted=dict(symbol=eq.k,raw_support=[left,right])
            self.last_tainted=dict(symbol=eq.k,raw_support=[left,right])
        return bad

    def record(self,before,eq,held):
        taps,phase,freq,velocity=before
        delta=float(sum(abs(eq.h-taps)**2))
        self.tap_delta_squared+=delta
        self.tap_updates+=int(delta>0)
        self.phase_updates+=int(abs(eq.phase-phase-freq)>1e-12 or eq.freq!=freq)
        self.velocity_updates+=int(eq.vel!=velocity)
        self.held_symbols+=int(held)
        self.discard_marks+=int(self.discard_quality)

    def record_trellis_erasure(self,interval):
        interval=int(interval)
        self.trellis_erasure_intervals+=1
        if self.first_trellis_erasure is None:self.first_trellis_erasure=interval
        self.last_trellis_erasure=interval

    def report(self):
        return dict(mode=self.mode,coordinate_domain='receive-core raw PCM samples',
            registered_gaps=self.registered_gaps,registered_samples=self.registered_samples,
            retained_ranges=len(self.ranges),tainted_symbols=self.tainted_symbols,
            held_symbols=self.held_symbols,quality_discard_marks=self.discard_marks,
            hold_dsp=self.hold_dsp,hold_carrier=self.hold_carrier,hold_timing=self.hold_timing,discard_quality=self.discard_quality,tap_updates_on_taint=self.tap_updates,
            carrier_updates_on_taint=self.phase_updates,timing_velocity_updates_on_taint=self.velocity_updates,
            tap_delta_squared=self.tap_delta_squared,tap_delta_units='sum squared complex tap coefficient changes',
            first_tainted=self.first_tainted,last_tainted=self.last_tainted,
            first_retained_range=(list(self.ranges[0]) if self.ranges else None),
            last_retained_range=(list(self.ranges[-1]) if self.ranges else None),
            trellis_erasure_intervals=self.trellis_erasure_intervals,
            first_trellis_erasure=self.first_trellis_erasure,
            last_trellis_erasure=self.last_trellis_erasure,
            decoder_samples_preserved=True,payload_truth_used=False)


def mark_lost(R,source_offset,ranges):
    """Tell a training front end where its buffer starts in the received audio, and which of that audio was made up
    (``ranges``: the engine's own list of (start, count), so gaps noted later are seen too)."""
    R._pcm_source_offset=source_offset
    R.lost_ranges=ranges


def register_concealed_ranges(core,ranges,eq=None):
    """Register retained RX concealment spans once the receiver (``eq``; by default phase 4's) exists."""
    if eq is None:eq=getattr(getattr(core,'_p4rcv',None),'eq',None)
    guard=getattr(eq,'_transport_guard',None)
    if guard is None:return 0
    registered=0
    for start,count in ranges:
        guard.add(int(start),int(count))
        registered+=1
    return registered


def note_concealed(core,start,count):
    # The transport guard protects the equalizer from known-bad input during
    # Phase-4 TRN as well as data. _rx_state is initialized only after B1, and
    # the Phase-4 receiver may not exist yet when an early TRN gap arrives.
    # V34Caller retains those spans and backfills them when it creates the
    # receiver; do not discard them based on data-state initialization.
    register_concealed_ranges(core,((start,count),))
    # Phase 3 trains on TRN as well, and a short gap filled with likely audio is invisible to its silence guard.
    phase3=getattr(core,'_p3_rcv',None)
    if phase3 is None and isinstance(getattr(core,'_p3',None),dict):phase3=core._p3.get('rcv')
    eq=getattr(phase3,'eq',None)
    # The answerer carries its phase-3 equalizer into phase 4, where it was served above.
    if eq is not None and eq is not getattr(getattr(core,'_p4rcv',None),'eq',None):
        register_concealed_ranges(core,((start,count),),eq)


def held_symbols(eq):
    return (getattr(getattr(eq,'_input_guard',None),'held_symbols',0)
            +getattr(getattr(eq,'_transport_guard',None),'discard_marks',0))
