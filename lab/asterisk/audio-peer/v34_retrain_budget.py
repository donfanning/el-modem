"""Bound unstable retrain loops; renew only after a receiver has proven itself on the line.

This is a session retry guard, not a line-quality or rate-selection rule.
Ten seconds, 1024 octets and a one-second gap are engineering guards, not V.34 constants.

Start-up and data are separate allowances. Training a line and keeping a trained one are different problems: a call
that needed both retrains to connect had none left for the first disturbance of its data mode, and one whose peer then
had little to say never earned them back (Level 29, 2026-12-15: cleared down on an echo step at 75.9 s, after 50 s of
error-free LAPM). ``enter_data`` closes the start-up allowance once per call, at the first qualified LAPM connection;
a reconnect does not open another. An engine that never calls it has one allowance for the whole call.

The allowance is renewed by ten seconds in which the receiver proves itself at least every second: payload delivered
by LAPM, or -- from an idle peer -- valid frames or unbroken HDLC flags. Silence, elapsed time, raw or unprotected
bytes and anything received while a frame was damaged earn nothing.

Audio the network lost (the DCE conceals it) pauses the count instead of restarting it, and frames damaged after the
gap are the gap's until the receiver proves itself on audio received after it: once its decisions have passed the
gap's end (the receiver still emits what it heard before the gap for some 40-80 ms), a valid frame or an unbroken flag
run in a later block. Until then the count stays paused, but a receiver that shows nothing for a second still restarts
it. A receiver that rides through the gap without a retrain
has proved itself across it. On a path that drops audio every few seconds (Level 29 from nibbler, 2026-12-16: 53
concealed gaps) a restart at each gap meant the allowance never renewed in two minutes of clean data.
"""


class RetrainBudget:
    def __init__(self, limit=2, stable_seconds=10., minimum_bytes=1024):
        self.limit = limit
        self.stable_seconds = stable_seconds
        self.minimum_bytes = minimum_bytes
        self.used = self.total = self.rearms = 0
        self.startup_used = None            # what start-up took of its own allowance; None until data mode qualified
        self.samples = self.bytes = self.delivery_gap_samples = 0
        self._core = self._proven_by = None
        self._bad = None
        self._line = None                   # (HDLC receiver, its flags, the link's valid frames) last seen
        # Why the clean count restarted, and the longest it reached: what a call that never renewed was missing.
        self.restarts = {}
        self.longest_samples = 0
        self.paused_samples = 0
        self._after_gap = False             # lost audio, and the receiver has not proved itself since
        self._gap_end = None                # the receive sample where the latest gap ended
        self._past_gap = False              # the receiver's decisions have reached the gap's end

    def _restart(self, why):
        if self.samples:
            self.restarts[why] = self.restarts.get(why, 0) + 1
            self.longest_samples = max(self.longest_samples, self.samples)
        self.samples = self.bytes = self.delivery_gap_samples = 0
        self._clear_gap()

    def _clear_gap(self):
        self._after_gap, self._gap_end, self._past_gap = False, None, False

    def take(self):
        if self.used >= self.limit:
            return False
        self.used += 1
        self.total += 1
        self.samples = self.bytes = self.delivery_gap_samples = 0
        self._clear_gap()
        return True

    def enter_data(self):
        """The call's first qualified connection: data mode starts with its own allowance. Once per call."""
        if self.startup_used is not None:
            return False
        self.startup_used, self.used = self.used, 0
        self.samples = self.bytes = self.delivery_gap_samples = 0
        return True

    def proven_octets(self, link):
        """Line octets since the last call that only a decoding receiver yields: valid frames, and flags of an
        unbroken run longer than chance gives (V42Link.PEER_FLAG_FILL)."""
        hdlc = getattr(link, '_hdlc', None)
        flags, run = getattr(hdlc, 'flags', 0), getattr(hdlc, 'continuous_flags', 0)
        good = (getattr(link, 'stats', None) or {}).get('hdlc_good', 0)
        last, self._line = self._line, (hdlc, flags, good)
        if last is None or last[0] is not hdlc:
            return 0
        from v42_lapm import FRAME_OVERHEAD_OCTETS
        idle = min(run, flags - last[1]) if run >= getattr(link, 'PEER_FLAG_FILL', 16) else 0
        return max(0, idle) + FRAME_OVERHEAD_OCTETS * max(0, good - last[2])

    def observe(self, *, core, samples, fs, healthy, delivered, bad_frames, proven=0, why=None, gap=False,
                gap_end=None, decided=None):
        """``delivered``: LAPM payload octets. ``proven``: see proven_octets. ``why``: the condition that made the
        receiver not healthy, for the report. ``gap``: this block is lost audio on an otherwise healthy call, ending at
        receive sample ``gap_end``. ``decided``: the receive sample through which the receiver's decisions are final
        (decided_through), or None if it cannot say."""
        if core is not self._core:
            self._core = core
            self._restart('new receiver')
            self._clear_gap()
            self._bad = bad_frames
        changed = bad_frames != self._bad
        self._bad = bad_frames
        if gap:
            # Lost audio: the count waits for the receiver; what the gap damaged is not the line's fault.
            self._after_gap, self._past_gap = True, False
            if gap_end is not None:
                self._gap_end = gap_end if self._gap_end is None else max(self._gap_end, gap_end)
            self.paused_samples += samples
            return False
        if self._after_gap and healthy:
            # Proof must come from a block decided after the one that reached the gap's end: the estimate of where
            # decisions stand is the next undecided symbol's, not an exact mark for frames closed in this block.
            recovered = bool(proven) and (decided is None or self._gap_end is None or self._past_gap)
            if decided is not None and self._gap_end is not None and decided >= self._gap_end:
                self._past_gap = True
            if recovered:
                self._clear_gap()
            else:
                self._bad = bad_frames
                self.delivery_gap_samples = min(fs + 1, self.delivery_gap_samples + samples)
                if self.delivery_gap_samples > fs:
                    self._restart('no recovery after lost audio')
                self.paused_samples += samples
                return False
            changed = False
        if not healthy or changed:
            self._restart(why or 'not healthy' if not healthy else 'bad frame')
            return False
        if not self.used:
            return False
        evidence = delivered + proven
        self.delivery_gap_samples = (0 if evidence else min(fs + 1, self.delivery_gap_samples + samples))
        if self.delivery_gap_samples > fs:
            gap = self.delivery_gap_samples
            self._restart('no evidence for a second')
            self.delivery_gap_samples = gap
            return False
        self.samples += samples
        self.bytes += evidence
        if self.samples >= self.stable_seconds * fs and self.bytes >= self.minimum_bytes:
            self.used = 0
            self.rearms += 1
            self.samples = self.bytes = self.delivery_gap_samples = 0
            return True
        return False

    def report(self):
        return dict(limit=self.limit, used=self.used, total=self.total, rearms=self.rearms,
                    phase='startup' if self.startup_used is None else 'data', startup_used=self.startup_used,
                    stable_seconds_required=self.stable_seconds,
                    minimum_lapm_bytes=self.minimum_bytes, maximum_lapm_delivery_gap_seconds=1.,
                    delivery_gap_samples=self.delivery_gap_samples,
                    stable_receive_samples=self.samples, validated_bytes=self.bytes,
                    clean_restarts=dict(self.restarts), paused_samples=self.paused_samples,
                    longest_clean_samples=max(self.longest_samples, self.samples))


def accepted_b1(q):
    """B1 proved this receiver: the standard qualification, or the other start convention live calls accept -- a far
    end whose differential encoder continues from E (V.34 10.1.3.1; v34_receive.SearchPolicy.dual_convention), at the
    negotiated rate and B1's own place. Diagnostic searches over rate or place prove neither. A receiver that started
    in spite of errors (Receiver.start_from_known) has to prove itself with clean data, as the caller asks of all."""
    if q.get('started_with_errors') is True:
        return True
    if q.get('bit_errors') != 0:
        return False
    if q.get('standard_qualification') is True:
        return True
    from v34_receive import DUAL_CONVENTION
    rate = (q.get('profile') or {}).get('rate')
    return (q.get('qualified') is True and q.get('convention_policy') == DUAL_CONVENTION
            and q.get('differential_convention') == 'continued' and q.get('boundary_offset') == 0
            and rate is not None and q.get('normative_rate') == rate)


def decided_through(core):
    """The receive sample through which this receiver's decisions are final: the start of the raw input behind the
    symbol its equalizer last served, less the symbols still waiting in the trellis and the mapping frame. None when
    the receiver is not in data or cannot say."""
    try:
        from v34_transport import feedback_support
        st = core._rx_state
        eq = core._p4rcv.eq
        vit = st.get('vit')
        waiting = len(st.get('ys') or ()) + len(st.get('pend') or ()) + 2 * len(getattr(vit, 'hist', ()) or ())
        left, _ = feedback_support(eq)
        return left - waiting * eq.R.spl
    except Exception:
        return None


def observe(modem, core, samples, delivered, *, concealed=False):
    """Use actual received samples, delivered LAPM bytes and decoded line octets, never TX time."""
    q = getattr(core, 'rx_qualification', None) or {}
    eq = getattr(getattr(core, '_p4rcv', None), 'eq', None)
    guard = getattr(eq, '_input_guard', None)
    link = getattr(modem, '_v42', None)
    exchange = getattr(getattr(core, '_connected_rate', None), 'exchange', None)
    bad = (getattr(link, 'stats', None) or {}).get('hdlc_bad')
    budget, state = modem._retrain_budget, getattr(core, '_rx_state', None)
    if (not budget.used and budget.startup_used is not None and not budget._after_gap and bad is not None
            and bad == budget._bad and state is not None and state is budget._core and q is budget._proven_by
            and core.stage == 'data' and exchange is None and not concealed and not getattr(guard, 'holding', False)
            and modem.v42_mode == 'lapm' and link.state == 'lapm' and modem.connected and not modem._retraining
            and not (getattr(core, 'lost_too_long', False) or getattr(core, '_freeze_held', False))):
        budget._line = None                                  # all is well and there is nothing to win back
        return
    checks = (('not connected', modem.connected), ('retraining', not modem._retraining),
              ('concealed audio', not concealed), ('rate exchange', exchange is None),
              ('not in data', core.stage == 'data' and getattr(core, '_rx_state', None) is not None),
              ('B1 not accepted', accepted_b1(q)), ('carrier lost', not getattr(core, 'lost_too_long', False)),
              ('freeze hold', not getattr(core, '_freeze_held', False)),
              ('input power hold', not getattr(guard, 'holding', False)),
              ('no LAPM', modem.v42_mode == 'lapm' and getattr(link, 'state', None) == 'lapm' and bad is not None))
    why = next((name for name, ok in checks if not ok), None)
    healthy = why is None
    # Only audio lost on a call otherwise healthy pauses the count.
    gap = why == 'concealed audio' and all(ok for name, ok in checks if name != 'concealed audio')
    lost = getattr(core, '_concealed', None) or ()
    gap_end = sum(lost[-1]) if gap and lost else None
    budget._proven_by = q if healthy else None
    proven = budget.proven_octets(link)
    if healthy and budget.enter_data() and budget.startup_used:
        modem._ev(f'first qualified LAPM data: start-up used {budget.startup_used}/{budget.limit} retrains, '
                  f'data mode has its own {budget.limit}')
    if budget.observe(core=getattr(core, '_rx_state', None), samples=samples, fs=modem.fs, healthy=healthy,
                      delivered=len(delivered), bad_frames=bad, proven=proven, why=why, gap=gap,
                      gap_end=gap_end, decided=decided_through(core) if budget._after_gap else None):
        modem._ev('retrain budget renewed after sustained clean LAPM reception')
