"""Quality-driven rate control (plan step 4, rung 3); no payload oracle/channel truth.

The line quality is the equalizer's data-mode decision NMSE (v34_quality), in B1's held-out domain, read
through the same calibration the B1 step-down retrain uses (v34_rate_select.units_supported_by_b1): a window
is poor when the line supports less than the rate we receive at, clean when it supports a step more. A
persistent drop asks for the rate the line supports, not one step: simulated noise 6-10 dB worse mid-call
made a one-step request fail its B1 and fall back to a full retrain. A drop beyond what the current
constellation's decisions can measure (v34_quality.unfolded_nmse) goes straight to a retrain, which measures
the line on known TRN. Unlike the path cost this needs no per-constellation threshold, so it covers
nonlinear and precoded profiles too. Monitors without the decision measure fall back to the survivor path cost
(unprecoded, linear only). HDLC loss backstops both. Timers, RTP damage and power holds are not noise.

A line can also read well enough for a rate and still be noisy enough to damage a frame now and then. There the losses
are judged by what they cost (v34_net_rate): the next rate down is asked for once they cost more than it would.
"""
from collections import deque
from dataclasses import dataclass
import math
import time

from v34_negotiation import supported
from v34_net_rate import NetRate, link_round_trip
from v34_rate_select import noise_damages_frames, units_supported_by_b1
from v34_quality import unfolded_nmse

UP_EVIDENCE_WINDOWS = 8            # clean windows (each >= 512 symbols) before a measured step up
NOISE_WINDOWS = 4, 60              # at least and at most this many tell how noisy the line is (0.6 to 9 s)


@dataclass(frozen=True)
class RatePolicyConfig:
    bad_cost: float = .30
    clean_cost: float = .18
    bad_seconds: float = 1.0
    up_seconds: float = 60.0
    trial_seconds: float = 10.0
    trial_timeout_seconds: float = 30.0
    cooldown_seconds: float = 5.0
    up_backoff_seconds: float = 60.0
    crc_bad_fraction: float | None = None     # None: the break-even loss of one step down (measured, below)
    crc_min_frames: int = 4

    def __post_init__(self):
        values=(self.bad_cost,self.clean_cost,self.bad_seconds,self.up_seconds,
                self.trial_seconds,self.trial_timeout_seconds,self.cooldown_seconds,self.up_backoff_seconds)
        if (any(not math.isfinite(v) or v<=0 for v in values)
                or self.trial_timeout_seconds<=self.trial_seconds
                or self.clean_cost>=self.bad_cost
                or (self.crc_bad_fraction is not None and not 0<self.crc_bad_fraction<1)
                or self.crc_min_frames<1):
            raise ValueError('invalid automatic-rate configuration')


ANSWERS = 3                         # polls in a row the far end must answer after an echo step


class AutomaticRate:
    def __init__(self, control, config=None):
        self.control = control
        self.config = config or RatePolicyConfig()
        self.epoch = None
        self.cursor = None
        self.good_seconds = self.bad_seconds = 0.
        self.next_action = self.next_up = 0.
        self.up_backoff = self.config.up_backoff_seconds
        self.last_good = self.trial_from = None
        self.trial_clean = 0.
        self.trial_deadline = None
        self.history = deque(maxlen=32)
        self.requests = deque(maxlen=8)
        self._crc = (0, 0)
        self._crc_pending = [0, 0]
        self.reason = 'waiting for data'
        self.supports = None                # what the line supported over the current bad run
        self.epoch_at = None                # when the current data epoch (rate) began
        self.clean_at = None                # when the current clean run began
        self.clean_windows = 0
        self.up_supports = None             # the rate the next B1 can be expected to carry, by the clean run
        self._recent = deque(maxlen=UP_EVIDENCE_WINDOWS)    # (line NMSE, damaged frames) of the last windows
        self._read_after = None             # the last window from before the latest break: _forget_measure
        self._discarded = 0                 # symbols the monitor has thrown away (a hold, lost audio) in this epoch
        self._broken = None                 # the monitor whose line was interrupted before we first read it
        self.mode = 0
        self._restores = 0                  # receiver restores seen in this epoch (v34_rollback)
        self._fresh_look = True             # one per disturbance: see _receiver_restored
        self._steady = 0.                   # seconds without a poor window
        self._verify = None                 # the question to the far end after a restore: _far_end_lost
        self._wait_until = None             # when this disturbance's wait for the echo search ends: _echo_wait
        self._offer_wait = self.config.up_backoff_seconds   # steady time before the far end is offered more again: _offer_again
        self.net = NetRate()
        self._readings = deque(maxlen=NOISE_WINDOWS[1])     # line NMSE of the last windows at this rate
        self._noise = False                 # the line is noisy enough for the losses at this rate: _losses_cost
        self._requested_at = None
        self._now = 0.
        self._held = lambda: self._now < self.next_up       # asked by v34_rate_live, for an exchange the far end starts
        self._settled = None                # what the last look saw, if the next one can only find the same: _nothing_new

    def _receiver_restored(self, now, quality, counters, link):
        """The receiver was put back to its state from before an echo step: judge the line by what it does from here,
        not by the windows before. Once per disturbance, until the line has held for ``bad_seconds``, so that moves
        that mend nothing cannot put a retrain off by more than that."""
        restores = getattr(quality, 'restores', 0)
        if restores == self._restores:
            return False
        self._restores = restores
        self._drop_verify()
        self._ask_far_end(link)
        self._discarded = quality.discarded_symbols     # the restore's own cut, not a loss of audio
        self._forget_measure(self.control.core(self.control.engine()), interrupted=True)    # every time, unlike below
        self.trial_clean = 0.
        if not self._fresh_look:
            return False
        self._fresh_look = False
        self._reset_window(quality, counters)
        self.net.forgive()
        self.supports = self.clean_at = None
        self._record(now, 'receiver restored; judging the line afresh')
        return True

    def _ask_far_end(self, link, answers=ANSWERS):
        eng = self.control.engine()
        wait = eng.v42_verify_connection(link, eng.rx_bit_rate) if answers else None
        self._verify = None if wait is None else dict(epoch=self.epoch, engine=eng, link=link, wait=wait,
                                                      answers=answers, sent=None)

    def _drop_verify(self):
        """The stretch of reception a question to the far end belongs to has ended: forget it."""
        if self._verify is not None:
            self._verify['engine'].v42_cancel_verify(self._verify['link'])
            self._verify = None
        self._steady = 0.

    def _follow_verify(self, now, link):
        """Count the far end's answers; the time it has starts when the poll goes out."""
        v = self._verify
        if v is None:
            return
        state = (v['engine'].v42_verify_state(link) if v['link'] is link and v['epoch'] == self.epoch else None)
        if state is None:
            self._verify = None
        elif state == 'answered':
            self._ask_far_end(link, v['answers'] - 1)
        elif state == 'asked':
            v['sent'] = None
        elif v['sent'] is None:
            v['sent'] = now

    def _far_end_lost(self, now):
        """What moved our echo may have moved what the far end hears too, and then it has lost its frame alignment
        while we are well again. Ask it: no answer to a poll means it needs a new start signal, which the 11.6
        exchange gives in about a second, where waiting for it to notice took 5 to 20. One answer is not enough: a
        receiver that damages nearly every frame still lets a poll of a few octets through now and then. Asked only
        with new good windows of our own in hand: while we are bad, the trouble is ours."""
        v = self._verify
        if v is None or v['sent'] is None or now < v['sent'] + v['wait'] or self.bad_seconds or not self._steady:
            return False
        self._drop_verify()
        return self._request(now, 3, 'the far end does not answer after an echo step')

    def _echo_wait(self, now, core, nmse):
        """True while a retrain should wait for the canceller to find a moved echo (v34_rollback then restores the
        receiver, in a fraction of the time). Only when the canceller's own evidence says the echo left its place and
        could do this, and for no longer than half of what training took on this call -- a retrain costs at least
        that -- or twice the time the search should need. The first wait sets the moment it ends: neither a longer
        estimate nor lost audio in between moves it. Not again until the line has held (_fresh_look)."""
        from v34_rollback import enabled
        canceller = getattr(core, '_ec', None)
        if not enabled() or not self._fresh_look or canceller is None or nmse is None:
            return False
        need = canceller.time_to_find(self.bad_seconds, nmse)
        if need is None:
            return False
        if self._wait_until is None:
            limit = min(2 * need, self.config.bad_seconds + .5 * (getattr(canceller, 'trained_in', None) or 0.))
            self._wait_until = now + limit - self.bad_seconds
        if now >= self._wait_until:
            return False
        if self.reason != 'looking for a moved echo':
            self._record(now, 'waiting for the echo search', expected=round(need, 2),
                         until=round(self._wait_until, 2))
        self.reason = 'looking for a moved echo'
        return True

    def _record(self, now, event, **fields):
        self.history.append(dict(monotonic=now, event=event, **fields))

    def _reset_window(self, quality, counters):
        self.good_seconds = self.bad_seconds = 0.
        self.cursor = quality.windows[-1]['end_interval'] if quality and quality.windows else None
        self._crc = counters
        self._crc_pending = [0, 0]

    @staticmethod
    def _rates(engine):
        return (engine.bit_rate, engine.rx_bit_rate)

    def _measure(self, core, line, bad):
        """One more window: tell the engine what the last few say, for an exchange either side starts (v34_rate_live).
        The worst of them counts. A single good one asked for 33600 on a line whose other windows measured 31200, and
        whose B1 had failed there twice (Level 29, 2026-12-24)."""
        from v34_rate_live import DataMeasure
        self._recent.append((math.inf if line is None else line, bad))
        self._readings.append(self._recent[-1][0])
        if len(self._recent) == UP_EVIDENCE_WINDOWS:
            core._data_measure = DataMeasure(max(n for n, _ in self._recent), any(b for _, b in self._recent))

    def _forget_measure(self, core, *, interrupted=False, new=False):
        """Nothing read so far may count towards a step up, ours or the far end's: windows from before a break do not
        tell what the line does after it, and one good window more must not complete them. ``interrupted``: the line
        itself was, so the latest B1 is out of date as well; ``new``: a B1 was just read. Otherwise we only looked
        away for a while: B1 still counts if it is all there was. How long the line was bad before it was clean
        (``clean_at``) stays: a break does not make that longer. Windows the monitor already holds and we have not
        looked at are from before the break too; the poor ones among them still count as such."""
        from v34_rate_live import NOT_MEASURED
        windows = getattr((getattr(core, '_rx_state', None) or {}).get('quality'), 'windows', None)
        self._read_after = windows[-1]['end_interval'] if windows else None
        read = bool(self._recent) or getattr(core, '_data_measure', None) is not None
        self._recent.clear()
        if interrupted or new: self._readings.clear()       # nor do they explain what is damaged after it: _losses_cost
        self.clean_windows, self.up_supports = 0, None
        if core is not None:
            core._data_measure = NOT_MEASURED if interrupted or read and not new else None

    @staticmethod
    def _expected_rate(core, baud, supports):
        """The rate the B1 of an exchange now would carry; until there are windows enough to say, what this one supports."""
        data = getattr(core, '_data_measure', None)
        return supports if data is None else units_supported_by_b1(data.expected_b1(core), baud) * 2400

    @staticmethod
    def _retrain_left(engine):
        """Whether an exchange may fail: that costs a retrain. Without one it would end a call that works (Level 29,
        2026-12-24: a step up 1.2 s after the second retrain); the budget is renewed once the line has held."""
        ladder = getattr(engine, '_ladder', None)
        return ladder is None or ladder.retrain_left

    def _may_step_up(self, engine):
        """Whether a step up may be tried: only if B1 can be expected to carry one, and it may fail. Not while V.42 is
        still being set up: an exchange stops data for seconds, and the far end's detection timer (T400, 750 ms) does
        not wait for it. A far end can give V.42 up over that."""
        if getattr(engine, 'v42_mode', None) == 'detect':
            return False
        if self.up_supports is not None and self.up_supports < engine.rx_bit_rate + 2400:
            return False
        return self._retrain_left(engine)

    def _up_dwell(self):
        """How long a clean line must stay clean before we ask for more. With the decision measure: as long as
        the line was bad before it (from this rate's start to the first clean window) -- a line that was bad
        for X seconds can be bad again on that scale -- but at least UP_EVIDENCE_WINDOWS windows, and never
        more than ``up_seconds``, the outer limit. Without it, ``up_seconds`` of loaded traffic as before."""
        if self.up_supports is None or self.clean_at is None or self.epoch_at is None:
            return self.config.up_seconds
        if self.clean_windows < UP_EVIDENCE_WINDOWS:
            return math.inf
        return min(self.config.up_seconds, max(0.0, self.clean_at - self.epoch_at))

    @staticmethod
    def _rx_limit(core):
        """The highest receive rate the ladder may ask for: what the modem was configured to offer. A probe or
        TRN cap lowered our MP for that training only; after it the line is measured again in data mode, and
        the exchange restates the offer from that (v34_rate_live._offer_measured)."""
        from v34_rate_live import receive_ceiling
        role = 'call' if hasattr(core, 'mp_ans') else 'answer'
        return receive_ceiling(core, core._local_mp['max_a2c' if role == 'call' else 'max_c2a']) * 2400

    @staticmethod
    def _valid_rx(core, rate):
        """A receive rate our original MP and both directions' profiles allow."""
        role = 'call' if hasattr(core, 'mp_ans') else 'answer'
        p, tx, original = core.negotiated.rx, core.negotiated.tx, core._local_mp
        symmetric = not core.negotiated.asymmetric
        tx_key = 'max_c2a' if role == 'call' else 'max_a2c'
        tx_ok = (not symmetric or (rate <= original[tx_key] * 2400 and supported(rate, tx.baud, tx.shaping)))
        return bool(original['mask'] & (1 << (rate // 2400 - 1))) and supported(rate, p.baud, p.shaping) and tx_ok

    def _next_rx(self, core, direction, limit=None):
        """The next valid receive rate up (+1) or down (-1) from where we receive now. With ``limit``: going
        down, the first valid rate at or below it; going up, the highest valid rate up to it."""
        here, top = core.negotiated.rx.rate, self._rx_limit(core)
        if direction > 0:
            # Avoid initiating a trial the latest peer MP cannot grant.
            # The core replaces this offer on successful exchanges. Do not
            # pin a training-time cap or restrict peer-initiated changes.
            caller = hasattr(core, 'mp_ans')
            peer = (core.mp_ans if caller else getattr(core, 'mp_call', None)) or {}
            cap = peer.get('max_a2c' if caller else 'max_c2a', 14)
            if not core.negotiated.asymmetric:
                cap = min(cap, peer.get('max_c2a' if caller else 'max_a2c', 14))
            top = min(top, cap * 2400)
            mask = peer.get('mask', 0x3fff)
            found = None
            rate = here + 2400
            while rate <= (top if limit is None else min(top, limit)):
                if mask & (1 << (rate // 2400 - 1)) and self._valid_rx(core, rate):
                    found = rate
                    if limit is None:
                        break
                rate += 2400
            return found
        rate = here - 2400
        if limit is not None:
            rate = min(rate, int(limit) // 2400 * 2400)
        while 2400 <= rate <= top:
            if self._valid_rx(core, rate):
                return rate
            rate -= 2400
        return None

    def _loss_worth_a_step(self, core, engine):
        """The received-frame loss at which one step down carries more data: the step costs 1 - next/current of
        the rate (7 % at 33600, 17 % at 14400); losing more frames than that costs more. LAPM's go-back-N
        resends what followed each bad frame too, so the true cost of a loss is higher still: this errs towards
        staying. Without a lower rate the retrain path decides instead."""
        if self.config.crc_bad_fraction is not None:
            return self.config.crc_bad_fraction
        rate = engine.rx_bit_rate
        lower = self._next_rx(core, -1)
        if not rate or lower is None:
            return 1.0
        return 1.0 - lower / rate

    def _losses_cost(self, now, eng, core, link, damaged):
        """Step down when the losses at this rate cost more than the next one down would. Only where the line reads
        noisy enough to explain them: clicks and lost audio damage as many frames at a lower rate, and an exchange
        they hit costs a retrain, so there it stays with the slower rule for lines that damage nearly every frame
        (_loss_worth_a_step). So it does without a retrain left: a few per cent are not worth the call.
        The middle one of the readings, as a click spoils a few and noise all of them. True: asked for a change."""
        trip = link_round_trip(core, link)
        lower = self._next_rx(core, -1) if trip and self.mode == 2 and self._retrain_left(eng) else None
        self._noise = False
        if lower is None:
            self.net.pause()
            return False
        if self._wait_until is not None and now < self._wait_until:
            self.net.excuse(now + trip)                     # a moved echo is being looked for: not the rate's doing
        costly = self.net.look(now, damaged, trip, lower)
        if len(self._readings) < NOISE_WINDOWS[0]:
            return False                                    # not known (again) yet: what is lost counts if it is noisy
        self._noise = noise_damages_frames(sorted(self._readings)[len(self._readings) // 2], eng.rx_bit_rate,
                                           core.negotiated.rx.baud)
        if not self._noise:
            self.net.forgive()
            return False
        if not costly or now < self.next_action:
            return False
        reason = 'losses cost more than the next rate down'
        self._record(now, 'losses outweigh the rate', rate=self.net.rate, seconds=round(self.net.seconds, 2),
                     lost=round(self.net.lost, 2), round_trip=round(trip, 3))
        if not self._request(now, 4, reason, self._pair(core, eng, lower)):
            return False
        self.trial_from = None
        self._backoff(now, reason)      # the line reads well enough for this rate, so it would soon be asked for again
        return True

    @staticmethod
    def _pair(core, engine, rx):
        return (engine.bit_rate,rx) if core.negotiated.asymmetric else (rx,rx)

    def _evidence(self, core, event, **fields):
        if core is None:
            return
        from v34_evidence import emit
        emit(core, event, 'rx', **fields)

    def _request(self, now, parameter, reason, rates=None):
        # At most eight requests per five minutes, including refusals. Bounded
        # history, but no lifetime cap that disables a long-lived modem.
        while self.requests and now-self.requests[0]>=300:
            self.requests.popleft()
        if len(self.requests)==8:
            self.next_action=max(self.next_action,self.requests[0]+300)
            self.reason='request frequency limit'
            return False
        self.requests.append(now)
        accepted=self.control.request(parameter,origin='automatic',rates=rates)
        eng=self.control.engine()
        self._evidence(self.control.core(eng) if eng is not None else None,'auto-rate-request',now=now,
                       parameter=parameter,reason=reason,rates=list(rates) if rates else None,
                       accepted=bool(accepted),bad_seconds=round(self.bad_seconds,4),policy_supports=self.supports)
        ladder=getattr(self.control.engine(),'_ladder',None)
        if ladder is not None:
            ladder.record('retrain' if parameter==1 else 'renegotiate',reason,now,
                          rates=list(rates) if rates else None,accepted=bool(accepted),origin='automatic')
        self._record(now,'request' if accepted else 'refused',parameter=parameter,
                     reason=reason,rates=list(rates) if rates else None)
        self.good_seconds=self.bad_seconds=0.
        self._crc_pending=[0,0]
        self.next_action=now+(self.config.cooldown_seconds if accepted else 30.)
        self._requested_at=now if accepted else None
        return accepted

    def _offer_again(self, now, eng, core):
        """The last retrain held our transmit offer down, as the far end asks for rate changes and gives up before our
        answer can reach it (v34_rate_live.transmit_offer_after). Once the line has held, ask ourselves and offer all
        we can send: its answer says what it wants. Each time half as often, as it may end the same way."""
        if (getattr(eng, '_tx_offer_limit', None) is None or now < self.next_action or self._steady < self._offer_wait
                or not core.negotiated.asymmetric or not self._retrain_left(eng)
                or getattr(eng, 'v42_mode', None) in ('detect', 'recovering')):
            return False
        caller, p = hasattr(core, 'mp_ans'), core.negotiated.tx
        own, peer = core._local_mp, (core.mp_ans if caller else core.mp_call) or {}
        mask = own['mask'] & peer.get('mask', 0x3fff)
        top = max((n for n in range(1, own['max_c2a' if caller else 'max_a2c'] + 1)
                   if mask & (1 << (n - 1)) and supported(n * 2400, p.baud, peer.get('shaping', 0))), default=0) * 2400
        if top <= max(eng.bit_rate, 2400 * eng._tx_offer_limit):        # only an offer above the limit can end it
            return False
        if not self._request(now, 5, 'offer the far end our full transmit rate again', (top, eng.rx_bit_rate)):
            return False
        self._offer_wait = min(600., 2 * self._offer_wait)
        return True

    def _backoff(self, now, reason):
        self.next_up=now+self.up_backoff
        self._record(now,'up-backoff',seconds=self.up_backoff,reason=reason)
        self.up_backoff=min(600.,2*self.up_backoff)

    def _nothing_new(self, active, mode, transport_ok):
        """Whether a look now would find what the last one did, and that asked for nothing: the same engine in data
        mode, no window finished, no frame damaged and no time running out. Most looks are like that, one for every
        packet, and a whole one takes as long as the rest of the main loop's checks together."""
        eng, core, was, *seen = self._settled
        if mode != was or self.control.pending is not None or self.control.engine() is not eng:
            return False
        if core is None:
            return self.control.core(eng) is None
        quality, link, rate, guard, window, discarded, damaged = seen
        if not (active and transport_ok and self.control.core(eng) is core
                and (getattr(core, '_rx_state', None) or {}).get('quality') is quality
                and quality.windows[-1] is window and quality.discarded_symbols == discarded
                and getattr(quality, 'restores', 0) == self._restores and not quality.invalid_batches
                and getattr(eng, '_v42', None) is link and link.stats.get('hdlc_bad', 0) == damaged
                and getattr(core, '_connected_rate', None) is rate and getattr(rate, 'exchange', None) is None
                and getattr(eng, 'connected', False) and not getattr(eng, '_retraining', False)
                and getattr(getattr(getattr(core, '_p4rcv', None), 'eq', None), '_input_guard', None) is guard
                and not getattr(guard, 'holding', False) and self._retrain_left(eng)):
            return False
        good = link.stats.get('hdlc_good', 0)
        if good != self._crc[0]:                        # only counted, for when a window has finished
            self._crc_pending[0] += max(0, good - self._crc[0])
            self._crc = good, damaged
        return True

    def tick(self, *, active, mode=2, loaded=False, transport_ok=True, now=None):
        """Called by the serial/receive owner, never by the TX thread.

        ``loaded`` is real application activity/queued traffic, not expected
        bytes. ``transport_ok`` is continuity evidence, never impairment truth.
        Return automatic completion only; leave host transactions to the DCE.
        """
        now=time.monotonic() if now is None else now
        if self._settled is not None and self._nothing_new(active,mode,transport_ok):
            self._now=now
            self.net.idle(now)
            return None
        self._settled=None
        self.mode=mode;self._now=now
        core=self.control.core(self.control.engine())
        if core is not None:core._rate_held=self._held
        if mode!=2:self.trial_from=None
        pending=self.control.pending
        if pending is not None:
            if pending[-1].get('origin')!='automatic':
                self.reason='host control active'
                if self.trial_from is not None:
                    self._record(now,'upward trial cancelled by host control')
                    self.trial_from=None
                self.good_seconds=self.bad_seconds=0.
                self._forget_measure(self.control.core(self.control.engine()))
                return None
            result=self.control.poll()
            if result is None:
                self.reason='automatic exchange active'
                return None
            self._record(now,'completed',status=result['status'],
                         tx_rate=result['tx_rate'],rx_rate=result['rx_rate'])
            if result['status']=='rate-exchanged' and self._requested_at is not None:
                self.net.exchange_seconds=now-self._requested_at
            if self.trial_from is not None:
                if (result['status']!='rate-exchanged'
                        or result['rx_rate']<=self.trial_from[1]):
                    self._backoff(now,'upward trial declined or fell back to retrain')
                    self.trial_from=None
                else:
                    self.trial_clean=0.
                    self.trial_deadline=now+self.config.trial_timeout_seconds
            self.next_action=max(self.next_action,now+self.config.cooldown_seconds)
            if (result.get('qualification') or {}).get('started_with_errors'):
                self.next_action=now                    # B1 had errors: if the rate is too much, do not wait to say so
            return result
        eng=self.control.engine()
        core=self.control.core(eng)
        state=getattr(core,'_rx_state',None) or {}
        quality=state.get('quality')
        link=getattr(eng,'_v42',None)
        stats=getattr(link,'stats',{})
        counters=(stats.get('hdlc_good',0),stats.get('hdlc_bad',0))
        rate=getattr(core,'_connected_rate',None)
        guard=getattr(getattr(getattr(core,'_p4rcv',None),'eq',None),'_input_guard',None)
        if (not active or mode not in (1,2) or core is None or quality is None
                or not getattr(eng,'connected',False) or getattr(eng,'_retraining',False)
                or getattr(rate,'exchange',None) is not None or getattr(guard,'holding',False)
                or not transport_ok or quality.invalid_batches):
            if mode==0:self.trial_from=None
            self._drop_verify()
            self.net.pause()
            self.reason='suspended'
            self._reset_window(quality,counters)
            interrupted=(mode in (1,2) and quality is not None
                         and bool(getattr(guard,'holding',False) or not transport_ok or quality.invalid_batches))
            self._forget_measure(core,interrupted=interrupted)
            if interrupted:self._broken=quality
            if core is None:self._settled=(eng,None,mode)       # not a V.34 engine: no rate to look after
            return None
        token=(id(core),id(quality))
        if token!=self.epoch:
            self.epoch=token
            if self.trial_from is not None and eng.rx_bit_rate<=self.trial_from[1]:
                self._backoff(now,'peer changed rate during upward trial')
                self.trial_from=None
            self._reset_window(quality,counters)
            broken=self._broken is quality or bool(quality.discarded_symbols)
            self._forget_measure(core,new=True,interrupted=broken)
            self._broken=None;self._discarded=quality.discarded_symbols
            self.epoch_at=now;self.clean_at=None;self.clean_windows=0
            self._restores=getattr(quality,'restores',0);self._fresh_look=True;self._steady=0.
            self._wait_until=None;self._drop_verify()
            self.net.moved(eng.rx_bit_rate)
            self.net.excuse(now+(link_round_trip(core,link) or 0.))     # frames the exchange itself damaged
            self.reason='new data epoch'
            return None
        if (mode==2 and self.trial_from is not None and self.trial_deadline is not None
                and now>=max(self.trial_deadline,self.next_action)):
            self._backoff(now,'upward trial not qualified before deadline')
            if self._request(now,4,'unqualified upward trial deadline',self.trial_from):
                self.trial_from=None
            return None
        if self._receiver_restored(now,quality,counters,link):
            self.reason='receiver restored'
            return None
        # A hold/discard can occur and end between polls. Do not interpret the
        # windows on opposite sides as one persistent clean or bad interval.
        if self._discarded!=quality.discarded_symbols:
            self._discarded=quality.discarded_symbols
            self.good_seconds=self.bad_seconds=0.
            if quality.windows:self.cursor=quality.windows[-1]['end_interval']      # those are of the other side
            self._forget_measure(core,interrupted=True)
            self._drop_verify()
            self.net.excuse(now+(link_round_trip(core,link) or 0.))     # frames lost with the audio
        # Preserve bad-frame evidence between the much shorter DCE polls and
        # physical windows; counters can reset on a new retained-link instance.
        for i,value in enumerate(counters):
            self._crc_pending[i]+=max(0,value-self._crc[i])
        damaged=max(0,counters[1]-self._crc[1])
        self._crc=counters
        if self._losses_cost(now,eng,core,link,damaged):return None
        fresh=[]
        for row in reversed(quality.windows):                  # nearly always none is new
            if self.cursor is not None and row['end_interval']<=self.cursor:break
            fresh.insert(0,row)
        self._follow_verify(now,link)
        if not fresh:
            if (quality.windows and link is not None and self.net.counting and not self.net.excess
                    and self.trial_from is self._verify is self._wait_until is None):
                self._settled=(eng,core,mode,quality,link,rate,guard,quality.windows[-1],quality.discarded_symbols,
                               counters[1])
            return None
        self.cursor=fresh[-1]['end_interval']
        if now<self.next_action:
            self._drop_verify()
            self._reset_window(quality,counters)
            self._forget_measure(core)
            self.reason='cooldown'
            return None
        good,bad=self._crc_pending;self._crc_pending=[0,0]
        crc_bad=(bad>0 and good+bad>=self.config.crc_min_frames
                 and bad/(good+bad)>=self._loss_worth_a_step(core,eng))
        # One judge at a time: what noise damages is weighed in _losses_cost. In a trial it counts here too, as there is
        # a rate to return to at once.
        lossy=crc_bad and (self.trial_from is not None or not self._noise)
        physical=not (quality.profile['nonlinear'] or quality.profile['precoded'])
        baud=quality.profile['baud']
        waiting=False
        for row in fresh:
            seconds=row['symbols']/baud
            nmse=row.get('decision_nmse')
            line=unfolded_nmse(nmse,row.get('decision_ceiling'))
            measurable=line is not None
            supports=units_supported_by_b1(line if measurable else nmse,baud)*2400 if nmse is not None else None
            measurable=measurable and bool(supports)
            before=self._read_after is not None and row['end_interval']<=self._read_after
            if nmse is not None and not before:self._measure(core,line if measurable else None,bad>0)
            if nmse is not None:
                poor=supports<eng.rx_bit_rate or lossy
                clean=measurable and supports>=eng.rx_bit_rate+2400 and bad==0
            else:
                poor=(physical and row['path_cost_per_symbol']>=self.config.bad_cost) or lossy
                clean=(physical and row['path_cost_per_symbol']<=self.config.clean_cost and bad==0)
            if poor and nmse is not None:
                # the latest: a drop's first window is still partly clean; 0 = beyond what we can measure
                self.supports=supports if measurable else 0
            elif not poor:
                self.supports=None
            self.bad_seconds=self.bad_seconds+seconds if poor else 0.
            self._steady=0. if poor or crc_bad else self._steady+seconds
            if self._steady>=self.config.bad_seconds:self._fresh_look=True;self._wait_until=None
            # The decision NMSE is measured on every data symbol, idle or not; only the path cost needed
            # traffic to mean anything.
            evident=clean and (loaded or measurable)
            self.good_seconds=self.good_seconds+seconds if evident and not before else 0.
            if evident and before:pass                          # says nothing of the line since
            elif evident:
                if self.clean_at is None:self.clean_at=now
                self.clean_windows+=1
                self.up_supports=self._expected_rate(core,baud,supports) if measurable else None
            else:
                self.clean_at=None;self.clean_windows=0;self.up_supports=None
            if self.trial_from is not None:
                # A trial qualifies while the new rate holds -- the line carries it -- not only while it would
                # carry a step more (at the top rate there is none). Without the measure, clean as before.
                holding=(measurable and not poor and bad==0) if nmse is not None else (clean and loaded)
                if not holding:self.trial_clean=0.
                elif not before:self.trial_clean+=seconds
            # Evidence for every window the policy reads (Party Bowl Telnyx 2026-12-12: a retrain on "line worse
            # than this constellation measures" 4 s after LAPM, with clean frames and no retained epoch-0 windows).
            # An unmeasurable window has no supported rate: the raw-NMSE estimate is kept apart from it.
            self._evidence(core,'auto-rate-window',now=now,mode=mode,loaded=bool(loaded),
                tx_rate=eng.bit_rate,rx_rate=eng.rx_bit_rate,end_interval=row.get('end_interval'),
                symbols=row['symbols'],decision_nmse=nmse,decision_ceiling=row.get('decision_ceiling'),
                unfolded_nmse=line,measurable=bool(measurable),
                supported_rate=supports if measurable else None,
                raw_estimate_rate=None if measurable else supports,
                path_cost_per_symbol=row.get('path_cost_per_symbol'),hdlc_good=good,hdlc_bad=bad,
                crc_bad=bool(crc_bad),poor=bool(poor),clean=bool(clean),
                bad_seconds=round(self.bad_seconds,4),good_seconds=round(self.good_seconds,4),
                expected_rate=self.up_supports,b1_shortfall=round(getattr(core,'_b1_shortfall',1.0),3),
                policy_supports=self.supports,trial=self.trial_from is not None)
            if self.bad_seconds>=self.config.bad_seconds:
                if self.trial_from is None and self._echo_wait(now,core,nmse):
                    waiting=True
                    continue
                self.reason='persistent degradation'
                if mode==1:
                    self._request(now,1,self.reason)
                elif self.trial_from is not None:
                    restore=self.trial_from
                    self._backoff(now,'upward trial degraded')
                    if self._request(now,4,'restore last good rate',restore):self.trial_from=None
                elif self.supports==0:
                    self._request(now,1,'line worse than this constellation measures; retrain')
                else:
                    rx=self._next_rx(core,-1,self.supports)
                    if rx is None:self._request(now,1,'minimum supported rate; retrain')
                    else:self._request(now,4,self.reason,self._pair(core,eng,rx))
                return None
        if self._far_end_lost(now):return None
        if self.trial_from is not None and self.trial_clean>=self.config.trial_seconds:
            self.last_good=self._rates(eng);self.trial_from=None
            self.up_backoff=self.config.up_backoff_seconds
            self._record(now,'upward trial qualified',rates=list(self.last_good))
        if self.trial_from is None and self.good_seconds>=self._up_dwell():
            self.last_good=self._rates(eng)
            rx=(self._next_rx(core,1,self.up_supports) if mode==2 and now>=self.next_up
                and self._may_step_up(eng) else None)
            if rx is not None:
                prior=self.last_good
                if self._request(now,5,'sustained clean interval',self._pair(core,eng,rx)):
                    self.trial_from=prior;self.trial_clean=0.
        if self.trial_from is None and mode==2 and self.control.pending is None and self._offer_again(now,eng,core):return None
        if not waiting:self.reason='monitoring'
        return None

    def report(self):
        return dict(experimental=True,mode=self.mode,reason=self.reason,good_seconds=self.good_seconds,
                    bad_seconds=self.bad_seconds,last_good=self.last_good,
                    trial_from=self.trial_from,next_up_monotonic=self.next_up,
                    trial_deadline_monotonic=self.trial_deadline,
                    net=dict(rate=self.net.rate,seconds=self.net.seconds,seconds_lost=self.net.lost,
                             excess_seconds=self.net.excess,losses_from_noise=self._noise),
                    nonlinear_or_precoded_physical_policy_qualified=False,
                    history=list(self.history),config=dict(self.config.__dict__))
