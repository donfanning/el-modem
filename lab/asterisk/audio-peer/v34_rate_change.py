"""Symbol-domain V.34 section 11.6 exchange; not yet attached to the live DCE.

The frontend must detect S/S-bar, supply normalized four-point rotation indices
after S-bar, and acknowledge units only after their final symbol is transmitted.
It must qualify the new received B1 before calling receive_b1(). No application
or link-layer queues are owned or reset here.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math
import threading
import time

import numpy as np

import v34_data
import v34_mp
import v34_negotiation
import v34_tx as tx


# Computed (linear, average) power pairs, kept here rather than relied on through DataTx's LRU: a "warm" flag that
# outlives an evicted LRU entry would make B1 compute synchronously on the transmit thread again. Reads
# are a dict lookup; writers only add complete pairs. Bounded, oldest dropped.
_EXACT_POWER: dict = {}            # _profile_key -> (linear, average) for the precoded profile
_ZERO_POWER: dict = {}             # (rate, baud, shaping, nonlinear, trellis) -> precoder-free (linear, average)
_POWER_KEEP = 256


def _remember(table, key, pair):
    table[key] = (float(pair[0]), float(pair[1]))
    while len(table) > _POWER_KEEP:
        table.pop(next(iter(table)))


def zero_precoder_power(rate, baud, shaping, nonlinear, trellis, frames=None):
    """(linear, average) data-mode power for a profile without precoding. The precoder barely moves it: four very
    different live Astound precoders at 31200 gave 506.6-508.6 (within 0.4 %, 0.02 dB), so it is a sound transmit
    scale for B1 when the exact estimate for a new precoder is not ready. Cached per profile."""
    lin = v34_data.DataTx._estimate_power(rate, baud, shaping, None, trellis=trellis, estimate_frames=frames)
    avg = (v34_data.DataTx._estimate_power(rate, baud, shaping, None, nonlinear=True, linear_power=lin,
                                           trellis=trellis, estimate_frames=frames) if nonlinear else lin)
    return lin, avg


WARM_CPU_SHARE = 0.1
"""Most of one core this background warm-up may take. It is pure Python under the GIL: run flat out at data start
it took about 1.2 s of CPU on a 2015 i5 and held the receive drain and the sender off long enough to put the
receiver 1.3-1.7 s behind while V.42 established (TuxedoCat and Empire, 2026-12-14: XID/SABME retransmitted past
T401, then FRMR or DISC). Paced by its own measured cost, so it adapts to the machine."""


def _sliced_zero_precoder_power(rate, baud, shaping, nonlinear, trellis, pause):
    """zero_precoder_power computed one frame at a time, calling ``pause(seconds_of_work)`` after each frame. The
    same fixed-seed simulation and frame count, so the result is identical to the one-shot estimate."""
    frames = v34_data._power_estimate_frames(rate, baud)
    lin = v34_data._shipped_power(rate, baud, shaping, False, 1.0, trellis, frames)
    if lin is not None:
        avg = v34_data._shipped_power(rate, baud, shaping, True, lin, trellis, frames) if nonlinear else lin
        if avg is not None:
            return lin, avg
    zero = (0j, 0j, 0j)

    def run(job):
        for _ in range(frames):
            started = time.thread_time()               # this thread's CPU, not wall time (preemption is not work)
            job.advance(1)
            pause(time.thread_time() - started)
        return job.power

    lin = run(v34_data._PowerEstimateAccumulator(rate, baud, shaping, zero, False, 1.0, trellis))
    avg = (run(v34_data._PowerEstimateAccumulator(rate, baud, shaping, zero, True, lin, trellis))
           if nonlinear else lin)
    return lin, avg


def warm_zero_precoder_powers(baud, shaping, nonlinear, trellis, rates, share=None):
    """Fill the precoder-free estimates for every rate at this symbol rate in the background, so a connected exchange
    to any of them can build B1 without simulating on the transmit thread. Paced to ``share`` of a core (default
    WARM_CPU_SHARE): after each frame of work it sleeps for the work time scaled to that share. A rate not yet warm
    when an exchange needs it falls back to the quick estimate, as before."""
    share = WARM_CPU_SHARE if share is None else float(share)
    if not 0.0 < share <= 1.0:
        raise ValueError('warm-up CPU share must be in (0, 1]')

    def pause(work):
        if share < 1.0:
            time.sleep(work * (1.0 - share) / share)

    def run():
        for rate in rates:
            key = (rate, baud, bool(shaping), bool(nonlinear), trellis)
            if key in _ZERO_POWER:
                continue
            try:
                _remember(_ZERO_POWER, key,
                          _sliced_zero_precoder_power(rate, baud, shaping, nonlinear, trellis, pause))
            except Exception:  # noqa: BLE001 - an unwarmed rate only falls back to the quick estimate
                pass
    thread = threading.Thread(target=run, name='v34-rate-warm-zero', daemon=True)
    thread.start()
    return thread


class MPScanner:
    """Bounded streaming differential decoder/descrambler and CRC MP scanner.

    TRN need not have a known length. Treating TRN as differential data corrupts
    its decoded bits and the first 23 MP bits; repeated MP self-synchronizes.
    Global quarter-turn ambiguity also washes out after 23 bits. E detection
    requires a valid MP and the caller's explicit acknowledgement permission.
    Offsets count bits from the first supplied post-S-bar symbol.
    """
    def __init__(self, peer_role):
        if peer_role not in ('call', 'answer'):
            raise ValueError('invalid peer role')
        self.tap = 18 if peer_role == 'call' else 5
        self.history = deque([0] * 23, maxlen=23)
        self.buffer = deque()
        self.previous = 0
        self.bits = 0
        self.start = 0
        self.have_mp = False
        self.e_end = None

    def feed_rotation(self, rotation, *, allow_e=False):
        if rotation not in (0, 1, 2, 3):
            raise ValueError('rotation must be 0..3')
        if self.e_end is not None:
            return []
        delta = (rotation - self.previous) % 4
        self.previous = rotation
        events = []
        for raw in (delta & 1, delta >> 1):
            bit = raw ^ self.history[self.tap - 1] ^ self.history[22]
            self.history.appendleft(raw)
            self.buffer.append(bit)
            self.bits += 1
            events.extend(self._scan(allow_e))
        return events

    def _drop(self, n):
        for _ in range(n):
            self.buffer.popleft()
        self.start += n

    def _scan(self, allow_e):
        events = []
        while len(self.buffer) >= 20:
            b = list(self.buffer)
            if b[:18] == [1] * 17 + [0]:
                n = 188 if b[18] else 88
                if len(b) < n:
                    break
                mp = v34_mp.parse_mp(b[:n])
                if mp is not None:
                    events.append(dict(kind='mp', start=self.start,
                                       end=self.start + n, mp=mp))
                    self.have_mp = True
                    self._drop(n)
                    continue
            if allow_e and self.have_mp and b[:20] == [1] * 20:
                self.e_end = self.start + 20
                events.append(dict(kind='e', start=self.start, end=self.e_end))
                self._drop(20)
                break
            self._drop(1)
        return events


@dataclass(frozen=True)
class TransmitUnit:
    kind: str
    symbols: np.ndarray


class RateExchange:
    """Unit-level duplex exchange with explicit physical completion barriers.

    next_unit() reserves whole units for pulse-shaper lookahead; transmitted()
    commits them in wire order. Queued MP' does not satisfy the acknowledgement
    barrier prematurely. At most 32 units can be outstanding. Time is
    supplied by the frontend in seconds on its PCM clock, not by wall time.
    The frontend still owns S detection, sampling, B1 qualification and fallback.
    """
    TRN_CHUNK = 128                # responder TRN extension, symbols per unit

    def __init__(self, local, previous_peer, *, role, initiating, tx_baud,
                 rx_baud, tx_carrier=0., rx_carrier=0., rtd=0., cme=False,
                 trn_symbols=1024):
        if role not in ('call', 'answer') or not math.isfinite(rtd) or rtd < 0:
            raise ValueError('invalid role or round trip delay')
        if not isinstance(trn_symbols, int) or not 0 < trn_symbols <= (2 + (rtd if initiating else 0)) * tx_baud:
            raise ValueError('transmitted TRN must be positive and within section 11.6 limit')
        self.role, self.initiating = role, bool(initiating)
        self.local = deepcopy(local)
        self.previous_peer = deepcopy(previous_peer)
        self.params = (tx_baud, rx_baud, tx_carrier, rx_carrier)
        # Validate supported offers before putting anything on the wire.
        v34_negotiation.resolve(self.local, self.previous_peer, role, *self.params)
        self.timeout = 30. if cme else 2.5 + (2 if initiating else 3) * rtd
        self.trn, self.sc = tx.trn_symbols(trn_symbols, role, constellation=4)
        # Responder TRN continues until the peer's first MP has decoded -- the peer has then finished its own TRN -- so
        # it trains on us for at least as long as it trained itself; at most the 2000 ms 11.6.1.2.2 allows. With a
        # fixed 1024 symbols (0.3 s) Astound acknowledged none of our CRC-good MPs in three exchanges, and the
        # precoder it derived from our TRN was 4-50x larger than in the exchanges it completed.
        self.trn_queued = len(self.trn)
        self.trn_limit = int(2.0 * tx_baud)
        self.z = tx.trn_last_rotation(self.trn, 4)
        self.scanner = MPScanner('answer' if role == 'call' else 'call')
        self.peer = None
        self.negotiated = None
        self.peer_prime = self.peer_e = self.prime_sent = False
        self.tx_ready = False
        # An initiator continues receiving old data until the peer sends S.
        # A responder is constructed only after S has already been detected.
        self.rx_clamped = not self.initiating
        self.s_received = not self.initiating
        self.failed = None
        # V.34 11.7: a CRC-valid MP requesting zero for both data signalling rates is a cleardown, not a rate offer.
        # So is one whose rate mask permits no rate at all: nothing can be negotiated with it, now or after a retrain.
        self.cleardown = False
        self.cleardown_brief = False     # by the mask alone: no zero/zero MP' is promised, ours ends the call
        self.transition_at = None
        self.stage = 's'
        self.pending = deque()
        self.data_tx = self.data_sc = None

    @staticmethod
    def _coding(mp):
        return {k: v for k, v in mp.items() if k not in ('ack', 'type')}

    def feed_rotation(self, rotation):
        if self.failed:
            return []
        if not self.s_received:
            raise RuntimeError('post-S-bar symbols supplied before detecting peer S')
        # No E is expected during a cleardown (11.7 ends at MP'), so none is scanned for (Codex 1554).
        events = self.scanner.feed_rotation(rotation, allow_e=self.prime_sent and not self.cleardown)
        for event in events:
            if event['kind'] == 'mp':
                peer = deepcopy(event['mp'])
                # Type 0 leaves the previous precoding coefficients unaffected.
                if peer['type'] == 0:
                    peer['precoder'] = deepcopy(self.previous_peer.get('precoder', [0] * 6))
                zero = peer.get('max_c2a') == 0 and peer.get('max_a2c') == 0
                if zero or peer.get('mask') == 0:
                    # 11.7.2.2-3: answer with MP, then MP'; terminate once the peer's zero/zero MP' has arrived and
                    # our own MP' is out. A single zero rate stays a failure. Two boards said it with an empty mask
                    # (2026-12-26: End of the Line 13/0, Basement 15/15) and were gone a second later: we took it for
                    # a fault, retrained, and NO CARRIER came 15 s late.
                    if not self.cleardown:
                        # An MP' acknowledged before the cleardown is not the zero/zero MP' 11.7.2.3 waits for.
                        self.cleardown = True
                        self.peer_prime = False
                    self.cleardown_brief = not zero
                    self.peer = peer
                    self.peer_prime |= bool(peer['ack'])
                    self._finish_cleardown()
                    continue
                if self.cleardown:
                    continue                    # cleardown in progress: the peer's MP stays zero/zero
                if self.peer is not None and self._coding(peer) != self._coding(self.peer):
                    self.failed = 'peer changed coding fields during exchange'
                    break
                try:
                    negotiated = v34_negotiation.resolve(self.local, peer, self.role, *self.params)
                except ValueError as exc:
                    self.failed = str(exc)
                    break
                self.peer, self.negotiated = peer, negotiated
                self.peer_prime |= bool(peer['ack'])
                self._warm_data_tx()
            elif not self.cleardown:
                self.peer_e = True
        return events

    CLEARDOWN = 'peer cleared down (V.34 11.7)'

    def _finish_cleardown(self):
        if self.cleardown and (self.peer_prime or self.cleardown_brief) and self.prime_sent and not self.failed:
            self.failed = self.CLEARDOWN

    def _profile_key(self):
        p = self.negotiated.tx
        return (p.rate, p.baud, bool(p.shaping), tuple(p.precoder), bool(p.nonlinear), p.trellis)

    def _warm_data_tx(self):
        """Compute the negotiated transmit profile's power estimate off the transmit thread, as soon as the peer's MP
        fixes it. DataTx simulates random data through the mapper for that estimate (cached per profile); built cold at
        B1 inside the transmit fill it took ~100 ms with a new Type 1 precoder, and the TX packet stream showed a
        155-160 ms hole right across our final MP', E and B1 in both live Astound exchanges that the peer then rejected
        (2026-11-25). B1 still builds its own fresh DataTx; this only makes that a cache hit. If the
        warm-up has not finished, B1 builds as before -- the transmit path never waits for it."""
        key = self._profile_key()
        if getattr(self, '_warm_key', None) == key:
            return
        self._warm_key = key
        p = self.negotiated.tx

        def warm():
            try:
                t = v34_data.DataTx(p.rate, p.baud, expanded=p.shaping,
                                    precoder=v34_data.precoder_from_mp(p.precoder), nonlinear=p.nonlinear,
                                    trellis=p.trellis)
                _remember(_EXACT_POWER, key, (t._linear_power, t.avg_power))
            except Exception:  # noqa: BLE001 - a failed warm-up only means B1 uses the precoder-free scale
                pass
        threading.Thread(target=warm, name='v34-rate-warm', daemon=True).start()

    def receive_s(self):
        self.s_received = True
        self.rx_clamped = True

    def next_unit(self):
        if self.failed or self.stage == 'data':
            return None
        if len(self.pending) >= 32:
            raise RuntimeError('transmit lookahead limit exceeded')
        if self.stage == 's':
            unit = TransmitUnit('s', tx.s_signal(128))
        elif self.stage == 'sbar':
            unit = TransmitUnit('sbar', tx.s_signal(16, True))
        elif self.stage == 'trn_more':
            count = min(self.TRN_CHUNK, self.trn_limit - self.trn_queued)
            symbols, self.sc = tx.trn_symbols(count, self.role, constellation=4, scrambler=self.sc)
            self.z = tx.trn_last_rotation(symbols, 4)
            self.trn_queued += count
            unit = TransmitUnit('trn', symbols)
        elif self.stage == 'trn':
            unit = TransmitUnit('trn', self.trn.copy())
        elif self.stage == 'b1':
            p = self.negotiated.tx
            started = time.perf_counter()
            # B1 follows the peer's first MP within a few MP frames, too soon for the exact estimate of its new
            # precoder (40+40 simulated frames: ~50 ms quiet, ~200 ms in a live call, and the transmit thread waited
            # for it -- 196-217 ms holes in our TX stream, live Astound 2026-11-25). Use it when it is ready; otherwise
            # the precoder-free scale, warmed per call (within 0.4 %), or a 4-frame quick one (within ~1 %).
            power = _EXACT_POWER.get(self._profile_key())
            self.b1_power_source = 'exact'
            if power is None:
                power = _ZERO_POWER.get((p.rate, p.baud, bool(p.shaping), bool(p.nonlinear), p.trellis))
                self.b1_power_source = 'precoder-free'
            if power is None:
                power = zero_precoder_power(p.rate, p.baud, p.shaping, p.nonlinear, p.trellis, frames=4)
                self.b1_power_source = 'quick'
            self.data_tx = v34_data.DataTx(p.rate, p.baud, expanded=p.shaping,
                precoder=v34_data.precoder_from_mp(p.precoder), nonlinear=p.nonlinear, trellis=p.trellis,
                power_estimate=power)
            self.b1_build_ms = (time.perf_counter() - started) * 1000.0
            self.data_sc = tx.Scrambler(self.role)
            bits = [self.data_sc.step(1) for _ in range(self.data_tx.bits_per_data_frame)]
            symbols = np.asarray(self.data_tx.data_frame(bits)) * math.sqrt(2 / self.data_tx.avg_power)
            unit = TransmitUnit('b1', symbols)
        elif self.cleardown:
            bits = v34_mp.build_mp(1, ack=1, **self.local)                  # 11.7.2.2: MP' until the peer's MP'
            symbols, self.z = tx.bit_symbols(bits, self.role, self.sc, self.z, constellation=4)
            unit = TransmitUnit('mp_prime', symbols)
        else:
            if self.prime_sent and (self.peer_prime or self.peer_e):
                kind, bits = 'e', [1] * 20
            else:
                kind = 'mp_prime' if self.peer is not None and self.stage != 'first_mp' else 'mp'
                bits = v34_mp.build_mp(1, ack=int(kind == 'mp_prime'), **self.local)
            symbols, self.z = tx.bit_symbols(bits, self.role, self.sc, self.z, constellation=4)
            unit = TransmitUnit(kind, symbols)
        self.pending.append(unit)
        # Reservation advances generation, never the physical acknowledgement
        # or Circuit 106. Extra MP' may be reserved while the first is in flight.
        if unit.kind == 's':
            self.stage = 'sbar'
        elif unit.kind == 'sbar':
            self.stage = 'trn'
        elif unit.kind == 'trn':
            more = (not self.initiating and self.peer is None and self.trn_queued < self.trn_limit)
            self.stage = 'trn_more' if more else 'first_mp'
        elif unit.kind in ('mp', 'mp_prime'):
            self.stage = 'mp'
        elif unit.kind == 'e':
            self.stage = 'b1'
        elif unit.kind == 'b1':
            self.stage = 'data'
        return unit

    def transmitted(self, unit):
        if not self.pending or unit is not self.pending[0]:
            raise RuntimeError('wrong transmit completion')
        self.pending.popleft()
        if unit.kind in ('mp', 'mp_prime'):
            self.prime_sent |= unit.kind == 'mp_prime'
            self._finish_cleardown()
        elif unit.kind == 'b1':
            self.tx_ready = True

    def mark_sbar_start(self, seconds):
        if self.transition_at is not None:
            raise RuntimeError('S/S-bar transition already marked')
        self.transition_at = float(seconds)

    def check_timeout(self, seconds):
        if self.failed:
            return self.failed                              # a completed cleardown keeps its reason
        if ((self.cleardown or not self.peer_e) and self.transition_at is not None
                and seconds >= self.transition_at + self.timeout):
            self.failed = 'E timeout; full retrain required'
        return self.failed

    def receive_b1(self, *, qualified):
        if self.failed:
            raise RuntimeError('failed exchange requires full retrain')
        if not self.peer_e or self.negotiated is None:
            raise RuntimeError('B1 before negotiated E')
        if not qualified:
            self.failed = 'B1 qualification failed; full retrain required'
        else:
            self.rx_clamped = False


class RateQamBridge:
    """Drain queued data through the existing pulse shaper before sending S.

    All subsequent reads must go through this bridge. Generation uses the same
    constellation power, carrier, pulse history and pre-emphasis state; temporary
    four-point units are rescaled instead of changing the shaper's normalization.
    ``data_fill(qam, exchange)`` must use exchange.data_tx/data_sc, which already
    contain B1's encoder history, and preserve the existing application queues.
    This is a transmit adapter, not receive-side or live-DCE integration.
    """
    def __init__(self, qam, exchange, data_fill):
        if qam.baud != exchange.params[0] or qam.fc != exchange.params[2]:
            raise ValueError('connected rate change must retain baud and carrier')
        self.qam, self.exchange, self.data_fill = qam, exchange, data_fill
        self.markers = deque()
        self.sbar_sample = None
        self.scale = math.sqrt(qam.power / 2)
        self.emitted = qam.rendered_chunks * qam.samples_per_chunk - len(qam.buf)
        qam.fill = self._fill

    def _fill(self, qam):
        unit = self.exchange.next_unit()
        if unit is None:
            if self.exchange.failed:
                raise RuntimeError(self.exchange.failed)
            before = len(qam.queue)
            self.data_fill(qam, self.exchange)
            if len(qam.queue) <= before:
                raise RuntimeError('data fill supplied no symbols')
            return
        start = qam.rendered_symbols + len(qam.queue)
        qam.push(unit.symbols * self.scale)
        end = qam.rendered_symbols + len(qam.queue)
        self.markers.append((end * tx.FS / qam.baud, unit))
        if unit.kind == 'sbar':
            self.sbar_sample = start * tx.FS / qam.baud

    def read(self, n):
        # RX will hand the failed exchange to the wrapper's retrain owner.
        # Until then stop old data without crashing the real-time TX thread.
        if self.exchange.failed:
            return np.zeros(n)
        out = self.qam.read(n)
        self.emitted += len(out)
        if self.sbar_sample is not None and self.exchange.transition_at is None and self.emitted >= self.sbar_sample:
            self.exchange.mark_sbar_start(self.sbar_sample / tx.FS)
        while self.markers and self.emitted >= self.markers[0][0]:
            _, unit = self.markers.popleft()
            self.exchange.transmitted(unit)
        self.exchange.check_timeout(self.emitted / tx.FS)
        return out
