"""Opt-in, JSON-safe V.34 evidence; never participates in receiver decisions.

Sample cursors belong to the current core generation. Capture consumers must
join them with the media timeline; callback arrival is not signal wire time.
"""
import copy
from contextlib import contextmanager
import os
import threading
import time


class CallbackTrace:
    """Bounded boundary records for the existing deferred per-call sink.

    No disk IO or worker is introduced on the DSP thread. The DCE already
    buffers evidence with a separate hard bound and writes it at teardown.
    Begin/end records expose overlap, not a claim of atomic DSP callbacks.
    """
    def __init__(self, core, limit=20000):
        self.core = core
        self.limit = max(2, min(200000, int(limit)))
        self._lock = threading.Lock()
        self.sequence = self.records = self.dropped = 0

    def _point(self, callback_id, direction, edge, samples, start, error=None):
        with self._lock:
            if self.records >= self.limit:
                self.dropped += 1
                if self.dropped == 1:
                    emit(self.core, 'callback-trace-limit', limit=self.limit,
                         incomplete=True, dropped_at_least=1)
                return
            self.records += 1
        core = self.core
        emit(core, 'callback', direction, callback_id=callback_id,
             core_instance=id(core), edge=edge, samples=samples,
             sample_start=start, sample_stop=start+samples,
             monotonic=time.monotonic(),
             pending_actions=len(getattr(core, '_actions', ())),
             queued_sources=len(getattr(core, '_queue', ())), error_type=error)

    @contextmanager
    def scope(self, direction, samples):
        core = self.core  # retain the original core even if owner retrains
        if getattr(core, '_v34_event_sink', None) is None:
            yield
            return
        with self._lock:
            callback_id = self.sequence
            self.sequence += 1
        start = int(core.t if direction == 'tx' else core.rx_t)
        self._point(callback_id, direction, 'begin', samples, start)
        error = None
        try:
            yield
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            self._point(callback_id, direction, 'end', samples, start, error)


RX_BIT_CHUNK = 2048
RX_BIT_RATE_BOUND = 33600          # bits per second of capture at the highest V.34 rate


class RxBitCapture:
    """Descrambled received data bits, as the V.42 layer gets them, for the first seconds of each data epoch.

    Opt-in (V34_RX_BIT_CAPTURE_SECONDS); answers offline whether the peer sent frames, flags or idle, which per-200-
    frame ones counts cannot. Bits go to the deferred evidence sink in chunks; nothing feeds back into the receiver.
    Each chunk: epoch, first_bit (index within the epoch), nbits, ones, hex (np.packbits order: first bit is the MSB
    of the first byte). The budget is per epoch, sized at the highest V.34 rate, so any rate gets at least the
    requested seconds."""
    def __init__(self, core, seconds):
        self.core = core
        self.limit = int(max(0.0, min(60.0, seconds)) * RX_BIT_RATE_BOUND)
        self._st = None
        self.epoch = -1
        self.taken = 0
        self._buf = []

    def add(self, st, raw):
        if st is not self._st:
            self._flush()
            self._st, self.epoch, self.taken = st, self.epoch + 1, 0
        room = self.limit - self.taken
        if room <= 0:
            return
        take = raw if len(raw) <= room else raw[:room]
        self._buf.extend(take)
        self.taken += len(take)
        if len(self._buf) >= RX_BIT_CHUNK or self.taken >= self.limit:
            self._flush()

    def _flush(self):
        if not self._buf:
            return
        import numpy as np
        bits = self._buf
        self._buf = []
        emit(self.core, 'rx-data-bits', 'rx', epoch=self.epoch, first_bit=self.taken - len(bits),
             nbits=len(bits), ones=int(sum(bits)),
             hex=np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes().hex(),
             complete=self.taken >= self.limit)


def rx_data_bits(core, st, raw):
    """Record one decoded data frame's descrambled bits when V34_RX_BIT_CAPTURE_SECONDS is set; otherwise free."""
    capture = getattr(core, '_rx_bit_capture', None)
    if capture is None:
        if getattr(core, '_rx_bit_capture_off', False):
            return
        try:
            seconds = float(os.environ.get('V34_RX_BIT_CAPTURE_SECONDS', '0') or 0)
        except ValueError:
            seconds = 0.0
        if seconds <= 0 or getattr(core, '_v34_event_sink', None) is None:
            core._rx_bit_capture_off = True
            return
        capture = core._rx_bit_capture = RxBitCapture(core, seconds)
    capture.add(st, raw)


def validate_callback_serialization(records):
    """Reject incomplete traces and counter histories atomic replay cannot fit.

    Success means boundary counters permit atomic serialization; action-point
    witnesses and sample parity still need validation before replay claims.
    """
    opened = {}
    count = 0
    conflict = None
    for record in records:
        if record.get('event') in ('callback-trace-limit', 'capture-limit'):
            return dict(valid=False, complete=False, reason='trace overflow')
        if record.get('event') != 'callback':
            continue
        d = record['details']
        key = (d['core_instance'], d['callback_id'])
        if d['edge'] == 'begin':
            if key in opened:
                return dict(valid=False, complete=False, reason='duplicate callback begin')
            opened[key] = record
        else:
            before = opened.pop(key, None)
            if before is None:
                return dict(valid=False, complete=False, reason='missing callback begin')
            count += 1
            if d.get('error_type'):
                return dict(valid=False, complete=False, reason='callback exception')
            other = 'rx_sample' if record['direction'] == 'tx' else 'tx_sample'
            if before[other] != record[other] and conflict is None:
                conflict = dict(valid=False, complete=True,
                                reason='opposite counter advanced inside callback',
                                callback_id=d['callback_id'], core_instance=d['core_instance'])
    if opened or not count:
        return dict(valid=False, complete=False, reason='missing callback end or empty trace')
    return conflict or dict(valid=True, complete=True, callbacks=count)


_PLAIN = frozenset((int, float, complex, str, bool, bytes, type(None)))


def _copied(value):
    """``copy.deepcopy`` for the numbers, texts, lists and dicts records are made of, at a tenth of its time."""
    kind = type(value)
    if kind in _PLAIN:
        return value
    if kind is dict:
        return {key if type(key) in _PLAIN else _copied(key): item if type(item) in _PLAIN else _copied(item) for key, item in value.items()}
    if kind is list:
        return [item if type(item) in _PLAIN else _copied(item) for item in value]
    if kind is tuple:
        return tuple([_copied(item) for item in value])
    return copy.deepcopy(value)


def emit(core, event, direction="local", **details):
    sink = getattr(core, "_v34_event_sink", None)
    if sink is None:
        return
    record = dict(schema_version=1, event=event,
                  role=getattr(core, "_v34_evidence_role", "unknown"),
                  direction=direction, sample_rate=8000,
                  rx_sample=int(getattr(core, "rx_t", 0)),
                  tx_sample=int(getattr(core, "t", 0)),
                  stage=getattr(core, "stage", None), details=details,
                  rx_media_anchor=getattr(core, "_rx_media_anchor", None),
                  tx_media_anchor=getattr(core, "_tx_media_anchor", None))
    try:
        sink(_copied(record))
    except Exception:
        core._v34_event_errors = getattr(core, "_v34_event_errors", 0) + 1


def semantic(core, text):
    if getattr(core, "_v34_event_sink", None) is None:
        return
    details = dict(text=text, initiator="unknown", condition=text)
    low = text.lower()
    # Preserve actual decoded fields, including zero-valued rates, before
    # negotiation validation can reject them.
    for name in ("info0a", "info0c", "info1a", "info1c", "mp_ans", "mp_call"):
        value = getattr(core, name, None)
        if value is not None and name in low:
            details[name] = value
    direction = "tx" if any(word in low for word in ("sending", " sent", "transmitting", "queued")) else "local"
    if "received" in low or "detected" in low or " heard" in low:
        direction = "rx"
    emit(core, "semantic", direction, **details)


def mp(core, bits, direction, **details):
    if getattr(core, "_v34_event_sink", None) is None:
        return
    from v34_mp import parse_mp
    raw = [int(b) for b in bits]
    fields = parse_mp(raw)
    emit(core, "MP", direction, raw_bits=raw, fields=fields,
         crc_ok=fields is not None, **details)


def attach(owner, core, role):
    owner._v34_generation = getattr(owner, "_v34_generation", -1) + 1
    generation = owner._v34_generation
    core._v34_evidence_role = role
    def forward(record):
        sink = getattr(owner, "_v34_event_sink", None)
        if sink is not None:
            record["core_generation"] = generation
            record["engine_tx_sample"] = int(getattr(owner, "_t", 0))
            sink(record)
    core._v34_event_sink = forward if getattr(owner, "_v34_event_sink", None) else None


def set_sink(owner, sink):
    if sink is not None and not callable(sink):
        raise TypeError("V.34 event sink must be callable or None")
    owner._v34_event_sink = sink
    for name, role in (("caller", "call"), ("answerer", "answer")):
        core = getattr(owner, name, None)
        if core is not None:
            # Setting a sink does not create a new DSP generation.
            old = getattr(owner, "_v34_generation", 0)
            owner._v34_generation = old - 1
            attach(owner, core, role)


def phase4_state(core, receiver):
    if getattr(core, "_v34_event_sink", None) is None:
        return
    state = (receiver._end_est, receiver.trn_end, receiver.b1_symbol)
    if state != getattr(receiver, "_evidence_state", None):
        receiver._evidence_state = state
        emit(core, "phase4-boundary", "rx", trn_end_estimate=state[0],
             trn_end=state[1], b1_symbol=state[2], k_trn=receiver.k_trn,
             processing_symbol=receiver.eq.k)


def info_decoder(core, role, window_start):
    from v34_info import InfoDemodulator
    sink = None
    if getattr(core, "_v34_event_sink", None) is not None:
        def sink(**details):
            # Scans overlap and test several timing hypotheses. Keep candidate
            # phase and window coordinates, not a fictitious accepted frame.
            emit(core, "INFO-candidate", "rx", window_start=int(window_start), **details)
    return InfoDemodulator(role, phases=8, evidence_sink=sink)


def info_tx(core, bits):
    if getattr(core, "_v34_event_sink", None) is None:
        return
    from v34_info import FRAME_LENGTH, PARSERS
    for kind, length in FRAME_LENGTH.items():
        if len(bits) == length:
            emit(core, "INFO", "tx", kind=kind, raw_bits=list(bits),
                 fields=PARSERS[kind](bits), crc_ok=True, timing="queued")
            return
