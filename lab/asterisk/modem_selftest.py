"""Offline gates through the DCE's real AT profile and audio-session factories.

No SIP user agent, socket, or sender thread is started. These checks qualify
packaged dependencies and local DSP; they do not qualify independent peers,
SIP transport, or real-time operation.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import os
import struct
import time


class NoNetwork:
    def sendto(self, *args, **kwargs):
        raise AssertionError('offline self-test attempted network transmission')


@contextmanager
def controlled_environment():
    names = ('MODEM_CAPTURE', 'MODEM_CAPTURE_REQUIRED', 'MODEM_CAPTURE_TIMELINE',
             'V32_CAPTURE', 'EL_MODEM_DSP_CAPTURE', 'EL_MODEM_METRICS_FILE',
             'MODEM_DEBUG', 'V34_RATE', 'V34_SYMS')
    saved = {name: os.environ.pop(name) for name in names if name in os.environ}
    try:
        yield
    finally:
        for name in names:
            os.environ.pop(name, None)
        os.environ.update(saved)


def profile_options(dce_type, dispatch, profile):
    dce = dce_type()
    reply = dce.feed(('ATZ\rATE0\rAT+MS=' + profile + '\r').encode())
    if b'ERROR' in reply or not reply.endswith(b'OK\r\n'):
        raise AssertionError('AT profile rejected: ' + profile)
    return dispatch(dce.ms)


def make_session(session_type, options, calling):
    return session_type(NoNetwork(), ('127.0.0.1', 9),
                        'originate' if calling else 'answer',
                        'answer' if calling else 'originate', **options)


def probe_session(session):
    samples = session.transmitter.samples(160)
    if len(samples) != 160:
        raise AssertionError('transmitter returned incorrect block length')
    session.receiver.feed_pcm(bytes(320))
    if session._thread.is_alive():
        raise AssertionError('offline self-test started sender thread')


def factories(session_type, dispatch, dce_type):
    rows = []
    profiles = ('B103,0,300,300', 'V21,0,300,300', 'B212,0,1200,1200',
                'V22,0,1200,1200', 'V22B,0,1200,2400', 'V32,0,4800,9600',
                'V32B,0,4800,14400', 'V34,0,2400,33600')
    for profile in profiles:
        for calling in (True, False):
            session = None
            try:
                options = profile_options(dce_type, dispatch, profile)
                session = make_session(session_type, options, calling)
                probe_session(session)
                engine = session._v22
                rows.append(dict(gate='forced_factory', profile=profile,
                                 role='caller' if calling else 'answerer',
                                 engine=type(engine).__name__ if engine else options['line_mode'], passed=True))
            finally:
                if session is not None:
                    session.stop()
    # Exercise each deferred factory inside the actual all-in-one chain.
    # The dispatch is explicit here, not claimed as V.8 negotiation evidence.
    for calling in (True, False):
        for kind in ('v22', 'v32', 'v34'):
            session = None
            try:
                options = profile_options(dce_type, dispatch, 'V34,1,300,33600')
                session = make_session(session_type, options, calling)
                session._v22._choose(kind)
                probe_session(session)
                engine = session._v22.engine
                if hasattr(engine, 'start_v42'):
                    for protocol in ('lapm', 'mnp'):
                        engine.start_v42(calling, rate=9600, detect=False,
                                        compression=(3, 1024, 8), protocol=protocol)
                        engine.v42_feed_bytes(b'\x00\xffdependency check')
                        engine.v42_tx_bits(160)
                        engine.v42_rx_bits([1] * 160)
                rows.append(dict(gate='deferred_factory_and_link', profile='V34,1,300,33600',
                                 role='caller' if calling else 'answerer', selected=kind,
                                 engine=type(engine).__name__, passed=True))
            finally:
                if session is not None:
                    session.stop()
    return rows


def transmitter_idle(transmitter) -> bool:
    """True once the transmitter has nothing queued, prologue included.

    pending() reports queued bits only, so it cannot see an undrained
    Bell 103 prologue on its own.
    """
    prologue = getattr(transmitter, '_prologue', None)
    if prologue and transmitter._prologue_index < len(prologue):
        return False
    return not transmitter.pending()


def realtime_load(block_seconds, blocks_per_second=50):
    """One modem's processing cost for 20 ms blocks of audio: the worst single block and the peak load over any one
    second of audio (processing time / audio time). Above 1.0 a live call falls behind and never catches up; a
    single block well over 20 ms is a stall the receive queue has to absorb. On 2026-12-14 a background warm-up at
    data start put a live receiver 1.3-1.7 s behind while V.42 established; this measures that kind of regression
    offline. The figures depend on the machine, so they are a gate only on the qualification host
    (realtime_gate)."""
    if not block_seconds:
        return dict(blocks=0, worst_block_ms=0.0, peak_load=0.0, mean_load=0.0)
    window = sum(block_seconds[:blocks_per_second])
    peak, peak_start = window, 0
    for i in range(blocks_per_second, len(block_seconds)):
        window += block_seconds[i] - block_seconds[i - blocks_per_second]
        if window > peak:
            peak, peak_start = window, i - blocks_per_second + 1
    seconds = min(len(block_seconds), blocks_per_second) / blocks_per_second
    worst = max(range(len(block_seconds)), key=block_seconds.__getitem__)
    # Block positions are audio time (20 ms each): a stall at startup reads differently from one in data mode.
    return dict(blocks=len(block_seconds), worst_block_ms=round(1000 * block_seconds[worst], 2),
                worst_block_index=worst, worst_block_seconds=round(worst / blocks_per_second, 2),
                peak_load=round(peak / seconds, 4), peak_window_start_seconds=round(peak_start / blocks_per_second, 2),
                mean_load=round(sum(block_seconds) / (len(block_seconds) / blocks_per_second), 4))


REALTIME_LIMITS = dict(peak_load=0.6, worst_block_ms=100.0)
"""Qualification-host limits for one modem in the 33600 LAPM self-test: at most 60 % of a core over any second
(the live call also runs the RTP drain, the sender and the dashboard), and no single 20 ms block over 100 ms."""


def host_limits():
    """Per-host overrides from EL_MODEM_REALTIME_LIMITS, e.g. "peak_load=0.8,worst_block_ms=150"."""
    text = os.environ.get('EL_MODEM_REALTIME_LIMITS', '').strip()
    out = {}
    for item in filter(None, (part.strip() for part in text.split(','))):
        name, _, value = item.partition('=')
        if name.strip() not in REALTIME_LIMITS:
            raise ValueError('unknown real-time limit: ' + name)
        out[name.strip()] = float(value)
    return out


def realtime_gate(row, limits=None):
    """Raise unless the fresh (cold) V.34 LAPM row has measurements for both modems within the limits."""
    limits = dict(REALTIME_LIMITS, **host_limits(), **(limits or {}))
    if not row or row.get('gate') != 'realtime_cold' or set(row.get('realtime') or ()) != {'caller', 'answerer'}:
        raise AssertionError('real-time gate needs the fresh V.34 LAPM row with both modems measured')
    for side in ('caller', 'answerer'):
        load = row['realtime'][side]
        if load['peak_load'] > limits['peak_load'] or load['worst_block_ms'] > limits['worst_block_ms']:
            raise AssertionError('real-time headroom: %s %r exceeds %r' % (side, load, limits))
    return row


PRODUCT_RATE_CONTROL = {'V34_CONNECTED_RATE': '1', 'V34_AUTO_RATE': '1'}


@contextmanager
def product_environment():
    """The product's own setting defaults (modem_settings.ENV) with connected and automatic rate control forced on,
    for the duration of the real-time gate only; the previous environment is restored afterwards."""
    from modem_settings import ENV
    wanted = {name: default for name, default, _choices in ENV.values()}
    wanted.update(PRODUCT_RATE_CONTROL)
    saved = {name: os.environ.get(name) for name in wanted}
    os.environ.update(wanted)
    try:
        yield wanted
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _engine(session):
    modem = getattr(session, '_v22', None)
    return getattr(modem, 'caller', None) or getattr(modem, 'answerer', None)


def realtime_cold_exchange(session_type, dispatch, dce_type, warm=None):
    """The first PCM call of the process, as the product makes it: setting defaults, connected and automatic rate
    on, the product's pre-media warm-up done (``warm``), then a V.34 33600 LAPM exchange with exact payload. Both
    rate controllers must actually attach; a missing controller would hide the work that stalled a live receiver."""
    with product_environment():
        if warm is not None:
            warm()
        a = profile_options(dce_type, dispatch, 'V34,1,300,33600')
        b = profile_options(dce_type, dispatch, 'V34,1,300,33600')
        for options in (a, b):
            options.update(v42=True, v42bis=False, mnp=False)
        attached = []
        row = payload_exchange(session_type, a, b, 'v34',
                               inspect=lambda sessions: attached.extend(
                                   getattr(_engine(s), '_connected_rate', None) is not None for s in sessions))
    if row['link_modes'] != ['lapm', 'lapm'] or row['rates'] != [33600, 33600]:
        raise AssertionError('real-time gate exchange did not reach 33600 LAPM: %r %r' % (row['rates'], row['link_modes']))
    if attached != [True, True]:
        raise AssertionError('connected-rate controller did not attach on both modems: %r' % attached)
    row.update(gate='realtime_cold', rate_controllers_attached=attached, environment=dict(PRODUCT_RATE_CONTROL))
    return row


def payload_exchange(session_type, options_a, options_b, expected, limit_seconds=60, inspect=None):
    """Exact byte gate on the production session's PCM adapters, no UDP. ``inspect(sessions)`` runs on the live
    sessions after the exchange, before they stop."""
    sessions = []
    try:
        a = make_session(session_type, options_a, True); sessions.append(a)
        b = make_session(session_type, options_b, False); sessions.append(b)
        da = bytes(range(32)) + b'caller\r\n\x7f\x80\xfe\xff'
        db = bytes(range(31, -1, -1)) + b'answerer\r\n\xff\xfe\x80\x7f'
        ga, gb = bytearray(), bytearray()
        to_a, to_b = [0] * 40, [0] * 40
        sent = False
        cost = ([], [])                     # per 20 ms block of audio: seconds of processing, caller / answerer
        clock = time.perf_counter
        for tick in range(int(limit_seconds * 50)):
            t0 = clock(); sa = a.transmitter.samples(160); t1 = clock(); sb = b.transmitter.samples(160); t2 = clock()
            to_a.extend(sb); to_b.extend(sa)
            pa, pb = to_a[:160], to_b[:160]
            del to_a[:160]; del to_b[:160]
            pcm_a = struct.pack('<160h', *[int(max(-32768, min(32767, v))) for v in pa])
            pcm_b = struct.pack('<160h', *[int(max(-32768, min(32767, v))) for v in pb])
            t3 = clock(); ga.extend(a._receive_pcm(pcm_a)); a.poll(a._created + tick / 50); t4 = clock()
            gb.extend(b._receive_pcm(pcm_b)); b.poll(b._created + tick / 50); t5 = clock()
            cost[0].append((t1 - t0) + (t4 - t3)); cost[1].append((t2 - t1) + (t5 - t4))
            if not sent and tick >= 50 and a.negotiation_complete and b.negotiation_complete:
                # Only feed once the handshake has finished going out. The
                # answerer's Bell 103 prologue is still being transmitted for a
                # while after negotiation completes, and those bytes would
                # otherwise be decoded ahead of the payload and fail this gate.
                if transmitter_idle(a.transmitter) and transmitter_idle(b.transmitter):
                    del ga[:]; del gb[:]
                    a.transmitter.feed_bytes(da); b.transmitter.feed_bytes(db)
                    sent = True
            if sent and len(ga) >= len(db) and len(gb) >= len(da):
                break
        if bytes(ga) != db or bytes(gb) != da:
            raise AssertionError('payload mismatch: caller received %r, answerer received %r' % (bytes(ga), bytes(gb)))
        if inspect is not None:
            inspect(sessions)
        kinds = [getattr(s._v22, 'kind', s._v22.__class__.__name__ if s._v22 else s.mode) for s in sessions]
        if expected is not None and kinds != [expected, expected]:
            raise AssertionError('wrong selected engines: ' + repr(kinds))
        return dict(gate='pcm_payload', selected=kinds, rates=[s._v22.bit_rate if s._v22 else 300 for s in sessions],
                    link_modes=[getattr(s._v22, 'v42_mode', 'off') for s in sessions],
                    link_classes=[type(getattr(s._v22, '_v42', None)).__name__ for s in sessions],
                    compression=[getattr(s._v22, 'v42_compression', None) for s in sessions],
                    passed=True, sample_seconds=(tick + 1) / 50,
                    caller_rx_bytes=len(ga), answerer_rx_bytes=len(gb),
                    caller_rx_sha256=hashlib.sha256(ga).hexdigest(),
                    answerer_rx_sha256=hashlib.sha256(gb).hexdigest(),
                    realtime=dict(caller=realtime_load(cost[0]), answerer=realtime_load(cost[1])))
    finally:
        for session in sessions:
            session.stop()


def payloads(session_type, dispatch, dce_type):
    from v8 import V8_MOD_V22, V8_MOD_V32, V8_MOD_V34
    rows = []
    for profile in ('B103,0,300,300', 'V21,0,300,300', 'V22,0,1200,1200', 'V22B,0,1200,2400'):
        options = profile_options(dce_type, dispatch, profile)
        row = payload_exchange(session_type, options, options, None)
        row['profile'] = profile
        if row['rates'] != [int(profile.split(',')[-1])] * 2:
            raise AssertionError('forced profile negotiated wrong rates: ' + repr(row['rates']))
        rows.append(row)
    # The caller always uses the complete product profile. The answerer's
    # allowed menu selects a lower family; higher options remain offered.
    for kind, allow in (('v22', V8_MOD_V22), ('v32', V8_MOD_V22 | V8_MOD_V32),
                        ('v34', V8_MOD_V22 | V8_MOD_V32 | V8_MOD_V34)):
        options_a = profile_options(dce_type, dispatch, 'V34,1,300,33600')
        options_b = profile_options(dce_type, dispatch, 'V34,1,300,33600')
        options_b['chain']['allow'] = allow
        row = payload_exchange(session_type, options_a, options_b, kind)
        row['profile'] = 'V34,1,300,33600'; row['peer_menu'] = kind
        if row['rates'] != [{'v22': 2400, 'v32': 14400, 'v34': 33600}[kind]] * 2:
            raise AssertionError('automatic profile negotiated wrong rates: ' + repr(row['rates']))
        rows.append(row)
    # DCE starts error control via poll(), exactly as in an established call.
    for link in ('lapm', 'v42bis', 'mnp'):
        a = profile_options(dce_type, dispatch, 'V34,1,300,33600')
        b = profile_options(dce_type, dispatch, 'V34,1,300,33600')
        for options in (a, b):
            options.update(v42=True, v42bis=link == 'v42bis', mnp=link == 'mnp')
        row = payload_exchange(session_type, a, b, 'v34')
        if row['link_modes'] != ['lapm', 'lapm']:
            raise AssertionError('link failed to establish: ' + repr(row['link_modes']))
        expected_link = 'MnpLink' if link == 'mnp' else 'V42Link'
        if row['link_classes'] != [expected_link] * 2:
            raise AssertionError('wrong error-control implementation: ' + repr(row['link_classes']))
        if link == 'v42bis' and not all(row['compression']):
            raise AssertionError('compression did not negotiate')
        row['protocol'] = link; rows.append(row)
    # Legacy V22 answering signal, with no V.8 menu.
    a = profile_options(dce_type, dispatch, 'V34,1,300,33600')
    b = profile_options(dce_type, dispatch, 'V22B,0,1200,2400')
    row = payload_exchange(session_type, a, b, None)
    if row['selected'][0] != 'v22':
        raise AssertionError('legacy answerer did not select V22')
    row['peer_menu'] = 'legacy_v22'; rows.append(row)
    return rows


def run(session_type, dispatch, dce_type, *, with_payload=False, warm=None):
    started = time.monotonic()
    manifest = Path(getattr(sys, '_MEIPASS', Path(__file__).parent)) / 'el-modem-build.json'
    report = dict(build_manifest=json.loads(manifest.read_text()) if manifest.exists() else None, schema=1, scope='offline DCE factory and local PCM gates; no network or independent-peer qualification',
                  status='FAIL', gates=[], payload_requested=with_payload)
    gated = os.environ.get('EL_MODEM_REALTIME_GATE') == '1'
    report['realtime_gate'] = gated
    with controlled_environment():
        try:
            if gated:
                report['realtime_limits'] = dict(REALTIME_LIMITS, **host_limits())
                if not with_payload:
                    raise AssertionError('the real-time gate needs the payload self-test')
                # First, before any other session in this process: the cold call is what stalled live.
                report['realtime_cold'] = realtime_gate(realtime_cold_exchange(session_type, dispatch, dce_type, warm))
            report['gates'].extend(factories(session_type, dispatch, dce_type))
            if with_payload:
                report['gates'].extend(payloads(session_type, dispatch, dce_type))
            report['status'] = 'PASS'
        except Exception as error:
            report['error'] = type(error).__name__ + ': ' + str(error)
    report['elapsed_seconds'] = time.monotonic() - started
    return report
