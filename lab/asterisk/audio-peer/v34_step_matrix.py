"""Delay-step matrix: paired V.34/LAPM calls in which the line's delay changes while the call is up.

Each cell is one offline call between two El-Modem engines with the product's settings, G.711 in both directions, an
echo of the subject's signal from the far hybrid, and one kind of step at one moment. The line is modelled as it is
built: what the subject sends travels the forward path, the far hybrid reflects part of it, and reflection and far-end
signal return over the reverse path. So

* ``forward``  inserts or removes audio towards the far end; our echo moves with it, what we receive does not slip;
* ``reverse``  inserts or removes audio towards us; the far end's signal slips and the echo moves with it;
* ``echo``     moves only the reflection: the canceller's problem by itself;
* ``hole``     loses that many samples on the way to us; as in the DCE, the last packet is repeated and announced;
* ``none``     is the clean control.

The result of a cell is what happened in it, never an average: use ``compare`` to see every cell that changed between
two builds. Sample clock only; nothing here is a live-line qualification.

    python3 v34_step_matrix.py --jobs 8 --out baseline.json [--only REGEX]
    python3 v34_step_matrix.py --compare baseline.json new.json

``--env NAME=VALUE`` changes one product setting for the whole run, to compare with and without it.
"""
import argparse
import contextlib
import functools
import json
import os
import re
import struct
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK, FS = 160, 8000
HYBRID = np.array([0.0, 0.35, 1.0, -0.55, 0.25, -0.1])          # the reflection's short impulse response


def _codec():
    from g711 import linear_to_ulaw, ulaw_to_linear
    to_linear = np.array([ulaw_to_linear(i) for i in range(256)], float)
    levels = np.unique(to_linear)
    return (levels[1:] + levels[:-1]) / 2, levels


class Path:
    """A one-way delay whose length can change: ``slip(n)`` inserts n samples of silence, or removes -n."""

    def __init__(self, delay):
        self.held = np.zeros(delay)
        self.delay = delay

    def slip(self, n):
        if n >= 0:
            self.held = np.r_[np.zeros(n), self.held]
        else:
            if -n > len(self.held):
                raise ValueError('a path cannot lose more audio than it holds')
            self.held = self.held[-n:]
        self.delay += n

    def carry(self, x):
        self.held = np.r_[self.held, x]
        out, self.held = self.held[:len(x)], self.held[len(x):]
        return out


class Line:
    def __init__(self, forward=900, reverse=900, reflection=160, echo_db=-30.0, noise=8.0, seed=1):
        self.forward, self.reverse, self.reflection = Path(forward), Path(reverse), Path(reflection)
        self.gain = 10 ** (echo_db / 20) * HYBRID / np.linalg.norm(HYBRID)
        self.tail = np.zeros(len(HYBRID) - 1)
        self.rng, self.noise = np.random.default_rng(seed), noise
        self.edges, self.levels = _codec()

    @property
    def echo_delay(self):
        return self.forward.delay + self.reflection.delay + self.reverse.delay

    def slip(self, kind, n):
        {'forward': self.forward, 'reverse': self.reverse, 'echo': self.reflection}[kind].slip(n)

    def pcm(self, x):
        return self.levels[np.searchsorted(self.edges, np.clip(x, -32124, 32124))]

    def exchange(self, subject_tx, far_tx):
        """One block: (what the subject hears, what the far end hears)."""
        at_far = self.forward.carry(self.pcm(subject_tx))
        x = np.r_[self.tail, self.reflection.carry(at_far)]
        self.tail = x[-len(self.tail):]
        back = far_tx + np.convolve(x, self.gain, 'valid') + self.rng.normal(0, self.noise, len(far_tx))
        return self.pcm(self.reverse.carry(back)), at_far


@dataclass(frozen=True)
class Cell:
    role: str = 'call'                # the modem under test
    kind: str = 'forward'             # forward, reverse, echo, hole, none
    steps: tuple = ((0.0, 160),)      # (seconds after the moment, samples)
    when: str = 'data'                # data, exchange, after-exchange, before-e, training
    profile: str = 'dense'            # dense 21600@2400, fast 33600@3429, sparse 14400@3429, or one of RATES or STARTS
    startup_retrains: int = 0         # retrains the start-up had already cost
    traffic: str = 'idle'             # idle: a banner, then nothing; busy: bursts both ways; full: both ways without a pause
    echo_db: float = -25.0
    noise: float = 3.0                # rms at the far hybrid, linear 16-bit units
    seed: int = 1
    delay: int = 900                  # samples each way

    @property
    def name(self):
        steps = ','.join('%+d@%g' % (n, t) for t, n in self.steps)
        far = f'/d{self.delay}/e{self.echo_db:g}' if self.delay != 900 else ''
        return f'{self.role}/{self.profile}/{self.kind}/{steps}/{self.when}/st{self.startup_retrains}/{self.traffic}/n{self.noise:g}/s{self.seed}{far}'


PROFILES = dict(dense=(21600, '2400'), fast=(33600, '3429'), sparse=(14400, '3429'))
# The symbol rates between those. Which steps are a whole number of symbols and of quarter carrier turns differs:
# every one of 10 ms at 3000 baud, only those of 30 to 70 ms, by carrier, at the others.
RATES = {'2743': (24000, '2743'), '2800': (24000, '2800'), '3000': (26400, '3000'), '3200': (28800, '3200')}


def cells():
    """The matrix: the moments and steps that matter in full, the other axes varied around them."""
    out = []
    for role in ('call', 'answer'):
        for profile in PROFILES:
            for st in (0, 2):
                out.append(Cell(role, 'none', (), 'data', profile, st))
            out.append(Cell(role, 'none', (), 'data', profile, 0, 'busy'))
            for seed in (1, 2, 3):                                          # does training place the echo on a noisier line?
                out.append(Cell(role, 'none', (), 'data', profile, 0, noise=8.0, seed=seed))
            for kind in ('forward', 'reverse', 'echo'):
                for step in (80, 160, -160, 240, 560):
                    if role == 'answer' and step in (80, 240):
                        continue
                    for st in (0, 2):
                        out.append(Cell(role, kind, ((0.0, step),), 'data', profile, st))
            out.append(Cell(role, 'forward', ((0.0, 160), (2.0, -160)), 'data', profile, 0))       # there and back
            out.append(Cell(role, 'forward', ((0.0, 160), (0.4, 80)), 'data', profile, 0))         # still settling
            out.append(Cell(role, 'forward', ((0.0, 160), (12.0, 160), (24.0, 160)), 'data', profile, 0))
            out.append(Cell(role, 'forward', ((0.0, 160), (12.0, 160), (24.0, 160)), 'data', profile, 2))
            out.append(Cell(role, 'forward', ((0.0, 160),), 'data', profile, 2, 'busy'))
            for when in ('exchange', 'after-exchange', 'before-e'):
                for kind in ('forward', 'echo'):
                    out.append(Cell(role, kind, ((0.0, 160),), when, profile, 0))
    return out


def sustained():
    """Long transfers on the exact build to be released: four minutes of data both ways, with no step and with a
    step of seeded size and sign every 40 to 70 s -- longer apart than the retrain allowance takes to renew."""
    out = []
    for role in ('call', 'answer'):
        for k, profile in enumerate(PROFILES):
            out.append(Cell(role, 'none', (), 'data', profile, 0, 'full'))
            for kind in ('forward', 'reverse'):
                rng = np.random.default_rng([k, role == 'call', kind == 'forward'])
                at, steps = 20.0, []
                while at < 200.0:
                    steps.append((round(at, 2), int(rng.choice((80, 160, 240, -80, -160, -240)))))
                    at += rng.uniform(40.0, 70.0)
                out.append(Cell(role, kind, tuple(steps), 'data', profile, 0, 'full'))
    return out


def holes():
    """Lost audio: one hole of each length, the pair Party Bowl had (2026-12-16), and one every three seconds."""
    patterns = [((0.0, 8 * ms),) for ms in (20, 40, 60, 100)]
    patterns += [((0.0, 480), (0.62, 320)), tuple((3.0 * i, 480) for i in range(6))]
    return [Cell(role, 'hole', steps, 'data', profile, 0, 'busy', seed=seed)
            for role in ('call', 'answer') for profile in PROFILES for steps in patterns for seed in (1, 2, 3, 4)]


def training():
    """Audio lost while the call is being set up: one hole at every third of a second from the start of phase 3 to
    past B1, and a line that drops a packet every 0.6 s all the way through (Level 29 2026-12-16)."""
    patterns = [((round(.35 * i, 2), 8 * ms),) for i in range(21) for ms in (20, 40, 100)]
    patterns += [tuple((round(.1 * p + .6 * i, 2), 160) for i in range(12)) for p in range(6)]
    return [Cell(role, 'hole', steps, 'training', profile)
            for role in ('call', 'answer') for profile in ('dense', 'fast') for steps in patterns]


def rates():
    """Steps in data at the symbol rates between the matrix's: each length that is a whole number of symbols at one of
    them, others that are not, and the clean control."""
    out = []
    for role in ('call', 'answer'):
        for profile in RATES:
            out.append(Cell(role, 'none', (), 'data', profile))
            for kind in ('forward', 'reverse', 'echo'):
                for step in (80, 160, -160, 240, 400, 560, -560):
                    if kind != 'echo' or step > -560:                # the reflection holds no more than 160 samples
                        out.append(Cell(role, kind, ((0.0, step),), 'data', profile))
            out.append(Cell(role, 'reverse', ((0.0, 160), (12.0, 160), (24.0, 160)), 'data', profile))
            out.append(Cell(role, 'reverse', ((0.0, 160),), 'data', profile, traffic='busy'))
    return out


def starts():
    """The start of a call at every rate a good line may be held to at 3429 baud, with nothing happening to it. The
    other sets know that symbol rate at 14400 and 33600 only: the caller's B1 failing at 31200 went unseen
    (2026-12-24). A cell that needed a retrain is still ok; ``retrains`` tells.

    And at 33600 over the round trips of real calls and beyond (0.45 to 1 s), with the echo they have: answering, we
    took the echo of our own S for the caller's there and never connected (2026-12-25)."""
    return ([Cell(role, 'none', (), 'data', profile, seed=seed)
             for role in ('call', 'answer') for profile in STARTS for seed in (1, 2, 3, 4)]
            + [Cell(role, 'none', (), 'data', '33600@3429', seed=seed, delay=delay, echo_db=echo)
               for role in ('call', 'answer') for delay in (1800, 2500, 4000) for echo in (-20., -25., -35., -45.)
               for seed in (1, 2)])


SETS = dict(matrix=cells, sustained=sustained, holes=holes, training=training, rates=rates, starts=starts)
SETTINGS = {}                                                  # --env: product settings changed for this run

STARTS = {f'{rate}@3429': (rate, '3429') for rate in range(19200, 33601, 2400)}


def run(cell, after=30.0):
    """One call. ``after``: simulated seconds watched from the first step on."""
    for path in (HERE, os.path.dirname(HERE)):
        if path not in sys.path:
            sys.path.insert(0, path)
    from modem_selftest import product_environment
    rate, symbols = {**PROFILES, **RATES, **STARTS}[cell.profile]
    with product_environment():
        os.environ.update(V34_NATIVE_TRELLIS='1', V34_SYMS=symbols, **SETTINGS)
        try:
            return _run(cell, rate, after)
        finally:
            os.environ.pop('V34_SYMS', None)


def _echo_error(core, line):
    """Where the subject's canceller has the reflection, less where it is, in samples (None: not cancelling)."""
    ec = getattr(core, '_ec', None)
    if not getattr(ec, 'enabled', False):
        return None
    return int(ec.d0 + np.argmax(np.abs(ec.w)) - line.echo_delay - np.argmax(np.abs(HYBRID)))


class CallClock:
    """The clock of a simulated call for work the product paces by real time (v34_startup_work). On a busy machine
    that work ends later, training starts elsewhere in the noise, and a marginal B1 fails: the same cell then gave
    another verdict from run to run. Here each reading costs a fixed READ, and a block lasts a block."""
    READ = 3e-5                                  # places start-up where an idle machine does

    def __init__(self):
        self.now = self.spent = 0.0

    def block(self, now):
        self.now, self.spent = now, 0.0

    def perf_counter(self):
        self.spent += self.READ
        return self.now + self.spent


@contextlib.contextmanager
def _call_clock():
    """Put v34_call and its start-up work on one CallClock."""
    import v34_call
    import v34_startup_work as work
    clock, real, whole = CallClock(), v34_call.time, work.StartupWork
    v34_call.time = types.SimpleNamespace(**dict(vars(real), perf_counter=clock.perf_counter))
    work.StartupWork = functools.partial(whole, clock=clock.perf_counter)
    try:
        yield clock
    finally:
        v34_call.time, work.StartupWork = real, whole


def _run(cell, rate, after):
    with _call_clock() as clock:
        return _simulate(cell, rate, after, clock)


def _simulate(cell, rate, after, clock):
    from v34_answer_modem import V34AnswerModem
    from v34_auto_rate import AutomaticRate
    from v34_modem import V34Modem
    from v34_online_control import OnlineControl
    from v8 import V8_PROTOCOL_LAPM_V42
    caller = V34Modem(data_rate=rate, v8_protocols=V8_PROTOCOL_LAPM_V42)
    answerer = V34AnswerModem(data_rate=rate, v8_protocols=V8_PROTOCOL_LAPM_V42)
    s, far = (caller, answerer) if cell.role == 'call' else (answerer, caller)
    for _ in range(cell.startup_retrains):
        s._ladder.admit_retrain('start-up retrain (matrix)', t=0.0)
    control = OnlineControl(lambda: s)
    policy = AutomaticRate(control)
    line = Line(cell.delay, cell.delay, echo_db=cell.echo_db, noise=cell.noise, seed=cell.seed)
    placed_at_start = None
    sent = {'s': bytearray(), 'far': bytearray()}
    got = {'s': bytearray(), 'far': bytearray()}
    started, now, worst, spent, blocks = set(), 0.0, 0.0, 0.0, 0
    up_at = moment = probe_at = None
    asked, pending, steps_done = False, list(cell.steps), []
    lost, last = 0, np.zeros(BLOCK)               # samples still to lose; the last block that arrived
    core = lambda: getattr(s, 'caller', None) or getattr(s, 'answerer', None)
    rng = np.random.default_rng(cell.seed + 100)
    waits, backlog_since, loaded_until, seen = [], None, 0.0, 0
    stall, moved = {'s': 0.0, 'far': 0.0}, {'s': (0, 0.0), 'far': (0, 0.0)}       # data waiting, none delivered

    def send(who, n):
        data = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        sent[who] += data
        (s if who == 's' else far).feed_bytes(data)

    def pcm(x):
        return struct.pack('<160h', *np.clip(np.round(x), -32768, 32767).astype(int))

    limit = 60.0
    end = 'timeout'
    while now < limit:
        clock.block(now)
        tx_s = np.asarray(s.tx_samples(BLOCK), float)
        tx_far = np.asarray(far.tx_samples(BLOCK), float)
        to_s, to_far = line.exchange(tx_s, tx_far)
        got['far'] += far.feed_pcm(pcm(to_far))
        if lost > 0:
            lost, to_s = lost - BLOCK, last
            s.note_concealed_rx(BLOCK)
        last = to_s
        t = time.thread_time()
        got['s'] += s.feed_pcm(pcm(to_s))
        t = time.thread_time() - t
        if up_at is not None:
            worst, spent, blocks = max(worst, t), spent + t, blocks + 1
        now += BLOCK / FS
        for name, m, calling in (('c', caller, True), ('a', answerer, False)):
            if m.connected and name not in started:
                started.add(name)
                m.start_v42(calling_party=calling, rate=m.bit_rate, frame_size=128, detect=False)
        if s.state == 'failed' or far.state == 'failed':
            end = 'subject ended the call: ' + s.failed_reason if s.state == 'failed' else 'far end ended the call: ' + far.failed_reason
            break
        if 'lost' in (s.v42_mode, far.v42_mode):
            end = 'LAPM lost'
            break
        if up_at is None:
            if cell.when == 'before-e' and moment is None and getattr(core(), '_p4_mp_ready', False):
                moment = now                      # our MP is on the line, E is not yet
            if cell.when == 'training' and moment is None and getattr(core(), '_p3', None) is not None:
                moment = now                      # the far end's S, PP and TRN are due
            if s.v42_mode == far.v42_mode == 'lapm':
                up_at = now
                placed_at_start = _echo_error(core(), line)
                moved = {'s': (0, now), 'far': (0, now)}
                send('far', 571)
                send('s', 40)
        elif moment is None:
            if cell.when == 'data' and now >= up_at + 3.0:
                moment = now
            elif cell.when in ('exchange', 'after-exchange'):
                if not asked and now >= up_at + 3.0:
                    far.request_rate_change(resync=True)
                    asked = True
                live = getattr(core(), '_connected_rate', None)
                if asked and cell.when == 'exchange' and getattr(live, 'exchange', None) is not None:
                    moment = now
                if asked and cell.when == 'after-exchange' and getattr(core(), '_rate_epoch', 0):
                    moment = now + 0.3
        if moment is not None:
            if limit == 60.0 and (up_at is not None or cell.when != 'training'):
                limit = (max(moment, up_at or moment) + after + (pending[-1][0] if pending else 0.0)
                         if cell.traffic != 'full' else max(moment, up_at or moment) + 240.0)
            while pending and now >= moment + pending[0][0]:
                n = pending.pop(0)[1]
                if cell.kind == 'hole':
                    lost = n
                else:
                    line.slip(cell.kind, n)
                steps_done.append(round(now, 2))
        if up_at is not None:
            if cell.traffic == 'busy' and probe_at is None and round(now * 50) % 25 == 0:
                send('s', 200)
                send('far', 200)
            if cell.traffic == 'full' and probe_at is None:
                for who, other, rate_now in (('s', 'far', s.bit_rate), ('far', 's', s.rx_bit_rate)):
                    if len(sent[who]) - len(got[other]) < rate_now / 8:                  # a second's worth waiting
                        send(who, max(1, int(rate_now / 8 * .1)))
            if probe_at is None and now >= limit - 8.0:
                probe_at = now                    # does the link still carry data both ways at the end?
                send('s', 300)
                send('far', 300)
            behind = len(got['s']) < len(sent['far']) or len(got['far']) < len(sent['s'])
            if behind and backlog_since is None:
                backlog_since = now
            elif not behind and backlog_since is not None:
                waits.append(now - backlog_since)
                backlog_since = None
            for who, other in (('s', 'far'), ('far', 's')):
                if len(got[who]) != moved[who][0] or len(got[who]) == len(sent[other]):
                    moved[who] = (len(got[who]), now)
                stall[who] = max(stall[who], now - moved[who][1])
            if len(got['s']) > seen:
                seen, loaded_until = len(got['s']), now + .5
            result = policy.tick(active=True, mode=2, loaded=now < loaded_until, now=now)
            if result is not None and result['status'] == 'failed':
                end = 'subject ended the call: ' + (s.failed_reason or 'rate control failed')
                break
        if moment is None and now >= 60.0:
            break
    else:
        end = 'held' if up_at is not None else 'not connected in time'
    exact = all(bytes(got[a]) == bytes(sent[b]) for a, b in (('s', 'far'), ('far', 's')))
    prefix = all(bytes(sent[b]).startswith(bytes(got[a])) for a, b in (('s', 'far'), ('far', 's')))
    ladder = s._ladder.report()
    done = getattr(getattr(core(), '_connected_rate', None), 'completed', ())
    quality = getattr(core(), '_rx_state', None) or {}
    windows = list(getattr(quality.get('quality'), 'windows', ()) or ())
    ec = getattr(core(), '_ec', None)
    return dict(cell=asdict(cell), name=cell.name,
                verdict=('ok' if end == 'held' and exact and probe_at is not None and not pending
                         else 'never connected' if up_at is None
                         else 'not exercised' if end == 'held' and (pending or probe_at is None) else 'failed'),
                end=end, up_at=up_at and round(up_at, 2), steps_at=steps_done, seconds=round(now, 2),
                exact=exact, no_wrong_bytes=prefix,
                delivered=[len(got['s']), len(got['far'])],
                undelivered=[len(sent['far']) - len(got['s']), len(sent['s']) - len(got['far'])],
                longest_wait=round(max(waits + ([now - backlog_since] if backlog_since is not None else []), default=0.0), 2),
                longest_stall=round(max(stall.values()), 2),
                retrains=s._retrains, far_retrains=far._retrains, completed=s._retrain_counts['completed'],
                exchanges=len(done), tx_rate=s.bit_rate, rx_rate=s.rx_bit_rate,
                budget=ladder['retrain_budget'], history=[h for h in ladder['history'] if h['rung'] != 'retransmit'][-12:],
                echo_enabled=bool(getattr(ec, 'enabled', False)), echo_moves=getattr(ec, 'moves', None),
                echo_error_at_start=placed_at_start, echo_error_at_end=_echo_error(core(), line),
                final_nmse=windows[-1].get('decision_nmse') if windows else None,
                fcs_errors=(getattr(s._v42, 'stats', None) or {}).get('fcs_errors'),
                cpu_ms_mean=round(1e3 * spent / max(blocks, 1), 2), cpu_ms_worst=round(1e3 * worst, 1),
                events=[e for _, e in s.events if re.search(r'retrain|B1:|rate ch|rate ex|echo moved|restored|FAILED', e)][-14:])


def _safe(cell):
    try:
        return run(cell)
    except Exception as e:                                          # a crash is a result too
        import traceback
        return dict(cell=asdict(cell), name=cell.name, verdict='crashed', end=repr(e), trace=traceback.format_exc()[-1500:])


def table(rows):
    """Failures by cell group: where they are, not how many there are on average."""
    groups = {}
    for r in rows:
        c = r['cell']
        groups.setdefault((c['role'], c['profile'], c['kind'], c['when'], 'st%d' % c['startup_retrains']), []).append(r)
    lines = []
    for key in sorted(groups):
        bad = [r for r in groups[key] if r['verdict'] != 'ok']
        lines.append('%-46s %2d/%-2d ok%s' % (' '.join(key), len(groups[key]) - len(bad), len(groups[key]),
                     ''.join('\n      %s: %s; %s' % (r['name'], r['verdict'], r['end'][:110]) for r in bad)))
    return '\n'.join(lines)


COMPARED = ('exact', 'no_wrong_bytes', 'undelivered', 'retrains', 'exchanges', 'longest_wait', 'longest_stall', 'tx_rate', 'rx_rate')


def compare(old, new):
    """Every cell whose verdict or any of COMPARED changed, for the worse or the better."""
    a, b = ({r['name']: r for r in rows} for rows in (old, new))
    lines = ['only in one run: %s' % sorted(set(a) ^ set(b))] if set(a) ^ set(b) else []
    for name in sorted(set(a) & set(b)):
        x, y = a[name], b[name]
        if x['verdict'] != y['verdict']:
            lines.append('%s %s: %s -> %s (%s)' % ('BETTER' if y['verdict'] == 'ok' else 'WORSE ' if x['verdict'] == 'ok' else 'other ',
                                                   name, x['verdict'], y['verdict'], y['end'][:80]))
        changed = ['%s %s -> %s' % (k, x.get(k), y.get(k)) for k in COMPARED if x.get(k) != y.get(k)]
        if changed:
            lines.append('changed %s: %s' % (name, ', '.join(changed)))
    return '\n'.join(lines) or 'no cell changed'


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--out')
    p.add_argument('--only')
    p.add_argument('--set', choices=sorted(SETS), default='matrix')
    p.add_argument('--list', action='store_true')
    p.add_argument('--compare', nargs=2)
    p.add_argument('--env', action='append', default=[], metavar='NAME=VALUE')
    args = p.parse_args()
    if args.compare:
        print(compare(*(json.load(open(f)) for f in args.compare)))
        return
    SETTINGS.update(v.split('=', 1) for v in args.env)           # before the pool forks
    chosen = [c for c in SETS[args.set]() if not args.only or re.search(args.only, c.name)]
    if args.list:
        print('\n'.join(c.name for c in chosen), '\n%d cells' % len(chosen))
        return
    rows, t = [], time.time()
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(_safe, chosen):
            rows.append(r)
            print('%4d/%d %-60s %-15s rt %s ex %s wait %s stall %s echo %s>%s cpu %s %s' % (len(rows), len(chosen), r['name'], r['verdict'], r.get('retrains'),
                  r.get('exchanges'), r.get('longest_wait'), r.get('longest_stall'), r.get('echo_error_at_start'), r.get('echo_error_at_end'), r.get('cpu_ms_mean'), '' if r['verdict'] == 'ok' else r['end'][:90]), flush=True)
            if args.out:
                json.dump(rows, open(args.out, 'w'))
    print(table(rows))
    print('%d cells in %.0f s' % (len(rows), time.time() - t))


if __name__ == '__main__':
    main()
