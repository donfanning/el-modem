#!/usr/bin/env python3
"""Run a recorded call through the modem again, block by block, without a phone line.

A recording (``--capture``, or ``recording.enabled`` in the product) keeps both directions of the call's audio and,
for every block, when it was handled. This drives the real session of modem_dce.py with that: the far end's packets
come from the recording, in the recorded order against our own transmit blocks, on the recorded clock. The same code
then takes the same decisions, so what it transmits is what was sent on the call, sample for sample, and the call can
be stopped, traced and repeated at will.

With changed code the transmit differs from some block on. Up to there the replay is the call. After it the far end in
the recording still answers the call that was, not ours, so nothing the replay does then shows what a call would do:
the output says where that begins, and a case fails if what it asks for only came after.

The same transmit proves the samples that were compared, no more. Two runs can send the same and have decided
differently; what the receiver decided is in the events.

    replay_call.py RECORDING [--until SECONDS] [--events] [--json FILE] [--fit JOBS [--revision NAME]]
    replay_call.py --cases CASES.json [--root DIR]

RECORDING is a call's directory or the common stem of its files. CASES is a list of recorded calls and what a replay
of each must show; see ``check_case``. The two things in a call that depend on the computer's speed are taken from the
recording as well: how far our sender was when the receiver decided something, and how much of the INFO1c preparation
was done in each block (both from ``.v34events.jsonl``). Without that file a V.34 start-up may take another course than
the call did.
"""
import argparse
import bisect
import contextlib
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import struct
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'audio-peer'))

FS = 8000
AUTO_RATE_MODE = 2                                            # the product's automatic rate changes: up and down
FACTORY_MS = dict(mod='V34', auto=1, min=300, max=33600)      # AT+MS of the product when nothing is set


@functools.lru_cache(None)
def code_identity():
    """What the modem's sources are, as a short hash: two replays with the same one ran the same code. (Not in it: the
    native modules, and this file.)"""
    here, total = Path(__file__).parent, hashlib.sha256()
    for file in sorted([*here.glob('*.py'), *(here / 'audio-peer').glob('*.py')]):
        if not file.name.startswith('test_') and file.name != Path(__file__).name:
            total.update(file.name.encode() + b'\0' + file.read_bytes() + b'\0')
    return total.hexdigest()[:16]


def code_revision():
    """The commit the sources are at, with a + if they were changed since; None outside a repository."""
    def git(*words):
        return subprocess.run(['git', '-C', str(Path(__file__).parent), *words], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return git('rev-parse', '--short=10', 'HEAD') + ('+' if git('status', '--porcelain', '-uno') else '')
    except (OSError, subprocess.CalledProcessError):
        return None


def _audio(path):
    """The samples of a raw file; half a sample at its end means it is not what was recorded."""
    size = path.stat().st_size
    if size % 2:
        raise ValueError(f'{path}: {size} bytes are no whole number of samples')
    return np.fromfile(path, dtype='<i2')


def _rows(path):
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_ms(text):
    """AT+MS as the lab's call.json keeps it ("V92,1,300,56000"); None or "factory" is the product's setting."""
    if text in (None, 'factory'):
        return dict(FACTORY_MS)
    part = str(text).split(',')
    top = 56000 if part[0] in ('V90', 'V92') else FACTORY_MS['max']
    return dict(mod=part[0], auto=int(part[1]) if len(part) > 1 else 1,
                min=int(part[2]) if len(part) > 2 else FACTORY_MS['min'], max=int(part[3]) if len(part) > 3 else top)


class Recording:
    """One recorded call: its audio, the order its blocks were handled in, and what the engine logged."""

    def __init__(self, path, ms=None):
        path = Path(path)
        if path.is_dir():
            found = sorted(path.glob('*.timeline.jsonl'))
            if len(found) != 1:
                raise ValueError(f'{path}: {len(found)} recorded calls; name one by its stem' if found else
                                 f'{path}: no .timeline.jsonl, so no recorded call that can be replayed')
            path = Path(str(found[0])[:-len('.timeline.jsonl')])
        self.stem = path
        self.name = path.name
        self.tx, self.rx = _audio(Path(f'{path}.tx.raw')), _audio(Path(f'{path}.rx.raw'))
        self.rows = _rows(Path(f'{path}.timeline.jsonl'))
        self.events = [e for e in _rows(Path(f'{path}.v34events.jsonl')) if 'arrival_monotonic' in e]
        self.role = 'answer' if '.answer-' in self.name else 'originate'
        call = path.parent / 'call.json'
        known = json.loads(call.read_text()) if call.exists() else {}
        self.assumed = [] if ms is not None or known.get('ms') is not None else ['AT+MS at the factory setting']
        ms = known.get('ms') if ms is None else ms
        self.ms = ms if isinstance(ms, dict) else parse_ms(ms)
        self.environment = {**known.get('product_env', {}),
                            **dict(entry.split('=', 1) for entry in known.get('extra_env', []) if '=' in entry)}
        self.auto_rate = AUTO_RATE_MODE
        if 'V34_AUTO_RATE' in self.environment:
            self.auto_rate = AUTO_RATE_MODE if self.environment['V34_AUTO_RATE'] == '1' else 0
        else:
            self.assumed.append(f'automatic rate changes in mode {AUTO_RATE_MODE}')
        self.assumed.append('V.42 on')
        if not self.rows:
            raise ValueError(f'{path}: empty timeline')
        self.start = self.rows[0]['monotonic']
        for row in self.rows:
            row['at'], row['done'] = _worked(row)
        self.rows.sort(key=lambda row: row['at'])
        self._logged = None
        self.end = max(self.seconds(row['at']) + row['samples'] / FS for row in self.rows)
        self.faults, self.whole_until = [], math.inf          # what is missing, and the second from which something is
        for direction, audio in (('tx', self.tx), ('rx', self.rx)):
            self._cover(direction, len(audio))
        self.order_file = Path(f'{path}.order.json')          # what ``fit`` found, and with which code
        self.baseline, self.place = None, {}
        if self.order_file.exists():
            self.baseline = json.loads(self.order_file.read_text())
            if self.baseline['recording'] != self.identity():
                raise ValueError(f'{self.order_file} belongs to another recording')
            self.place = self.baseline['place']

    def seconds(self, monotonic):
        return monotonic - self.start

    def _cover(self, direction, samples):
        """Every sample of the audio has to be in a block of the timeline, one after the other, and every block's
        samples in the audio. From the first block on that is not so, none of that direction is ``usable``, and the
        recording is whole only until that block came: packets can come sooner than the ones before have played."""
        at, last, whole, came = 0, 0.0, True, math.inf
        for row in sorted((r for r in self.rows if r['direction'] == direction), key=lambda r: r['sample_offset']):
            whole = whole and row['sample_offset'] == at and at + row['samples'] <= samples
            row['usable'] = whole
            if whole:
                at, last = at + row['samples'], self.seconds(row['at']) + row['samples'] / FS
            else:
                came = min(came, self.seconds(row['at']))
        if whole and at == samples and (at or direction == 'rx'):    # a call can end before the far end was heard
            return
        self.faults.append(f'{direction}: whole up to sample {at} of {samples} ({min(last, came):.2f} s)')
        self.whole_until = min(self.whole_until, last, came)

    def identity(self):
        total = hashlib.sha256()
        for part in ('tx.raw', 'rx.raw', 'timeline.jsonl', 'v34events.jsonl'):
            file = Path(f'{self.stem}.{part}')
            total.update(part.encode() + b'\0' + (file.read_bytes() if file.exists() else b'') + b'\0')
        return total.hexdigest()[:16]

    def save_baseline(self, reached, revision=None):
        """Keep the places with what they belong to: this recording, and the code they were fitted with."""
        self.baseline = dict(recording=self.identity(), code=code_identity(), revision=revision or code_revision(),
                             reached=reached, place=self.place)
        self.order_file.write_text(json.dumps(self.baseline) + '\n')

    def schedule(self):
        """Where the order of our blocks comes from, in words."""
        if self.baseline is None:
            return 'order as stamped; no baseline (--fit)'
        name = self.baseline['revision'] or 'code ' + self.baseline['code']
        reached = 'throughout' if self.baseline['reached'] is None else f"until {self.baseline['reached']:.2f} s"
        whose = 'this code' if self.baseline['code'] == code_identity() else 'other code, kept as it was'
        return f'order fitted with {whose} ({name}, as recorded {reached})'

    def other_settings(self):
        """Settings of the call that this process does not have, in words."""
        return [f'{name} is {os.environ.get(name, "not set")}, was {value} on the call'
                for name, value in sorted(self.environment.items()) if os.environ.get(name) != value]

    def logged(self):
        """By index of a received row: the events logged while the engine worked on it, when that work was last seen
        going on, and when the next block came."""
        if self._logged is None:
            index = [i for i, row in enumerate(self.rows) if row['direction'] == 'rx']
            stamps = [self.rows[i]['at'] for i in index]
            events = [[] for _ in index]
            for event in self.events:
                n = bisect.bisect_right(stamps, event['arrival_monotonic']) - 1
                if n >= 0:
                    events[n].append(event)
            self._logged = {i: (events[n], max([self.rows[i]['done']] + [e['arrival_monotonic'] for e in events[n]]),
                                stamps[n + 1] if n + 1 < len(stamps) else float('inf'))
                            for n, i in enumerate(index)}
        return self._logged


def _worked(row):
    """When the engine began with a block, and the last moment its row shows it at work on it. A row is written before
    a received block is worked on, but after it on the G.711 path (V.90, V.92)."""
    if row['context'].get('pcm_source') == 'raw_g711':
        return row['context'].get('packet_release_monotonic', row['monotonic']), row['monotonic']
    return row['monotonic'], row['monotonic']


def _block(row):
    """The name of a block in a call: its direction and where it begins."""
    return f"{row['direction']} {row['sample_offset']}"


BEFORE, EARLY, LATE = 'before', 'early', 'late'


class Order:
    """Runs our sender between, and inside, the received blocks, where the call had it.

    The sender is a thread of its own. A transmit block is stamped when it is made; the work on a received one takes
    time, and can take longer than a block lasts (building the data mode while the far end's MP is read: 200 ms). The
    blocks made meanwhile know what the receiver had decided by then and no more. The V.34 engine logs its decisions as
    it takes them, so its log puts such a block between two events of the received block's work. Which decision it still
    missed the stamps do not say, so ``place`` does, by the block's name: LATE, it is made at the later of the two
    events, or after the received block if there are none; EARLY, at the earlier one; BEFORE, ahead of the received
    block. Without a place, a block stamped while the work was seen going on goes BEFORE, one stamped after that LATE.
    A received block on the G.711 path can have the place LATE too: the engine, which reads the clock to schedule
    what it sends, read it when that work ended rather than when it began (the thread had to wait in between).
    The main loop comes by between two received blocks; it starts V.42, for one, so whether it did before or after a
    transmit block in between can show in that block. It comes by just before the later received block, unless
    ``poll`` and the earlier one's offset has the place EARLY: then right after the earlier one as well.
    ``fit`` finds the places."""

    def __init__(self, recording, transmit, place=None):
        self.transmit = transmit
        self.rows = recording.rows
        self.place = {} if place is None else place
        self.next = 0                                    # the first row not looked at yet
        self.made = set()                                # transmit rows made ahead of it, inside a received block
        self.logged = recording.logged()
        self.expected, self.last, self.end, self.sending = [], 0.0, 0.0, False

    def __iter__(self):
        while self.next < len(self.rows):
            i, self.next = self.next, self.next + 1
            if i in self.made:
                self.made.discard(i)
                continue
            row = self.rows[i]
            self.expected = []
            if row['direction'] == 'rx':
                events, self.last, self.end = self.logged[i]
                self.expected = events
                self._send(BEFORE, self.end)
                if events:
                    self._send(EARLY, events[0]['arrival_monotonic'])
            yield row

    def began(self, row):
        """When the engine read the clock for a received block."""
        return row['done'] if self.place.get(_block(row)) == LATE else row['at']

    def polled_early(self, row):
        """Whether the main loop came by right after a received block, ahead of the transmit block after it."""
        return self.place.get(_poll(row)) == EARLY

    def event(self, event):
        """The engine's event sink: ``event`` just happened in the replay."""
        if self.sending or not self.expected:
            return
        key = _event_key(event)
        for n, logged in enumerate(self.expected):
            if _event_key(logged) == key:
                self.expected = self.expected[n + 1:]
                self._send(LATE, logged['arrival_monotonic'])
                self._send(EARLY, self.expected[0]['arrival_monotonic'] if self.expected else self.end)
                return

    def _send(self, place, until):
        """Make the blocks with this place that are stamped before ``until``, and any that come before them."""
        due, last = [], 0
        for i in range(self.next, len(self.rows)):
            row = self.rows[i]
            if row['at'] >= until:
                break
            if row['direction'] == 'tx' and i not in self.made:
                due.append(i)
                if place == self.place.get(_block(row), BEFORE if row['at'] < self.last else LATE):
                    last = len(due)
        for i in due[:last]:
            self.made.add(i)
            self.sending = True
            try:
                self.transmit(self.rows[i])
            finally:
                self.sending = False


def _poll(row):
    return f"poll {row['sample_offset']}"


def _event_key(event):
    """What makes two events the same one in two runs: numbers in its text may differ."""
    return (event.get('event'), event.get('direction'), event.get('rx_sample'),
            re.sub(r'[-+0-9.]+', '#', event.get('details', {}).get('text') or '')[:60])


def undecided(recording):
    """The choices ``fit`` has, in the order of the call. Each is a dict: ``block`` and the second it was ``at``; the
    ``places`` it can have; the blocks ``after`` it that the same work may overlap; how ``likely`` it is to matter
    (0: a transmit block made while a received one was seen being worked on; 1: one made between two received
    blocks, or the main loop's turn after a received block; 2: the clock reading of a received block)."""
    out = []
    for i, (events, last, end) in recording.logged().items():
        inside = []
        for row in recording.rows[i + 1:]:
            if row['at'] >= end:
                break
            if row['direction'] == 'tx':
                inside.append(row)
        for n, row in enumerate(inside):
            out.append(dict(at=recording.seconds(row['at']), block=_block(row), places=(LATE, EARLY, BEFORE),
                            after=[_block(r) for r in inside[n + 1:]], likely=0 if row['at'] < last else 1))
        row = recording.rows[i]
        out.append(dict(at=recording.seconds(row['at']), block=_poll(row), places=(EARLY,), after=(), likely=1))
        if row['done'] > row['at']:
            out.append(dict(at=recording.seconds(row['at']), block=_block(row), places=(LATE,), after=(), likely=2))
    return sorted(out, key=lambda c: c['at'])


def moved(place, choice, where):
    """``place`` with one block put elsewhere; the blocks after it cannot be made sooner than it."""
    order = (BEFORE, EARLY, LATE)
    out = {**place, choice['block']: where}
    for block in choice['after']:
        if order.index(out.get(block, BEFORE)) < order.index(where):
            out[block] = where
    return out


def fit(recording, jobs=1, back=2.0, log=print, revision=None):
    """Find the places (see Order) with which this code transmits what was sent, as far as it can: (places, second
    it reaches, None for the end).

    Where the transmit first differs, a block shortly before is on the wrong side of a decision: try the other places
    for each and keep one that gets past, those made while the receiver was at work first. This wants the code that
    made the call; other code differs for its own reasons, and places bent until it matches would hide them. So what
    one version found, another does not change. It starts from the places saved beside the recording and saves there
    what it finds, so it can be stopped and run again."""
    if jobs < 1:
        raise ValueError(f'{jobs} jobs: at least one')
    if recording.baseline is not None and recording.baseline['code'] != code_identity():
        raise ValueError(f'{recording.order_file} was fitted with other code '
                         f"({recording.baseline['revision'] or recording.baseline['code']}); it stays as it is")
    if recording.faults:
        raise ValueError('incomplete recording: ' + '; '.join(recording.faults))
    place, choices, limit = dict(recording.place), undecided(recording), None
    while True:
        reached = replay(recording, place=dict(place), to_difference=True)['differs_at']
        recording.save_baseline(reached, revision)
        while reached is not None:
            near = [c for c in choices if reached - back <= c['at'] <= reached][::-1]
            groups = [[(choice, where) for choice in near if choice['likely'] == likely for where in choice['places']
                       if moved(place, choice, where) != place] for likely in (0, 1, 2)]
            limit = reached + 1.0
            got, best = _try(recording, place, groups, reached, back, limit, jobs)
            if best is None:
                log(f'transmit as recorded until {reached:.2f} s; no other order gets further', flush=True)
                return place, reached
            choice, where = best
            place = recording.place = moved(place, choice, where)
            recording.save_baseline(got, revision)
            log(f"{reached:.2f} s -> {got:.2f} s{' or more' if got == limit else ''}: {choice['block']} {where}", flush=True)
            if got == limit:
                break
            reached = got
        else:
            return place, None


class _Tried(Exception):
    pass


def _try(recording, place, groups, reached, back, limit, jobs):
    """Try each group of (choice, where) until one has a trial that gets past ``reached``: (second reached, trial);
    the trial is None if none does.

    The call is replayed once up to shortly before the first choice; there the process forks, and each child goes on
    with one trial. A child ends at its first difference, or at ``limit``."""
    place, writer, found = dict(place), None, (reached, None)
    running = {}                                                  # where a child's answer is read: (trial, its pid)

    def end(read, kill=False):
        _, pid = running.pop(read)
        os.close(read)
        if kill:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)

    def split(seconds, row, session):
        nonlocal writer, found
        if writer is not None or seconds < reached - back - 0.1:
            return
        for trials in groups:
            waiting = list(enumerate(trials))
            while waiting or running:
                if waiting and len(running) < jobs:
                    n, trial = waiting.pop(0)
                    read, write = os.pipe()
                    pid = os.fork()
                    if pid == 0:
                        writer = write
                        new = moved(place, *trial)
                        place.clear()
                        place.update(new)
                        return
                    os.close(write)
                    running[read] = n, pid
                    continue
                for read in select.select(list(running), [], [])[0]:    # not os.wait: other children are not ours
                    n, pid = running[read]
                    with os.fdopen(read, closefd=False) as answer:
                        got = answer.read()                       # nothing: the trial broke down
                    end(read)
                    if got and float(got) > found[0]:
                        found = float(got), trials[n]
            if found[1] is not None:
                break
        raise _Tried

    try:
        result = replay(recording, limit, split, place, to_difference=True)
        if writer is not None:
            got = result['differs_at']
            os.write(writer, repr(limit if got is None else got).encode())
    except _Tried:
        return found
    finally:
        if writer is not None:
            os._exit(0)
        for read in list(running):                                # we were stopped
            end(read, kill=True)
    return found                                                  # the call ended before the first choice


def preparation_plans(events):
    """Per INFO1c preparation of the call: the steps done by each received sample, and the sample it ended at."""
    plans = []
    for event in events:
        text = event.get('details', {}).get('text', '') if event.get('event') == 'semantic' else ''
        if text.startswith('INFO1c preparation started'):
            plans.append(dict(steps={}, end=None))
        elif plans and text.startswith('INFO1c preparation progress'):
            plans[-1]['steps'][event['rx_sample']] = int(text.rsplit(' ', 1)[1])
        elif plans and text.startswith('INFO1c preparation complete'):
            plans[-1]['end'] = event['rx_sample']
    return plans


@contextlib.contextmanager
def recorded_preparation(plans):
    """Give the INFO1c preparation the amount of work per block it had on the call, not what this computer manages."""
    import v34_startup_work as work
    whole, left = work.StartupWork, iter(plans)

    class Recorded(whole):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.plan = next(left, None)

        def advance(self, sample, **kwargs):
            if self.plan is None or self.plan['end'] is None:
                return super().advance(sample, **kwargs)
            if self.done:
                return
            self.slices += 1
            finish = sample >= self.plan['end']
            while self.result is None and (finish or self.steps_completed < self.plan['steps'].get(sample, 0)):
                try:
                    progress = next(self.steps)
                except StopIteration as completed:
                    self.result = completed.value
                    break
                self.steps_completed += 1
                if progress and 'blocks' in progress:
                    self.checkpoint = progress['blocks']
            self.done = finish                             # not sooner, though this version may need fewer steps

    work.StartupWork = Recorded
    try:
        yield
    finally:
        work.StartupWork = whole


class CallClock:
    """time.monotonic of the recorded call."""

    def __init__(self, now):
        self.now = float(now)

    def __call__(self):
        return self.now

    def set(self, now):
        self.now = max(self.now, float(now))


@contextlib.contextmanager
def recorded_clock(start):
    import media_time
    clock, real, media = CallClock(start), time.monotonic, media_time.CLOCK
    time.monotonic = clock
    media_time.CLOCK = media_time.MediaTime()
    try:
        yield clock
    finally:
        time.monotonic, media_time.CLOCK = real, media


class _NoSocket:
    """The session's media socket: a replay sends and receives nothing."""

    def getsockname(self):
        return ('0.0.0.0', 0)

    def sendto(self, *_):
        raise RuntimeError('a replay sends nothing')

    def close(self):
        pass


def make_session(recording):
    """The session modem_dce.py makes for this call, not started: no thread, no socket."""
    import modem_dce as dce
    role = recording.role
    options = dce.attach_ms_pcm_caller(dict(negotiate=False, **dce.line_from_ms(recording.ms)), role, None)
    return dce.OnlineAudioSession(_NoSocket(), ('0.0.0.0', 9), role, 'answer' if role == 'originate' else 'originate',
                                  v42=True, **options)


class MainLoop:
    """What the main loop of modem_dce.py does for a call each time it comes by. The terminal side is not replayed:
    nothing is typed, and the call is online from its CONNECT until the modem hangs up."""

    def __init__(self, session, recording):
        self.session, self.recording, self.received = session, recording, 0
        self.connected_at = None                              # when the terminal got its CONNECT
        self.ended = None                                     # why the modem hung up, if it did, and when

    def turn(self):
        import modem_dce as dce
        session, now = self.session, time.monotonic()
        session.poll(now)
        automatic, done = getattr(session, 'poll_automatic_rate', None), None
        if automatic is not None:
            done = automatic(active=self.connected_at is not None and self.ended is None,
                             mode=self.recording.auto_rate, received_chars=self.received)
        if self.ended is not None:
            return                                            # the session is only let run out
        if done is not None and done['status'] == 'failed':
            self._end('a rate change failed')
        elif self.connected_at is None and session.negotiation_complete:
            if dce.outside_ms_range(self.recording.ms, session.line_speed):
                self._end(f'{session.line_speed} bit/s is outside the AT+MS range')
            else:
                self.connected_at = self.recording.seconds(now)
        elif self.connected_at is not None and getattr(session, 'link_lost', False):
            self._end('link lost')
        elif self.connected_at is None and getattr(session, 'failed', False):
            self._end('no connection')

    def _end(self, why):
        self.ended = why, self.recording.seconds(time.monotonic())


def _texts(engine):
    """(time, text) of an engine's events; V.22 logs (name, code)."""
    out = []
    for event in getattr(engine, 'events', None) or []:
        timed = isinstance(event[0], (int, float))
        out.append((float(event[0]) if timed else None, ' '.join(map(str, event[1:] if timed else event))))
    return out


def replay(recording, until=None, watch=None, place=None, to_difference=False):
    """Replay ``recording`` for ``until`` seconds of the call (default: all of it) and say how it compares.

    ``watch(seconds, row, session)`` is called after every block, for tracing. ``place``: see Order (default: what
    ``fit`` saved beside the recording). ``to_difference``: stop at the first block that differs. An incomplete
    recording is replayed up to where something is missing. Returns a dict:

    ``reached``: the second of the call the replay got to; ``complete``: it was all of a complete recording;
    ``differs_at``, ``differs_sample``: the block, by its second, and the sample at which the transmit first was not
    the recorded one (None: it always was);
    ``connected_at``: when the terminal got its CONNECT; ``trained_at``: when the line was up, which a CONNECT does not
    have to follow; ``ended``: why and when the modem hung up; ``kind``, ``failed`` and ``events`` of the engine the
    call ended in;
    ``proven``: the same ``connected_at``, ``trained_at``, ``ended`` and ``events``, but only what had happened when the
    transmit first differed. The rest says nothing about the call."""
    environment = dict(os.environ)
    for name in ('MODEM_CAPTURE', 'MODEM_CAPTURE_REQUIRED', 'EL_MODEM_DSP_CAPTURE', 'EL_MODEM_TIMING_TRACE'):
        os.environ.pop(name, None)                            # a replay records nothing
    os.environ['EL_MODEM_FACTORY_NATIVE'] = '1'
    from g711 import linear_to_alaw, linear_to_ulaw
    result = dict(name=recording.name, blocks=0, same_blocks=0, differs_at=None, differs_sample=None, proven=None,
                  faults=recording.faults, assumed=recording.assumed,
                  schedule=recording.schedule() if place is None else 'order given')
    limit = min(math.inf if until is None else until, recording.whole_until)
    trained_at = None

    def over(row):
        return (not row['usable'] or recording.seconds(row['at']) > limit
                or to_difference and result['differs_at'] is not None)

    def state():
        chain = session._v22
        return dict(connected_at=loop.connected_at, trained_at=trained_at, ended=loop.ended,
                    events=_texts(getattr(chain, 'engine', None) or chain))
    try:
        with recorded_clock(recording.start) as clock, recorded_preparation(preparation_plans(recording.events)):
            session = make_session(recording)
            coded = bytes((linear_to_ulaw if session._g711_codec == 'pcmu' else linear_to_alaw)(v)
                          for v in recording.rx.tolist())

            def transmit(row):
                if over(row):                                 # also for one due inside a received block's work
                    return
                clock.set(row['at'])
                at, n = row['sample_offset'], row['samples']
                made = np.asarray(session._next_frame_samples(row['context']['deadline']), dtype=np.int64)
                sent = recording.tx[at:at + n].astype(np.int64)
                result['blocks'] += 1
                if np.array_equal(made, sent):
                    result['same_blocks'] += 1
                elif result['differs_at'] is None:
                    other = np.flatnonzero(made[:len(sent)] != sent[:len(made)])
                    result['differs_at'] = recording.seconds(row['at'])
                    result['differs_sample'] = at + int(other[0] if len(other) else min(len(made), len(sent)))
                    result['proven'] = state()

            loop = MainLoop(session, recording)
            order = Order(recording, transmit, recording.place if place is None else place)
            sink = getattr(session._v22, 'set_v34_event_sink', None)
            if sink is not None:
                sink(order.event)
            for row in order:
                seconds = recording.seconds(row['at'])
                if over(row):
                    break
                if row['direction'] == 'tx':
                    transmit(row)
                elif row['context'].get('pcm_source') not in ('concealment', 'packet_gap'):
                    # audio the modem made up for a lost packet is left out: it makes it up again
                    loop.turn()                          # the main loop comes by between two received blocks
                    clock.set(order.began(row))
                    loop.received += len(_receive(
                        session, coded[row['sample_offset']:row['sample_offset'] + row['samples']], row['context']) or b'')
                    if order.polled_early(row):
                        loop.turn()
                if trained_at is None and session.negotiation_complete:
                    trained_at = seconds
                if watch is not None:
                    watch(seconds, row, session)
            else:
                limit = min(limit, recording.end)
            if to_difference and result['differs_at'] is not None:
                limit = result['differs_at']
            chain = session._v22
            engine = getattr(chain, 'engine', None) or chain
            result.update(state(), reached=limit, complete=limit == recording.end and not recording.faults,
                          kind=getattr(chain, 'kind', None), rate=getattr(session, 'line_speed', None),
                          failed=getattr(engine, 'failed_reason', None) or None)
            if result['proven'] is None:
                result['proven'] = state()
            return result
    finally:
        os.environ.clear()
        os.environ.update(environment)


def _receive(session, payload, context):
    """Hand the session one recorded packet the way its jitter buffer released it."""
    timestamp, ssrc = context['timestamp'], context['ssrc']
    packet = struct.pack('!BBHII', 0x80, session._rtp_payload_type, context['sequence'], timestamp, ssrc) + payload
    if session._rtp_ssrc is None:
        session._rtp_ssrc = ssrc
    elif session._rtp_ssrc != ssrc:                           # as handle_rtp_packet does for a restarted stream
        session.receiver.note_transport_discontinuity_rx()
        session._rtp_ssrc = ssrc
        session._last_rx_timestamp = session._last_rx_payload_samples = None
    session._rx_context = dict(context)
    session._rx_arrival = context.get('received_at')
    session._last_rtp_at = time.monotonic()
    return session._decode_rtp_packet(packet)


def check_case(case, root='.', log=print):
    """Replay one case and return what is wrong with it (empty: nothing).

    A case is a dict with ``call`` (a recording, below ``root``) and any of: ``until`` (seconds to replay; the
    recording has to be that long), ``same_until`` (the transmit must be the recorded one at least this long; "end": all
    of a complete recording), ``connected`` (true: the terminal must get its CONNECT; false: it must not), ``seen`` and
    ``unseen`` (regular expressions the engine's events must and must not match), ``ms`` (AT+MS of the call, if its
    call.json does not say).

    Only what happened while the transmit was the recorded one counts. What a case asks for beyond that it does not
    get, whether something had to happen or had to stay away: the far end was answering another call by then.
    ``beyond``: true takes the rest as well, to look at what the code does with the audio; it proves nothing about a
    call, and the output says so."""
    unknown = set(case) - {'call', 'until', 'same_until', 'connected', 'seen', 'unseen', 'ms', 'note', 'beyond'}
    if unknown:
        raise ValueError(f'unknown fields in a case: {", ".join(sorted(unknown))}')
    result = replay(Recording(Path(root) / case['call'], case.get('ms')), case.get('until'))
    wrong, differs = [], result['differs_at']
    wanted, reached = case.get('until'), result['reached']
    if result['faults'] and (wanted is None or reached < wanted):
        wrong.append('incomplete recording: ' + '; '.join(result['faults']))
    elif wanted is not None and reached < wanted:
        wrong.append(f'the recording ends at {reached:.2f} s, before {wanted} s')
    want, same = case.get('same_until'), reached if differs is None else differs
    if want == 'end' and differs is None and not result['complete']:
        wrong.append(f'transmit compared only until {reached:.2f} s (wanted all of the call)')
    elif want is not None and (want == 'end' and differs is not None or want != 'end' and same < want):
        wrong.append(f'transmit {"compared only until" if differs is None else "differs from"} {same:.2f} s'
                     f'{"" if differs is None else " on"} (wanted the recorded one until {want})')
    shown = result if case.get('beyond') else result['proven']
    open_end = f'; the transmit differs from {differs:.2f} s on, and what came after shows nothing' \
        if differs is not None and not case.get('beyond') else ''
    if 'connected' in case:
        at = shown['connected_at']
        if case['connected'] and at is None:
            wrong.append('did not connect' + (f" ({shown['ended'][0]})" if shown['ended'] else '') + open_end)
        elif not case['connected'] and at is not None:
            wrong.append(f'connected at {at:.2f} s')
        elif not case['connected'] and open_end:
            wrong.append('not known whether it would connect' + open_end)
    texts = [text for _, text in shown['events']]
    for pattern in _list(case.get('seen')):
        if not any(re.search(pattern, text) for text in texts):
            wrong.append(f'no event matches {pattern!r}{open_end}')
    for pattern in _list(case.get('unseen')):
        hit = next((text for text in texts if re.search(pattern, text)), None)
        if hit is not None:
            wrong.append(f'event {hit[:120]!r} matches {pattern!r}')
        elif open_end:
            wrong.append(f'not known whether an event would match {pattern!r}{open_end}')
    log(f"{'FAIL' if wrong else 'ok  '} {case['call']}: {summary(result)}" + ''.join(f'\n       {w}' for w in wrong))
    return wrong


def _list(value):
    return [value] if isinstance(value, str) else list(value or ())


def summary(result):
    differs, proven = result['differs_at'], result['proven']

    def told(name, words):
        """``words`` with a warning if it happened only after the transmit had differed."""
        return words + (' (HYPOTHETICAL: after the transmit differed)' if proven[name] is None else '')
    if result['connected_at'] is not None:
        state = told('connected_at', f"connected at {result['connected_at']:.2f} s, {result['rate']} bit/s")
    elif result['trained_at'] is not None:
        state = told('trained_at', f"line up at {result['trained_at']:.2f} s but no CONNECT")
    else:
        state = 'not connected' + (f" ({result['failed']})" if result['failed'] else '')
    if result['ended'] is not None:
        state += ', ' + told('ended', f"hung up at {result['ended'][1]:.2f} s: {result['ended'][0]}")
    if differs is not None:
        same = f"transmit as recorded until {differs:.2f} s (sample {result['differs_sample']})"
    elif result['complete']:
        same = 'transmit as recorded throughout'
    else:
        same = f"transmit as recorded as far as replayed, {result['reached']:.2f} s"
    return f"{result['reached']:.2f} s, {result['kind']}, {state}; {same}; {result['schedule']}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('recording', nargs='?', type=Path)
    parser.add_argument('--until', type=float, help='seconds of the call to replay (default: all)')
    parser.add_argument('--ms', help='AT+MS of the call, e.g. V92,1,300,56000 (default: from call.json, else the factory setting)')
    parser.add_argument('--events', action='store_true', help="print the engine's events")
    parser.add_argument('--json', type=Path, help='write the result here')
    parser.add_argument('--fit', type=int, metavar='JOBS', help='with the code that made the call: work out the order of '
                        'our blocks against the receiver\'s decisions, on JOBS cores, and save it beside the recording')
    parser.add_argument('--revision', help='with --fit: what to call the code that made the call, where this is not a repository')
    parser.add_argument('--cases', type=Path, help='check every case of this list')
    parser.add_argument('--root', type=Path, help='directory the cases name their recordings from (default: beside the list)')
    args = parser.parse_args(argv)
    if (args.cases is None) == (args.recording is None):
        parser.error('give a recording or --cases')
    if args.fit is not None and args.fit < 1:
        parser.error('--fit needs at least one job')
    if args.cases is not None:
        cases = json.loads(args.cases.read_text())
        failed = sum(bool(check_case(case, args.root or args.cases.parent)) for case in cases)
        print(f'{len(cases) - failed} of {len(cases)} cases ok')
        return 1 if failed else 0
    recording = Recording(args.recording, args.ms)
    if args.fit is not None:
        fit(recording, args.fit, revision=args.revision)
    result = replay(recording, args.until)
    if args.events:
        for at, text in result['events']:
            print(f"  {'' if at is None else format(at, '8.2f')} {text}")
    print(summary(result))
    for fault in result['faults']:
        print(f'  incomplete recording: {fault}')
    if recording.assumed:
        print(f"  assumed, the recording does not say: {', '.join(recording.assumed)}")
    for setting in recording.other_settings():
        print(f'  setting: {setting}')
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
