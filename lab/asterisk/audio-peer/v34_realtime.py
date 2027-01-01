"""Bounded per-call timing measurements, separate from modem sample clocks.

Samples are kept in fixed-size numeric rings so packet recording does not grow
Python containers or allocate one object per observation. CPU-time sampling is
opt-in because it adds two clock reads per measured packet.
"""
import os
import threading
import time
from array import array
from collections import deque


class _Samples:
    __slots__ = ('values', 'next', 'count', 'total', 'maximum')

    def __init__(self, capacity):
        self.values = array('d', [0.0]) * capacity
        self.next = 0
        self.count = 0
        self.total = 0.0
        self.maximum = 0.0

    @property
    def size(self):
        return min(self.count, len(self.values))

    def add(self, value):
        value = float(value)
        place = self.next
        self.values[place] = value
        place += 1
        self.next = place if place < len(self.values) else 0
        self.count += 1
        self.total += value
        if value > self.maximum:
            self.maximum = value

    def add_all(self, values):
        if self.next + len(values) > len(self.values):
            for value in values:
                self.add(value)
            return
        self.values[self.next:self.next + len(values)] = array('d', values)
        self.next = (self.next + len(values)) % len(self.values)
        self.count += len(values)
        self.total += sum(values)
        self.maximum = max(self.maximum, *values)

    def report(self):
        if not self.size:
            return dict(count=0, mean=0.0, p99=0.0, maximum=0.0, p995=0.0,
                        percentile_scope='last at most 32768 observations')
        # `next` is the oldest slot once the ring has wrapped.
        if self.size == len(self.values):
            ordered = sorted(self.values[self.next:] + self.values[:self.next])
        else:
            ordered = sorted(self.values[:self.size])
        n = len(ordered)
        return dict(count=self.count, mean=self.total / self.count,
                    p99=ordered[min(n-1, int(.99*n))], maximum=self.maximum,
                    p995=ordered[min(n-1, int(.995*n))],
                    percentile_scope='last at most 32768 observations')


class RealtimeStats:
    """``add`` only notes a value; they are sorted in a batch at a time, which costs a packet far less than finding each
    its place. Both threads of a call add: a deque keeps every value, whoever takes the batch."""
    CAPACITY = 32768
    BATCH = 250

    def __init__(self, *, thread_timing=None):
        self._values = {}
        self._noted = deque()
        self._several = {names: (deque(), deque()) for names in (self.SENT, self.RECEIVED)}      # startup, data
        self._sorting = threading.Lock()
        self.started = time.monotonic()
        self.data_started = None
        if thread_timing is None:
            thread_timing = os.environ.get('EL_MODEM_THREAD_TIMING') == '1'
        if thread_timing and not callable(getattr(time, 'thread_time', None)):
            raise RuntimeError('thread CPU timing requested but time.thread_time is unavailable')
        self.thread_timing = bool(thread_timing)

    def add(self, name, value, *, data=False):
        self._noted.append((name, value, data))
        if data and self.data_started is None:
            self.data_started = time.monotonic()
        if len(self._noted) >= self.BATCH:
            self._sort_in()

    SENT = ('sender_start_lateness_seconds', 'sender_lateness_seconds', 'tx_packet_gap_seconds', 'tx_seconds')
    RECEIVED = ('queue_age_seconds', 'rx_seconds')

    def add_all(self, names, values, data):
        """``add`` of several at once, with ``values`` in the order of ``names`` (SENT or RECEIVED); a None is left
        out."""
        rows = self._several[names][1 if data else 0]
        rows.append(values)
        if data and self.data_started is None:
            self.data_started = time.monotonic()
        if len(rows) >= self.BATCH:
            self._sort_in()

    def _sort_in(self):
        with self._sorting:
            take, batch = self._noted.popleft, {}
            for _ in range(len(self._noted)):
                name, value, data = take()
                batch.setdefault((name, bool(data)), []).append(float(value))
            for names, both in self._several.items():
                for data, rows in enumerate(both):
                    take = rows.popleft
                    for name, values in zip(names, zip(*[take() for _ in range(len(rows))])):
                        batch.setdefault((name, bool(data)), []).extend(
                            [v for v in values if v is not None] if None in values else values)
            for (name, data), values in batch.items():
                if not values:
                    continue
                samples = self._values.get(('data_' if data else 'startup_') + name)
                if samples is None:
                    samples = self._values[('data_' if data else 'startup_') + name] = _Samples(self.CAPACITY)
                samples.add_all(values)

    @property
    def values(self):
        self._sort_in()
        return self._values

    def report(self):
        rows = {name: samples.report() for name, samples in self.values.items()}
        tx=rows.get('data_tx_seconds',{});rx=rows.get('data_rx_seconds',{})
        combined=dict(mean=tx.get('mean',0)+rx.get('mean',0),
                      p99_upper_budget=tx.get('p995',0)+rx.get('p995',0),
                      percentile_scope='sum of marginal TX/RX p99.5 budgets; no independence assumed')
        return dict(elapsed_seconds=time.monotonic()-self.started,measurements=rows,
                    combined_data_processing_seconds=combined,
                    thread_cpu_timing_enabled=self.thread_timing,
                    queue_age_scope='receive arrival to DSP, less declared jitter buffer')
