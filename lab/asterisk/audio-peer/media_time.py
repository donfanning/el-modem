"""Media time: the host's monotonic clock, disciplined to the network's 8 kHz sample clock.

A softmodem's sample clock is the network's. The DCE used to pace its transmit and time its receive with the host's
monotonic clock, which is only right if the host keeps time. A lab host's WSL VM did not (2026-11-24): its monotonic clock
ran 3.8-4.3 % slow against Windows and every other host, so the caller sent 4 % too few packets per real second; the
far end's jitter buffer filled the shortfall with slips (78-113 per call through linesim) and training failed.

``MediaTime`` learns, from the RTP stream the far end sends, how many seconds of the far end's sample clock pass per
second of the host's clock (``ratio``), and serves ``now()`` = host time scaled by that ratio. Everything that schedules
or timestamps media -- the send loop, packet arrival and playout times, the deadlines the modem engines map samples
with -- uses it, so all of them run at the network's rate whatever the host's clock does.

The estimate is the slope of each second's lowest-delay arrival against the RTP timestamp (queueing only ever delays
a packet, so the low-delay envelope follows the sender's clock), over a sliding window of seconds. A host within
``ENGAGE`` of the network keeps ratio 1.0 exactly: on a healthy host nothing changes. Ratio changes re-anchor the
clock at the current instant, so media time never jumps, only its rate changes.
"""
from __future__ import annotations

import threading
import time
from collections import deque

FS = 8000


class MediaTime:
    ENGAGE = 300e-6          # below this |ratio - 1| the host clock is trusted as it is
    LIMIT = 0.08             # beyond this the estimate is not a clock error but something else: ignore it
    BLOCK_S = 1.0            # seconds of sender time per low-delay sample
    MIN_BLOCKS = 4           # blocks before the first estimate
    KEEP_BLOCKS = 30         # sliding window
    MIN_CHANGE = 50e-6       # smaller corrections are left alone (jitter in the estimate)

    def __init__(self, raw=None):
        # time.monotonic is looked up on every call, not captured here, so a test that patches it is honoured
        self._raw = raw if raw is not None else (lambda: time.monotonic())
        self._lock = threading.Lock()
        t = self._raw()
        self._anchor = (t, t, 1.0)           # (host time, media time, ratio): one tuple, so readers see one set
        self.estimate: float | None = None   # last measured ratio, engaged or not
        self.updates = 0
        self._reset_stream(None)

    # -- time -------------------------------------------------------------------------------------------------
    def now(self) -> float:
        return self.to_media(self._raw())

    @property
    def ratio(self) -> float:
        return self._anchor[2]

    def to_media(self, raw_t: float) -> float:
        a_raw, a_media, ratio = self._anchor
        return a_media + (float(raw_t) - a_raw) * ratio

    def raw_delay(self, media_delay: float) -> float:
        """Host seconds to wait for ``media_delay`` seconds of media time to pass."""
        return media_delay / self._anchor[2]

    def _set_ratio(self, ratio: float) -> None:
        t = self._raw()
        self._anchor = (t, self.to_media(t), ratio)
        self.updates += 1

    # -- learning -----------------------------------------------------------------------------------------------
    def _reset_stream(self, ssrc) -> None:
        self._ssrc = ssrc
        self._ext = None
        self._last_ts = None
        self._block_index = None
        self._block_min = None
        self._blocks: deque[tuple[float, float]] = deque(maxlen=self.KEEP_BLOCKS)

    def observe(self, raw_arrival: float, rtp_timestamp: int, ssrc: int) -> None:
        """One received RTP packet: its arrival on the host clock and its timestamp on the sender's."""
        with self._lock:
            if ssrc != self._ssrc:
                self._reset_stream(ssrc)            # a new stream: new timestamp origin (the ratio is the host's: kept)
            ts = int(rtp_timestamp) & 0xFFFFFFFF
            if self._ext is None:
                self._ext = 0
            else:
                step = (ts - self._last_ts) & 0xFFFFFFFF
                if step == 0 or step >= 0x80000000 or step > 5 * FS:
                    if step > 5 * FS and step < 0x80000000:
                        self._reset_stream(ssrc)    # a jump in the sender's timeline: start over on this stream
                        self._ext = 0
                        self._last_ts = ts
                    return                          # late or duplicate: no new information
                self._ext += step
            self._last_ts = ts
            media_s = self._ext / FS
            offset = float(raw_arrival) - media_s   # host seconds of lateness against the sender's clock (+ origin)
            index = int(media_s // self.BLOCK_S)
            if self._block_index is None or index != self._block_index:
                if self._block_index is not None and self._block_min is not None:
                    self._blocks.append(((self._block_index + 0.5) * self.BLOCK_S, self._block_min))
                    self._update()
                self._block_index, self._block_min = index, offset
            else:
                self._block_min = min(self._block_min, offset)

    def _update(self) -> None:
        if len(self._blocks) < self.MIN_BLOCKS:
            return
        xs = [b[0] for b in self._blocks]
        ys = [b[1] for b in self._blocks]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den <= 0:
            return
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den     # host seconds per sender second, minus 1
        ratio = 1.0 / (1.0 + slope)                                          # sender seconds per host second
        self.estimate = ratio
        if abs(ratio - 1.0) > self.LIMIT:
            return
        target = 1.0 if abs(ratio - 1.0) < self.ENGAGE else ratio
        if abs(target - self.ratio) > self.MIN_CHANGE:
            self._set_ratio(target)


CLOCK = MediaTime()


def now() -> float:
    return CLOCK.now()
