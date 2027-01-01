"""Adaptive RTP playout hold from measured reordering.

The DCE releases each held packet a fixed time after its own arrival, and skips a missing packet only once newer
ones have waited that long or run that far ahead in RTP time (modem_dce._drain_rtp). So a path delay that steps
up, or a stall followed by a burst, loses nothing: only reordering does, a packet arriving after newer ones. The
hold therefore needs to cover the reordering this call shows, and no more, since every sample of hold delays the
whole receive path and with it every handshake turnaround.

Measured 2026-11-22 on every recorded path (2600.network, Astound, dialup.world, the Patton gateways and
the lab relay pair): no packet arrived after a newer one, so the hold beyond the engine floor was zero, and the
hand-set 80 ms (EL_MODEM_RTP_JITTER_MS) bought nothing. An absolute-lateness estimate, tried first, mistook a
sustained 157 ms delay step on the relay for jitter and drove the hold to its cap.

For a packet older than the newest seen in its stream, the hold it needed is the larger of
* how far newer RTP time had already arrived (the drain's skip-by-age rule), and
* how long after the first newer packet it arrived (the drain's skip-by-deadline rule).
The hold is the largest such need over a recent window, in whole 20 ms frames, capped; it grows at once, and
once the window holds nothing that large it shrinks by half the excess per interval (at least one frame). A
packet that came 1 s late is evidence the path reorders by 1 s, so it is covered; what a lone straggler must
not do is hold that delay for minutes (review-11-27: one frame per 5 s took ~4 min down from 1 s;
halving takes ~30 s after the window). Covering only a need a second packet corroborates was tried and lost a
V.32 call at 90 ms jitter: early in a call few packets have been reordered and the second-largest
underestimates the tail just while training runs. A duplicate of a packet already seen is not reordering. A new SSRC restarts the ordering reference
(timestamps are not comparable across sources); the measured needs and the hold carry over, because they
describe the network path, not the source.
The owner applies its engine floor on top of ``hold``.
"""
from __future__ import annotations

import math
from collections import deque

FRAME_SAMPLES = 160          # one 20 ms G.711 packet at 8 kHz
# The outer limit on the hold: 1 s. The hold only ever grows to the reordering this call measures, so this bounds
# adaptation and must not be its operating point. 200 ms was: under exponential delay jitter the measured need is
# several times the mean, and at a 60 ms mean the capped hold dropped 1.4 % of frames, at 120 ms 11 % (V.34 0/3;
# line-simulator jitter sweep through this rule, 2026-11-27). At 1 s both modems passed every point to 120 ms. A
# hold this deep adds its delay to the round trip, which the modems measure; they pass a 1.5 s round trip.
HOLD_CAP_SAMPLES = 8000


class AdaptiveRtpHold:
    def __init__(self, *, cap_samples: int = HOLD_CAP_SAMPLES, window_seconds: float = 30.0,
                 shrink_interval_seconds: float = 5.0, recent_packets: int = 64):
        self.cap_samples = int(cap_samples)
        self.window_seconds = float(window_seconds)
        self.shrink_interval_seconds = float(shrink_interval_seconds)
        self.hold = 0                                      # samples, a multiple of FRAME_SAMPLES
        self.changes = 0
        self.max_hold = 0
        self.reordered = 0
        self.max_need_ms = 0.0
        self.duplicates = 0
        self._ssrc = None
        self._newest = None                                # unwrapped timestamp of the newest packet
        self._recent: deque[tuple[int, float]] = deque(maxlen=int(recent_packets))  # (unwrapped ts, arrival)
        self._needs: deque[tuple[float, int]] = deque()    # (arrival, samples) for reordered packets
        self._last_change = None

    def _unwrap(self, timestamp: int) -> int:
        if self._newest is None:
            return int(timestamp)
        step = (int(timestamp) - self._newest) & 0xFFFFFFFF
        return self._newest + (step if step < 0x80000000 else step - (1 << 32))

    def note(self, arrival: float, timestamp: int, ssrc: int) -> int:
        """Record one received packet; returns the current hold in samples."""
        arrival = float(arrival)
        if ssrc == self._ssrc and not (self.hold or self._needs):           # in order, and never was anything else
            step = (int(timestamp) - self._newest) & 0xFFFFFFFF
            if 0 < step < 0x80000000:
                self._newest += step
                self._recent.append((self._newest, arrival))
                return 0
        if ssrc != self._ssrc:
            self._ssrc, self._newest = ssrc, None
            self._recent.clear()
        ts = self._unwrap(timestamp)
        if self._newest is not None and ts <= self._newest and any(t == ts for t, _ in self._recent):
            self.duplicates += 1                           # a copy of a packet already here: no new evidence
            return self.hold
        if self._newest is not None and ts < self._newest:
            newer = [seen for t, seen in self._recent if t > ts]
            wall = (arrival - min(newer)) * 8000.0 if newer else 0.0
            need = int(math.ceil(max(self._newest - ts, wall)))
            self.reordered += 1
            self.max_need_ms = max(self.max_need_ms, need / 8.0)
            self._needs.append((arrival, need))
        else:
            self._newest = ts
        self._recent.append((ts, arrival))
        horizon = arrival - self.window_seconds
        while self._needs and self._needs[0][0] < horizon:
            self._needs.popleft()
        largest = max((need for _, need in self._needs), default=0)
        target = min(self.cap_samples, int(math.ceil(largest / FRAME_SAMPLES)) * FRAME_SAMPLES)
        if target > self.hold:
            self._set(target, arrival)
        elif target < self.hold and (self._last_change is None
                                     or arrival - self._last_change >= self.shrink_interval_seconds):
            excess = (self.hold - target) // FRAME_SAMPLES
            self._set(self.hold - max(1, excess // 2) * FRAME_SAMPLES, arrival)
        return self.hold

    def _set(self, hold: int, now: float) -> None:
        self.hold = hold
        self.max_hold = max(self.max_hold, hold)
        self.changes += 1
        self._last_change = now

    def report(self) -> dict:
        return {"hold_samples": self.hold, "max_hold_samples": self.max_hold, "changes": self.changes,
                "reordered_packets": self.reordered, "duplicate_packets": self.duplicates, "max_need_ms": round(self.max_need_ms, 1),
                "window_seconds": self.window_seconds}
