"""What this call has measured, for the life of the call (dynamic adaptation, step 2).

Timers and thresholds read from here instead of constants: the rule is that every operating value
comes from this call's measurements or from what the peer advertised on it. Nothing here outlives
the call, and there are no per-peer or per-number profiles.

Round trip: each estimate keeps its source (V.34/V.90 Phase 2 RTDE, V.32 RTD, LAPM SRTT, ...) and an
uncertainty. The working value is the confidence-weighted mean. A reading that disagrees with the
others beyond their combined uncertainty is not trusted alone: it widens the margin (half the spread
of the estimates), and the disagreement is recorded as an event.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class RttEstimate:
    seconds: float
    source: str
    uncertainty: float          # one-sigma, seconds
    at: float                   # monotonic time of the reading


class CallMeasurements:
    # Outer safety limit, not an operating point: the modems already clamp measured round trips at 4 s.
    RTT_BOUND_S = 4.0
    # A source that gives no uncertainty is taken as +-25 %: a single reading of a timing event.
    DEFAULT_RELATIVE_UNCERTAINTY = 0.25
    MAX_ESTIMATES = 64          # per source; a long LAPM call samples SRTT many times

    # Arrival gaps are binned at this width up to GAP_BINS of them; longer gaps share the last bin.
    GAP_BIN_S = 0.010
    GAP_BINS = 200

    def __init__(self, clock=time.monotonic, sample_rate: int = 8000) -> None:
        self._clock = clock
        self._t0 = clock()
        self._readings: dict[str, int] = {}                 # how many of each source, MAX_ESTIMATES at most
        self._latest: dict[str, RttEstimate] = {}
        self._responses: dict[str, list[float]] = {}
        self.events: list[tuple[float, str]] = []
        self.disagreements = 0
        # path: RFC 3550 interarrival jitter, the arrival-gap distribution and timestamp loss of the media we receive
        self._fs = int(sample_rate)
        self._ssrc = None
        self._prev_arrival = None
        self._prev_ts = None
        self._jitter = 0.0                                  # seconds, RFC 3550 6.4.1 estimator
        self.packets = 0
        self.lost_samples = 0
        self.max_gap = 0.0
        self._gap_bins = [0] * self.GAP_BINS

    # -- round trip ------------------------------------------------------------------------------------------
    def note_rtt(self, seconds, source: str, uncertainty: float | None = None) -> None:
        """Record one round-trip reading. ``source`` names the measurement; the latest reading of a source
        replaces its earlier one in the working value (a source re-measures, it does not vote twice)."""
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return
        if not math.isfinite(seconds) or seconds <= 0:
            return
        seconds = min(seconds, self.RTT_BOUND_S)
        if uncertainty is None or not math.isfinite(float(uncertainty)) or uncertainty <= 0:
            uncertainty = self.DEFAULT_RELATIVE_UNCERTAINTY * seconds
        estimate = RttEstimate(seconds, str(source), float(uncertainty), self._clock())
        previous = self._latest.get(estimate.source)
        if previous is not None and abs(previous.seconds - seconds) < 1e-6 and abs(previous.uncertainty - uncertainty) < 1e-6:
            return                                          # unchanged re-report
        others = [e for s, e in self._latest.items() if s != estimate.source]
        if others:
            mean, sigma = self._combine(others)
            if abs(seconds - mean) > 2.0 * math.hypot(sigma, estimate.uncertainty):
                self.disagreements += 1
                self._event(f"round trip {seconds * 1000:.0f} ms from {source} disagrees with "
                            f"{mean * 1000:.0f} +- {sigma * 1000:.0f} ms from "
                            + ", ".join(sorted(e.source for e in others)) + ": margin widened")
        self._latest[estimate.source] = estimate
        self._readings[estimate.source] = min(self.MAX_ESTIMATES, self._readings.get(estimate.source, 0) + 1)

    @staticmethod
    def _combine(estimates) -> tuple[float, float]:
        weights = [1.0 / (e.uncertainty ** 2) for e in estimates]
        total = sum(weights)
        mean = sum(w * e.seconds for w, e in zip(weights, estimates)) / total
        sigma = math.sqrt(1.0 / total)
        spread = (max(e.seconds for e in estimates) - min(e.seconds for e in estimates)) / 2
        if len(estimates) > 1 and spread > 2.0 * sigma:
            sigma = spread                                  # the estimates disagree: trust none of them alone
        return mean, sigma

    def rtt(self) -> float | None:
        """Working round trip, seconds, or None when nothing on this call has measured it."""
        if not self._latest:
            return None
        return self._combine(list(self._latest.values()))[0]

    def rtt_uncertainty(self) -> float | None:
        if not self._latest:
            return None
        return self._combine(list(self._latest.values()))[1]

    def rtt_upper(self) -> float | None:
        """The round trip a deadline should allow for: working value plus two sigma, within the outer bound."""
        if not self._latest:
            return None
        mean, sigma = self._combine(list(self._latest.values()))
        return min(self.RTT_BOUND_S, mean + 2.0 * sigma)

    # -- path ------------------------------------------------------------------------------------------------
    def note_packet(self, arrival: float, timestamp: int, ssrc, samples: int = 160) -> None:
        """One received media packet: ``arrival`` in seconds (monotonic), ``timestamp`` its RTP timestamp, ``samples`` what
        it holds. O(1)."""
        if (ssrc == self._ssrc and self._prev_arrival is not None                  # the next one, as almost always
                and timestamp - self._prev_ts == self._prev_samples == samples):
            gap = arrival - self._prev_arrival
            change = gap - samples / self._fs
            self._jitter += ((change if change > 0. else -change) - self._jitter) / 16.0
            if gap > self.max_gap:
                self.max_gap = gap
            place = math.ceil(gap / self.GAP_BIN_S - 1e-9) - 1
            self._gap_bins[0 if place < 0 else place if place < self.GAP_BINS else self.GAP_BINS - 1] += 1
            self.packets += 1
            self._prev_arrival, self._prev_ts = arrival, timestamp
            return
        if ssrc != self._ssrc:                              # a new source restarts its clock: start the deltas over
            self._ssrc, self._prev_arrival, self._prev_ts = ssrc, None, None
        if self._prev_arrival is not None:
            advance = (int(timestamp) - self._prev_ts) & 0xFFFFFFFF
            if advance == 0 or advance >= 0x80000000:
                return                                      # duplicate or reordered: not a gap, not a jitter sample
            gap = arrival - self._prev_arrival
            transit_change = gap - advance / self._fs
            self._jitter += (abs(transit_change) - self._jitter) / 16.0
            if gap > self.max_gap:
                self.max_gap = gap
            # bin i holds gaps in (i, i + 1] widths; the tolerance keeps float noise on an exact 20 ms off the next bin
            self._gap_bins[min(self.GAP_BINS - 1, max(0, math.ceil(gap / self.GAP_BIN_S - 1e-9) - 1))] += 1
            self.lost_samples += max(0, advance - self._prev_samples)   # what the packet before did not hold
        self.packets += 1
        self._prev_arrival, self._prev_ts, self._prev_samples = float(arrival), int(timestamp), int(samples)

    def path_jitter(self) -> float | None:
        """RFC 3550 interarrival jitter, seconds, or None before two packets."""
        return self._jitter if self.packets > 1 else None

    def gap_quantile(self, q: float) -> float | None:
        """The arrival gap (seconds, bin upper edge) that fraction ``q`` of gaps do not exceed, or None."""
        total = sum(self._gap_bins)
        if not total:
            return None
        need = q * total
        run = 0
        for i, n in enumerate(self._gap_bins):
            run += n
            if run >= need:
                return min((i + 1) * self.GAP_BIN_S, self.max_gap)
        return self.max_gap

    def timing_uncertainty(self, resolution: float) -> float:
        """One-sigma uncertainty of a timing measurement made through this path: the method's own resolution and
        twice the measured interarrival jitter, combined."""
        jitter = self.path_jitter() or 0.0
        return math.hypot(float(resolution), 2.0 * jitter)

    # -- peer behaviour --------------------------------------------------------------------------------------
    def note_response(self, kind: str, seconds) -> None:
        """How long the peer took to answer a request of this kind (CM->JM, XID->response, ...)."""
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return
        if math.isfinite(seconds) and seconds >= 0:
            self._responses.setdefault(str(kind), []).append(seconds)

    def response_time(self, kind: str) -> float | None:
        values = self._responses.get(kind)
        return max(values) if values else None

    # -- reporting -------------------------------------------------------------------------------------------
    def _event(self, text: str) -> None:
        self.events.append((round(self._clock() - self._t0, 3), text))

    def report(self) -> dict:
        mean, sigma = self._combine(list(self._latest.values())) if self._latest else (None, None)
        return dict(
            rtt_ms=None if mean is None else round(mean * 1000, 1),
            rtt_uncertainty_ms=None if sigma is None else round(sigma * 1000, 1),
            rtt_sources={s: dict(ms=round(e.seconds * 1000, 1), uncertainty_ms=round(e.uncertainty * 1000, 1))
                         for s, e in sorted(self._latest.items())},
            rtt_readings=sum(self._readings.values()),
            disagreements=self.disagreements,
            responses_ms={k: [round(v * 1000, 1) for v in vals] for k, vals in sorted(self._responses.items())},
            path=dict(packets=self.packets,
                      jitter_ms=None if self.path_jitter() is None else round(self.path_jitter() * 1000, 2),
                      gap_p99_ms=None if self.gap_quantile(0.99) is None else round(self.gap_quantile(0.99) * 1000, 1),
                      gap_p999_ms=None if self.gap_quantile(0.999) is None else round(self.gap_quantile(0.999) * 1000, 1),
                      max_gap_ms=round(self.max_gap * 1000, 1), lost_samples=self.lost_samples),
            events=list(self.events),
        )
