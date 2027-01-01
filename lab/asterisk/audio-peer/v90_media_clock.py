"""Shared RTP sample/media clock mapping for V.90 engines."""

from __future__ import annotations

import math
import time
from collections import deque

import dsp_native
import media_time

FS = 8000


def _median(values: list[float]) -> float:
    """``np.median`` of a few values."""
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


def _low_percentile(values: list[float], percent: float) -> float:
    """``np.percentile`` of a few values."""
    values = sorted(values)
    at = percent / 100.0 * (len(values) - 1)
    low = int(at)
    if low + 1 == len(values):
        return values[low]
    step, part = values[low + 1] - values[low], at - low
    return values[low] + step * part if part < 0.5 else values[low + 1] - step * (1 - part)


class RtpMediaClock:
    """Map ordered RX sample positions to the local TX sample timeline.

    RTP's remote timestamp origin is unrelated to our sender's origin. Each
    admitted packet supplies its playout deadline; bounded least squares over
    those anchors estimates the remote 8 kHz clock's offset and rate. The
    caller supplies ``origin`` and ``media_at`` from the exact V.8-to-engine
    selection boundary, so this does not assume the clocks share an origin.
    """

    def __init__(self, *, origin: float, media_at: int, max_anchors: int = 64,
                 max_rate_error_ppm: float = 2000.0,
                 low_delay_percentile: float = 15.0,
                 min_fit_span_samples: int = 6400,
                 offset_step_samples: int = 80,
                 violation_epochs: int = 1):
        if (not math.isfinite(origin) or media_at < 0 or max_anchors < 2
                or not math.isfinite(float(max_rate_error_ppm))
                or float(max_rate_error_ppm) <= 0
                or isinstance(min_fit_span_samples, bool)
                or not isinstance(min_fit_span_samples, int)
                or min_fit_span_samples < 1
                or isinstance(offset_step_samples, bool)
                or not isinstance(offset_step_samples, int)
                or not 1 <= offset_step_samples <= FS
                or isinstance(violation_epochs, bool)
                or not isinstance(violation_epochs, int)
                or not 1 <= violation_epochs <= 16):
            raise ValueError("invalid RTP media clock origin or anchor limit")
        if (not math.isfinite(float(low_delay_percentile))
                or not 5.0 <= float(low_delay_percentile) <= 50.0):
            raise ValueError("RTP low-delay percentile must be in 5..50")
        self.origin = float(origin)
        self.media_at = int(media_at)
        self.max_rate_error = float(max_rate_error_ppm) * 1e-6
        self.low_delay_percentile = float(low_delay_percentile)
        self.min_fit_span_samples = min_fit_span_samples
        self.offset_step_samples = offset_step_samples
        # A fit outside the envelope raises only when this many consecutive fits, each over a fresh anchor epoch,
        # are outside it. Arrival-delay steps smaller than ``offset_step_samples`` can bend a single 64-anchor fit
        # by more than 2 % (arm 12: +2.4 % and -2.2 % at ~40-sample steps), but do not persist; a wrong sample rate does.
        self.violation_epochs = violation_epochs
        self.consecutive_violations = 0
        self.discarded_fits: list[dict] = []
        self.anchors: deque[tuple[float, float]] = deque(maxlen=max_anchors)
        self._offset_history: deque[float] = deque(maxlen=16)
        self.slope = 1.0
        self.intercept = float(media_at)
        self._last_fit: tuple[float, float, int, list[tuple[float, float]], float] | None = None

    @property
    def last_fit(self) -> dict | None:
        """The latest fit with the anchors it was made from."""
        if self._last_fit is None:
            return None
        slope, sample_span, low_count, anchors, limit = self._last_fit
        return {
            "slope": slope,
            "error_ppm": (slope - 1.0) * 1_000_000.0,
            "persistent_offset_step_samples": self.offset_step_samples,
            "configured_limit_ppm": self.max_rate_error * 1_000_000.0,
            "effective_limit_ppm": max(self.max_rate_error, 0.02) * 1_000_000.0,
            "anchor_count": len(anchors),
            "low_delay_anchor_count": low_count,
            "low_delay_percentile": self.low_delay_percentile,
            "sample_span": sample_span,
            "anchors": [
                {"rx_sample": rx, "media_sample": media, "offset_samples": media - rx, "low_delay": media - rx <= limit}
                for rx, media in anchors]}

    def observe(self, rx_at: int, context: dict) -> None:
        deadline = context.get("packet_playout_deadline_monotonic")
        if deadline is None or not math.isfinite(float(deadline)):
            raise ValueError("RTP packet lacks a finite playout deadline for V.90 timing")
        media_at = self.media_at + (float(deadline) - self.origin) * FS
        anchor = (float(rx_at), media_at)
        offset = media_at - anchor[0]
        self._offset_history.append(offset)
        if not self.anchors:
            self.anchors.append(anchor)
            self.intercept = media_at - rx_at
            return

        # Every test below asks whether medians of these lie so far apart. Nearly always they all lie closer together.
        history = list(self._offset_history)[-11:]
        steady = max(history) - min(history) < min(self.offset_step_samples, 80.0)

        # Engine selection can replay two RTP pre-roll packets whose media
        # deadlines belong to the preceding V.8 chain epoch. The first packet
        # after the handoff may therefore step by >=10 ms even though the RTP
        # sample clock is unchanged. Detect a persistent offset step as soon
        # as two old plus three new offsets are available; waiting for the
        # longer steady-state window below lets stale anchors make the playout
        # delay change look like an impossible sample rate.
        if not steady and len(self._offset_history) >= 5:
            recent = list(self._offset_history)[-5:]
            before = _median(recent[:2])
            after = _median(recent[-3:])
            if abs(after - before) >= self.offset_step_samples:
                self.anchors.clear()
                self.anchors.append(anchor)
                self._offset_history.clear()
                self._offset_history.append(offset)
                self.intercept = media_at - self.slope * rx_at
                return

        # A persistent change in packet arrival/playout delay moves the
        # offset between RTP samples and local media time without changing
        # either clock rate. Do not fit across that discontinuity: three
        # consecutive samples must establish a persistent offset step, while
        # isolated late packets remain ordinary jitter outliers.
        if not steady and len(history) >= 11:
            before = _median(history[-11:-3])
            after = _median(history[-3:])
            if abs(after - before) >= self.offset_step_samples:
                # The three-point detector may include old-epoch samples;
                # seed the new epoch with only the current anchor.
                self.anchors.clear()
                self.anchors.append(anchor)
                self._offset_history.clear()
                self._offset_history.append(offset)
                self.intercept = media_at - self.slope * rx_at
                return

        # Keep isolated early/late arrivals out of the regression. If the
        # offset change persists, the three-point step detector above starts
        # a new epoch; until then it is packet jitter, not clock evidence.
        if not steady and len(history) > 1 and abs(offset - _median(history[-9:-1])) >= 80.0:
            return
        self.anchors.append(anchor)

        # Plain numbers: for so few, twice as fast as arrays, and this runs for every packet.
        anchors = list(self.anchors)
        native = dsp_native.module("V92_NATIVE", "clock_fit")
        if native is not None:
            fitted, limit, intercept = native.clock_fit(
                anchors, self.low_delay_percentile, self.min_fit_span_samples, self.slope)
            if fitted is None:
                self.intercept = intercept
            else:
                self._take_fit(rx_at, media_at, *fitted, anchors, limit, intercept)
            return
        offsets = [media - rx for rx, media in anchors]
        # Arrival/playout deadlines can move abruptly when RTP packets arrive
        # in a burst and the jitter buffer changes its delay. Fitting all
        # anchors treats that delay step as a sample-clock-rate change. Use
        # only the low-delay envelope for the rate estimate; those samples
        # retain the sender clock while late packets contribute as positive
        # delay outliers. Wait for a sufficiently long span and at least six
        # low-delay anchors before trusting a slope.
        low_delay_limit = _low_percentile(offsets, self.low_delay_percentile)
        fit = [anchor for anchor, offset in zip(anchors, offsets) if offset <= low_delay_limit]
        sample_span = max(anchors)[0] - min(anchors)[0]
        if sample_span < self.min_fit_span_samples or len(fit) < 6:
            self.intercept = _median([media - self.slope * rx for rx, media in anchors])
            return
        x_mean = math.fsum(rx for rx, _ in fit) / len(fit)
        y_mean = math.fsum(media for _, media in fit) / len(fit)
        centered = [rx - x_mean for rx, _ in fit]
        denom = math.fsum(c * c for c in centered)
        if denom <= 0:
            raise ValueError("RTP timing anchors do not advance")
        slope = math.fsum(c * (media - y_mean) for c, (_, media) in zip(centered, fit)) / denom
        self._take_fit(rx_at, media_at, slope, sample_span, len(fit), anchors, low_delay_limit,
                       _median([media - slope * rx for rx, media in fit]))

    def _take_fit(self, rx_at, media_at, slope, sample_span, count, anchors, limit, intercept) -> None:
        self._last_fit = slope, sample_span, count, anchors, limit
        if abs(slope - 1.0) > max(self.max_rate_error, 0.02):
            self.consecutive_violations += 1
            if self.consecutive_violations < self.violation_epochs:
                if len(self.discarded_fits) < 64:
                    self.discarded_fits.append({"rx_sample": float(rx_at), "error_ppm": (slope - 1.0) * 1_000_000.0,
                                                "consecutive": self.consecutive_violations})
                self.anchors.clear()
                self.anchors.append((float(rx_at), media_at))
                self._offset_history.clear()
                self._offset_history.append(media_at - rx_at)
                self.intercept = media_at - self.slope * rx_at
                return
            raise ValueError(
                "RTP receive clock exceeds configured V.90 timing envelope "
                f"(fit={slope:.6f}, error_ppm={(slope - 1.0) * 1_000_000.0:+.0f}, "
                f"limit_ppm={max(self.max_rate_error, 0.02) * 1_000_000.0:.0f}, "
                f"anchors={len(anchors)}, low_delay={count}, "
                f"span_samples={sample_span:.0f})")
        self.consecutive_violations = 0
        self.slope = slope
        self.intercept = intercept

    def rx_to_media(self, rx_sample: int) -> int:
        if not self.anchors:
            raise RuntimeError("RTP media clock has no receive anchor")
        return int(round(self.slope * rx_sample + self.intercept))

    def media_to_rx(self, media_sample: int) -> int:
        """Map a media timestamp back to the nearest receive sample index."""
        if self.slope <= 0:
            raise ValueError("RTP media clock slope must be positive")
        return int(round((media_sample - self.intercept) / self.slope))

    def tx_now(self, now: float | None = None) -> int:
        when = media_time.now() if now is None else float(now)
        return int(round(self.media_at + (when - self.origin) * FS))
