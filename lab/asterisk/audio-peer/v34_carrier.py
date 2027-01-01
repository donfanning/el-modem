"""Receiver-owned carrier presence in V.34 data mode.

V.34 6.6.1: in duplex the Circuit 109 level thresholds (-43/-48 dBm) do not apply, because a level detector cannot tell
the peer's signal from our own talker echo. So the decision is made on the echo-cancelled receive signal and against
this call's own measurements rather than an absolute level:

* the data level: seeded from the peer's own E/B1 as received just before data (the signal the receiver qualified
  on, at data power), then tracked over present blocks so a slow drift follows the line. Without that reference the
  watch stays unarmed: a level taken from data blocks could be silence from the very first one;
* the noise floor: that level less the data-mode SNR the receiver measured on B1 (its held-out NMSE). The equaliser's
  decision error already contains residual echo, so the floor sits above what the canceller leaves;
* the slicer between "present" and "absent" is the midpoint, in dB, of the two (as a data slicer sits between levels).

Loss is declared once the signal has stayed below that slicer for longer than the path has shown it can legitimately
drop out: the measured round trip, plus the longest packet gap the media path has measured, plus twice the longest
dropout this call has already recovered from (a path that has shown long but recoverable gaps earns a longer hold).

Detection only. The owning wrapper decides the recovery (a budgeted retrain, else the end of the call), so loss
detection and recovery grace stay separate. Party Bowl 2026-12-11 (9c1bcfee): the peer's signal fell to digital
silence (-99 dBm0) 3 s into data with RTP still flowing; nothing noticed for 10.7 s until the far end hung up.
"""
from __future__ import annotations

import math

import numpy as np


# V.34 11.5.1.1 / 11.5.2.1: a retrain starts with 70 ms of silence before its tone. That silence is the peer still
# present, so no path, however short its round trip, may hold for less (the tone then resets the watch).
RETRAIN_SILENCE_SAMPLES = 560


class CarrierWatch:
    def __init__(self, *, rtd_samples: int, held_out_nmse: float | None, path_max_gap_samples=None,
                 reference_level: float | None = None):
        self.rtd_samples = max(0, int(rtd_samples or 0))
        nmse = float(held_out_nmse) if held_out_nmse else None
        # No B1 measurement: the floor cannot be placed, so the watch stays inactive rather than guess a level.
        self.snr_db = None if not nmse or nmse <= 0 else -10.0 * math.log10(nmse)
        self._below_level = None if self.snr_db is None else 10 ** (-self.snr_db / 20)
        self._path_max_gap = path_max_gap_samples       # callable -> samples or None (the DCE's path measurement)
        # Mean square of the peer's signal: the qualified E/B1 reference, then tracked over present data blocks.
        self.level: float | None = reference_level if reference_level and reference_level > 0 else None
        self.below = 0                                  # samples continuously below the slicer
        self.longest_recovered = 0                      # longest dropout that ended with the peer's signal back
        self.lost = False
        self.lost_evidence: dict | None = None

    @property
    def active(self) -> bool:
        return self.snr_db is not None and self.level is not None

    def slicer(self) -> float | None:
        """Mean-square level halfway (in dB) between the data level and the measured noise floor."""
        if self.level is None or self.snr_db is None:
            return None
        return self.level * 10 ** (-self.snr_db / 20)

    def hold_samples(self) -> int:
        gap = self._path_max_gap() if callable(self._path_max_gap) else None
        measured = self.rtd_samples + int(gap or 0) + 2 * self.longest_recovered
        return max(measured, RETRAIN_SILENCE_SAMPLES)

    def feed(self, x) -> bool:
        """One echo-cancelled data-mode block; True once the peer's signal is judged lost (latched)."""
        count = len(x)
        if self.lost or self.snr_db is None or self.level is None or count == 0:
            return self.lost
        x = np.asarray(x, dtype=float)
        power = float(x.dot(x)) / count
        if power >= self.level * self._below_level:
            if self.below:
                self.longest_recovered = max(self.longest_recovered, self.below)
                self.below = 0
            # Track the level with a time constant of one round trip (at least one block).
            span = count if count > self.rtd_samples else self.rtd_samples
            self.level += (power - self.level) * count / span
            return False
        self.below += len(x)
        # A dropout that does not start on a block boundary darkens one more block than it lasts: the watch sees
        # the line only in blocks, so the hold carries one block of granularity.
        hold = self.hold_samples() + len(x)
        if self.below > hold:
            self.lost = True
            self.lost_evidence = dict(
                below_samples=self.below, hold_samples=hold, rtd_samples=self.rtd_samples,
                longest_recovered_samples=self.longest_recovered,
                level_dbfs=round(10 * math.log10(self.level + 1e-30), 1),
                slicer_dbfs=round(10 * math.log10(self.slicer() + 1e-30), 1),
                last_block_dbfs=round(10 * math.log10(power + 1e-30), 1), snr_db=round(self.snr_db, 1))
        return self.lost


def reference(core, x) -> None:
    """Accumulate the echo-cancelled power of the peer's E/B1 (received in stage 'data' before the data state)."""
    x = np.asarray(x, dtype=float)
    if len(x):
        total, count = getattr(core, '_carrier_reference', (0.0, 0))
        core._carrier_reference = (total + float(np.sum(x * x)), count + len(x))


def watch(core, x) -> None:
    """Feed one echo-cancelled data-mode block of a V.34 receiver core; latch ``core.lost_too_long`` on loss."""
    if getattr(core, 'lost_too_long', False):
        return
    w = getattr(core, '_carrier_watch', None)
    if w is None:
        q = getattr(core, 'rx_qualification', None) or {}
        total, count = getattr(core, '_carrier_reference', (0.0, 0))
        w = core._carrier_watch = CarrierWatch(
            rtd_samples=getattr(core, 'rtd_samples', 0) or 0, held_out_nmse=q.get('held_out_nmse'),
            path_max_gap_samples=getattr(core, '_path_max_gap', None),
            reference_level=total / count if count else None)
    if w.feed(x):
        core.lost_too_long = True
        e = w.lost_evidence
        core._ev(f"peer carrier lost: echo-cancelled signal {e['last_block_dbfs']} dBFS below the "
                 f"{e['slicer_dbfs']} dBFS slicer (data level {e['level_dbfs']}, B1 SNR {e['snr_db']} dB) for "
                 f"{e['below_samples'] / 8000:.2f} s, longer than the {e['hold_samples'] / 8000:.2f} s the path allows")
