"""The far end's signal may come up in steps while we are sending.

An echo canceller in the telephone network holds back whatever comes from its side while only the other side is heard,
and lets go in steps once it is sure that both are sending. On ARDA BBS (2026-12-26 and 2026-12-31, the same both times)
the answerer's phase-4 TRN arrived at a tenth of its level and reached the whole of it after 800 symbols. An equalizer
fitted across that has the wrong gain everywhere (error 0.24 of the signal, where the line gives 0.0005), the receiver
started from it never read the 16-point MP, and the call took three trainings to connect at 7200.

What TRN is we know, so the level of every stretch of it can be measured and taken out of the received audio.
"""
from __future__ import annotations

import numpy as np

BLOCK = 32                      # symbols the level is measured over
FINE = 4                        # and in the end over these
RAMP = 1.25                     # a level that changes by more than this is a ramp, not noise or a 16-point TRN's own power
STEADY = 1.06                   # within this, blocks have the same level
STEADY_BLOCKS = 4               # so many such blocks at the end: it has come up. The steps themselves can be this long
LONGEST_WAIT = 2000             # symbols of TRN after which we start with what there is


SHORTEST_TRN = 512              # 11.4.1.2.1
IS_TRN = 0.8                    # below this correlation with TRN, a block is something else: MP has begun


def _fit(rows, wanted):
    gram = rows.conj().T @ rows
    return np.linalg.solve(gram + 1e-3 * np.eye(len(gram)) * np.trace(gram).real / len(gram), rows.conj().T @ wanted)


class LevelRamp:
    """``gains``: the level of each ``block`` symbols of TRN, the last one's being 1. ``settled``: it stays there."""

    def __init__(self, gains, settled: bool, block: int = BLOCK):
        self.gains, self.settled, self.block = gains, settled, block

    @classmethod
    def measure(cls, R, known, span: int) -> "LevelRamp | None":
        """The level of ``known``, which begins at symbol 0 of ``R``. None where it holds still. ``R`` keeps its taps."""
        blocks = len(known) // BLOCK
        kept = {name: getattr(R, name) for name in ("_span", "_L") if hasattr(R, name)}
        try:
            R._span, R._L = span, 2 * span
            rows = R._design(0, blocks * BLOCK).reshape(blocks, BLOCK, -1)
        finally:
            for name, value in kept.items():
                setattr(R, name, value)
        known = np.asarray(known[:blocks * BLOCK]).reshape(blocks, BLOCK)
        power = np.sum(np.abs(known) ** 2, axis=1)
        gains, over = np.sqrt(np.sum(np.abs(rows) ** 2, axis=(1, 2)) / power), False
        for _ in range(4):
            # Fitted to what came at the level it came with, so that the noise counts the same everywhere.
            taps = _fit(rows.reshape(-1, rows.shape[2]), (known * gains[:, None] / gains.max()).ravel())
            read = rows @ taps
            match = np.sum(read * known.conj(), axis=1).real
            like = match / np.sqrt(np.sum(np.abs(read) ** 2, axis=1) * power)
            other = np.nonzero(like[SHORTEST_TRN // BLOCK:] < IS_TRN)[0]
            if len(other):
                last, over = SHORTEST_TRN // BLOCK + int(other[0]), True
                rows, known, power, match = rows[:last], known[:last], power[:last], match[:last]
            gains = np.maximum(match / power, 1e-3)
        if gains.max() / gains.min() < RAMP:
            return None
        newest = gains[-STEADY_BLOCKS:]
        settled = over or bool(newest.max() / newest.min() < STEADY)
        part = known.reshape(-1, FINE)                      # the taps are known now: where in a block was the step?
        gains = np.sum((rows @ taps).reshape(part.shape) * part.conj(), axis=1).real / np.sum(np.abs(part) ** 2, axis=1)
        return cls(np.maximum(gains / np.mean(gains[-BLOCK // FINE:]), 1e-3), settled, FINE)

    @property
    def risen(self) -> int:
        """The first symbol from which on the level is the last one's."""
        off = np.nonzero(np.abs(self.gains - 1) > STEADY - 1)[0]
        return (int(off[-1]) + 1) * self.block if len(off) else 0

    def level_out(self, x: np.ndarray, R) -> None:
        """Bring ``x``, the audio ``R`` reads, to the level of the last block from a little before the first symbol on."""
        size, first = self.block * R.spl, R.lag + (R.LEAD + R.delay - 0.5) * R.spl
        begin, end = max(0, int(first - 24 * R.spl)), min(len(x), int(first + len(self.gains) * size))
        x[begin:end] /= np.interp(np.arange(begin, end), first + (np.arange(len(self.gains)) + 0.5) * size, self.gains)
        R._bb_input_len = 0                             # all of it has to be filtered again
        R._z = R.update_baseband(x)
