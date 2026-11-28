"""V.90 constellation design under the digital modem's power limit (V.90 8.5.2, Tables 1 and 15).

The analogue modem chooses the PCM codes the digital modem transmits, in CPt (Phase 4 training) and CP (data).
8.5.2 requires those sets' average power, by its formula, to stay within the Table 15 limit for the maximum
digital modem transmit power in INFO0d (bits 33:37), and the data sets within the training sets' power + 3 dB.
What a digital modem does with a set over its limit is "a national matter". A Patton 3120 answered our full
128-code CPt (17 dB over its -12 dBm0 limit) with R-bar-i and then a single PCM code forever, never MP
(2026-11-22), so these limits are not optional.
"""
from __future__ import annotations

import functools
import math

import numpy as np

# 8.5.2: the data sets' average power may exceed the training sets' by at most 3 dB (a mean-square ratio).
DATA_OVER_TRAINING = 10 ** 0.3
# Table 17: the K a Phase 4 training (CPt) mapping may use.
TRAINING_K_RANGE = (6, 24)

# Table 15: maximum digital modem transmit power -0.5*(n+1) dBm0 (INFO0d bits 33:37 = n) -> limit, squared.
_TABLE15_RMS = (15124, 14276, 13480, 12724, 12012, 11340, 10708, 10108, 9544, 9008, 8504, 8028, 7580,
                7156, 6756, 6380, 6020, 5684, 5368, 5068, 4784, 4516, 4264, 4024, 3800, 3588, 3388, 3196,
                3020, 2852, 2692, 2540)


def ucode_linear(ucode: int, law: str) -> int:
    """Table 1: the linear value of a positive Ucode, i.e. its G.711 decode as signed 16-bit linear PCM.

    (In the 14-bit mu-law / 13-bit A-law units of G.711's own tables that is 4x / 8x; there is no extra scale
    on conventional PCM16 - review #1001.)
    """
    u = int(ucode)
    if not 0 <= u <= 127:
        raise ValueError("Ucode must be 0..127")
    s, q = u >> 4, u & 15
    if law.lower() == "pcmu":
        return 4 * (((2 * q + 33) << s) - 33)
    if law.lower() == "pcma":
        return 8 * ((2 * q + 1) if s == 0 else ((2 * q + 33) << (s - 1)))
    raise ValueError("law must be 'pcmu' or 'pcma'")


def power_limit(max_power_code: int) -> float:
    """Table 15's limit (a mean square) for INFO0d's maximum transmit power code (0 = -0.5 dBm0 ... 31 = -16)."""
    code = int(max_power_code)
    if not 0 <= code < len(_TABLE15_RMS):
        raise ValueError("INFO0d maximum power code must be 0..31")
    return float(_TABLE15_RMS[code]) ** 2


def average_power(sets, k: int, law: str) -> float:
    """8.5.2's average power of six per-interval sets (positive Ucodes) carrying K modulus bits."""
    if len(sets) != 6:
        raise ValueError("six data frame intervals are required")
    moduli = [len(s) for s in sets]
    if any(m < 1 for m in moduli) or 2 ** k > math.prod(moduli):
        raise ValueError("the sets cannot carry K bits (2^K > product of Mi)")
    r, ks = [2 ** k - 1], []
    for i in range(6):
        ks.append(r[i] % moduli[i])
        r.append((r[i] - ks[i]) // moduli[i])
    a = [1]
    for i in range(6):
        a.append(a[i] * moduli[i])
    total = 0
    for i in range(6):
        for j, u in enumerate(sorted(sets[i], reverse=True)):      # label 0 = the largest PCM code (5.4.4)
            if j < ks[i]:
                n = a[i] * (r[i + 1] + 1)
            elif j == ks[i]:
                n = 2 ** k - a[i] * (r[i] - r[i + 1])
            else:
                n = a[i] * r[i + 1]
            total += ucode_linear(u, law) ** 2 * n
    return total / (6 * 2 ** k)


def moduli_for(k: int) -> list[int]:
    """Six moduli as equal as possible with product >= 2^K (the smallest such)."""
    if k <= 0:
        return [1] * 6
    base = max(1, math.ceil(2 ** (k / 6)) - 1)
    moduli = [base] * 6
    i = 0
    while math.prod(moduli) < 2 ** k:
        moduli[i % 6] += 1
        i += 1
    return sorted(moduli, reverse=True)


def _levels(m: int, spacing: float, codes: tuple[int, ...], lin: np.ndarray) -> tuple[int, ...] | None:
    """M distinct codes (ascending ``codes`` with linear values ``lin``) nearest the levels spacing*(j + 1/2).

    Vectorised (2026-11-22): the first version ran ~40 ms per design in the media thread and broke the
    real-time gate at the start of Phase 4.
    """
    n = len(codes)
    if m > n:
        return None
    targets = spacing * (np.arange(m) + 0.5)
    right = np.clip(np.searchsorted(lin, targets), 0, n - 1)
    left = np.clip(right - 1, 0, n - 1)
    idx = np.where(np.abs(lin[left] - targets) <= np.abs(lin[right] - targets), left, right)
    for j in range(1, m):                       # strictly increasing
        if idx[j] <= idx[j - 1]:
            idx[j] = idx[j - 1] + 1
    for j in range(m - 1, -1, -1):              # and room for the levels above
        cap = n - (m - j) if j == m - 1 else min(n - (m - j), idx[j + 1] - 1)
        if idx[j] > cap:
            idx[j] = cap
    if idx[0] < 0 or np.any(np.diff(idx) <= 0):
        return None
    return tuple(codes[k] for k in idx)


def design(k: int, limit: float, law: str, *, allowed=None) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    allowed = None if allowed is None else tuple(sorted(set(int(u) for u in allowed)))
    return _design(int(k), float(limit), law.lower(), allowed)


@functools.lru_cache(maxsize=256)
def _design(k: int, limit: float, law: str, allowed) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Constellations for K bits within ``limit``: (selectors per interval, distinct sets), or None if none fit.

    Each distinct modulus gets one set of evenly spaced levels, as widely spaced as the power limit allows
    (found by bisection on the spacing, then checked with the exact 8.5.2 formula after snapping to Ucodes).
    """
    # mu-law Ucode 0 is excluded unless asked for: +0 and -0 decode to the same level, so its sign bit (which
    # carries data) is not observable, and a PCM path may flatten -0 to +0 (captured peer, 2026-11-10). A-law's
    # Ucode 0 is +-8, distinct, so it stays (the spec makes Ucode 0 optional either way - review #1001).
    if allowed is None:
        codes = tuple(range(1, 128)) if law == "pcmu" else tuple(range(128))
    else:
        codes = allowed
    lin = np.array([ucode_linear(u, law) for u in codes], dtype=float)
    moduli = moduli_for(k)
    if max(moduli) > len(codes):
        return None
    distinct = sorted(set(moduli), reverse=True)
    lo, hi, best = 1.0, float(ucode_linear(127, law)), None
    for _ in range(24):                          # 32256 / 2^24: far below one linear step
        spacing = (lo + hi) / 2
        sets = {m: _levels(m, spacing, codes, lin) for m in distinct}
        if any(v is None for v in sets.values()):
            hi = spacing
            continue
        if average_power([sets[m] for m in moduli], k, law) <= limit:
            best, lo = sets, spacing
        else:
            hi = spacing
    if best is None:
        return None
    order = {m: index for index, m in enumerate(distinct)}
    return tuple(order[m] for m in moduli), tuple(best[m] for m in distinct)
