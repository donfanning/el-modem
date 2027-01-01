"""V.92 PCM-upstream mapper (ITU-T V.92 clause 6.4): modulus encoder, precoder and
prefilter, inverse map and convolutional encoder, plus the matching digital-modem
demapper.

Offline and deterministic: it turns K scrambled bits per 12-interval data frame into
the 12 linear sample values the analogue modem sends, and back. It performs no
scrambling, framing, timing or RTP; callers supply scrambled bits and G.711-referenced
constellation levels.

Structure (Figure 1/2): data frame i=0..11; constellation frame j=i mod 6 selects one
of up to six constellation sets; trellis frame k=i mod 4. Per trellis frame the two
pairs (y0,y1),(y2,y3) of constellation-point indices go through the V.34 symbol-to-bit
map (odd-integer coordinates 2*y+1) and the V.34 convolutional encoder, whose 2T
delays become one step per trellis frame here; its output Y0 fixes the parity of the
fourth point's index.

The equivalence-class and precoder equations are transcribed from clause 6.4.2. The
V.34 trellis tables are shared with ``v34_data``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np

import dsp_native
from v34_data import TABLE13, convolutional_encoder, subset_label

INTERVALS = 12
TRELLIS_FRAME = 4


def cpd_receive_scale(gain: float) -> float:
    """Convert equalized line samples LE=G*U back to negotiated CPd point U."""
    value = float(gain)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("CPd gain must be finite and positive")
    return 1.0 / value


@dataclass(frozen=True)
class PcmUpstreamProfile:
    """Modulation parameters that CPd (Table 30) carries to the analogue modem.

    ``constellations`` holds up to six ascending tuples of positive linear levels (the
    zero point is excluded); a set of L positive levels has N = 2L points a(eta),
    -L <= eta < L, with negative eta mirroring the positive levels. ``interval_set``
    gives the set used in each of the 12 data frame intervals.
    """

    constellations: tuple[tuple[float, ...], ...]
    interval_set: tuple[int, ...]
    moduli: tuple[int, ...]
    trellis: int = 0                       # 0 = 16 state, 1 = 32, 2 = 64
    bits: int = 0                          # K, bits per data frame; 0 = the largest with 2**K <= M
    gain: float = 1.0                      # G at the prefilter output
    precoder_z1: tuple[float, ...] = ()    # z1(1..LZ1)
    precoder_p1: tuple[float, ...] = ()    # p1(1..LP1)
    prefilter_z2: tuple[float, ...] = (1.0,)   # z2(0..LZ2-1)
    prefilter_p2: tuple[float, ...] = ()   # p2(1..LP2)

    def __post_init__(self):
        if len(self.interval_set) != INTERVALS or len(self.moduli) != INTERVALS:
            raise ValueError("a data frame has 12 intervals")
        if not 1 <= len(self.constellations) <= 6:
            raise ValueError("one to six constellation sets")
        for levels in self.constellations:
            if not levels or not np.isfinite(levels).all() or any(b <= a for a, b in zip(levels, levels[1:])) or levels[0] <= 0:
                raise ValueError("constellation levels must be positive and ascending")
        if any(not 0 <= s < len(self.constellations) for s in self.interval_set):
            raise ValueError("interval refers to a missing constellation set")
        if self.trellis not in (0, 1, 2):
            raise ValueError("trellis selection must be 0, 1 or 2")
        for i, (m, s) in enumerate(zip(self.moduli, self.interval_set)):
            points = 2 * len(self.constellations[s])
            if m < 1 or (m > points if i % TRELLIS_FRAME < 3 else 2 * m > points):
                raise ValueError(f"modulus M{i}={m} does not fit its constellation")
        if self.total_modulus < 2:
            raise ValueError("M must be at least 2")
        if self.bits < 0 or (self.bits and 1 << self.bits > self.total_modulus):
            raise ValueError("K must satisfy 2**K <= M")
        if self.gain <= 0:
            raise ValueError("gain must be positive")

    @property
    def total_modulus(self) -> int:
        return prod(int(m) for m in self.moduli)       # Python int: M passes 2**63 above 41,333 bit/s

    @property
    def bits_per_frame(self) -> int:
        """K. Explicit when the data rate fixes it (clause 6.1: K = 2*(drn+17) in CPd),
        otherwise the largest value with 2**K <= M."""
        return self.bits or self.total_modulus.bit_length() - 1

    def level(self, interval: int, eta: int) -> float:
        levels = self.constellations[self.interval_set[interval]]
        n = len(levels)
        if not -n <= eta < n:
            raise ValueError("constellation index out of range")
        return levels[eta] if eta >= 0 else -levels[-eta - 1]


def modulus_encode(bits, moduli, total, sign_state: int):
    """Clause 6.4.1: K bits -> (K0..K11, new differential sign state)."""
    r = sum(int(b) << i for i, b in enumerate(bits))
    if r >= total:
        raise ValueError("bit pattern exceeds the modulus")
    sign = 1 if 2 * r > total - 1 else 0
    r0 = r if sign_state == 0 else total - 1 - r
    out = []
    for m in moduli:
        out.append(r0 % m)
        r0 //= m
    return out, sign ^ sign_state


def modulus_decode(ks, moduli, total, sign_state: int, count: int):
    """Inverse of :func:`modulus_encode`: (K0..K11) -> (bits, new sign state)."""
    # Python integers throughout: K reaches 72 bits (48,000 bit/s) and the labels arrive as numpy int64 from the
    # Viterbi arrays, whose fixed-width product wrapped from K = 64 (42,667 bit/s up): 99 of 200 frames decoded
    # wrong, so B1u failed with 0 trellis violations and the paired gate stopped at 41,333 (2026-11-27).
    r0, scale = 0, 1
    for k, m in zip(ks, moduli):
        r0 += int(k) * scale
        scale *= int(m)
    if r0 >= total:
        raise ValueError("received label exceeds the modulus")
    r = r0 if sign_state == 0 else total - 1 - r0
    sign = 1 if 2 * r > total - 1 else 0
    if r >> count:
        raise ValueError("received value exceeds the negotiated rate")
    return list(f"{r:0{count}b}"[::-1].encode().translate(_DIGITS)[:count]), sign ^ sign_state


_DIGITS = bytes(code & 1 for code in range(256))          # "0" and "1" to 0 and 1
# By the last two bits of four points: the label the trellis encoder takes.
_LABELS = [[subset_label(complex(2 * a + 1, 2 * b + 1)) for b in range(4)] for a in range(4)]


def _trellis_step(conv, etas) -> None:
    a, b, c, d = etas
    conv.step(TABLE13[_LABELS[a & 3][b & 3]][_LABELS[c & 3][d & 3]])


@lru_cache(maxsize=3)
def trellis_next(selection: int) -> np.ndarray:
    """[state, first label, second label]: the state after them. Bit i of a state is delay i; the last is Y0."""
    delays = len(convolutional_encoder(selection).d)
    states = np.arange(1 << delays)[:, None, None]
    conv = convolutional_encoder(selection)
    conv.d = [(states >> i) & 1 for i in range(delays)]
    conv.step(np.array([[TABLE13[a][b] for b in range(8)] for a in range(8)])[None])                       # every state with every pair of labels at once
    after = np.zeros((1 << delays, 8, 8), dtype=np.uint8)
    for i, bit in enumerate(conv.d):
        after |= (np.broadcast_to(bit, after.shape) << i).astype(np.uint8)
    after.setflags(write=False)
    return after


def _against(past, taps) -> float:
    """The taps times what came before, newest first. One plain addition after another, as the compiled encoder does:
    from Python 3.12 on ``sum`` rounds differently."""
    total = 0.0
    for value, tap in zip(reversed(past), taps):
        total += value * tap
    return total


class PcmUpstreamTransmitter:
    """Analogue modem side. One call to :meth:`encode_frame` per data frame."""

    def __init__(self, profile: PcmUpstreamProfile, *, record: bool = False,
                 landing=None, landing_margin: float = 0.0):
        """``landing`` maps an output sample to the value the far side will slice it as, in the same units; with it,
        a class member whose predicted landing error exceeds ``landing_margin`` of half its distance to the nearest
        other point loses to one that doesn't, before the smallest |x| decides (see :meth:`_lands_badly`)."""
        self.profile = profile
        self.conv = convolutional_encoder(profile.trellis)
        self._sign = 0
        self.levels: list[float] | None = [] if record else None   # u(n), for diagnostics
        self._u: list[float] = []
        self._x: list[float] = []
        self._v: list[float] = []
        if not 0.0 <= float(landing_margin) <= 1.0:
            raise ValueError("landing_margin is a fraction of half the point spacing in 0..1")
        self._landing, self._landing_margin = landing, float(landing_margin)
        z2 = profile.prefilter_z2
        self._main_tap = int(np.argmax(np.abs(z2)))
        # Half the distance from each point a(eta), -L <= eta < L, to its nearest neighbour, per constellation set.
        self._half = []
        for levels in profile.constellations:
            signed = np.array([-v for v in reversed(levels)] + list(levels), dtype=float)
            gaps = np.diff(signed)
            self._half.append(np.minimum(np.append(gaps, np.inf), np.insert(gaps, 0, np.inf)) / 2)

        native = None if record or landing is not None else dsp_native.module("V92_NATIVE", "V92Upstream")
        self._native = None if native is None else native.V92Upstream(
            [[-v for v in reversed(levels)] + list(levels) for levels in profile.constellations],
            list(profile.interval_set), [int(m) for m in profile.moduli], profile.bits_per_frame, profile.gain,
            [list(taps) for taps in (profile.precoder_z1, profile.precoder_p1, z2, profile.prefilter_p2)],
            [label for row in _LABELS for label in row],
            trellis_next(profile.trellis).tobytes())

    def _candidates(self, interval: int, k_value: int, parity_source: list[int]):
        profile = self.profile
        n = len(profile.constellations[profile.interval_set[interval]])
        m = profile.moduli[interval]
        if interval % TRELLIS_FRAME < 3:
            base, stride = k_value, m
        else:
            parity = (sum(parity_source) + self.conv.y0) & 1
            base, stride = 2 * k_value + parity, 2 * m
        first = base - ((base + n) // stride) * stride        # smallest eta >= -n in the class
        etas = []
        eta = first
        while eta < n:
            if eta >= -n:
                etas.append(eta)
            eta += stride
        return etas

    def _precode(self, u: float) -> float:
        p = self.profile
        # zip stops at the shorter of coefficients and history, which is the "only once k samples exist" rule.
        return u + _against(self._u, p.precoder_z1) + _against(self._x, p.precoder_p1)

    def _lands_badly(self, interval: int, eta: int, x: float) -> bool:
        """Whether x, once out of the prefilter, is predicted to land too far from its point on the far side.

        The prefilter's main tap carries x out ``_main_tap`` samples from now, together with its later taps on the x
        already sent; the earlier taps act on x not yet chosen and are left out, as is any p2 feedback. A digital path
        gain between us and the far modem makes some of its G.711 values unreachable from ours (Astound's +1.5 dB
        leaves 6 of the 60 levels of its 44,000 constellation, 2026-11-19), and at every class member there is a
        choice of two points the far side reads the same; aiming at a reachable one keeps the data."""
        if self._landing is None:
            return False
        p = self.profile
        z2 = p.prefilter_z2
        main = z2[self._main_tap]
        v = main * x + sum(c * h for c, h in zip(z2[self._main_tap + 1:], reversed(self._x)))
        sample = p.gain * v
        error = abs(self._landing(sample) - sample) / abs(p.gain * main)
        n = len(p.constellations[p.interval_set[interval]])
        return error > self._landing_margin * self._half[p.interval_set[interval]][eta + n]

    def _prefilter(self, x: float) -> float:
        p = self.profile
        v = x * p.prefilter_z2[0] if p.prefilter_z2 else 0.0
        return v + _against(self._x, p.prefilter_z2[1:]) + _against(self._v, p.prefilter_p2)

    def encode_frames(self, bits) -> list[float]:
        """``encode_frame`` for each frame of these bits, which are integers."""
        size = self.profile.bits_per_frame
        if self._native is None or len(bits) % size:
            return [v for at in range(0, len(bits), size) for v in self.encode_frame(bits[at:at + size])]
        state = sum(bit << i for i, bit in enumerate(self.conv.d))
        out, state, sign, (self._u, self._x, self._v) = self._native.encode(
            bytes(bits), state, bool(self._sign), (self._u, self._x, self._v))
        self.conv.d = [(state >> i) & 1 for i in range(len(self.conv.d))]
        self._sign = int(sign)
        return out

    def encode_frame(self, bits) -> list[float]:
        profile = self.profile
        if len(bits) != profile.bits_per_frame:
            raise ValueError(f"a data frame carries {profile.bits_per_frame} bits")
        ks, sign = modulus_encode(bits, profile.moduli, profile.total_modulus, self._sign)
        out = self.encode_intervals(ks)
        self._sign = sign
        return out

    def encode_intervals(self, ks) -> list[float]:
        """Map twelve modulus-encoder outputs K0..K11 to samples, skipping the modulus encoder.

        RM and RM' (Tables 25 and 26) are defined directly by their K values; they are trellis
        encoded and use the data-mode precoder and prefilter, so they go through the same
        selection, precoder, prefilter and convolutional encoder as data. The differential
        sign state of the modulus encoder is left alone."""
        profile = self.profile
        if len(ks) != INTERVALS or any(not 0 <= k < m for k, m in zip(ks, profile.moduli)):
            raise ValueError("twelve K values, each below its modulus")
        out: list[float] = []
        etas: list[int] = []
        for i in range(INTERVALS):
            options = self._candidates(i, ks[i], etas[:3] if i % TRELLIS_FRAME == 3 else [])
            if not options:
                raise ValueError(f"interval {i}: no constellation point in the class")
            scored = []
            for eta in options:
                u = profile.level(i, eta)
                x = self._precode(u)
                scored.append((self._lands_badly(i, eta, x), abs(x), abs(u), eta, u))
            *_, eta, u = min(scored)
            x = self._precode(u)
            v = self._prefilter(x)
            if self.levels is not None:
                self.levels.append(u)
            self._u.append(u)
            self._x.append(x)
            self._v.append(v)
            out.append(profile.gain * v)
            etas.append(eta)
            if i % TRELLIS_FRAME == 3:
                _trellis_step(self.conv, etas)
                etas = []
        keep = max(len(profile.precoder_z1), len(profile.precoder_p1),
                   len(profile.prefilter_z2), len(profile.prefilter_p2), 1)
        self._u, self._x, self._v = self._u[-keep:], self._x[-keep:], self._v[-keep:]
        return out


class PcmUpstreamReceiver:
    """Digital modem side. Input is the 12 received levels of one data frame in the
    constellation domain: the precoder is designed so the channel output equals u(n), and
    the channel gain that G compensates is the caller's to remove (the transmitter's
    output is ``gain * v``)."""

    def __init__(self, profile: PcmUpstreamProfile):
        self.profile = profile
        self.conv = convolutional_encoder(profile.trellis)
        self._sign = 0
        self.trellis_violations = 0
        # Signed levels of each set in ascending order of eta = -L .. L-1, for a binary search.
        self._signed = []
        for levels in profile.constellations:
            n = len(levels)
            self._signed.append(np.array([-levels[-eta - 1] if eta < 0 else levels[eta]
                                          for eta in range(-n, n)], dtype=float))

    def _nearest(self, interval: int, value: float) -> int:
        signed = self._signed[self.profile.interval_set[interval]]
        n = len(signed) // 2
        i = int(np.searchsorted(signed, value))
        if i <= 0:
            return -n
        if i >= len(signed):
            return n - 1
        # the nearer of the two neighbours; on a tie the lower eta (as min() over ascending eta did)
        return (i - 1 if value - signed[i - 1] <= signed[i] - value else i) - n

    def decode_frame(self, samples) -> list[int]:
        ks = self.decode_intervals(samples)
        profile = self.profile
        bits, self._sign = modulus_decode(ks, profile.moduli, profile.total_modulus,
                                          self._sign, profile.bits_per_frame)
        return bits

    def decode_intervals(self, samples) -> list[int]:
        """Recover K0..K11 from twelve samples without the modulus decoder (for RM / RM')."""
        profile = self.profile
        if len(samples) != INTERVALS:
            raise ValueError("a data frame has 12 intervals")
        ks: list[int] = []
        etas: list[int] = []
        for i, value in enumerate(samples):
            eta = self._nearest(i, value)
            m = profile.moduli[i]
            if i % TRELLIS_FRAME < 3:
                ks.append(eta % m)
            else:
                parity = eta & 1
                if parity != (sum(etas) + self.conv.y0) & 1:
                    self.trellis_violations += 1
                ks.append(((eta - parity) // 2) % m)
            etas.append(eta)
            if i % TRELLIS_FRAME == 3:
                _trellis_step(self.conv, etas)
                etas = []
        return ks


def rm_intervals(moduli, *, prime: bool = False) -> list[int]:
    """K0..K11 of RM (Table 25) or, with ``prime``, RM' (Table 26)."""
    top = [m - 1 for m in moduli]
    if not prime:
        pattern = [top[0], top[1], 0, 0, top[4], top[5], 0, 0, top[8], top[9], 0, 0]
    else:
        pattern = [0, 0, top[2], top[3], 0, 0, top[6], top[7], 0, 0, top[10], top[11]]
    return pattern


def profile_from_cpd(parsed: dict) -> PcmUpstreamProfile:
    """Turn a parsed CPd (``v92_cp.parse_cpd``) that carries all three parts into the
    mapper profile: the six selectors apply to intervals i and i+6."""
    for part in ("moduli", "constellations", "interval_sets"):
        if part not in parsed:
            raise ValueError(f"CPd has no {part}")
    precoder = parsed.get("precoder") or {}
    sets = tuple(tuple(float(v) for v in s) for s in parsed["constellations"] if s)
    return PcmUpstreamProfile(
        constellations=sets,
        interval_set=tuple(parsed["interval_sets"]) * 2,
        moduli=tuple(parsed["moduli"]),
        trellis=parsed["trellis"],
        bits=2 * (parsed["drn"] + 17) if parsed["drn"] else 0,
        gain=parsed["gain"],
        precoder_z1=tuple(precoder.get("z1", ())),
        precoder_p1=tuple(precoder.get("p1", ())),
        prefilter_z2=tuple(precoder.get("z2", (1.0,))) or (1.0,),
        prefilter_p2=tuple(precoder.get("p2", ())),
    )
