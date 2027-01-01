"""ITU-T V.8 start-up negotiation (11/2000 text): ANSam, CI/CM/JM/CJ over V.21 FSK, written from the Recommendation.

``V8Negotiator`` has the surface of the SpanDSP-backed class it replaces (spandsp_v8.V8Negotiator): create it for the
calling or answering side, feed received 8 kHz samples with ``rx`` and take samples to send from ``tx``; ``status``
becomes 2 ("v8-call") when the CM/JM/CJ exchange is complete (``result`` then holds the negotiated call function,
modulation modes and protocols), 3 ("non-v8-call") when the far end does not do V.8, 4 on failure.

Implemented: ANSam with 15 Hz amplitude modulation and 450 ms phase reversals (§7.2); CM/JM/CJ with the §5-6 octet
coding and 2-identical-sequences rules (§7.3, 7.4, 8); CI as an optional call signal (§7.1); the call function,
modulation modes, protocol and PSTN access categories. LAPM is reported only when both peers indicate it. The DCE
uses that common V.8 indication to bypass V.42 ODP/ADP detection and proceed to LAPM/XID; without it, V.42 detection
remains the alternate negotiation path (§6.4 and §7.2.1 of V.8). PCM modem role availability (V.90/V.92 analogue and
digital) is negotiated explicitly. The V.90 digital-answerer engine is wired through Phase 4; the analogue-caller
prototype currently integrates Phase 2 only. V.92 digital-answer Quick Connect Phase 1 is an opt-in profile path.

Credit: the signal definitions are ITU-T's; the timings that real answerers tolerate (Te, 75 ms gaps) were checked against
SpanDSP's v8.c (LGPL, Steve Underwood) and the Smart Link modem as black-box peers. No code was copied from either.
"""

from __future__ import annotations

import math
import os

try:
    import numpy as np
except ImportError:
    # numpy ships in the image, but the engines and the test suites must stay importable on a
    # bare checkout: without it this module degrades to "V.8 unavailable" rather than raising,
    # so a caller can ask available() instead of catching ImportError at every import site.
    np = None  # type: ignore[assignment]

FS = 8000
PLAIN_ANS_S = 2.0       # unmodulated 2100 Hz for this long is plain ANS, not ANSam (V.25 tone lasts 2.6 s or more)
ANSAM_TONE_RATIO_MIN = 0.60  # allow a real AM answer tone with substantial off-tone energy after G.711/line capture
ANSAM_15HZ_MOD_MIN = 0.10    # coherent envelope component; rejects random envelope scatter in noisy plain ANS
BAUD = 300.0
# modulation flags (kept equal to spandsp_v8's constants so the engines need no change)
V8_MOD_V21, V8_MOD_V22, V8_MOD_V23, V8_MOD_V32 = 1 << 1, 1 << 2, 1 << 4, 1 << 9
V8_MOD_V34, V8_MOD_V90 = 1 << 11, 1 << 12
V8_CALL_V_SERIES = 6
V8_PROTOCOL_NONE, V8_PROTOCOL_LAPM_V42 = 0, 1
V8_LAPM_MODULATIONS = V8_MOD_V22 | V8_MOD_V32 | V8_MOD_V34
V8_PCM_ANALOG = 1 << 5
V8_PCM_DIGITAL = 1 << 6
V8_PCM_V91 = 1 << 7
V8_PCM_MASK = V8_PCM_ANALOG | V8_PCM_DIGITAL | V8_PCM_V91
V8_PSTN_ACCESS_CALL_CELLULAR = 1 << 5
V8_PSTN_ACCESS_ANSWER_CELLULAR = 1 << 6
V8_PSTN_ACCESS_DIGITAL_NETWORK = 1 << 7
def available() -> bool:
    return np is not None


STATUS_NAMES = {0: "in-progress", 1: "v8-offered", 2: "v8-call", 3: "non-v8-call", 4: "failed"}

V21_L = (980.0, 1180.0)                       # channel 1 (call): mark, space
V21_H = (1650.0, 1850.0)                      # channel 2 (answer)
SYNC_CM_JM = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
SYNC_CI = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
PREAMBLE = [1] * 10

# call function codes (§6.1): (b5, b6, b7) packed into the option bits; 6 = data (V-series modem)
_CALLF_BITS = {6: 0b110, 1: 0b001, 2: 0b010, 3: 0b100}


def _octet_bits(value: int) -> list[int]:
    return [0] + [(value >> i) & 1 for i in range(8)] + [1]


def call_function_octet(cf: int = V8_CALL_V_SERIES) -> int:
    """Category tag 1 (b0=1), b5..b7 option bits; data = b5 0, b6 1, b7 1 -> 0xC1."""
    opts = {6: (0, 1, 1), 1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1)}.get(cf, (0, 1, 1))
    return 0x01 | (opts[0] << 5) | (opts[1] << 6) | (opts[2] << 7)


def decode_call_function(octet: int) -> int:
    opts = ((octet >> 5) & 1, (octet >> 6) & 1, (octet >> 7) & 1)
    return {(0, 1, 1): 6, (1, 0, 0): 1, (0, 1, 0): 2, (0, 0, 1): 3}.get(opts, 0)


def modulation_octets(mods: int, pcm: bool = False) -> list[int]:
    """modn0 (tag 5: b5 PCM available, b6 V.34 duplex), modn1 and modn2 extension octets (§6.2, Table 4)."""
    n0 = 0x05 | ((1 if pcm else 0) << 5) | ((1 if mods & V8_MOD_V34 else 0) << 6)
    n1 = 0x10 | (1 if mods & V8_MOD_V32 else 0) | ((1 if mods & V8_MOD_V22 else 0) << 1)
    n2 = 0x10 | ((1 if mods & V8_MOD_V23 else 0) << 2) | ((1 if mods & V8_MOD_V21 else 0) << 7)
    return [n0, n1, n2]


def decode_modulations(octets: list[int]) -> int:
    mods = 0
    for i, o in enumerate(octets):
        if i == 0 and (o & 0x1F) == 0x05:
            mods |= V8_MOD_V34 if o & 0x40 else 0
        elif i == 1:
            mods |= (V8_MOD_V32 if o & 0x01 else 0) | (V8_MOD_V22 if o & 0x02 else 0)
        elif i == 2:
            mods |= (V8_MOD_V23 if o & 0x04 else 0) | (V8_MOD_V21 if o & 0x80 else 0)
    return mods


def _normalize_pcm_availability(value: int | bool) -> int:
    # Preserve the old convenience spelling pcm=True as analogue-modem
    # availability; new callers should pass the explicit role bit constants.
    if isinstance(value, bool):
        value = V8_PCM_ANALOG if value else 0
    if value < 0 or value & ~V8_PCM_MASK:
        raise ValueError("PCM availability contains unknown V.8 bits")
    return value


def _pcm_response(local: int, peer: int | None) -> int:
    """Return the locally supported role bits that pair with the peer's offer."""
    if peer is None:
        return 0
    selected = 0
    if local & V8_PCM_ANALOG and peer & V8_PCM_DIGITAL:
        selected |= V8_PCM_ANALOG
    if local & V8_PCM_DIGITAL and peer & V8_PCM_ANALOG:
        selected |= V8_PCM_DIGITAL
    if local & V8_PCM_V91 and peer & V8_PCM_V91:
        selected |= V8_PCM_V91
    return selected


def _parse_pcm_availability(octets: list[int]) -> int | None:
    for octet in octets:
        if (octet & 0x1F) == 0x07:
            return octet & V8_PCM_MASK
    return None


def _parse_pstn_access(octets: list[int]) -> int | None:
    for octet in octets:
        if (octet & 0x1F) == 0x0D:
            return octet & 0xE0
    return None


def build_message(call_function: int, mods: int, protocols: int = 0, pstn_access: bool = False,
                  pcm: int | bool = 0, pstn_access_bits: int = 0) -> list[int]:
    """One CM/JM sequence: 10 ones, the 10 synchronisation bits, then the information octets."""
    pcm_availability = _normalize_pcm_availability(pcm)
    if pcm_availability and not mods & V8_MOD_V34:
        raise ValueError("V.8 PCM modem availability requires V.34 availability")
    if not 0 <= pstn_access_bits <= 0xE0 or pstn_access_bits & 0x1F:
        raise ValueError("PSTN access bits must use only V.8 bits b5-b7")
    octets = [call_function_octet(call_function)] + modulation_octets(mods, bool(pcm_availability))
    if protocols & V8_PROTOCOL_LAPM_V42:
        octets.append(0x0A | (1 << 5))                              # protocol category, LAPM (b5)
    if pstn_access or pcm_availability or pstn_access_bits:
        octets.append(0x0D | pstn_access_bits)                      # PSTN access category
    if pcm_availability:
        octets.append(0x07 | pcm_availability)                      # PCM modem availability category
    bits = list(PREAMBLE) + list(SYNC_CM_JM)
    for o in octets:
        bits += _octet_bits(o)
    return bits


def parse_sequence(bits: list[int]) -> list[int] | None:
    """Octets of one sequence from the bits after the synchronisation word; None if the framing is wrong."""
    octets, i = [], 0
    while i + 10 <= len(bits):
        if bits[i] != 0:                                              # a one where a start bit belongs: next sequence
            break
        if bits[i + 9] != 1:
            return None
        octets.append(sum(bits[i + 1 + j] << j for j in range(8)))
        i += 10
    return octets or None


class _Fsk:
    """Phase-continuous V.21 FSK source at 300 baud with fractional bit timing, fed with a bit generator."""

    def __init__(self, tones: tuple[float, float], amp: float):
        self.tones, self.amp = tones, amp
        self.phase = 0.0
        self.bits: list[int] = []
        self.frac = 0.0
        self.cur = 1
        self.consumed = 0                                              # bits taken from ``bits`` so far

    def read(self, n: int) -> np.ndarray:
        out = np.empty(n)
        spb = FS / BAUD
        i = 0
        while i < n:
            if self.frac <= 0:
                if self.bits:
                    self.cur = self.bits.pop(0)
                    self.consumed += 1
                else:
                    self.cur = 1
                self.frac += spb
            take = min(n - i, max(1, int(math.ceil(self.frac))))
            f = self.tones[0] if self.cur else self.tones[1]
            ph = self.phase + 2 * math.pi * f * np.arange(1, take + 1) / FS
            out[i:i + take] = self.amp * np.sin(ph)
            self.phase = float(ph[-1]) % (2 * math.pi)
            self.frac -= take
            i += take
        return out


class _AnsAm:
    def __init__(self, amp: float):
        self.amp, self.n = amp, 0

    def read(self, n: int) -> np.ndarray:
        t = (self.n + np.arange(n)) / FS
        rev = np.floor(t / 0.450).astype(int) % 2                      # 180 degree phase reversal every 450 ms
        env = 1.0 + 0.2 * np.sin(2 * math.pi * 15.0 * t)               # 0.8 .. 1.2 of the average amplitude
        out = self.amp * env * np.sin(2 * math.pi * 2100.0 * t + math.pi * rev)
        self.n += n
        return out


class _FskRx:
    """Bit-level V.21 receiver: finds CM/JM sequences (or CJ) in a rolling buffer by trying several bit timings."""

    PHASES = 8

    def __init__(self, tones: tuple[float, float]):
        self.tones = tones
        self.buf = np.zeros(0)
        self.base = 0                                                 # absolute index of buf[0]
        self._mixed = np.zeros((2, 0), complex)                       # buf brought down from each tone, as far as done
        self._filtered = np.zeros((2, 0))                             # its energy, as far as audio after it was there

    def feed(self, x: np.ndarray, keep: int = 3 * FS) -> None:
        self.buf = np.concatenate([self.buf, x])
        if len(self.buf) > keep:
            cut = len(self.buf) - keep
            self.buf = self.buf[cut:]
            self.base += cut
            self._mixed, self._filtered = self._mixed[:, cut:], self._filtered[:, cut:]
        if len(self.buf) - self._mixed.shape[1] >= FS // 10:          # a first look after seconds has not all to do
            self._filter()

    _WIDTH = int(round(FS / BAUD))                                    # a bit's samples: averaged over
    _AVERAGE = np.ones(_WIDTH) / _WIDTH

    def _energies(self) -> tuple[np.ndarray, np.ndarray]:
        """Energy around each tone, averaged over one bit. Only the audio since the last call is filtered: all of it at
        every poll held our own audio back by up to 70 ms while CM was sent (half of the calls of 2026-12-26)."""
        self._filter()
        k, half, z = self._AVERAGE, self._WIDTH // 2, self._mixed
        if z.shape[1] <= 2 * self._WIDTH:
            return tuple(np.abs(np.convolve(one, k, mode="same")) ** 2 for one in z)
        last = [np.abs(np.convolve(one[-2 * half:], k, mode="full")[2 * half:3 * half]) ** 2 for one in z]
        return tuple(np.concatenate([self._filtered, last], axis=1))

    def _filter(self) -> None:
        """The part of ``_energies`` that is final: up to half a bit before the end of the audio."""
        k, half = self._AVERAGE, self._WIDTH // 2
        have = self._mixed.shape[1]
        n = np.arange(have, len(self.buf)) + self.base
        new = [self.buf[have:] * np.exp(-2j * math.pi * f * n / FS) for f in self.tones]
        self._mixed = z = np.concatenate([self._mixed, new], axis=1)
        if z.shape[1] <= 2 * self._WIDTH:
            return
        done = max(half, self._filtered.shape[1])                     # the first ones have no audio before them
        fresh = np.zeros((2, 0))
        if z.shape[1] - done > half:                                  # else nothing new since the last call
            fresh = [np.abs(np.convolve(one[done - half:], k, mode="valid")) ** 2 for one in z]
        first = [np.abs(np.convolve(one[:2 * half], k, mode="full")[half:2 * half]) ** 2 for one in z]
        self._filtered = np.concatenate([first, self._filtered[:, half:], fresh], axis=1)

    def bitstreams(self, energies=None):
        """Yield (phase, bits) for every sampling phase."""
        for phase, bits in self._bitstrings(energies):
            yield phase, list(bits)

    def _bitstrings(self, energies=None):
        """The same, the bits as bytes of 0 and 1, which search fast."""
        if len(self.buf) < 2 * FS // 10:
            return
        em, es = energies if energies is not None else self._energies()
        spb = FS / BAUD
        for p in range(self.PHASES):
            t0 = spb / 2 + p * spb / self.PHASES
            idx = (t0 + np.arange(int((len(self.buf) - t0) / spb)) * spb).astype(int)
            idx = idx[idx < len(self.buf)]
            yield p, (em[idx] > es[idx]).astype(np.uint8).tobytes()

    def _sequences_resync(self, energies=None) -> list[list[int]]:
        """CM/JM sequences read as asynchronous characters, re-timed on every start bit as a UART does.

        The fixed-phase reader below samples the whole buffer on one bit grid, so a sender whose 300 baud clock is
        off drifts out of the bit centres within a few octets. A real answerer did this: Neo-Vintage BBS (2026-12-08,
        through two trunks) sent JM at 298.15 baud (-0.6 %), and every JM after its first octet framed wrongly, so V.8
        never completed and the call timed out. Its JM also put an extra stop bit between some octets, which async
        framing allows. Here each character is sampled from its own start-bit edge, idle ones between characters
        are skipped, and about nine idle ones (the next sequence's preamble) end the sequence, so every result is
        bounded."""
        if len(self.buf) < 2 * FS // 10:
            return []
        em, es = energies if energies is not None else self._energies()
        d = (em > es).astype(np.int8)
        spb = FS / BAUD
        n = len(d)
        sync = list(SYNC_CM_JM)

        edges = np.nonzero((d[:-1] == 1) & (d[1:] == 0))[0] + 1
        # A sequence begins at an edge after at least eight bits' time that is four fifths ones.
        total = np.concatenate([[0], np.cumsum(d, dtype=np.int64)])
        since = np.maximum(0, (edges - 9 * spb).astype(int))
        starts = edges[(edges - since >= 8 * spb) & (total[edges] - total[since] >= 0.8 * (edges - since))]

        # Of these, the ones that the sync pattern follows: noise has over a thousand edges in three seconds.
        heads = (starts[:, None] + (np.arange(len(sync)) + 0.5) * spb).astype(int)
        whole = heads[:, -1] < n
        starts = starts[whole][(d[heads[whole]] == sync).all(axis=1)]

        def first(among, start, limit):
            at = np.searchsorted(among, max(0, start) + 1)
            return int(among[at]) if at < len(among) and among[at] < min(n, limit) else None

        def bits_from(edge, count):
            idx = (edge + (np.arange(count) + 0.5) * spb).astype(int)
            return None if idx[-1] >= n else d[idx].tolist()

        found: list[list[int]] = []
        i = 0
        while True:
            edge = first(starts, i, n)
            if edge is None:
                break
            pos = edge + len(sync) * spb
            octets: list[int] | None = []
            while True:
                nxt = first(edges, int(pos - spb / 2), int(pos + 8.5 * spb))
                if nxt is None:                                       # idle ones: the sequence is complete
                    break
                char = bits_from(nxt, 10)
                if char is None:                                      # runs past the buffer: not complete yet
                    octets = None
                    break
                if char[0] != 0 or char[9] != 1:
                    octets = None
                    break
                octets.append(sum(char[1 + j] << j for j in range(8)))
                pos = nxt + 10 * spb
            if octets:
                found.append(octets)
            i = int(pos)
        return found

    def sequences(self, *, bounded=False) -> list[list[int]]:
        """Every complete CM/JM sequence (list of octets) seen at the best phase, or by start-bit re-timing when
        that decodes at least as many octets (a peer whose bit clock is off; see ``_sequences_resync``)."""
        if len(self.buf) < 2 * FS // 10:
            return []
        energies = self._energies()                                   # one filter pass shared by both readers
        resync = self._sequences_resync(energies)
        best: list[list[int]] = []
        ones = bytes(PREAMBLE)
        want = bytes(PREAMBLE + SYNC_CM_JM)
        for _, bits in self._bitstrings(energies):
            found, i = [], bits.find(want)
            while i >= 0:
                octets = parse_sequence(bits[i + 20:])
                end = i + 20 + 10 * len(octets or ())
                if octets and (not bounded or bits[end:end + len(ones)] == ones):
                    found.append(octets)
                    i = bits.find(want, end)
                else:
                    i = bits.find(want, i + 1)
            if len(found) > len(best):
                best = found
        # Prefer the re-timed reading when it decodes at least as much: its sequences are framing-checked and
        # bounded, while the fixed-phase reader can return the same number of sequences cut short at an idle bit.
        if resync and sum(map(len, resync)) >= sum(map(len, best)):
            return resync
        return best

    def quick_connect_sequences(self) -> list[dict]:
        """Decode complete V.92 QC sequences from the best V.21 bit timing."""
        import v92_quick_connect as qc

        best: list[dict] = []
        prefix = bytes(qc.ONES + qc.SYNC)
        for _, bits in self._bitstrings():
            found, i = [], -1
            while 0 <= (i := bits.find(prefix, i + 1)) <= len(bits) - 60:
                parsed = (qc.parse(bits[i:i + 70]) if i + 70 <= len(bits)
                          else None)
                if parsed is None:
                    parsed = qc.parse(bits[i:i + 60])
                if parsed is not None:
                    found.append(parsed)
            if len(found) > len(best):
                best = found
        return best

    def cj(self) -> bool:
        """CJ: three consecutive octets of zeros with start and stop bits (§3.5).

        The final stop bit is not required: CJ ends the caller's V.21 transmission, and when the carrier stops on
        that bit the demodulator returns 0 for it (a SmartLink caller, 2026-11-23: we missed CJ, kept sending JM and
        never left V.8 while it ran V.34). Two framed zero octets plus the third's start and data bits cannot occur in
        CM (no CM octet is zero) or in silence (the two stop bits are marks).
        """
        want = bytes((_octet_bits(0) * 3)[:29])
        for _, bits in self._bitstrings():
            i = -1
            while (i := bits.find(want, i + 1)) >= 0:
                if i == 0 or bits[i - 1] == 1:
                    return True
        return False


class V8Negotiator:
    def __init__(self, calling_party: bool, modulations: int = V8_MOD_V32, protocols: int = V8_PROTOCOL_NONE,
                 send_ci: bool = False, call_function: int = V8_CALL_V_SERIES, amplitude: float = 2500.0,
                 ans_delay: float = 0.2, pcm_availability: int | bool = 0,
                 pstn_access_bits: int = 0, v92_quick_connect: bool = False):
        self.calling = calling_party
        self.mods, self.protocols, self.cf = modulations, protocols, call_function
        self.pcm_availability = _normalize_pcm_availability(pcm_availability)
        if self.pcm_availability and not self.mods & V8_MOD_V34:
            raise ValueError("PCM modem availability requires V.34 availability")
        if not 0 <= pstn_access_bits <= 0xE0 or pstn_access_bits & 0x1F:
            raise ValueError("PSTN access bits must use only V.8 bits b5-b7")
        self.pstn_access_bits = pstn_access_bits
        if type(v92_quick_connect) is not bool:
            raise ValueError("v92_quick_connect must be boolean")
        if v92_quick_connect and (calling_party or self.pcm_availability != V8_PCM_DIGITAL
                                  or not self.mods & V8_MOD_V34):
            raise ValueError("V.92 Quick Connect requires a V.34 digital answerer profile")
        self.v92_quick_connect = v92_quick_connect
        self.quick_connect_request: dict | None = None
        self.quick_connect_attempted = False
        if not (self.mods & V8_LAPM_MODULATIONS):
            self.protocols &= ~V8_PROTOCOL_LAPM_V42
        self.send_ci = send_ci
        self.status = 0
        self.result: dict | None = None
        self.single_jm = False
        self.amp = amplitude
        self.t = 0                                                    # samples consumed by tx()
        self.rx_t = 0
        self.stage_times: dict[str, int] = {}
        self._am_votes = 0
        self._tx = None                                               # current transmit source
        self._rx = _FskRx(V21_H if calling_party else V21_L)
        self._rx_cj = _FskRx(V21_L)
        self._stage = "wait_ans" if calling_party else "silence"
        self._stage_t = 0
        self._tone: list[float] = []                                  # ANSam analysis blocks (calling side)
        self._tone_n = 0
        self._ans_seen_at: int | None = None
        self._plain_since: int | None = None
        self.ans_wait_from = 0             # receive sample the 12 s wait for an answer tone counts from
        self.plain_ans = False
        self._jm: list[int] | None = None
        self._seqs_checked = 0
        self._ans_delay = ans_delay
        self._cj_poll = 0
        self.cj_missed = False             # JM ended by CM's absence, not CJ (V.8 8.2.3)
        self.cj_repeats = 0
        if calling_party:
            self._tx = None                                           # silence until ANSam
        else:
            self._tx = None

    # -- public --------------------------------------------------------------------------------------------
    @property
    def status_name(self) -> str:
        return STATUS_NAMES.get(self.status, str(self.status))

    def close(self) -> None:
        self._tx = None

    def tx(self, count: int) -> list[int]:
        out = np.zeros(count)
        if self._tx is not None and self.status in (0, 1):
            out = self._tx.read(count)
        self.t += count
        self._advance_tx()
        return np.clip(np.round(out), -32768, 32767).astype(int).tolist()

    def rx(self, samples) -> int:
        x = np.asarray(samples, dtype=float)
        self.rx_t += len(x)
        if self.calling:
            self._rx_calling(x)
        else:
            self._rx_answering(x)
        return 0

    # -- transmit sequencing ---------------------------------------------------------------------------------
    def _set(self, stage: str) -> None:
        self._stage, self._stage_t = stage, self.t
        self.stage_times.setdefault(stage, self.t)          # for the peer's response times (CallMeasurements)

    def _advance_tx(self) -> None:
        st = self._stage
        if self.calling:
            if st == "te" and self.t - self._stage_t >= int(0.6 * FS):          # Te >= 0.5 s of silence (§8.1.1)
                src = _Fsk(V21_L, self.amp)
                msg = build_message(self.cf, self.mods, self.protocols,
                                    pcm=self.pcm_availability,
                                    pstn_access_bits=self.pstn_access_bits)
                src.bits = msg * 400
                self._tx = src
                self._set("cm")
            elif st == "cj_pending" and self._tx is not None and not self._tx.bits:
                self._tx = None
                # V.8 §8.1.2 requires 75 ± 5 ms with no signal after CJ before
                # the selected modulation's call signal. V.34 has its own
                # startup timing, but lower-rate choices such as V.21 do not;
                # keep the gap in V.8 so every selected modulation gets it.
                self._set("post_cj")
            elif st == "post_cj" and self.t - self._stage_t >= int(0.075 * FS):
                self._finish()
            elif st == "wait_ans" and self.send_ci and self._tx is None and self.t > FS:
                src = _Fsk(V21_L, self.amp)
                ci = list(PREAMBLE) + list(SYNC_CI) + _octet_bits(call_function_octet(self.cf))
                src.bits = ci * 4 + [1] * int(0.5 * FS / BAUD * 8)
                self._tx = src
        else:
            if st == "silence" and self.t >= int(self._ans_delay * FS):
                self._tx = _AnsAm(self.amp)
                self._set("ansam")
            elif st == "ansam" and self.t - self._stage_t >= int(5.0 * FS):
                self.status = 3                                                  # no CM within 5 s: not a V.8 call
            elif st == "jm_cj_wait":
                pass
            elif st == "post_cj" and self.t - self._stage_t >= int(0.075 * FS):
                self._finish()

    def _finish(self) -> None:
        self._tx = None
        self.status = 2
        self._set("done")

    # -- calling side -----------------------------------------------------------------------------------------------
    def _ansam_present(self) -> tuple[bool, bool]:
        """(tone present, amplitude modulated) over the recent blocks."""
        blk = 80
        need = blk * 40
        if len(self._rx.buf) < need:
            return False, False
        x = self._rx.buf[-need:]
        n = np.arange(len(x)) + self._rx.base + len(self._rx.buf) - len(x)
        z = x * np.exp(-2j * math.pi * 2100.0 * n / FS)
        env = np.abs(z[:len(z) // blk * blk].reshape(-1, blk).sum(axis=1)) / blk * 2
        tot = np.sqrt(np.mean(x ** 2) * 2) + 1e-9
        tone = float(np.median(env)) / tot > ANSAM_TONE_RATIO_MIN and tot > 40
        if not tone:
            self._am_votes = 0
            return False, False
        # Lost audio arrives as silence inside the tone (a phase reversal inside a block only cancels the 2100 Hz). Those blocks and their neighbours say nothing about its AM, so
        # they are left out; counted, three short losses in the first 0.7 s held our CM back by 0.5 s, and the answerer
        # ended its tone just before its JM was due (2026-12-30). A window that begins before the tone does is still
        # judged with its silence.
        power = np.sum(x.reshape(-1, blk) ** 2, axis=1)
        low = power < 0.1 * float(np.median(power))
        lost = low & (np.cumsum(~low) >= 3)
        lost[1:] |= lost[:-1].copy()
        lost[:-1] |= lost[1:].copy()
        heard = env[~lost]
        level = float(np.mean(heard)) + 1e-9
        depth = (float(np.percentile(heard, 90)) - float(np.percentile(heard, 10))) / level
        # Percentile spread alone mistakes broadband noise for modulation. Require energy at
        # ANSam's defining 15 Hz envelope rate; six cycles fit in this 400 ms analysis window.
        # What is heard after a loss need not follow on in time, so each stretch has a phase of its own.
        explained = 0.0
        edges = np.flatnonzero(np.diff(np.concatenate(([True], lost, [True])).astype(int)))
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start >= 7:                                             # one cycle
                turn = 2 * math.pi * 15.0 * np.arange(end - start) * (blk / FS)
                wave = np.stack([np.cos(turn), np.sin(turn)], 1)
                part = env[start:end] - level
                explained += float(part @ wave @ np.linalg.solve(wave.T @ wave, wave.T @ part))
        mod_15 = math.sqrt(2 * explained / len(heard)) / level
        # Short stretches fit noise too; with losses, the 15 Hz must be most of what moves.
        clear = not lost.any() or explained > .7 * float(np.sum((heard - level) ** 2))
        # A window that straddles silence -> tone looks deeply modulated (p10 near zero) without being AM.
        # ANSam's envelope never falls near zero, so such a window is not a vote for AM.
        onset = float(np.percentile(heard, 10)) < 0.3 * level
        am_now = (len(heard) >= len(env) // 2 and depth > 0.15 and mod_15 > ANSAM_15HZ_MOD_MIN and clear
                  and not onset)
        # ANSam keeps its 15 Hz AM for at least ~2.6 s; a momentary AM-like
        # swell on plain ANS must not trigger V.8. Require several consecutive
        # moderately-spaced positive windows before concluding "V.8 present".
        if am_now:
            self._am_votes += 1
        else:
            self._am_votes = 0
        return True, self._am_votes >= 3

    def _rx_calling(self, x: np.ndarray) -> None:
        self._rx.feed(x)
        self._rx_cj.feed(x)
        st = self._stage
        if st == "wait_ans":
            present, am = self._ansam_present()
            if present and am:
                self._ans_seen_at = self.rx_t
                self._plain_since = None
                self._tx = None
                self.status = 1
                self._set("te")
            elif present:
                # Steady 2100 Hz without AM is plain ANS (V.25): no V.8 partner. ANSam keeps its AM for 5 s, so
                # PLAIN_ANS_S of unmodulated tone is decisive. The chain decides what to do with it (see autochain).
                if self._plain_since is None:
                    self._plain_since = self.rx_t
                elif self.rx_t - self._plain_since >= int(PLAIN_ANS_S * FS):
                    self.plain_ans = True
            else:
                self._plain_since = None
            # No answer tone 12 s after the call started, or after the far end last played something that was
            # not a modem (ringback, a chime; the calling chain moves ``ans_wait_from``): no V.8 partner.
            if self.rx_t - self.ans_wait_from > 12 * FS and self.status == 0:
                self.status = 3
        elif st == "cm":
            if self.rx_t - self._cj_poll < FS // 10:
                return
            self._cj_poll = self.rx_t
            seqs = self._rx.sequences(bounded=True)
            for a, b in zip(seqs, seqs[1:]):
                if a == b and self._usable_jm(a):
                    self._on_jm(a)
                    return
            if self._answerer_left_v8():
                # A peer that has already switched to Tone A may supply no closing preamble.
                seqs = self._rx.sequences()
                if seqs and self._usable_jm(seqs[-1]) and self._jm_mods(seqs[-1]) & self.mods & V8_MOD_V34:
                    self.single_jm = True
                    self._on_jm(seqs[-1])
                    return
            if self.rx_t - self._stage_t > 0 and self.t - self._stage_t > int(8 * FS):
                self.status = 4

    def _answerer_left_v8(self) -> bool:
        """One valid JM was decoded, but no second, and the answerer now sends V.34 tone A (2400 Hz) instead.

        A pool answerer (dialup.world, 2026-10-07) sent a single JM and went straight to tone A without waiting for
        CJ; waiting for the second identical JM (§8.1.2) then never ends. Treat it as JM received: send CJ and
        carry on. A V.8 answerer that repeats JM is unaffected (two sequences complete it first); V34_V8_SINGLE_JM=0
        disables this.
        """
        if os.environ.get("V34_V8_SINGLE_JM", "1") == "0":
            return False
        n = int(0.4 * FS)
        if len(self._rx.buf) < n:
            return False
        x = self._rx.buf[-n:]
        tone = np.abs(np.sum(x * np.exp(-2j * math.pi * 2400.0 * np.arange(n) / FS))) / n * 2
        rms = math.sqrt(float(np.mean(x ** 2)) * 2)
        return rms > 40 and tone / (rms + 1e-9) > 0.8

    @staticmethod
    def _jm_mod_octets(octets):
        for i, octet in enumerate(octets[1:], 1):
            if octet & 0x1f == 5:
                end = i + 1
                while end < len(octets) and octets[end] & 0x38 == 0x10:
                    end += 1
                return octets[i:end]
        return []

    def _jm_mods(self, octets):
        return decode_modulations(self._jm_mod_octets(octets))

    def _usable_jm(self, octets):
        if not octets or octets[0] & 0x1f != 1:
            return False
        # For our data CM, even a no-common-mode JM carries modulation octets.
        return self.cf != V8_CALL_V_SERIES or bool(self._jm_mod_octets(octets))

    def _on_jm(self, octets: list[int]) -> None:
        cf = decode_call_function(octets[0])
        mods = self._jm_mods(octets) & self.mods
        peer_protocols = V8_PROTOCOL_LAPM_V42 if any(
            (o & 0x1F) == 0x0A and (o >> 5) & 1 for o in octets
        ) else 0
        # JM describes the common protocol set, not an independent peer offer.
        # Never report LAPM unless this caller also placed it in its CM.
        prot = (self.protocols & peer_protocols
                if mods & V8_LAPM_MODULATIONS else V8_PROTOCOL_NONE)
        peer_pcm = _parse_pcm_availability(octets)
        negotiated_pcm = (_pcm_response(self.pcm_availability, peer_pcm)
                          if mods & V8_MOD_V34 else 0)
        self.result = {"status": 2, "call_function": cf, "modulations": mods, "protocols": prot, "tone": 5,
                       "jm_octets": list(octets),
                       "pcm": peer_pcm is not None, "pcm_availability": peer_pcm,
                       "pcm_negotiated": bool(negotiated_pcm),
                       "pcm_negotiated_bits": negotiated_pcm,
                       "pcm_local_availability": self.pcm_availability,
                       "pstn_access_bits": _parse_pstn_access(octets)}
        # finish the octet in progress (§8.1.2), then CJ = 3 octets of zeros, then 75 ms of silence
        src = self._tx if isinstance(self._tx, _Fsk) else _Fsk(V21_L, self.amp)
        msg_len = len(build_message(self.cf, self.mods, self.protocols,
                                    pcm=self.pcm_availability,
                                    pstn_access_bits=self.pstn_access_bits))
        # CJ's first start bit must follow a mark. In the ten-ones preamble it does already; inside the synchronisation
        # word (0000001111) the zeros already sent would run into it, the answerer would frame only two zero octets and
        # keep sending JM (the desk circuit, 2026-12-03: one call in ten), so the word is finished first: it ends in
        # ones. Inside an octet, its remaining bits up to the stop bit.
        pos = src.consumed % msg_len
        head = len(PREAMBLE) + len(SYNC_CM_JM)
        if pos <= len(PREAMBLE):
            keep = 0
        elif pos <= head:
            keep = head - pos
        else:
            keep = (10 - (pos - head) % 10) % 10
        src.bits = src.bits[:keep]
        src.bits += _octet_bits(0) * 3
        self._tx = src
        self._set("cj_pending")

    # -- answering side ------------------------------------------------------------------------------------------------
    def _rx_answering(self, x: np.ndarray) -> None:
        self._rx.feed(x)
        st = self._stage
        if st == "ansam":
            if self.rx_t - self._cj_poll < FS // 10:
                return
            self._cj_poll = self.rx_t
            if self.v92_quick_connect and not self.quick_connect_attempted:
                for parsed in self._rx.quick_connect_sequences():
                    if parsed.get("kind") == "QC1a" and not parsed.get("cleardown"):
                        self.quick_connect_attempted = True
                        self.quick_connect_request = parsed
                        # QC1a replaces the ordinary CM in this short Phase 1
                        # path; V8Chain takes over transmission with QCA1d.
                        self._tx = None
                        self._set("quick_connect")
                        return
            seqs = self._rx.sequences()
            for a, b in zip(seqs, seqs[1:]):
                if a == b:                                                     # two identical CM sequences (§7.4)
                    self._on_cm(a)
                    return
        elif st == "jm":
            self._cm_rx.feed(x, keep=self._cm_absent)
            if self.rx_t - self._cj_poll < FS // 20:
                return
            self._cj_poll = self.rx_t
            if self._rx.cj():
                self._tx = None
                self._set("post_cj")
            elif self.rx_t - self._jm_rx_t >= self._cm_absent and not self._cm_rx.sequences():
                # §8.2.3: when CJ is not correctly received, the absence of CM for a suitably long time may end JM
                # (a 10 ms network insertion can break CJ's zero octets while the caller has gone on to phase 2).
                # The caller repeats CM until it sends CJ: the window holds two whole sequences with their framing
                # ones, and CM must be missing from it at two polls running, so a dropout that spoils the sequences
                # around one poll does not end JM while CM is still coming.
                self._cm_empty_polls += 1
                if self._cm_empty_polls >= 2:
                    self.cj_missed = True
                    if self.result is not None:
                        self.result["cj_missed"] = True
                    self._tx = None
                    self._set("post_cj")
            else:
                self._cm_empty_polls = 0

    def repeat_cj(self) -> None:
        """The answerer goes on with the JM we have taken, so it did not get our CJ (8.2.3): send CM and CJ once more."""
        source = _Fsk(V21_L, self.amp)
        source.bits = build_message(self.cf, self.mods, self.protocols, pcm=self.pcm_availability,
                                    pstn_access_bits=self.pstn_access_bits) + _octet_bits(0) * 3
        self._tx, self.status = source, 1
        self.cj_repeats += 1
        self._set("cj_pending")

    def listen_for_jm(self, response: int) -> None:
        """Our CJ is sent: watch whether the answerer goes on with JM. ``response``: samples it took to answer our CM.
        Within that much time it has also stopped its JM; a whole one that begins later means that CJ was lost."""
        self._late_jm, self._after_cj, self._cj_response = _FskRx(V21_H), 0, response

    def jm_goes_on(self, samples) -> bool | None:
        """After listen_for_jm: is the answerer still sending the JM we answered? None until that is settled."""
        before = self._after_cj
        self._after_cj += len(samples)
        late = samples[max(0, self._cj_response - before):]
        if not len(late):
            return None
        self._late_jm.feed(np.asarray(late, dtype=float))
        over = self._after_cj > 2 * self._cj_response
        if over or self._after_cj // (FS // 10) != before // (FS // 10):                        # ten times a second
            if any(list(octets) == self.result["jm_octets"] for octets in self._late_jm.sequences()):
                return True
        return False if over else None

    def continue_cm(self) -> bool:
        """Status 4 (CM drew no JM within its window) while the answerer is still in V.8: send CM for another window.
        V.8 8.1.2 sets no limit on CM: the call DCE sends it until two identical JM sequences arrive, and the answer DCE
        sends JM until CJ (8.2.3). A JM decoded after status 4 still gets its CJ."""
        if not self.calling or self.status != 4 or self._stage not in ("cm", "cj_pending"):
            return False
        self.status = 1
        if self._stage == "cm":
            self._stage_t = self.t                                  # the next window counts from here
        return True

    def resume_after_quick_connect_timeout(self) -> None:
        """Resume ordinary V.8 after one failed QC attempt, ignoring later QC1a."""
        if self.calling or not self.quick_connect_attempted:
            raise RuntimeError("no answer-side Quick Connect attempt is active")
        self.quick_connect_request = None
        self.result = None
        self.status = 1
        self._rx = _FskRx(V21_L)
        self._tx = _AnsAm(self.amp)
        self._set("ansam")

    def _on_cm(self, octets: list[int]) -> None:
        cf = decode_call_function(octets[0])
        cm_mods = decode_modulations(octets[1:4])
        common = cm_mods & self.mods
        prot = V8_PROTOCOL_LAPM_V42 if (self.protocols & V8_PROTOCOL_LAPM_V42 and
                                         common & V8_LAPM_MODULATIONS and
                                         any((o & 0x1F) == 0x0A and (o >> 5) & 1 for o in octets)) else 0
        peer_pcm = _parse_pcm_availability(octets)
        response_pcm = (_pcm_response(self.pcm_availability, peer_pcm)
                        if common & V8_MOD_V34 else 0)
        peer_access = _parse_pstn_access(octets) or 0
        # V.8 §7.4 requires the answer DCE to echo access0.b5 when the caller
        # marked its connection as cellular. The remaining local bits describe
        # the answer-side network access.
        response_access = self.pstn_access_bits | (peer_access & V8_PSTN_ACCESS_CALL_CELLULAR)
        self.result = {"status": 2, "call_function": cf, "modulations": common, "protocols": prot, "tone": 5,
                       "cm_octets": list(octets),
                       "pcm": peer_pcm is not None, "pcm_availability": peer_pcm,
                       "pcm_negotiated": bool(response_pcm),
                       "pcm_negotiated_bits": response_pcm,
                       "pcm_local_availability": self.pcm_availability,
                       "pstn_access_bits": peer_access or None, "cj_missed": False}
        src = _Fsk(V21_H, self.amp)
        src.bits = build_message(cf, common, prot,
                                 pstn_access=bool(response_pcm or response_access),
                                 pcm=response_pcm,
                                 pstn_access_bits=response_access) * 400
        self._tx = src
        self.status = 1
        self._rx = _FskRx(V21_L)                                               # now listen for CJ
        # ... and for CM still arriving: preamble, sync and the octets, at 300 bit/s, three times over, and the next
        # sequence's preamble that marks the last one complete
        self._cm_absent = int((3 * (len(PREAMBLE) + len(SYNC_CM_JM) + 10 * len(octets)) + len(PREAMBLE)) * FS / BAUD)
        self._cm_empty_polls = 0
        self._cm_rx = _FskRx(V21_L)
        self._jm_rx_t = self.rx_t
        self._set("jm")
