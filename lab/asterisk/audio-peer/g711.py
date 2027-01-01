"""Small G.711 PCMU/PCMA primitives for the live audio path."""
import numpy as np

import dsp_native


def ulaw_to_linear(sample: int) -> int:
    value = (~sample) & 0xFF
    magnitude = ((value & 0x0F) << 3) + 0x84
    magnitude <<= (value & 0x70) >> 4
    return 0x84 - magnitude if value & 0x80 else magnitude - 0x84


def linear_to_ulaw(sample: int) -> int:
    sign = 0x80 if sample < 0 else 0
    magnitude = min(abs(int(sample)), 32635) + 0x84
    exponent = 0
    for threshold in (0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF, 0x3FFF):
        if magnitude <= threshold:
            break
        exponent += 1
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


_ALAW_SEGMENT_END = (0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF, 0x3FFF, 0x7FFF)


def alaw_to_linear(sample: int) -> int:
    """Decode one ITU-T G.711 A-law codeword to signed linear PCM."""
    code = int(sample) & 0xFF
    value = code ^ 0x55
    segment = (value & 0x70) >> 4
    magnitude = (value & 0x0F) << 4
    if segment == 0:
        magnitude += 8
    elif segment == 1:
        magnitude += 0x108
    else:
        magnitude = (magnitude + 0x108) << (segment - 1)
    return magnitude if code & 0x80 else -magnitude


def linear_to_alaw(sample: int) -> int:
    """Encode one signed linear PCM sample as an ITU-T G.711 A-law codeword."""
    value = max(-32768, min(32767, int(sample)))
    if value >= 0:
        mask = 0xD5
    else:
        mask = 0x55
        value = -value - 1
    segment = next((i for i, end in enumerate(_ALAW_SEGMENT_END) if value <= end), 8)
    if segment >= 8:
        return 0x7F ^ mask
    code = segment << 4
    code |= ((value >> 4) & 0x0F) if segment < 2 else ((value >> (segment + 3)) & 0x0F)
    return code ^ mask


class _Law:
    """One G.711 law for whole blocks of audio, from tables of what the functions above give for each value."""

    def __init__(self, encode, decode):
        self._encode = encode
        self._alaw = encode is linear_to_alaw
        # A codeword covers at least four levels in a row, on the negative side counted from -1 (A-law) or from 0
        # (mu-law, where only the sign bit differs).
        up = b"".join(bytes((encode(level),)) * 4 for level in range(0, 32768, 4))
        if encode is linear_to_ulaw:
            down = up.translate(bytes(code ^ 0x80 for code in range(256)))
            down = bytes((encode(-32768),)) + down[:0:-1]
        else:
            down = up.translate(bytes(code ^ 0x80 for code in range(256)))[::-1]
        self._codes = up + down                         # by level; a negative one counts from the end, as Python does
        levels = [decode(code) for code in range(256)]
        self._levels = tuple(levels)
        self._squares = tuple(level * level for level in levels)
        self._table = np.array(levels, dtype=float)
        self._low = bytes(level & 0xFF for level in levels)
        self._high = bytes(level >> 8 & 0xFF for level in levels)

    def encode(self, samples) -> bytes:
        """The codewords of ``samples``, a sequence."""
        if not len(samples):
            return b""
        native = dsp_native.module("G711_NATIVE", "g711_encode")
        if native is not None and type(samples) is list:
            codes = native.g711_encode(samples, self._alaw)
            if codes is not None:
                return codes
        try:
            if min(samples) >= -32768 and max(samples) <= 32767:
                return bytes(map(self._codes.__getitem__, samples))
        except TypeError:                               # fractions
            pass
        return bytes(map(self._encode, samples))

    def decode(self, payload) -> list[int]:
        """The levels of the codewords in ``payload``."""
        return list(map(self._levels.__getitem__, payload))

    def levels(self, payload: bytes) -> np.ndarray:
        """``decode`` as an array of floating-point numbers, the caller's own."""
        return self._table[np.frombuffer(payload, dtype=np.uint8)]

    def decode_pcm(self, payload) -> bytes:
        """``decode`` as 16-bit little-endian PCM."""
        payload = bytes(payload)
        pcm = bytearray(2 * len(payload))
        pcm[::2] = payload.translate(self._low)
        pcm[1::2] = payload.translate(self._high)
        return bytes(pcm)

    def energy(self, payload) -> int:
        """The sum of the squares of ``decode``."""
        return sum(map(self._squares.__getitem__, payload))

    def decode_measured(self, payload) -> tuple[bytes, int]:
        """``decode_pcm`` and ``energy``."""
        return self.measurer()(bytes(payload), self._alaw)

    def measurer(self):
        """What ``decode_measured`` calls, for whoever calls it at every packet: with the payload and ``is_alaw``."""
        native = dsp_native.module("G711_NATIVE", "g711_decode")
        if native is not None:
            return native.g711_decode
        return lambda payload, _alaw: (self.decode_pcm(payload), self.energy(payload))


LAWS = {"pcmu": _Law(linear_to_ulaw, ulaw_to_linear), "pcma": _Law(linear_to_alaw, alaw_to_linear)}

__all__ = ["linear_to_ulaw", "ulaw_to_linear", "linear_to_alaw", "alaw_to_linear", "LAWS"]
