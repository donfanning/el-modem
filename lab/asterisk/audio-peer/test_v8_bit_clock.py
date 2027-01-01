"""V.8 CM/JM receive must tolerate a sender whose 300 baud clock is off and extra stop bits between octets.

Neo-Vintage BBS (2026-12-08, Telnyx and voip.ms) answered V.8 with JM C1 65 13 2A 8D 47 sent at 298.15 baud and
with an extra stop bit after its first octet. The fixed-phase reader decoded only "C1" (or "81") and V.8 never
completed, so every call timed out after 45 s without training.
"""
import math
import unittest
from unittest import mock

import numpy as np

import v8

FS = v8.FS
NEO_VINTAGE_JM = [0xC1, 0x65, 0x13, 0x2A, 0x8D, 0x47]


def fsk(bits, baud, tones=v8.V21_H, amp=8000.0):
    """Phase-continuous binary FSK of ``bits`` at ``baud`` (1 = mark = tones[0])."""
    spb = FS / baud
    n = int(len(bits) * spb)
    idx = np.minimum((np.arange(n) / spb).astype(int), len(bits) - 1)
    freq = np.where(np.asarray(bits)[idx] == 1, tones[0], tones[1])
    phase = 2 * math.pi * np.cumsum(freq) / FS
    return amp * np.sin(phase)


def jm_bits(octets, extra_stop_after=()):
    bits = list(v8.PREAMBLE) + list(v8.SYNC_CM_JM)
    for i, o in enumerate(octets):
        bits += [0] + [(o >> j) & 1 for j in range(8)] + [1]
        if i in extra_stop_after:
            bits += [1]
    return bits


def received(baud, extra_stop_after=(), repeats=8):
    signal = fsk(jm_bits(NEO_VINTAGE_JM, extra_stop_after) * repeats + [1] * 20, baud)
    rx = v8._FskRx(v8.V21_H)
    rx.feed(signal)
    return rx


class BitClockTests(unittest.TestCase):
    def test_audio_in_packets_reads_like_audio_in_one_piece(self):
        # Each poll filters only what came since the last one.
        rng = np.random.default_rng(300)
        signal = np.concatenate([np.zeros(900), fsk(jm_bits(NEO_VINTAGE_JM, (0,)) * 14, 298.15), np.zeros(2000)])
        signal = signal + rng.normal(0, 300, len(signal))
        packets, read = v8._FskRx(v8.V21_H), 0
        for i in range(0, len(signal), 160):
            packets.feed(signal[i:i + 160])
            if i // 160 % 5 == 0:
                whole = v8._FskRx(v8.V21_H)
                whole.buf, whole.base = packets.buf, packets.base
                a, b = packets._energies(), whole._energies()
                np.testing.assert_allclose(a, b, rtol=1e-9)
                self.assertEqual(packets.sequences(), whole.sequences())
                self.assertEqual(packets.sequences(bounded=True), whole.sequences(bounded=True))
                read += bool(packets.sequences())
        self.assertGreater(read, 20)

    def test_a_poll_filters_only_new_audio(self):
        rx = v8._FskRx(v8.V21_H)
        rx.feed(np.random.default_rng(1).normal(0, 1000, 3 * FS))
        rx.sequences()
        rx.feed(np.ones(800))
        filtered = []
        real = np.convolve
        with mock.patch.object(v8.np, "convolve", side_effect=lambda x, k, mode: filtered.append(len(x)) or real(x, k, mode)):
            rx.sequences()
        self.assertLess(sum(filtered), 2 * (800 + 6 * 27))

    def test_a_slow_clock_with_an_extra_stop_bit_still_reads_the_whole_jm(self):
        rx = received(298.15, extra_stop_after=(0,))
        seqs = rx.sequences()
        self.assertGreaterEqual(len(seqs), 2, seqs)
        self.assertTrue(all(s == NEO_VINTAGE_JM for s in seqs), seqs)
        self.assertTrue(rx.sequences(bounded=True))

    def test_the_fixed_phase_reader_alone_misses_it(self):
        # Documents the failure the re-timed reader fixes: the old path never returns the whole JM.
        rx = received(298.15, extra_stop_after=(0,))
        energies = rx._energies()
        want = v8.PREAMBLE + v8.SYNC_CM_JM
        whole = 0
        for _, bits in rx.bitstreams(energies):
            for i in range(len(bits) - 20):
                if bits[i:i + 20] == want and v8.parse_sequence(bits[i + 20:]) == NEO_VINTAGE_JM:
                    whole += 1
        self.assertEqual(whole, 0)
        self.assertTrue(rx._sequences_resync(energies))

    def test_fast_and_slow_clocks_within_two_percent(self):
        for baud in (294.0, 297.0, 300.0, 303.0, 306.0):
            with self.subTest(baud=baud):
                seqs = received(baud).sequences()
                self.assertTrue(seqs and all(s == NEO_VINTAGE_JM for s in seqs), seqs)

    def test_an_exact_clock_is_unchanged(self):
        seqs = received(300.0).sequences()
        self.assertTrue(seqs and all(s == NEO_VINTAGE_JM for s in seqs), seqs)


if __name__ == '__main__':
    unittest.main()
