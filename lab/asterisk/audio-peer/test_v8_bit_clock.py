"""V.8 CM/JM receive must tolerate a sender whose 300 baud clock is off and extra stop bits between octets.

Neo-Vintage BBS (2026-12-08, Telnyx and voip.ms) answered V.8 with JM C1 65 13 2A 8D 47 sent at 298.15 baud and
with an extra stop bit after its first octet. The fixed-phase reader decoded only "C1" (or "81") and V.8 never
completed, so every call timed out after 45 s without training.
"""
import math
import unittest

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
