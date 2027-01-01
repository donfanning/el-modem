"""Blocks of G.711 audio are converted from tables or by the compiled module: the same as one sample at a time, for
every value there is."""
import os
import struct
import unittest
from unittest import mock

import numpy as np

import dsp_native
import g711

ONE = {"pcmu": (g711.linear_to_ulaw, g711.ulaw_to_linear), "pcma": (g711.linear_to_alaw, g711.alaw_to_linear)}


class BlockTests(unittest.TestCase):
    def test_every_level(self):
        levels = list(range(-32768, 32768))
        for name, (encode, _) in ONE.items():
            with self.subTest(name):
                self.assertEqual(g711.LAWS[name].encode(levels), bytes(map(encode, levels)))
                self.assertEqual(g711.LAWS[name].encode(np.array(levels)), bytes(map(encode, levels)))

    def test_every_codeword(self):
        codes = bytes(range(256))
        for name, (_, decode) in ONE.items():
            law, levels = g711.LAWS[name], [decode(code) for code in codes]
            with self.subTest(name):
                self.assertEqual(law.decode(codes), levels)
                for payload in (codes, bytearray(codes), memoryview(codes)):
                    self.assertEqual(law.decode_pcm(payload), struct.pack("<256h", *levels))
                self.assertEqual(law.energy(codes), sum(level * level for level in levels))
                self.assertEqual(law.decode_measured(codes), (law.decode_pcm(codes), law.energy(codes)))

    def test_what_is_no_level(self):
        """Beyond 16 bits and fractions: as the functions for one sample take them."""
        for samples in ([32768, 5], [-32769, 5], [70000, -70000, 0], [0.5, -0.5, -3.7, 1000.2], np.array([-0.4, 40000.])):
            for name, (encode, _) in ONE.items():
                with self.subTest(name, samples=samples):
                    self.assertEqual(g711.LAWS[name].encode(samples), bytes(map(encode, samples)))

    def test_nothing(self):
        for law in g711.LAWS.values():
            self.assertEqual((law.encode([]), law.decode(b""), law.decode_pcm(b""), law.energy(b"")), (b"", [], b"", 0))
            self.assertEqual(law.decode_measured(b""), (b"", 0))


@unittest.skipIf(dsp_native.load("g711_encode") is None, "the compiled module is not installed")
class CompiledBlockTests(BlockTests):
    def setUp(self):
        switch = mock.patch.dict(os.environ, G711_NATIVE="1")
        switch.start()
        self.addCleanup(switch.stop)
        self.assertIsNotNone(dsp_native.module("G711_NATIVE", "g711_decode"))


if __name__ == "__main__":
    unittest.main()
