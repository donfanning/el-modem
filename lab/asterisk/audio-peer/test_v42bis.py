#!/usr/bin/env python3
"""V.42bis: our encoder against our decoder, and against SpanDSP's implementation as an independent reference."""
import ctypes
import os
import random
import unittest
from unittest.mock import patch

import dsp_native
import v42bis as bis

TEXT = (b"The quick brown fox jumps over the lazy dog. " * 30 + b"pack my box with five dozen liquor jugs. " * 20)


def roundtrip(data, n2=1024, n7=8, chunk=None, flush_every=None, seed=1, auto=True):
    enc, dec = bis.Encoder(n2, n7, auto), bis.Decoder(n2, n7)
    rnd = random.Random(seed)
    wire = bytearray()
    out = bytearray()
    i = 0
    while i < len(data):
        n = rnd.randrange(1, 200) if chunk is None else chunk
        piece = data[i:i + n]
        i += n
        w = enc.compress(piece)
        if rnd.random() < (flush_every or 0):
            w += enc.flush()
        wire += w
        out += dec.decompress(w)
    w = enc.flush()
    wire += w
    out += dec.decompress(w)
    return bytes(out), bytes(wire)


class SelfTests(unittest.TestCase):
    def test_text_roundtrips_and_shrinks(self):
        out, wire = roundtrip(TEXT, flush_every=0.2)
        self.assertEqual(out, TEXT)
        self.assertLess(len(wire), len(TEXT) // 3)

    def test_random_binary_survives_mode_switching(self):
        rnd = random.Random(5)
        data = b"".join(rnd.choice([TEXT[:500], bytes(rnd.randrange(256) for _ in range(700)), bytes(300), b"\x00\x33\x66\x99" * 80])
                        for _ in range(40))
        out, wire = roundtrip(data, flush_every=0.3)
        self.assertEqual(out, data)

    def test_escape_character_cycling_in_both_modes(self):
        data = bytes([0, 51, 102, 153, 204, 255, 50, 0, 0, 0]) * 60 + TEXT + bytes(range(256)) * 3
        for auto in (True, False):
            out, _ = roundtrip(data, flush_every=0.1, auto=auto)
            self.assertEqual(out, data)

    def test_flush_obeys_compressed_alignment_and_keeps_dictionaries_synchronized(self):
        # V.42bis §7.9: emit the partial match; send FLUSH only when that leaves
        # codeword bits pending, then zero-pad to an octet. The peer keeps the
        # compression state and processes the next character after the flush.
        for repeats, expect_flush in ((1, True), (5, False)):
            with self.subTest(repeats=repeats):
                data = b"ABCABABCABABCA" * repeats
                enc, dec = bis.Encoder(auto_switch=False), bis.Decoder()
                # Begin from a synchronized compressed state so this test
                # isolates the C-FLUSH primitive rather than §7.8's heuristic.
                enc.compressed = dec.compressed = True
                received = bytearray(dec.decompress(enc.compress(data)))
                self.assertTrue(enc.compressed)
                self.assertIsNotNone(enc.cur)
                expected_flush = (enc.bits.nbits + enc._cost(enc.cur)) % 8 != 0
                self.assertEqual(expected_flush, expect_flush)

                writes = []
                original_put = bis._BitWriter.put

                def trace_put(writer, value, width):
                    writes.append((value, width))
                    return original_put(writer, value, width)

                with patch.object(bis._BitWriter, "put", trace_put):
                    pending = enc.cur
                    wire = enc.flush()
                self.assertEqual(writes[0], (pending, enc.c2))
                self.assertEqual(any(value == bis.FLUSH for value, _ in writes[1:]),
                                 expect_flush)
                received.extend(dec.decompress(wire))
                self.assertEqual(bytes(received), data)
                self.assertTrue(enc.compressed)
                self.assertTrue(dec.compressed)
                self.assertEqual(enc.d.c1, dec.d.c1)
                self.assertEqual(enc.c2, dec.c2)
                self.assertEqual(enc.c3, dec.c3)
                self.assertEqual(dec.nbits, 0)

                following = b"Z after a C-FLUSH"
                received.extend(dec.decompress(enc.compress(following) + enc.flush()))
                self.assertEqual(bytes(received), data + following)
                self.assertEqual(enc.d.c1, dec.d.c1)

    def test_transparent_flush_does_not_terminate_match_or_update_dictionary(self):
        enc, dec = bis.Encoder(auto_switch=False), bis.Decoder()
        prefix = b"transparent-mode flush preserves the current match"
        wire = enc.compress(prefix)
        current, next_code = enc.cur, enc.d.c1
        wire += enc.flush()
        self.assertFalse(enc.compressed)
        self.assertEqual(enc.cur, current)
        self.assertEqual(enc.d.c1, next_code)
        self.assertEqual(dec.decompress(wire), prefix)

        suffix = b" and continues it"
        self.assertEqual(dec.decompress(enc.compress(suffix) + enc.flush()), suffix)
        self.assertEqual(enc.d.c1, dec.d.c1)

    def test_dictionary_wraps_and_codeword_size_grows(self):
        rnd = random.Random(8)
        words = [bytes(rnd.randrange(32, 127) for _ in range(rnd.randrange(3, 9))) for _ in range(3000)]
        data = b" ".join(rnd.choice(words) for _ in range(6000))
        for n2, n7 in ((512, 6), (1024, 8), (2048, 32), (4096, 250)):
            out, wire = roundtrip(data, n2=n2, n7=n7, flush_every=0.05)
            self.assertEqual(out, data, (n2, n7))

    def test_encoder_and_decoder_enforce_negotiable_parameter_bounds(self):
        # P1 is a two-octet XID value; P2 is limited by V.42bis §5.1.
        for factory in (bis.Encoder, bis.Decoder):
            factory(65535, 250)
            for n2 in (511, 65536):
                with self.subTest(factory=factory.__name__, n2=n2):
                    with self.assertRaises(ValueError):
                        factory(n2, 6)
            for n7 in (5, 251):
                with self.subTest(factory=factory.__name__, n7=n7):
                    with self.assertRaises(ValueError):
                        factory(512, n7)

    def test_reset_command_reinitializes_both_directions_from_compressed_mode(self):
        escape_cycle = bytes((0, 51, 102, 153, 204, 255)) * 8
        before = escape_cycle + TEXT * 5
        after = TEXT[::-1] + bytes(range(256))
        enc, dec = bis.Encoder(), bis.Decoder()

        received = dec.decompress(enc.compress(before))
        self.assertTrue(enc.compressed)
        self.assertNotEqual(enc.escape, 0)
        received += dec.decompress(enc.request_reset())
        self.assertFalse(enc.compressed)
        self.assertEqual((enc.escape, dec.escape), (0, 0))
        self.assertEqual(received, before)

        received += dec.decompress(enc.compress(after) + enc.flush())
        self.assertEqual(received, before + after)

    def test_reset_command_reinitializes_both_directions_from_transparent_mode(self):
        before = bytes((0, 51, 102, 153, 204, 255)) * 8 + bytes(range(256))
        after = TEXT
        enc, dec = bis.Encoder(auto_switch=False), bis.Decoder()
        received = dec.decompress(enc.compress(before))
        self.assertFalse(enc.compressed)
        received += dec.decompress(enc.request_reset())
        self.assertEqual((enc.escape, dec.escape), (0, 0))
        received += dec.decompress(enc.compress(after) + enc.flush())
        self.assertEqual(received, before + after)

    def test_decoder_rejects_a_reserved_command_code(self):
        dec = bis.Decoder()
        with self.assertRaises(bis.V42bisError):
            dec.decompress(bytes([0, 9]))                   # escape character 0 followed by reserved code 9

    def test_decoder_reports_all_normative_c_error_codeword_conditions(self):
        cases = (
            (bis.STEPUP, "STEPUP beyond the maximum codeword size"),
            (bis.N5, "codeword 259 is empty or equals C1"),
            (511, "codeword 511 is empty or equals C1"),
        )
        for codeword, expected in cases:
            with self.subTest(codeword=codeword):
                dec = bis.Decoder(512, 6)
                dec.compressed = True
                if codeword == bis.STEPUP:
                    dec.c2 = dec.n1
                wire = codeword.to_bytes(2, "little")
                with self.assertRaisesRegex(bis.V42bisError, expected):
                    dec.decompress(wire)


# ---- independent reference: SpanDSP's v42bis (test only) -------------------------------------------------------
def _spandsp():
    try:
        lib = ctypes.CDLL(os.environ.get("SPANDSP_LIB", "libspandsp.so.4"))
        return lib if hasattr(lib, "v42bis_init") else None
    except OSError:
        return None


PUT = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)


class Ref:
    """SpanDSP v42bis context: .compress(data)->bytes, .decompress(bytes)->bytes (both directions on one object)."""

    def __init__(self, lib, n2=1024, n7=8):
        self.lib, self.tx, self.rx = lib, bytearray(), bytearray()
        self._cbs = (PUT(lambda u, b, n: self.tx.extend(ctypes.string_at(b, n)) if n > 0 else None),
                     PUT(lambda u, b, n: self.rx.extend(ctypes.string_at(b, n)) if n > 0 else None))
        lib.v42bis_init.restype = ctypes.c_void_p
        lib.v42bis_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, PUT, ctypes.c_void_p,
                                    ctypes.c_int, PUT, ctypes.c_void_p, ctypes.c_int]
        self.s = lib.v42bis_init(None, 3, n2, n7, self._cbs[0], None, 256, self._cbs[1], None, 1024)
        for f in ("v42bis_compress", "v42bis_decompress"):
            getattr(lib, f).argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.v42bis_compress_flush.argtypes = [ctypes.c_void_p]
        lib.v42bis_decompress_flush.argtypes = [ctypes.c_void_p]

    def compress(self, data):
        self.tx.clear()
        self.lib.v42bis_compress(self.s, data, len(data))
        self.lib.v42bis_compress_flush(self.s)
        return bytes(self.tx)

    def decompress(self, data):
        self.rx.clear()
        self.lib.v42bis_decompress(self.s, data, len(data))
        self.lib.v42bis_decompress_flush(self.s)            # the reference buffers output until asked
        return bytes(self.rx)


@unittest.skipUnless(_spandsp(), "libspandsp (reference implementation) not available")
class InteropTests(unittest.TestCase):
    def data(self):
        rnd = random.Random(11)
        return [TEXT, bytes(rnd.randrange(256) for _ in range(2000)), TEXT[::-1] + bytes(range(256)) * 4,
                b"".join(rnd.choice([TEXT[:300], bytes(rnd.randrange(256) for _ in range(400)), bytes(200)])
                         for _ in range(30))]

    def test_our_encoder_into_the_reference_decoder(self):
        for n2, n7 in ((1024, 8), (512, 6), (2048, 32)):
            for data in self.data():
                ref, enc = Ref(_spandsp(), n2, n7), bis.Encoder(n2, n7)
                got = bytearray()
                for i in range(0, len(data), 97):
                    got += ref.decompress(enc.compress(data[i:i + 97]) + enc.flush())
                self.assertEqual(bytes(got), data, (n2, n7))

    def test_the_reference_encoder_into_our_decoder(self):
        for n2, n7 in ((1024, 8), (512, 6), (2048, 32)):
            for data in self.data():
                ref, dec = Ref(_spandsp(), n2, n7), bis.Decoder(n2, n7)
                got = bytearray()
                for i in range(0, len(data), 97):
                    got += dec.decompress(ref.compress(data[i:i + 97]))
                self.assertEqual(bytes(got), data, (n2, n7))

    def test_reset_command_into_reference_decoder(self):
        before = bytes((0, 51, 102, 153, 204, 255)) * 8 + TEXT * 5
        after = TEXT[::-1] + bytes(range(256))
        for n2, n7 in ((512, 6), (1024, 8)):
            with self.subTest(n2=n2, n7=n7):
                ref, enc = Ref(_spandsp(), n2, n7), bis.Encoder(n2, n7)
                got = bytearray(ref.decompress(enc.compress(before)))
                got += ref.decompress(enc.request_reset())
                got += ref.decompress(enc.compress(after) + enc.flush())
                self.assertEqual(bytes(got), before + after)

    def test_transparent_reset_command_into_reference_decoder(self):
        before = bytes((0, 51, 102, 153, 204, 255)) * 32 + bytes(range(256))
        after = b"transparent data after reset\r\n"
        ref, enc = Ref(_spandsp()), bis.Encoder(auto_switch=False)
        got = bytearray(ref.decompress(enc.compress(before)))
        got += ref.decompress(enc.request_reset())
        got += ref.decompress(enc.compress(after) + enc.flush())
        self.assertEqual(bytes(got), before + after)

    def test_dictionary_wrap_and_stepup_interoperate_both_directions(self):
        rnd = random.Random(8)
        words = [bytes(rnd.randrange(32, 127) for _ in range(rnd.randrange(3, 9)))
                 for _ in range(3000)]
        noisy = b" ".join(rnd.choice(words) for _ in range(6000))
        text = b"The quick brown fox jumps over the lazy dog. "
        data = text * 1000 + noisy + text * 500

        original_add = bis.Dictionary.add
        wraps = 0

        def count_wraps(dictionary, parent, char):
            nonlocal wraps
            previous = dictionary.c1
            result = original_add(dictionary, parent, char)
            wraps += dictionary.c1 < previous
            return result

        ref, enc = Ref(_spandsp(), 1024, 8), bis.Encoder(1024, 8)
        received = bytearray()
        with patch.object(bis.Dictionary, "add", count_wraps):
            for offset in range(0, len(data), 251):
                received += ref.decompress(enc.compress(data[offset:offset + 251]))
                received += ref.decompress(enc.flush())
        self.assertEqual(bytes(received), data)
        self.assertGreater(wraps, 0, "test stream must wrap the encoder dictionary")
        self.assertGreaterEqual(enc.c2, 10, "test stream must exercise STEPUP")

        ref, dec = Ref(_spandsp(), 1024, 8), bis.Decoder(1024, 8)
        received.clear()
        for offset in range(0, len(data), 251):
            received += dec.decompress(ref.compress(data[offset:offset + 251]))
        self.assertEqual(bytes(received), data)


@unittest.skipUnless(dsp_native.load("V42bisEncoder"), "the compiled module is not installed")
class CompiledTests(unittest.TestCase):
    """The compiled halves give octet for octet what the Python ones do."""
    def test_sizes_that_cannot_be(self):
        import el_modem_dsp
        for half in (el_modem_dsp.V42bisEncoder, el_modem_dsp.V42bisDecoder):
            for sizes in ((258, 6), (70000, 6), (512, 5), (512, 251)):
                self.assertRaises(ValueError, half, *sizes)

    def pair(self, make, *sizes):
        with patch.dict(os.environ, V42_NATIVE="0"):
            plain = make(*sizes)
        with patch.dict(os.environ, V42_NATIVE="1"):
            compiled = make(*sizes)
        self.assertIsNot(type(plain), type(compiled))
        return plain, compiled

    @staticmethod
    def data(rnd):
        kind, size = rnd.randrange(5), rnd.randrange(1, 900)
        if kind == 0:
            return rnd.randbytes(size)
        if kind == 1:
            return bytes(rnd.choice((0, 51, 102, 153, 204, 255)) for _ in range(size))
        if kind == 2:
            return bytes([rnd.randrange(256)]) * size
        start = rnd.randrange(len(TEXT) // 2)
        return b"".join(word + b" " for word in rnd.sample(TEXT[start:start + size].split(), k=len(TEXT[start:start + size].split())))

    def test_both_ways(self):
        for seed in range(60):
            rnd = random.Random(seed)
            sizes = rnd.choice((512, 513, 1000, 1024, 2048, 4096)), rnd.choice((6, 8, 32, 250))
            encoders, decoders = self.pair(bis.encoder, *sizes), self.pair(bis.decoder, *sizes)
            sent, got = bytearray(), bytearray()
            for _ in range(30):
                data, what = self.data(rnd), rnd.random()
                sent += data
                wire, other = (e.compress(data) + (e.flush() if what < .6 else b"") for e in encoders)
                self.assertEqual(wire, other, (seed, sizes))
                if what > .97:
                    wire += encoders[0].flush() + encoders[0].request_reset()
                    self.assertEqual(wire, other + encoders[1].flush() + encoders[1].request_reset())
                out, other = (d.decompress(wire) for d in decoders)
                self.assertEqual(out, other, (seed, sizes))
                got += out
                for one, two in (encoders, decoders):
                    self.assertEqual((one.compressed, one.escape, one.c1), (two.compressed, two.escape, two.c1))
            got += decoders[1].decompress(encoders[1].flush())
            self.assertEqual(got, sent, (seed, sizes))
            for one in (*encoders, *decoders):
                one.init()
            self.assertEqual(*(e.compress(TEXT) + e.flush() for e in encoders))

    def test_a_stream_that_is_not_ours(self):
        refused = 0
        for seed in range(400):
            rnd = random.Random(seed)
            sizes = rnd.choice((512, 1000, 1024, 2048)), rnd.choice((6, 32))
            decoders = self.pair(bis.decoder, *sizes)
            with patch.dict(os.environ, V42_NATIVE="0"):
                encoder = bis.encoder(*sizes)
            for _ in range(60):
                wire = bytearray(encoder.compress(self.data(rnd)) + encoder.flush())
                if rnd.random() < .1 and wire:
                    wire[rnd.randrange(len(wire))] ^= 1 << rnd.randrange(8)
                said = []
                for decoder in decoders:
                    try:
                        said.append(decoder.decompress(bytes(wire)))
                    except bis.V42bisError as error:
                        said.append(str(error))
                self.assertEqual(*said)
                if type(said[0]) is str:
                    refused += 1
                    break
        self.assertGreater(refused, 100)


if __name__ == "__main__":
    unittest.main()
