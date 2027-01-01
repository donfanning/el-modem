"""The compiled tone decision (FSK_NATIVE=1) gives the bytes and the framing state of the Python one."""
import math
import os
import random
import struct
import unittest
from unittest import mock

import dsp_native
from bell103 import Bell103Receiver, Bell103StreamTransmitter
from g711 import LAWS

PLANS = {"bell103": dict(), "v21": dict(standard="v21"), "v23 forward": dict(baud=1200, frequencies=(1300.0, 2100.0)),
         "v23 backward": dict(baud=75, frequencies=(390.0, 450.0))}


def line(seed, plan, noise):
    """Characters with pauses, silence and noise in between, in packets of any size."""
    rng = random.Random(seed)
    sender = Bell103StreamTransmitter("originate", amplitude=rng.choice((300, 3000)), **PLANS[plan])
    samples = []
    for part in range(8):
        if part % 4 == 3:
            samples += [0] * rng.randrange(1000)
        sender.feed_bytes(rng.randbytes(rng.randrange(12)))
        samples += sender.samples(rng.randrange(1000, 6000))
    samples = [max(-32768, min(32767, round(v + rng.gauss(0, noise)))) for v in samples]
    while samples:
        size = rng.choice((0, 1, 5, 26, 27, 28, 160, 161))
        yield struct.pack(f"<{len(samples[:size])}h", *samples[:size])
        del samples[:size]


def decode(plan, native, chunks):
    receiver = Bell103Receiver("originate", track_clock=plan == "v23 forward", **PLANS[plan])
    rows = []
    with mock.patch.dict(os.environ, FSK_NATIVE=native):
        for i, pcm in enumerate(chunks):
            if i == 60:
                receiver.prime_after_mark()
            if i == 90:
                receiver.reset_frame_sync()
            rows.append((receiver.feed_pcm(pcm), receiver._last_tone, receiver._tone_start_index, receiver.baud,
                         repr(receiver._candidates), list(receiver._samples)))
    return rows


@unittest.skipIf(dsp_native.load("fsk_tones") is None, "the compiled module is not installed")
class SameFramesTests(unittest.TestCase):
    def test_every_plan(self):
        for plan in PLANS:
            for seed, noise in enumerate((0, 20, 200, 1500)):
                with self.subTest(plan, noise=noise):
                    chunks = list(line(seed, plan, noise))
                    old, new = (decode(plan, native, chunks) for native in "01")
                    self.assertEqual(old, new)
                    if noise == 0:
                        self.assertTrue(b"".join(row[0] for row in new))

    def test_the_sender(self):
        """Levels to the last one, as the phase runs on for a whole call; the queue and the state after it too."""
        guarded = dict(standard="v21", guard_hz=1800.0, guard_amp=900.0)
        for plan, options in {**PLANS, "with a guard tone": guarded}.items():
            rng, senders = random.Random(plan), [Bell103StreamTransmitter("originate", **options) for _ in "01"]
            for _ in range(300):
                data, count = rng.randbytes(rng.choice((0, 0, 1, 9))), rng.choice((0, 1, 80, 160, 999))
                rows = []
                for native, sender in zip("01", senders):
                    sender.feed_bytes(data)
                    with mock.patch.dict(os.environ, FSK_NATIVE=native):
                        rows.append((sender.samples(count), list(sender._bit_queue), sender._current_bit,
                                     round(sender._samples_into_bit, 6)))
                self.assertEqual(*rows, plan)
            self.assertAlmostEqual(math.sin(senders[0].phase), math.sin(senders[1].phase), 6)

    def test_the_sender_in_codewords(self):
        for codec in ("pcmu", "pcma"):
            plain, coded = (Bell103StreamTransmitter("originate") for _ in "01")
            for packet in range(100):
                for sender in (plain, coded):
                    sender.feed_bytes(b"x" * (packet % 7 == 0))
                with mock.patch.dict(os.environ, FSK_NATIVE="1"):
                    self.assertEqual(LAWS[codec].encode(plain.samples(160)), coded.tx_coded(160, codec == "pcma"))
        with mock.patch.dict(os.environ, FSK_NATIVE="0"):
            self.assertIsNone(coded.tx_coded(160, False))

    def test_tables_of_two_lengths_are_refused(self):
        for tables in ([[]] * 4, [[1.0]] * 3 + [[1.0, 2.0]]):
            with self.subTest(tables), self.assertRaises(ValueError):
                dsp_native.load("fsk_tones").fsk_tones([1.0] * 3, tables, 1.0)


if __name__ == "__main__":
    unittest.main()
