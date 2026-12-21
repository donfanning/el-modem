import os
import random
import unittest

import numpy as np

import v22
from autochain import V8Chain
from v8 import V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34
from audio_path_impairment import AudioPathImpairment
from bell103_engine import Bell103Engine, SoftwareFskAudioLoop


def pcm(samples):
    return np.asarray(samples, dtype="<i2").tobytes()


def duplex(caller, answerer, seconds, hook=None):
    got_c, got_a = bytearray(), bytearray()
    for blk in range(int(seconds * 50)):
        c, a = caller.tx_samples(160), answerer.tx_samples(160)
        got_a += answerer.feed_pcm(pcm(c)) or b""
        got_c += caller.feed_pcm(pcm(a)) or b""
        if hook:
            hook(blk)
    return bytes(got_c), bytes(got_a)


class Bell103EngineTests(unittest.TestCase):
    def test_two_engines_connect_and_exchange_bytes(self):
        caller, answerer = Bell103Engine(True), Bell103Engine(False)
        sent = {"done": False}

        def hook(blk):
            if blk == 100 and not sent["done"]:
                caller.feed_bytes(b"hello 300 from the caller\r\n")
                answerer.feed_bytes(b"hello 300 from the answerer\r\n")
                sent["done"] = True
        got_c, got_a = duplex(caller, answerer, 8, hook)
        self.assertTrue(caller.connected and answerer.connected)
        self.assertEqual(got_a, b"hello 300 from the caller\r\n")
        self.assertEqual(got_c, b"hello 300 from the answerer\r\n")
        self.assertEqual(caller.bit_rate, 300)

    def test_the_v25_answer_tone_is_not_a_carrier(self):
        caller = Bell103Engine(True)
        t = np.arange(8000 * 2)
        caller.feed_pcm(pcm(np.round(3000 * np.sin(2 * np.pi * 2100 * t / 8000))))
        self.assertFalse(caller.connected)

    def test_silence_is_not_a_carrier(self):
        caller = Bell103Engine(True)
        caller.feed_pcm(pcm(np.zeros(8000)))
        self.assertFalse(caller.connected)

    def test_broadband_noise_cannot_deliver_dte_bytes_without_carrier(self):
        answerer = Bell103Engine(False)
        rng = random.Random(10300)
        samples = np.asarray(
            [round(rng.gauss(0.0, 6000.0)) for _ in range(16000)], dtype="<i2")
        decoded = bytearray()
        for offset in range(0, len(samples), 160):
            decoded.extend(answerer.feed_pcm(samples[offset:offset + 160].tobytes()))
        self.assertFalse(answerer.connected)
        self.assertEqual(bytes(decoded), b"")


class SoftwareFskAudioLoopTests(unittest.TestCase):
    def test_pc_mu_paired_loop_roundtrips_bell103_and_v21_in_both_roles(self):
        payload = b"\x00\xff FSK loop\r\n"
        for standard in ("bell103", "v21"):
            for calling_party in (True, False):
                with self.subTest(standard=standard, calling_party=calling_party):
                    loop = SoftwareFskAudioLoop(
                        standard=standard, calling_party=calling_party)
                    loop.feed_bytes(payload)
                    received = bytearray()
                    for _ in range(200):
                        received.extend(loop.step())
                        if payload in received:
                            break
                    self.assertEqual(bytes(received), payload)
                    for _ in range(20):
                        if loop.endpoint.connected and loop.peer.connected:
                            break
                        loop.step()
                    status = loop.status()
                    self.assertFalse(status["physical_v54_loop"])
                    self.assertEqual(status["standard"], standard)
                    self.assertTrue(status["endpoint_carrier"])
                    self.assertTrue(status["peer_carrier"])
                    self.assertEqual(status["tx_bytes"], len(payload))

    def test_bell103_and_v21_roundtrip_with_bounded_sample_impairment(self):
        payload = bytes(range(16))
        for standard in ("bell103", "v21"):
            impairment = AudioPathImpairment(
                gain_db=3, dc_offset=256, noise_rms=64,
                clip_level=10000, seed=7)
            loop = SoftwareFskAudioLoop(
                standard=standard,
                local_to_peer_impairment=impairment)
            loop.feed_bytes(payload)
            received = bytearray()
            for _ in range(100):
                received.extend(loop.step())
                if payload in received:
                    break

            self.assertIn(payload, received)
            decoded = received[received.index(payload):][:len(payload)]
            bit_errors = sum((sent ^ got).bit_count()
                             for sent, got in zip(payload, decoded))
            self.assertEqual(bit_errors, 0)
            self.assertGreater(impairment.report()["clipped_samples"], 0)

class ChainFallbackTests(unittest.TestCase):
    def run_chain(self, **kw):
        chain = V8Chain(True, **kw)
        answerer = Bell103Engine(False)                      # a 300 bps-only answerer: no V.8, no V.22
        sent = {"done": False}

        def hook(blk):
            if chain.kind == "b103" and chain.connected and not sent["done"]:
                chain.feed_bytes(b"ping\r\n")
                answerer.feed_bytes(b"pong\r\n")
                sent["done"] = True
        got_c, got_a = duplex(chain, answerer, 40, hook)
        return chain, got_c, got_a

    def test_opt_in_falls_back_from_a_failed_v22_attempt_to_300(self):
        chain, got_c, got_a = self.run_chain(b103_fallback=True, v22_attempt_seconds=4.0)
        texts = [str(e) for e in chain.events]
        self.assertTrue(any("Bell answer tone" in t for t in texts), texts)     # V.22 starts on the 2225 Hz tone
        self.assertTrue(any("falling back to Bell 103" in t for t in texts), texts)
        self.assertEqual(chain.kind, "b103")
        self.assertTrue(chain.connected)
        self.assertEqual(chain.bit_rate, 300)
        # the 300 bps answerer also decodes some junk from our earlier V.22 attempt, so compare the tail
        self.assertTrue(got_a.endswith(b"ping\r\n"), got_a)
        self.assertTrue(got_c.endswith(b"pong\r\n"), got_c)

    def test_default_never_leaves_v22_when_300_is_outside_the_range(self):
        chain, _, _ = self.run_chain()
        self.assertEqual(chain.kind, "v22")
        self.assertFalse(any("Bell 103" in str(e) for e in chain.events))

    def test_a_v22_answerer_is_not_pushed_to_300(self):
        caller = V8Chain(True, b103_fallback=True, v22_attempt_seconds=4.0)
        answerer = v22.V22Modem(False, 2400)
        duplex(caller, answerer, 30)
        self.assertEqual(caller.kind, "v22")
        self.assertTrue(caller.connected)

    def test_a_bell_103_answerer_gets_300_by_default(self):
        # NE BBS, 2026-12-18: a 300 bit/s-only answerer sent its 2225 Hz mark for 28 s while we waited out V.8 and
        # then offered only V.22. 300 bit/s is inside the default AT+MS range, which allows V8_MOD_V21.
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22 | V8_MOD_V21)
        answerer = Bell103Engine(False)
        seen = {"v22": None, "done": False}

        def hook(blk):
            if chain.kind == "v22" and seen["v22"] is None:
                seen["v22"] = blk / 50
            if chain.kind == "b103" and chain.connected and not seen["done"]:
                chain.feed_bytes(b"ping\r\n")
                answerer.feed_bytes(b"pong\r\n")
                seen["done"] = True
        got_c, got_a = duplex(chain, answerer, 20, hook)
        texts = [str(e) for e in chain.events]
        self.assertTrue(any("Bell answer tone" in t for t in texts), texts)
        self.assertLess(seen["v22"], 1.0)              # the tone ends the V.8 wait; no 7.75 s timeout
        self.assertTrue(any("it is a Bell 103 answerer" in t for t in texts), texts)
        self.assertEqual((chain.kind, chain.connected, chain.bit_rate), ("b103", True, 300))
        self.assertTrue(got_a.endswith(b"ping\r\n"), got_a)
        self.assertTrue(got_c.endswith(b"pong\r\n"), got_c)

    def test_a_bell_212a_answerer_stays_at_1200(self):
        chain = V8Chain(True, allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22 | V8_MOD_V21)
        answerer = v22.V22Modem(False, 1200, profile="bell212a")
        duplex(chain, answerer, 20)
        self.assertEqual((chain.kind, chain.connected, chain.bit_rate), ("v22", True, 1200))
        self.assertFalse(any("Bell 103" in str(e) for e in chain.events))

    def test_a_v22bis_answerer_is_not_pushed_to_300_by_default(self):
        chain = V8Chain(True, allow=V8_MOD_V22 | V8_MOD_V21)
        answerer = v22.V22Modem(False, 2400)
        duplex(chain, answerer, 20)
        self.assertEqual((chain.kind, chain.connected, chain.bit_rate), ("v22", True, 2400))

    def run_tone(self, tone_from_s, hz=2225.0, echo_db=None, seconds=14):
        """Caller chain against a bare unmodulated tone (an answerer that never answers), optionally with an
        echo of the caller's own signal at ``echo_db`` relative to the tone."""
        chain = V8Chain(True, allow=V8_MOD_V22 | V8_MOD_V21)
        chain._choose("v22")
        amp, prev = 4000.0, np.zeros(160)
        for blk in range(int(seconds * 50)):
            t = (blk * 160 + np.arange(160)) / 8000
            rx = amp * np.sin(2 * np.pi * hz * t) * (t >= tone_from_s)
            if echo_db is not None and np.any(prev):
                rx = rx + prev / np.sqrt(np.mean(prev ** 2)) * amp / np.sqrt(2) * 10 ** (echo_db / 20)
            prev = np.asarray(chain.tx_samples(160), dtype=float)
            chain.feed_pcm(pcm(np.round(rx)))
        return chain

    def test_a_short_late_2225_burst_is_not_a_bell_103_answerer(self):
        # Codex 1524: silence for the whole attempt, then 2225 Hz only in its last 200 ms.
        chain = self.run_tone(tone_from_s=7.8, seconds=8.0)
        self.assertEqual(chain.kind, "v22")
        self.assertFalse(any("Bell 103" in str(e) for e in chain.events))

    def test_an_off_bin_mark_under_our_own_echo_still_takes_300(self):
        # Codex 1524: 2227.5 Hz with our echo at -9 dB stayed at V.22 with 5 Hz-wide bins of 2220-2230 Hz.
        chain = self.run_tone(tone_from_s=0.0, hz=2227.5, echo_db=-9)
        self.assertEqual(chain.kind, "b103")

    def test_the_v22_test_hook_mutes_the_transmitter(self):
        os.environ["V22_TEST_MUTE_TX"] = "1"
        self.addCleanup(os.environ.pop, "V22_TEST_MUTE_TX", None)
        self.assertEqual(set(v22.V22Modem(True, 1200).tx_samples(800)), {0})


if __name__ == "__main__":
    unittest.main()
