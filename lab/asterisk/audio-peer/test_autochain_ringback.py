"""In-band ringback and connecting chimes must not start the calling chain's V.8 patience clock.

TuxedoCat BBS (2026-12-08): the far end's provider answered the SIP leg at 2 s, played a chime and ringback while it
rang a USR Courier, and the Courier sent a 2.25 s ANSam at 9.35 s. The chime had started the 6 s patience clock at
1.94 s, so the chain abandoned V.8 at 7.96 s, listened silently through the ANSam and connected V.22bis at 2400.
"""
import math
import struct
import unittest

import numpy as np

import autochain
import v8

FS = 8000


def tone(freqs, seconds, amp=6000.0):
    t = np.arange(int(seconds * FS)) / FS
    return sum(amp * np.sin(2 * math.pi * f * t) for f in freqs) / len(freqs)


def silence(seconds):
    return np.zeros(int(seconds * FS))


def run(signal):
    """Feed ``signal`` to a calling V8Chain in 20 ms blocks; return (time, kind, V.8 stage) whenever they change."""
    chain = autochain.V8Chain(True)
    seen, last = [], None
    pcm = np.clip(signal, -32768, 32767).astype(np.int16)
    for i in range(0, len(pcm), 160):
        block = pcm[i:i + 160]
        chain.feed_pcm(struct.pack('<%dh' % len(block), *block.tolist()))
        chain.tx_samples(len(block))
        state = (chain.kind, getattr(getattr(chain, '_v8', None), '_stage', None))
        if state != last:
            seen.append((round(i / FS, 2), *state))
            last = state
    return seen


def chime_then_ringback(ring_cycles):
    parts = [silence(1.9), tone((700.0, 1100.0), 0.5), tone((900.0, 1500.0), 0.4), tone((1500.0, 1700.0), 0.3)]
    for _ in range(ring_cycles):
        parts += [tone((440.0, 480.0), 2.0), silence(4.0)]
    return np.concatenate(parts)


def ansam(seconds):
    return v8._AnsAm(6000.0).read(int(seconds * FS))


class RingbackPatienceTests(unittest.TestCase):
    def test_a_late_ansam_after_chime_and_ringback_still_gets_v8(self):
        # TuxedoCat's shape: chime, one ring, then a short ANSam about 9 s in.
        signal = np.concatenate([chime_then_ringback(1), silence(0.5), ansam(2.25), silence(1.0)])
        seen = run(signal)
        kinds = [kind for _, kind, _ in seen]
        stages = [stage for _, _, stage in seen]
        self.assertNotIn('v22', kinds, seen)
        self.assertIn('cm', stages, seen)
        cm_at = next(t for t, _, stage in seen if stage == 'cm')
        ansam_starts = len(chime_then_ringback(1)) / FS + 0.5
        self.assertLess(cm_at, ansam_starts + 2.25, 'CM must start while the ANSam is still on the line')

    def test_several_rings_do_not_hit_the_no_signal_bound(self):
        # Four rings (about 26 s) before the answer tone: still V.8, not abandoned at patience + grace (14 s).
        signal = np.concatenate([chime_then_ringback(4), silence(0.5), ansam(3.0), silence(1.0)])
        seen = run(signal)
        self.assertNotIn('v22', [kind for _, kind, _ in seen], seen)
        self.assertIn('cm', [stage for _, _, stage in seen], seen)

    def test_a_modem_answer_tone_still_starts_the_clock(self):
        # Plain modem sound counts as before: a USB1 answerer (2250 Hz, no answer tone) falls back to V.22bis.
        signal = np.concatenate([silence(1.5), tone((2250.0,), 6.0)])
        seen = run(signal)
        self.assertIn('v22', [kind for _, kind, _ in seen], seen)



DBM0_PEAK = 32124 / 10 ** (3.17 / 20)


def level(dbm0):
    """Peak amplitude of a sine at ``dbm0``."""
    return DBM0_PEAK * 10 ** (dbm0 / 20)


def noise(seconds, dbm0, seed=1):
    """White noise whose mean power is that of a sine at ``dbm0``."""
    return np.random.default_rng(seed).normal(0.0, level(dbm0) / math.sqrt(2), int(seconds * FS))


def classify(signal):
    """Feed ``signal`` to a calling chain; per 20 ms block return (time, heard as a modem answer, the chain's latest
    call-progress time: sound that is not a modem moves it)."""
    chain = autochain.V8Chain(True)
    out = []
    pcm = np.clip(signal, -32768, 32767).astype(np.int16)
    for i in range(0, len(pcm) - 159, 160):
        chain.feed_pcm(struct.pack('<160h', *pcm[i:i + 160].tolist()))
        chain.tx_samples(160)
        out.append((i / FS, chain._heard_signal(), getattr(chain, '_progress_at', None)))
    return out


class LineRelativeDetectionTests(unittest.TestCase):
    """Sound and modem tone are judged against the line as measured, not a fixed loudness."""

    def test_a_faint_answer_tone_on_a_quiet_line_is_heard(self):
        # -46 dBm0: above the V-series OFF level (-48), below the old fixed RMS-100 gate (-44 dBm0).
        signal = np.concatenate([silence(1.0), level(-46) / 6000.0 * ansam(3.0)])
        late = [heard for t, heard, _ in classify(signal) if t > 1.2]
        self.assertTrue(all(late))

    def test_an_answer_tone_on_a_noisy_line_is_still_a_modem(self):
        # 10 dB above -40 dBm0 line noise: the floor is measured first, then taken off before the purity test.
        quiet = noise(7.0, -40.0)
        tone_part = quiet[-int(3.0 * FS):] + level(-30) / 6000.0 * ansam(3.0)
        signal = np.concatenate([quiet[:int(4.0 * FS)], tone_part])
        late = [heard for t, heard, _ in classify(signal) if t > 4.2]
        self.assertGreater(sum(late) / len(late), 0.9)

    def test_steady_line_noise_is_never_a_modem_and_stops_being_progress_once_measured(self):
        rows = classify(noise(9.0, -40.0))
        self.assertFalse(any(heard for t, heard, _ in rows if t >= autochain.SUSTAINED_SOUND_S))
        last_progress = max(p for _, _, p in rows if p is not None)
        self.assertLess(last_progress, 6.5)          # once a patience window of it is heard, it is the floor

    def test_ringback_is_call_progress_never_a_modem(self):
        signal = np.concatenate([silence(1.0), tone((440.0, 480.0), 2.0), silence(1.0)]) + noise(4.0, -55.0)
        rows = classify(signal)
        self.assertFalse(any(heard for _, heard, _ in rows))
        self.assertGreater(max(p for _, _, p in rows if p is not None), 2.5)


if __name__ == '__main__':
    unittest.main()
