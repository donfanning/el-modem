#!/usr/bin/env python3
"""Modem-layer call-progress classifiers for received call audio."""

import math
import struct
from collections.abc import Callable

SAMPLE_RATE = 8000
FRAME_SAMPLES = 160


def _goertzel_power(samples: list[int], frequency: float) -> float:
    coefficient = 2.0 * math.cos(2.0 * math.pi * frequency / SAMPLE_RATE)
    previous = 0.0
    previous2 = 0.0
    for sample in samples:
        current = sample + coefficient * previous - previous2
        previous2 = previous
        previous = current
    power = previous2 * previous2 + previous * previous - coefficient * previous * previous2
    return max(0.0, power) / (len(samples) * len(samples))


class BusyToneDetector:
    """Detect repeated North American 480+620 Hz busy cadence in PCM."""

    def __init__(self):
        self._pending = bytearray()
        self._current_state: bool | None = None
        self._state_samples = 0
        self._last_on_samples: int | None = None
        self._valid_cycles = 0
        self.detected = False

    def _frame_has_busy_tone(self, frame: list[int]) -> bool:
        mean_square = sum(sample * sample for sample in frame) / len(frame)
        if mean_square < 300 * 300:
            return False
        tone_480 = _goertzel_power(frame, 480.0)
        tone_620 = _goertzel_power(frame, 620.0)
        return (
            tone_480 > 20_000
            and tone_620 > 20_000
            and tone_480 / mean_square > 0.12
            and tone_620 / mean_square > 0.12
        )

    def feed_pcm(self, pcm: bytes) -> bool:
        if len(pcm) % 2:
            raise ValueError("PCM must contain whole 16-bit samples")
        self._pending.extend(pcm)
        frame_bytes = FRAME_SAMPLES * 2
        while len(self._pending) >= frame_bytes:
            frame_data = bytes(self._pending[:frame_bytes])
            del self._pending[:frame_bytes]
            frame = list(struct.unpack("<160h", frame_data))
            state = self._frame_has_busy_tone(frame)
            if self._current_state is None:
                self._current_state = state
                self._state_samples = FRAME_SAMPLES
                continue
            if state == self._current_state:
                self._state_samples += FRAME_SAMPLES
                continue

            previous_state = self._current_state
            duration = self._state_samples
            self._current_state = state
            self._state_samples = FRAME_SAMPLES

            if previous_state:
                if 2_800 <= duration <= 5_600:
                    self._last_on_samples = duration
                else:
                    self._last_on_samples = None
                    self._valid_cycles = 0
            elif self._last_on_samples is not None:
                if 2_800 <= duration <= 6_400:
                    self._valid_cycles += 1
                    if self._valid_cycles >= 2:
                        self.detected = True
                else:
                    self._valid_cycles = 0
                self._last_on_samples = None
        return self.detected


class RingbackToneDetector:
    """Detect North American 440+480 Hz ringback cadence from received audio."""

    def __init__(self):
        self._pending = bytearray()
        self._current_state: bool | None = None
        self._state_samples = 0
        self._valid_tone_burst = False
        self._ring_count = 0
        self.detected = False

    @property
    def ring_count(self) -> int:
        return self._ring_count

    def _frame_has_ringback(self, frame: list[int]) -> bool:
        mean_square = sum(sample * sample for sample in frame) / len(frame)
        if mean_square < 300 * 300:
            return False
        power_440 = _goertzel_power(frame, 440.0)
        power_480 = _goertzel_power(frame, 480.0)
        return (
            power_440 > 15_000
            and power_480 > 15_000
            and power_440 / mean_square > 0.08
            and power_480 / mean_square > 0.08
        )

    def feed_pcm(self, pcm: bytes) -> bool:
        if len(pcm) % 2:
            raise ValueError("PCM must contain whole 16-bit samples")
        self._pending.extend(pcm)
        frame_bytes = FRAME_SAMPLES * 2
        while len(self._pending) >= frame_bytes:
            frame_data = bytes(self._pending[:frame_bytes])
            del self._pending[:frame_bytes]
            frame = list(struct.unpack("<160h", frame_data))
            state = self._frame_has_ringback(frame)
            if self._current_state is None:
                self._current_state = state
                self._state_samples = FRAME_SAMPLES
                continue
            if state == self._current_state:
                self._state_samples += FRAME_SAMPLES
                continue

            previous_state = self._current_state
            duration = self._state_samples
            self._current_state = state
            self._state_samples = FRAME_SAMPLES
            if previous_state:
                self._valid_tone_burst = 12_000 <= duration <= 20_000
            elif self._valid_tone_burst:
                if 24_000 <= duration <= 40_000:
                    self._ring_count += 1
                    self.detected = True
                self._valid_tone_burst = False
        return self.detected


class VoiceActivityDetector:
    """Heuristically detect speech-like broadband audio, excluding pure tones."""

    def __init__(self):
        self._pending = bytearray()
        self._active_frames = 0
        self._inactive_frames = 0
        self.detected = False

    def _frame_has_speech_like_energy(self, frame: list[int]) -> bool:
        mean_square = sum(sample * sample for sample in frame) / len(frame)
        if mean_square < 450 * 450:
            return False
        band_powers = [
            _goertzel_power(frame, frequency)
            for frequency in range(300, 3401, 100)
        ]
        total = sum(band_powers)
        if total == 0:
            return False
        strongest = max(band_powers)
        occupied_bins = sum(power >= strongest * 0.035 for power in band_powers)
        return occupied_bins >= 7 and strongest / total < 0.65

    def feed_pcm(self, pcm: bytes) -> bool:
        if len(pcm) % 2:
            raise ValueError("PCM must contain whole 16-bit samples")
        self._pending.extend(pcm)
        frame_bytes = FRAME_SAMPLES * 2
        while len(self._pending) >= frame_bytes:
            frame_data = bytes(self._pending[:frame_bytes])
            del self._pending[:frame_bytes]
            frame = list(struct.unpack("<160h", frame_data))
            if self._frame_has_speech_like_energy(frame):
                self._active_frames += 1
                self._inactive_frames = 0
            else:
                self._inactive_frames += 1
                if self._inactive_frames >= 3:
                    self._active_frames = 0
            if self._active_frames >= 3:
                self.detected = True
        return self.detected


class OutgoingCallProgressMonitor:
    """Classify locally received call-progress audio and notify the DCE."""

    def __init__(self, notify: Callable[[str], None]):
        self._notify = notify
        self._busy = BusyToneDetector()
        self._ringback = RingbackToneDetector()
        self._voice = VoiceActivityDetector()
        self._finished = False

    def feed_pcm(self, pcm: bytes) -> str | None:
        if self._finished:
            return None
        if self._busy.feed_pcm(pcm):
            self._finished = True
            self._notify("BUSY")
            return "BUSY"
        previous_rings = self._ringback.ring_count
        self._ringback.feed_pcm(pcm)
        new_rings = self._ringback.ring_count - previous_rings
        if self._voice.feed_pcm(pcm):
            self._finished = True
            self._notify("VOICE")
            return "VOICE"
        if new_rings > 0:
            for _ in range(new_rings):
                self._notify("RING")
            return "RING"
        return None


class AnsweredCallVoiceWatch:
    """Was an answered outgoing call picked up by a voice rather than a modem?

    Call progress before answer (OutgoingCallProgressMonitor) never sees a call that a person, or a voice system,
    answers: many trunks send no early media, so the first far-end audio arrives after the answer. This watches the
    received audio from the answer until the first modem answer signal (ANS/ANSam 2100 Hz, Bell 2225 Hz, V.22bis
    USB1 2250 Hz, V.21 answer channel 1650/1850 Hz, V.32 AC 600+3000 Hz) and stops there for good: modem training
    that follows is as broadband as speech. Speech heard before any answer signal makes `voice` true; the DCE then
    reports VOICE instead of NO CARRIER when that call ends without CONNECT. It never shortens or ends a call itself,
    so a board behind an announcement still gets its full handshake (Particles! and Electronic Chicken, 2026-12-19:
    both answered with speech and showed NO CARRIER)."""

    ANSWER_HZ = (1650.0, 1850.0, 2100.0, 2225.0, 2250.0)
    AC_HZ = (600.0, 3000.0)
    SPEECH_HZ = tuple(float(f) for f in range(300, 3401, 100))
    TONE_FRACTION = 0.25        # of the frame's power; a pure tone puts 0.5 of it in its own Goertzel bin
    TONE_FRAMES = 3             # consecutive frames, as the speech detector's run
    SPEECH_FRAMES = 3           # counted as VoiceActivityDetector counts: a run survives up to two other frames
    SPEECH_GAP_FRAMES = 3
    # Speech puts most of its power below 1 kHz; flat noise puts 8 of the 32 bands' worth (0.25) there. Voiced frames
    # of the two voice answers of 2026-12-19 had a median of 0.72 and 0.83; Gaussian line noise 0.17-0.39.
    SPEECH_LOW_BAND_HZ = 1000.0
    SPEECH_LOW_FRACTION = 0.5

    def __init__(self):
        import numpy as np
        self._np = np
        n = np.arange(FRAME_SAMPLES)

        def basis(freqs):
            return np.exp(-2j * np.pi * np.outer(np.asarray(freqs) / SAMPLE_RATE, n))
        self._answer = basis(self.ANSWER_HZ)
        self._ac = basis(self.AC_HZ)
        self._speech = basis(self.SPEECH_HZ)
        self._pending = bytearray()
        self._tone_run = 0
        self._speech_run = 0
        self._speech_gap = 0
        self._low_bands = sum(1 for f in self.SPEECH_HZ if f < self.SPEECH_LOW_BAND_HZ)
        self.modem_heard = False
        self.voice_heard = False
        self.stopped = False

    @property
    def voice(self) -> bool:
        return self.voice_heard and not self.modem_heard

    def stop(self) -> None:
        self.stopped = True
        self._pending.clear()

    def _powers(self, matrix, x):
        # The Goertzel power of _goertzel_power at each frequency: |DFT at f|^2 / N^2.
        return self._np.abs(matrix @ x) ** 2 / (FRAME_SAMPLES * FRAME_SAMPLES)

    def _frame(self, x) -> None:
        mean_square = float(self._np.mean(x * x))
        if mean_square < 300 * 300:
            self._tone_run = 0
            self._speech_frame(False)
            return
        answer = self._powers(self._answer, x)
        ac = self._powers(self._ac, x)
        tone = (float(answer.max()) >= self.TONE_FRACTION * mean_square
                or (float(ac.sum()) >= self.TONE_FRACTION * mean_square
                    and float(ac.min()) >= 0.1 * mean_square))
        self._tone_run = self._tone_run + 1 if tone else 0
        if self._tone_run >= self.TONE_FRAMES:
            self.modem_heard = True
            self.stop()
            return
        if self.voice_heard:
            return
        if mean_square < 450 * 450:
            self._speech_frame(False)
            return
        bands = self._powers(self._speech, x)
        total = float(bands.sum())
        strongest = float(bands.max())
        # VoiceActivityDetector._frame_has_speech_like_energy, on the same bands, and a speech-like tilt.
        speech = (total > 0 and int((bands >= strongest * 0.035).sum()) >= 7 and strongest / total < 0.65
                  and float(bands[:self._low_bands].sum()) >= self.SPEECH_LOW_FRACTION * total)
        self._speech_frame(speech)

    def _speech_frame(self, speech: bool) -> None:
        if speech:
            self._speech_run += 1
            self._speech_gap = 0
        else:
            self._speech_gap += 1
            if self._speech_gap >= self.SPEECH_GAP_FRAMES:
                self._speech_run = 0
        if self._speech_run >= self.SPEECH_FRAMES:
            self.voice_heard = True

    def feed_pcm(self, pcm: bytes) -> None:
        if self.stopped:
            return
        self._pending.extend(pcm)
        frame_bytes = FRAME_SAMPLES * 2
        while len(self._pending) >= frame_bytes and not self.stopped:
            x = self._np.frombuffer(bytes(self._pending[:frame_bytes]), dtype="<i2").astype(float)
            del self._pending[:frame_bytes]
            self._frame(x)
