"""Streaming receiver for G.711 V.90 digital Phase 3 codewords.

This is the transparent digital-side boundary, not a PCM demodulator. It
recognizes S_d/S'_d, tracks the known TRN1d GPC sequence, and accepts Jd only
after its sync, reserved fields, and CRC all validate. The caller's analogue
DSP still needs to recover exact G.711 octets from RTP/PCM before using it.
"""

from __future__ import annotations

from collections import deque

from v90_dil import g711_ucode_codewords
from v90_digital_tx import sd_codewords, sd_prime_codewords
import v34_info


def parse_jd_bits(bits) -> dict | None:
    """Parse one 72-bit Table 13 Jd frame, or return None when invalid."""
    values = [int(bit) for bit in bits]
    if len(values) != 72 or any(bit not in (0, 1) for bit in values):
        return None
    if values[:17] != [1] * 17 or values[17] != 0:
        return None
    if values[34] != 0 or values[51] != 0 or values[68:72] != [0] * 4:
        return None
    if any(values[41:47]):
        return None
    lookahead = values[49] | (values[50] << 1)
    if not 1 <= lookahead <= 3:
        return None
    information = values[18:34] + values[35:51]
    received_crc = sum(bit << index for index, bit in enumerate(values[52:68]))
    if received_crc != v34_info.crc16(information):
        return None
    mask = sum(bit << index for index, bit in enumerate(values[18:34]))
    mask |= sum(bit << (16 + index)
                for index, bit in enumerate(values[35:47]))
    return {
        "rate_mask": mask,
        "phase3_16point": bool(values[47]),
        "renegotiation_16point": bool(values[48]),
        "max_lookahead": lookahead,
        "bits": tuple(values),
    }


class V90AnalogueDownstreamPhase3Receiver:
    """Consume arbitrary chunks of negotiated-law G.711 octets.

    Event dictionaries include ``event`` and an absolute 8 kHz ``at`` sample.
    ``sd_transition`` marks the first S'_d codeword. ``jd`` carries the parsed
    Jd frame. After the caller reports its S response, the receiver validates
    J'_d and returns exactly the requested number of following DIL octets.
    """

    # Fraction of TRN1d signs (at least the 2040T minimum) that must match the
    # complemented 8.4.5 reference before the complemented Jd state is tried.
    COMPLEMENT_MATCH = 0.99

    SEARCH_SD = "search-sd"
    READ_SD_PRIME = "read-sd-prime"
    READ_TRN1D = "read-trn1d"
    JD_FOUND = "jd-found"
    READ_DIL = "read-dil"
    PHASE3_DONE = "phase3-done"
    # Digital Jd can continue for the measured round-trip delay after the
    # analogue caller transmits S. The protocol timer in the caller controller
    # bounds the wait; this receiver must not impose a short frame-count limit.

    def __init__(self, uinfo: int, law: str, *, trn1d_min_symbols: int = 2040):
        if isinstance(trn1d_min_symbols, bool) or trn1d_min_symbols < 2040:
            raise ValueError("TRN1d minimum must be at least 2040 symbols")
        self.uinfo = int(uinfo)
        self.law = law.lower()
        self.state = self.SEARCH_SD
        table = g711_ucode_codewords(self.law)
        self._sign_by_octet = {}
        for code in table:
            code = int(code)
            self._sign_by_octet[code] = 1
            self._sign_by_octet[code ^ 0x80] = 0
        self._sd = sd_codewords(self.uinfo, self.law)
        self._sd_prime = sd_prime_codewords(self.uinfo, self.law)
        self._mark_window: deque[int] = deque(maxlen=len(self._sd))
        self._sd_prime_index = 0
        self._trn_min = int(trn1d_min_symbols)
        self._trn_count = 0
        self._previous_sign: int | None = None
        self._gpc_history = [0] * 23
        # 8.4.5 TRN1d reference (GPC-scrambled ones from a zero state), to tell a
        # standard TRN1d from a sign-complemented one (see _consume_training_symbol).
        self._trn_ref_history = [0] * 23
        self._trn_complemented = 0
        self._trn_observed = 0
        # RTP-erasure recovery (see conceal): symbols still needed to refill the
        # scrambler span, and whether Jd may be searched self-synchronised.
        self._trn_resync = 0
        self._selfsync_search = False
        self._diff_history = [0] * 23
        self._jd_resync = 0
        # Earliest J-prime-d after caller S, in samples: the answerer must hear S
        # first. Set from the measured round trip by the engine; None keeps the
        # conservative rule (no erasure once caller S is armed near J-prime-d).
        self.jprime_min_delay: int | None = None
        self.concealed_codewords = 0
        self._jd_candidates: list[dict] = []
        self._jd_history: list[int] | None = None
        self._jd_previous_sign: int | None = None
        self._post_jd_bits = 0
        self._caller_s_armed = False
        self._caller_s_sent_at: int | None = None
        self._jd_symbols_to_finish: int | None = None
        self._jprime_zero_count = 0
        self._jprime_frame_bits: list[int] = []
        self._jprime_frames_waited = 0
        self._expected_dil: int | None = None
        self._dil_received = 0
        self._events: list[dict] = []
        self._next_sample: int | None = None
        self.codeword_errors = 0
        # Keep the most recent parser failures for startup qualification. This
        # is bounded so a malformed line cannot grow the diagnostic state
        # without limit, and it does not affect decoding decisions.
        self.codeword_error_events: deque[dict] = deque(maxlen=16)

    def _matches_mark_codeword(self, expected: int, received: int) -> bool:
        """Compare S_d marker octets, allowing PCMU's two zero encodings.

        V.90 defines both +0 and -0 in the S_d/S'_d patterns. A μ-law RTP
        path can canonicalize negative zero (0x7f) to positive zero (0xff)
        without changing the decoded waveform. Keep this tolerance scoped to
        the two known marker patterns; later training/codeword parsing still
        uses the exact negotiated codeword mapping.
        """
        if expected == received:
            return True
        return (self.law == "pcmu"
                and expected in (0x7f, 0xff)
                and received in (0x7f, 0xff))

    def _matches_mark(self, expected: bytes, received: bytes) -> bool:
        return (len(expected) == len(received)
                and all(self._matches_mark_codeword(want, got)
                        for want, got in zip(expected, received)))

    def feed(self, codewords: bytes | bytearray | memoryview, *, at: int,
             sequence_at: int | None = None, on_event=None
             ) -> list[dict]:
        """Feed G.711 octets with protocol time `at` and optional stream index.

        RTP clock fitting can map adjacent receive chunks to media timestamps
        whose integer difference alternates between 159 and 160 samples. That
        is useful for protocol event scheduling, but the octet stream itself
        remains contiguous. `sequence_at` carries its receive-clock position
        for the continuity guard while events continue to use media-clock
        `at`.
        """
        start = int(at)
        stream_start = start if sequence_at is None else int(sequence_at)
        if self._next_sample is not None and stream_start != self._next_sample:
            raise ValueError("G.711 input chunks must be contiguous on the sample clock")
        self._next_sample = stream_start + len(codewords)
        self._events = []
        dil_bytes = bytearray()
        phase4_bytes = bytearray()
        if self.state == self.PHASE3_DONE:                  # for the rest of the call
            phase4_bytes += codewords
            codewords = phase4_bytes
            unread = ()
        else:
            unread = codewords
        for offset, raw in enumerate(unread):
            sample = start + offset
            octet = int(raw)
            if self.state == self.PHASE3_DONE:
                # The final caller S/S-bar can end in the middle of an RTP
                # payload. Preserve the remaining exact-law octets for the
                # Phase 4 R-i/MP receiver instead of silently dropping them.
                phase4_bytes.append(octet)
                continue
            if self.state == self.SEARCH_SD:
                self._mark_window.append(octet)
                if (len(self._mark_window) == len(self._sd)
                        and self._matches_mark(self._sd,
                                               bytes(self._mark_window))):
                    self.state = self.READ_SD_PRIME
                    self._sd_prime_index = 0
                    self._emit({"event": "sd_mark",
                                "at": sample + 1 - len(self._sd)}, on_event)
                continue
            if self.state == self.READ_SD_PRIME:
                if not self._matches_mark_codeword(
                        int(self._sd_prime[self._sd_prime_index]), octet):
                    # A malformed mark is not a transition; resume bounded
                    # search from the most recent 384 symbols.
                    self._record_codeword_error(
                        "invalid-sd-prime-codeword", sample,
                        expected=int(self._sd_prime[self._sd_prime_index]),
                        received=octet)
                    self.state = self.SEARCH_SD
                    self._mark_window.clear()
                    self._mark_window.append(octet)
                    continue
                if self._sd_prime_index == 0:
                    self._emit({"event": "sd_transition", "at": sample},
                               on_event)
                self._sd_prime_index += 1
                if self._sd_prime_index == len(self._sd_prime):
                    self.state = self.READ_TRN1D
                continue
            if self.state == self.READ_TRN1D:
                sign = self._sign_by_octet.get(octet)
                if sign is None:
                    self._record_codeword_error(
                        "invalid-trn1d-codeword", sample, received=octet)
                    self._reset_to_search()
                    continue
                # Keep a candidate decoder at each possible TRN1d end. The
                # first Jd bits can resemble continued training, so declaring
                # the boundary from one sign transition is unsafe. A valid
                # sync+CRC frame selects the correct boundary retrospectively.
                if self._trn_resync:
                    # After an erasure the registers below hold pre-gap signs:
                    # refill their 23-symbol span before seeding Jd candidates.
                    self._trn_resync -= 1
                    self._consume_training_symbol(sign)
                    self._trn_count += 1
                    if self._trn_count == self._trn_min:
                        self._emit({"event": "trn1d_min_complete",
                                    "at": sample + 1}, on_event)
                    continue
                if self._trn_count >= self._trn_min:
                    variants = [("spec", self._gpc_history, self._previous_sign)]
                    if self._selfsync_search:
                        # The erasure may have hidden the TRN1d-to-Jd boundary.
                        # Jd's descrambler is self-synchronising, so a start
                        # seeded from the received sign differences decodes any
                        # later Jd frame (the Patton's 2nd copy, review #990).
                        variants.append(("self-sync-after-erasure",
                                         self._diff_history, self._previous_sign))
                    if (self._trn_observed
                            and self._trn_complemented
                            >= self.COMPLEMENT_MATCH * self._trn_observed):
                        # TRN1d is the complement of 8.4.5's. Seed from the
                        # predicted standard register and the predicted final
                        # sign, not the received signs, so one corrupt training
                        # sign cannot poison the Jd start state (review #992).
                        variants.append(("complemented-trn1d",
                                         self._trn_ref_history,
                                         1 - self._trn_ref_history[0]))
                    for variant, history, previous in variants:
                        self._jd_candidates.append({
                            "start": sample,
                            "previous_sign": previous,
                            "history": history.copy(),
                            "scrambler_state": variant,
                            "bits": [],
                        })
                    self._advance_jd_candidates(sign, sample, on_event)
                self._consume_training_symbol(sign)
                self._trn_count += 1
                if self._trn_count == self._trn_min:
                    self._emit({"event": "trn1d_min_complete",
                                "at": sample + 1}, on_event)
                continue
            if self.state == self.JD_FOUND:
                self._receive_jd_continuation(octet, sample, on_event)
                continue
            if self.state == self.READ_DIL:
                dil_bytes.append(octet)
                self._dil_received += 1
                if self._dil_received == self._expected_dil:
                    self.state = self.PHASE3_DONE
                continue
        if dil_bytes:
            self._emit({"event": "dil_codewords",
                        "at": start + len(codewords),
                        "codewords": bytes(dil_bytes),
                        "received": self._dil_received,
                        "complete": self.state == self.PHASE3_DONE}, on_event)
        if phase4_bytes:
            self._emit({"event": "phase4_codewords",
                        "at": start + len(codewords),
                        "codewords": bytes(phase4_bytes)}, on_event)
        return list(self._events)

    def conceal(self, count: int, *, at: int, sequence_at: int | None = None,
                on_event=None) -> list[dict] | None:
        """Treat ``count`` missing codewords (an RTP gap) as an erasure; None where it can't.

        Every Phase 3 downstream signal either repeats or is counted, so a lost
        packet costs a copy or a few symbols, not the call (2026-11-21: one 20 ms
        gap ended a Patton 3120 call). The cases:
        - Sd search: the search just continues.
        - Sd-prime: counted through, unless the gap hides its first codeword (the
          transition that times the caller's response).
        - TRN1d: the symbol count and the 8.4.5 reference advance; candidate Jd
          starts wait one scrambler span (24 symbols) and then also include a
          self-synchronised start in case the gap hid the TRN1d-to-Jd boundary.
        - Jd: the frame phase advances and the descrambler refills; refused when
          caller S is armed close enough that J-prime-d could lie in the gap.
        - DIL: counted as received; unknown octets are reported as erased.
        Refused (None) otherwise, keeping the fail-closed rule.
        """
        count = int(count)
        if count < 0:
            raise ValueError("erasure length must be nonnegative")
        stream_start = int(at) if sequence_at is None else int(sequence_at)
        if self._next_sample is not None and stream_start != self._next_sample:
            raise ValueError("an erasure must start where the last chunk ended")
        span = 24
        state = self.state
        if state == self.READ_SD_PRIME:
            remaining = len(self._sd_prime) - self._sd_prime_index
            if self._sd_prime_index == 0 or count >= remaining:
                return None
        elif state == self.JD_FOUND:
            if self._caller_s_armed and (self._jd_symbols_to_finish or 0) < count + span:
                earliest = (None if self.jprime_min_delay is None or self._caller_s_sent_at is None
                            else self._caller_s_sent_at + int(self.jprime_min_delay))
                if earliest is None or int(at) + count + span > earliest:
                    return None
        elif state == self.READ_DIL:
            if self._expected_dil is None or count > self._expected_dil - self._dil_received:
                return None
        elif state not in (self.SEARCH_SD, self.READ_TRN1D):
            return None
        self._events = []
        if state == self.SEARCH_SD:
            self._mark_window.clear()
        elif state == self.READ_SD_PRIME:
            self._sd_prime_index += count
        elif state == self.READ_TRN1D:
            before = self._trn_count
            for _ in range(count):                      # the reference is autonomous
                ref = 1 ^ self._trn_ref_history[17] ^ self._trn_ref_history[22]
                self._trn_ref_history = [ref, *self._trn_ref_history[:22]]
            self._trn_count += count
            self._previous_sign = None
            self._jd_candidates.clear()
            self._trn_resync = span
            self._selfsync_search = True
            if before < self._trn_min <= self._trn_count:
                self._emit({"event": "trn1d_min_complete",
                            "at": int(at) + self._trn_min - before}, on_event)
        elif state == self.JD_FOUND:
            self._post_jd_bits += count
            if self._caller_s_armed:
                self._jd_symbols_to_finish = max(0, self._jd_symbols_to_finish - count)
            self._jd_previous_sign = None
            # Refill the descrambler, then resume at the next Jd frame boundary
            # (J-prime-d is accepted only there; the phase is known exactly).
            refill = self._post_jd_bits + span
            self._jd_resync = -(-refill // 72) * 72 - self._post_jd_bits
            self._jprime_frame_bits = []
            self._jprime_zero_count = 0
        elif state == self.READ_DIL:
            self._dil_received += count
            if self._dil_received == self._expected_dil:
                self.state = self.PHASE3_DONE
            self._emit({"event": "dil_codewords", "at": int(at) + count,
                        "codewords": bytes([0xFF]) * count, "erased": count,
                        "received": self._dil_received,
                        "complete": self.state == self.PHASE3_DONE}, on_event)
        self.concealed_codewords += count
        self._next_sample = stream_start + count
        return list(self._events)

    def skip_phase4_samples(self, count: int) -> None:
        """Advance the contiguity guard over a gap the Phase 4 receiver concealed."""
        if self.state != self.PHASE3_DONE or self._next_sample is None:
            raise RuntimeError("only a gap after Phase 3 can be skipped")
        self._next_sample += int(count)

    def _emit(self, event: dict, on_event=None) -> None:
        self._events.append(event)
        if on_event is not None:
            on_event(event)

    def set_expected_dil(self, symbols: int) -> None:
        """Set the caller-requested DIL length before receiving J′d."""
        value = int(symbols)
        if value < 0:
            raise ValueError("expected DIL length cannot be negative")
        if self.state in (self.READ_DIL, self.PHASE3_DONE):
            raise RuntimeError("DIL length must be set before J′d")
        self._expected_dil = value

    def notify_caller_s_sent(self, at: int) -> None:
        """Arm J′d recognition where caller S starts transmitting."""
        if self.state != self.JD_FOUND or self._jd_history is None:
            raise RuntimeError("caller S can only follow a valid Jd")
        if self._caller_s_armed:
            raise RuntimeError("caller S was already reported")
        self._caller_s_armed = True
        self._caller_s_sent_at = int(at)
        phase = self._post_jd_bits % 72
        # The answerer completes its in-flight Jd. At an exact boundary it
        # starts another frame before acting on the S event.
        self._jd_symbols_to_finish = 72 - phase
        self._jprime_zero_count = 0
        self._jprime_frame_bits = []
        self._jprime_frames_waited = 0

    def _receive_jd_continuation(self, octet: int, sample: int,
                                 on_event=None) -> None:
        sign = self._sign_by_octet.get(octet)
        if sign is None or self._jd_history is None:
            self._record_codeword_error(
                "invalid-jd-continuation-codeword", sample, received=octet)
            self._reset_to_search()
            return
        scrambled = (sign if self._jd_previous_sign is None
                     else sign ^ self._jd_previous_sign)
        self._jd_previous_sign = sign
        bit = scrambled ^ self._jd_history[17] ^ self._jd_history[22]
        self._jd_history = [scrambled, *self._jd_history[:22]]
        self._post_jd_bits += 1
        if self._jd_resync:
            # Refilling the descrambler after an erasure: these bits are not Jd.
            self._jd_resync -= 1
            if self._caller_s_armed and self._jd_symbols_to_finish:
                self._jd_symbols_to_finish -= 1
            return
        if not self._caller_s_armed:
            return
        if self._jd_symbols_to_finish:
            self._jd_symbols_to_finish -= 1
            return
        # A digital answerer may already have a complete Jd frame buffered
        # beyond the frame intersected by caller S. Continue across valid Jd
        # frames and accept J′d only at a frame boundary; packet scheduling
        # must not make the caller miss its 12-zero terminator.
        if self._jprime_frame_bits:
            self._jprime_frame_bits.append(bit)
            if len(self._jprime_frame_bits) == 72:
                if parse_jd_bits(self._jprime_frame_bits) is None:
                    self._record_codeword_error(
                        "invalid-jd-frame-after-caller-s", sample,
                        frame_bits="".join(map(str, self._jprime_frame_bits)))
                    trailing = len(self._jprime_frame_bits) - len(
                        "".join(map(str, self._jprime_frame_bits)).rstrip("0"))
                    self._jprime_frame_bits = []
                    if trailing >= 12:
                        # PROVISIONAL (review #1007): on a Patton 3120 (2026-11-22) the last Jd frames were followed by
                        # spliced silence (92 x 0xff) that hid J'-d; the "frame" that failed its CRC ended in >= 12
                        # zeros. Treat those as J'-d ending at the 12th zero and count the rest as DIL (Phase 4 R-i
                        # acquisition is phase-independent). Silence alone can fake this, so a later DIL-pattern check
                        # should confirm it; a damaged-Jd-then-silence capture is the wanted negative fixture.
                        past = trailing - 12
                        self._emit({"event": "jd_prime", "at": sample + 1 - past, "resynced": True}, on_event)
                        self._caller_s_armed = False
                        self._jprime_zero_count = 0
                        self._dil_received = 0
                        self.state = (self.READ_DIL if self._expected_dil else self.PHASE3_DONE)
                        if past and self.state == self.READ_DIL:
                            take = min(past, self._expected_dil)
                            self._dil_received = take
                            if self._dil_received == self._expected_dil:
                                self.state = self.PHASE3_DONE
                            self._emit({"event": "dil_codewords", "at": sample + 1,
                                        "codewords": bytes([0xFF]) * take, "resynced": take,
                                        "received": self._dil_received,
                                        "complete": self.state == self.PHASE3_DONE}, on_event)
                        return
                    # Not J'-d: keep listening (one damaged frame must not end Phase 3 - it used to disarm for good).
                    self._jprime_zero_count = 0
                    return
                self._jprime_frames_waited += 1
                self._jprime_frame_bits = []
            return
        if bit == 0:
            self._jprime_zero_count += 1
        else:
            self._jprime_zero_count = 0
            self._jprime_frame_bits = [bit]
        if self._jprime_zero_count < 12:
            return
        self._emit({"event": "jd_prime", "at": sample + 1}, on_event)
        self._caller_s_armed = False
        self._jprime_zero_count = 0
        self._jprime_frame_bits = []
        self._dil_received = 0
        self.state = (self.READ_DIL if self._expected_dil
                      else self.PHASE3_DONE)

    def _consume_training_symbol(self, sign: int) -> None:
        """TRN1d transmits the scrambled sign without Jd differential coding.

        That is the 8.4.5 TRN1d, and Jd's scrambler continues from those signs.
        A Patton 3120 sends every TRN1d sign complemented, then seeds Jd's
        scrambler as if they had standard polarity (review #990, 2026-11-21:
        exact over 32,736 symbols on three calls; its first Jd decodes only from
        that state). The reference below detects such a TRN1d, so Jd candidates
        can try the complemented state only when the training supports it.
        """
        ref = 1 ^ self._trn_ref_history[17] ^ self._trn_ref_history[22]
        self._trn_ref_history = [ref, *self._trn_ref_history[:22]]
        if sign != ref:
            self._trn_complemented += 1
        self._trn_observed += 1
        if self._previous_sign is not None:
            self._diff_history = [sign ^ self._previous_sign, *self._diff_history[:22]]
        self._previous_sign = sign
        self._gpc_history = [sign, *self._gpc_history[:22]]

    def _record_codeword_error(self, reason: str, sample: int, **details) -> None:
        self.codeword_errors += 1
        self.codeword_error_events.append({
            "reason": str(reason), "sample": int(sample), **details,
        })

    def _advance_jd_candidates(self, sign: int, sample: int, on_event=None) -> None:
        survivors = []
        for candidate in self._jd_candidates:
            previous = candidate["previous_sign"]
            scrambled = sign if previous is None else sign ^ previous
            candidate["previous_sign"] = sign
            history = candidate["history"]
            bit = scrambled ^ history[17] ^ history[22]
            candidate["history"] = [scrambled, *history[:22]]
            candidate["bits"].append(bit)
            if len(candidate["bits"]) == 72:
                parsed = parse_jd_bits(candidate["bits"])
                if parsed is not None:
                    self._jd_history = candidate["history"]
                    self._jd_previous_sign = candidate["previous_sign"]
                    self._post_jd_bits = 0
                    self.state = self.JD_FOUND
                    self._emit({"event": "jd", "at": sample + 1,
                                "frame_start": candidate["start"],
                                "scrambler_state": candidate.get("scrambler_state", "spec"),
                                "descriptor": parsed}, on_event)
                    self._jd_candidates.clear()
                    return
            else:
                survivors.append(candidate)
        self._jd_candidates = survivors

    def _reset_to_search(self) -> None:
        self.state = self.SEARCH_SD
        self._mark_window.clear()
        self._sd_prime_index = 0
        self._trn_count = 0
        self._previous_sign = None
        self._gpc_history = [0] * 23
        # 8.4.5 TRN1d reference (GPC-scrambled ones from a zero state), to tell a
        # standard TRN1d from a sign-complemented one (see _consume_training_symbol).
        self._trn_ref_history = [0] * 23
        self._trn_complemented = 0
        self._trn_observed = 0
        self._trn_resync = 0
        self._selfsync_search = False
        self._diff_history = [0] * 23
        self._jd_resync = 0
        self._jd_candidates.clear()
        self._jd_history = None
        self._jd_previous_sign = None
        self._post_jd_bits = 0
        self._caller_s_armed = False
        self._jd_symbols_to_finish = None
        self._jprime_zero_count = 0
