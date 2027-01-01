"""V.32 / V.32bis answering modem (ITU-T V.32bis 6.2), on the caller engine's machinery.

Procedure, with the timings the recommendation gives:

    V.8 (ANSam, CM -> JM -> CJ) in parallel with a plain V.25 ANS fallback, then silence
    AC       alternate A/C states (600 + 3000 Hz) until the caller's AA (1800 Hz) has been heard
    CA       reverse to C/A and start the counter MT; the caller's AA->CC phase reversal stops it
             and 64 symbols later we revert to AC; the caller then goes silent
    TRN1     after 16 silent symbols: S (256), S-bar (16), TRN (GPA), then R1 (what we offer)
    wait     the caller starts its S when it sees R1: we stop transmitting, wait for its TRN
             (S lasts NT + 256 symbols, so its TRN begins about MT + 272 symbols after its S begins)
    train    locate/train on its TRN (GPC), decision-directed decode of its R2
    TRN2     on R2: second S/S-bar/TRN, then R3 = the best rate that R2 and we share
    E        on the caller's E: send E, scrambled ones, then data (trellis at 7200+)

Same surface as ``V32Modem`` (feed_pcm / tx_samples / feed_bytes / connected / bit_rate), V.42 included.
"""

from __future__ import annotations

import cmath
import math
import os
from collections import deque

from v32_caller import GPC, RATE_BITS, RATE_WORD_BASE, V32CallerTx, is_e_word, A
from v32_stream import (BAUD, CARRIER, ECHO_TRAINING_MAX_S, IMPLEMENTED_RATES, LOCATE1_STEP_S, LONGEST_S,
                        R3_WORD_BUDGET, TONE_FLOOR_1, V32Modem)

ANS_LEGACY_SECONDS = 3.3
ANS_LEAD_SILENCE = 2.0                 # V.25: the answerer is silent for ~2 s before ANS
V8_GIVE_UP_SECONDS = 7.0
SILENCE_AFTER_ANS = 0.075
ANSWER_TIMEOUT_SECONDS = 90.0
# Past two measured round trips after our CA->AC reversal, the caller has missed it: this much on top before AC again.
AC2_MARGIN_S = 0.5
# The same for its S, R2 and E: how much longer than it can take we wait for them, before we begin again.
LOST_CALLER_MARGIN_S = 0.5


class V32Answerer(V32Modem):
    def __init__(self, fs: int = 8000, my_rates=(14400, 12000, 9600, 7200, 4800), amplitude: float | None = None,
                 trn_length: int = 2976, use_v8=None, **kw):
        super().__init__(fs=fs, my_rates=my_rates, amplitude=amplitude, use_v8=False, **kw)
        self.tx = V32CallerTx(my_rates=self.my_rates, sample_rate=fs, amplitude=float(os.environ["V32_AMP"]) if os.environ.get("V32_AMP") else amplitude,
                              rolloff=0.3, span=12, role="answerer", s_length=256, trn_length=trn_length)
        self._connect_tx()
        self._tx_train_symbols = 256 + 16 + trn_length
        self._rx_tap = GPC
        from v32_retrain import RequestTone
        self._request_tone = RequestTone("answer", fs)
        self.state = "ans"
        self._v8a = None
        if use_v8 is None:
            use_v8 = fs == 8000 and os.environ.get("V32_V8", "1") != "0"
        if use_v8:
            try:
                from v8 import V8_MOD_V32, V8Negotiator, available
                if available():
                    self._v8a = V8Negotiator(False, modulations=V8_MOD_V32)
            except Exception as exc:                  # noqa: BLE001
                self.events.append((0.0, f"V.8 unavailable: {exc}"))
        self._ans_samples = 0
        self._lead_left = int(float(os.environ.get("V32_ANS_DELAY", ANS_LEAD_SILENCE)) * fs)
        self._answered_at = 0
        self._gap_left = int(SILENCE_AFTER_ANS * fs)
        self._ca_rx_at = None
        self._mt = self._mt_least = 0.0               # symbols; the second as short as lost audio leaves open
        self._stop_trip = None                        # the round trip once more, see _begin_training1
        self._far_s_more = 0.0                        # seconds: how much longer its S was than the shortest it can be
        self._revert_in = None                        # samples until we revert CA -> AC
        self._aa_blocks = 0
        self._gone_blocks = 0
        self._reversed_again = False                  # our AC->CA went unanswered, see _unanswered
        self._s_seen_at = None
        self._alone, self._heard = [], deque(maxlen=100)        # _wait_caller
        self._e_expected = None
        self._started_at = 0
        self._wait_ends, self._waits_for = None, ""   # receive sample by which the caller's next signal must have come
        self._aa_again = 0                            # blocks of AA in a row while we wait for its E

    # -- transmit ---------------------------------------------------------------------
    def _tx_samples(self, count: int) -> list[int]:
        st = self.state
        if st == "ans":
            out = self._ans_audio(count)
        elif st == "gap":
            out = [0] * count
            self._gap_left -= count
            if self._gap_left <= 0:
                self.state = "ac"
                self.tx.start_ac()
                self._ev("sending AC")
        elif st in ("ac", "ca", "ac2", "tx1", "tx2", "data", "rx_wait", "train_c"):
            if st == "ca" and self._ca_rx_at is None:
                # on the receive clock: MT is measured against a receive-side reversal, and the transmit counter
                # can run ahead of it (a sender priming before the first packet arrives)
                self._ca_rx_at = self._t
            if self._revert_in is not None:
                self._revert_in -= count
                if self._revert_in <= 0:
                    self._revert_in = None
                    self.tx.reverse_ac()                     # CA -> AC, 64 symbols after the reversal
                    self.state = "ac2"
                    self._ac2_at = self._t
                    self._ev("reverted CA->AC; waiting for the caller to go quiet")
            out = self.tx.tx_samples(count)
        else:
            out = [0] * count
        return self._finish_tx(out, count)

    def _ans_audio(self, count: int) -> list[int]:
        if self._lead_left > 0:
            self._lead_left -= count
            return [0] * count
        if self._v8a is not None:
            return self._v8a.tx(count)
        out = []
        for i in range(count):
            n = self._ans_samples + i
            flip = int(n / (0.45 * self.fs)) % 2                  # V.25 ANS: phase reversal every 450 ms
            out.append(round(3000 * math.cos(2 * math.pi * 2100 * n / self.fs + math.pi * flip)))
        self._ans_samples += count
        return out

    # -- receive ------------------------------------------------------------------------
    def _rx_block(self, x) -> None:
        self._t += len(x)
        if self.state == "ans":
            self._ans_progress(x)
        elif self.state in ("ac", "ca", "ac2"):
            self._answer_tones(x)
        self._feed_baseband(x)
        if self._wait_ends is not None:
            self._watch_caller()
        self._step()

    def _wait_for(self, what: str, seconds: float) -> None:
        self._waits_for, self._wait_ends = what, self._t + int((seconds + LOST_CALLER_MARGIN_S) * self.fs)
        self._aa_again = 0

    def _watch_caller(self) -> None:
        """Its training, R2 or E lost with the audio leaves both ends waiting: the caller repeats R2 until it hears our
        second training, we R3 until we hear its E. Begin again with AC, which it answers with AA at any time; or when
        it has begun again itself, with AA (128T of it at least)."""
        self._aa_again = self._aa_again + 1 if self.state == "tx2" and self._clean_tone(0) else 0
        if self._aa_again * self.blk >= 128 / BAUD * self.fs + self.blk:
            self._begin_again("caller sends AA again")
        elif self._t > self._wait_ends:
            self._begin_again(f"caller's {self._waits_for} did not come")

    def _begin_again(self, why: str) -> None:
        from call_ladder import ladder_of
        if ladder_of(self).admit_retrain(why, t=self._t / self.fs) is None:
            return self._fail(why)
        self.tx.stop()
        self._restart_with_ac(why)

    def _ans_progress(self, x) -> None:
        if self._v8a is not None:
            self._v8a.rx(x)
            name = self._v8a.status_name
            if name != self._v8_status:
                self._v8_status = name
                self._ev(f"V.8: {name}")
            done = self._v8a.status in (2, 3, 4)
            if self._t / self.fs > V8_GIVE_UP_SECONDS + ANS_LEAD_SILENCE:
                done = True
            if done:
                if self._v8a.status == 2 and self._v8a.result:
                    from v8 import V8_MOD_V32
                    if not self._v8a.result["modulations"] & V8_MOD_V32:
                        return self._fail("caller's V.8 choice is not V.32")
                self._v8a.close()
                self._v8a = None
                self.state = "gap"
        elif self._lead_left <= 0 and self._ans_samples / self.fs > ANS_LEGACY_SECONDS:
            self.state = "gap"

    def _longest_far_s(self) -> float:
        """A caller's S also covers the round trip it measured. Until we have measured ours it can be any."""
        state = getattr(self, "call_measurements", None)
        rtt = state.rtt_upper() if state is not None else None
        return LONGEST_S / BAUD if rtt is None else rtt + 272 / BAUD

    def _tone_goes_on(self, gap: int, lost: int) -> bool:
        """A caller holds AA until it hears our reversal and then CC until the next: whatever was lost in between, it is
        the same tone."""
        return True

    def _answer_tones(self, x) -> None:
        a18 = sum(v * c for v, c in zip(x, self._c1800)) / len(x)
        # AA is recognised by being a pure 1800 Hz tone, not by arriving above a fixed level (V.32 bis 3.1)
        # with our own AC, which we are sending all the while, left out: its echo 6 dB below AA hid the caller
        heard = abs(a18) * 2 > TONE_FLOOR_1
        tone = 2 * abs(a18) ** 2 if heard else 0
        present = self._is_far_tone(x, tone, self._c600, self._c3000, turned=self.state == "ca")
        ph = cmath.phase(a18)
        if self.state == "ac":
            self._aa_blocks = self._aa_blocks + 1 if present else 0
            if self._aa_blocks >= 3 and (not self._retraining or self._txn >= math.ceil(128*self.fs/BAUD)):                   # 1800 Hz for well over 64 symbols
                self.tx.reverse_ac()
                self.state = "ca"
                self._ca_rx_at = None
                # The caller's level, from its AA, is the reference until its training replaces it: "the caller
                # has stopped" and "the caller is transmitting" are judged against it, not against a fixed level.
                self._aa_amp = abs(a18) * 2
                if self._ref_from_train:
                    self._ref_power = max(self._rx_power, 1.0)
                self._ph_hist, self._turn = [(self._t, ph, math.inf, self._lost_rx)], 0.0
                self._gone_blocks, self._reversed_again = 0, False
                self._ev("caller's AA heard: AC->CA")
            return
        if self.state == "ca":
            if present:
                at = self._reversed_at(ph, tone)
                if at is not None:
                    rev = at - self.blk // 2
                    start = self._ca_rx_at if self._ca_rx_at is not None else rev
                    self._mt = max(0.0, (rev - start) / self.fs * BAUD)
                    self._mt_least = max(0.0, (self._held_to - start) / self.fs * BAUD)
                    self._revert_in = int(64 * self.fs / BAUD)
                    self._ev(f"caller's AA->CC reversal: MT = {self._mt:.0f} symbols")
            elif self._maybe_s_blocks:      # S, or a tone: its phases count once that is known
                self._ph_hist.append((self._t, ph, tone, self._lost_rx))
            self._gone_blocks = 0 if present or self._maybe_s_blocks else self._gone_blocks + 1
            if self._revert_in is None and self._ca_rx_at is not None:
                self._unanswered()
            return
        if self.state == "ac2":
            aa_amp = getattr(self, "_aa_amp", None) or 2 * TONE_FLOOR_1
            self._gone_blocks = self._gone_blocks + 1 if abs(a18) * 2 < 0.1 * aa_amp else 0   # down 20 dB
            # The caller stops when it hears our CA->AC, a round trip from then at the earliest: a gap before that is
            # lost audio, and our training would run while the caller still waits for that reversal. But the round
            # trip may have been counted too long (across a gap only the least it can be counts here), so a silence
            # longer than any gap the path has shown is a stop.
            due = self._t - getattr(self, "_ac2_at", self._t) >= (self._mt_least - 64) / BAUD * self.fs
            if self._gone_blocks >= 2 and (due or self._gone_blocks * self.blk > self._ac_gone_samples(self.blk)):
                self._begin_training1()
            elif self._t - getattr(self, "_ac2_at", self._t) > (2 * self._mt / BAUD + AC2_MARGIN_S) * self.fs:
                self._restart_with_ac()

    def _unanswered(self) -> None:
        """In CA, waiting for the caller's AA->CC longer than any round trip: one of the two reversals was lost with the
        audio around it, and the caller waits as well (V.32 names no way out). Reverse once more. A caller in AA takes
        that for the first reversal and answers it, so MT is right. One in CC takes it for the second and stops:
        then we begin again with AC, or it would count all this time as its round trip."""
        waited = (self._t - self._ca_rx_at) / self.fs
        overdue = waited > self._longest_far_s() + AC2_MARGIN_S
        if (self._reversed_again or overdue) and self._gone_blocks * self.blk > self._ac_gone_samples(self.blk):
            self._restart_with_ac("caller stopped at our repeated reversal" if self._reversed_again
                                  else f"caller gone {waited:.1f} s after our AC->CA reversal")
        elif overdue and not self._gone_blocks:
            self.tx.reverse_ac()
            self._ca_rx_at, self._reversed_again = None, True
            self._ev(f"our AC->CA reversal not answered for {waited:.1f} s: reversing again")

    def _restart_with_ac(self, why: str | None = None) -> None:
        """V.32 Figure 5b: the caller did not go quiet after our CA->AC reversal (it missed it: a lost frame during a
        retrain, line-simulator sweep 2026-11-26, and we waited out the 45 s retrain limit). Start again: our silence
        ends its CC attempt (it goes back to AA), then AC as at the start."""
        self._ac_restarts = getattr(self, "_ac_restarts", 0) + 1
        if why is None:
            why = f"caller still sending CC {(self._t - self._ac2_at) / self.fs:.1f} s after our CA->AC reversal"
        self._ev(f"{why}: restarting with AC (V.32 Figure 5b), {self._ac_restarts}")
        self.state = "gap"
        self._rx_mode = "idle"          # a search for its TRN still running used up all restarts within three blocks
        # long enough that the caller counts our AC/CA as gone: longer than any gap the path has shown, as it judges
        self._gap_left = int(max(SILENCE_AFTER_ANS * self.fs, self._ac_gone_samples(self.blk) + 2 * self.blk))
        self._aa_blocks = self._gone_blocks = 0
        self._ca_rx_at = self._revert_in = None
        self._reversed_again = False
        self._mt = 0.0
        self._wait_ends = None
        self._rate, self._r2 = 0, None
        self.tx.rate_word = self.my_rate_word         # R1 offers everything again, not the rate of an R3 before it

    def _round_trip_samples(self):
        """MT (V.32 5.4.1), from our AC->CA to the caller's AA->CC reversal, in received samples, or None. The
        caller's version reads its own AA->CC exchange, which an answerer does not have, so without this the
        answerer's echo search stayed at its 312 ms near default and never found a far echo (a paired call over a
        450 ms echo path at -12 dB, 2026-12-14: our own R1 then hid the caller's S and training never ended)."""
        return int(self._mt * self.fs / BAUD) if self._mt > 0 else None

    def _shortest_trip(self) -> float:
        """The round trip in symbols, MT unless the second measurement says less."""
        return self._mt if self._stop_trip is None else min(self._mt, self._stop_trip)

    def _begin_training1(self) -> None:
        # The caller stops when it hears our CA->AC: a round trip again, without the 64T it waited before its reversal.
        # MT holds as well whatever audio was lost on the way of our first reversal, and with a MT 0.7 s too long we
        # listened for the caller's S when it was long there. Lost audio can also look like the caller's stop: this one
        # is then too short.
        stopped = self._t - self._gone_blocks * self.blk - getattr(self, "_ac2_at", self._t)
        self._stop_trip = max(0.0, stopped / self.fs * BAUD) + 64
        self._far_s_more = 0.0
        self.tx.s_length = 256
        self.tx.start_training_now(gap_symbols=16)
        self._tx_started = True
        self._tx_tm0 = self._txn
        self.state = "tx1"
        self._rx_mode = "wait_caller"
        self._alone, self._heard = [], deque(maxlen=100)
        self._echo_state = "idle"                     # look for our echo again: the first time audio may have been lost
        self._wait_for("S", self._tx_train_symbols / BAUD + self._mt / BAUD + ECHO_TRAINING_MAX_S)
        self._ev("caller quiet: sending S, S-bar, TRN, R1")

    # -- state machine --------------------------------------------------------------------
    def _step(self) -> None:
        if self.state == "failed":
            return
        if self._t / self.fs > ANSWER_TIMEOUT_SECONDS and not self.connected and self.state not in ("data", "down"):
            return self._fail("handshake timed out")
        if self.connected and not self._retraining:
            if self._rx_power < 0.01 * self._ref_power:
                self._quiet_blocks += 1
                if self._quiet_blocks > 150:
                    self.connected = False
                    self.state = "down"
                    self._ev("carrier lost")
            else:
                self._quiet_blocks = 0
        self._echo_step()
        mode = self._rx_mode
        if mode == "wait_caller":
            self._wait_caller()
        elif mode == "locate_c":
            self._locate_caller()
        elif mode == "train_c":
            self._train_known(self._rx_tap, 7000, next_mode="dd2")
        elif mode == "dd":
            self._dd()
        self._trim()

    def _wait_caller(self) -> None:
        """The caller keeps silent until it has seen our R1, then starts S: energy rising above what we hear without it.

        What that is, is measured. From one round trip after our training began to one after our R1 did, nothing but
        our own echo and the line's noise can arrive. "Quiet" was a fixed 4 % of the caller's level instead: an echo
        12 dB down on a path 800 ms long was above it until the canceller had found it, the S came meanwhile, and both
        ends waited for the other until the handshake timed out."""
        at, trip = (self._txn - self._tx_tm0) / self.fs, self._shortest_trip() / BAUD
        r1 = self._tx_train_symbols / BAUD
        self._heard.append((at, self._rx_power))
        if at < r1 + trip:
            if at >= trip:
                # its average takes 80 ms to recover from a gap
                self._alone.append((self._rx_power, self.ubase + len(self.u) - self._silent_at < .08 * 2 * BAUD))
            return
        # The canceller may have taken the echo off since: the last half second says so, less the time a level takes
        # to rise. MT may have been read too long, and S be in either already: so the lower of the two middles, and
        # how much the level varies from the part below the middle.
        recent = sorted(p for _, p in list(self._heard)[-28:-3])
        if not recent:
            return
        # Lost audio is no level of ours: our echo that came back after it was the caller's S. Unless all of it is
        # silent: then the line is.
        alone = sorted(p for p, gap in self._alone if not gap)
        alone = alone if len(alone) >= 4 else sorted(p for p, _ in self._alone) or recent
        middle = alone[len(alone) // 2]
        varies = (middle - alone[len(alone) // 4]) / max(middle, 1e-9)
        middle = min(middle, recent[len(recent) // 2])
        limit = middle + max(0.1 * self._ref_power, 6 * varies * middle)       # a tenth of the caller's own level
        if self._rx_power > limit:
            began = at
            for t, p in reversed(self._heard):
                if p <= limit:
                    break
                began = t
            self._s_seen_at = self._t / self.fs - (at - began) - 0.03
            self.tx.stop()                              # cease transmitting on detecting S
            self._wait_ends = None                      # its training is found and learned from, or we begin again
            self.state = "rx_wait"
            self._rx_mode = "locate_c"
            self._ev("caller's S detected: we stop and wait for its TRN")

    def _locate_caller(self) -> None:
        # Its S lasts as long as the round trip it measured, and 256T: somewhere from our shortest to our longest one.
        shortest = self._shortest_trip()
        predicted = self._s_seen_at + (shortest + 256 + 16 + 40) / BAUD
        loc = self._locate(predicted + self._far_s_more, 0.5, self._rx_tap)
        if loc == "wait":
            return
        if (loc is None or loc[0] < 0.5) and self._far_s_more < (self._mt - shortest) / BAUD:
            self._far_s_more += LOCATE1_STEP_S
            return
        if loc is None or loc[0] < 0.5:
            # A burst can take the caller's training (9 % loss in 200 ms bursts, seed 3, 2026-11-28: the caller's
            # TRN after its own restart was lost and we cleared down). Start again with AC (V.32 Figure 5b), admitted
            # through the call ladder like any retrain; an exhausted budget ends the call.
            return self._begin_again("caller's TRN not found")
        score, self._s0, self._ph, f_hz = loc
        self._k = self._s0
        self._trained = 0
        self._centroid0 = None
        self._reset_training_error()
        self._retune(f_hz)
        self._ev(f"caller's TRN located (corr {score:.2f})")
        self._rx_mode = "train_c"
        self.state = "train_c"

    def _train_known(self, *args, **kw) -> None:
        super()._train_known(*args, **kw)
        if self._rx_mode == "dd":
            self._wait_for("R2", R3_WORD_BUDGET)

    # -- rate signals ------------------------------------------------------------------------
    def _scan_words(self) -> None:
        if self._phase == "r2":
            w = self._repeated_rate_word()
            if w is None:
                return
            self._r2 = w
            self._far_rates |= w
            agreed = w & self.my_rate_word
            rate = next((r for r in IMPLEMENTED_RATES if agreed & RATE_BITS[r]), 0)
            self._ev(f"R2 = 0x{w:04X}")
            if not rate:
                return self._fail("no common rate")
            allowed = self._rates_training_allows(r for r in IMPLEMENTED_RATES if agreed & RATE_BITS[r])
            self._we_limit = rate not in allowed or not any(
                self.my_rate_word & RATE_BITS[r] for r in IMPLEMENTED_RATES if r > rate)
            if rate not in allowed:
                # our training on the caller's TRN rules this rate out (see V32Modem._rates_training_allows)
                self._ev(f"training error {self._trained_floor:.3f} cannot hold sync at {rate} bps: R3 offers {max(allowed)}")
                rate = max(allowed)
            self._rate = rate
            self._e_expected = 0xF000 | RATE_WORD_BASE | RATE_BITS[rate]
            self.tx.rate_word = RATE_WORD_BASE | RATE_BITS[rate]              # R3: the chosen rate only
            self.tx.s_length = 256
            self.tx.start_training_now(gap_symbols=0)                         # second S, S-bar, TRN, then R3
            self.state = "tx2"
            self._phase = "e"
            self._wait_for("E", self._tx_train_symbols / BAUD + self._mt / BAUD + R3_WORD_BUDGET)
            self._ev(f"sending second training and R3 for {rate} bps")
            return
        # The caller finishes its current R2 word and then sends its single E (V.32bis 5.4), so a real E follows a
        # whole R2 word; the caller checks the same of our E after R3. Without it the structural match passes a
        # random word about once in 2^9, read every 2 bits: in a retrain our receive was garbled during our own
        # second training and took a false E 0.9-1.1 s into it, before the caller could have heard R3. We went to
        # data, R3 stopped, and the caller cleared down with "R3 did not decode" (live circuit, linesim 1a,
        # 2026-12-02: 9 of 20 calls, every one with E at 0.88-1.12 s against 1.66-2.0 s for a real one).
        if (self._phase == "e" and is_e_word(self._word_at_end(), self._rate) and self._nbits % 2 == 0
                and self._word_at_end(16) == self._r2 and self._reads_rate_words()):
            self.tx.request_e(self._rate)
            self.bit_rate = self._rate
            self.connected = True
            self._wait_ends = None
            self._ev(f"E received: connected at {self._rate} bps")
            if self._rate == 7200 or self._rate in self._trellis_rates():
                from v32_rx import ViterbiStream
                self._trellis = ViterbiStream(self._rate)
                self._dd_points = self._points_for(self._rate)
            self._deframe = type(self._deframe)()
            self.state = "data"
            self._phase = "data"

    @staticmethod
    def _trellis_rates():
        from v32_caller import TCM_BITS
        return TCM_BITS

    @staticmethod
    def _points_for(rate):
        from v32_caller import V32_TCM, ZTAB4
        return ZTAB4 if rate == 7200 else list(V32_TCM[rate].values())
