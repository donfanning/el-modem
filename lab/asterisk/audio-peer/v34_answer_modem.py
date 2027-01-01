"""Answer-side V.34 engine for the lab DCE: V.8 followed by V34Answerer."""

from __future__ import annotations

import dsp_native
import v34_tx
import math
import os

import numpy as np

from v34_ans import V34Answerer
from v34_call import packets_of
from v42_layer import PlainBits, V42Layer, _Framer
from v34_retrain_budget import RetrainBudget, observe as observe_retrain_budget
from call_ladder import ladder_of
from v34_rate_live import hears_only_data, limit_transmit_offer, nothing_but_data, offers_more_than, transmit_offer_after

FS = 8000
SETUP_TIMEOUT = 90.0


class V34AnswerModem(V42Layer):
    v42_physical_establishment_recovery = True
    _tx_offer_limit = None                                  # units of 2400 bit/s: v34_rate_live.transmit_offer_after
    is_v32 = False
    is_v34 = True

    def measured_round_trip(self):
        """(seconds, source, resolution) from Phase 2 (11.2.1.2.4), or None: CallMeasurements' engine hook."""
        rtd = getattr(getattr(self, "answerer", None), "rtd_samples", None) or 0
        return (rtd / 8000, "v34 phase 2 rtde", 0.0025) if rtd else None

    @property
    def v42_top_rate(self):
        """As V34Modem's: training may have capped the rate in use, an exchange can raise it up to this."""
        return self._answerer_args["data_rate"]

    capture_detect_bits = False

    def __init__(self, fs: int = FS, data_rate: int | None = None, min_data_rate: int = 2400,
                 debug: bool = False, rms: float = v34_tx.NOMINAL_TX_RMS, with_v8: bool = True,
                 v8_protocols: int = 0):
        if fs != FS:
            raise ValueError("the V.34 engine runs at 8 kHz")
        from v8 import V8_MOD_V34, V8Negotiator

        rate = int(data_rate if data_rate is not None else os.environ.get("V34_RATE", 9600))
        syms = os.environ.get("V34_SYMS")
        self.fs = fs
        self.debug = debug
        self.events: list[tuple[float, str]] = []
        self._ev_seen = 0
        self._answerer_args = dict(rms=rms, data_rate=rate, min_data_rate=min_data_rate,
            symbol_rates=[int(x) for x in syms.split(",")] if syms else None)
        self._retrains = 0
        self._retrain_counts = dict(local_started=0, peer_started=0, automatic_started=0,
                                    completed=0, failed=0)
        self._retrain_budget = RetrainBudget(self.RETRAIN_MAX)
        ladder_of(self)                                  # step 4: every rung's limit and one history
        self._retraining = False
        self._retrain_t0 = 0
        self._rates_apart = None                            # as in V34Modem
        self._tone_b_run = 0
        self.answerer = self._new_answerer()
        self._v8 = V8Negotiator(False, modulations=V8_MOD_V34, protocols=v8_protocols)
        self._v8_mod_v34 = V8_MOD_V34
        self._phase = "v8"
        if not with_v8:                                     # V.8 already done by the caller of this engine (autochain.py)
            self._v8, self._phase = None, "p2"
        self.state = "listen"
        self.bit_rate = 0
        self.rx_bit_rate = 0
        self._t = 0
        self._rtp_media_timing = os.environ.get("V34_RTP_MEDIA_TIMING", "0") == "1"
        self._rx_media_deadline: float | None = None
        self._tx_media_deadline: float | None = None
        self._rx_power = 0.0
        self._plain_bits = PlainBits()
        self._deframe = _Framer()
        self._rx_plain = bytearray()
        self._v42_setup()

    RETRAIN_MAX = 2
    RETRAIN_TIMEOUT = 45.0

    def _new_answerer(self):
        self._rate_epoch_seen = 0
        previous = getattr(self, "answerer", None)
        answerer = V34Answerer(**self._answerer_args)
        # The media path's measured packet gap, for the carrier watch's loss hold (v34_carrier).
        answerer._path_max_gap = self._path_max_gap_samples
        # A retrain replaces the DSP core; what this call's phase 3 actually measured stays known to the next J choice.
        measured = getattr(previous, "_p3_mse_measured", None)
        if measured is not None:
            answerer._p3_mse_measured = measured
        answerer._trn_measured.update(getattr(previous, "_trn_measured", {}))      # and what its TRNs measured
        answerer._b1_shortfall = getattr(previous, "_b1_shortfall", 1.0)           # and its rate exchanges taught
        answerer._retrain_left = lambda: self._ladder.retrain_left
        # Lab-only control for reproducing asymmetric MP negotiation through
        # the real DCE/RTP path. AT+MS has one overall ceiling; this test hook
        # lowers only the answerer's answer-to-call transmit offer while
        # retaining its call-to-answer receive capability. It is intentionally
        # opt-in and does not change user profiles or normal operation.
        test_tx_rate = os.environ.get("V34_TEST_ANSWER_TX_RATE")
        if test_tx_rate is not None:
            rate = int(test_tx_rate)
            if rate % 2400 or not 2400 <= rate <= self._answerer_args["data_rate"]:
                raise ValueError("V34_TEST_ANSWER_TX_RATE must be a supported rate no higher than the answerer ceiling")
            answerer._local_mp["max_a2c"] = rate // 2400
        rates=getattr(self,'_rate_fallback_rates',None)
        if rates is not None:
            from v34_negotiation import directional_offer, symbol_rates_for
            answerer._retrain_local_mp = directional_offer(answerer._local_mp,'answer',rates)
            answerer._rate_local_mp = answerer._retrain_local_mp
            answerer.symbol_rates = symbol_rates_for(answerer._retrain_local_mp['mask'], answerer.symbol_rates)
        if self._tx_offer_limit is not None:
            limit_transmit_offer(answerer, 'answer', self._tx_offer_limit)
        if previous is not None:
            self._rx_plain += self._plain_after_training(self._plain_bits, self._deframe)
        answerer.bit_source = self._bit_source
        answerer._batch_bit_source = (answerer.bit_source, self.v42_tx_bits)
        answerer.bit_sink = self._bit_sink
        answerer._frames_sink = (answerer.bit_sink, self._frames_sink)
        from v34_receive_dsp import configured
        self.receive_dsp = configured(answerer)
        self._ev_seen = 0
        from v34_evidence import attach
        attach(self, answerer, "answer")
        return answerer

    def begin_v90_v34_fallback(self, info1d: dict, symbol_rate_index: int, round_trip_samples: int | None = None,
                               peer_info0: dict | None = None) -> None:
        """Start the V.34 answer Phase 3 selected by a V.90 INFO1a. ``round_trip_samples`` is the round trip V.90
        Phase 2 measured: this core runs no Phase 2 of its own, and its timers (11.4.1.2.2 bounds our phase-4 TRN to
        2000 ms plus the round trip) need it -- without it the bound was a bare 2 s, and Astound's phase-4 TRN, a
        734 ms round trip away over our SIP trunk (2026-11-24), never arrived inside it."""
        self.answerer.begin_v90_v34_fallback(info1d, symbol_rate_index)
        if round_trip_samples:
            self.answerer.rtd_samples = int(round_trip_samples)
        # V.90 Phase 2 already exchanged the peer's capabilities (INFO0d/INFO1d), so this V.34 core never sees an
        # INFO0c. Retrains only need to know capabilities were retained (they restart at tone A, 11.5.2), so mark
        # them as such; without it every retrain of a V.90 call that fell back to V.34 ended the call
        # ("retrain has no retained INFO0c capabilities", Astound over our SIP trunk 2026-11-24).
        # What V.90's INFO0d says about 1664-point constellations holds for them too.
        self.answerer.info0c = {"retained_from": "v90-phase2", "ack": 1,
                                **{k: v for k, v in (peer_info0 or {}).items() if k == "pts1664"}}
        self._phase = "p2"
        self.state = "listen"

    @staticmethod
    def _is_tone_b(x):
        # Tone B is 1200 Hz. Reject weak input and broadband/data energy.
        n = len(x)
        if n < 80 or float(np.mean(x*x)) < 100.0**2:
            return False
        line = abs(np.dot(x, np.exp(-2j*np.pi*1200*np.arange(n)/FS)))**2*2/n
        return line >= .9*float(np.dot(x, x))

    # The caller may initiate a retrain (11.5.1.1) during training too: its phase 4 stall retrain and its retry on 4
    # points after an undecodable 16-point MP both start in phase 4, before any connect or inside a retrain. There
    # the caller sends only QAM (S, S-bar, PP, TRN, J, MP), so 80 ms of 1200 Hz is its tone B. Without this an
    # El-Modem answerer never answered them and the call ran out its 45 s retrain timer (linesim V.56bis 8a).
    TRAINING_STAGES = ("p3_tx", "p4")
    # After our E and B1 the core is in "data" but the line only connects when the caller's B1 arrives. A caller that
    # stalls in phase 4 there (its MP' or E lost) sends tone B to an answerer that had stopped listening, and the call
    # ran out its 45 s retrain timer (a forced-stall probe, 2026-11-27). Inside a retrain it is the same window
    # and the same request; the retrain budget bounds a caller that keeps asking.
    AWAITING_CALLER_STAGES = ("data",)

    def _caller_may_retrain(self) -> bool:
        if self.connected and not self._retraining:
            return True
        stage = getattr(self.answerer, "stage", None)
        return stage in self.TRAINING_STAGES or stage in getattr(self, "AWAITING_CALLER_STAGES", ())

    def _watch_for_caller_retrain(self, x):
        if ((os.environ.get('V34_CALLER_RETRAIN') != '1'
                and not getattr(self.answerer, '_connected_rate_enabled', False))
                or not self._caller_may_retrain()):
            return
        for packet in packets_of(x):
            self._tone_b_run = self._tone_b_run+len(packet) if self._is_tone_b(packet) else 0
        if self._tone_b_run < .080*FS:
            return
        # Keep the original ceiling and exchanged INFO0 capabilities. Replace
        # only the DSP core: LAPM queues, sequence numbers and DCD remain alive.
        info0c = dict(self.answerer.info0c) if self.answerer.info0c is not None else None
        if info0c is None:
            self._fail('caller retrain has no retained INFO0c capabilities')
            return
        if self._ladder.admit_retrain('caller initiated a retrain', t=self._t / self.fs,
                                      peer_after_stable=self._peer_retrain_after_stable_data()) is None:
            self._fail(f'caller retrained again (after {self._retrains} retrains)')
            return
        self._retrains += 1
        self._retrain_counts['peer_started'] += 1
        self._retraining, self._retrain_t0 = True, self._t
        limit = transmit_offer_after(self.answerer, 'answer')
        if limit is not None:
            self._tx_offer_limit = limit
        self._tone_b_run = 0
        self._ev(f'caller initiated a retrain: answering it, retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains})'
                 + (' (the V.42 link stays up)' if self.connected else ' (before the first connect)'))
        self.answerer = self._new_answerer()
        self.answerer.respond_to_retrain(info0c)

    def _peer_retrain_after_stable_data(self) -> bool:
        """See V34Modem._peer_retrain_after_stable_data: answer a caller retrain once the last one completed and data
        mode has held for the budget's stable period; a caller looping without stabilising still exhausts it."""
        done = getattr(self, "_retrain_done_t", None)
        return (not self._retraining and done is not None
                and (self._t - done) / self.fs >= self._retrain_budget.stable_seconds)

    def _b1_retrain(self, why: str) -> bool:
        """Our receiver could not qualify the caller's B1 (V.34 11.5.1.1): retrain, offering one step (2400 bit/s) less
        in our receive direction, instead of ending the call. False when the budget or the capabilities say no."""
        from v34_evidence import emit
        emit(getattr(self, "answerer", self), "recovery-decision", initiator="local", condition=why, action="_b1_retrain")
        info0c = getattr(self.answerer, "info0c", None)
        apart = getattr(self.answerer, "rates_apart", None)
        if info0c is None or apart is not None and apart == self._rates_apart:
            return False
        self._rates_apart = apart
        tx = getattr(self.answerer, "data_rate", None)
        rx = getattr(self.answerer, "rx_rate", None)
        q = getattr(self.answerer, "rx_qualification", None) or {}
        import v34_rate_select
        new = v34_rate_select.rate_after_b1(q.get("held_out_nmse"), getattr(self.answerer, "call_baud", None), rx or 0,
                                            **v34_rate_select.trn_args(self.answerer, "answer"))
        if tx and new:
            try:
                from v34_negotiation import directional_offer
                directional_offer(self.answerer._local_mp, "answer", (tx, new))
                self._rate_fallback_rates = (tx, new)
            except (ValueError, KeyError, AttributeError):
                new = None
        # A retrain that lowers the rate always makes progress, so a few run beyond the shared budget.
        if self._ladder.admit_retrain(why, t=self._t / self.fs, lowers_rate=bool(tx and new),
                                      max_stepdowns=v34_rate_select.B1_STEPDOWNS) is None:
            return False
        self._retrains += 1
        self._retrain_counts['automatic_started'] += 1
        self._retraining, self._retrain_t0 = True, self._t
        self._tone_b_run = 0
        self._ev(f"{why}: retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains})"
                 + (f", offering {new} bit/s receive (was {rx}; B1 NMSE {q.get('held_out_nmse')})" if tx and new else ""))
        self.answerer = self._new_answerer()
        self.answerer.begin_retrain(info0c)
        return True

    def _path_max_gap_samples(self):
        """Longest packet-arrival gap the DCE has measured on this call's media path, in samples (None unmeasured)."""
        m = getattr(self, 'call_measurements', None)
        gap = getattr(m, 'max_gap', None) if m is not None else None
        return None if not gap else gap * self.fs

    def request_retrain(self, reason='host requested full retrain'):
        """Bounded 11.5.2.1 initiation retaining LAPM and queued bytes."""
        if not self.connected or self._retraining:
            raise RuntimeError('not in connected data mode')
        info0c = self.answerer.info0c
        if info0c is None:
            self._fail('retrain has no retained INFO0c capabilities')
            return
        if self._ladder.admit_retrain(reason, t=self._t / self.fs) is None:
            self._fail(f'{reason} (after {self._retrains} retrains)')
            return
        self._retrains += 1
        self._retrain_counts['local_started'] += 1
        self._retraining, self._retrain_t0 = True, self._t
        self._tone_b_run = 0
        self._ev(f'{reason}: retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains}) (the V.42 link stays up)')
        self.answerer = self._new_answerer()
        self.answerer.begin_retrain(info0c)

    @property
    def _ladder(self):
        return ladder_of(self)

    @property
    def connected(self) -> bool:
        return self.state == "data"

    @property
    def failed_reason(self) -> str:
        return getattr(self, "_failed_reason", "")

    @property
    def retrain_stats(self) -> dict:
        return dict(active=self._retraining, attempts=self._retrains,
                    **self._retrain_counts, limit=self._retrain_budget.limit,
                    budget=self._retrain_budget.report())

    def is_settled(self) -> bool:
        return self.connected

    def feed_bits(self, bits) -> None:
        pass

    @property
    def rx_signal_power_dbm0(self) -> float:
        return 10 * math.log10(self._rx_power / 8.0e6 + 1e-12) - 3.0 if self._rx_power > 0 else -99.0

    def feed_bytes(self, data: bytes) -> None:
        self.v42_feed_bytes(data)

    @property
    def v42_peer_left_renegotiation(self) -> bool:
        """V.42 may ask for a connected rate exchange (11.6) only where this call runs them (V34_CONNECTED_RATE)."""
        return bool(getattr(getattr(self, 'answerer', None), '_connected_rate_enabled', False))

    def v42_rate_exchange_active(self) -> bool:
        rate = getattr(getattr(self, 'answerer', None), '_connected_rate', None)
        return getattr(rate, 'exchange', None) is not None

    def request_rate_change(self, cap=None, *, resync=False, rates=None):
        from v34_rate_live import request
        request(self.answerer, 'answer', cap, resync=resync, rates=rates)

    def pending_bits(self) -> int:
        return len(self._plain_bits) + self.v42_pending_bits()

    def _plain_tx_bit(self) -> int:
        return self._plain_bits.popleft() if self._plain_bits else 1

    def _plain_feed_bytes(self, data: bytes) -> None:
        self._plain_bits.put(data)

    def _plain_feed_marks(self, n: int) -> None:
        self._plain_bits.extend([1] * n)

    def _plain_rx_bits(self, bits) -> bytes:
        return self._deframe.push(list(bits))

    def _bit_source(self) -> int:
        return self.v42_tx_bit()

    def _bit_sink(self, bits) -> None:
        self._rx_plain += self.v42_rx_bits(bits)

    def _frames_sink(self, bits, ends) -> None:
        self._rx_plain += self.v42_rx_groups(bits, ends)

    @property
    def training_restarts(self) -> int:
        """Training restarts so far: this wrapper's retrains plus the current core's INFO1 retries (each a §11.5
        retrain answered during startup). The DCE restarts its connect deadline when this rises, as it does for V.32
        and V.90. Without it, a V.34 call that retrained twice was cut off by the 45 s deadline 2.4 s after reaching
        data mode (Particles BBS, 2026-12-08). The core is replaced on each wrapper retrain, so the sum can fall back;
        the DCE only acts on increases."""
        core = getattr(self, "answerer", None)
        return int(getattr(self, "_retrains", 0) or 0) + int(getattr(core, "_info1_retries", 0) or 0)

    def set_v34_event_sink(self, sink):
        """Install a per-call structured evidence callback, or None to disable."""
        from v34_evidence import set_sink
        set_sink(self, sink)

    def _ev(self, text: str) -> None:
        self.events.append((round(self._t / self.fs, 3), text))
        from v34_evidence import semantic
        semantic(getattr(self, "answerer", self), text)

    def _sync_events(self) -> None:
        while self._ev_seen < len(self.answerer.events):
            t, text = self.answerer.events[self._ev_seen]
            self.events.append((round(t / self.fs, 3), text))
            self._ev_seen += 1

    def tx_samples(self, count: int) -> list[int]:
        self._t += count
        if self._phase == "v8":
            self._tx_media_deadline = None
            return self._v8.tx(count)
        if self._phase != "p2":
            return [0] * count
        if self._tx_media_deadline is not None:
            self.answerer.set_tx_media_deadline(self._tx_media_deadline)
            self._tx_media_deadline = None
        return np.minimum(np.maximum(np.rint(self.answerer.tx(count)), -32768), 32767).astype(int).tolist()

    def tx_coded(self, count: int, alaw: bool) -> bytes | None:
        """``tx_samples`` as G.711 codewords, made in one step. None, and nothing done, where that cannot be."""
        native = dsp_native.module("G711_NATIVE", "g711_encode_signal")
        if native is None or self._phase != "p2":
            return None
        self._t += count
        if self._tx_media_deadline is not None:
            self.answerer.set_tx_media_deadline(self._tx_media_deadline)
            self._tx_media_deadline = None
        return native.g711_encode_signal(np.ascontiguousarray(self.answerer.tx(count), dtype=float), alaw)

    def sends_in_pairs(self) -> bool:
        """Whether two packets may be made in one step: data of an established link, and no change of rate under way."""
        return self._v42_steady is not None and self.state == "data" and not self._retraining and nothing_but_data(self.answerer)

    def hears_in_pairs(self) -> bool:
        """The same for two that were received."""
        return (self._v42_steady is not None and self.state == "data" and not self._retraining and not self._tone_b_run
                and hears_only_data(self.answerer))

    def set_tx_media_deadline(self, deadline: float) -> None:
        """Set the scheduled media time of the next transmit block."""
        self._tx_media_deadline = float(deadline) if self._rtp_media_timing else None

    def set_rx_media_deadline(self, deadline: float) -> None:
        """Set the first-sample media time of the next received block."""
        self._rx_media_deadline = float(deadline) if self._rtp_media_timing else None

    def note_concealed_rx(self, n: int) -> None:
        """Mark the next PCM chunk as transport concealment, like the caller."""
        self._conceal_pending = int(n)

    def note_concealed(self, n: int) -> None:
        # Preserve existing direct callers of the older answerer-only name.
        self.note_concealed_rx(n)

    def prime_info0c_preroll(self, pcm: bytes, *, rx_at: int) -> bool:
        """Hand the chain's pre-Phase-2 receive history to the answerer core (see V34Answerer.prime_info0c_history)."""
        if self._phase != "p2" or not pcm:
            return False
        return self.answerer.prime_info0c_history(np.frombuffer(pcm, dtype="<i2"), rx_at=rx_at)

    def feed_pcm(self, pcm: bytes) -> bytes:
        x = np.frombuffer(pcm, dtype="<i2")
        concealed = getattr(self, "_conceal_pending", 0)
        self._conceal_pending = 0
        if len(x) == 0:
            return b""
        heard = x.astype(float)
        if self._caller_may_retrain():
            self._watch_for_caller_retrain(heard)
        if self._phase == "failed":return b""
        if self.receive_dsp is not None:
            x, raw = self.receive_dsp.process(x), x
            heard = heard if x is raw else x.astype(float)
        self._rx_power = float(heard.dot(heard)) / len(heard)
        if self._phase == "v8":
            self._v8.rx(x.tolist())
            if self._v8.status == 2:
                self._ev("V.8 complete: " + str(self._v8.result))
                if not (int((self._v8.result or {}).get("modulations", 0)) & self._v8_mod_v34):
                    self._fail("V.8: no common modulation (caller CM does not offer V.34)")
                    self._rx_media_deadline = None
                    return b""
                self._phase = "p2"
                self.answerer.rx_t = 0
                self.answerer.t = 0
                self._rx_media_deadline = None
            elif self._v8.status in (3, 4) or self._t / self.fs > SETUP_TIMEOUT:
                self._fail("V.8 failed")
            self._rx_media_deadline = None
            return b""
        if self._phase == "p2":
            if concealed and concealed == len(x):
                self.answerer.note_concealed(self.answerer.rx_t,len(x))
            if self._rx_media_deadline is not None:
                self.answerer.set_rx_media_deadline(self._rx_media_deadline)
                self._rx_media_deadline = None
            self.answerer.rx(heard)
            self._sync_events()
            epoch = getattr(self.answerer, '_rate_epoch', 0)
            if epoch != getattr(self, '_rate_epoch_seen', 0):
                self._rate_epoch_seen = epoch
                if self._tx_offer_limit is not None and offers_more_than(self.answerer, 'answer', self._tx_offer_limit):
                    self._tx_offer_limit = None
                self.bit_rate, self.rx_bit_rate = self.answerer.data_rate, self.answerer.rx_rate
                self.set_v42_rate(self.bit_rate)
                self.v42_restart_establishment()
                self._ev(f'connected rate changed: tx={self.bit_rate} rx={self.rx_bit_rate}')
            reason = getattr(self.answerer, '_rate_retrain_reason', None)
            if reason and getattr(self.answerer, '_rate_cleardown', False):
                self._fail('far end cleared down the connection (V.34 11.7): ' + reason, kind='cleardown')
                return b''
            if reason and not self._retraining:
                self.request_retrain('connected rate failed: ' + reason)
                return b''
            if self.state == "data" and not self._retraining:
                if self._v42_left_recovery is not None and self.v42_recover_peer_left():
                    return b''
                if self._v42_establishment_request is not None and self.v42_recover_establishment():
                    return b''
                lost = self.v42_receive_lost()
                if not lost and self._retrain_budget.used < self._retrain_budget.limit:     # no reason to end the call
                    lost = self.v42_unheard()
                if lost:
                    self.request_retrain(lost)
                    return b""
            if self.state == "data" and not self._retraining and getattr(self.answerer, "lost_too_long", False):
                # The peer's signal is gone (v34_carrier): a budgeted retrain, else the call ends (request_retrain).
                self.request_retrain('peer carrier lost')
                return b""
            if getattr(self.answerer, "failed_reason", None):
                if getattr(self.answerer, "b1_failed", False) and self._b1_retrain(self.answerer.failed_reason):
                    return b""
                self._fail(self.answerer.failed_reason, kind=getattr(self.answerer, "failure_kind", None))
                return b""
            if self._retraining:
                if self.answerer.stage == "data" and self.answerer._rx_state is not None:
                    self._retraining = False
                    self._rates_apart = None
                    self._retrain_counts['completed'] += 1
                    self._retrain_done_t = self._t
                    self.bit_rate = self.answerer.data_rate
                    self.rx_bit_rate = self.answerer.rx_rate
                    self.set_v42_rate(self.bit_rate)
                    self.v42_restart_establishment(trained=True)
                    self._ev(f"retrain complete: data mode again at {self.bit_rate} bit/s")
                elif (self._t-self._retrain_t0)/self.fs > self.RETRAIN_TIMEOUT:
                    self._fail(f"retrain did not reach data mode within {self.RETRAIN_TIMEOUT:g} s")
                    return b""
            if self.answerer.stage == "data" and self.answerer._rx_state is not None and self.state != "data":
                self.state = "data"
                self.bit_rate = self.answerer.data_rate
                self.rx_bit_rate = self.answerer.rx_rate
                self._ev(f"connected at {self.bit_rate} bit/s")
            elif self.state != "data" and self._t / self.fs > SETUP_TIMEOUT:
                self._fail("start-up timed out")
        out = bytes(self._rx_plain) + self.v42_read()
        self._rx_plain.clear()
        observe_retrain_budget(self, self.answerer, len(x), out, concealed=bool(concealed))
        return out

    def _fail(self, why: str, kind: str | None = None) -> None:
        self.failure_kind = kind
        if self._v42_establishment_request is not None:
            self.v42_mode = 'lost'
        self._ladder.clear_down(why, t=self._t / self.fs)
        if self._retraining:
            self._retrain_counts['failed'] += 1
            self._retraining = False
        self.state = "failed"
        self._phase = "failed"
        self._failed_reason = why
        self._ev("FAILED: " + why)
