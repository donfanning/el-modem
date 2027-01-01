"""V.34 call-side modem engine for the lab DCE: SpanDSP V.8 (offering V.34) followed by v34_call.V34Caller, behind the
same surface the DCE uses for the other engines (feed_pcm / tx_samples / feed_bytes / connected / bit_rate ...),
with V.42 / MNP available through the V42Layer mixin.

Environment: V34_RATE (data rate to offer, default 9600), V34_SYMS (comma list of symbol rates to offer, default all).
"""

from __future__ import annotations

import dsp_native
import v34_tx
import math
import os

import numpy as np

from v34_call import V34Caller
from v42_layer import PlainBits, V42Layer, _Framer
from v34_retrain_budget import RetrainBudget, observe as observe_retrain_budget
from call_ladder import ladder_of
from v34_rate_live import hears_only_data, limit_transmit_offer, nothing_but_data, offers_more_than, transmit_offer_after

FS = 8000
from v34_cycles import TrainingCycles
SETUP_TIMEOUT = 90.0                                        # seconds from the start to data mode


class V34Modem(V42Layer):
    v42_physical_establishment_recovery = True
    _tx_offer_limit = None                                  # units of 2400 bit/s: v34_rate_live.transmit_offer_after
    is_v32 = False
    is_v34 = True
    capture_detect_bits = False

    def __init__(self, fs: int = FS, data_rate: int | None = None, min_data_rate: int = 2400,
                 debug: bool = False, rms: float = v34_tx.NOMINAL_TX_RMS, with_v8: bool = True,
                 v8_protocols: int = 0):
        if fs != FS:
            raise ValueError("the V.34 engine runs at 8 kHz")
        from v8 import V8_MOD_V34, V8Negotiator

        # AT+MS/automode supplies a per-call ceiling. Environment is only the
        # standalone default, not permission to override the terminal profile.
        rate = int(data_rate if data_rate is not None else os.environ.get("V34_RATE", 9600))
        syms = os.environ.get("V34_SYMS")
        self.fs = fs
        self.debug = debug
        self._rtp_media_timing = os.environ.get("V34_RTP_MEDIA_TIMING", "0") == "1"
        self.events: list[tuple[float, str]] = []
        self._ev_seen = 0
        self._caller_args = dict(rms=rms, data_rate=rate, min_data_rate=min_data_rate,
                                 symbol_rates=[int(x) for x in syms.split(",")] if syms else None)
        self._retrains = 0
        self._retrain_counts = dict(local_started=0, peer_started=0, automatic_started=0,
                                    completed=0, failed=0)
        self._retrain_budget = RetrainBudget(self.RETRAIN_MAX)
        ladder_of(self)                                  # step 4: every rung's limit and one history
        self._retraining = False
        self._retrain_t0 = 0
        self._rates_apart = None                            # the two ends' MPs when they last left no common rate
        self.caller = self._new_caller()
        self._cycles = TrainingCycles()                     # what each training cycle sent and where it stopped
        self._v8 = V8Negotiator(True, modulations=V8_MOD_V34, protocols=v8_protocols)
        self._v8_mod_v34 = V8_MOD_V34
        self._phase = "v8"                                  # v8 -> p2 (V34Caller) -> failed
        if not with_v8:                                     # V.8 already done by the caller of this engine (autochain.py)
            self._v8, self._phase = None, "p2"
        self.state = "listen"
        self.bit_rate = 0
        self.rx_bit_rate = 0
        self._t = 0
        self._rx_power = 0.0
        self._rx_media_deadline: float | None = None
        self._tx_media_deadline: float | None = None
        self._plain_bits = PlainBits()
        self._deframe = _Framer()
        self._rx_plain = bytearray()
        self._v42_setup()

    V42_RX_LAG_MARGIN_S = 1.0                                # receive queue behind real time (up to 0.65 s measured) plus slack

    def measured_round_trip(self):
        """(seconds, source, resolution) from Phase 2 (11.2.1.1.4), or None: CallMeasurements' engine hook."""
        rtd = getattr(self.caller, "rtd_samples", None) or 0
        return (rtd / self.fs, "v34 phase 2 rtde", 0.0025) if rtd else None

    @property
    def v42_rtt_hint_seconds(self):
        rtd = getattr(self.caller, "rtd_samples", None) or 0
        return rtd / self.fs if rtd else None

    @property
    def v42_top_rate(self):
        """Training may have capped the rate in use; a rate exchange can raise it up to what we were configured for."""
        return self._caller_args['data_rate']

    @property
    def v42_detect_extra_seconds(self) -> float:
        """The ADP comes back one round trip after our ODP, through a receive path that runs behind real time.

        V42_DETECT_EXTRA_S overrides it (0 restores the plain 0.75 s T400)."""
        override = os.environ.get("V42_DETECT_EXTRA_S")
        if override is not None:
            return max(0.0, float(override))
        rtd = getattr(self.caller, "rtd_samples", None) or 0
        return rtd / self.fs + self.V42_RX_LAG_MARGIN_S

    def _new_caller(self) -> V34Caller:
        self._rate_epoch_seen = 0
        old = getattr(self, "caller", None)
        caller = V34Caller(**self._caller_args)
        # The media path's measured packet gap, for the carrier watch's loss hold (v34_carrier).
        caller._path_max_gap = self._path_max_gap_samples
        # First-B media timing is a production requirement. Other optional
        # Phase-2 media timing paths keep their existing opt-in policy.
        caller._first_b_only_media_timing = not self._rtp_media_timing
        caller._trn_measured.update(getattr(old, "_trn_measured", {}))      # what this call's TRNs measured
        caller._b1_shortfall = getattr(old, "_b1_shortfall", 1.0)           # and what its rate exchanges taught
        caller._retrain_left = lambda: self._ladder.retrain_left
        caller._peer_info0 = getattr(old, "info0a", None) or getattr(old, "_peer_info0", None)      # not sent again
        if getattr(old, "_rx_p4_max", 16) == 4:
            caller._rx_p4_max = 4          # a 16-point MP failed to decode in this call: keep asking for 4 points
        rates=getattr(self,'_rate_fallback_rates',None)
        if rates is not None:
            from v34_negotiation import directional_offer, symbol_rates_for
            caller._retrain_local_mp = directional_offer(caller._local_mp,'call',rates)
            caller._rate_local_mp = caller._retrain_local_mp
            caller.symbol_rates = symbol_rates_for(caller._retrain_local_mp['mask'], caller.symbol_rates)
        if self._tx_offer_limit is not None:
            limit_transmit_offer(caller, 'call', self._tx_offer_limit)
        if old is not None:
            self._rx_plain += self._plain_after_training(self._plain_bits, self._deframe)
        caller.bit_source = self._bit_source
        caller._batch_bit_source = (caller.bit_source, self.v42_tx_bits)
        from v34_receive_dsp import configured
        self.receive_dsp = configured(caller)
        caller.bit_sink = self._bit_sink
        caller._frames_sink = (caller.bit_sink, self._frames_sink)
        self._ev_seen = 0
        from v34_evidence import attach
        attach(self, caller, "call")
        return caller

    def begin_v90_v34_fallback(self, info1a: dict, peer_info0: dict | None = None) -> None:
        """Enter V.34 call-side Phase 3 after a V.90 INFO1a selects V.34. ``peer_info0``: the INFO0a V.90 Phase 2 received;
        it is not sent again, and says for the whole call what the peer can do (v34_negotiation.peer_top)."""
        if self._phase != "p2" or self.caller.t != 0 or self.caller.rx_t != 0:
            raise RuntimeError("V.34 fallback must be selected before call-side audio starts")
        if not isinstance(info1a, dict):
            raise TypeError("V.34 fallback requires decoded INFO1a fields")
        self.caller.info1a = dict(info1a)
        self.caller._peer_info0 = dict(peer_info0) if peer_info0 else None
        self.caller.info1c_sent_t = 0
        if not self.caller._setup_phase3():
            raise ValueError(self.caller.failed_reason or "V.34 INFO1a profile is unsupported")
        self.caller.stage = "phase3"
        self._ev("V.90 selected V.34; call-side Phase 3 receiver armed")

    RETRAIN_MAX = 2                                          # retrains before sustained qualified LAPM recovery
    RETRAIN_TIMEOUT = 45.0                                   # seconds for a retrain to reach data mode again

    def _path_max_gap_samples(self):
        """Longest packet-arrival gap the DCE has measured on this call's media path, in samples (None unmeasured)."""
        m = getattr(self, 'call_measurements', None)
        gap = getattr(m, 'max_gap', None) if m is not None else None
        return None if not gap else gap * self.fs

    def _carrier_stream_lost(self) -> None:
        """The peer's signal is gone (v34_carrier's measured carrier watch, or the opt-in freeze guard): initiate a retrain
        (V.34 11.5.1.1) with a fresh caller under the unchanged V.42 layer, or end the call if retraining is off or used up.
        ``connected`` stays True through the retrain, as a real modem's DCD does, so the host does not see a carrier loss; V.42
        retransmits what the gap cost. V34_FREEZE_RETRAIN=0 turns the retrain off."""
        if (os.environ.get("V34_FREEZE_RETRAIN", "1") == "0"
                or self._ladder.admit_retrain("carrier stream lost", t=self._t / self.fs) is None):
            self._fail("carrier stream lost for longer than the limit" +
                       ("" if self._retrains == 0 else f" (after {self._retrains} retrains)"), kind="carrier-lost")
            return
        self._retrains += 1
        self._retrain_counts['automatic_started'] += 1
        self._ev(f"carrier stream lost: retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains}) (the V.42 link stays up)")
        self._retraining, self._retrain_t0 = True, self._t
        self.caller = self._new_caller()
        self.caller.begin_retrain()

    def _phase4_stall_retrain(self, why: str) -> None:
        """Phase 4 broke after the answerer's MP (its MP'/E never decoded): retrain (11.5.1.1) from a fresh caller rather
        than wait out the connect timeout. Shares RETRAIN_MAX with the other retrains, and may start while a retrain is
        in progress, since that is where a broken phase 4 happens."""
        from v34_evidence import emit
        emit(getattr(self, "caller", self), "recovery-decision", initiator="local", condition=why, action="_phase4_stall_retrain")
        self.p4_stall_seen = True                            # Phase 4 broke on the far end's side at least once
        apart = getattr(self.caller, "rates_apart", None)
        if apart is not None and apart == self._rates_apart:     # both measured again and permit the same: so it stays
            self._fail(f"{why}, twice", kind="phase4-mp-unusable")
            return
        self._rates_apart = apart
        if self._ladder.admit_retrain(why, t=self._t / self.fs) is None:
            self._fail(f"{why} (after {self._retrains} retrains)", kind="phase4-stall")
            return
        self._retrains += 1
        self._retrain_counts['automatic_started'] += 1
        self._ev(f"{why}: retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains})"
                 + (" (the V.42 link stays up)" if self.connected else " (before the first connect)"))
        self._retraining, self._retrain_t0 = True, self._t
        self.caller = self._new_caller()
        self.caller.begin_retrain()

    def _b1_retrain(self, why: str) -> None:
        """Our receiver could not qualify the answerer's B1, so its data cannot be decoded: initiate a retrain (V.34 11.5.1.1)
        from a fresh caller instead of ending the call. The fresh start-up measures the line again (RTD, probing, TRN), so a
        loss burst or a bad equalizer fit during the first training costs one retrain, not the call. Shares the RETRAIN_MAX
        budget with the other retrains; works before the first connect too (the retrain then completes as the connect).
        dialup.world 2026-11-23 (0404b): MP agreed 33600, then B1 errors=122 after a lost RTP packet in its TRN, and we hung up."""
        from v34_evidence import emit
        emit(getattr(self, "caller", self), "recovery-decision", initiator="local", condition=why, action="_b1_retrain")
        import v34_rate_select
        stepping = self._step_down_receive()
        # A retrain that lowers the rate always makes progress, so a few run beyond the shared budget.
        if self._ladder.admit_retrain(why, t=self._t / self.fs, lowers_rate=bool(stepping),
                                      max_stepdowns=v34_rate_select.B1_STEPDOWNS) is None:
            self._fail(f"{why} (after {self._retrains} retrains)", kind="b1-qualification")
            return
        self._retrains += 1
        self._retrain_counts['automatic_started'] += 1
        self._ev(f"{why}: retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains})"
                 + (" (the V.42 link stays up)" if self.connected else " (before the first connect)"))
        self._retraining, self._retrain_t0 = True, self._t
        self.caller = self._new_caller()
        self.caller.begin_retrain()

    def _step_down_receive(self) -> None:
        """Our B1 receive failed at the rate just negotiated: offer one step (2400 bit/s) less in our receive
        direction for the retrain, keeping what we transmit. A rate the line cannot carry is not tried again."""
        tx = getattr(self.caller, "data_rate", None)
        rx = getattr(self.caller, "rx_rate", None)
        q = getattr(self.caller, "rx_qualification", None) or {}
        import v34_rate_select
        new = v34_rate_select.rate_after_b1(q.get("held_out_nmse"), getattr(self.caller, "ans_baud", None), rx or 0,
                                            **v34_rate_select.trn_args(self.caller, "call"))
        if not tx or not new:
            return False
        try:
            from v34_negotiation import directional_offer
            directional_offer(self.caller._local_mp, "call", (tx, new))            # validate against the offer
        except (ValueError, KeyError, AttributeError):
            return False
        self._rate_fallback_rates = (tx, new)
        self._ev(f"retrain offers {new} bit/s receive (was {rx}; B1 NMSE {q.get('held_out_nmse')}, "
                 f"TRN NMSE {v34_rate_select.trn_nmse_of(self.caller, 'call')})")
        return True

    def request_retrain(self, reason='host requested full retrain'):
        """Bounded 11.5.1.1 initiation retaining the application/link state."""
        if not self.connected or self._retraining:
            raise RuntimeError('not in connected data mode')
        if self._ladder.admit_retrain(reason, t=self._t / self.fs) is None:
            self._fail(f'{reason} (after {self._retrains} retrains)', kind="retrain-budget")
            return
        self._retrains += 1
        self._retrain_counts['local_started'] += 1
        self._ev(f'{reason}: retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains}) (the V.42 link stays up)')
        self._retraining, self._retrain_t0 = True, self._t
        self.caller = self._new_caller()
        self.caller.begin_retrain()

    def _peer_retrain_after_stable_data(self) -> bool:
        """The peer may keep retraining a call that each time comes back to data mode (live Astound 2026-11-25: three
        retrains it started, each completing; we ended the call on the third). The budget bounds OUR retrain loops;
        a peer retrain is answered (11.5) when the last retrain completed and data mode has held for the budget's
        stable period since -- a peer looping without ever stabilising still exhausts the budget."""
        done = getattr(self, "_retrain_done_t", None)
        return (not self._retraining and done is not None
                and (self._t - done) / self.fs >= self._retrain_budget.stable_seconds)

    def _answerer_retrain(self) -> None:
        """The answerer started a retrain with tone A (11.5.2.1): answer it with silence then tone B (11.5.1.2) from a fresh caller,
        under the unchanged V.42 layer. Shares the RETRAIN_MAX budget with the lost-stream retrain."""
        from v34_evidence import emit
        emit(getattr(self, "caller", self), "recovery-decision", initiator="peer", condition="answerer tone A detected", action="respond")
        how = self._ladder.admit_retrain("answerer initiated a retrain", t=self._t / self.fs,
                                         peer_after_stable=self._peer_retrain_after_stable_data())
        if how is None:
            self._fail(f"answerer retrained again (after {self._retrains} retrains)", kind="peer-retrain-loop")
            return
        if how == "stable":
            self._ev(f"answerer retrained again after {(self._t - self._retrain_done_t) / self.fs:.1f} s of data mode "
                     f"since the last retrain completed: answering it")
        self._retrains += 1
        self._retrain_counts['peer_started'] += 1
        self._ev(f"answerer initiated a retrain: answering it, retrain {self._retrain_budget.used}/{self.RETRAIN_MAX} (total {self._retrains}) (the V.42 link stays up)")
        self._retraining, self._retrain_t0 = True, self._t
        limit = transmit_offer_after(getattr(self, 'caller', None), 'call')
        if limit is not None:
            self._tx_offer_limit = limit
        self.caller = self._new_caller()
        self.caller.begin_retrain()

    # -- the surface the DCE expects from an engine ----------------------------------------------
    @property
    def _ladder(self):
        return ladder_of(self)

    @property
    def connected(self) -> bool:
        return self.state == "data"                        # also True during a retrain (see _carrier_stream_lost)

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
        return bool(getattr(getattr(self, 'caller', None), '_connected_rate_enabled', False))

    def v42_rate_exchange_active(self) -> bool:
        rate = getattr(getattr(self, 'caller', None), '_connected_rate', None)
        return getattr(rate, 'exchange', None) is not None

    def request_rate_change(self, cap=None, *, resync=False, rates=None):
        from v34_rate_live import request
        request(self.caller, 'call', cap, resync=resync, rates=rates)

    def pending_bits(self) -> int:
        return len(self._plain_bits) + self.v42_pending_bits()

    # -- V42Layer hooks ---------------------------------------------------------------------------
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

    # -- audio ---------------------------------------------------------------------------------------
    @property
    def training_restarts(self) -> int:
        """Training restarts so far: this wrapper's retrains plus the current core's INFO1 retries (each a §11.5
        retrain answered during startup). The DCE restarts its connect deadline when this rises, as it does for V.32
        and V.90. Without it, a V.34 call that retrained twice was cut off by the 45 s deadline 2.4 s after reaching
        data mode (Particles BBS, 2026-12-08). The core is replaced on each wrapper retrain, so the sum can fall back;
        the DCE only acts on increases."""
        core = getattr(self, "caller", None)
        return int(getattr(self, "_retrains", 0) or 0) + int(getattr(core, "_info1_retries", 0) or 0)

    def set_v34_event_sink(self, sink):
        """Install a per-call structured evidence callback, or None to disable."""
        from v34_evidence import set_sink
        set_sink(self, sink)

    def _ev(self, text: str) -> None:
        self.events.append((round(self._t / self.fs, 3), text))
        from v34_evidence import semantic
        semantic(getattr(self, "caller", self), text)

    def _sync_events(self) -> None:
        ev = self.caller.events
        while self._ev_seen < len(ev):
            t, text = ev[self._ev_seen]
            self.events.append((round(t / self.fs, 3), text))
            self._ev_seen += 1

    def tx_samples(self, count: int) -> list[int]:
        self._t += count
        if self._phase == "v8":
            # V.8 has its own sample origin. Never carry a V.8 packet's RTP
            # anchor into the reset V.34 caller counters at phase 2.
            self._tx_media_deadline = None
            return self._v8.tx(count)
        if self._phase != "p2":
            return [0] * count
        if self._tx_media_deadline is not None:
            self.caller.set_tx_media_deadline(self._tx_media_deadline)
            self._tx_media_deadline = None
        out = np.minimum(np.maximum(np.rint(self.caller.tx(count)), -32768), 32767).astype(int)
        return out.tolist()

    def tx_coded(self, count: int, alaw: bool) -> bytes | None:
        """``tx_samples`` as G.711 codewords, made in one step. None, and nothing done, where that cannot be."""
        native = dsp_native.module("G711_NATIVE", "g711_encode_signal")
        if native is None or self._phase != "p2":
            return None
        self._t += count
        if self._tx_media_deadline is not None:
            self.caller.set_tx_media_deadline(self._tx_media_deadline)
            self._tx_media_deadline = None
        return native.g711_encode_signal(np.ascontiguousarray(self.caller.tx(count), dtype=float), alaw)

    def sends_in_pairs(self) -> bool:
        """Whether two packets may be made in one step: data of an established link, and no change of rate under way."""
        return self._v42_steady is not None and self.state == "data" and not self._retraining and nothing_but_data(self.caller)

    def hears_in_pairs(self) -> bool:
        """The same for two that were received."""
        return (self._v42_steady is not None and self.state == "data" and not self._retraining
                and hears_only_data(self.caller))

    def set_tx_media_deadline(self, deadline: float) -> None:
        """Set the scheduled media time of the next transmit block."""
        self._tx_media_deadline = float(deadline)

    def set_rx_media_deadline(self, deadline: float) -> None:
        """Set the first-sample media time of the next received block."""
        self._rx_media_deadline = float(deadline)

    def note_concealed_rx(self, n: int) -> None:
        """The next ``feed_pcm`` chunk (``n`` samples) is the DCE's concealment of a lost RTP stretch, not received audio."""
        self._conceal_pending = int(n)

    def feed_pcm(self, pcm: bytes) -> bytes:
        x = np.frombuffer(pcm, dtype="<i2")
        concealed = getattr(self, "_conceal_pending", 0)
        self._conceal_pending = 0
        if len(x) == 0:
            return b""
        if self.receive_dsp is not None:x=self.receive_dsp.process(x)
        heard = x.astype(float)
        self._rx_power = float(heard.dot(heard)) / len(heard)
        if self._phase == "v8":
            self._v8.rx(x.tolist())
            if self._v8.status == 2:
                self._ev("V.8 complete: " + str(self._v8.result))
                if not (int((self._v8.result or {}).get("modulations", 0)) & self._v8_mod_v34):
                    self._fail("V.8: no common modulation (peer JM does not select V.34)", kind="v8")
                    self._rx_media_deadline = None
                    return b""
                self._phase = "p2"
                self.caller.rx_t = 0
                self.caller.t = 0
            elif self._v8.status in (3, 4) or self._t / self.fs > SETUP_TIMEOUT:
                self._fail("V.8 failed", kind="v8")
            # The V.8 block cannot anchor the fresh phase-2 sample counters.
            self._rx_media_deadline = None
            return b""
        if self._phase == "p2":
            if concealed and concealed == len(x):
                self.caller.note_concealed(self.caller.rx_t, len(x))
            if self._rx_media_deadline is not None:
                self.caller.set_rx_media_deadline(self._rx_media_deadline)
                self._rx_media_deadline = None
            self.caller.rx(heard)
            self._sync_events()
            epoch = getattr(self.caller, '_rate_epoch', 0)
            if epoch != getattr(self, '_rate_epoch_seen', 0):
                self._rate_epoch_seen = epoch
                if self._tx_offer_limit is not None and offers_more_than(self.caller, 'call', self._tx_offer_limit):
                    self._tx_offer_limit = None
                self.bit_rate, self.rx_bit_rate = self.caller.data_rate, self.caller.rx_rate
                self.set_v42_rate(self.bit_rate)
                self.v42_restart_establishment()
                self._ev(f'connected rate changed: tx={self.bit_rate} rx={self.rx_bit_rate}')
            reason = getattr(self.caller, '_rate_retrain_reason', None)
            if reason and getattr(self.caller, '_rate_cleardown', False):
                self._fail('far end cleared down the connection (V.34 11.7): ' + reason, kind='cleardown')
                return b''
            if reason and not self._retraining:
                self.request_retrain('connected rate failed: ' + reason)
                return b''
            if getattr(self.caller, "p4_stalled", None) and not getattr(self.caller, "_p4_stall_handled", False):
                self.caller._p4_stall_handled = True
                self._phase4_stall_retrain(self.caller.p4_stalled)
                if self._phase == "failed":
                    return b""
                return b""
            if self.caller.failed_reason and getattr(self.caller, "b1_failed", False):
                self._b1_retrain(self.caller.failed_reason)
                if self._phase == "failed":
                    return b""
            if self.caller.failed_reason:
                self._fail(self.caller.failed_reason, kind=getattr(self.caller, "failure_kind", None) or "training-failed")
                return b""
            if self.caller.answerer_retrain and not self._retraining:
                self._answerer_retrain()
                if self._phase == "failed":
                    return b""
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
            if self.caller.lost_too_long and not self._retraining:
                self._carrier_stream_lost()
                if self._phase == "failed":
                    return b""
            if self._retraining:
                if self.caller.stage == "data" and getattr(self.caller, "_rx_state", None) is not None:
                    self._retraining = False
                    self._rates_apart = None
                    self._retrain_counts['completed'] += 1
                    self._retrain_done_t = self._t
                    self.bit_rate = self.caller.data_rate
                    self.rx_bit_rate = self.caller.rx_rate
                    self.set_v42_rate(self.bit_rate)
                    self.v42_restart_establishment(trained=True)
                    self._ev(f"retrain complete: data mode again at {self.bit_rate} bit/s")
                elif (self._t - self._retrain_t0) / self.fs > self.RETRAIN_TIMEOUT:
                    self._fail(f"retrain did not reach data mode within {self.RETRAIN_TIMEOUT:g} s", kind="retrain-timeout")
                    return b""
            if self.caller.stage == "data" and getattr(self.caller, "_rx_state", None) is not None and self.state != "data":
                self.state = "data"
                self.bit_rate = self.caller.data_rate
                self.rx_bit_rate = self.caller.rx_rate
                self.reached_data = True
                self._ev(f"connected at {self.bit_rate} bit/s")
            elif self.state != "data" and self._t / self.fs > SETUP_TIMEOUT:
                self._fail("start-up timed out", kind="startup-timeout")
        if self._phase != "failed" and self._cycles.observe(self.caller, self._retrains):
            same = self._cycles.repeated()
            if same is not None:
                # The same INFO1c, stopped at the same stage: another cycle would run the same experiment again.
                self._fail(f"training repeated without change: stopped at {same['stage']} again after sending "
                           f"the same INFO1c (cycle {len(self._cycles.cycles)})", kind="training-repeated")
        out = bytes(self._rx_plain) + self.v42_read()
        self._rx_plain.clear()
        observe_retrain_budget(self, self.caller, len(x), out, concealed=bool(concealed))
        return out

    # Typed ends of a V.34 start-up that say the modulation itself did not train with this far end (TODO item 15):
    # an automode caller may then try the other modulations the far end's JM offered, on a new call.
    TRAINING_FAILURE_KINDS = frozenset({
        "training-repeated", "training-failed", "phase4-no-mp", "phase4-mp-changed", "phase4-mp-unusable",
        "phase4-stall", "b1-qualification", "startup-timeout", "retrain-timeout", "peer-retrain-loop",
        "info1c-no-projection", "unsupported-symbol-rate", "startup-cleardown"})

    @property
    def training_failed(self) -> bool:
        """This V.34 start-up ended before data mode for a reason about V.34 training (TRAINING_FAILURE_KINDS)."""
        return (self._phase == "failed" and not getattr(self, "reached_data", False)
                and getattr(self, "failure_kind", None) in self.TRAINING_FAILURE_KINDS)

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
