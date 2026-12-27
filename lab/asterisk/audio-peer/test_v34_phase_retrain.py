"""Retrain response in phases 3-4: the answerer abandons the exchange and returns to tone A (lab/V34_LCP1_REPLAY.md)."""
import os
import unittest
from unittest.mock import patch

import numpy as np

import v34_ans
import v34_call

FS = 8000


def tone_a(n, phase):
    t = (np.arange(n) + phase) / FS
    return 1400.0 * np.sin(2 * np.pi * 2400.0 * t) + 300.0 * np.sin(2 * np.pi * 1800.0 * t)


def loop(seconds=16.0, switch_stage=None, delay_ms=25.0, rate=4800):
    """Caller <-> answerer loopback. Once the caller reaches `switch_stage` it hears steady tone A instead of the answerer."""
    call = v34_call.V34Caller(symbol_rates=[2400], data_rate=rate)
    ans = v34_ans.V34Answerer(symbol_rates=[2400], data_rate=rate)
    d = int(delay_ms * 8)
    to_ans, to_call = [np.zeros(d)], [np.zeros(d)]
    switched_at, reached, phase = None, None, 0
    for tick in range(int(seconds * 50)):
        to_ans.append(call.tx(160))
        to_call.append(ans.tx(160))
        xa = np.concatenate(to_ans)[:160]
        xc = np.concatenate(to_call)[:160]
        to_ans = [np.concatenate(to_ans)[160:]]
        to_call = [np.concatenate(to_call)[160:]]
        if switch_stage and switched_at is None and call.stage == switch_stage:
            switched_at = tick * 0.02
        if switched_at is not None:
            xc = tone_a(160, phase)
            phase += 160
        call.rx(xc)
        ans.rx(xa)
        if reached is None and call.stage == "data" and ans.stage == "data":
            reached = tick * 0.02
    return call, ans, switched_at, reached


def peer_retrain_loop(switch_stage, delay_ms, seconds=40.0, rate=33600, syms=(3429,), prepare=None):
    """Caller <-> answerer over a delay line; when the caller reaches `switch_stage` (or this, called with it, says so),
    the answerer abandons the exchange and initiates a retrain (11.5.2.1) from a fresh core with the retained INFO0c, as a real peer does. Its
    audio still in flight is dropped: it never sent MP/MP' or E."""
    call = v34_call.V34Caller(symbol_rates=list(syms), data_rate=rate)
    ans = v34_ans.V34Answerer(symbol_rates=list(syms), data_rate=rate)
    if prepare is not None:
        prepare(call)
    due = switch_stage if callable(switch_stage) else lambda c: c.stage == switch_stage
    d = int(delay_ms * 8)
    to_ans, to_call = [np.zeros(d)], [np.zeros(d)]
    retrained = False
    for _ in range(int(seconds * 50)):
        to_ans.append(call.tx(160))
        to_call.append(ans.tx(160))
        xa = np.concatenate(to_ans)[:160]
        xc = np.concatenate(to_call)[:160]
        to_ans = [np.concatenate(to_ans)[160:]]
        to_call = [np.concatenate(to_call)[160:]]
        call.rx(xc)
        ans.rx(xa)
        if not retrained and due(call):
            info0c = ans.info0c
            ans = v34_ans.V34Answerer(symbol_rates=list(syms), data_rate=rate)
            ans.begin_retrain(info0c)
            to_call = [np.zeros(sum(len(x) for x in to_call))]
            retrained = True
        if retrained and call.stage == "data" and ans.stage == "data":
            break
    return call, ans, retrained


class LongDelayPeerRetrainTests(unittest.TestCase):
    def test_peer_retrain_completes_at_a_1360ms_round_trip(self):
        # A live dialup.world call whose path delay grew to ~1.36 s after a jitter-buffer resync retrained without end;
        # the peer stopped answering our INFO1c. Our own pair must still complete the retrain at that delay, from
        # both points where the peer abandoned the exchange (during our phase-4 TRN, and while waiting for its MP).
        for stage in ("p4_trn", "p4_mp"):
            with self.subTest(stage=stage):
                call, ans, retrained = peer_retrain_loop(stage, delay_ms=680)
                self.assertTrue(retrained, stage)
                self.assertEqual(call._phase_retrains, 1, stage)
                self.assertEqual((call.stage, ans.stage), ("data", "data"), stage)
                self.assertAlmostEqual(call.rtd_samples, 1360 * 8, delta=80)
                self.assertEqual(call.data_rate, 33600)


class HalfObservedTrnTests(unittest.TestCase):
    def test_the_next_trn_is_observed_from_its_start(self):
        # Echo cancellation and prediction copy the equalizer 1024 symbols into the TRN; the copy of the TRN given up
        # was compared with the next one's equalizer: "frozen TRN observation lost symbol alignment"
        from v34_receive_dsp import ReceiveDsp
        midway = lambda call: getattr(call, "_p4rcv", None) is not None and len(call._p4rcv.idx) >= 1150
        for option in ("cancel", "predictive"):
            with self.subTest(option=option):
                call, ans, retrained = peer_retrain_loop(midway, delay_ms=680,
                                                         prepare=lambda c: ReceiveDsp(c, **{option: True}))
                self.assertTrue(retrained)
                self.assertEqual(call._phase_retrains, 1)
                self.assertEqual((call.stage, ans.stage), ("data", "data"))


class LoopbackTests(unittest.TestCase):
    def test_healthy_call_never_retrains(self):
        call, ans, _, reached = loop(seconds=14.0)
        self.assertIsNotNone(reached)
        self.assertEqual(call._phase_retrains, 0)

    def test_tone_a_during_phase_four_is_answered_with_a_retrain(self):
        exercised = 0
        for stage in ("p4_trn", "phase3"):
            call, ans, switched, _ = loop(seconds=15.0, switch_stage=stage)
            if switched is None:
                continue                                          # the loopback passes through that stage too quickly to catch it
            exercised += 1
            self.assertEqual(call._phase_retrains, 1, stage)
            events = [e for _, e in call.events if "returned to tone A" in e]
            self.assertEqual(len(events), 1, stage)
            self.assertIn(call.stage, ("info0_ack", "b_reversal_wait", "b_done"), stage)   # ranging restarted, waiting for the A reversals
            self.assertEqual(call.data_rate, call._data_rate_initial)
            self.assertIsNone(call.negotiated)
        self.assertGreaterEqual(exercised, 1)

    def test_switch_disables_it(self):
        with patch.dict(os.environ, {"V34_PHASE_RETRAIN": "0"}):
            call, _, switched, _ = loop(seconds=12.0, switch_stage="p4_trn")
        self.assertIsNotNone(switched)
        self.assertEqual(call._phase_retrains, 0)
        self.assertEqual(call.stage, "p4_trn")


class UnitTests(unittest.TestCase):
    def caller(self, coherence, windows=400):
        call = v34_call.V34Caller()
        call._coh = [coherence] * windows
        call._lvl = [1000.0] * windows
        call._w2400 = [1j] * windows
        call._wins = windows
        call.stage = "p4_trn"
        return call

    def test_broadband_phase_four_signal_does_not_trigger(self):
        self.assertFalse(self.caller(0.06)._phase_retrain_due())

    def test_steady_tone_must_persist(self):
        call = self.caller(0.06)
        n = -(-int(call.PHASE_RETRAIN_TONE_S * FS) // v34_call.WIN)
        call._coh[-(n // 2):] = [0.9] * (n // 2)                  # only half the required time
        self.assertFalse(call._phase_retrain_due())
        call._coh[-n:] = [0.9] * n
        self.assertTrue(call._phase_retrain_due())

    def test_retrains_are_bounded_and_only_before_e(self):
        call = self.caller(0.9)
        fired = 0
        for _ in range(10):
            call.stage = "p4_mp"
            fired += call._phase_retrain_due()
        self.assertEqual(fired, call.PHASE_RETRAIN_MAX)
        call = self.caller(0.9)
        call.e_sent = True
        self.assertFalse(call._phase_retrain_due())

    def test_other_stages_are_left_alone(self):
        call = self.caller(0.9)
        for stage in ("info0", "probing", "toneB2", "info1c_sent", "data"):
            self.assertNotIn(stage, call.PHASE_RETRAIN_STAGES)



class ToneSkipTests(unittest.TestCase):
    """Once tone A has been steady for 0.2 s the phase-4 tracking (and its TRN-end rescan) is skipped."""

    def caller(self, coherence, windows=400):
        call = v34_call.V34Caller()
        call._coh = [coherence] * windows
        call._lvl = [1000.0] * windows
        call._w2400 = [1j] * windows
        call._wins = windows
        return call

    def test_tone_a_steady_threshold(self):
        call = self.caller(0.06)
        self.assertFalse(call._tone_a_steady(0.2))
        n = -(-int(0.2 * FS) // v34_call.WIN)
        call._coh[-(n - 1):] = [0.9] * (n - 1)
        self.assertFalse(call._tone_a_steady(0.2))
        call._coh[-n:] = [0.9] * n
        self.assertTrue(call._tone_a_steady(0.2))
        self.assertFalse(call._tone_a_steady(0.6))                # shorter than the retrain persistence

    def test_phase4_step_skips_the_receiver_only_while_the_tone_lasts(self):
        from types import SimpleNamespace
        fed = []
        rcv = SimpleNamespace(idx=[], trn_end=None, _end_est=None, frames=[], b1_symbol=None, e_span=None,
                              eq=SimpleNamespace(slips=0), feed=lambda parse_mp, **kwargs: fed.append(1))
        for coherence, expect_feeds in ((0.06, 1), (0.9, 0)):
            call = self.caller(coherence)
            call.stage, call._p4rcv, call._p4R = "p4_trn", rcv, SimpleNamespace(update_baseband=lambda x: None, _z=None)
            call._p4_x0, call._p4_last, call.rx_t, call._rx, call.ans_baud = 0, 0, 10 * FS, np.zeros(16), 3428.57
            fed.clear()
            try:
                call._phase4_rx()
            except AttributeError:
                pass                                              # the code after the feed needs a real receiver; only the feed matters
            self.assertEqual(len(fed), expect_feeds, coherence)

    def test_the_retrain_still_fires_with_the_guard(self):
        call, ans, switched, _ = loop(seconds=15.0, switch_stage="p4_trn")
        if switched is None:
            self.skipTest("the loopback passed through p4_trn too quickly to switch")
        self.assertEqual(call._phase_retrains, 1)


class AfterETests(unittest.TestCase):
    """Opt-in V34_RETRAIN_AFTER_E=1: tone A after our E, before the answerer's E/B1 was found, is a retrain too (gu4)."""

    def caller(self, coherence=0.9):
        call = UnitTests.caller(self, coherence)
        call.stage, call.e_sent, call._rx_b1 = "data", True, None
        return call

    def test_off_by_default(self):
        self.assertFalse(self.caller()._phase_retrain_due())

    def test_fires_after_e_without_b1(self):
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1"}):
            call = self.caller()
            self.assertTrue(call._awaiting_b1_after_e())
            self.assertTrue(call._phase_retrain_due())
            self.assertFalse(call.e_sent)
            self.assertEqual(call._phase_retrains, 1)
            self.assertIn("returned to tone A during data", call.events[-1][1] if call.events else "")

    def test_not_once_b1_was_found_or_in_other_stages(self):
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1"}):
            call = self.caller()
            call._rx_b1 = 9766
            self.assertFalse(call._awaiting_b1_after_e())
            self.assertFalse(call._phase_retrain_due())
            call = self.caller()
            call.stage = "p4_mp"
            self.assertFalse(call._awaiting_b1_after_e())
            self.assertFalse(call._phase_retrain_due())        # e_sent still blocks it outside the window

    def test_broadband_signal_does_not_trigger(self):
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1"}):
            self.assertFalse(self.caller(0.06)._phase_retrain_due())

    def test_the_next_training_gets_its_own_clock_fit(self):
        # the caller stays the same object; the fit of the TRN given up kept the next from being made and was applied
        from v34_receive_dsp import ReceiveDsp
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1"}):
            call = self.caller()
            dsp = ReceiveDsp(call, cancel=False, trn_clock=True)
            old = dsp.clock
            old.model, old.taps, old.applied = dict(accepted=True, offset_samples=.7), np.ones(24), True
            old.rows.append({})
            dsp._clock_logged = True
            self.assertTrue(call._phase_retrain_due())
            call.info1a = dict(power_min=0, power_extra=0, md_len=0, hi_carrier=1, preemph=6, max_rate=14, sym_ans=5,
                               sym_call=5, freq_offset=0)
            self.assertTrue(call._setup_phase3())
        self.assertIs(call.receive_dsp, dsp)
        self.assertIsNone(dsp.clock.model)
        self.assertIsNone(dsp.clock.taps)
        self.assertFalse(dsp.clock.applied)
        self.assertEqual(len(dsp.clock.rows), 0)
        self.assertFalse(dsp._clock_logged)

    def test_a_power_reduction_is_from_nominal_each_time(self):
        # V.34 10.1.2: nominal again on a return to before L1/L2; the next INFO1a then asks anew. 3 dB twice made 6
        info1a = dict(power_min=3, power_extra=0, md_len=0, hi_carrier=1, preemph=6, max_rate=14, sym_ans=5, sym_call=5,
                      freq_offset=0)
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1"}):
            call = self.caller()
            nominal = call.rms, call.amp
            for reduction in (3, 3, 0):
                call.info1a = dict(info1a, power_min=reduction)
                self.assertTrue(call._setup_phase3())
                self.assertAlmostEqual(20 * np.log10(nominal[0] / call.rms), reduction)
                self.assertAlmostEqual(call.amp, call.rms * 2 ** .5)
                call._phase_retrains = 0
                call.stage, call.e_sent, call._rx_b1 = "data", True, None
                self.assertTrue(call._phase_retrain_due())
                self.assertEqual((call.rms, call.amp), nominal)          # tone B, INFO0c and the probe

    def test_bounded_and_switchable(self):
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1"}):
            call = self.caller()
            fired = 0
            for _ in range(10):
                call.stage, call.e_sent, call._rx_b1 = "data", True, None
                fired += call._phase_retrain_due()
            self.assertEqual(fired, call.PHASE_RETRAIN_MAX)
        with patch.dict(os.environ, {"V34_RETRAIN_AFTER_E": "1", "V34_PHASE_RETRAIN": "0"}):
            self.assertFalse(self.caller()._phase_retrain_due())


if __name__ == "__main__":
    unittest.main()
