"""TODO item 15, stage A: a V.34 start-up that fails to train says so in a typed way, and the session turns that into
the menu a fallback call may offer (what the far end's JM offered in common with ours, minus V.34)."""
import os
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autochain import V8Chain
from v8 import V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34
from v34_ans import V34Answerer
from v34_modem import V34Modem


def _fallback_menu(chain, **session):
    from modem_dce import OnlineAudioSession
    return OnlineAudioSession.fallback_menu(SimpleNamespace(_v22=chain, negotiation_complete=False, **session))


class TypedFailureTests(unittest.TestCase):
    def test_training_kinds_before_data_mode_are_training_failures(self):
        m = V34Modem(with_v8=False)
        m._fail("training repeated without change", kind="training-repeated")
        self.assertEqual(m.failure_kind, "training-repeated")
        self.assertTrue(m.training_failed)

    def test_v8_and_post_connect_failures_are_not(self):
        m = V34Modem(with_v8=False)
        m._fail("V.8 failed", kind="v8")
        self.assertFalse(m.training_failed)
        m = V34Modem(with_v8=False)
        m.reached_data = True
        m._fail("carrier stream lost", kind="carrier-lost")
        self.assertFalse(m.training_failed)
        m = V34Modem(with_v8=False)
        m.reached_data = True
        m._fail("training repeated", kind="training-repeated")        # after a connect: not a start-up failure
        self.assertFalse(m.training_failed)


class FallbackMenuTests(unittest.TestCase):
    def chain(self, *, kind="v34", modulations=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22, allow=None, pcm=False,
              failed=True, status=2):
        engine = SimpleNamespace(training_failed=failed)
        return SimpleNamespace(kind=kind, engine=engine, allow=allow if allow is not None else modulations,
                               v8_result=dict(status=status, modulations=modulations, pcm_negotiated=pcm))

    def test_menu_is_the_jm_common_set_without_v34(self):
        self.assertEqual(_fallback_menu(self.chain()), V8_MOD_V32 | V8_MOD_V22)

    def test_menu_never_widens_past_the_users_mask(self):
        c = self.chain(modulations=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22 | V8_MOD_V21,
                       allow=V8_MOD_V34 | V8_MOD_V22)
        self.assertEqual(_fallback_menu(c), V8_MOD_V22)

    def test_no_fallback_cases(self):
        cases = dict(
            jm_only_v34=self.chain(modulations=V8_MOD_V34),
            not_v34=self.chain(kind="v32"),
            pcm_role=self.chain(pcm=True),
            not_a_training_failure=self.chain(failed=False),
            v8_incomplete=self.chain(status=1))
        for name, c in cases.items():
            with self.subTest(name):
                self.assertIsNone(_fallback_menu(c))
        with self.subTest("connected"):
            from modem_dce import OnlineAudioSession
            self.assertIsNone(OnlineAudioSession.fallback_menu(
                SimpleNamespace(_v22=self.chain(), negotiation_complete=True)))


def pcm(values):
    return struct.pack("<160h", *[int(max(-32768, min(32767, v))) for v in values])


class WatchdogBoundaryTests(unittest.TestCase):
    """Codex 1284: the session's 45 s no-progress watchdog can end a silent V.34 start-up before the engine's own
    90 s SETUP_TIMEOUT types it. That stall after a completed V.8 is the same evidence; S7 never is."""

    def chain(self, **engine):
        state = dict(_phase="p2", reached_data=False, training_failed=False)
        state.update(engine)
        return SimpleNamespace(kind="v34", engine=SimpleNamespace(**state), allow=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22,
                               v8_result=dict(status=2, modulations=V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22,
                                              pcm_negotiated=False))

    def test_no_progress_stall_of_a_v34_start_up_falls_back(self):
        self.assertEqual(_fallback_menu(self.chain(), _connect_timeout_kind="no-progress"), V8_MOD_V32 | V8_MOD_V22)

    def test_s7_never_falls_back(self):
        self.assertIsNone(_fallback_menu(self.chain(), _connect_timeout_kind="s7"))

    def test_a_stall_after_data_or_outside_the_start_up_does_not(self):
        for name, chain in (("reached data", self.chain(reached_data=True)),
                            ("still in V.8", self.chain(_phase="v8")),
                            ("failed for another reason", self.chain(_phase="failed"))):
            with self.subTest(name):
                self.assertIsNone(_fallback_menu(chain, _connect_timeout_kind="no-progress"))

    def test_remote_hangup_after_a_phase4_stall_falls_back(self):
        from modem_dce import OnlineAudioSession
        session = SimpleNamespace(_v22=self.chain(p4_stall_seen=True), negotiation_complete=False)
        self.assertEqual(OnlineAudioSession.fallback_menu(session, remote_hangup=True), V8_MOD_V32 | V8_MOD_V22)
        self.assertIsNone(OnlineAudioSession.fallback_menu(session))          # the hangup itself is the evidence

    def test_remote_hangup_without_a_phase4_stall_does_not(self):
        from modem_dce import OnlineAudioSession
        for name, chain in (("no stall", self.chain()),
                            ("after data", self.chain(p4_stall_seen=True, reached_data=True))):
            with self.subTest(name):
                session = SimpleNamespace(_v22=chain, negotiation_complete=False)
                self.assertIsNone(OnlineAudioSession.fallback_menu(session, remote_hangup=True))

    def test_a_stall_before_v8_completed_does_not(self):
        chain = self.chain()
        chain.kind = "v8"
        self.assertIsNone(_fallback_menu(chain, _connect_timeout_kind="no-progress"))


class PairedPhase4NoMpTests(unittest.TestCase):
    def test_answerer_that_never_sends_mp_yields_a_v32_v22_fallback_menu(self):
        """An answerer whose JM offers V.34, V.32bis and V.22bis, but whose Phase 4 sends TRN and then no MP (Wizard's
        Rainbow and Neo-Vintage, 2026-12-08): the caller's V.34 start-up ends as a typed training failure, and the
        fallback menu is V.32bis and V.22bis."""
        allow = V8_MOD_V34 | V8_MOD_V32 | V8_MOD_V22

        def no_mp(self, qam):
            qam.fill = None                                   # TRN, then nothing decodable

        with patch.dict(os.environ, {"V34_CALLER_RETRAIN": "1", "V34_ANSWERER_RETRAIN": "1"}), \
                patch.object(V34Answerer, "_fill_mp", no_mp):
            a, b = V8Chain(True, allow=allow), V8Chain(False, allow=allow)
            try:
                to_a, to_b = [0] * 40, [0] * 40
                for _ in range(180 * 50):
                    sa, sb = a.tx_samples(160), b.tx_samples(160)
                    to_a += sb
                    to_b += sa
                    pa, pb = to_a[:160], to_b[:160]
                    del to_a[:160], to_b[:160]
                    a.feed_pcm(pcm(pa))
                    b.feed_pcm(pcm(pb))
                    if getattr(a.engine, "_phase", None) == "failed":
                        break
                engine = a.engine
                self.assertEqual(a.kind, "v34")
                self.assertEqual(getattr(engine, "_phase", None), "failed", engine.events[-8:] if engine else None)
                self.assertTrue(engine.training_failed, (engine.failure_kind, engine.events[-6:]))
                # Silence after TRN ends the start-up by its own bound; a far end still sending non-MP symbols (live)
                # ends it as phase4-no-mp. Either way it is a typed training failure, which is what the menu needs.
                self.assertIn(engine.failure_kind, V34Modem.TRAINING_FAILURE_KINDS)
                self.assertEqual(a.v8_result["status"], 2)
                self.assertEqual(_fallback_menu(a), V8_MOD_V32 | V8_MOD_V22)
            finally:
                a.close()
                b.close()


if __name__ == "__main__":
    unittest.main()
