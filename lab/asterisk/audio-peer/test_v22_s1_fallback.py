import os
import unittest

import numpy as np

import v22


def duplex(caller, answerer, seconds, hook=None):
    for blk in range(int(seconds * 50)):
        c = caller.tx_samples(160)
        a = answerer.tx_samples(160)
        answerer.feed_pcm(np.asarray(c, dtype="<i2").tobytes())
        caller.feed_pcm(np.asarray(a, dtype="<i2").tobytes())
        if hook:
            hook(blk)


class S1FallbackTests(unittest.TestCase):
    def pair(self):
        # The plain V.22 profile run at 2400 (no §6.4/§6.6) with the 1200 floor the chain passes: these tests are about
        # the fallback, which a 2400 floor (the profile's default min_rate) refuses as RATE_BELOW_MINIMUM.
        caller, answerer = v22.V22Modem(True, 2400, min_rate=1200), v22.V22Modem(False, 2400, min_rate=1200)
        duplex(caller, answerer, 4)
        self.assertTrue(caller.connected and answerer.connected)
        self.assertEqual(caller.bit_rate, 2400)
        return caller, answerer

    def restart_handshake(self, answerer):
        """What NIST ACTS does: 100 ms of S1 (alternating 00/11), then scrambled ones again."""
        answerer._set_tx("s1")
        answerer._at(100, lambda: answerer._set_tx("scr1", 2400))

    def test_a_normal_2400_link_does_not_fall_back(self):
        caller, answerer = self.pair()
        duplex(caller, answerer, 6)
        self.assertEqual(caller.bit_rate, 2400)
        self.assertNotIn("RATE_FALLBACK_1200", [e[0] for e in caller.events])

    def test_repeated_s1_after_the_lock_drops_the_caller_to_1200(self):
        caller, answerer = self.pair()
        os.environ["V22_S1_FALLBACK"] = "inplace"
        self.addCleanup(os.environ.pop, "V22_S1_FALLBACK", None)
        self.restart_handshake(answerer)
        duplex(caller, answerer, 2)
        self.assertIn("RATE_FALLBACK_1200", [e[0] for e in caller.events])
        self.assertEqual(caller.bit_rate, 1200)
        self.assertIsNone(caller._qam_from)                  # receive decisions are 4-phase again
        self.assertEqual((caller._tx_mode, caller._tx_rate_now), ("data", 1200))   # 765 ms of scrambled ones, then data

    def test_default_is_a_cold_restart_that_completes_at_1200_with_a_fresh_answerer(self):
        caller, answerer = self.pair()
        self.restart_handshake(answerer)
        duplex(caller, answerer, 1)                          # S1 seen, the caller goes quiet
        self.assertIn("RATE_RESTART_1200", [e[0] for e in caller.events])
        self.assertEqual((caller._state, caller._tx_mode, caller.bit_rate, caller.target_rate), ("wait", "silence", 1200, 1200))
        self.assertTrue(caller.connected)                     # the host sees no carrier loss
        fresh = v22.V22Modem(False, 1200)                     # the answerer starts over (USB1 again)
        got_a, got_c = bytearray(), bytearray()
        for blk in range(int(12 * 50)):
            c, a = caller.tx_samples(160), fresh.tx_samples(160)
            got_a += fresh.feed_pcm(np.asarray(c, dtype="<i2").tobytes())
            got_c += caller.feed_pcm(np.asarray(a, dtype="<i2").tobytes())
            if blk == 400:
                caller.feed_bytes(b"hello from the caller\r\n")
                fresh.feed_bytes(b"hello from the answerer\r\n")
        self.assertEqual(caller.bit_rate, 1200)
        self.assertGreaterEqual([e[0] for e in caller.events].count("TRAINING_SUCCEEDED"), 2)
        self.assertEqual(bytes(got_a)[-23:], b"hello from the caller\r\n")
        self.assertEqual(bytes(got_c)[-25:], b"hello from the answerer\r\n")

    def test_the_fallback_can_be_disabled(self):
        caller, answerer = self.pair()
        old = os.environ.get("V22_S1_FALLBACK")
        os.environ["V22_S1_FALLBACK"] = "0"
        try:
            self.restart_handshake(answerer)
            duplex(caller, answerer, 2)
        finally:
            os.environ.pop("V22_S1_FALLBACK", None) if old is None else os.environ.__setitem__("V22_S1_FALLBACK", old)
        self.assertEqual(caller.bit_rate, 2400)
        self.assertNotIn("RATE_FALLBACK_1200", [e[0] for e in caller.events])

    def test_the_answerer_never_falls_back(self):
        caller, answerer = self.pair()
        caller._set_tx("s1")
        caller._at(100, lambda: caller._set_tx("scr1", 2400))
        duplex(caller, answerer, 2)
        self.assertNotIn("RATE_FALLBACK_1200", [e[0] for e in answerer.events])


class V22bisFarEndRetrainTests(unittest.TestCase):
    """A V.22bis answerer that asks for a §6.4 retrain (S1 while connected at 2400) is answered with a retrain, not a
    restart. Borderline BBS (2026-12-08) asked once, right after our 2400 start; Heights BBS (2026-12-09) and NIST ACTS
    (2026-10) repeated S1 every 2.1 s, as §6.4 tells a requester that hears no S1 back."""

    def pair(self):
        caller = v22.V22Modem(True, 2400, min_rate=1200, profile="v22bis")
        answerer = v22.V22Modem(False, 2400, min_rate=1200, profile="v22bis")
        duplex(caller, answerer, 4)
        self.assertTrue(caller.connected and answerer.connected)
        return caller, answerer

    def test_the_caller_answers_a_far_end_retrain_at_2400(self):
        caller, answerer = self.pair()
        seen = len(caller.events)
        answerer._start_retrain()
        duplex(caller, answerer, 3)
        names = [e[0] for e in caller.events[seen:]]
        self.assertEqual(names, ["RETRAIN_STARTED", "RETRAIN_SUCCEEDED"])
        self.assertEqual((caller.bit_rate, caller._state, caller.target_rate), (2400, "bis", 2400))
        self.assertIn(("RETRAIN_SUCCEEDED", 2400), answerer.events)

    def test_data_after_the_far_end_retrain_arrives_intact_and_nothing_leaks_during_it(self):
        caller, answerer = self.pair()
        got = bytearray()
        answerer._start_retrain()
        for blk in range(int(4 * 50)):
            c, a = caller.tx_samples(160), answerer.tx_samples(160)
            answerer.feed_pcm(np.asarray(c, dtype="<i2").tobytes())
            got += caller.feed_pcm(np.asarray(a, dtype="<i2").tobytes())
            if blk == 150:
                answerer.feed_bytes(b"after the retrain\r\n")
        self.assertEqual(bytes(got), b"after the retrain\r\n")


class UnheardTests(unittest.TestCase):
    """A far end that we read and that reads nothing of ours answers no question of V.42: only a new training helps it."""

    def call(self):
        modems = [v22.V22Modem(calling, 2400, min_rate=1200, profile="v22bis") for calling in (True, False)]
        duplex(*modems, 4)
        for modem in modems:
            modem.start_v42(calling_party=modem.calling)
        duplex(*modems, 4)
        self.assertEqual([modem.v42_mode for modem in modems], ["lapm", "lapm"])
        return modems

    def deafen(self, modem):
        for name in ("v42_rx_bits", "v42_rx_groups"):
            setattr(modem, name, lambda *_: b"")
        modem.v42_rx_run = lambda bits, start, group: (len(bits) - start, b"")
        modem.v42_unheard = lambda: None

    def test_it_trains_again_and_the_data_goes_on(self):
        for deaf in (0, 1):
            with self.subTest(deaf=deaf):
                modems = self.call()
                there, here = modems[deaf], modems[1 - deaf]
                self.deafen(there)
                here.feed_bytes(b"all of it")
                duplex(*modems, 30, lambda _: there._state == "retrain" and [
                    there.__dict__.pop(name, None) for name in ("v42_rx_bits", "v42_rx_groups", "v42_rx_run")])
                self.assertEqual([name for name, _ in here.events].count("RETRAIN_UNHEARD"), 1)
                self.assertIn(("RETRAIN_SUCCEEDED", 2400), here.events)
                self.assertEqual(there._v42.stats["bytes_in"], len(b"all of it"))

    def test_one_that_does_not_even_hear_the_request_ends_the_call(self):
        # The training began again every 2 s for ever, and V.42, which counts bits of data, never gave up.
        for deaf in (0, 1):
            with self.subTest(deaf=deaf):
                modems = self.call()
                there, here = modems[deaf], modems[1 - deaf]
                there.feed_pcm = lambda pcm: b""
                here.feed_bytes(b"nobody reads this")
                duplex(*modems, 75)
                self.assertEqual(here.events[-1][0], "RETRAIN_FAILED")
                self.assertEqual(here.state, "failed")
                self.assertEqual(here.events.count(("RETRAIN_STARTED", 2400)), 1)

    def test_nor_does_any_other_way_to_ask_go_on_for_ever(self):
        """A far end that asks itself, every second or as an El-Modem that wants 1200, and hears no answer; and our
        step-down that it does not hear."""
        for deaf in (0, 1):
            for way in ("it asks", "it asks for 1200", "step down"):
                with self.subTest(deaf=deaf, way=way):
                    modems = self.call()
                    there, here = modems[deaf], modems[1 - deaf]
                    there.feed_pcm = lambda pcm: b""
                    if way == "it asks for 1200":
                        there.request_rate_change(1200)
                    else:
                        here._start_retrain(asked=True)
                    if way == "step down":
                        duplex(*modems, 1)
                        here._begin_rate_change(1200)

                    def ask(block):
                        if way == "it asks" and block % 50 in (0, 5):
                            there._set_tx("scr1" if block % 50 else "s1", 1200)
                    duplex(*modems, 44, ask)
                    self.assertEqual((here.state, here.connected), ("", True))
                    duplex(*modems, 5, ask)
                    self.assertFalse(here.connected)
                    self.assertEqual((here.state, here.events[-1][0]), ("failed", "RETRAIN_FAILED"))
                    duplex(*modems, 10, ask)
                    self.assertEqual(here.state, "failed")

    def test_a_call_that_carries_data_between_many_trainings_goes_on(self):
        for kind in ("lapm", "idle", "mnp", "off"):
            with self.subTest(kind):
                modems = [v22.V22Modem(calling, 2400, min_rate=1200, profile="v22bis") for calling in (True, False)]
                duplex(*modems, 4)
                if kind != "off":
                    for modem in modems:
                        modem.start_v42(calling_party=modem.calling, **(dict(protocol="mnp") if kind == "mnp" else {}))
                    duplex(*modems, 8)
                    self.assertEqual([modem.v42_mode for modem in modems], ["lapm", "lapm"])
                got, feed = bytearray(), modems[0].feed_pcm
                modems[0].feed_pcm = lambda pcm: got.extend(feed(pcm)) or b""

                def again(block):
                    if block % 130 == 0:
                        modems[1]._start_retrain(asked=True)
                    elif block % 130 == 75 and (kind != "idle" or block > 2900):
                        modems[1].feed_bytes(b"hello")
                duplex(*modems, 60, again)
                self.assertEqual([modem.state for modem in modems], ["", ""])
                self.assertEqual(bytes(got), (1 if kind == "idle" else 23) * b"hello")

    def test_one_that_stays_deaf_is_left_to_v42(self):
        modems = self.call()
        self.deafen(modems[1])
        modems[0].feed_bytes(b"nobody reads this")
        duplex(*modems, 90)
        self.assertEqual([name for name, _ in modems[0].events].count("RETRAIN_UNHEARD"), 2)


class StartAt1200Tests(unittest.TestCase):
    """A start with 2400 on offer where the far end does not go there, or has gone without us (Stellar Darkness,
    2026-12-26: we missed its S1, took it for a 1200 modem, let every S1 it repeated pass and never gave a CONNECT)."""

    def modems(self, caller="v22bis", answerer="v22bis"):
        return [v22.V22Modem(calling, 2400 if profile == "v22bis" else 1200, min_rate=1200, profile=profile)
                for calling, profile in ((True, caller), (False, answerer))]

    def run_losing(self, caller, answerer, seconds, lost=()):
        """``lost``: (who does not hear it, from, to), in seconds."""
        for blk in range(int(seconds * 50)):
            heard = {caller: answerer.tx_samples(160), answerer: caller.tx_samples(160)}
            for modem, samples in heard.items():
                x = np.asarray(samples, dtype="<i2")
                if any(who is modem and start <= blk / 50 < end for who, start, end in lost):
                    x = x * 0
                modem.feed_pcm(x.tobytes())

    def test_a_1200_modem_gets_its_connect_from_either_side(self):
        for profiles in (("v22bis", "v22"), ("v22", "v22bis")):
            with self.subTest(profiles=profiles):
                caller, answerer = self.modems(*profiles)
                self.run_losing(caller, answerer, 3)
                self.assertEqual([m.is_settled() for m in (caller, answerer)], [True, True])
                self.assertEqual([m.bit_rate for m in (caller, answerer)], [1200, 1200])
                self.assertNotIn("RETRAIN_STARTED", [e[0] for e in caller.events + answerer.events])
                caller.feed_bytes(b"to the answerer"), answerer.feed_bytes(b"to the caller")
                got = {caller: b"", answerer: b""}
                for _ in range(50):
                    c, a = caller.tx_samples(160), answerer.tx_samples(160)
                    got[answerer] += answerer.feed_pcm(np.asarray(c, dtype="<i2").tobytes())
                    got[caller] += caller.feed_pcm(np.asarray(a, dtype="<i2").tobytes())
                self.assertEqual((got[caller], got[answerer]), (b"to the caller", b"to the answerer"))

    def test_s1_is_heard_from_any_timing_a_tone_has_left(self):
        for quarter in range(4):
            with self.subTest(quarter=quarter):
                caller, answerer = self.modems()
                moved = False
                for blk in range(3 * 50):
                    c, a = caller.tx_samples(160), answerer.tx_samples(160)
                    if answerer._tx_mode == "s1" and not moved:
                        caller._rb.t_next += quarter * v22.T / 4        # unscrambled ones have no symbol timing to hold on to
                        moved = True
                    answerer.feed_pcm(np.asarray(c, dtype="<i2").tobytes())
                    caller.feed_pcm(np.asarray(a, dtype="<i2").tobytes())
                self.assertTrue(moved and caller.is_settled() and answerer.is_settled())
                self.assertEqual(caller.bit_rate, 2400)
                self.assertNotIn("RETRAIN_STARTED", [e[0] for e in caller.events + answerer.events])

    def test_a_side_alone_at_2400_asks_again(self):
        """The other missed its S1, trained at 1200, and must neither settle there nor pass the next S1 by."""
        caller, answerer = self.modems()
        self.run_losing(caller, answerer, 2, [(caller, 0.74, 0.88)])
        self.assertEqual((caller.connected, caller.bit_rate, caller.is_settled()), (True, 1200, False))
        self.run_losing(caller, answerer, 3)
        self.assertIn("RETRAIN_STARTED", [e[0] for e in answerer.events])
        self.assertEqual([(m.is_settled(), m.bit_rate) for m in (caller, answerer)], [(True, 2400)] * 2)

    def connected_at_1200(self, calling):
        ours = v22.V22Modem(calling, 2400, min_rate=1200, profile="v22bis")
        far = v22.V22Modem(not calling, 1200, min_rate=1200, profile="v22")
        return ours, far

    def heard_by(self, ours, far, blocks, gain=1.0):
        got = b""
        for _ in range(blocks):
            x, y = np.asarray(far.tx_samples(160)) * gain, ours.tx_samples(160)
            far.feed_pcm(np.asarray(y, dtype="<i2").tobytes())
            got += ours.feed_pcm(x.astype("<i2").tobytes())
        return got

    def test_data_that_looks_like_s1_is_data(self):
        """Codex on d70a95c2: these octets leave the scrambler as 12 symbols of S1."""
        for calling, blocks, octets in ((True, 200, "1000780733"), (False, 220, "0200a81c33")):
            with self.subTest(calling=calling):
                ours, far = self.connected_at_1200(calling)
                self.heard_by(ours, far, blocks)
                self.assertTrue(ours.is_settled())
                far.feed_bytes(bytes.fromhex(octets) + b"hello world")
                self.assertEqual(self.heard_by(ours, far, 100), bytes.fromhex(octets) + b"hello world")
                self.assertNotIn("RETRAIN_STARTED", [e[0] for e in ours.events])

    def test_a_step_in_level_does_not_sound_like_2400(self):
        for calling in (True, False):
            for blocks in range(70, 110, 5):
                for gain in (0.1, 0.4, 2.0):
                    with self.subTest(calling=calling, blocks=blocks, gain=gain):
                        ours, far = self.connected_at_1200(calling)
                        self.heard_by(ours, far, blocks)
                        self.heard_by(ours, far, 100, gain)
                        self.assertTrue(ours.is_settled())
                        far.feed_bytes(b"hello world")
                        self.assertEqual(self.heard_by(ours, far, 50, gain), b"hello world")
                        self.assertNotIn("RETRAIN_STARTED", [e[0] for e in ours.events])

    def test_the_first_data_may_look_like_s1_too(self):
        """Codex on 2d1ddd24: sent the moment the far end could, before we were settled."""
        ours, far = self.connected_at_1200(True)
        got = b""
        while not far.dte_transmit_ready:
            got += self.heard_by(ours, far, 1)
        far.feed_bytes(bytes.fromhex("3100f8da33"))
        got += self.heard_by(ours, far, 60)
        far.feed_bytes(b"hello world")
        self.assertEqual(got + self.heard_by(ours, far, 60), bytes.fromhex("3100f8da33") + b"hello world")
        self.assertTrue(ours.is_settled())

    def test_a_swinging_level_does_not_sound_like_2400(self):
        """Codex on 2d1ddd24, 10 Hz between a quarter and all of it: its symbols have every size, but one angle."""
        for low in (0.25, 0.1):
            with self.subTest(low=low):
                ours, far = self.connected_at_1200(True)
                self.heard_by(ours, far, 92)
                for block in range(92, 108):
                    n = np.arange(160) + 160 * block
                    self.heard_by(ours, far, 1, (1 + low) / 2 + (1 - low) / 2 * np.cos(2 * np.pi * 10 * n / 8000))
                self.heard_by(ours, far, 30)
                far.feed_bytes(b"hello world")
                self.assertEqual(self.heard_by(ours, far, 60), b"hello world")
                self.assertTrue(ours.is_settled())
                self.assertNotIn("RETRAIN_STARTED", [e[0] for e in ours.events])

    def test_an_echo_that_passes_does_not_sound_like_2400(self):
        """Codex on e5a882e2: 5 or 10 ms at 0.45 puts 1200 on more points, and on more angles."""
        for calling in (True, False):
            for late in (40, 80):
                with self.subTest(calling=calling, late=late):
                    ours, far = self.connected_at_1200(calling)
                    self.heard_by(ours, far, 70)
                    last, got = np.zeros(160), b""
                    for block in range(120):
                        x, y = np.asarray(far.tx_samples(160), dtype=float), ours.tx_samples(160)
                        echo, last = np.concatenate([last, x])[160 - late:320 - late], x
                        far.feed_pcm(np.asarray(y, dtype="<i2").tobytes())
                        got += ours.feed_pcm((x + 0.45 * echo * (block < 40)).astype("<i2").tobytes())
                        if block == 50:
                            far.feed_bytes(b"hello world")
                    self.assertEqual(got, b"hello world")
                    self.assertTrue(ours.is_settled())
                    self.assertNotIn("RETRAIN_STARTED", [e[0] for e in ours.events])

    def test_a_far_end_that_never_answers_our_s1_keeps_1200(self):
        ours, far = self.connected_at_1200(True)
        self.heard_by(ours, far, 200)
        ours._start_retrain()
        self.heard_by(ours, far, 150)
        self.assertEqual([e[0] for e in ours.events][-2:], ["RETRAIN_ENDED_AT_1200", "TRAINING_SUCCEEDED"])
        self.assertTrue(ours.is_settled())
        far.feed_bytes(b"hello world")
        self.assertEqual(self.heard_by(ours, far, 60), b"hello world")

    def test_a_long_round_trip_is_waited_for(self):
        """1.5 s each way. The second time the caller misses the first S1 as well: one more is asked for, and answered
        before anybody gives up on it (Codex on 6a4f4842: both ends settled, at different rates)."""
        for each_way in (38, 50, 75):
            for lost in (False, True):
                with self.subTest(each_way=each_way, lost=lost):
                    caller, answerer = self.modems()
                    way = {caller: [np.zeros(160)] * each_way, answerer: [np.zeros(160)] * each_way}
                    got = {caller: b"", answerer: b""}
                    for blk in range(18 * 50):              # the end that asks waits for the answer (6.4 b)
                        c, a = np.asarray(caller.tx_samples(160)), np.asarray(answerer.tx_samples(160))
                        way[answerer].append(c)
                        way[caller].append(a * (not (lost and 37 <= blk - 2 * each_way < 44)))
                        for modem in (caller, answerer):
                            got[modem] += modem.feed_pcm(way[modem].pop(0).astype("<i2").tobytes())
                        if blk == 710:
                            self.assertEqual([(m.is_settled(), m.bit_rate) for m in (caller, answerer)], [(True, 2400)] * 2)
                            got = {caller: b"", answerer: b""}
                            caller.feed_bytes(b"hello"), answerer.feed_bytes(b"world")
                    self.assertEqual((got[caller], got[answerer]), (b"world", b"hello"))
                    asked = [[e[0] for e in m.events].count("RETRAIN_STARTED") for m in (caller, answerer)]
                    self.assertEqual(asked, [int(lost)] * 2)


class ChainV22ProfileTests(unittest.TestCase):
    def test_the_chain_runs_2400_as_v22bis_and_lower_rates_as_v22(self):
        from autochain import V8Chain
        chain = V8Chain(True)
        chain._choose("v22")
        self.assertEqual((chain.engine.target_rate, chain.engine.profile), (2400, "v22bis"))
        low = V8Chain(True, v22_rate=1200)
        low._choose("v22")
        self.assertEqual(low.engine.profile, "v22")


class BisSettleHoldTests(unittest.TestCase):
    """Opt-in V22_BIS_SETTLE_S: CONNECT is not allowed before the link has been stable for that long; a handshake restart by
    the answerer inside the hold ends the attempt instead of leaving a stale CONNECT 2400."""

    def setUp(self):
        os.environ["V22_BIS_SETTLE_S"] = "3.5"
        self.addCleanup(os.environ.pop, "V22_BIS_SETTLE_S", None)

    def locked_pair(self):
        caller, answerer = v22.V22Modem(True, 2400, min_rate=1200), v22.V22Modem(False, 2400, min_rate=1200)
        duplex(caller, answerer, 2.5)
        self.assertTrue(caller.connected)
        self.assertEqual(caller.bit_rate, 2400)
        return caller, answerer

    def test_settles_only_after_the_hold(self):
        caller, answerer = self.locked_pair()
        self.assertFalse(caller.is_settled())
        duplex(caller, answerer, 3.0)
        self.assertTrue(caller.is_settled())

    def test_an_s1_restart_inside_the_hold_ends_the_attempt_before_connect(self):
        caller, answerer = self.locked_pair()
        self.assertFalse(caller.is_settled())
        answerer._set_tx("s1")
        answerer._at(100, lambda: answerer._set_tx("scr1", 2400))
        duplex(caller, answerer, 1.5)
        self.assertEqual(caller.state, "failed")
        self.assertIn("BIS_REJECTED", [e[0] for e in caller.events])
        self.assertNotIn("RATE_RESTART_1200", [e[0] for e in caller.events])
        self.assertFalse(caller.is_settled())
        answerer._set_tx("s1")                                      # a second restart must not start a fallback either
        answerer._at(100, lambda: answerer._set_tx("scr1", 2400))
        duplex(caller, answerer, 1.0)
        self.assertNotIn("RATE_RESTART_1200", [e[0] for e in caller.events])

    def test_an_s1_restart_after_the_hold_still_restarts_at_1200(self):
        caller, answerer = self.locked_pair()
        duplex(caller, answerer, 3.0)
        self.assertTrue(caller.is_settled())
        answerer._set_tx("s1")
        answerer._at(100, lambda: answerer._set_tx("scr1", 2400))
        duplex(caller, answerer, 1.5)
        self.assertEqual(caller.state, "")
        self.assertIn("RATE_RESTART_1200", [e[0] for e in caller.events])

    def test_the_chain_forwards_the_failed_state_to_the_dce(self):
        from autochain import V8Chain
        chain = V8Chain(True)
        self.assertEqual(getattr(chain, "state", ""), "")            # no engine yet
        chain._choose("v22")
        self.assertEqual(chain.state, "")
        chain.engine._hold_failed = True
        self.assertEqual(chain.state, "failed")                       # what OnlineAudioSession.failed reads

    def test_without_the_option_nothing_changes(self):
        os.environ.pop("V22_BIS_SETTLE_S")
        caller, answerer = self.locked_pair()
        self.assertTrue(caller.is_settled())                    # settles ~0.1 s after the lock, as before
        self.assertEqual(caller.state, "")


if __name__ == "__main__":
    unittest.main()
