"""A connected rate change (V.34 11.6) in the middle of LAPM traffic: MP/B1 run on the live equalizer, inheriting its
data-mode timing detector and carrier gains (v34_rate_live), and the payload must still arrive exactly."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import os
import struct
import sys
import math
import unittest
from unittest import mock

import numpy as np


class RateChangeMidTransferTests(unittest.TestCase):
    def run_pair(self, who: str, cap: int, click=False, sender=lambda send: send, pairs=False, retrain=False):
        env = {"V34_CONNECTED_RATE": "1", "V34_TIMING_MODE": "data-gradient"}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                                 for k, v in saved.items()])
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        from v8 import V8_PROTOCOL_LAPM_V42

        caller = V34Modem(data_rate=33600, v8_protocols=V8_PROTOCOL_LAPM_V42)
        answerer = V34AnswerModem(data_rate=33600, v8_protocols=V8_PROTOCOL_LAPM_V42)
        up = bytes((i * 73 + 19) & 0xFF for i in range(3000))
        down = bytes((i * 151 + 7) & 0xFF for i in range(3000))
        got_up, got_down = bytearray(), bytearray()
        rng = np.random.default_rng(5)
        started, fed, asked = set(), False, False

        def pcm(x):
            return struct.pack("<160h", *np.clip(np.round(x), -32768, 32767).astype(int))

        ahead, together = {caller: [], answerer: []}, {caller: 0, answerer: 0}
        waits, joined = {caller: b"", answerer: b""}, {caller: 0, answerer: 0}

        def hear(m, packet):
            waits[m] += packet
            if pairs and len(waits[m]) == 320 and m.hears_in_pairs():
                return b""                                        # with the next one
            packet, waits[m] = waits[m], b""
            joined[m] += len(packet) == 640
            return m.feed_pcm(packet)

        def frame(m):
            if not ahead[m]:
                two = pairs and m.sends_in_pairs()
                made = m.tx_samples(320 if two else 160)
                ahead[m] = [made[at:at + 160] for at in range(0, len(made), 160)]
                together[m] += two
            return ahead[m].pop(0)

        caller_sends, answerer_sends = (lambda m=m: frame(m) for m in (caller, answerer))
        for _ in range(40 * 50):
            ctx, atx = np.array(caller_sends(), dtype=float), np.array(answerer_sends(), dtype=float)
            caller_sends, answerer_sends = (sender(lambda m=m: frame(m)) for m in (caller, answerer))
            ctx += rng.normal(0, 30, 160)
            atx += rng.normal(0, 30, 160)
            if click:                                                # on the B1 the caller receives
                rate = getattr(caller.caller, "_connected_rate", None)
                if getattr(rate, "phase", None) == "b1":
                    atx[40:44] += 9000 * np.array([1, -1, 1, -1])
                    click = False
            got_up.extend(hear(answerer, pcm(ctx)))
            got_down.extend(hear(caller, pcm(atx)))
            for name, m, calling in (("c", caller, True), ("a", answerer, False)):
                if m.connected and name not in started:
                    started.add(name)
                    m.start_v42(calling_party=calling, rate=m.bit_rate, frame_size=128, detect=False)
            if not fed and caller.v42_mode == answerer.v42_mode == "lapm":
                fed = True
                caller.feed_bytes(up)
                answerer.feed_bytes(down)
            if fed and not asked and len(got_up) > 1000 and len(got_down) > 1000:
                m = caller if who == "c" else answerer
                m.request_retrain("test") if retrain else m.request_rate_change(cap)
                asked = True
            if caller.state == "failed" or answerer.state == "failed":
                break
            if asked and bytes(got_up) == up and bytes(got_down) == down:
                break
        self.assertTrue(asked, "the link never carried enough data to ask for a rate change")
        for m in (caller, answerer):
            self.assertTrue(any(("retrain complete" if retrain else f"connected rate changed: tx={cap} rx={cap}") in t
                                for _, t in m.events), [t for _, t in m.events][-8:])
            for count in together[m], joined[m]:
                self.assertTrue(count > 10 if pairs else not count, count)
        self.assertEqual(bytes(got_up), up)
        self.assertEqual(bytes(got_down), down)
        return caller, answerer

    def test_caller_initiated_change_keeps_the_payload_exact(self):
        self.run_pair("c", 24000)

    def test_two_packets_in_one_step_lose_nothing_around_a_change_or_a_retrain(self):
        for who in "ca":
            for retrain in (False, True):
                with self.subTest(who, retrain=retrain):
                    caller, answerer = self.run_pair(who, 24000, pairs=True, retrain=retrain)
                    self.assertEqual((caller._retrains, answerer._retrains), (int(retrain),) * 2)

    def test_a_click_on_b1_costs_no_retrain(self):
        caller, answerer = self.run_pair("c", 24000, click=True)
        q = caller.caller._connected_rate.completed[0]["qualification"]
        self.assertTrue(q.get("started_with_errors"), q["bit_errors"])
        self.assertEqual((caller._retrains, answerer._retrains), (0, 0))

    def test_answerer_initiated_change_keeps_the_payload_exact(self):
        self.run_pair("a", 24000)

    def test_the_sender_never_waits_for_the_receiver_s_work(self):
        """As in a call: a thread of its own takes each packet while the receiver works on the last one. The receiver
        held the transmit lock over its whole share of an exchange, and packets left up to 43 ms late (Level 29,
        2026-12-24)."""
        import v34_receive
        from v34_rate_live import ConnectedRate
        from v34_rx import SymbolEq
        locks, worked = [], set()

        def without_the_lock(owner, name):
            real = getattr(owner, name)

            def call(*args, **kwargs):
                if any(lock._is_owned() for lock in locks):
                    worked.add(name)
                return real(*args, **kwargs)
            return mock.patch.object(owner, name, call)
        real_init = ConnectedRate.__init__

        def init(rate, engine, role):
            locks.append(engine._tx_lock)
            real_init(rate, engine, role)
        interval = sys.getswitchinterval()
        self.addCleanup(sys.setswitchinterval, interval)
        sys.setswitchinterval(1e-5)                          # hand over as often as possible
        with ThreadPoolExecutor(2) as threads, contextlib.ExitStack() as patches:
            patches.enter_context(mock.patch.object(ConnectedRate, '__init__', init))
            for owner, name in ((ConnectedRate, '_boundary'), (ConnectedRate, '_enter_mp'), (SymbolEq, "step"),
                                (v34_receive, 'initialize')):
                patches.enter_context(without_the_lock(owner, name))
            self.run_pair("c", 24000, sender=lambda send: threads.submit(send).result)
        self.assertEqual(len(locks), 2)
        self.assertEqual(worked, set())


class ExchangeOfferFollowsMeasurementTests(unittest.TestCase):
    """A connected exchange restates our receive capability: the rate in use, or what the line was measured to carry."""

    def offer(self, *, ceiling, nmse, current=11, role="call", receiving=None, named=False, asked=0, **state):
        from types import SimpleNamespace
        from v34_rate_live import ConnectedRate
        events = []
        e = SimpleNamespace(_data_rate_initial=(ceiling or 0) * 2400, rx_qualification={"held_out_nmse": nmse},
                            negotiated=SimpleNamespace(rx=SimpleNamespace(
                                baud=3428.5714285714284, rate=current * 2400 if receiving is None else receiving)),
                            _ev=events.append, **state)
        c = ConnectedRate.__new__(ConnectedRate)
        c.engine, c.role = e, role
        key = "max_a2c" if role == "call" else "max_c2a"
        local = {"max_a2c": current, "max_c2a": current}
        c._offer_measured(local, named, asked)
        return local[key], events

    def test_a_clean_b1_lifts_an_early_trn_cap(self):
        self.assertEqual(self.offer(ceiling=14, nmse=0.00037)[0], 14)          # Astound: held at 26400 before
        self.assertEqual(self.offer(ceiling=14, nmse=0.00037, role="answer")[0], 14)

    def test_data_mode_replaces_the_one_short_b1(self):
        from v34_rate_live import DataMeasure
        # Level 29 2026-12-23: B1 read .000555 (33600), data mode up to .00069 (31200); 33600 failed
        data = dict(ceiling=14, nmse=0.000555, current=12)
        self.assertEqual(self.offer(**data)[0], 14)
        self.assertEqual(self.offer(**data, _data_measure=DataMeasure(0.00069, False))[0], 13)
        self.assertEqual(self.offer(**data, _data_measure=DataMeasure(0.00069, False), _b1_shortfall=1.5)[0], 12)
        self.assertEqual(self.offer(**data, _data_measure=DataMeasure(0.0004, True))[0], 12)      # damaged frames
        self.assertEqual(self.offer(**data, _data_measure=DataMeasure(math.inf, False))[0], 12)
        # and a line that recovered since its B1 climbs back
        self.assertEqual(self.offer(ceiling=14, nmse=0.02, _data_measure=DataMeasure(0.0004, False))[0], 14)

    def test_no_raise_without_a_retrain_to_pay_for_its_failure(self):
        self.assertEqual(self.offer(ceiling=14, nmse=0.00037, _retrain_left=lambda: False)[0], 11)
        self.assertEqual(self.offer(ceiling=14, nmse=0.00037, _retrain_left=lambda: True)[0], 14)

    def test_the_rate_in_use_needs_no_evidence(self):
        # TRN had capped the offer at 24000, an exchange raised it to 33600, and now the line loses frames: the step
        # down to 31200 has to fit in the offer
        from v34_negotiation import directional_offer, offer
        from v34_rate_live import DataMeasure
        for state in (dict(_data_measure=DataMeasure(0.0009, True)), dict(_retrain_left=lambda: False),
                      dict(_data_measure=DataMeasure(math.inf, False))):
            units, _ = self.offer(ceiling=14, nmse=0.0009, current=10, receiving=33600, **state)
            self.assertEqual(units, 14, state)
            directional_offer(dict(offer(33600), max_a2c=units), "call", (24000, 31200))

    def test_an_offer_from_before_the_call_is_no_evidence(self):
        # nothing had capped our 33600, the line carries 28800, and the far end asks for an exchange
        from v34_rate_live import DataMeasure, NOT_MEASURED
        data = dict(ceiling=None, current=14, receiving=28800)
        for role in ("call", "answer"):
            for state in (dict(_retrain_left=lambda: False), dict(_data_measure=DataMeasure(.0004, True)),
                          dict(_data_measure=DataMeasure(.0004, False), _b1_shortfall=3.),
                          dict(_data_measure=NOT_MEASURED)):
                units, events = self.offer(**data, nmse=.0004, role=role, **state)
                self.assertEqual(units, 12, (role, state))
                self.assertEqual(len(events), 1)
                self.assertEqual(self.offer(**data, nmse=.0004, role=role, named=True, **state)[0], 14)
            self.assertEqual(self.offer(**data, nmse=.0009, role=role)[0], 13)                  # B1 says 31200
            self.assertEqual(self.offer(**data, nmse=.02, role=role)[0], 12)
            self.assertEqual(self.offer(**data, nmse=.02, role=role, _data_measure=DataMeasure(.0004, False))[0], 14)
        # data_rate is our transmit rate once connected; it does not hold the receive offer down
        self.assertEqual(self.offer(**data, nmse=.0004, data_rate=24000)[0], 14)

    def test_the_far_end_cannot_take_what_was_not_measured(self):
        from types import SimpleNamespace
        from v34_negotiation import offer, resolve
        from v34_rate_live import ConnectedRate, DataMeasure
        baud = 24000 / 7
        for role in ("call", "answer"):
            for rates, retrain, measure, rate in (
                    (None, False, DataMeasure(.0004, False), 28800), (None, True, DataMeasure(.0004, True), 28800),
                    (None, True, DataMeasure(.0004, False), 33600), ((24000, 26400), False, None, 26400)):
                active = dict(offer(33600), **(dict(max_c2a=10, max_a2c=12) if role == "call"
                                               else dict(max_c2a=12, max_a2c=10)))
                peer = offer(33600)
                e = SimpleNamespace(_local_mp=offer(33600), mp_ans=peer, mp_call=peer, rtd_samples=0, _ev=lambda _: None,
                                    negotiated=resolve(active, peer, role, baud, baud, 1959., 1829.),
                                    rx_qualification={"held_out_nmse": .0004}, _data_measure=measure, _retrain_left=lambda: retrain,
                                    _qam=SimpleNamespace(baud=baud, fc=1959., power=1., rendered_chunks=0, samples_per_chunk=1, buf=[]))
                self.assertEqual(e.negotiated.rx.rate, 28800)
                c = ConnectedRate.__new__(ConnectedRate)
                c.engine, c.role = e, role
                c._start(rates is not None, rates=rates)
                new = resolve(c.exchange.local, c.exchange.previous_peer, role, *c.exchange.params)
                self.assertEqual(new.rx.rate, rate, (role, rates, retrain))
                self.assertEqual(e._local_mp, offer(33600))                                     # still what we can do

    def test_never_above_the_uncapped_offer(self):
        self.assertEqual(self.offer(ceiling=12, nmse=0.00037)[0], 12)

    def test_a_poor_b1_does_not_raise_and_nothing_without_a_cap(self):
        self.assertEqual(self.offer(ceiling=14, nmse=0.02)[0], 11)
        self.assertEqual(self.offer(ceiling=None, nmse=0.00037)[0], 11)

    def test_our_own_request_fits_in_the_offer(self):
        # Level 29, 2026-12-24: the TRN had capped us at 31200, an exchange raised us to 33600, damaged frames took us
        # back down, and the way up again was refused as outside the original offer
        from v34_rate_live import DataMeasure
        state = dict(nmse=.0004, current=11, receiving=31200, named=True, _data_measure=DataMeasure(.0003, True))
        for role in ("call", "answer"):
            self.assertEqual(self.offer(ceiling=14, role=role, asked=33600, **state)[0], 14)
            self.assertEqual(self.offer(ceiling=14, role=role, asked=28800, **state)[0], 13)      # what we receive at now
            self.assertEqual(self.offer(ceiling=13, role=role, asked=33600, **state)[0], 13)      # never above the configured

    def test_both_roles_know_what_they_were_configured_for(self):
        from v34_ans import V34Answerer
        from v34_call import V34Caller
        from v34_rate_live import receive_ceiling
        for core in (V34Caller(data_rate=31200), V34Answerer(data_rate=31200)):
            core.data_rate = 24000                              # connected: the rate we transmit at
            self.assertEqual(receive_ceiling(core, 11), 13)


class ShortfallTests(unittest.TestCase):
    """How much worse the B1 after an exchange read than the data mode before it is kept for the next one."""

    def after(self, b1, data=.0005, damaged=False, concealed=(), known=1.):
        from types import SimpleNamespace
        from v34_rate_live import ConnectedRate, DataMeasure
        c = ConnectedRate.__new__(ConnectedRate)
        c.engine = SimpleNamespace(rx_qualification={"held_out_nmse": b1}, _b1_shortfall=known, _concealed=concealed)
        c._before = None if data is None else DataMeasure(data, damaged), 8000
        c._learn_shortfall()
        return c.engine._b1_shortfall

    def test_the_latest_exchange_counts(self):
        self.assertAlmostEqual(self.after(.00105), 2.1)
        self.assertAlmostEqual(self.after(.0006, known=2.1), 1.2)
        self.assertEqual(self.after(.0004, known=2.1), 1.)              # better than data mode: nothing to hold back

    def test_nothing_is_learned_without_both_readings_or_over_lost_audio(self):
        for b1, data in ((None, .0005), (.00105, None), (math.nan, .0005), (.00105, math.inf), (.00105, 0.)):
            self.assertEqual(self.after(b1, data=data, known=1.7), 1.7)
        self.assertEqual(self.after(.08, concealed=[(9000, 160)], known=1.7), 1.7)
        self.assertAlmostEqual(self.after(.00105, concealed=[(7000, 160)]), 2.1)           # before the exchange

    def test_a_retrain_keeps_it(self):
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        for modem, core in ((V34Modem(data_rate=33600), "caller"), (V34AnswerModem(data_rate=33600), "answerer")):
            getattr(modem, core)._b1_shortfall = 1.8
            new = modem._new_caller() if core == "caller" else modem._new_answerer()
            self.assertEqual(new._b1_shortfall, 1.8)
            self.assertTrue(new._retrain_left())
            while modem._ladder.admit_retrain("test") is not None:
                pass
            self.assertFalse(new._retrain_left())


if __name__ == "__main__":
    unittest.main()
