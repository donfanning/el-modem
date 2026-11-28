"""A connected rate change (V.34 11.6) in the middle of LAPM traffic: MP/B1 run on the live equalizer, inheriting its
data-mode timing detector and carrier gains (v34_rate_live), and the payload must still arrive exactly."""
import os
import struct
import unittest

import numpy as np


class RateChangeMidTransferTests(unittest.TestCase):
    def run_pair(self, who: str, cap: int):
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

        for _ in range(40 * 50):
            ctx = np.array(caller.tx_samples(160), dtype=float)
            atx = np.array(answerer.tx_samples(160), dtype=float)
            ctx += rng.normal(0, 30, 160)
            atx += rng.normal(0, 30, 160)
            got_up.extend(answerer.feed_pcm(pcm(ctx)))
            got_down.extend(caller.feed_pcm(pcm(atx)))
            for name, m, calling in (("c", caller, True), ("a", answerer, False)):
                if m.connected and name not in started:
                    started.add(name)
                    m.start_v42(calling_party=calling, rate=m.bit_rate, frame_size=128, detect=False)
            if not fed and caller.v42_mode == answerer.v42_mode == "lapm":
                fed = True
                caller.feed_bytes(up)
                answerer.feed_bytes(down)
            if fed and not asked and len(got_up) > 1000 and len(got_down) > 1000:
                (caller if who == "c" else answerer).request_rate_change(cap)
                asked = True
            if caller.state == "failed" or answerer.state == "failed":
                break
            if asked and bytes(got_up) == up and bytes(got_down) == down:
                break
        self.assertTrue(asked, "the link never carried enough data to ask for a rate change")
        for m in (caller, answerer):
            self.assertTrue(any(f"connected rate changed: tx={cap} rx={cap}" in t for _, t in m.events),
                            [t for _, t in m.events][-8:])
        self.assertEqual(bytes(got_up), up)
        self.assertEqual(bytes(got_down), down)

    def test_caller_initiated_change_keeps_the_payload_exact(self):
        self.run_pair("c", 24000)

    def test_answerer_initiated_change_keeps_the_payload_exact(self):
        self.run_pair("a", 24000)


class ExchangeOfferFollowsMeasurementTests(unittest.TestCase):
    """A connected exchange restates our receive capability from the latest B1, undoing an early TRN cap."""

    def offer(self, *, ceiling, nmse, current=11, role="call"):
        from types import SimpleNamespace
        from v34_rate_live import ConnectedRate
        events = []
        e = SimpleNamespace(_trn_cap_ceiling=ceiling, rx_qualification={"held_out_nmse": nmse},
                            negotiated=SimpleNamespace(rx=SimpleNamespace(baud=3428.5714285714284)),
                            _ev=events.append)
        c = ConnectedRate.__new__(ConnectedRate)
        c.engine, c.role = e, role
        key = "max_a2c" if role == "call" else "max_c2a"
        local = {"max_a2c": current, "max_c2a": current}
        c._raise_to_measured(local)
        return local[key], events

    def test_a_clean_b1_lifts_an_early_trn_cap(self):
        self.assertEqual(self.offer(ceiling=14, nmse=0.00037)[0], 14)          # Astound: held at 26400 before
        self.assertEqual(self.offer(ceiling=14, nmse=0.00037, role="answer")[0], 14)

    def test_never_above_the_uncapped_offer(self):
        self.assertEqual(self.offer(ceiling=12, nmse=0.00037)[0], 12)

    def test_a_poor_b1_does_not_raise_and_nothing_without_a_cap(self):
        self.assertEqual(self.offer(ceiling=14, nmse=0.02)[0], 11)
        self.assertEqual(self.offer(ceiling=None, nmse=0.00037)[0], 11)


if __name__ == "__main__":
    unittest.main()
