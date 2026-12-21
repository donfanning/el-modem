"""Opt-in capture of the descrambled V.34 receive data bits, exactly as the V.42 layer gets them.

Party Bowl 2026-12-11 (9c1bcfee, Telnyx): ADP recognised, our XID/SABME unanswered, the peer silent 3 s into data. The
per-200-frame ones counts showed flag density but cannot say whether the peer sent frames; this records the bits."""
import os
import struct
import unittest
from types import SimpleNamespace

import numpy as np

import v34_evidence
from v34_evidence import RxBitCapture, rx_data_bits


def unpack(records):
    bits = []
    for r in records:
        d = r["details"]
        bits.extend(np.unpackbits(np.frombuffer(bytes.fromhex(d["hex"]), dtype=np.uint8))[:d["nbits"]].tolist())
    return bits


def core():
    c = SimpleNamespace(rx_t=0, t=0, stage="data", records=[])
    c._v34_event_sink = c.records.append
    return c


class EnvMixin:
    def setenv(self, **env):
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                                 for k, v in saved.items()])


class RxBitCaptureUnitTests(EnvMixin, unittest.TestCase):
    def test_off_by_default_records_nothing(self):
        self.setenv(V34_RX_BIT_CAPTURE_SECONDS="0")
        c = core()
        rx_data_bits(c, {}, [1, 0] * 100)
        self.assertEqual(c.records, [])
        self.assertTrue(c._rx_bit_capture_off)

    def test_without_an_evidence_sink_nothing_is_built(self):
        self.setenv(V34_RX_BIT_CAPTURE_SECONDS="2")
        c = SimpleNamespace(rx_t=0, t=0, _v34_event_sink=None)
        rx_data_bits(c, {}, [1] * 10)
        self.assertIsNone(getattr(c, "_rx_bit_capture", None))

    def test_chunks_round_trip_in_order_and_stop_at_the_budget(self):
        c = core()
        cap = RxBitCapture(c, 0.1)                       # 3360 bits
        rng = np.random.default_rng(3)
        st = {}
        sent = []
        for _ in range(60):
            frame = rng.integers(0, 2, 79).tolist()
            sent.extend(frame)
            cap.add(st, frame)
        got = unpack(c.records)
        self.assertEqual(len(got), 3360)
        self.assertEqual(got, sent[:3360])
        self.assertEqual([r["details"]["first_bit"] for r in c.records],
                         [sum(r2["details"]["nbits"] for r2 in c.records[:i]) for i in range(len(c.records))])
        self.assertTrue(c.records[-1]["details"]["complete"])
        self.assertEqual(sum(r["details"]["ones"] for r in c.records), sum(sent[:3360]))
        self.assertTrue(all(r["event"] == "rx-data-bits" and r["direction"] == "rx" for r in c.records))

    def test_a_new_data_state_is_a_new_epoch_with_its_own_budget(self):
        c = core()
        cap = RxBitCapture(c, 0.1)
        cap.add({"epoch": 0}, [1] * 100)                 # partial chunk, flushed when the epoch changes
        second = {"epoch": 1}
        cap.add(second, [0] * 5000)
        epochs = [(r["details"]["epoch"], r["details"]["first_bit"], r["details"]["nbits"]) for r in c.records]
        self.assertEqual(epochs[0], (0, 0, 100))
        self.assertEqual(sum(n for e, _, n in epochs if e == 1), 3360)


class PairedCaptureTests(EnvMixin, unittest.TestCase):
    def test_captured_bits_are_exactly_what_v42_received(self):
        self.setenv(V34_RX_BIT_CAPTURE_SECONDS="1")
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        from v8 import V8_PROTOCOL_LAPM_V42

        caller = V34Modem(data_rate=33600, v8_protocols=V8_PROTOCOL_LAPM_V42)
        answerer = V34AnswerModem(data_rate=33600, v8_protocols=V8_PROTOCOL_LAPM_V42)
        events, sunk = {"c": [], "a": []}, {"c": [], "a": []}
        for name, m in (("c", caller), ("a", answerer)):
            m.set_v34_event_sink(events[name].append)
        wrapped_cores = set()

        def wrap_sinks():
            # The DSP core is built at V.8 completion; record what it hands the V.42 layer from its first data frame.
            for name, m, attr in (("c", caller, "caller"), ("a", answerer, "answerer")):
                dsp = getattr(m, attr, None)
                if dsp is None or id(dsp) in wrapped_cores:
                    continue
                wrapped_cores.add(id(dsp))
                inner = dsp.bit_sink
                def wrapped(bits, inner=inner, out=sunk[name]):
                    out.extend(bits)
                    inner(bits)
                dsp.bit_sink = wrapped
        up = bytes((i * 73 + 19) & 0xFF for i in range(600))
        got_up = bytearray()
        rng = np.random.default_rng(5)
        started, fed = set(), False

        def pcm(x):
            return struct.pack("<160h", *np.clip(np.round(x), -32768, 32767).astype(int))

        for _ in range(30 * 50):
            ctx = np.array(caller.tx_samples(160), dtype=float) + rng.normal(0, 30, 160)
            atx = np.array(answerer.tx_samples(160), dtype=float) + rng.normal(0, 30, 160)
            wrap_sinks()
            got_up.extend(answerer.feed_pcm(pcm(ctx)))
            caller.feed_pcm(pcm(atx))
            for name, m, calling in (("c", caller, True), ("a", answerer, False)):
                if m.connected and name not in started:
                    started.add(name)
                    m.start_v42(calling_party=calling, rate=m.bit_rate, frame_size=128, detect=False)
            if not fed and caller.v42_mode == answerer.v42_mode == "lapm":
                fed = True
                caller.feed_bytes(up)
            if bytes(got_up) == up and len(sunk["c"]) > 33600 and len(sunk["a"]) > 33600:
                break
        self.assertEqual(bytes(got_up), up)
        for name in ("c", "a"):
            rows = [r for r in events[name] if r["event"] == "rx-data-bits"]
            self.assertTrue(rows, name)
            self.assertEqual({r["details"]["epoch"] for r in rows}, {0})
            got = unpack(rows)
            self.assertEqual(len(got), 33600, name)
            self.assertEqual(got, sunk[name][:33600], name)
            self.assertTrue(rows[-1]["details"]["complete"])
            self.assertEqual(rows[0]["role"], "call" if name == "c" else "answer")


if __name__ == "__main__":
    unittest.main()
