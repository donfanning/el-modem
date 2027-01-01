"""Two real modems, V.8 to verified data, over a path whose delay changes in the middle (300 ms each way, mu-law)."""
import collections
import json
import os
import random
import time
import unittest
from unittest import mock

import numpy as np

import v34_g711
from autochain import V8Chain
from v8 import V8_MOD_V34, V8_PROTOCOL_LAPM_V42
from v90_dce_factory import install_v90_analogue_caller, install_v90_digital_answerer

HERE = os.path.dirname(os.path.abspath(__file__))


class Path:
    """G.711 in, G.711 out later. A positive step repeats the newest audio, a negative one drops it."""

    def __init__(self, delay, steps):
        self.line, self.steps = collections.deque([255] * delay), sorted(steps)
        self.sent = collections.deque(maxlen=4000)

    def carry(self, block, at):
        self.line.extend(block)
        self.sent.extend(block)
        while self.steps and at >= self.steps[0][0]:
            _, step = self.steps.pop(0)
            if step > 0:
                self.line.extend(list(self.sent)[-step:])
            for _ in range(-step):
                self.line.pop()
        return bytes(self.line.popleft() for _ in range(160))


UPSTREAM = {3000: 3, 3200: 4}                   # the INFO1d block of each symbol rate


def modems(v92, upstream=None):
    """``upstream``: the only symbol rate the digital side offers, instead of the best of them all."""
    rates = {} if upstream is None else dict.fromkeys(("lo3000", "hi3000", "lo3200", "hi3200"), 1)
    blocks = ([{}, {}, {}, {}, {}, {"hi_carrier": 0}] if upstream is None
              else [{"max_rate": 14 if i == UPSTREAM[upstream] else 0} for i in range(6)])
    digital = dict(info0d_fields={"rate3429": 1, "v90_3429_upstream": 1, **rates},
                   info1d_fields={"blocks": blocks}, tone_b_peak=900, probe_rms=450,
                   phase3_rate_mask=65535, phase3_enable_lapm=True, v92=v92, v92_pcm_upstream=v92,
                   phase2_l2_echo_window_policy="advance-after-window")
    with open(os.path.join(HERE, "..", "profiles", "v92-pcm-upstream-analogue-caller.json")) as f:
        analogue = json.load(f)
    analogue.update(phase2_late_l2_echo_policy="advance-after-window", v92_pcm_upstream=v92)
    options = [dict(allow=V8_MOD_V34, v90_digital_answerer=digital), dict(allow=V8_MOD_V34, v90_analogue_caller=analogue)]
    install_v90_digital_answerer(options[0], tx_role="answer", law="pcmu")
    install_v90_analogue_caller(options[1], tx_role="originate", law="pcmu")
    return [V8Chain(calling, protocols=V8_PROTOCOL_LAPM_V42, **o) for calling, o in zip((False, True), options)]


DATA_SECONDS = 9


def call(v92, up_by, steps, upstream=None):
    """(when both reported data, retrains, bytes received and whether they are exact, per direction).

    The call ends DATA_SECONDS after both reported data, or at ``up_by`` if they had not."""
    clock = [1000.0]
    with mock.patch.object(time, "monotonic", lambda: clock[0]):
        pair = modems(v92, upstream)
        paths = [Path(2400, [s[1:] for s in steps if s[0] == way]) for way in ("down", "up")]
        rng, sent, got = random.Random(1), [bytearray(), bytearray()], [bytearray(), bytearray()]
        connected = None
        for tick in range(int((up_by + DATA_SECONDS) * 50)):
            at = tick * .02
            if at > (up_by if connected is None else connected + DATA_SECONDS):
                break
            clock[0] = 1000 + at
            blocks = []
            for chain in pair:
                if chain.tx_g711:
                    blocks.append(bytes(chain.tx_g711(160, "pcmu")))
                else:
                    blocks.append(bytes(v34_g711.encode(np.asarray(chain.tx_samples(160)), "pcmu").astype(np.uint8)))
            clock[0] += .001
            for source in (1, 0):
                block, chain = paths[source].carry(blocks[source], at), pair[1 - source]
                context = dict(sequence=tick & 65535, timestamp=tick * 160, ssrc=1, payload_samples=160,
                               received_at=clock[0], dequeued=clock[0], packet_release_monotonic=clock[0],
                               packet_playout_deadline_monotonic=clock[0], jitter_buffer_samples=0)
                if chain.feed_g711:
                    out = chain.feed_g711(block, "pcmu", context)
                else:
                    pcm = v34_g711.decode(np.frombuffer(block, np.uint8), "pcmu").astype("<i2").tobytes()
                    out = chain.feed_pcm(pcm)
                got[source] += out or b""
            fit = getattr(getattr(getattr(getattr(pair[0].engine, "_phase3", None), "_p4", None), "_decoder", None),
                          "_fit_thread", None)
            if fit is not None:                     # virtual time does not wait for a thread
                fit.join(10)
            if connected is None and all(getattr(c.engine, "connected", False) for c in pair):
                connected = at
                if upstream is not None:
                    baud = round(pair[0].engine._phase3.upstream.baud)
                    assert baud == upstream, f"upstream at {baud} baud, not {upstream}"
            if connected is not None and tick % 10 == 0:
                for source, chain in enumerate(pair):
                    if len(sent[source]) - len(got[source]) < 4000:
                        data = rng.randbytes(400)
                        sent[source] += data
                        chain.feed_bytes(data)
        retrains = getattr(pair[0].engine, "retrain_count", 0)
        for chain in pair:
            chain.close()
    return connected, retrains, [(len(g), bytes(g) == bytes(s[:len(g)])) for g, s in zip(got, sent)]


class DelayStepTests(unittest.TestCase):
    def check(self, v92, up_by, steps, retrains=0, upstream=None):
        connected, count, received = call(v92, up_by, steps, upstream)
        self.assertIsNotNone(connected, f"no CONNECT within {up_by} s")
        self.assertEqual(count, retrains)
        for way, (size, exact) in zip(("down", "up"), received):
            self.assertTrue(exact, way)
            self.assertGreater(size, 16000, way)            # 2000 a second are offered, and the last are on their way

    def test_v90_rides_through_steps_in_data_both_ways(self):
        self.check(False, 16, [("up", 18.0, 80), ("down", 19.0, 160), ("up", 20.0, -160), ("down", 21.0, -80)])

    def test_v90_rides_through_steps_at_the_slower_upstream_symbol_rates(self):
        # At 3000 baud every step of 10 ms looks like none to the decisions, and at 3200 like the one 5 or 7 away. The
        # steps were only searched for at 3429: the answerer trained again, or read on and framed nothing.
        for upstream in UPSTREAM:
            for step in (80, -160):
                with self.subTest(upstream=upstream, step=step):
                    self.check(False, 16, [("up", 20.0, step)], upstream=upstream)

    def test_v90_rides_through_steps_before_lapm_is_up(self):
        # Without a step CONNECT comes at 15.1 s. One on the downstream moves it to 17.0: the new alignment is
        # confirmed twice before it is used.
        for way, up_by in (("up", 16), ("down", 18)):
            with self.subTest(way=way):
                self.check(False, up_by, [(way, 14.0, 160)])

    def test_v92_rides_through_steps_in_data_both_ways(self):
        self.check(True, 17, [("up", 18.0, 80), ("down", 19.0, 160), ("up", 20.0, -160), ("down", 21.0, -80)])

    def test_v92_rides_through_a_step_in_phase_4(self):
        # the live call of 2026-12-16: 20 ms inserted into TRN2d, never decoded again
        self.check(True, 17, [("down", 13.1, 160)])

    def test_v92_retrains_when_a_step_stalls_the_training(self):
        self.check(True, 41, [("down", 11.0, 80)], retrains=1)


if __name__ == "__main__":
    unittest.main()
