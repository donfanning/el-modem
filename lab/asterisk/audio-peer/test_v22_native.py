"""The compiled V.22/V.22bis path (V22_NATIVE=1) sends the same samples and gives the same bytes and events as the
Python one. The received symbols differ in the last digits: NumPy adds up in its own order."""
import functools
import os
import random
import struct
import unittest
from unittest import mock

import numpy as np

import dsp_native
from g711 import LAWS
from v22 import V22Modem, _goodput, _worth_1200


def call(native, seconds, noise=0.0, later=None, drops=(), delay=0, at=(), v42=False, late=0.0,
         law=None, coded=False, **options):
    """A whole call, block by block. ``later``: the noise from the fifth second on; ``drops``: (seconds, milliseconds) of silence in what the caller hears; ``at``:
    (seconds, action on the two modems); ``late``: how far the answerer's samples fall between ours;
    ``law``: over G.711, ``coded``: made by tx_coded where it can."""
    with mock.patch.dict(os.environ, V22_NATIVE=native):
        modems = [V22Modem(calling, **options) for calling in (True, False)]
    rng, rows, sent = random.Random(7), [], [[0] * (160 + delay), [0] * (160 + delay)]
    text = [bytes(rng.randrange(32, 127) for _ in range(4000)) for _ in modems]
    started, at = [False, False], sorted(at, key=lambda a: a[0])
    if v42:
        for m, calling in zip(modems, (True, False)):
            m.start_v42(calling, detect=True)
    for block in range(int(seconds * 50)):
        now = block / 50
        while at and at[0][0] <= now:
            at.pop(0)[1](*modems)
        if later and block == 250:
            noise = later
        if law is None:
            out = [m.tx_samples(160) for m in modems]
        else:
            in_one = [m.tx_coded(160, law == "pcma") if coded else None for m in modems]
            in_codewords[0] += sum(line is not None for line in in_one)
            out = [list(LAWS[law].decode(line or LAWS[law].encode(m.tx_samples(160)))) for m, line in zip(modems, in_one)]
        for i, m in enumerate(modems):
            sent[1 - i] += out[i]
        for i, m in enumerate(modems):
            heard = [round((1 - late) * a + late * b + rng.gauss(0, noise)) for a, b in zip(sent[i][:160], sent[i][1:161])]
            del sent[i][:160]
            if i == 0 and any(s <= now < s + ms / 1000 for s, ms in drops):
                heard = [0] * 160
            got = m.feed_pcm(struct.pack("<160h", *[max(-32768, min(32767, v)) for v in heard]))
            if m.connected and not started[i]:
                started[i] = True
                m.feed_bytes(text[i])
            rows.append((
                (i, out[i], got, list(m.events), m._state, m._rate, m.connected, m._rb.carrier, m._rb.symbols, m._rb.up_at,
                 m._rx_quadrant, m._n11, m._alt, m._prev_dibit, m._ones, m._zeros, m._qam_ones, m._desc.reg, m._scr.reg,
                 m._scr.ones, m._tx_quadrant, m._tx_sym, m._qmon_n, list(m._rx_buf), m._step_down_pending, m._step_down_refused,
                 m._rx_data_clamped, m._at_1200, m.v42_mode, len(m._heard)),
                [m._ph, m._freq, m._agc, m._qmon_err, m._qmon_pow, m._rb.power, m._rb.t_next or 0.0, m._rb._held]
                + [v for y in m._heard for v in (y.real, y.imag)][-24:]))
    return rows, modems, text


in_codewords = [0]                                # frames that ``call`` had from tx_coded


@unittest.skipIf(dsp_native.load("v22_symbols") is None, "the compiled module is not installed")
class SameCallTests(unittest.TestCase):
    def same(self, seconds=8, **options):
        (old, *_), (new, modems, text) = (call(native, seconds, **options) for native in "01")
        for i, (a, b) in enumerate(zip(old, new)):
            if a[0] != b[0]:
                self.fail(f"row {i}: {[(k, x, y) for k, (x, y) in enumerate(zip(a[0], b[0])) if x != y][:3]}")
            for k, (x, y) in enumerate(zip(a[1], b[1])):
                self.assertAlmostEqual(x, y, delta=1e-7 * max(1.0, abs(x)), msg=f"row {i}, number {k}")
        self.assertEqual(len(old), len(new))
        self.assertTrue(all(m.connected for m in modems))
        return [b"".join(r[0][2] for r in new if r[0][0] == i) for i in (0, 1)], modems, text

    def both(self, **options):
        with mock.patch.object(V22Modem, "_run", autospec=True, side_effect=V22Modem._run) as run:
            got, modems, text = self.same(**options)
        self.assertGreater(sum(1 for c in run.mock_calls), 200)
        for i in (0, 1):
            self.assertGreater(len(got[i]), 200)
        return got, modems, text

    BIS = dict(bit_rate=2400, profile="v22bis")

    def test_1200_and_2400(self):
        for options in (dict(), self.BIS, dict(bit_rate=1200, profile="v22bis")):
            for more in (dict(noise=30), dict(noise=30, delay=1230, late=0.4)):
                with self.subTest(**options, **more):
                    got, _, text = self.both(**options, **more)
                    self.assertIn(got[0][100:200], text[1])
                    self.assertIn(got[1][100:200], text[0])

    def test_guard_tones_and_600(self):
        for options in (dict(self.BIS, guard_tone=1), dict(self.BIS, guard_tone=2)):
            with self.subTest(**options):
                self.both(noise=20, **options)
        self.same(noise=20, bit_rate=600)

    def test_bell_212a(self):
        self.same(seconds=12, noise=20, profile="bell212a")

    def test_lost_audio(self):
        self.both(seconds=12, noise=30, drops=((5.0, 60), (7.0, 300)), **self.BIS)
        self.both(seconds=12, noise=30, drops=((5.0, 60), (7.0, 300)))

    def test_a_retrain_and_rate_changes(self):
        for asked in (False, True):
            self.both(seconds=12, noise=30, at=[(6.0, lambda c, a: a._start_retrain(asked=asked))], **self.BIS)
        _, modems, _ = self.both(seconds=16, noise=30, at=[(5.0, lambda c, a: c.request_rate_change(1200)),
                                                          (10.0, lambda c, a: a.request_rate_change(2400))], **self.BIS)
        self.assertIn(("RATE_CHANGE_SUCCEEDED", 1200), modems[0].events)

    def test_noise_that_2400_cannot_stand(self):
        _, modems, _ = self.same(seconds=25, noise=30, later=1900, **self.BIS)
        self.assertIn("RATE_STEP_DOWN_MEASURED", [name for m in modems for name, _ in m.events])

    def test_sent_as_codewords(self):
        """The same call, also through a rate change and a retrain, in which the frames come from tx_samples."""
        for law, options in (("pcmu", dict(v42=True, **self.BIS)), ("pcma", self.BIS),
                             ("pcmu", dict(bit_rate=1200, profile="v22")), ("pcma", dict(guard_tone=2, **self.BIS))):
            with self.subTest(law, **options):
                at = [(6.0, lambda c, a: c.request_rate_change(1200)), (9.0, lambda c, a: a._start_retrain())]
                rows = []
                for coded in (False, True):
                    in_codewords[0] = 0
                    rows.append(call("1", 12, noise=20, law=law, coded=coded, at=at if "v42" in options else (), **options)[0])
                self.assertEqual(*rows)
                self.assertGreater(in_codewords[0], 400)

    def test_two_packets_in_one_step(self):
        """A call with V.42 in which both go through together where ``sends_in_pairs`` and ``hears_in_pairs`` allow it:
        every character arrives, also around a retrain and a change of rate."""
        with mock.patch.dict(os.environ, V22_NATIVE="1"):
            modems = [V22Modem(calling, **self.BIS) for calling in (True, False)]
        text = [random.Random(n).randbytes(900) for n in (0, 1)]
        got, ahead, waits, together = [bytearray(), bytearray()], [b"", b""], [b"", b""], [0, 0]
        for block in range(50 * 30):
            if block == 100:
                for modem in modems:
                    modem.start_v42(modem.calling, detect=True)
            if block == 400:
                for modem, data in zip(modems, text):
                    modem.feed_bytes(data)
            if block == 600:
                modems[1]._start_retrain()
            if block == 800:
                modems[0].request_rate_change(1200)
            line = []
            for i, modem in enumerate(modems):
                if not ahead[i] and modem.sends_in_pairs():
                    ahead[i] = modem.tx_coded(320, False)
                    together[0] += 1
                line.append(ahead[i][:160] or modem.tx_coded(160, False) or LAWS["pcmu"].encode(modem.tx_samples(160)))
                ahead[i] = ahead[i][160:]
            for i, modem in enumerate(modems):
                pcm = LAWS["pcmu"].decode_pcm(line[1 - i])
                if waits[i]:
                    pcm, waits[i] = waits[i] + pcm, b""
                elif modem.hears_in_pairs():
                    waits[i] = pcm
                    together[1] += 1
                    continue
                got[i] += modem.feed_pcm(pcm)
        self.assertEqual([bytes(row) for row in got], text[::-1])
        self.assertGreater(min(together), 800)
        for event in ("RETRAIN_SUCCEEDED", "RATE_CHANGE_SUCCEEDED"):
            self.assertIn(event, [name for name, _ in modems[0].events])

    def test_blocks_of_any_size(self):
        """Also one longer than what is kept."""
        from v22 import HIGH, _Rx
        rng = random.Random(3)
        old, new = _Rx(HIGH), _Rx(HIGH, native=dsp_native.load("v22_symbols"))
        for size, level in ((8001, 900), (0, 0), (160, 900), (1, 900), (0, 0), (7, 900), (479, 900), (12000, 900), (1600, 0), (6000, 0),
                            (160, 900), (240, 900), (5200, 900), (160, 900)):
            x = np.array([rng.gauss(0, level) for _ in range(size)])
            a, b = old.feed(x), new.feed(x)
            self.assertEqual((len(a), old.carrier, old.up_at, old.symbols), (len(b), new.carrier, new.up_at, new.symbols))
            for y, z in zip(a, b):
                self.assertLess(abs(y - z), 1e-6 * max(1.0, abs(y)))
        self.assertGreater(new.symbols, 1500)

    def test_a_tone_before_the_signal(self):
        """An answer tone has no symbol timing: what is read as one there is rounding, and differs between the paths. The
        call must not depend on it."""
        import math
        for native in "01":
            with self.subTest(native=native), mock.patch.dict(os.environ, V22_NATIVE=native):
                caller, answerer = V22Modem(True, **self.BIS), V22Modem(False, **self.BIS)
                for block in range(75):
                    caller.tx_samples(160)
                    caller.feed_pcm(struct.pack("<160h", *[
                        round(3000 * math.cos(2 * math.pi * 2250 * n / 8000))
                        for n in range(160 * block, 160 * block + 160)]))
                got = b""
                for block in range(500):
                    a, b = answerer.tx_samples(160), caller.tx_samples(160)
                    got += caller.feed_pcm(struct.pack("<160h", *a))
                    answerer.feed_pcm(struct.pack("<160h", *b))
                    if block == 300:
                        answerer.feed_bytes(b"after the tone")
                self.assertTrue(caller.connected and answerer.connected, (caller.events, answerer.events))
                self.assertIn(b"after the tone", got)

    def test_the_link_changes_during_the_call(self):
        """Another frame length or window: the measurement goes by them from the next packet on."""
        def agree(*modems, sizes):
            for m in modems:
                m._v42.rx_n401, m._v42.rx_k = sizes
        at = [(6 + n / 10, functools.partial(agree, sizes=((300, 20), (200, 30))[n % 2])) for n in range(50)]
        _, modems, _ = self.same(seconds=12, noise=200, v42=True, at=at, **self.BIS)
        self.assertTrue(all(m._qmon_n > 1000 for m in modems))
        self.assertTrue(all(m._limits[0] == (200, 30) for m in modems))

    def test_a_lost_link_gives_no_characters(self):
        """The bits after it are not text for the terminal, in the packet that ended the link or after it."""
        def lose(*modems):
            modems[0]._v42.rx_n401 = 24                       # the next frame is too long: the link fails
        got, modems, text = self.same(seconds=12, v42=True, at=[(7.0, lose)], **self.BIS)
        self.assertEqual(modems[0].v42_mode, "lost")
        self.assertGreater(len(got[0]), 200)
        self.assertEqual(got[0], text[1][:len(got[0])])

    def test_with_error_correction(self):
        got, _, text = self.both(seconds=14, noise=30, v42=True, **self.BIS)
        for i in (0, 1):
            self.assertEqual(got[i], text[1 - i][:len(got[i])])


@unittest.skipIf(dsp_native.load("v22_symbols") is None, "the compiled module is not installed")
class RefusedStateTests(unittest.TestCase):
    def test_a_state_that_cannot_be(self):
        native = dsp_native.load("v22_symbols")
        for tables in ([], [(0, [1.0])] * 4, [(2 ** 63 - 1, [1.0])] * 3, [(-2 ** 63, [1.0])] * 3):
            with self.assertRaises(ValueError):
                native.V22Shaper(tables, 6)
        with self.assertRaises(ValueError):
            native.V22Front(1200.0, [])
        front = native.V22Front(1200.0, [1.0] * 9)
        front.filter([1.0] * 400, False)
        for at in (float("nan"), float("inf"), -1e300):
            with self.subTest(at), self.assertRaises(ValueError):
                front.symbols(0, at, 1.0)
        for register, measure in (([0] * 16, None), ([2] * 17, None), ([0] * 17, (1, 0, 1.0))):
            with self.subTest(register=len(register)), self.assertRaises(ValueError):
                native.v22_symbols([1j], False, (0.0, 0.0, 1.0, 1), (0, 0, 9), (0, 0, 0), bytes(register), (0, 0.0, 0.0), measure)
        for bits, quadrant, size in ((3, 1, 2), (4, 0, 4), (4, 5, 4), (3, 1, 3)):
            with self.subTest(bits=bits, quadrant=quadrant, size=size), self.assertRaises(ValueError):
                native.v22_encode(bytes([1] * bits), bytes(17), 0, True, quadrant, size)
        with self.assertRaises(ValueError):
            native.v22_encode(bytes(2), bytes(13) + b"\2" + bytes(3), 0, True, 1, 2)


class WorthTests(unittest.TestCase):
    def test_no_step_down_is_worth_it_below_the_limit(self):
        for bits in (200, 1064, 1104, 4000):
            limit = _worth_1200(bits)
            self.assertGreater(limit, 0.0)
            for part in range(1, 200):
                ahead, behind = _goodput(limit * part / 200, bits)
                self.assertGreaterEqual(ahead, behind)
            ahead, behind = _goodput(limit * 1.03, bits)
            self.assertGreater(behind, ahead)


if __name__ == "__main__":
    unittest.main()
