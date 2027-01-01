"""The compiled V.32/V.32bis path (v32_native) gives the numbers of the Python path, to the last bit."""
import cmath
import collections
import contextlib
import copy
import hashlib
import io
import math
import os
import random
import re
import struct
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import v32_loop
import v32_native
from v32_answer import V32Answerer
from v32_caller import V32CallerTx
from v32_stream import V32Modem

# The last digits differ from one processor to the next, as NumPy and Python take other instructions, and that adds up
# over a call: near enough is the same.
NUMBER = r"(?<!\w)(?!0x)[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"          # not a rate word (0x0D91) or a name (R3)


def equal(a, b):
    if a == b:
        return True
    if type(a) in (list, tuple, collections.deque) and type(a) is type(b):
        return len(a) == len(b) and all(map(equal, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[key], b[key]) for key in a)
    if isinstance(a, (float, complex)):
        return cmath.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(a, str) and isinstance(b, str):                   # rounded for reading: only the words
        return re.sub(NUMBER, "~", a) == re.sub(NUMBER, "~", b)
    return False


SAY, ANSWER = bytes(range(256)) * 6, bytes(range(255, -1, -1)) * 6


def decided(side):
    """All a modem holds that is whole: rates, rate words, deadlines, places, states. The same on every processor.
    (Apart from which path it is on.)"""
    whole = lambda v: v is None or type(v) in (int, bool, str) or type(v) in (list, tuple) and len(v) < 32 and all(map(whole, v))
    return tuple((name, value if not isinstance(value, list) else list(value))
                 for name, value in sorted(vars(side).items()) if whole(value) and name not in ("_native", "_shaper"))


def trace(native, noise=0.0, **call):
    """What each modem sent, gave to its terminal and holds, after every block of a whole call, and how it ended.
    ``native``: how many symbols and samples the compiled code did are counted in it."""
    rows, seen = [], {}

    def feed(self, pcm, original=V32Modem.feed_pcm):
        side = seen.setdefault(id(self), (len(seen), random.Random(len(seen))))
        if noise:
            heard = struct.unpack(f"<{len(pcm) // 2}h", pcm)
            pcm = struct.pack(f"<{len(heard)}h", *[max(-32768, min(32767, round(v + side[1].gauss(0, noise)))) for v in heard])
        out = original(self, pcm)
        rows.append((side[0], self._t, self.state, out, self._sym_count, self._mse, self._ph_acc, self._freq, self._rx_power,
                     self.eq._norm_avg, tuple(self.eq.w), tuple(self.ec.c), self.ec.delay, self.ec._pk, self.ec.p_in, self.ec.p_out,
                     self.ec.ex, self._phi, self._heard_left, self._silent_at, self.bb.pos, self._trn_ph, self._trn_freq,
                     self._tmse, self._tmse_min, self._tmse_hot, list(self._tmse_traj), self._trn_lost, copy.deepcopy(self._trn_jump),
                     self._echo_search and self._echo_search.get("check"), self._trained_floor,
                     getattr(self, "_mt", None), decided(self), decided(self.tx)))
        return out

    def transmit(self, count, original=V32CallerTx.tx_samples):
        out = original(self, count)
        rows.append(hashlib.sha256(repr(out).encode()).digest())
        return out

    count = lambda name: mock.patch.object(v32_native, name, side_effect=lambda *a, f=getattr(v32_native, name):
                                           native.__setitem__(name, native.get(name, 0) + (n := f(*a))) or n)
    with (mock.patch.dict(os.environ, V32_NATIVE="0" if native is None else "1"),
          mock.patch.object(V32Modem, "feed_pcm", feed), mock.patch.object(V32CallerTx, "tx_samples", transmit)):
        if native is None:
            result = v32_loop.run(caller_text=SAY, answerer_text=ANSWER, use_v8=False, ans_trn=1280, **call)
        else:
            with count("receive"), count("symbols"), count("train"):
                result = v32_loop.run(caller_text=SAY, answerer_text=ANSWER, use_v8=False, ans_trn=1280, **call)
    return rows, result


class NearEnoughTests(unittest.TestCase):
    def test_texts(self):
        for a, b, same in (("mse 9.9", "mse 10", True), ("mse 1.25", "snr 1.25", False), ("x", "y", False),
                           ("1.0", "1.0 2.0", False), ("ec 1e+05", "ec 1.1e+05", True), ({"at": 1.0}, {"at": 1.1}, False),
                           ("R3 = 0x0D91", "R3 = 0x0D99", False), ("R1 at 2.5", "R3 at 2.5", False),
                           ({"at": 1.0}, {"at": 1.0 + 1e-12}, True), ({"at": 1.0}, {"to": 1.0}, False)):
            self.assertEqual(equal(a, b), same, (a, b))


@unittest.skipIf(v32_native._module() is None, "the compiled module is not installed")
class SameNumbersTests(unittest.TestCase):
    def same(self, exact=True, **call):
        done = {}
        old, new = trace(None, **call), trace(done, **call)
        for i, (a, b) in enumerate(zip(old[0], new[0])):
            if not equal(a, b):
                self.fail(f"row {i} of {len(old[0])}: {a if isinstance(a, bytes) else [(x, y) for x, y in zip(a, b) if not equal(x, y)][:4]}")
        self.assertEqual(len(old[0]), len(new[0]))
        for a, b in zip(old[1][:2], new[1][:2]):
            self.assertTrue(equal(a.events, b.events))
        self.assertEqual(old[1][2:4], new[1][2:4])
        if exact:
            self.assertEqual(new[1][2:4], (ANSWER, SAY))
            self.assertGreater(done["symbols"], 5 * 480)
            self.assertGreater(done["receive"], 10 * 4800)
            self.assertGreater(done["train"], 2000)
        return new[1]

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_every_rate(self):
        for rate in (4800, 7200, 9600, 12000, 14400):
            with self.subTest(rate):
                if rate == 4800:                                    # not trellis coded: only the samples are compiled
                    self.same(exact=False, rate=rate, noise=30, echo_db=-20, seconds=20)
                else:
                    self.same(rate=rate, noise=30, echo_db=-20)

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_lost_audio_a_moved_echo_and_a_retrain(self):
        self.same(rate=None, delay_ms=60, echo_db=-12, echo_jump=(13.0, 10), exact=False, seconds=25)
        c, a, *_ = self.same(rate=None, drops_to_caller=((10.9, 60), (11.2, 400)), drops_to_answerer=((11.0, 40),),
                             noise=20, report_drops=True, exact=False, seconds=30)
        self.assertGreater(c._retrain_counts["completed"] + a._retrain_counts["completed"], 0,
                           [e for m in (c, a) for e in m.events])

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_audio_lost_in_the_trainings(self):
        c, a, *_ = self.same(rate=None, drops_to_caller=((6.4, 40), (10.95, 60)), drops_to_answerer=((8.2, 200), (9.0, 40)),
                             echo_db=-20, noise=20, report_drops=True, exact=False, seconds=30)
        self.assertGreater(c._trn_lost, 0)
        self.assertGreater(a._trn_lost, 0)

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_symbol_1500_is_lost(self):
        """The first one after it that is not gives the place of the taps against which the timing is judged."""
        from v32_rx import expected_trn
        held = []
        for native in (False, True):
            m = V32Modem(use_v8=False, echo=False)
            m._native, trn = native, expected_trn(7000, m._rx_tap)
            m.u = [v for s in trn[:2000] for v in (s, 0.5 * s)]
            m.u[2 * 1480:2 * 1520] = [0j] * 80
            m.eq.w[16] = 1 + 0j
            m._train_known(m._rx_tap, 7000, "dd")
            self.assertGreater(m._trn_lost, 0)
            self.assertGreater(m._k, 1600)
            held.append((m._centroid0, m._cofs, m._k, m.eq.w))
        self.assertIsNotNone(held[0][0])
        self.assertEqual(*held)

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_noise_the_rate_cannot_stand(self):
        self.same(rate=None, noise=420, exact=False, seconds=30)

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_with_error_correction(self):
        self.same(rate=None, v42=True, noise=30)

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_with_the_numpy_canceller(self):
        with mock.patch.dict(os.environ, V32_ECHO_SAFE="1"):
            self.same(rate=14400, noise=30, echo_db=-20, exact=False)

    def test_the_canceller_s_meters(self):
        """Squares as Python takes them: for this sample x ** 2 is not x * x."""
        v, (old, new) = complex(169.86486486486487, 0.3), (V32Modem(use_v8=False) for _ in range(2))
        for m in (old, new):
            m.ec.enabled, m.ec.tx = True, [1 + 1j] * 100
            m.ec.delay = 0
            m.u, m.upos = [0j] * 60, [0.0] * 60
        old._on_baseband(1.0, v)
        self.assertEqual(v32_native.receive(new, [1.0], [v]), 1)
        for name in ("p_in", "p_out", "x_pow", "y_pow", "ux", "ex"):
            self.assertEqual(getattr(old.ec, name), getattr(new.ec, name), name)
        self.assertEqual((old.u, old._rx_power, old._heard_left), (new.u, new._rx_power, new._heard_left))

    @unittest.skipIf(sys.version_info >= (3, 12), "sum() of floats is a different one from 3.12 on")
    def test_the_debug_report(self):
        with contextlib.redirect_stdout(io.StringIO()):
            c, *_ = self.same(rate=14400, noise=30, verbose=True)
        self.assertTrue(any("phase err mean" in text for _, text in c.events))


@unittest.skipIf(v32_native._module() is None, "the compiled module is not installed")
class RefusedStateTests(unittest.TestCase):
    """A state that cannot be is an error in Python, not a crash or a loop without end."""

    def test_the_filter(self):
        for step in (0.0, -1.0, math.inf, math.nan, 1e-300):
            with self.subTest(step), self.assertRaises(ValueError):
                v32_native._module().Fir([[0.5, 0.5]] * 4, 1j, step)
            fir = v32_native._module().Fir([[0.5, 0.5]] * 4, 1j, 1.5)
            with self.subTest(step), self.assertRaises(ValueError):
                fir.step = step
        fir.run([1] * 9000)
        for delta in (-8999.0, math.inf, -math.inf, math.nan, 1e9):
            with self.subTest(delta), self.assertRaises(ValueError):
                fir.shift(delta)
        fir.shift(5000.0)                                       # ahead of what is there: nothing until that arrives
        self.assertEqual(fir.run([1] * 100), ([], []))
        self.assertTrue(fir.run([1] * 9000)[0])

    def test_one_symbol_of_the_equalizer(self):
        from v32_rx import Equalizer
        rnd = random.Random(1)
        some = lambda n: [complex(rnd.gauss(0, 1), rnd.gauss(0, 1)) for _ in range(n)]
        pair = Equalizer(), Equalizer()
        for eq in pair:
            eq.w = [0j] * eq.n
        for _ in range(200):
            x, err, mu, leak = some(pair[0].n), some(1)[0], rnd.random(), rnd.choice((0.0, 1e-4))
            got = []
            for switch, eq in zip("10", pair):
                with mock.patch.dict(os.environ, {"V32_NATIVE": switch}):
                    eq.adapt(x, err, mu, leak)
                    got.append((eq.filter(x), list(eq.w), eq._norm_avg))
            self.assertTrue(equal(*got))
        from v32_rx import V32Rx                                            # which begins with windows shorter than the taps
        x = [rnd.gauss(0, 1) for _ in range(2000)]
        for switch in "10":
            with mock.patch.dict(os.environ, {"V32_NATIVE": switch}):
                got.append(V32Rx(8000).run(x, .0003, search_s=.0003, trn_len=400))
        self.assertTrue(equal(*got[-2:]))

    def test_the_canceller_and_the_constellation(self):
        call = lambda taps, peak: v32_native._module().v32_receive(
            [1j], taps, None, [1j] * 4, 0, (0.0, 0.0, 0.0, 0j, 0j, 0.0, peak, 0), (0.0, 0.0), 0.0, 0.0, 1.0, 0.0)
        call([1j, 1j], 1)
        for taps, peak in (([], 0), ([1j, 1j], 2)):
            with self.subTest(taps), self.assertRaises(ValueError):
                call(taps, peak)
        train = lambda u, taps, known, span: v32_native._module().v32_train(
            [1j] * u, [1j] * known, ([0j] * taps, None, 0.0, 0.0, 10.0, 0), (0.0, 0.0, 0.0, 0.1), [], span, 500)
        self.assertEqual(train(34, 32, 2, 400)[0], 2)
        for u, taps, known, span in ((33, 32, 2, 400), (31, 32, 1, 400), (34, 3, 1, 400), (34, 32, 0, 400), (34, 32, 2, 0)):
            with self.subTest(u=u, taps=taps, known=known, span=span), self.assertRaises(ValueError):
                train(u, taps, known, span)
        for bits in (0, 2, 7, 50, 64):
            with self.subTest(bits), self.assertRaises(ValueError):
                v32_native._module().Trellis([], [], bits, [[0] * 4] * 8, [0] * 16)
        for count in (0, 2, 2 ** 63 + 1, 2 ** 64 - 1):
            with self.subTest(count), self.assertRaises(ValueError):
                v32_native.trellis(9600).receive([1j], count, ([1j], None, 0.0, 0.0, 0.0, 0),
                                                 ([0.0] * 8, [[]] * 8, 0), (0.0, 0.0, 0.0, 0.0, 0.0, 18), False)


class RunsOfBitsTests(unittest.TestCase):
    """V32Modem._emit_run leaves the link and the terminal as _emit does for one symbol after the other."""

    def receiver(self, state):
        from v42_lapm import V42Link
        m = V32Modem(use_v8=False)
        m._deframe = __import__("v32_stream")._AsyncDeframer()
        m._deframe.armed = True
        m.state, m.connected = "data", True
        if state != "off":
            m.start_v42(True, detect=False)
            self.assertIs(type(m._v42), V42Link)
            m._v42.state = m.v42_mode = "lapm"
            m._v42_ever_established = True
            if state == "releasing":
                self.assertTrue(m.v42_release())
                m._v42._tx.clear()                              # our DISC is out
        return m

    def line(self, link):
        """A supervisory frame, the end of the link, and start-stop characters after it."""
        from v42_lapm import _stuffed
        rr, ended = bytes([link.cmd_addr, 0x01, 0x01]), bytes([link.cmd_addr, 0x73])       # UA; DISC where we did not ask
        if link.state != "releasing":
            ended = bytes([link.rsp_addr, 0x53])
        flag = [0, 1, 1, 1, 1, 1, 1, 0]
        bits = flag * 2
        for frame in (rr, rr, ended):
            bits += _stuffed(frame) + flag
        return bits + [b for c in b"raw data after the link" * 3 for b in [0] + [c >> i & 1 for i in range(8)] + [1]]

    def test_the_same_result(self):
        for state in ("lapm", "releasing", "off"):
            for shift in range(6):                              # where in a symbol the frames end
                got = []
                for whole in (False, True):
                    m, checks = self.receiver(state), []
                    bits = [1] * shift + self.line(
                        m._v42 if state != "off" else SimpleNamespace(rsp_addr=1, cmd_addr=3, state=""))
                    bits += [1] * (-len(bits) % 6)
                    if whole:
                        m._emit_run(bits, 6)
                    else:
                        for i in range(0, len(bits), 6):
                            m._emit(bits[i:i + 6])
                    got.append((m.v42_mode, m._v42 and m._v42.state, bytes(m._out), m._deframe.buf, m._deframe.armed,
                                getattr(m, "_v42_rx_total", 0), m._v42 and m._v42.stats, m.v42_read()))
                with self.subTest(state, shift=shift):
                    self.assertEqual(*got)
                    self.assertNotEqual(got[0][1], state)       # the link did end, or there is none


if __name__ == "__main__":
    unittest.main()
