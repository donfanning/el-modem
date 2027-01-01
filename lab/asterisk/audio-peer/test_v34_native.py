"""The compiled V.34 mapping (V34_NATIVE=1) gives the same symbols, bits and state as the Python code, to the last bit."""
import cmath
import collections
import copy
import os
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'packaging'))
import dsp_native
import v34_call
import v34_data
import v34_datarx
import v34_diagnostic
import v34_echo
import v34_mp
import v34_native
import v34_negotiation
import v34_rate_live
import v34_receive_dsp
import v34_rx
import v34_transport
import v34_trn_clock
import v34_tx
import v34_viterbi

BAUDS = (2400, 2743, 2800, 3000, 3200, 3429)
# Coefficients come in steps of 2^-14 (Table 20), so the precoder's sums are exact on every processor.
PRECODERS = (None, [complex(5079, -3277) / 16384, complex(-1966, 819) / 16384, complex(655, 164) / 16384],
             [complex(-0.5, 0.25), 0j, np.complex128(complex(2048, 6554) / 16384)])


def state(mapper):
    return [mapper.z, mapper.m4, [int(d) for d in mapper.conv.d], [complex(x) for x in mapper.x_hist]]



def difference(a, b, where=""):
    """Where two results first differ: unittest takes minutes to show it for long ones. The last digits of a sum depend
    on the processor, as NumPy and Python take other instructions."""
    if type(a) in (list, tuple) and type(a) is type(b) and len(a) == len(b):
        return next((found for i, pair in enumerate(zip(a, b)) if (found := difference(*pair, f"{where}[{i}]"))), None)
    same = a == b or isinstance(a, (float, complex)) and cmath.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return None if same else f"{where}: {a!r:.200} and {b!r:.200}"


@unittest.skipUnless(dsp_native.load("V34Frames"), "the compiled module is not installed")
class NativeMappingTests(unittest.TestCase):
    def both(self, action):
        out = []
        for native in "01":
            with mock.patch.dict(os.environ, V34_NATIVE=native):
                self.assertEqual(v34_data.dsp_native.module("V34_NATIVE", "V34Frames") is not None, native == "1")
                out.append(action())
        self.assertIsNone(difference(*out))
        return out[0]

    def profiles(self):
        for rate in range(2400, 33601, 2400):
            for baud in BAUDS:
                for expanded in (False, True):
                    if v34_negotiation.supported(rate, baud, expanded):
                        yield rate, baud, expanded

    def test_every_rate_out_and_back(self):
        seen = set()
        for number, (rate, baud, expanded) in enumerate(self.profiles()):
            h, trellis = PRECODERS[number % 3], number % 4 % 3

            def call():
                rng = random.Random(number)
                power = v34_data.DataTx._estimate_power_cached.__wrapped__(
                    rate, baud, expanded, tuple(h or (0j, 0j, 0j)), False, 1.0, trellis, None, 2)
                tx = v34_data.DataTx(rate, baud, expanded, h, bool(number % 5 == 0), trellis, (power, power))
                rx = v34_datarx.DataRx(rate, baud, expanded, h)
                scrambler, rows, sent, line = v34_tx.Scrambler(("call", "answer")[number % 2]), [], [], []
                for _ in range(4):
                    raw = [rng.randrange(2) for _ in range(tx.bits_per_data_frame)]
                    bits = scrambler.run(raw)
                    out = tx.data_frame(bits)
                    if number % 7 == 3:                   # a caller may want it at the level of the line
                        tx_scaled = tx.data_frame(scrambler.line(raw), 0.3)
                        rows.append(([complex(x) for x in tx_scaled], list(scrambler.reg), state(tx)))
                        sent, line = [], []
                        continue
                    rows.append((bits, list(scrambler.reg), [complex(x) for x in out], state(tx)))
                    sent += bits
                    line += out
                got = []
                if not tx.nonlinear and not any(tx.h):
                    for at in range(0, len(line), 8):
                        bits, worst = rx.decode_frame(line[at:at + 8])
                        rows.append((bits, worst, rx.errors, rx.frame_pos, state(rx)))
                        got += bits
                    if not trellis:                       # our receiver reads the 16-state code
                        self.assertIsNone(difference(got, sent))
                        self.assertEqual(rx.errors, 0)
                return power, rows

            with self.subTest(rate=rate, baud=baud, expanded=expanded):
                self.both(call)
            seen.add((trellis, h is None))
        self.assertEqual(len(seen), 6)

    def test_decided_points_that_were_never_sent(self):
        """What a noisy line gives: any points, the detector's own trellis states, and symbols that are no points."""
        for number, (rate, baud, expanded) in enumerate(self.profiles()):
            def call():
                rng, rows = random.Random(number), []
                rx = v34_datarx.DataRx(rate, baud, expanded, PRECODERS[number % 3])
                for turn in range(12):
                    symbols = [rx.points[rng.randrange(len(rx.points))][0] for _ in range(8)]
                    if turn % 4 == 3:
                        symbols[rng.randrange(8)] += complex(rng.gauss(0, 1), 0.3)
                    states = [np.int64(rng.randrange(16)) for _ in range(4)] if turn % 2 else None
                    bits, worst = rx.decode_frame(symbols, trellis_states=states)
                    self.assertIs(type(bits), list)
                    rows.append((bits, worst, rx.errors, rx.frame_pos, state(rx)))
                return rows
            with self.subTest(rate=rate, baud=baud, expanded=expanded):
                self.both(call)

    def test_a_packet_of_frames_at_once(self):
        """``take_frames`` and what it leaves, against one frame at a time: uneven packets, points that are none, with and
        without the detector's states."""
        together = []
        for number, (rate, baud, expanded) in enumerate(self.profiles()):
            def call():
                rng, bits, rows = random.Random(number), [], []
                rx = v34_datarx.DataRx(rate, baud, expanded, PRECODERS[number % 3])
                vit = types.SimpleNamespace(decided=[], decided_states=[], emit_states=bool(number % 2),
                                            emit_metrics=False)
                st, role = dict(pend=[], hist=[]), ("call", "answer")[number // 2 % 2]
                core = types.SimpleNamespace(_rx_bit_capture_off=True)
                for turn in range(14):
                    for _ in range(rng.randrange(1, 40)):
                        vit.decided.append(tuple(rx.points[rng.randrange(len(rx.points))][0] for _ in range(2)))
                        if vit.emit_states:
                            vit.decided_states.append(rng.randrange(16))
                    if turn % 5 == 4:
                        vit.decided[-1] = (vit.decided[-1][0] + 0.25, vit.decided[-1][1])
                    while vit.decided:
                        got = v34_datarx.take_frames(core, st, vit, rx, role, 3 if turn == 7 else 200)
                        if got is not None:
                            raw, ends = got
                            together.append(len(ends))
                            self.assertEqual(ends[-1], len(raw))
                            bits += raw
                            continue
                        st["pend"] += vit.decided.pop(0)
                        if vit.emit_states:
                            st.setdefault("pend_states", []).append(vit.decided_states.pop(0))
                        if len(st["pend"]) == 8:
                            more, _ = rx.decode_frame(st["pend"], trellis_states=st.pop("pend_states", None))
                            st["pend"] = []
                            bits += v34_datarx.descramble_stream(more, st["hist"][-23:], role)
                            st["hist"] = (st["hist"] + more)[-23:]
                    rows.append((list(bits), ([0] * 23 + st["hist"])[-23:], len(st["pend"]), len(st.get("pend_states", [])),
                                 rx.errors, rx.frame_pos, state(rx)))
                return rows
            # a tracer another test has installed wants every frame, one at a time
            with (self.subTest(rate=rate, baud=baud, expanded=expanded),
                  mock.patch.object(v34_datarx.DataRx, "decode_frame", v34_datarx._DECODE_FRAME)):
                self.both(call)
        self.assertGreater(max(together), 5)

    def test_scramblers(self):
        rng = random.Random(4)
        bits = [rng.randrange(2) for _ in range(3000)]
        for role in ("call", "answer"):
            def call():
                scrambler, out, at = v34_tx.Scrambler(role), [], 0
                for count in (0, 1, 22, 23, 24, 700, 2000):
                    out.append((scrambler.run(bits[at:at + count]), list(scrambler.reg)))
                    at += count
                for before in (0, 1, 5, 18, 22, 23, 40):
                    for count in (0, 1, 79, 500):
                        out.append(v34_datarx.descramble_stream(bits[50:50 + count], bits[:before], role))
                return out
            self.both(call)

    def test_wrong_input_is_refused(self):
        frames = dsp_native.load("V34Frames").V34Frames
        quarter = v34_data.QUARTER
        for wrong in ((79, 31, 4, 0, [1], [0], quarter[:16]), (79, 31, 4, 15, [1], [0], quarter[:9]),
                      (79, 31, 4, 3, [1], [0], quarter[:48]), (79, 31, 4, 15, [], [0], quarter[:240]),
                      (79, 31, 4, 15, [1], [0], [2 + 1j] * 240)):
            with self.assertRaises(ValueError):
                frames(*wrong)
        good = frames(75, 31, 4, 15, [1, 0], [0, 1], quarter[:240])
        coder, h = (0, [0] * 4, 0, [0j] * 3), [0j] * 3
        for bits, high, state_ in ((74, [1], coder), (75, [1], (4, *coder[1:])), (75, [1], (0, [0] * 3, 0, [0j] * 3)),
                                   (75, [1], (0, [2] * 4, 0, [0j] * 3)), (75, [1], (0, [0] * 4, 0, [complex("nan")] * 3))):
            with self.assertRaises(ValueError):
                good.send(bytes(bits), high, state_, h, 4.0, 0)

    def test_training_decisions(self):
        """Halfway between two points as well: the taps learn from the decision."""
        point, rng = dsp_native.load("v34_training_point").v34_training_point, np.random.default_rng(7)
        values = [complex(a, b) * s for a in (-1, -0., 0., 1) for b in (-1, -0., 0., 1) for s in (1, .3, 1.7, 1e-9)]
        for y in values + (rng.normal(size=500) + 1j * rng.normal(size=500)).tolist():
            self.assertEqual(point(y), v34_rx.decide4(y), y)

    def test_wrong_receiver_state_is_refused(self):
        native = dsp_native.load("V34Points")
        points, zeros = native.V34Points(v34_data.QUARTER[:4]), [0j, 0j]
        slicer = ([0j] * 3, [0j] * 3, 2.0)
        for waves, inversions, metric, kept in ((zeros, b"", np.zeros(16), b""), (zeros, b"\0", np.zeros(15), b""),
                                                (zeros, b"\0", np.zeros(16), bytes(79)),
                                                (zeros, b"\0", np.zeros(16), b"\x10" * 80),
                                                ([complex(float("nan"))] * 2, b"\0", np.zeros(16), b"")):
            with self.assertRaises(ValueError):
                points.detect(waves, inversions, False, metric, 0.0, slicer, kept, 24, True)
        with self.assertRaises(ValueError):
            points.finish(np.zeros(16), bytes([0, 200, 0, 0, 0]) * 16)
        for wrong in ([], [2 + 1j], [complex("inf")]):
            with self.assertRaises(ValueError):
                native.V34Points(wrong)

    @unittest.skipUnless(dsp_native.numba_there(), "without Numba both would be the compiled module")
    def test_the_trellis_detector(self):
        for number, (rate, baud, expanded) in enumerate(self.profiles()):
            if number % 4 == 0:
                with self.subTest(rate=rate, baud=baud, expanded=expanded):
                    self.both(lambda: self.detected(number, rate, baud, expanded))

    def detected(self, number, rate, baud, expanded):
        rng, noise = np.random.default_rng(number), (0.05, 0.4, 0.8, 3.0)[number // 4 % 4]
        h = PRECODERS[number % 3]
        tx = v34_data.DataTx(rate, baud, expanded, h, power_estimate=(1.0, 1.0))
        line = np.array([x for _ in range(6) for x in tx.data_frame(rng.integers(0, 2, tx.bits_per_data_frame).tolist())])
        line += noise * (rng.normal(size=len(line)) + 1j * rng.normal(size=len(line)))
        found = v34_viterbi.TrellisDetector(4 * tx.M * 2 ** tx.q, tx.J, tx.P, precoder=h, w=tx.w, backend="numba")
        found.record_snapshots, found.emit_states, found.heard = False, number % 8 != 0, collections.deque(maxlen=300)
        pairs, at, rows = line.reshape(-1, 2), 0, []
        while at < len(pairs):
            count = int(rng.choice((1, 2, 7, 24, 34)))
            if count == 1:
                found.feed(*pairs[at], erasure=not any(found.h) and bool(rng.random() < 0.3))
            else:
                found.feed_many(pairs[at:at + count])
            at += count
            rows.append((list(found.metric), found.metric_offset, list(found.x_hist), found.m4, len(found.decided),
                         found.erased_intervals))
        found.flush()
        self.assertEqual(len(found.decided), len(pairs))
        self.assertEqual(found._compiled(), os.environ["V34_NATIVE"] == "1")
        return (rows, [tuple(map(complex, pair)) for pair in found.decided], [int(s) for s in found.decided_states],
                [(i, complex(a), complex(b)) for i, a, b in found.heard])


class FakeCanceller:
    moves = trainings = bypass = 0
    learner = None

    def __init__(self):
        self._known, self.heard = [], []

    def track_known(self, signal, first):
        self.heard.append((signal, first))


@unittest.skipUnless(dsp_native.load("v34_symbols"), "the compiled module is not installed")
class NativeReceiverTests(unittest.TestCase):
    """At every run of a call the Python code takes the same symbols on a copy, and has to end in the same place."""
    symbols = staticmethod(v34_native.symbols)
    STATE = "k dt vel phase freq _n _gradient_error _gradient_information last_transport_tainted".split()
    GUARD = "ENTER_RATIO EXIT_RATIO holding events held_symbols return_count".split()

    def agree(self, a, b, what, places=1e-8):
        a, b = np.asarray(a, complex), np.asarray(b, complex)
        self.assertEqual(a.shape, b.shape, what)
        self.assertLessEqual(np.max(np.abs(a - b), initial=0), places * (1 + np.max(np.abs(b), initial=0)), what)

    def checked(self, eq, decide, limit, heard=None):
        receiver, other, tap = getattr(decide, '__self__', None), copy.copy(eq), eq.residual_tap
        other.h, other._gradient_rows = eq.h.copy(), list(eq._gradient_rows)
        other.decision_stats, other._input_guard = list(eq.decision_stats), copy.deepcopy(eq._input_guard)
        other._transport_guard = copy.deepcopy(eq._transport_guard)
        twin = copy.copy(receiver)
        if receiver is not None:
            twin.slicer_hist = list(receiver.slicer_hist)
        if tap is not None:
            other.residual_tap = copy.copy(tap)
            other.residual_tap.eq, other.residual_tap._held = other, tap._held.copy()
            other.residual_tap.ec = copy.deepcopy(tap.ec)
        first, told = eq.k, []
        out = self.symbols(eq, decide, limit, heard and (lambda y: told.append(y) or heard(y)))
        if heard:
            self.assertEqual(told, out)
            self.training.append(len(out))
        self.assertEqual(eq.k, first + len(out))
        self.runs.append(len(out))
        if not out:
            return out
        stepped = [other.step(decide=twin.decide if receiver is not None else decide) for _ in out]
        self.agree(out, stepped, "symbols")
        for name in self.STATE:
            self.agree(getattr(eq, name), getattr(other, name), name)
        self.agree(eq.h, other.h, "taps")
        self.agree(eq.decision_stats, other.decision_stats, "decision statistics")
        self.agree(np.array(eq._gradient_rows).ravel(), np.array(other._gradient_rows).ravel(), "gradient rows", 1e-7)
        if receiver is not None:
            self.assertEqual(list(receiver.slicer_hist), list(twin.slicer_hist))
        for name in self.GUARD:
            self.agree(getattr(eq._input_guard, name), getattr(other._input_guard, name), name)
        self.agree(list((eq._input_guard._data or {}).values()), list((other._input_guard._data or {}).values()), "power")
        self.agree(eq.last_input_power, other.last_input_power, "window power")
        if tap is not None:
            self.agree(tap.rows.ravel(), other.residual_tap.rows.ravel(), "echo rows", 1e-7)
            self.assertEqual(len(tap.ec.heard), len(other.residual_tap.ec.heard))
            if tap.ec.heard:
                self.assertEqual(tap.ec.heard[-1][1], other.residual_tap.ec.heard[-1][1])
                self.agree(tap.ec.heard[-1][0], other.residual_tap.ec.heard[-1][0], "echo", 1e-7)
            self.echoes = max(self.echoes, len(tap.ec.heard))
        return out

    def call(self, rate, baud, noise, seconds, lost=(), tap=False, reference=True, recorder=None,
             exchange=None):
        """Both ends of a call; ``lost``: (seconds, ms) of silence towards both, reported to them or not in turn.
        Without ``reference`` the power guards don't know how much power is normal. ``exchange``: when to negotiate the rates again."""
        from native_runtime import NATIVE_ENV          # packaging/ is not there where only lab/ is, nor is the module
        from v34_ans import V34Answerer
        from v34_call import V34Caller
        rng, self.runs, self.training, self.echoes = np.random.default_rng(2), [], [], 0
        settings = {k: v for k, v in NATIVE_ENV.items() if k.startswith("V34_")}
        settings.update(V34_NATIVE="1", V34_AUTO_RATE="0")
        with mock.patch.dict(os.environ, settings), mock.patch.object(v34_native, "symbols", self.checked):
            ends = [V34Caller(symbol_rates=[baud], data_rate=rate), V34Answerer(symbol_rates=[baud], data_rate=rate)]
            feed = [end.rx for end in ends]
            if recorder:                               # the first end is recorded, as with recording.enabled
                capture = v34_diagnostic.DspCapture(recorder, types.SimpleNamespace(caller=ends[0], events=[]))
                feed[0] = lambda x, rx=ends[0].rx: capture.call(rx, x, sample_count=len(x))
            line, sent, got, started = [np.zeros(200), np.zeros(200)], [[], []], [[], []], None
            for i, end in enumerate(ends):
                end.bit_source = lambda i=i: sent[i].append(int(rng.integers(2))) or sent[i][-1]
                end.bit_sink = got[i].extend
            for block in range(int((12 + seconds) * 50)):
                for i, out in enumerate([end.tx(160) for end in ends]):
                    line[1 - i] = np.concatenate([line[1 - i], out])
                now = None if started is None else (block - started) / 50
                for i, end in enumerate(ends):
                    x, line[i] = line[i][:160] + rng.normal(0, noise, 160), line[i][160:]
                    for number, (at, ms) in enumerate(lost):
                        if now is not None and at <= now < at + ms / 1000:
                            x = np.zeros(160)
                            if number % 2:
                                v34_transport.note_concealed(end, end.rx_t, 160)
                    if not reference and getattr(end, "_rx_state", None):
                        end._p4rcv.eq._input_guard.reference = None
                    if getattr(end, "_ec", None) is not None:
                        end._ec.learner = None         # the tap under test is the one below
                    feed[i](x)
                    if tap and getattr(end, "_rx_state", None) and end._p4rcv.eq.residual_tap is None:
                        eq = end._p4rcv.eq
                        eq.residual_tap = v34_rate_live.KnownSignalEcho(FakeCanceller(), eq, 0)
                if exchange is not None and now is not None and now >= exchange:
                    exchange = None
                    v34_rate_live.request(ends[0], "call", resync=True)
                if started is None and all(getattr(end, "_rx_state", None) for end in ends):
                    started = block
                if now is not None and now >= seconds:
                    break
        self.assertIsNotNone(started)
        return ends, sent, got

    def arrived(self, sent, got):
        """Whether 2000 bits from the end of the call are right, at whatever delay."""
        return bytes(got[-3000:-1000]) in bytes(sent)

    def test_ordinary_data(self):
        for rate, baud, noise in ((33600, 3429, 2.0), (14400, 3000, 60.0), (4800, 2400, 100.0)):
            with self.subTest(rate=rate):
                _, sent, got = self.call(rate, baud, noise, 4)
                self.assertGreater(sum(self.runs), 0.9 * 2 * 4 * baud)
                for i in (0, 1):
                    self.assertTrue(self.arrived(sent[1 - i], got[i]))

    def test_new_rates(self):
        """An exchange of rates in data mode (11.6): MP is read in runs too, up to the last symbol of E."""
        ends, sent, got = self.call(28800, 3200, 2.0, 5, exchange=1)
        for end in ends:
            self.assertEqual(len(end._connected_rate.completed), 1)
        self.assertGreater(sum(self.training), 500)
        for i in (0, 1):
            self.assertTrue(self.arrived(sent[1 - i], got[i]))

    def test_a_recorded_call(self):
        """The recorder replaces SymbolEq.step, but data symbols it does not keep still go in compiled runs."""
        with tempfile.TemporaryDirectory() as folder:
            _, sent, got = self.call(33600, 3429, 2.0, 2, recorder=folder + "/call.dsp")
        self.assertTrue(hasattr(v34_rx.SymbolEq.step, "passes_through"))          # it is the recorder's
        self.assertGreater(sum(self.runs), 0.9 * 2 * 2 * 3429)
        for i in (0, 1):
            self.assertTrue(self.arrived(sent[1 - i], got[i]))
        for wants in (False, True):
            capture = mock.Mock(requires_exact_windows=lambda: wants)
            with mock.patch.object(v34_diagnostic._active, "symbols", capture, create=True):
                self.assertEqual(v34_native._own_step(), not wants)

    def test_a_power_guard_without_a_reference(self):
        ends, _, _ = self.call(14400, 3000, 20.0, 1, reference=False)
        self.assertGreater(sum(self.runs), 0.5 * 2 * 3000)
        for end in ends:
            self.assertGreater(end._p4rcv.eq.last_input_power, 0)

    def test_lost_audio_and_the_echo_tap(self):
        ends, sent, got = self.call(21600, 3200, 5.0, 6, lost=((1.0, 60), (2.0, 40), (3.0, 200), (4.0, 20)), tap=True)
        self.assertGreater(sum(self.runs), 0.6 * 2 * 6 * 3200)
        self.assertIn(0, self.runs)                                  # the Python code took the damaged ones
        self.assertGreater(self.echoes, 5)
        for end in ends:
            self.assertGreater(end._p4rcv.eq._input_guard.events, 0)
            self.assertGreater(end._p4rcv.eq._transport_guard.tainted_symbols, 0)


@unittest.skipUnless(dsp_native.load("v34_symbols"), "the compiled module is not installed")
class NativeSignalTests(unittest.TestCase):
    def both(self, action):
        out = []
        for native in "01":
            with mock.patch.dict(os.environ, V34_NATIVE=native):
                out.append(action())
        return out

    def test_interpolation_and_baseband(self):
        rng = np.random.default_rng(6)
        z = rng.normal(size=300) + 1j * rng.normal(size=300)
        at = np.concatenate([rng.uniform(-9, 310, 200), np.arange(5.0, 9.0), [20 + 1e-13, 21 - 1e-9]])
        for second in (False, True):
            old, new = self.both(lambda: v34_rx.interp_pair(z, at, second=second))
            self.assertEqual(len(old), len(new))
            for a, b in zip(old, new):
                np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-7 if second else 1e-9)
        along = dsp_native.load("v34_grid_along").v34_grid_along
        for first, step in ((-20.3, 1.16666), (100., 1.25), (100.999, 1.), (7.5, 1.6667), (3990., 1.1667)):
            for last, least, most in ((3993., 60, 400), (150., 60, 400), (1e6, 60, 400), (0., 60, 400), (0., 0, 9)):
                at = first + step * np.arange(most)
                at = at[:max(least, int(np.searchsorted(at, last, side="right")))]
                got, want = along(z, first, step, last, least, most), v34_rx.interp_pair(z, at, second=True)
                for a, b, places in zip(got, want, (1e-6, 1e-5, 1e-2)):
                    np.testing.assert_allclose(a, b, rtol=0, atol=places)
        for wrong in ((z[:0], 1., 1., 9., 1, 9), (z, float("nan"), 1., 9., 1, 9), (z, 1., 0., 9., 1, 9),
                      (z, 1., 1., float("inf"), 1, 9), (z, 1., 1., 9., 1, 1 << 20)):
            with self.assertRaises(ValueError):
                along(*wrong)

        def grid(vel, data_timing):
            eq, R = v34_rx.SymbolEq.__new__(v34_rx.SymbolEq), v34_rx.Phase3Rx(3200, 1920.0)
            R._z, R.lag, R.delay, R._bb_origin = z, 20, .3, 500
            vars(eq).update(R=R, k=300, dt=.02, vel=vel, span=24, L=48, _step_profile=None, timing_mode="centroid",
                            data_timing_mode=data_timing)
            eq._build_grid(trajectory=True)
            return eq._grid, eq._dgrid, eq._d2grid, (eq._g_k0, eq._g_dt, eq._g_vel, eq._g_origin, eq._g_traj)
        for vel, data_timing in ((1e-4, "data-gradient"), (-3e-4, "data-gradient"), (2e-5, "")):
            old, new = self.both(lambda: grid(vel, data_timing))
            self.assertEqual(old[3], new[3])
            self.assertEqual(old[2] is None, new[2] is None)
            for a, b, places in zip(new[:3], old, (1e-6, 1e-5, 1e-2)):
                if a is not None:
                    np.testing.assert_allclose(a, b, rtol=0, atol=places)
        x = rng.normal(0, 3000, 5000)
        for size in (1, 40, 80, 81, 82, 800):
            old, new = self.both(lambda: v34_rx.to_baseband(x[:size], 1829.0, 2100.0))
            np.testing.assert_allclose(new, old, rtol=0, atol=1e-7)

        def streamed():
            receiver, end, out = v34_rx.Phase3Rx(3200, 1920.0), 0, []
            for size, origin in ((30, 0), (200, 0), (160, 0), (0, 0), (900, 0), (160, 700), (160, 700)):
                end += size
                out.append(receiver.update_baseband(x[origin:end], origin=origin).copy())
            return out
        for old, new in zip(*self.both(streamed)):
            np.testing.assert_allclose(new, old, rtol=0, atol=1e-7)

    def test_transmit(self):
        rng = np.random.default_rng(10)
        for baud, fc in ((3429, 1959.18), (3200, 1829.0), (2400, 1600.0)):
            symbols = (rng.normal(size=400) + 1j * rng.normal(size=400)) * 5

            def run():
                out = v34_tx.StreamQam(baud, fc, 900.0)
                out.push(symbols)
                return np.concatenate([out.read(n) for n in (1, 160, 37, 480)])
            old, new = self.both(run)
            np.testing.assert_allclose(new, old, rtol=0, atol=1e-9)

    def test_the_watch_for_a_rate_change(self):
        rng, seen = np.random.default_rng(8), set()
        for case in range(60):
            baud, fc = ((3429, 1959.18), (3200, 1920.0), (2400, 1800.0))[case % 3]
            symbols = np.concatenate([v34_tx.s_signal(128), v34_tx.s_signal(16, True)])[:rng.integers(20, 144)]
            x = rng.normal(0, 200, 800)
            if case % 5:
                wave = v34_tx.qam_modulate(symbols, baud, fc, 900.0)[:800]
                at = int(rng.integers(0, 801 - len(wave)))
                x[at:at + len(wave)] += wave
            old, new = self.both(lambda: v34_rx.detect_s_flip(x, fc, baud))
            self.assertEqual(old, new)
            seen.add(old and old[0])
        self.assertEqual(seen, {None, "S", "flip"})


@unittest.skipUnless(dsp_native.load("v34_windows"), "the compiled module is not installed")
class NativeStartupTests(unittest.TestCase):
    """The arithmetic of the start-up: the same but for the order of additions."""

    def both(self, action):
        out = []
        for native in "01":
            with mock.patch.dict(os.environ, V34_NATIVE=native, V34_TRN_CLOCK_NATIVE="0"):
                out.append(action())
        return out

    def test_windows_of_the_clock_fit(self):
        rng = np.random.default_rng(1)
        rows, columns = 40, 49
        source = rng.normal(size=(rows, 90)) + 1j * rng.normal(size=(rows, 90))
        positions = 8 + rng.random((rows, 1)) + np.arange(columns) * 1.25
        positions[0] = np.arange(columns) + 10                                       # on the samples
        positions[1] = np.arange(columns) + 10 + np.linspace(-3e-7, 3e-7, columns)   # next to them
        positions[2] = np.arange(columns) + 10.5
        rotation, shift = np.exp(1j * rng.random(rows)), np.r_[0., 0., 0., rng.normal(0, .3, rows - 3)]
        old, new = self.both(lambda: v34_trn_clock.windows(source, positions, rotation, shift))
        self.assertEqual(old.shape, new.shape)
        self.assertLess(np.max(np.abs(old[3:] - new[3:])), 1e-12)
        self.assertLess(np.max(np.abs(old - new)), 1e-11)
        for far in (-20., 60.):                                                      # no samples there
            for native in "01":
                with mock.patch.dict(os.environ, V34_NATIVE=native, V34_TRN_CLOCK_NATIVE="0"):
                    with self.assertRaises(ValueError):
                        v34_trn_clock.windows(source, positions, rotation, shift + far)

    def test_pulses(self):
        rng = np.random.default_rng(2)
        symbols = rng.choice([1, -1, 3, -3], 700) + 1j * rng.choice([1, -1, 3, -3], 700)
        for baud in (*v34_tx.SYMBOL_RATES.values(), 3428.9, 3000.7):
            for keep in (dict(), dict(delay=0.37), dict(baseband=True, beta=0.25), dict(n0=5000, n_total=900, span=12)):
                old, new = self.both(lambda: v34_tx.qam_modulate(symbols, baud, 1800.0, 1000.0, **keep))
                self.assertEqual(old.shape, new.shape)
                self.assertLess(np.max(np.abs(old - new)), 1e-7, (baud, keep))       # of 1000 rms

    def test_any_kind_of_numbers(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=80) + 1j * rng.normal(size=80)
        for signal, places in ((z, np.arange(20, 23)), (z, np.arange(20., 26.)[::2]), (z[::2], np.arange(9., 12.)),
                               (z.real, np.arange(20.3, 23))):
            old, new = self.both(lambda: v34_rx.interp_pair(signal, places, second=True))
            for a, b in zip(old, new):
                self.assertLess(np.max(np.abs(a - b)), 1e-10)
        source, whole = np.tile(z, (2, 1)), np.tile(np.arange(10, 20), (2, 1))
        old, new = self.both(lambda: v34_trn_clock.windows(source, whole, np.ones(2), np.zeros(2)))
        self.assertLess(np.max(np.abs(old - new)), 1e-12)

    def test_a_data_trace_sees_every_symbol(self):
        with mock.patch.dict(os.environ, V34_NATIVE="1", V34_DATA_TRACE="somewhere"), \
                mock.patch.object(v34_native, "_ordinary", side_effect=AssertionError("a run")):
            decide = v34_native.v34_receive.Receiver.__new__(v34_native.v34_receive.Receiver).decide
            self.assertEqual(v34_native.symbols(mock.Mock(k=0), decide, 100), [])

    def test_a_low_frame_with_too_few_bits(self):
        table = v34_data.DataTx(2400, 2400)
        self.assertEqual((table.b, table.K), (8, 0))
        with mock.patch.dict(os.environ, V34_NATIVE="1"):
            frames = v34_data.native_frames(table)
            with self.assertRaises(ValueError):
                frames.send(bytes(7), [0], (table.z, table.conv.d, table.m4, table.x_hist), table.h, 2.0 ** table.w, 0)

    def test_training_symbols(self):
        for role in ("call", "answer"):
            for points in (4, 16):
                def run():
                    symbols, scrambler = v34_tx.trn_symbols(333, role, points)
                    return symbols.tolist(), list(scrambler.reg)
                old, new = self.both(run)
                self.assertEqual(old, new)

    def test_echo_path(self):
        rng = np.random.default_rng(3)
        t = np.arange(8000)
        probe = sum(np.cos(2 * np.pi * f * t / 8000 + f) for f in v34_call.L_TONES) * 100
        probe[4000:] /= 2                                                            # L1, then L2 6 dB below it
        for delay in (700, 1203):
            heard = np.zeros(9500)
            path = 0.2 * np.hanning(9)
            echo = np.convolve(probe, path)
            heard[delay:delay + len(echo)] = echo[:len(heard) - delay]
            heard += rng.normal(0, 1, len(heard))

            def run():
                canceller = v34_echo.FarEchoCanceller()
                canceller.push_tx(probe)
                canceller.process(heard, 0)
                found = canceller.train(2500, 8000, delay - 150, delay + 150, (0, 8000), 4000)
                return found, canceller.w.copy()
            (old, w0), (new, w1) = self.both(run)
            self.assertTrue(old["enabled"], old)
            self.assertEqual(old, new)
            self.assertLess(np.max(np.abs(w0 - w1)), 1e-9)


@unittest.skipUnless(dsp_native.load("v34_training"), "the compiled module is not installed")
class NativeTrainingTests(unittest.TestCase):
    """The training signals of both phases, read symbol by symbol and in runs: the same decisions and events, and an
    equalizer in the same place after every packet."""
    BAUD, FC, P3 = 24000 / 7, 1959.0, 144 + 288
    GAINS = .003, 5e-8, .1                                    # what V34Caller sets for phase 4
    EQ = "k dt vel phase freq cf _n slips last_input_power last_transport_tainted timing_mode".split()

    def audio(self, points=16, ppm=0., noise=10., burst=None):
        first, scrambler = v34_tx.trn_symbols(1400, "answer")
        j, _ = v34_tx.j_symbols(v34_tx.J["J_16PT" if points == 16 else "J_4PT"], 25, "answer", scrambler,
                                v34_tx.trn_last_rotation(first, 4))
        second, scrambler = v34_tx.trn_symbols(1500, "answer", constellation=points)
        bits = sum([v34_mp.build_mp(1, max_c2a=14, max_a2c=14, mask=(1 << 14) - 1, precoder=[0] * 6, ack=ack)
                    for ack in (0, 1, 1)], [])
        mp, z = v34_tx.bit_symbols(bits, "answer", scrambler, z0=v34_tx.trn_last_rotation(second, points),
                                   constellation=points)
        e, _ = v34_tx.bit_symbols([1] * 20, "answer", scrambler, z0=z, constellation=points)
        level = np.sqrt(v34_tx.constellation_power(4) / v34_tx.constellation_power(points))
        symbols = np.concatenate([v34_tx.s_signal(128), v34_tx.s_signal(16, True), v34_rx.pp_reference()[:288], first, j,
                                  np.r_[second, mp, e, second[:200]] * level])
        x = np.real(v34_tx.qam_modulate(symbols, self.BAUD * (1 + ppm * 1e-6), self.FC + .4, 1.0))
        x = np.convolve(np.r_[np.zeros(400), x, np.zeros(400)], [.1, 1., -.2, .05])[:len(x) + 800]
        x *= 2000 / np.sqrt(np.mean(x ** 2))
        rng = np.random.default_rng(1)
        x += rng.normal(0, noise, len(x))
        if burst:
            at, count, size = burst
            x[at:at + count] = rng.normal(0, size, count)[:len(x) - at]
        return x, self.P3 + 1400 + len(j)

    def place(self, eq):
        return [complex(getattr(eq, name)) if not isinstance(getattr(eq, name), str) else getattr(eq, name)
                for name in self.EQ] + [complex(-1 if eq.c0 is None else eq.c0), eq.h.copy(), eq.last_window.copy()]

    def receive(self, native, x, start, points, packet, clock, gradient, off, echo=False):
        """Both receivers, a packet at a time. ``off``: how far the taps'
        centre is taken to be from its place when phase 4 starts. ``echo``: the echo canceller follows phase 4 as on a
        call. Returns what they found and the equalizer after each packet."""
        runs, places = [], []
        heard = self.heard = []
        canceller = types.SimpleNamespace(enabled=True, learner=None, moves=0, trainings=0, bypass=False, _known=[],
                                          waves=0)
        if echo == "learned":
            canceller.learner = types.SimpleNamespace(SIZE=2048, clear=lambda: None)

        def track_known(wave, first, symbols=0, response=None):
            heard.append((first, np.array(wave), symbols, 0 if response is None else response()))
            canceller.waves += 1
            moved = canceller.waves == 4                      # what was gathered before a move or a new fit is dropped
            canceller.moves += moved
            return 120 * moved

        def learn(wave, first, power, symbols, response):
            heard.append((first, np.array(wave), symbols, power))
            canceller.trainings += canceller.waves == 7
        canceller.track_known, canceller.learn = track_known, learn
        engine = types.SimpleNamespace(_ec=canceller)

        def counted(*arguments):
            run = v34_native.training(*arguments)
            if run is None:
                runs.append(0)
                return None
            back_to = run.back_to

            def taken(count):                                 # the rest of the run is read again
                runs.append(count)
                back_to(count)
            run.back_to = taken
            return run

        from native_runtime import NATIVE_ENV
        settings = {k: v for k, v in NATIVE_ENV.items() if k.startswith("V34_")}
        settings["V34_NATIVE"] = native
        with mock.patch.dict(os.environ, settings), mock.patch.object(v34_rx, "_training_run", counted):
            R = v34_rx.Phase3Rx(self.BAUD, self.FC, "answer")
            self.assertIsNotNone(R.acquire(x, search=3000))
            R._z = R.update_baseband(x)
            role = R.train_trn_widening(12)[1]
            third = v34_rx.Phase3Receiver(R, role=role)
            while third.j is None and third.eq.k < start:
                third.feed(packet)
                places.append(self.place(third.eq))
            self.assertGreaterEqual(sum(runs), 1000 * int(native))
            runs.append("phase 4")
            if off:
                third.eq.c0 = off
            fourth = v34_rx.Phase4Receiver(R, start, role, third.eq, points)
            fourth.eq.ktp, fourth.eq.kti, fourth.eq.mu = self.GAINS
            if clock or gradient:
                fourth.observer = v34_receive_dsp.ReceiveDsp(types.SimpleNamespace(), trn_clock=clock,
                                                             trn_gradient='auto' if gradient else False)
            if clock:
                keep, make = fourth.observer.clock, fourth.observer.clock._fit_steps
                keep.kept = keep.rows

                def fitted(receiver, rows, expected):
                    keep.kept = rows
                    return make(receiver, rows, expected)
                keep._fit_steps = fitted
            while fourth.b1_symbol is None and fourth.eq.k < fourth.eq.available():
                before = fourth.eq.k
                fourth.feed(v34_mp.parse_mp, max_symbols=packet)
                if fourth.eq.k == before:
                    break
                if echo:
                    v34_call.follow_echo_in_phase4(engine, fourth, 0)
                if fourth.trn_end is None:
                    self.trn_packets = len(places)
                places.append(self.place(fourth.eq))
        self.assertEqual((canceller.moves, canceller.trainings), (bool(echo), echo == "learned"))
        self.assertGreater(canceller.waves, 9 * bool(echo) - 1)       # and more to hear after both
        return third, fourth, runs[runs.index("phase 4") + 1:], places

    def same(self, a, b, where, places=1e-7):
        a, b = np.asarray(a), np.asarray(b)
        self.assertEqual(a.shape, b.shape, where)
        self.assertLessEqual(np.max(np.abs(a - b), initial=0), places * (1 + np.max(np.abs(b), initial=0)), where)

    def compare(self, x, start, points=16, packet=69, clock=True, gradient=False,
                off=0., least=1400, echo=False):
        a3, a4, none, a = self.receive("0", x, start, points, packet, clock, gradient, off, echo)
        old_waves = self.heard
        b3, b4, runs, b = self.receive("1", x, start, points, packet, clock, gradient, off, echo)
        new_waves = self.heard
        self.assertEqual([(x[0], x[2]) for x in old_waves], [(x[0], x[2]) for x in new_waves])
        self.assertEqual(len(old_waves) > 8, bool(echo))
        for p, q in zip(old_waves, new_waves):
            self.same(p[1], q[1], "error wave", 1e-6)
            self.same(p[3], q[3], "response or power", 1e-6)
        self.assertEqual(sum(none), 0)
        self.assertGreater(sum(runs), least)
        self.assertEqual(len(a), len(b))
        for number, (old, new) in enumerate(zip(a, b)):
            # MP and E: a symbol at a time they are read off the trajectory grid, in runs exactly
            near = 1e-7 if number <= self.trn_packets else 3e-4
            for name, p, q in zip(self.EQ + ["c0", "taps", "window"], old, new):
                if isinstance(p, str):
                    self.assertEqual(p, q, (number, name))
                else:
                    self.same(p, q, (number, name), near)
        for name in ("idx", "mismatch", "j", "_end_est", "_false_ends", "_min_end"):
            self.assertEqual(getattr(a3, name), getattr(b3, name), name)
        for name in ("idx", "qidx", "mismatch", "trn_end", "_end_est", "_next_trn_scan", "bits", "frames",
                     "b1_symbol", "e_span", "mp_spans", "_near"):
            self.assertEqual(getattr(a4, name), getattr(b4, name), name)
        self.assertEqual(*[r.trn_start and vars(r.trn_start) for r in (a4, b4)])
        self.same(a4.trn_errors, b4.trn_errors, "errors")
        self.same(a4._last, b4._last, "last symbol", 3e-4)
        self.same(a4._sq or 0, b4._sq or 0, "power", 3e-4)
        self.assertEqual(len(a4.trn_rows), len(b4.trn_rows))
        for p, q in zip(a4.trn_rows, b4.trn_rows):
            self.assertEqual((p[0], p[2]), (q[0], q[2]))
            self.same(p[1], q[1], "row")
        guards = [r.eq._input_guard for r in (a4, b4)]
        for name in ("armed", "holding", "events", "held_symbols"):
            self.assertEqual(*[getattr(guard, name) for guard in guards], name)
        self.same(*[guard.reference for guard in guards], "reference")
        if clock:
            old, new = [r.observer.clock.kept for r in (a4, b4)]
            self.assertIn(len(new) - len(old), range(65))   # the Python one leaves out what its first grid covers
            for p, q in zip(old, list(new)[len(new) - len(old):]):
                self.assertEqual(p["index"], q["index"])
                for name in ("dt", "rotation", "taps", "window"):
                    self.same(p[name], q[name], name)
                self.same(p["positions"] + p["origin"], q["positions"] + q["origin"], "positions")
            models = [r.observer.clock.model for r in (a4, b4)]
            self.assertEqual(*[m and (m["accepted"], m.get("reason")) for m in models])
            for name in ("offset_samples", "samples_per_symbol_correction") if models[0] else ():
                self.same(*[m.get(name, 0) for m in models], name, 1e-6)
        return b3, b4, runs

    def test_both_constellations_to_the_first_data_symbol(self):
        for points in (4, 16):
            for packet in (1, 7, 69, 400):
                with self.subTest(points=points, packet=packet):
                    x, start = self.audio(points)
                    third, fourth, runs = self.compare(x, start, points, packet)
                    self.assertIsNotNone(third.j)
                    self.assertEqual(fourth.trn_end, 1500)
                    self.assertTrue(fourth.frames)
                    self.assertIsNotNone(fourth.b1_symbol)

    def test_the_echo_canceller_hears_every_error(self):
        for points in (4, 16):
            for packet in (7, 69, 400):
                with self.subTest(points=points, packet=packet):
                    x, start = self.audio(points)
                    self.compare(x, start, points, packet, echo="learned", least=1400)
                    _, fourth, runs = self.compare(x, start, points, packet, echo=True, least=1400)
                    self.assertIsNotNone(fourth.b1_symbol)
                    self.assertGreater(sum(runs), .98 * (fourth.eq.k - start))        # all but a few in runs

    def test_a_far_clock_and_slips(self):
        for ppm, off in ((400., 0.), (-400., 0.), (100., 3.), (-100., -3.)):
            for packet in (1, 69):
                with self.subTest(ppm=ppm, off=off, packet=packet):
                    x, start = self.audio(ppm=ppm)
                    _, fourth, _ = self.compare(x, start, packet=packet, off=off, least=1000)
                    self.assertEqual(fourth.eq.slips > 0, off != 0)

    def test_the_timing_moves_the_last_symbol_there_is_audio_for(self):
        from native_runtime import NATIVE_ENV
        x, start = self.audio()
        moved = 0
        with mock.patch.dict(os.environ, {k: v for k, v in NATIVE_ENV.items() if k.startswith("V34_")}, V34_NATIVE="1"):
            R = v34_rx.Phase3Rx(self.BAUD, self.FC, "answer")
            self.assertIsNotNone(R.acquire(x, search=3000))
            whole = R._z = R.update_baseband(x)
            R.train_trn_widening(12)
            for cut in np.arange(2000, 2030):
                for off in (-1.4, 1.4):
                    ends = []
                    for native in (False, True):
                        R._z = whole
                        eq = v34_rx.SymbolEq(R, self.P3)
                        eq._input_guard = None
                        eq.ktp, eq.kti, eq.mu = self.GAINS
                        eq.cf, eq.c0, eq.calpha = off, 0., 0.                     # it keeps pulling one way
                        R._z = whole[:cut]
                        first = eq.available()
                        if native:
                            while (run := v34_native.training(eq, None, eq.available())) is not None:
                                run.back_to(len(run))
                        else:
                            while eq.k < eq.available():
                                eq.step(decide=v34_rx.decide4)
                        moved += eq.k != first
                        ends.append((eq.k, eq.dt))
                    self.same(ends[1], ends[0], (cut, off))
        self.assertGreater(moved, 0)

    def test_more_than_one_run_can_hold(self):
        from native_runtime import NATIVE_ENV

        class Receiver(v34_rx.Phase4Receiver):
            _look_for_trn_end = lambda self: None
        x, start = self.audio()
        runs = []

        def counted(*arguments):
            run = v34_native.training(*arguments)
            runs.append(0 if run is None else len(run))
            return run
        with mock.patch.dict(os.environ, {k: v for k, v in NATIVE_ENV.items() if k.startswith("V34_")}, V34_NATIVE="1"), \
                mock.patch.object(v34_rx, "_training_run", counted):
            R = v34_rx.Phase3Rx(self.BAUD, self.FC, "answer")
            self.assertIsNotNone(R.acquire(x, search=3000))
            R._z = R.update_baseband(x)
            R.train_trn_widening(12)
            R._z = np.tile(R._z, 17)
            receiver = Receiver(R, start, "answer", v34_rx.SymbolEq(R, start))
            receiver.eq._input_guard.arm()
            receiver.feed(v34_mp.parse_mp)
        self.assertGreater(len(receiver.idx), 1 << 16)
        self.assertGreater(sum(runs), 1 << 16)

    def test_lost_audio_and_bursts(self):
        for burst in ((3500, 160, 0.), (3500, 480, 0.), (4000, 200, 3000.), (7500, 160, 0.), (8500, 200, 3000.),
                      (9400, 500, 3000.)):
            for points in (4, 16):
                with self.subTest(burst=burst, points=points):
                    self.compare(*self.audio(points, burst=burst), points)

    def test_noise_with_many_wrong_decisions(self):
        for points, noise in ((4, 700.), (16, 350.)):
            for gradient in (False, True):
                with self.subTest(points=points, gradient=gradient):
                    self.compare(*self.audio(points, noise=noise), points, gradient=gradient,
                                 least=500 if gradient else 1400)

    def test_without_an_observer_and_with_the_decision_gradient(self):
        self.compare(*self.audio(), clock=False)
        _, fourth, _ = self.compare(*self.audio(burst=(8800, 60, 2500.)), gradient=True)
        self.assertIsNotNone(fourth.observer._gradient_first_error)


if __name__ == "__main__":
    unittest.main()
