"""What watches the line in V.34 data mode gives the same compiled (V34_NATIVE=1) as in Python."""
import collections
import math
import os
import random
import types
import unittest
from unittest import mock

import numpy as np

import dsp_native
import pcm_slip
import v34_echo
import v34_rate_live
import v34_rollback
import v34_rx
import v34_tx
from test_v42_layer import BitEngine
from v42_lapm import FLAG_BITS, V42Link


def both(work):
    """The result of ``work`` in Python and compiled."""
    out = []
    for switch in '01':
        with mock.patch.dict(os.environ, V34_NATIVE=switch):
            out.append(work())
    return out


@unittest.skipUnless(dsp_native.load('v34_framing'), 'the compiled module is not installed')
class NativeWatchTests(unittest.TestCase):
    def test_spread_to_the_last_bit(self):
        rng = np.random.default_rng(1)
        cases = [rng.normal(size=n) for n in (1, 2, 3, 10, 1281, 1282)]
        cases += [np.zeros(7), np.round(rng.normal(size=400)), np.array([1., -0., 0., -1.]), np.array([1e300, -1e300])]
        for values in cases:
            self.assertEqual(*both(lambda: v34_echo.spread(values)))
        self.assertTrue(all(math.isnan(v) for v in v34_echo.spread(np.array([1., math.nan, 2.]))))
        for got in both(lambda: v34_echo.spread(np.array([1., math.nan, 2.]))):
            self.assertTrue(all(math.isnan(v) for v in got))

    def test_another_build_of_the_module_is_not_used(self):
        import el_modem_dsp
        self.assertEqual(el_modem_dsp.REVISION, dsp_native.REVISION)
        with mock.patch.object(el_modem_dsp, 'REVISION', dsp_native.REVISION - 1):
            self.assertIsNone(dsp_native.load.__wrapped__('v34_echo_moved'))
        self.assertIs(dsp_native.load.__wrapped__('v34_echo_moved'), el_modem_dsp)

    def test_error_wave_places_on_whole_samples(self):
        wave = dsp_native.load('v34_error_wave').v34_error_wave
        for centres in ([.1], [.1, 1.1], [-.1], [1e4 + .1]):                  # the sums round to a whole number, or just miss
            for offset in (-.1, -.10000000000000002, .1, .9, math.nextafter(.9, 0)):
                first, got, power = wave(np.array([(centre, 0., 1., 0.) for centre in centres]), np.array([offset]),
                                         np.array([1 + 0j]), 0.)
                want = np.zeros(len(got))
                for centre in centres:
                    at = math.floor(centre + offset)
                    want[at - first] += 1 - (centre + offset - at)
                    want[at - first + 1] += centre + offset - at
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)
                self.assertEqual(power, len(centres))

    def test_places_that_can_not_be(self):
        wave, displaced = (getattr(dsp_native.load(name), name) for name in ('v34_error_wave', 'v34_displaced'))
        for far in (1e308, 1e7):
            with self.subTest(far), self.assertRaises(ValueError):
                wave(np.array([(far, 0., 1., 0.), (0., 0., 1., 0.)]), np.array([0., far]), np.ones(2, complex), 0.)
        read = lambda offsets: displaced(np.ones(900, complex), np.array(offsets), np.ones(3, complex), (0., 2.5), (0., 0., 0.),
                                         (0., 0.), 800., [0.], [0.], 32, None)
        self.assertEqual(len(read([0., 1., 100.])), 1)
        for offsets in ([0., 100., 1.], [0., math.nan, 1.]):
            with self.subTest(offsets), self.assertRaises(ValueError):
                read(offsets)

    def test_faint_after_loud(self):
        """The search for S judges each place by its own energy, whatever was loud just before it."""
        match = dsp_native.load('v34_first_match').v34_first_match
        self.assertIsNone(match(np.array([32767, 1e-4, 0], complex), np.ones(2, complex), .9))
        rng, found = np.random.default_rng(4), 0
        for case in range(300):
            pattern = np.exp(1j * rng.uniform(0, 7, rng.integers(2, 40)))
            z = (rng.normal(size=200) + 1j * rng.normal(size=200)) * 1e-3
            z[:rng.integers(1, 60)] *= 1e8
            at = int(rng.integers(0, 200 - len(pattern)))
            z[at:at + len(pattern)] += pattern * .003
            score = [abs(np.vdot(pattern, near)) / math.sqrt(np.sum(abs(near)**2) * np.sum(abs(pattern)**2) + 1e-9)
                     for near in np.lib.stride_tricks.sliding_window_view(z, len(pattern))]
            good = np.flatnonzero(np.array(score) > .8)
            got = match(z, pattern, .8)
            self.assertEqual(got and got[0], int(good[0]) if len(good) else None)
            found += len(good) > 0
        self.assertGreater(found, 100)

    def test_displaced_reads(self):
        """The decision error at every displacement, with our echo left alone, moved, and moved to where nothing is known."""
        rng, best = np.random.default_rng(2), []
        for case, baud in enumerate((2400., 2400 * 8 / 7, 2800., 3000., 3200., 24000 / 7) * 2):
            spl = 8000 / baud
            R = types.SimpleNamespace(spl=spl, fc=1829., lag=3.3, LEAD=2, delay=1, _bb_origin=1000)
            eq = types.SimpleNamespace(R=R, L=48, span=12, _filter_future=40, _native_interp=False)
            taps = np.zeros(48, complex)
            taps[23:26] = .01, 1, .01j
            state = dict(k=2000, dt=.37, phase=1.1, h=taps)
            slip = types.SimpleNamespace(eq=eq, _turn=lambda blocks: 2 * math.pi * R.fc * blocks * pcm_slip.BLOCK / 8000)
            first, freq, vel = R.lag + 3 * spl - 1000 + .37, 2e-4, (0., 3e-6)[case > 5]
            points = 2 * rng.integers(-5, 5, 4000) + 1 + 1j * (2 * rng.integers(-5, 5, 4000) + 1)
            size = int(first + 2300 * spl)
            k = np.arange(4000)
            on = first + k * spl + vel * (k - 2000)                           # a stream that is in place, roughly shaped
            wave = np.interp(np.arange(size), on, points.real) + 1j * np.interp(np.arange(size), on, points.imag)
            R._z = wave * np.exp(1j * (1.1 + freq * np.interp(np.arange(size), on, k - 2000.)))
            R._z += rng.normal(size=size) * .1
            fixes = {}

            def fix(b, lo, hi):
                if b == 5:
                    return None
                begin, z = fixes.setdefault(b, (lo - 3000, rng.normal(size=6000) * b * .1 + 0j))
                return z[lo - begin:hi - begin]

            slip._echo_fix = fix
            blocks = np.arange(-20, 21)
            for symbols in (32, 128):
                for echo in (None, np.zeros(41, int), blocks % 7, np.full(41, 5)):
                    a, b = both(lambda: pcm_slip.UpstreamSlip._nmse(slip, state, freq, vel, blocks, symbols, echo))
                    np.testing.assert_allclose(b, a, rtol=1e-6)
                    self.assertEqual(np.isinf(b).tolist(), [False] * 41 if echo is None else (echo == 5).tolist())
                    best.append((int(np.argmin(a)), int(np.argmin(b))))
            state['dt'] = math.nan
            self.assertTrue(np.isinf(pcm_slip.UpstreamSlip._nmse(slip, state, freq, vel, blocks, 32)).all())
        self.assertTrue(all(a == b for a, b in best))
        self.assertGreater(sum(a == 20 for a, _ in best), 12)

    def test_framing(self):
        rng = np.random.default_rng(3)
        for period, half, alias in ((336, 24, 1), (420, 30, 1), (448, 32, 5)):
            detector = types.SimpleNamespace(P=half // 2, _inv=rng.integers(0, 2, period // half).tolist(), inv_offset=3,
                                             heard=None)
            a, b = (pcm_slip.FrameSync(detector, alias, 40) for _ in range(2))
            at = 7
            for block in range(260):
                count = int(rng.integers(half, half + 20))
                if block == 90:
                    at += 5                                                   # a gap
                rows = [(at + i, *(rng.normal(size=2) * 9 + 1j * rng.normal(size=2) * 9)) for i in range(count)]
                at += count
                found = []
                for sync, switch in ((a, '0'), (b, '1')):
                    detector.heard = sync.detector.heard = collections.deque(rows, maxlen=sync.keep)
                    with mock.patch.dict(os.environ, V34_NATIVE=switch):
                        found.append(sync.look())
                self.assertEqual(*found)
                np.testing.assert_array_equal(a.checks, b.checks)
                self.assertEqual((a.next, a._last), (b.next, b._last))
            n, clear = len(a.checks), 0                                       # and what a displaced stream gives
            for wrong in (0, .05, .1, .2, .3, .4, .5) * 6:
                place = int(rng.integers(len(a.expected)))
                a.checks = a.expected[place][(np.arange(n) + a.next - n) % period] ^ (rng.random(n) < wrong)
                old, new = both(a._clear)
                self.assertEqual(old, new)
                clear += new is not None and new[0] == place
                if not wrong:
                    self.assertEqual(new[0], place)
            self.assertGreater(clear, 12)
            for far in (1e10, -1e15):                                         # a point of no constellation
                old, new = both(lambda: a._parity([(i, 1 + 1j, complex(far, 1)) for i in range(9)]).tolist())
                self.assertEqual(old, new)

    def test_error_wave(self):
        rng = np.random.default_rng(4)
        heard = []
        eq = types.SimpleNamespace(R=types.SimpleNamespace(fc=1829., spl=2.5), _offs=(np.arange(48) - 24) * 1.25,
                                   h=rng.normal(size=48) + 1j * rng.normal(size=48))
        canceller = types.SimpleNamespace(moves=0, trainings=0, bypass=False, enabled=False, learner=None,
                                          track_known=lambda wave, first: heard.append((first, wave)) or 0)
        rows = np.array([(70000 + k * 2.5003, .01 * k, *rng.normal(size=2)) for k in range(100)])
        for learner in (None, types.SimpleNamespace(SIZE=4096, searched=False)):
            canceller.learner, learned = learner, []
            canceller.track_known = lambda wave, first, *more: heard.append((first, wave)) or 0
            canceller.learn = lambda wave, first, power, symbols, response: learned.append((power, symbols, response()))
            for switch in '01':
                tap = v34_rate_live.KnownSignalEcho(canceller, eq, 1234)
                tap.h = eq.h
                self.assertEqual(tap.after_run(rows), 0)
                with mock.patch.dict(os.environ, V34_NATIVE=switch):
                    tap._correlate()
                self.assertEqual(len(tap.rows), 0)
            (first, a), (again, b) = heard[-2:]
            self.assertEqual(first, again)
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-8)
        (power, count, response), (other, same, passed) = learned
        self.assertAlmostEqual(power, other, 9)
        self.assertEqual((count, same), (100, 100))
        np.testing.assert_allclose(passed, response, rtol=0, atol=1e-9 * response.max())


class IdleFlagTests(unittest.TestCase):
    """Flags queued in one go: the same bits, at the same time, as one flag after the other."""

    @staticmethod
    def layer(link):
        engine = BitEngine(True)
        engine._v42, engine.v42_mode = link, 'lapm'
        return engine

    def test_same_bits_and_state(self):
        for seed in range(6):
            rng = random.Random(seed)
            links = []
            for _ in range(2):
                link = V42Link(True, detect=False)
                link._started, link.state = True, 'lapm'
                link._start_t403()
                links.append(link)
            layers = [self.layer(link) for link in links]
            sent = [[], []]
            with mock.patch.object(links[1], 'queue_idle_flags', lambda limit: 0):
                for step in range(1500):
                    count, what = rng.choice((55, 66, 79, 640)), rng.random()
                    for layer, link, out in zip(layers, links, sent):
                        if what < .03:
                            link.write(bytes(range(40)))
                        elif what < .06 and link._unacked:
                            link._on_frame(bytes((link.rsp_addr, 1, link.vs << 1)))          # RR: all of it
                        elif what < .07:
                            link._probe = 'asked'
                        out += layer.v42_tx_bits(count)
                    if sent[0] != sent[1] or links[0].bits_sent != links[1].bits_sent:
                        self.fail(f'seed {seed}, step {step}')
                    sent = [[], []]
                    names = ('state', '_t401_at', '_t403_at', 'vs', '_poll_out', '_tries', 'stats')
                    a, b = ([getattr(link, name) for name in names] for link in links)
                    self.assertEqual(a, b)
                    self.assertEqual(layers[0]._v42_bits, layers[1]._v42_bits)
                    self.assertLess(len(links[0]._tx), max(9, 8 * 60 * 3))

    def test_asks_the_scheduler_where_there_is_something_to_do(self):
        link = V42Link(True, detect=False)
        link._establish_at = link.bits_sent + 1
        self.assertEqual(link.queue_idle_flags(80), 0)                       # XID is due
        link._establish_at += 17
        self.assertEqual(link.queue_idle_flags(800), 24)                     # flags until then
        link._tx.clear()
        link._started, link.state = True, 'lapm'
        self.assertEqual((link.queue_idle_flags(75), list(link._tx)), (80, FLAG_BITS * 10))
        link._tx.clear()
        link._t403_at = link.bits_sent + 1 + 17                              # runs out during the third flag
        self.assertEqual(link.queue_idle_flags(800), 24)
        link._tx.clear()
        link._t403_at = link.bits_sent + 1
        self.assertEqual(link.queue_idle_flags(800), 0)
        link._t403_at = None
        for name in ('_need_rej', '_ack_pending', '_txq'):
            with mock.patch.object(link, name, bytearray(b'x') if name == '_txq' else True):
                self.assertEqual(link.queue_idle_flags(80), 0, name)


class LookingForSTests(unittest.TestCase):
    def test_only_what_is_new(self):
        """The watch for S finds in the newest audio what it would find in all of it, at the same block."""
        rng, flips = np.random.default_rng(12), 0
        for case in range(24):
            baud, fc = ((24000 / 7, 13500 / 7), (3200., 1920.), (2400., 1800.))[case % 3]
            x = rng.normal(0, 200, 6400)
            s = v34_tx.qam_modulate(np.r_[v34_tx.s_signal(128), v34_tx.s_signal(16, True)], baud, fc, 900.)
            at = int(rng.integers(500, 5000))
            x[at:at + len(s)] += s[:len(x) - at]
            engine = types.SimpleNamespace(_rx_origin=0, rx_t=0, _ec=None)
            watch = v34_rate_live.ConnectedRate.__new__(v34_rate_live.ConnectedRate)
            watch.engine, watch.source = engine, 0
            watch.eq = types.SimpleNamespace(R=v34_rx.Phase3Rx(baud, fc))
            looked = []
            detect = v34_rx.detect_s_flip
            for end in range(160, len(x) + 1, 160):
                engine.rx_t, engine._rx = end, x[:end]
                want = detect(x[max(0, end - 800):end], fc, baud)
                want = want is not None and want[0] == 'flip'
                with mock.patch.object(v34_rx, 'detect_s_flip', lambda x, *a: looked.append(end) or detect(x, *a)):
                    try:
                        got = watch._boundary() is not None
                    except TypeError:                            # goes on to where the symbols are: not known here
                        got = True
                self.assertEqual(got, want, (case, end))
                flips += got
            self.assertLess(len(looked), 16)                     # of 40: the first, and while there is an S
        self.assertGreater(flips, 20)


class MedianTests(unittest.TestCase):
    def test_as_numpy_has_it(self):
        rng = np.random.default_rng(2)
        for n in (1, 2, 3, 8, 63, 64):
            values = rng.normal(size=n).tolist()
            self.assertEqual(v34_rollback.median(values), float(np.median(values)))


if __name__ == '__main__':
    unittest.main()
