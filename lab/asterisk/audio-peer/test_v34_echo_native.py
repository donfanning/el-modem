"""The search for our own echo in V.34 data mode gives the same compiled (V34_NATIVE=1) as in Python."""
import math
import os
import unittest
from unittest import mock

import numpy as np

import dsp_native
import pcm_slip
import v34_echo
from test_pcm_slip import V34EchoWithStepTests
from test_v34_echo import probed
from test_v34_watch_native import both

R = v34_echo.TRACK_RANGE


def share(u):
    """What broadband compares with MIN_SPREAD."""
    total, squares = v34_echo._power_sums(u * v34_echo._hann(len(u)))
    return total ** 2 / ((len(u) // 2 + 1) * squares) if squares else 0.


@unittest.skipUnless(dsp_native.load('v34_echo_moved'), 'the compiled module is not installed')
class NativeEchoTests(unittest.TestCase):
    def test_broadband(self):
        rng, near, answers = np.random.default_rng(1), 0, []
        for case, n in enumerate((1, 2, 3, 16, 31, 33, 160, 257, 1024, 1025, 1567, 1568, 1601, 2048, 3407, 3408, 4099) * 12):
            t = np.arange(n)
            noise, tone = rng.normal(size=n) * 100, 4000 * np.cos(2 * math.pi * rng.uniform(300, 3700) * t / 8000 + 1)
            if case % 3 == 0:                                                 # narrower than the band, as our data is
                noise = np.convolve(noise, np.sinc(np.arange(-20, 21) * .3))[:n]
            if case % 4 == 1:
                noise[:rng.integers(0, n + 1)] = 0                            # part of it silence
            lo, hi = 0., 1.                                                   # as much tone as brings it near the limit
            if share(noise) > v34_echo.MIN_SPREAD > share(tone):
                for _ in range(40):
                    middle = (lo + hi) / 2
                    lo, hi = (middle, hi) if share(noise + middle * tone) > v34_echo.MIN_SPREAD else (lo, middle)
            for u in (noise, tone, np.zeros(n), *(noise + lo * f * tone for f in (.9, .99, .9999, 1.0001, 1.01, 1.1))):
                old, new = both(lambda: bool(v34_echo.broadband(u)))
                if abs(share(u) / v34_echo.MIN_SPREAD - 1) > 1e-9:
                    self.assertEqual(old, new, (case, n, share(u)))
                near += abs(share(u) / v34_echo.MIN_SPREAD - 1) < .01
                answers.append(new)
        self.assertGreater(near, 100)
        self.assertTrue(100 < sum(answers) < len(answers) - 100)
        self.assertEqual(both(lambda: bool(v34_echo.broadband(np.full(500, math.nan)))), [False, False])
        pulses = np.zeros(3407)                                               # a transform of another length says yes
        pulses[851:855] = pulses[2555:2559] = 1
        self.assertAlmostEqual(share(pulses), .18614, places=5)
        self.assertEqual(both(lambda: bool(v34_echo.broadband(pulses))), [False, False])

    def test_correlation(self):
        rng = np.random.default_rng(5)
        for n in (1, 7, 80, 160, 255, 256, 257, 320, 1000, 2000):
            y, x = rng.normal(size=2 * R + n) * 100, rng.normal(size=n) * 1000
            (c, en), (d, other) = both(lambda: v34_echo.FarEchoCanceller._lags(y, x))
            self.assertEqual((len(d), len(other)), (2 * R + 1, 2 * R + 1))
            np.testing.assert_allclose(d, c, rtol=0, atol=1e-10 * np.linalg.norm(y) * np.linalg.norm(x))
            np.testing.assert_allclose(other, en, rtol=0, atol=1e-6)

    def test_looking_for_the_path(self):
        """The same path at every step of the search, also where it goes on past the end of what was asked."""
        for delay, level, off in ((2963, 20, 120), (2900, 26, -300), (701, 14, 40), (2963, 20, 1100), (2963, 20, -1000), (2963, 90, 0)):
            with self.subTest(delay=delay, level=level, off=off):
                ec, asked = probed(delay, level, off)

                def search():
                    steps, seen = ec.fit_steps(*asked), []
                    while True:
                        try:
                            step = next(steps)
                        except StopIteration as end:
                            return seen, end.value
                        if 'delay' in step:
                            seen.append((step['delay'], step['score']))
                (seen, fit), (other, new) = both(search)
                self.assertEqual([d for d, _ in seen], [d for d, _ in other])
                np.testing.assert_allclose([s for _, s in other], [s for _, s in seen], rtol=0, atol=1e-4)
                self.assertEqual((new['worth'], new['first'], new['searched']), (fit['worth'], fit['first'], fit['searched']))
                np.testing.assert_allclose(new['taps'], fit['taps'], rtol=0, atol=1e-9)

    def test_scores_of_places_it_can_not_read(self):
        scores = dsp_native.load('v34_echo_scores').v34_echo_scores
        sent, heard = np.random.default_rng(2).normal(size=(2, 500))
        self.assertEqual(scores(sent, heard, 8, 1e-6, []), [])
        self.assertEqual(len(scores(sent, heard, 8, 1e-6, [(0, 0, 400, 0, 400), (93, 100, 400, 399, 400)])), 2)
        huge = 2 ** 63
        for place in ((94, 100, 400, 0, 400), (0, 101, 400, 0, 400), (0, 0, 0, 0, 0), (0, 0, 9, 4, 4), (0, 0, 9, 0, 10),
                      (huge, 0, huge, 0, 1), (0, huge, huge, 0, 1)):
            with self.subTest(place=place), self.assertRaises(ValueError):
                scores(sent, heard, 8, 1e-6, [place])
        with self.assertRaises(ValueError):
            scores(sent, heard, 0, 1e-6, [(0, 0, 400, 0, 400)])
        with self.assertRaises(ValueError):                      # silence sent: no path to find
            scores(np.zeros(500), heard, 8, 1e-6, [(0, 0, 400, 0, 400)])

    @staticmethod
    def canceller(rng, tail=False):
        """One with a path, and our transmit; what arrived is made by ``arrived``."""
        ec = v34_echo.FarEchoCanceller()
        ec.w[30:90] = rng.normal(size=60) / 8
        ec.enabled, ec.d0 = True, 900
        sent = rng.normal(size=12000) * 100
        sent[:int(rng.choice((0, 0, 0, 6000, 9000)))] = 0                     # we were silent
        ec.push_tx(sent)
        return ec

    @staticmethod
    def arrived(ec, rng, begin, n, at, noise, strength=1.):
        """Samples ``begin``... with the echo ``at`` samples later than it was."""
        echo = strength * ec._regressors(begin, n, ec.d0 + at) @ ec.w
        return echo + rng.normal(size=n) * noise

    def test_places_in_what_arrives(self):
        """Packet after packet, both name the same places, in the same order."""
        rng, found, looked = np.random.default_rng(6), 0, 0
        for case in range(80):
            ec = self.canceller(rng)
            at, noise = int(rng.choice((0, 2, 3, -170, 400, 640, -640))), float(rng.choice((10, 100, 1000, 3000)))
            strength, begin = float(rng.choice((1, 1, .45, .55, 1.9, 2.1))), int(rng.choice((9000, 11200)))
            for packet in range(int(rng.integers(1, 13))):
                n0 = begin + packet * 160
                x = self.arrived(ec, rng, n0, 160, at, noise, strength)
                ec._recent.append((n0, *ec._lags(ec._modelled(n0 - ec.d0 - R, n0 + 160 - ec.d0 + R), x)))
            old, new = both(lambda: list(ec._supported(n0 + 160)))
            self.assertEqual(old, new, case)
            looked += 1
            found += R - at in new
        self.assertGreater(found, 15)
        self.assertLess(found, looked - 15)
        for bad in (1, R, 700):                                               # energy that is no number says nothing
            ec._recent[-1][2][bad] = math.nan
            self.assertEqual(*both(lambda: list(ec._supported(n0 + 160))))

    def test_places_in_the_decision_error(self):
        rng, found = np.random.default_rng(7), 0
        for case in range(80):
            ec = self.canceller(rng)
            ec.reach = [None, 40][case % 2]
            at, noise = int(rng.choice((0, 30, 100, -170, 400, 700))), float(rng.choice((10, 30, 100, 300)))
            batches = int(rng.integers(1, 20))
            for batch in range(batches):
                n0, n = 9000 + batch * 90, int(rng.integers(300, 400))
                there, here = (ec._regressors(n0, n, ec.d0 + move) @ ec.w for move in (at, 0))
                missed = (there - here if case % 5 else there) + rng.normal(size=n) * noise       # or: only more of it
                corr = ec._lags(ec._modelled(n0 - ec.d0 - R, n0 + n - ec.d0 + R), missed)[0]
                known = 1 if case % 7 == 0 and batch == 0 < batches - 1 else ec.d0                  # from before a move
                ec._known.append((known, corr, int(rng.choice((0, 200))), int(rng.choice((1281, 1281, 1281, 1000, 500)))))
            old, new = both(lambda: list(ec._missed()))
            self.assertEqual([row[:2] for row in old], [row[:2] for row in new], case)
            np.testing.assert_allclose([row[2:] for row in new], [row[2:] for row in old], rtol=1e-9)
            found += bool(new)
        self.assertTrue(10 < found < 65, found)

    def test_shares(self):
        rng, ec = np.random.default_rng(8), v34_echo.FarEchoCanceller()
        ec._blocks = [(rng.normal(size=1281), abs(rng.normal(size=1281)) * (i > 3), 1.) for i in range(20)]
        for spans in ([4], [20], [4, 5, 6, 7, 8, 10, 12, 14, 16, 20], [1, 1, 17]):
            old, new = both(lambda: [list(row) for row in ec._shares(spans)])
            np.testing.assert_allclose(new, old, rtol=1e-12)
        self.assertEqual(both(lambda: list(ec._shares([]))), [[], []])

    def test_a_path_is_learned_alike(self):
        """The same evidence, the same path after the same batch, and nothing where there is no echo."""
        for case, (level, count) in enumerate(((.05, 3000), (.05, 1481), (.012, 3000), (0., 3000))):
            told = []
            for switch in '01':
                rng = np.random.default_rng(case)
                learner = v34_echo.PathLearner(700, count)
                path = np.convolve(rng.normal(size=200) * np.exp(-np.arange(200) / 60), [1, -.5]) * level
                response = 1 / (1 + ((np.arange(2049) - 900) / 500.) ** 6)
                steps = []
                with mock.patch.dict(os.environ, V34_NATIVE=switch):
                    for _ in range(70):
                        n = int(rng.integers(300, 420))
                        sent = rng.normal(size=count - 1 + n) * 100
                        # the echo 500 samples after the first delay that is searched
                        echo = np.convolve(sent, path, 'valid')[-n - 500:][:n] if count > 700 else 0
                        wave = echo + rng.normal(size=n) * 8
                        found = learner.add(wave, sent, float(rng.uniform(20, 30)), 128, lambda: response)
                        steps.append((found, learner.path, learner.gains))
                told.append(steps)
            self.assertEqual(any(found for found, _, _ in told[1]), level > 0, case)
            for (a, had, gains), (b, has, other) in zip(*told):
                np.testing.assert_allclose(other, gains, rtol=1e-6)
                for one, two in ((a, b), (had, has)):
                    self.assertEqual(one is None, two is None)
                    if one is not None:
                        self.assertEqual((one[0], len(one[1])), (two[0], len(two[1])))
                        for x, y in zip(one[1:], two[1:]):
                            np.testing.assert_allclose(y, x, rtol=0, atol=1e-6 * np.max(np.abs(x)))


class KeptEchoTests(unittest.TestCase):
    """What is kept of our transmit through the path, and of the correction, is what working it out afresh gives."""

    def test_modelled(self):
        rng, ec = np.random.default_rng(3), v34_echo.FarEchoCanceller()
        ec.w = rng.normal(size=ec.L)
        ec.push_tx(rng.normal(size=3000))
        for step in range(400):
            end = ec._tx.end
            if step % 3 == 0:
                ec.push_tx(rng.normal(size=160))
            if step % 50 == 49:                                               # another path, of another length
                ec.L = int(rng.integers(40, 900))
                ec.w = rng.normal(size=ec.L)
            lo = int(end + rng.integers(-2500, 300))
            hi = lo + int(rng.integers(1, 1500))
            want = np.convolve(ec.tx_segment(lo - ec.L + 1, hi), ec.w, 'valid')
            for got in both(lambda: np.array(ec._modelled(lo, hi))):
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)

    def test_modelled_past_what_is_kept(self):
        ec = v34_echo.FarEchoCanceller()
        ec.w = np.ones(1)
        ec.L = 1
        ec.push_tx(np.arange(35000.))
        first = ec.estimate(0, 32000, 0)
        for lo, hi in ((23000, 32600), (24500, 33000), (100, 34000), (33900, 35100)):
            want = np.where(np.arange(lo, hi) < 35000, np.arange(float(lo), hi), 0)
            np.testing.assert_array_equal(ec.estimate(lo, hi - lo, 0), want)
        np.testing.assert_array_equal(first, np.arange(32000.))               # what was given out stays as it was
        ec = v34_echo.FarEchoCanceller()                                      # what we sent is forgotten after a while
        ec.w, ec.L = np.ones(1), 1
        ec.push_tx(np.ones(4 * ec.keep))
        self.assertEqual(ec.estimate(0, 1, 0).tolist(), [1])
        ec.push_tx(np.ones(1))
        self.assertEqual(ec.estimate(0, 1, 0).tolist(), ec.tx_segment(0, 1).tolist())
        self.assertEqual(ec.estimate(0, 1, 0).tolist(), [0])

    def test_one_search_brings_each_signal_down_once(self):
        ec, engine, receiver, _, receiver._bb_origin = V34EchoWithStepTests().setup()
        kept, calls = dict(reach=1920), []
        plain = pcm_slip._baseband
        with mock.patch.object(pcm_slip, '_baseband', side_effect=lambda *a: calls.append(1) or plain(*a)):
            for shift in (80, -80, 800, -800, 1920, -1920, 80):
                for lo, hi in ((400, 1400), (398, 1401), (900, 1400)):
                    got = pcm_slip._echo_change(engine, ec, receiver, shift, lo, hi, kept)
                    held = len(calls)
                    want = pcm_slip._echo_change(engine, ec, receiver, shift, lo, hi)
                    del calls[held:]
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8 * np.max(np.abs(want)))
        self.assertLessEqual(len(calls), 4)


if __name__ == '__main__':
    unittest.main()
