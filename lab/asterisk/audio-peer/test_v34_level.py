"""The answerer's phase 4 behind a network echo canceller that lets it up in steps (v34_level)."""
import unittest

import numpy as np

import v34_call
import v34_rx
import v34_tx
from v34_ans import V34Answerer
from v34_level import LevelRamp

# What ARDA BBS sent, twice: the level of every 50 symbols of TRN at 3429 baud from its first one on.
ARDA = (.10, .10, .10, .20, .20, .20, .20, .29, .30, .39, .40, .48, .54, .66, .74, .87, 1.)
STEP = round(50 * 8000 / (24000 / 7))


class Suppressor:
    """Takes ``quiet`` down when it begins while ``loud`` is being heard, and lets it up again along ``steps``."""

    def __init__(self, steps, step=STEP):
        self.steps, self.step, self.since, self.silent = steps, step, None, 0
        self.worked = False

    def __call__(self, loud, quiet):
        out = np.array(quiet, dtype=float)
        if np.sqrt(np.mean(out ** 2)) < 20:
            self.silent, self.since = self.silent + len(out), None
            return out
        if self.since is None and self.silent > 400 and np.sqrt(np.mean(np.square(loud))) > 100:
            self.since, self.worked = 0, True
        self.silent = 0
        if self.since is not None:
            at = (self.since + np.arange(len(out))) // self.step
            # S and the gap before S-bar come at the first level; TRN begins after 144 symbols.
            out *= np.array(self.steps)[np.clip(at - 3, 0, len(self.steps) - 1)]
            self.since += len(out)
        return out


def call(steps=ARDA, step=STEP, delay_ms=60, rate=33600, syms=(3429,), noise=2.0, seconds=14.0):
    """Returns the caller, the answerer, what happened at the caller and whether the suppressor had work."""
    rng, log = np.random.default_rng(1), []
    caller = v34_call.V34Caller(symbol_rates=list(syms), data_rate=rate, log=log.append)
    answerer = V34Answerer(symbol_rates=list(syms), data_rate=rate)
    held, lines = Suppressor(steps, step), [np.zeros(int(delay_ms * 8)), np.zeros(int(delay_ms * 8))]
    for _ in range(int(seconds * 50)):
        c, a = np.asarray(caller.tx(160), float), np.asarray(answerer.tx(160), float)
        a = held(lines[0][:160], a)                         # it sits at the answerer's end and hears the caller there
        lines = [np.concatenate([lines[0], c]), np.concatenate([lines[1], a])]
        to_answerer, to_caller = (np.round(x[:160] + rng.normal(0, noise, 160)) for x in lines)
        lines = [x[160:] for x in lines]
        caller.rx(to_caller)
        answerer.rx(to_answerer)
        if caller.stage == "data" and answerer.stage == "data" or caller.failed_reason or getattr(caller, "p4_stalled", None):
            break
    return caller, answerer, log, held.worked


class LevelTest(unittest.TestCase):
    def test_a_call_trains_the_first_time(self):
        caller, answerer, log, worked = call()
        self.assertTrue(worked)
        self.assertTrue(any("came up from -20 dB" in line for line in log), [x for x in log if "phase 4" in x])
        self.assertEqual((caller.stage, answerer.stage), ("data", "data"), log[-3:])
        self.assertGreaterEqual(caller.negotiated.rx.rate, 28800)

    def test_slower_steps_are_waited_for(self):
        caller, answerer, log, worked = call(step=2 * STEP)
        self.assertEqual((caller.stage, answerer.stage), ("data", "data"), log[-3:])
        self.assertGreaterEqual(caller.negotiated.rx.rate, 26400)

    def test_other_rates(self):
        for rate, symbols in ((14400, 2400), (26400, 3000), (4800, 2400)):
            with self.subTest(rate=rate):
                caller, answerer, log, worked = call(rate=rate, syms=(symbols,), delay_ms=300)
                self.assertEqual((caller.stage, answerer.stage), ("data", "data"), log[-3:])
                self.assertEqual(caller.negotiated.rx.rate, rate)

    def test_a_steady_line_is_left_alone(self):
        caller, answerer, log, worked = call(steps=(1.,))
        self.assertEqual((caller.stage, answerer.stage), ("data", "data"), log[-3:])
        self.assertFalse(any("came up" in line for line in log))


class MeasureTest(unittest.TestCase):
    BAUD, FC = 24000 / 7, 24000 / 7 * 4 / 7

    def received(self, points, gains, count=1600, noise=0.01):
        """A receiver over TRN at these levels (one for each 50 symbols, the last for the rest)."""
        known = np.concatenate([v34_tx.s_signal(16, True), v34_tx.trn_symbols(count, "answer", constellation=points)[0]])
        x = np.concatenate([np.zeros(200), v34_tx.qam_modulate(known, self.BAUD, self.FC, 1000.0)])
        R = v34_rx.Phase3Rx(self.BAUD, self.FC, "answer")
        got = R.acquire(x, search=2000, seq=known[:216], min_metric=0.6)
        self.assertIsNotNone(got)
        first = R.lag + (R.LEAD + R.delay) * R.spl
        at = np.clip(((np.arange(len(x)) - first) / R.spl / 50).astype(int), 0, len(gains) - 1)
        x = x * np.array(gains)[at] + np.random.default_rng(2).normal(0, 1000 * noise, len(x))
        R._z = R.update_baseband(x)
        R._bb_input_len = 0
        R._z = R.update_baseband(x)
        return R, x, known

    def test_the_level_is_found_and_taken_out(self):
        for points in (4, 16):
            with self.subTest(points=points):
                R, x, known = self.received(points, ARDA)
                before = R.train_known(known[:716], 0)
                ramp = LevelRamp.measure(R, known[:1200], 12)
                self.assertTrue(ramp.settled)
                self.assertAlmostEqual(ramp.risen, 800, delta=40)
                ramp.level_out(x, R)
                self.assertGreater(before, 0.05)
                self.assertLess(R.train_known(known[:716], 0), 0.01)

    def test_not_while_it_still_rises(self):
        R, _, known = self.received(16, ARDA)
        self.assertFalse(LevelRamp.measure(R, known[:736], 12).settled)

    def test_steady_trn_is_no_ramp(self):
        for points in (4, 16):
            R, _, known = self.received(points, (1.,), noise=0.1)
            self.assertIsNone(LevelRamp.measure(R, known[:1200], 12))

    def test_what_comes_after_trn_is_not_measured(self):
        R, _, known = self.received(16, ARDA)
        wrong = np.concatenate([known[:1000], v34_tx.trn_symbols(300, "call", constellation=16)[0]])
        ramp = LevelRamp.measure(R, wrong, 12)
        self.assertTrue(ramp.settled)
        self.assertLessEqual(len(ramp.gains) * ramp.block, 1024)


if __name__ == "__main__":
    unittest.main()
