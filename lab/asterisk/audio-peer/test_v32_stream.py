#!/usr/bin/env python3
"""Tests for the streaming V.32 modem (v32_stream.py), driven by the offline simulator in
v32_sim_rx.py: our own transmitter plays the answerer's second transmission through a channel
(clock offset, carrier offset, noise) into the receive state machine."""

import math
import unittest

import v32_sim_rx as sim
from v32_stream import Baseband, EchoCanceller, _AsyncDeframer, find_echo_delay


def _decoded(m, got, text):
    return m.connected and got.count(text[:50]) >= 1


class ChannelTests(unittest.TestCase):
    def test_clean_9600(self):
        m, got, text = sim.run(quiet=True, debug=False)
        self.assertTrue(_decoded(m, got, text))
        self.assertEqual(m.bit_rate, 9600)

    def test_all_rates_down_to_4800(self):
        for rate in (14400, 12000, 7200, 4800):
            m, got, text = sim.run(rate=rate, quiet=True, debug=False)
            self.assertTrue(_decoded(m, got, text), rate)
            self.assertEqual(m.bit_rate, rate)

    def test_clock_offset_100ppm_both_ways(self):
        for ppm in (100, -100):
            m, got, text = sim.run(ppm=ppm, quiet=True, debug=False)
            self.assertTrue(_decoded(m, got, text), ppm)

    def test_carrier_offset_up_to_10hz(self):
        for df in (-10.0, -2.0, 5.0, 10.0):
            m, got, text = sim.run(df=df, quiet=True, debug=False)
            self.assertTrue(_decoded(m, got, text), df)

    def test_noise_about_26db_snr(self):
        m, got, text = sim.run(noise=100, quiet=True, debug=False)
        self.assertTrue(_decoded(m, got, text))

    def test_long_call_keeps_lock_with_clock_offset(self):
        # a second data burst 25 s after the first (idle marks between) must still decode
        m, got, text = sim.run(ppm=100, quiet=True, debug=False, idle_s=25)
        self.assertEqual(got.count(text[:50]), 8)


class PartsTests(unittest.TestCase):
    def test_trn_locator_matches_scalar_candidates_after_buffer_trimming(self):
        import cmath
        import random
        from v32_stream import V32Modem, BAUD
        from v32_rx import expected_trn
        from v32_caller import GPA, GPC
        rnd = random.Random(807)
        for base, tap, phase in ((0, GPA, 0), (901, GPC, 1)):
            m = V32Modem(use_v8=False, echo=False)
            m.ubase = base
            m.u = [complex(rnd.gauss(0, 1), rnd.gauss(0, 1)) for _ in range(2800)]
            ref = expected_trn(300, tap)
            k = (base+1200)//2
            for j, r in enumerate(ref):
                m.u[2*(k+j)+phase-base] += 20*r*cmath.exp(2j*math.pi*5*j/BAUD)
            predicted = k/BAUD
            window = .1
            got = m._locate(predicted, window, tap)
            best = None
            lo = max((base+4)//2, int(predicted*2*BAUD)//2-int(window*BAUD))
            hi = int(predicted*2*BAUD)//2+int(window*BAUD)
            for ph in (0, 1):
                for start in range(lo, hi):
                    i = 2*start+ph-base
                    if i < 0 or i+600 > len(m.u):continue
                    cs, energy = [], 0.
                    for b in range(6):
                        corr = 0j
                        for r, z in zip(ref[b*50:(b+1)*50], m.u[i+100*b:i+100*(b+1):2]):
                            corr += r.conjugate()*z
                            energy += z.real*z.real+z.imag*z.imag
                        cs.append(corr)
                    score = sum(abs(c) for c in cs)/(math.sqrt(energy*3000.)+1e-9)
                    if best is None or score > best[0]:best = (score, start, ph, cs)
            acc = sum(best[3][j+1]*best[3][j].conjugate() for j in range(5))
            self.assertEqual(got[1:3], best[1:3])
            self.assertAlmostEqual(got[0], best[0], places=13)
            self.assertAlmostEqual(got[3], cmath.phase(acc)*BAUD/(2*math.pi*50), places=11)

    def test_baseband_recovers_a_carrier_tone_at_two_samples_per_symbol(self):
        fs = 8000
        x = [round(1000 * math.cos(2 * math.pi * 1800 * n / fs + 0.7)) for n in range(4000)]
        bb = Baseband(fs)
        outs = [v for _, v in bb.feed(x)]
        steady = outs[40:-40]
        mag = [abs(v) for v in steady]
        self.assertAlmostEqual(sum(mag) / len(mag), 1000, delta=10)
        self.assertLess(max(mag) - min(mag), 10)

    def test_echo_canceller_removes_a_delayed_copy(self):
        import random
        rnd = random.Random(1)
        ec = EchoCanceller(taps=16)
        ec.configure(50)
        tx = [complex(rnd.gauss(0, 1000), rnd.gauss(0, 1000)) for _ in range(6000)]
        res_pow = ref_pow = 0.0
        for m in range(6000):
            ec.push_tx(tx[m])
            echo = 0.3 * tx[m - 52] if m >= 52 else 0j
            out = ec.process(echo, m, 0.2)
            if m > 5000:
                res_pow += abs(out) ** 2
                ref_pow += abs(echo) ** 2
        self.assertLess(res_pow / ref_pow, 0.01)          # at least 20 dB

    @staticmethod
    def noise(rnd, n, level):
        return [complex(rnd.gauss(0, level), rnd.gauss(0, level)) for _ in range(n)]

    def test_echo_delay_search(self):
        import random
        rnd = random.Random(2)
        tx = self.noise(rnd, 1800, 700)
        for lag in (0, 230, 399):
            rx = [a + b for a, b in zip([0j] * lag + [0.2 * v for v in tx], self.noise(rnd, 1800, 140))]
            self.assertEqual(find_echo_delay(tx, rx, 400)[0], lag)
        self.assertIsNone(find_echo_delay(tx, [0j] * 1800, 400))
        self.assertIsNone(find_echo_delay(tx, self.noise(rnd, 1800, 140), 400))
        tx = [rnd.choice((-10, 10)) for _ in range(1000)]                # of steady power, and heard for 400 samples to the one
        self.assertEqual(find_echo_delay(tx, [0] * 21 + tx[:400] + [0] * 579, 500)[0], 21)
        self.assertIsNone(find_echo_delay(tx, [0] * 21 + tx[:399] + [0] * 580, 500))
        tx = tx[:-2] + [10.005, 9.995]                                  # and those 400 a hair below 400 average ones
        self.assertIsNone(find_echo_delay(tx, [0] * 21 + tx[:400] + [0] * 579, 500))

    def test_a_signal_after_digital_silence_is_no_echo(self):
        # nothing but zeros, then the far end begins: the median of the scores was nothing, and any score stood out
        import random
        rnd = random.Random(3)
        tx = self.noise(rnd, 2900, 700)
        for heard in (1, 20, 200, 600, 1500):
            self.assertIsNone(find_echo_delay(tx, [0j] * (2900 - heard) + self.noise(rnd, heard, 350), 1500), heard)
        for level in (.7, .08):                                     # an echo in the same silence, -3 and -22 dB
            self.assertEqual(find_echo_delay(tx, [0j] * 230 + [level * v for v in tx[:1400]] + [0j] * 1270, 1500)[0], 230)
        for level in (.6, .17):                                     # and under the far end's signal
            rx = [a + b for a, b in zip([0j] * 230 + [level * v for v in tx], self.noise(rnd, 2900, 490))]
            self.assertEqual(find_echo_delay(tx, rx, 1500)[0], 230)

    def test_far_echo_found_out_to_the_measured_round_trip(self):
        import random
        from v32_stream import V32Modem
        m = V32Modem(use_v8=False, echo=True)
        self.assertEqual(m._echo_search_lags(), 1500)                # no round trip measured: the near search
        m._round_trip_samples = lambda: 8000                         # a 1 s round trip
        lags = m._echo_search_lags()
        self.assertGreaterEqual(lags, 4800)
        self.assertLess(lags, 5400)
        rnd = random.Random(5)
        tx = self.noise(rnd, 1400 + lags, 700)
        rx = [a + b for a, b in zip([0j] * 4500 + [0.1 * v for v in tx], self.noise(rnd, 1400 + lags, 70))]
        # the far end's own signal, 20 dB over the echo, in the last 0.3 s
        self.assertEqual(find_echo_delay(tx, rx, lags)[0], 4500)
        rx[-1440:] = [a + b for a, b in zip(rx[-1440:], self.noise(rnd, 1440, 700))]
        self.assertEqual(find_echo_delay(tx, rx, lags)[0], 4500)

    @staticmethod
    def our_training(role, s_length, trn_length, n):
        """Our signal at the canceller's input from 0.1 s after the S on, where the echo search begins."""
        from v32_caller import V32CallerTx
        tx = V32CallerTx(role=role, s_length=s_length, trn_length=trn_length)
        tx.start_training_now()
        skip = 2 * (s_length + 16) + 580
        return [v for _, v in Baseband(8000).feed(tx.tx_samples(int((skip + n + 100) / .6)))][skip:skip + n]

    def test_echo_search_with_lost_audio(self):
        # The first 0.4 s of it lost, with the whole echo of what it began with: our TRN resembles a later part of
        # itself, and that was found (268 and 303 ms for an echo at 20 ms).
        for role, s_length, trn in (("caller", 584, 7424), ("answerer", 256, 1280)):
            tx = self.our_training(role, s_length, trn, 2900)
            for lost in ((0, 2016), (700, 1900), (1000, 2900)):
                rx = [0j] * 96 + [.1 * v for v in tx[:-96]]
                rx[lost[0]:lost[1]] = [0j] * (lost[1] - lost[0])
                self.assertEqual(find_echo_delay(tx, rx, 1500)[0], 96, (role, lost))

    def test_the_canceller_is_fitted_past_lost_audio_and_the_far_end(self):
        import random
        rnd = random.Random(7)
        tx = self.our_training("answerer", 256, 2976, 2900)
        rx = [0j] * 96 + [.1 * v for v in tx[:-96]]
        echo = list(rx)
        rx[900:1800] = [0j] * 900                                    # lost
        rx[2500:] = [a + b for a, b in zip(rx[2500:], self.noise(rnd, 400, 700))]
        ec = EchoCanceller()
        for v in tx:
            ec.push_tx(v)
        ec.configure(96 - ec.L // 2)
        ec.fit(rx, 0)
        left = [abs(ec.process(v, m, 0.)) ** 2 for m, v in enumerate(echo)][200:]
        self.assertLess(sum(left) / sum(abs(v) ** 2 for v in echo[200:]), 1e-3)

    def test_an_echo_is_alone_on_the_line_somewhere(self):
        # What the canceller takes off where it takes off most: next to nothing of the far end's second transmission,
        # which passed for an echo of ours after 1.8 s of digital silence (6.02 times chance), most of an echo that is
        # only heard for 40 ms before the far end's signal lies over it, 20 dB louder.
        tx = self.our_training("caller", 1464, 1280, 8000)
        far = self.our_training("answerer", 256, 1280, 1440)

        def removed(rx, lag):
            ec = EchoCanceller()
            for v in tx[:len(rx)]:
                ec.push_tx(v)
            ec.configure(lag - ec.L // 2)
            return ec.fit(rx, 0)
        silent = [0j] * 6400
        self.assertLess(max(removed(silent + far, lag) for lag in range(1000, 6200, 400)), .4)
        echo = [0j] * 6200 + [.1 * v for v in tx[:1640]]
        self.assertGreater(removed([a + b for a, b in zip(echo, silent + far)], 6200), .5)

    def test_equaliser_step_on_a_near_silent_window_is_bounded(self):
        # a window over a lost frame: the plain normalised step divided by ~1e-6 and blew the taps up
        from v32_rx import Equalizer
        eq = Equalizer(8)
        unit = [1 + 0j] * 8
        for _ in range(200):
            eq.adapt(unit, 0.01 + 0j, 0.05)
        before = list(eq.w)
        eq.adapt([1e-3 + 0j] * 8, 1 + 0j, 0.05)
        moved = max(abs(a - b) for a, b in zip(eq.w, before))
        self.assertLess(moved, 0.05)                      # no more than an ordinary window's step
        eq.adapt(unit, 1 + 0j, 0.05)                       # ordinary windows keep the plain NLMS step
        self.assertAlmostEqual(abs(eq.w[0] - before[0]), 0.05 / 8, delta=0.003)

    def test_async_deframer(self):
        d = _AsyncDeframer()
        bits = []
        for b in b"Hi!":
            bits += [0] + [(b >> i) & 1 for i in range(8)] + [1] + [1] * 3
        out = d.push([1] * 4) + d.push([1] * 6 + bits[:11]) + d.push(bits[11:])
        self.assertEqual(out, b"Hi!")

    def test_async_deframer_waits_for_idle_before_framing(self):
        # decoder start-up bits ahead of the first idle run are not characters
        d = _AsyncDeframer()
        junk = [0, 1, 1, 1, 1, 1, 1, 0, 0, 1] * 8          # frames as '?' x8 if taken at face value
        text = []
        for b in b"ok":
            text += [0] + [(b >> i) & 1 for i in range(8)] + [1]
        self.assertEqual(d.push(junk + [1] * 10 + text), b"ok")


@unittest.skipUnless(__import__("spandsp_v8").available(), "libspandsp not installed")
class V8StageTests(unittest.TestCase):
    def test_engine_answers_an_ansam_with_cm_and_completes_v8(self):
        import struct

        import spandsp_v8 as v8
        from v32_stream import V32Modem

        answerer = v8.V8Negotiator(False, modulations=v8.V8_MOD_V32 | v8.V8_MOD_V34 | v8.V8_MOD_V22)
        m = V32Modem(fs=8000, debug=True)
        for _ in range(1500):
            m.feed_pcm(struct.pack("<160h", *answerer.tx(160)))
            answerer.rx(m.tx_samples(160))
            if answerer.status == 2:
                for _ in range(20):                      # our caller still owes its own 75 ms of silence after CJ
                    m.feed_pcm(struct.pack("<160h", *answerer.tx(160)))
                    answerer.rx(m.tx_samples(160))
                break
        text = " | ".join(e for _, e in m.events)
        self.assertEqual(answerer.status_name, "v8-call")
        self.assertIn("V.8: v8-call", text)
        self.assertIn("V.8 joint menu", text)
        self.assertNotEqual(m.state, "failed")

    def test_without_v8_offer_the_engine_stays_silent(self):
        import struct

        from v32_stream import V32Modem

        m = V32Modem(fs=8000)
        out = []
        for _ in range(100):
            m.feed_pcm(struct.pack("<160h", *([0] * 160)))
            out += m.tx_samples(160)
        self.assertFalse(any(out))


class V42DetectWindowTests(unittest.TestCase):
    def test_t400_grows_by_the_measured_round_trip(self):
        import os
        from unittest.mock import patch
        from v32_stream import V32Modem
        m = V32Modem(fs=8000, my_rates=(9600,), use_v8=False)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("V42_DETECT_EXTRA_S", None)
            self.assertEqual(m.v42_detect_extra_seconds, 0.0)          # no handshake measured yet
            m._cc_tx_at, m._rev2_at = 8000, 8000 + m.blk // 2 + 8800    # 1.1 s round trip
            self.assertAlmostEqual(m.v42_detect_extra_seconds, 1.1 + m.V42_RX_LAG_MARGIN_S)
            os.environ["V42_DETECT_EXTRA_S"] = "0"
            self.assertEqual(m.v42_detect_extra_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()


class StaleReversalTests(unittest.TestCase):
    """Over a ~1.25 s round trip a Patton 1771 restarts its automode: AC->CA, other signals, then a fresh AC.
    That fresh AC used to "reverse" against the old CA and fake the round trip (review #992)."""

    @staticmethod
    def _play(m, pattern):
        import numpy as np
        from v32_stream import V32Modem  # noqa: F401
        for (f1, f2), sign, seconds in pattern:
            for _ in range(round(seconds * 8000 / m.blk)):
                m._t += m.blk
                t = (m._t - m.blk + np.arange(m.blk)) / 8000.0
                x = (0 if sign == 0 else sign) * 1000.0 * (np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t))
                if m.state in ("aa", "cc"):
                    m._handshake_tones(list(x))

    def _modem(self):
        from v32_stream import V32Modem
        m = V32Modem(use_v8=False, capture=False, echo=False)
        m.state = "aa"
        return m

    AC = (600, 3000)

    def test_a_fresh_ac_after_other_signals_is_not_a_round_trip(self):
        for gap in (0.20, 0.49):
            with self.subTest(gap=gap):
                m = self._modem()
                self._play(m, [(self.AC, 1, .2), (self.AC, -1, .8), ((1650, 1850), 1, gap), (self.AC, 1, .3)])
                self.assertEqual(m.state, "aa")                      # waiting for the fresh attempt's reversal
                self.assertFalse(any("round trip done" in str(e) for e in m.events))

    def test_a_real_ca_to_ac_reversal_still_completes_after_a_short_dropout(self):
        m = self._modem()
        self._play(m, [(self.AC, 1, .2), (self.AC, -1, .6), ((0, 0), 0, .2), (self.AC, -1, .4), (self.AC, 1, .2)])
        self.assertEqual(m.state, "train1")
        self.assertTrue(any("round trip done" in str(e) for e in m.events))
