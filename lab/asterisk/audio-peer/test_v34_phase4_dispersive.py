"""Phase-3/4 handshake on dispersive lines (V.56bis 7a/8a): the transmitted PP level in the training reference,
channel-shaped S / S-bar detection, the probe-predicted equalizer mse behind the answerer's J, the 16-point MP
bound, and the caller's phase-4 TRN continuing (not underrunning) until its receiver has trained."""
import math
import unittest

import numpy as np

import v34_tx as tx
import v34_rx
import v34_call
from v34_call import L_TONES, FS

BAUD, FC = 3428.5714285714284, 1959.1836734693877


def channel(edd_s, edge):
    """Probe-tone response: amplitude falling to ``edge`` at the band edges, group delay a parabola with range
    ~``edd_s`` over the band (the shape of V.56bis AD + EDD lines)."""
    k = edd_s / 1650 ** 2
    return {float(f): complex(np.interp(f, [150, 600, 3000, 3750], [edge, 1, 1, edge])
                              * np.exp(-2j * math.pi * k * (f - 1800) ** 3 / 3)) for f in sorted(L_TONES)}


def through(x, ch):
    n = len(x)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    fk = np.array(sorted(ch))
    hk = np.array([ch[k] for k in sorted(ch)])
    h = np.interp(f, fk, hk.real, left=0, right=0) + 1j * np.interp(f, fk, hk.imag, left=0, right=0)
    return np.fft.irfft(np.fft.rfft(x, nfft) * h, nfft)[:n]


def phase3_audio(n_trn=800, lead=800):
    sy = np.concatenate([tx.s_signal(128), tx.s_signal(16, True), v34_rx.pp_reference(), tx.trn_symbols(n_trn, "call")[0]])
    return np.concatenate([np.zeros(lead), tx.qam_modulate(sy, BAUD, FC, 1000.0), np.zeros(400)])


def probe(ch, snr_db=35.0):
    return {"tone_response": ch, "tone_snr_db": {f: snr_db for f in L_TONES}}


class PpReferenceTests(unittest.TestCase):
    def test_reference_is_pp_at_the_transmitted_level(self):
        np.testing.assert_allclose(v34_rx.pp_reference(), tx.pp_signal() * math.sqrt(2))

    def test_ideal_line_trains_without_the_pp_level_floor(self):
        # Against the unscaled PP this fit floored at 0.0207 on a perfect line.
        x = phase3_audio(n_trn=1200, lead=400)
        r = v34_rx.Phase3Rx(BAUD, FC, "call")
        self.assertIsNotNone(r.acquire(x, search=2000))
        r._z = r.update_baseband(x)
        mse, role = r.train_trn_auto()
        self.assertEqual(role, "call")
        self.assertLess(mse, 0.002)


class ShapedSFlipTests(unittest.TestCase):
    def setUp(self):
        self.ch = channel(5e-3, 0.2)
        y = through(phase3_audio(), self.ch) + np.random.default_rng(1).normal(0, 3, len(phase3_audio()))
        self.win = y[:int(800 + 300 * FS / BAUD)]
        self.ref = v34_rx.detect_s_flip(through(phase3_audio(), channel(0, 1))[:len(self.win)], FC, BAUD)

    def test_ideal_reference_misses_and_the_shaped_one_finds_the_flip(self):
        self.assertIsNone(v34_rx.detect_s_flip(self.win, FC, BAUD))
        got = v34_rx.detect_s_flip(self.win, FC, BAUD, channel=v34_call.channel_from_probe(probe(self.ch)))
        self.assertEqual(got[0], "flip")
        self.assertEqual(self.ref[0], "flip")
        self.assertLessEqual(abs(got[1] - self.ref[1]), 2 * FS / BAUD)   # where the ideal detector puts it on a flat line

    def test_s_alone_is_reported_as_s(self):
        cut = self.win[:int(800 + 100 * FS / BAUD)]
        got = v34_rx.detect_s_flip(cut, FC, BAUD, channel=v34_call.channel_from_probe(probe(self.ch)))
        self.assertEqual(got[0], "S")

    def test_flat_line_is_unchanged_by_a_channel(self):
        x = phase3_audio()[:len(self.win)]
        self.assertEqual(v34_rx.detect_s_flip(x, FC, BAUD),
                         v34_rx.detect_s_flip(x, FC, BAUD, channel=v34_call.channel_from_probe(probe(channel(0, 1)))))


class SixteenPointChoiceTests(unittest.TestCase):
    def test_mp_bound(self):
        self.assertAlmostEqual(v34_call.mp_clean_mse(16), 0.030, delta=0.002)
        self.assertGreater(v34_call.mp_clean_mse(4, 94), 4 * v34_call.mp_clean_mse(16))
        self.assertEqual(v34_call.P4_16PT_MAX_MSE, v34_call.mp_clean_mse(16))

    def test_flat_probe_predicts_room_for_16_points(self):
        mse, span = v34_call.predicted_equalizer_mse(probe(channel(0, 1)), BAUD, FC, "call")
        self.assertLess(mse, 0.005)
        self.assertEqual(span, 12)

    def test_dispersive_probe_predicts_4_points(self):
        mse, span = v34_call.predicted_equalizer_mse(probe(channel(6e-3, 0.1)), BAUD, FC, "call")
        self.assertGreater(mse, v34_call.P4_16PT_MAX_MSE)
        self.assertGreater(span, 12)

    def test_no_probe_no_prediction(self):
        self.assertIsNone(v34_call.predicted_equalizer_mse(None, BAUD, FC))
        self.assertIsNone(v34_call.predicted_equalizer_mse({"snr_db": 30.0}, BAUD, FC))


class _Q:
    def __init__(self):
        self.sym, self.fill = [], None

    def push(self, s):
        self.sym.extend(np.asarray(s).tolist())


class CallerTrnContinuationTests(unittest.TestCase):
    def caller(self, limit, ready=False):
        c = object.__new__(v34_call.V34Caller)
        c.events = []
        c._ev = lambda msg: c.events.append(msg)
        trn, sc = tx.trn_symbols(1500, "call", constellation=4)
        c._p4_c, c._mp_sc, c._mp_z = 4, sc, tx.trn_last_rotation(trn, 4)
        c._p4_trn_symbols_queued, c._p4_trn_symbol_limit, c._p4_mp_ready = 1500, limit, ready
        c.mp_calls = 0

        def fill_mp(q):
            c.mp_calls += 1
        c._fill_mp = fill_mp
        return c, trn

    def test_trn_continues_the_scrambled_sequence_until_the_bound(self):
        c, first = self.caller(limit=1500 + 300)
        q = _Q()
        q.fill = c._fill_phase4_trn
        for _ in range(4):
            q.fill(q)
        whole, _ = tx.trn_symbols(1800, "call", constellation=4)
        np.testing.assert_allclose(np.concatenate([first, q.sym]), whole)
        self.assertEqual(c.mp_calls, 1)                 # the bound reached: MP goes out
        self.assertEqual(q.fill, c._fill_mp)
        self.assertTrue(any("2000 ms bound" in e for e in c.events))

    def test_trained_receiver_sends_mp_at_once(self):
        c, _ = self.caller(limit=6000, ready=True)
        q = _Q()
        c._fill_phase4_trn(q)
        self.assertEqual((q.sym, c.mp_calls, q.fill), ([], 1, c._fill_mp))


class B1TapRefitTests(unittest.TestCase):
    """v34_receive.refine_taps fits on half a B1 (60-64 symbols); a widened equalizer has more taps than that."""

    def stub(self, n, L, seed):
        from types import SimpleNamespace
        rng = np.random.default_rng(seed)
        A = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / math.sqrt(2 * L)
        prior = rng.standard_normal(L) + 1j * rng.standard_normal(L)
        return SimpleNamespace(linear=None, profile=SimpleNamespace(nonlinear=False)), A, prior, rng

    def test_underdetermined_refit_keeps_the_trained_shape(self):
        from v34_receive import refine_taps
        rx, A, prior, rng = self.stub(120, 124, 1)
        rx.linear = A @ (prior * 0.8 * np.exp(0.3j))              # the line's gain moved; its shape did not
        observed = A @ prior + 0.01 * (rng.standard_normal(120) + 1j * rng.standard_normal(120))
        _, taps = refine_taps(rx, A, observed, prior)
        ratio = taps / prior
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)    # one complex gain, no per-tap refit
        g = np.vdot(rx.linear[:60], observed[:60]) / np.vdot(rx.linear[:60], rx.linear[:60])
        held = A[60:] @ taps - g * rx.linear[60:]
        self.assertLess(np.mean(abs(held) ** 2) / np.mean(abs(g * rx.linear[60:]) ** 2), 1e-3)

    def test_determined_refit_still_fits_every_tap(self):
        from v34_receive import refine_taps
        rx, A, prior, rng = self.stub(120, 48, 2)
        true = prior + 0.3 * (rng.standard_normal(48) + 1j * rng.standard_normal(48))
        rx.linear = A @ true
        _, taps = refine_taps(rx, A, A @ prior, prior)
        ratio = taps / prior
        self.assertGreater(np.std(ratio), 0.05)                   # not a pure gain: the shape was refitted


class EqualizedRateCapTests(unittest.TestCase):
    """v34_rate_select.project caps each symbol rate by what our phase-3 trainer reaches on the probed line."""

    def test_flat_line_is_not_capped(self):
        import v34_rate_select as rs
        p = probe(channel(0, 1))
        self.assertEqual(rs.project(p), rs.project({"tone_snr_db": p["tone_snr_db"]}))

    def test_dispersive_line_caps_the_wide_symbol_rates(self):
        import v34_rate_select as rs
        p = probe(channel(6e-3, 0.1))
        tones_only = rs.project({"tone_snr_db": p["tone_snr_db"]})
        capped = rs.project(p)
        self.assertEqual(tones_only[5]["max_rate"], 14)              # the tone figure rates 3429 baud highest
        self.assertLess(capped[5]["max_rate"], tones_only[5]["max_rate"])
        self.assertLessEqual(capped[5]["max_rate"], max(b["max_rate"] for b in capped[:5]))
        self.assertLessEqual(capped[5]["max_rate"], 6)

    def test_a_weak_low_tone_alone_is_not_capped(self):
        # dialup.world live 2026-11-26: the 150 Hz tone ~26 dB down, flat above. Predicting phase 3's 12-symbol span
        # capped 3429 baud at 28800 (data-mode span 24 equalizes it); the call fell to 3200 baud and 21600.
        import v34_rate_select as rs
        snr = {f: (11.0 if f == 150 else 37.0) for f in L_TONES}
        p = {"tone_response": {float(f): complex(0.05 if f == 150 else 1.0) for f in sorted(L_TONES)},
             "tone_snr_db": snr}
        self.assertEqual(rs.project(p), rs.project({"tone_snr_db": snr}))


class RetryLearnsTests(unittest.TestCase):
    def test_answerer_asks_for_4_points_after_measuring_a_poor_phase_3(self):
        import v34_ans
        a = v34_ans.V34Answerer()
        a.probe_result, a.call_baud, a.call_fc = probe(channel(0, 1)), BAUD, FC
        a._choose_rx_p4_constellation()
        self.assertEqual(a._rx_p4_c, 16)                       # the flat probe alone leaves room for 16 points
        a._p3_mse_measured = 0.04
        a._choose_rx_p4_constellation()
        self.assertEqual(a._rx_p4_c, 4)

    def test_answerer_retrain_keeps_the_measured_mse(self):
        from v34_answer_modem import V34AnswerModem
        m = V34AnswerModem()
        m.answerer._p3_mse_measured = 0.04
        self.assertEqual(m._new_answerer()._p3_mse_measured, 0.04)

    def test_caller_reads_the_answerers_j_again_on_each_phase_3(self):
        c = v34_call.V34Caller(rms=1000.0)
        c._p3_j_at, c.ans_j_pattern = 5, "J_16PT"
        c.info1a = {"sym_call": 5, "sym_ans": 5, "hi_carrier": 1, "max_rate": 14,
                    "power_min": 0, "power_extra": 0, "freq_offset": 0}
        self.assertTrue(c._setup_phase3())
        self.assertIsNone(c._p3_j_at)
        self.assertIsNone(c.ans_j_pattern)


class SixteenPointHandoffTests(unittest.TestCase):
    def trained_eq(self):
        x = phase3_audio(n_trn=1200, lead=400)
        R = v34_rx.Phase3Rx(BAUD, FC, "call")
        self.assertIsNotNone(R.acquire(x, search=2000))
        R._z = R.update_baseband(x)
        R.train_trn_auto()
        return R, v34_rx.SymbolEq(R, 144 + 288)

    def test_continued_equalizer_steps_to_the_16_point_scale(self):
        R, eq = self.trained_eq()
        h0 = eq.h.copy()
        v34_rx.Phase4Receiver(R, 1000, "call", eq=eq, constellation=16)
        np.testing.assert_allclose(eq.h, h0 * math.sqrt(tx.constellation_power(16) / tx.constellation_power(4)))

    def test_4_point_phase_4_keeps_the_taps(self):
        R, eq = self.trained_eq()
        h0 = eq.h.copy()
        v34_rx.Phase4Receiver(R, 1000, "call", eq=eq, constellation=4)
        np.testing.assert_allclose(eq.h, h0)


if __name__ == "__main__":
    unittest.main()
