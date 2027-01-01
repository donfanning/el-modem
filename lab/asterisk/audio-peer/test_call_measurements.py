"""CallMeasurements: one measured state per call; V.42's windows read from it (dynamic adaptation step 2)."""
import unittest

import v42_lapm
from call_measurements import CallMeasurements
from test_v42_layer import BitEngine, pump


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class RoundTripTests(unittest.TestCase):
    def test_nothing_measured_is_none(self):
        m = CallMeasurements()
        self.assertIsNone(m.rtt())
        self.assertIsNone(m.rtt_upper())
        self.assertEqual(m.report()["rtt_ms"], None)

    def test_one_reading_without_uncertainty_is_taken_as_25_percent(self):
        m = CallMeasurements()
        m.note_rtt(0.8, "v34 rtde")
        self.assertAlmostEqual(m.rtt(), 0.8)
        self.assertAlmostEqual(m.rtt_uncertainty(), 0.2)
        self.assertAlmostEqual(m.rtt_upper(), 1.2)

    def test_agreeing_readings_combine_by_confidence(self):
        m = CallMeasurements()
        m.note_rtt(0.80, "v34 rtde", 0.02)
        m.note_rtt(0.84, "lapm srtt", 0.04)
        self.assertAlmostEqual(m.rtt(), (0.80 / 0.02 ** 2 + 0.84 / 0.04 ** 2) / (1 / 0.02 ** 2 + 1 / 0.04 ** 2))
        self.assertLess(m.rtt_uncertainty(), 0.02)
        self.assertEqual(m.disagreements, 0)

    def test_a_disagreeing_reading_is_recorded_and_widens_the_margin(self):
        clock = Clock()
        m = CallMeasurements(clock=clock)
        m.note_rtt(0.75, "v34 rtde", 0.02)
        clock.t += 3.5
        m.note_rtt(1.35, "v32 rtd", 0.05)                         # 1774: one V.32 reading of 1.35 s
        self.assertEqual(m.disagreements, 1)
        self.assertAlmostEqual(m.rtt_uncertainty(), 0.30)          # half the spread: neither is trusted alone
        self.assertGreaterEqual(m.rtt_upper(), 1.35)
        t, text = m.events[0]
        self.assertEqual(t, 3.5)
        self.assertIn("1350 ms from v32 rtd disagrees", text)

    def test_a_source_remeasuring_replaces_its_reading(self):
        m = CallMeasurements()
        m.note_rtt(1.0, "lapm srtt", 0.1)
        m.note_rtt(0.6, "lapm srtt", 0.1)
        self.assertAlmostEqual(m.rtt(), 0.6)
        self.assertEqual(m.disagreements, 0)
        self.assertEqual(m.report()["rtt_readings"], 2)

    def test_readings_are_bounded_by_the_outer_limit_and_junk_is_ignored(self):
        m = CallMeasurements()
        for junk in (None, 0, -1, float("nan"), "x"):
            m.note_rtt(junk, "junk")
        self.assertIsNone(m.rtt())
        m.note_rtt(9.0, "v32 rtd", 0.1)
        self.assertEqual(m.rtt(), CallMeasurements.RTT_BOUND_S)
        self.assertEqual(m.rtt_upper(), CallMeasurements.RTT_BOUND_S)

    def test_peer_response_times(self):
        m = CallMeasurements()
        m.note_response("xid", 1.2)
        m.note_response("xid", 0.9)
        self.assertEqual(m.response_time("xid"), 1.2)
        self.assertIsNone(m.response_time("cm-jm"))
        self.assertEqual(m.report()["responses_ms"], {"xid": [1200.0, 900.0]})


class PathTests(unittest.TestCase):
    def feed(self, m, arrivals, step=160, ssrc=1, ts0=0):
        for i, t in enumerate(arrivals):
            m.note_packet(t, ts0 + i * step, ssrc, step)

    def test_steady_arrivals_have_no_jitter_and_20_ms_gaps(self):
        m = CallMeasurements()
        self.feed(m, [i * 0.02 for i in range(200)])
        self.assertAlmostEqual(m.path_jitter(), 0.0, places=6)
        self.assertAlmostEqual(m.gap_quantile(0.99), 0.02, places=6)
        self.assertEqual(m.lost_samples, 0)

    def test_alternating_lateness_is_measured_as_jitter(self):
        m = CallMeasurements()
        self.feed(m, [i * 0.02 + (0.01 if i % 2 else 0.0) for i in range(400)])
        self.assertAlmostEqual(m.path_jitter(), 0.01, delta=0.001)   # |D| = 10 ms every packet (RFC 3550 6.4.1)

    def test_a_burst_shows_in_the_gap_tail_and_the_maximum(self):
        m = CallMeasurements()
        arrivals = [i * 0.02 for i in range(1000)]
        arrivals[500:] = [t + 0.15 for t in arrivals[500:]]        # one 170 ms arrival gap
        self.feed(m, arrivals)
        self.assertAlmostEqual(m.max_gap, 0.17, places=6)
        self.assertAlmostEqual(m.gap_quantile(0.99), 0.02, places=6)
        self.assertAlmostEqual(m.gap_quantile(1.0), 0.17, places=6)

    def test_missing_timestamps_count_as_loss_and_reordering_is_not_a_gap(self):
        m = CallMeasurements()
        m.note_packet(0.00, 0, 1)
        m.note_packet(0.02, 160, 1)
        m.note_packet(0.06, 480, 1)                                 # 320 missing
        m.note_packet(0.061, 320, 1)                                # late arrival of the missing one: ignored
        m.note_packet(0.08, 640, 1)
        self.assertEqual(m.lost_samples, 160)
        self.assertEqual(m.packets, 4)

    def test_a_short_packet_or_timestamp_step_is_no_loss_nor_the_new_normal(self):
        m, ts, t = CallMeasurements(), 0, 0.0
        for n in (160, 160, 80, 160, 160):                          # one packet of 10 ms
            m.note_packet(t, ts, 1, n)
            ts, t = ts + n, t + n / 8000
        for step in (80, 80, 160, 160, 160):                        # the sender's timestamps step short, twice
            m.note_packet(t, ts, 1, 160)
            ts, t = ts + step, t + .02
        self.assertEqual(m.lost_samples, 0)                         # one short step made every packet after it a loss
        m.note_packet(t + .02, ts + 160, 1, 160)
        self.assertEqual(m.lost_samples, 160)

    def test_a_new_source_restarts_the_deltas(self):
        m = CallMeasurements()
        self.feed(m, [i * 0.02 for i in range(10)], ssrc=1)
        m.note_packet(0.2, 4_000_000_000, 2)                        # VBD switch: new SSRC, timestamp anywhere
        m.note_packet(0.22, 4_000_000_160, 2)
        self.assertLess(m.max_gap, 0.03)
        self.assertEqual(m.lost_samples, 0)

    def test_timing_uncertainty_combines_resolution_and_jitter(self):
        m = CallMeasurements()
        self.assertAlmostEqual(m.timing_uncertainty(0.0025), 0.0025)
        self.feed(m, [i * 0.02 + (0.01 if i % 2 else 0.0) for i in range(400)])
        self.assertAlmostEqual(m.timing_uncertainty(0.0025), (0.0025 ** 2 + (2 * m.path_jitter()) ** 2) ** 0.5)
        self.assertIn("jitter_ms", m.report()["path"])


class ChainTests(unittest.TestCase):
    class Engine:
        def __init__(self, reading):
            self.events, self.reading = [], reading

        def measured_round_trip(self):
            return self.reading

    def test_the_chain_records_an_engines_round_trip_when_it_appears(self):
        from autochain import V8Chain
        chain = V8Chain(True)
        chain.engine = self.Engine(None)
        chain._sync_engine_events()
        self.assertIsNone(chain.measurements.rtt())
        chain.engine.reading = (0.77, "v34 phase 2 rtde", 0.0025)
        chain._sync_engine_events()
        self.assertAlmostEqual(chain.measurements.rtt(), 0.77)
        self.assertAlmostEqual(chain.measurements.rtt_uncertainty(), 0.0025)

    def test_a_raw_g711_engines_round_trip_is_recorded_once(self):
        # The DCE feeds V.90 through feed_g711, past feed_pcm's engine sync (2600.network, 2026-11-23: Phase 2
        # measured 683 ms and the call state had no round trip at all).
        from autochain import V8Chain

        class G711Engine(self.Engine):
            def feed_g711(self, payload, codec, context):
                return b""

        chain = V8Chain(True)
        chain.engine = G711Engine(None)
        chain.feed_g711(b"\xff" * 160, "pcmu", {})
        self.assertIsNone(chain.measurements.rtt())
        chain.engine.reading = (0.683, "v90 phase 2 rtde", 0.0025)
        for _ in range(3):
            chain.feed_g711(b"\xff" * 160, "pcmu", {})
        self.assertAlmostEqual(chain.measurements.rtt(), 0.683)
        self.assertEqual(chain.measurements.report()["rtt_readings"], 1)

    def test_v8_response_times(self):
        from autochain import V8Chain
        from types import SimpleNamespace
        caller, answerer = V8Chain(True), V8Chain(False)
        caller._v8 = SimpleNamespace(stage_times={"cm": 8000, "cj_pending": 8000 + 9600})
        answerer._v8 = SimpleNamespace(stage_times={"ansam": 0, "jm": 16000})
        caller._note_v8_response()
        answerer._note_v8_response()
        self.assertEqual(caller.measurements.response_time("v8 cm->jm"), 1.2)
        self.assertEqual(answerer.measurements.response_time("v8 ansam->cm"), 2.0)

    def test_paired_v34_call_fills_in_the_round_trip_and_v8_response(self):
        from autochain import V8Chain
        from test_autochain import exchange
        a, b = V8Chain(True, v34_rate=9600), V8Chain(False, v34_rate=9600)
        exchange(a, b, 90)
        self.assertEqual((a.kind, b.kind), ("v34", "v34"))
        for chain in (a, b):
            report = chain.measurements.report()
            self.assertIn("v34 phase 2 rtde", report["rtt_sources"], report)
        self.assertIn("v8 cm->jm", a.measurements.report()["responses_ms"])
        self.assertIn("v8 ansam->cm", b.measurements.report()["responses_ms"])

    def test_paired_v32_call_fills_in_the_round_trip(self):
        from autochain import V8Chain
        from test_autochain import exchange
        from v8 import V8_MOD_V22, V8_MOD_V32
        a = V8Chain(True, allow=V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,))
        b = V8Chain(False, allow=V8_MOD_V32 | V8_MOD_V22, v32_rates=(9600,))
        exchange(a, b, 60)
        self.assertEqual((a.kind, b.kind), ("v32", "v32"))
        self.assertIn("v32 rtd", a.measurements.report()["rtt_sources"])


class V32TimerTests(unittest.TestCase):
    def test_ac_gone_is_the_worst_path_gap_plus_two_blocks(self):
        import v32_stream
        m = v32_stream.V32Modem(fs=8000, my_rates=(9600,), use_v8=False)
        self.assertEqual(m._ac_gone_samples(160), v32_stream.AC_GONE_S * 8000)       # nothing measured: the old 0.5 s
        m.call_measurements = CallMeasurements()
        arrivals = [i * 0.02 for i in range(300)]
        arrivals[150:] = [t + 0.12 for t in arrivals[150:]]                           # one 140 ms dropout
        for i, t in enumerate(arrivals):
            m.call_measurements.note_packet(t, i * 160, 7)
        self.assertAlmostEqual(m._ac_gone_samples(160), 0.14 * 8000 + 2 * 160, places=3)


class V32RestartTests(unittest.TestCase):
    def modem(self, rtt=None, gap=None):
        import v32_stream
        m = v32_stream.V32Modem(fs=8000, my_rates=(9600,), use_v8=False)
        if rtt is not None or gap is not None:
            m.call_measurements = CallMeasurements()
            arrivals = [i * 0.02 for i in range(200)]
            if gap:
                arrivals[100:] = [t + gap - 0.02 for t in arrivals[100:]]
            for i, t in enumerate(arrivals):
                m.call_measurements.note_packet(t, i * 160, 3)
            if rtt is not None:
                m.call_measurements.note_rtt(rtt, "v32 rtd", 0.01)
        m.state, m._rx_mode = "train1", "locate1"
        m._rev2_at = m._t = 8000
        return m

    @staticmethod
    def ac(t0, n=160, amp=2500.0):
        import math
        return [amp * (math.sin(2 * math.pi * 600 * (t0 + i) / 8000) + math.sin(2 * math.pi * 3000 * (t0 + i) / 8000))
                for i in range(n)]

    def feed(self, m, blocks):
        for b in blocks:
            m._t += 160
            m._watch_answerer_restart(b if b is not None else [0.0] * 160)

    def test_break_is_longer_than_the_worst_path_gap(self):
        self.assertEqual(self.modem()._restart_break_blocks(160), 3)                    # nothing measured
        self.assertEqual(self.modem(gap=0.14)._restart_break_blocks(160), 8)            # 140 ms: 7 blocks + 1

    def test_held_ac_end_is_our_silence_plus_round_trip_plus_turnaround(self):
        self.assertIsNone(self.modem()._held_ac_end())
        m = self.modem(rtt=0.5)
        self.assertAlmostEqual(m._held_ac_end(), 8000 + (m.call_measurements.rtt_upper() + 64 / 2400) * 8000)

    def test_restart_only_after_the_held_ac_could_have_ended(self):
        m = self.modem(rtt=0.5)
        end = m._held_ac_end()
        self.feed(m, [None] * 4)                                                         # a break
        blocks = 0
        while m._t + 160 <= end:                                                         # AC the answerer may still hold
            self.feed(m, [self.ac(m._t)])
            blocks += 1
        self.assertEqual(m._answerer_restarts, 0)
        self.feed(m, [self.ac(m._t) for _ in range(3)])
        self.assertEqual(m._answerer_restarts, 1)
        self.assertEqual(m.state, "aa")

    def test_our_echo_over_the_held_ac_and_single_lost_packets_are_no_break(self):
        # An answerer that notices our silence late holds its AC past the end we expect; nothing before it was a break.
        import math
        own = lambda t0: [a + 2500.0 * math.sin(2 * math.pi * 1800 * (t0 + i) / 8000) for i, a in enumerate(self.ac(t0))]
        for name, before in (("echo", [own] * 5), ("lost packets", [self.ac, None, self.ac, None, self.ac, None]),
                             ("lost packets under echo", [None, own, None, own, None])):
            with self.subTest(name):
                m = self.modem(rtt=0.5)
                self.assertEqual(m._restart_break_blocks(160), 2)
                late = m._held_ac_end() + 20 * 160
                self.feed(m, [b and b(m._t) for b in before])
                while m._t < late:
                    self.feed(m, [self.ac(m._t)])
                self.assertEqual(m._answerer_restarts, 0)
                # Its S has the same three lines as AC with our echo in it, and comes when no echo of ours can.
                self.feed(m, [own(m._t) for _ in range(5)])
                self.feed(m, [self.ac(m._t) for _ in range(3)])
                self.assertEqual(m._answerer_restarts, 1)

    def test_our_own_round_trip_counts_where_nobody_entered_it(self):
        # A forced V.32 mode. 700 ms lost on the way of our CC: the round trip we measured is 0.8 s, the true one 60 ms,
        # and the new AC comes 0.2 s after we went quiet. It may last for little more than a second.
        m = self.modem()
        m._cc_rx_at = m._rev2_at - m.blk // 2 - 6400
        self.feed(m, [None] * 10)
        while m._t + 160 <= 8000 + 6400:                                                 # may still be the AC it holds
            self.feed(m, [self.ac(m._t)])
        self.assertEqual(m._answerer_restarts, 0)
        self.feed(m, [self.ac(m._t) for _ in range(5)])
        self.assertEqual(m._answerer_restarts, 1)

    def test_without_measurements_the_old_one_second_rule_holds(self):
        m = self.modem()
        self.feed(m, [None] * 4 + [self.ac(0)] * 49)
        self.assertEqual(m._answerer_restarts, 0)
        self.feed(m, [self.ac(0)])
        self.assertEqual(m._answerer_restarts, 1)


class V42WindowTests(unittest.TestCase):
    def test_establish_window_is_n400_plus_one_rounds_of_t401(self):
        e = BitEngine(9600)
        e.start_v42(True, rate=9600)
        t401 = e._v42._t401_effective_bits() / 9600
        self.assertAlmostEqual(e._v42_window_seconds(), (v42_lapm.N400 + 1) * t401)
        detect = (e._v42_detect_deadline) / 9600
        self.assertEqual(e._v42_establish_deadline, int((detect + (v42_lapm.N400 + 1) * t401) * 9600))

    def test_a_measured_round_trip_lengthens_the_window(self):
        short, long_ = BitEngine(9600), BitEngine(9600)
        long_.call_measurements = CallMeasurements()
        long_.call_measurements.note_rtt(1.3, "v32 rtd", 0.05)
        short.start_v42(True, rate=9600)
        long_.start_v42(True, rate=9600)
        self.assertGreater(long_._v42_window_seconds(), short._v42_window_seconds())
        self.assertGreater(long_._v42_establish_deadline, short._v42_establish_deadline)

    def test_the_modulations_own_measurement_is_recorded_in_the_call_state(self):
        e = BitEngine(9600)
        e.v42_rtt_hint_seconds = 0.74
        e.call_measurements = CallMeasurements()
        e.start_v42(True, rate=9600)
        self.assertAlmostEqual(e.call_measurements.rtt(), 0.74)
        self.assertIn("BitEngine training", e.call_measurements.report()["rtt_sources"])

    def test_recovery_window_follows_the_link_unless_pinned(self):
        e = BitEngine(9600)
        e.start_v42(True, rate=9600)
        self.assertAlmostEqual(e._v42_recovery_window_seconds(), e._v42_window_seconds())
        e._v42_recovery_timeout_seconds = 2.5
        self.assertEqual(e._v42_recovery_window_seconds(), 2.5)

    def test_lapm_srtt_reaches_the_call_state(self):
        a, b = BitEngine(9600), BitEngine(9600)
        a.call_measurements = CallMeasurements()
        a.start_v42(True, rate=9600)
        b.start_v42(False, rate=9600)
        pump(a, b, 9600 * 3)
        self.assertEqual((a.v42_mode, b.v42_mode), ("lapm", "lapm"))
        a.v42_feed_bytes(b"x" * 400)
        pump(a, b, 9600 * 2)
        self.assertIn("lapm srtt", a.call_measurements.report()["rtt_sources"])


if __name__ == "__main__":
    unittest.main()
