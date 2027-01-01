"""MediaTime: learns the host clock's error from the RTP stream and serves network-rate time."""
import random
import unittest

from media_time import FS, MediaTime


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class Stream:
    """A sender pacing 20 ms packets on true time; the host clock runs ``host_rate`` host-seconds per true second;
    each packet is delayed by exponential jitter (mean ``jitter_ms``) on the way."""

    def __init__(self, clock, host_rate, jitter_ms=8.0, seed=1, ssrc=7, start_ts=12345):
        self.clock, self.rate, self.jitter = clock, host_rate, jitter_ms / 1000.0
        self.rng = random.Random(seed)
        self.ssrc, self.ts, self.k, self.host0 = ssrc, start_ts, 0, clock.t

    def run(self, mt, seconds):
        for _ in range(int(seconds * 50)):
            true_arrival = self.k * 0.02 + self.rng.expovariate(1.0 / self.jitter)
            self.clock.t = self.host0 + true_arrival * self.rate
            mt.observe(self.clock.t, (self.ts + self.k * 160) & 0xFFFFFFFF, self.ssrc)
            self.k += 1


def feed(mt, clock, host_rate, seconds, **kw):
    Stream(clock, host_rate, **kw).run(mt, seconds)


class MediaTimeTests(unittest.TestCase):
    def test_a_healthy_host_keeps_ratio_one_exactly(self):
        clock = FakeClock(); mt = MediaTime(clock)
        feed(mt, clock, 1.00002, 30)                       # 20 ppm, an ordinary crystal
        self.assertEqual(mt.ratio, 1.0)
        self.assertEqual(mt.to_media(clock.t), clock.t)    # media time is host time: nothing changes

    def test_a_slow_host_clock_is_learned_within_a_few_seconds(self):
        clock = FakeClock(); mt = MediaTime(clock)
        stream = Stream(clock, 0.957)                      # a lab host's WSL: 4.3 % slow
        stream.run(mt, 8)
        self.assertAlmostEqual(mt.ratio, 1 / 0.957, delta=0.002)
        stream.run(mt, 20)
        self.assertAlmostEqual(mt.ratio, 1 / 0.957, delta=0.0005)

    def test_media_time_is_continuous_across_ratio_changes(self):
        clock = FakeClock(); mt = MediaTime(clock)
        before = []
        rng = random.Random(3)
        for k in range(400):
            clock.t = 100.0 + k * 0.02 * 0.957 + rng.random() * 0.004
            m0 = mt.to_media(clock.t)
            mt.observe(clock.t, k * 160, 7)
            m1 = mt.to_media(clock.t)
            self.assertAlmostEqual(m0, m1, places=9)       # a ratio update never moves the present
            before.append(m1)
        self.assertGreater(mt.updates, 0)

    def test_a_new_stream_keeps_the_learned_ratio(self):
        clock = FakeClock(); mt = MediaTime(clock)
        feed(mt, clock, 0.96, 10)
        learned = mt.ratio
        feed(mt, clock, 0.96, 2, ssrc=99, start_ts=777)
        self.assertEqual(mt.ratio, learned)

    def test_a_new_call_starts_from_the_host_clock_again(self):
        clock = FakeClock(); mt = MediaTime(clock)
        feed(mt, clock, 0.96, 10)
        self.assertNotEqual(mt.ratio, 1.0)
        now = mt.now()
        mt.new_call()
        self.assertEqual((mt.ratio, mt.estimate), (1.0, None))
        self.assertAlmostEqual(mt.now(), now, places=9)
        feed(mt, clock, 1.0, 3)                            # nor do packets of the last call still count
        self.assertEqual(mt.ratio, 1.0)

    def test_an_absurd_estimate_is_ignored(self):
        clock = FakeClock(); mt = MediaTime(clock)
        feed(mt, clock, 0.5, 10)                           # not a clock error: a stream at the wrong rate
        self.assertEqual(mt.ratio, 1.0)

    def test_a_step_in_the_lateness_is_not_a_clock_rate(self):
        """Live V.90 call 2026-12-16: the far end moved its RTP timestamps 480 ms just after answering; the clock took it
        for a 6.7 % rate error and slowed our transmit until both ends gave up."""
        for at_s in (0.3, 2.5, 6.0, 15.0):
            for step_s in (0.48, 0.07, -0.48):
                for seed in range(5):
                    clock = FakeClock(); mt = MediaTime(clock)
                    stream = Stream(clock, 1.0, jitter_ms=1.0, seed=seed)
                    stream.run(mt, at_s)
                    stream.ts -= int(step_s * FS)
                    for _ in range(30):
                        stream.run(mt, 1)
                        self.assertLess(abs(mt.ratio - 1.0), 0.002, (at_s, step_s, seed))

    def test_a_slow_host_clock_is_still_learned_across_a_step(self):
        clock = FakeClock(); mt = MediaTime(clock)
        stream = Stream(clock, 0.957)
        stream.run(mt, 2.5)
        stream.ts -= int(0.48 * FS)
        stream.run(mt, 26)
        self.assertAlmostEqual(mt.ratio, 1 / 0.957, delta=0.001)

    def test_raw_delay_converts_media_seconds_to_host_seconds(self):
        clock = FakeClock(); mt = MediaTime(clock)
        feed(mt, clock, 0.957, 10)
        self.assertAlmostEqual(mt.raw_delay(0.020), 0.020 * 0.957, delta=0.0001)


if __name__ == "__main__":
    unittest.main()
