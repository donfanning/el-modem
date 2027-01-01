"""N401 is sized per call from the line rate and the measured round trip (OnlineAudioSession._dynamic_v42_frame_size)."""
import unittest
from types import SimpleNamespace

from modem_dce import OnlineAudioSession


def size(rate, rtt, top=None):
    fake = SimpleNamespace(
        _v22=SimpleNamespace(bit_rate=rate, v42_top_rate=top), line_speed=rate, debug=False,
        call_measurements=SimpleNamespace(rtt_upper=lambda: rtt),
        V42_N401_MIN=OnlineAudioSession.V42_N401_MIN, V42_N401_MAX=OnlineAudioSession.V42_N401_MAX,
        V42_RTT_UNMEASURED_S=OnlineAudioSession.V42_RTT_UNMEASURED_S)
    return OnlineAudioSession._dynamic_v42_frame_size(fake)


class DynamicN401Tests(unittest.TestCase):
    def test_a_fast_line_over_a_long_round_trip_gets_full_frames(self):
        self.assertEqual(size(33600, 0.366), 128)          # live: 32 held this link at 6.9 kbit/s
        self.assertEqual(size(14400, 0.98), 128)           # V.56bis 9a

    def test_a_slow_or_short_path_keeps_short_frames(self):
        self.assertEqual(size(2400, 0.1), 32)
        self.assertEqual(size(9600, 0.05), 32)

    def test_a_fast_line_over_a_short_round_trip(self):
        """Modems answer about 0.2 s later than the line: 34 octets held 33600 at half its speed over 76 ms."""
        self.assertGreaterEqual(15 * 8 * size(33600, 0.08), 33600 * 0.28)

    def test_in_between_it_covers_the_round_trip(self):
        n = size(9600, 0.3)
        self.assertGreaterEqual(15 * n * 8, 9600 * 0.3)
        self.assertLess(n, 128)

    def test_frames_are_sized_for_the_rate_the_line_can_rise_to(self):
        # Level 29, 2026-12-24: agreed at 24000 bit/s with 114 octets, received at 31200 later
        self.assertEqual((size(24000, 0.38), size(24000, 0.38, top=33600)), (117, 128))

    def test_no_measurement_uses_a_typical_voip_round_trip(self):
        self.assertEqual(size(33600, None), size(33600, OnlineAudioSession.V42_RTT_UNMEASURED_S))


if __name__ == "__main__":
    unittest.main()
