import random
import unittest

import rtp_hold
from rtp_hold import FRAME_SAMPLES, AdaptiveRtpHold


def feed(hold, arrivals, *, ssrc=1, ts0=0):
    """Packet i (RTP time ts0 + 160 i) arrives at arrivals[i]; list order is arrival order when given as pairs."""
    for item in arrivals:
        i, at = item
        hold.note(at, (ts0 + i * FRAME_SAMPLES) & 0xFFFFFFFF, ssrc)
    return hold


def in_order(n, *, start=100.0, extra=lambda i: 0.0):
    return [(i, start + i * 0.02 + extra(i)) for i in range(n)]


def make_late(order, i, after):
    """Packet i instead arrives just after packet ``after`` (> i)."""
    pos = next(k for k, (j, _) in enumerate(order) if j == i)
    order.pop(pos)
    at = next(k for k, (j, _) in enumerate(order) if j == after)
    order.insert(at + 1, (i, order[at][1] + 0.005 if after < order[-1][0] else order[at][1] + 0.001))
    return order


class AdaptiveRtpHoldTests(unittest.TestCase):
    def test_a_steady_path_needs_no_hold(self):
        self.assertEqual(feed(AdaptiveRtpHold(), in_order(500)).hold, 0)

    def test_a_delay_step_or_a_stall_and_burst_needs_no_hold(self):
        # 2026-11-22 relay pair: every packet from 2.8 s on came 157 ms later. Our drain is arrival-relative.
        step = feed(AdaptiveRtpHold(), in_order(500, extra=lambda i: 0.157 if i >= 140 else 0.0))
        self.assertEqual(step.hold, 0)
        burst = feed(AdaptiveRtpHold(), in_order(500, extra=lambda i: 0.3 - (i - 200) * 0.02 if 200 <= i < 215 else 0.0))
        self.assertEqual(burst.hold, 0)

    def test_reordered_packets_grow_the_hold_to_cover_them(self):
        order = make_late(make_late(in_order(160), 120, 124), 150, 154)   # each after four newer packets
        hold = feed(AdaptiveRtpHold(), order)
        self.assertEqual(hold.reordered, 2)
        self.assertEqual(hold.hold, 4 * FRAME_SAMPLES)       # newer RTP time had run four frames ahead

    def test_a_lone_straggler_is_covered_but_does_not_linger(self):
        # One packet 1 s late among in-order traffic sets a 1 s hold; one frame per 5 s took ~4 min to come back
        # down (review-11-27). Halving the excess per interval brings it down soon after the window.
        order = make_late(in_order(300), 150, 200)
        hold = feed(AdaptiveRtpHold(), order)
        self.assertEqual(hold.hold, 50 * FRAME_SAMPLES)
        feed(hold, [(i, 100.0 + i * 0.02) for i in range(300, 300 + 50 * 65)])   # 65 s more, in order
        self.assertEqual(hold.hold, 0)

    def test_a_duplicate_is_not_reordering(self):
        order = in_order(200)
        order.insert(160, (150, order[159][1] + 0.001))     # a copy of packet 150, ten packets on
        hold = feed(AdaptiveRtpHold(), order)
        self.assertEqual((hold.hold, hold.reordered, hold.duplicates), (0, 0, 1))

    def test_a_new_ssrc_keeps_the_path_hold(self):
        # The hold describes the network path, not the source; only the ordering reference restarts.
        hold = feed(AdaptiveRtpHold(), make_late(make_late(in_order(160), 120, 124), 150, 154), ts0=900000)
        self.assertEqual(hold.hold, 4 * FRAME_SAMPLES)
        feed(hold, [(i, 104.0 + i * 0.02) for i in range(20)], ssrc=2, ts0=0)
        self.assertEqual((hold.hold, hold.reordered), (4 * FRAME_SAMPLES, 2))

    def test_the_hold_decays_once_the_window_holds_nothing_that_large(self):
        order = make_late(make_late(in_order(160), 120, 124), 150, 154)
        hold = feed(AdaptiveRtpHold(window_seconds=5.0, shrink_interval_seconds=1.0), order)
        self.assertEqual(hold.hold, 4 * FRAME_SAMPLES)
        feed(hold, [(i, 100.0 + i * 0.02) for i in range(160, 160 + 600)])   # 12 s more, in order
        self.assertEqual(hold.hold, 0)

    def test_the_cap_bounds_it(self):
        order = make_late(make_late(in_order(260), 10, 199), 20, 210)   # both ~3.8 s late
        self.assertEqual(feed(AdaptiveRtpHold(), order).hold, rtp_hold.HOLD_CAP_SAMPLES)
        self.assertEqual(rtp_hold.HOLD_CAP_SAMPLES, 8000)       # 1 s
        order = make_late(make_late(in_order(200), 10, 40), 50, 80)   # both 0.6 s late: under the cap
        self.assertEqual(feed(AdaptiveRtpHold(), order).hold, 30 * FRAME_SAMPLES)

    def test_a_new_ssrc_whose_clock_restarts_is_not_reordering(self):
        hold = feed(AdaptiveRtpHold(), in_order(100), ts0=900000)
        # The Patton gateways switch SSRC mid-tone with the timestamp restarted at 0 (2026-11-22).
        feed(hold, [(i, 103.0 + i * 0.02) for i in range(100)], ssrc=2, ts0=0)
        self.assertEqual((hold.hold, hold.reordered), (0, 0))

    def test_timestamps_wrap(self):
        hold = feed(AdaptiveRtpHold(), in_order(50), ts0=0xFFFFFFFF - 10 * FRAME_SAMPLES)
        self.assertEqual((hold.hold, hold.reordered), (0, 0))


class DceUsesTheAdaptiveHoldTests(unittest.TestCase):
    def session(self):
        import socket
        from modem_dce import OnlineAudioSession
        sock, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.addCleanup(peer.close)
        session = OnlineAudioSession(sock, ("127.0.0.1", 9), "originate", "answer", line_mode="chain")
        self.addCleanup(sock.close)
        return session

    def test_ordering_engines_take_the_floor_or_the_measured_hold(self):
        from types import SimpleNamespace
        session = self.session()
        session._v22 = SimpleNamespace(kind="v32")
        self.assertEqual(session._rtp_jitter_samples, 320)            # floor: two frames
        session._rtp_hold.hold = 800
        self.assertEqual(session._rtp_jitter_samples, 800)            # measured lateness beyond it
        session._v22 = SimpleNamespace(kind="v22")
        self.assertEqual(session._rtp_jitter_samples, 0)              # V.22 automode keeps no hold

    def test_received_packets_drive_the_hold(self):
        import struct
        from types import SimpleNamespace
        session = self.session()
        session._v22 = SimpleNamespace(kind="v34")
        pt = session.rtp_payload_type
        order = make_late(make_late(in_order(200, start=50.0), 120, 124), 150, 154)   # each after four newer
        for i, at in order:
            packet = struct.pack("!BBHII", 0x80, pt, i, i * 160, 7) + bytes(160)
            session.handle_rtp_packet(packet, received_at=at)
        self.assertEqual(session._rtp_hold.hold, 4 * 160)
        self.assertEqual(session._rtp_jitter_samples, 4 * 160)         # above the two-frame floor

    def test_an_explicit_hold_pins_it(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"EL_MODEM_RTP_JITTER_MS": "60"}):
            session = self.session()
        self.assertEqual(session._rtp_jitter_samples, 480)


if __name__ == "__main__":
    unittest.main()
