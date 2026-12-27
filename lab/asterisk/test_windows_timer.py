import gc
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from windows_timer import PowerThrottlingOptOut, TimerResolutionRequest, release


class _FakeCall:
    def __init__(self, result=0):
        self.result = result
        self.calls = []
        self.argtypes = None
        self.restype = None

    def __call__(self, milliseconds):
        self.calls.append(milliseconds)
        return self.result


class _FakeWinMM:
    def __init__(self, begin_result=0, end_result=0):
        self.timeBeginPeriod = _FakeCall(begin_result)
        self.timeEndPeriod = _FakeCall(end_result)


class WindowsTimerResolutionTests(unittest.TestCase):
    def test_one_millisecond_by_default_on_windows_only(self):
        self.assertEqual(TimerResolutionRequest.from_environment({}, platform="nt").milliseconds, 1)
        self.assertIsNone(TimerResolutionRequest.from_environment({}, platform="posix"))

    def test_zero_turns_it_off(self):
        self.assertIsNone(TimerResolutionRequest.from_environment(
            {"EL_MODEM_WINDOWS_TIMER_RESOLUTION_MS": "0"}, platform="nt"))

    def test_environment_value_must_be_supported_integer(self):
        for value in ("-1", "16", "one", "1.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TimerResolutionRequest.from_environment(
                    {"EL_MODEM_WINDOWS_TIMER_RESOLUTION_MS": value}
                )

    def test_non_windows_request_is_reported_without_loading_winmm(self):
        def fail_if_loaded(_name):
            self.fail("WinMM must not be loaded on non-Windows")

        request = TimerResolutionRequest(1, platform="posix", library_loader=fail_if_loaded)
        request.start()
        self.assertEqual(request.report()["status"], "unsupported_platform")
        request.close()

    def test_windows_request_is_paired_once_and_reported(self):
        winmm = _FakeWinMM()
        request = TimerResolutionRequest(1, platform="nt", library_loader=lambda _name: winmm)
        request.start()
        self.assertEqual(request.report()["status"], "active")
        request.close()
        request.close()
        self.assertEqual(winmm.timeBeginPeriod.calls, [1])
        self.assertEqual(winmm.timeEndPeriod.calls, [1])
        self.assertEqual(request.report()["status"], "released")
        self.assertEqual(request.report()["begin_result"], 0)
        self.assertEqual(request.report()["end_result"], 0)

    def test_refused_request_is_reported_and_does_not_end_the_call(self):
        winmm = _FakeWinMM(begin_result=97)
        request = TimerResolutionRequest(1, platform="nt", library_loader=lambda _name: winmm)
        request.start()
        request.close()
        self.assertEqual(request.report()["status"], "request_failed")
        self.assertEqual(winmm.timeEndPeriod.calls, [])


class PowerThrottlingOptOutTests(unittest.TestCase):
    def test_other_platforms_are_left_alone(self):
        opt_out = PowerThrottlingOptOut(platform="posix", set_state=lambda _mask: self.fail("not on this platform"))
        opt_out.start()
        opt_out.close()
        self.assertEqual(opt_out.report()["status"], "unsupported_platform")

    def test_overlapping_calls_hand_back_to_windows_once(self):
        asked = []
        first, second = (PowerThrottlingOptOut(platform="nt", set_state=lambda mask: asked.append(mask) or True)
                         for _ in range(2))
        first.start()
        second.start()
        first.close()
        first.close()
        self.assertEqual(asked, [5])
        second.close()
        self.assertEqual(asked, [5, 0])
        self.assertEqual(second.report()["status"], "released")

    def test_windows_without_the_timer_flag_still_gets_full_speed(self):
        opt_out = PowerThrottlingOptOut(platform="nt", set_state=lambda mask: mask in (0, 1))
        opt_out.start()
        self.assertEqual((opt_out.status, opt_out.flags), ("active", 1))
        opt_out.close()

    def test_refusal_or_missing_call_does_not_end_the_call(self):
        def missing(_mask):
            raise AttributeError("SetProcessInformation")
        for set_state in (lambda _mask: False, missing):
            opt_out = PowerThrottlingOptOut(platform="nt", set_state=set_state)
            opt_out.start()
            opt_out.close()
            self.assertEqual(opt_out.status, "request_failed")
        self.assertEqual(PowerThrottlingOptOut._holders, 0)

    def test_a_later_call_shares_what_the_first_one_was_granted(self):
        granted = PowerThrottlingOptOut(platform="nt", set_state=lambda _mask: True)
        later = PowerThrottlingOptOut(platform="nt", set_state=lambda mask: self.fail(f"asked again: {mask}"))
        granted.start()
        later.start()
        self.assertEqual(later.flags, 5)
        later.close()
        granted.close()

    def test_closing_twice_at_once_counts_once(self):
        asked, entered, go_on = [], threading.Event(), threading.Event()

        def set_state(mask):
            asked.append(mask)
            if mask == 0:
                entered.set()
                go_on.wait(5)
            return True
        opt_out = PowerThrottlingOptOut(platform="nt", set_state=set_state)
        opt_out.start()
        closers = [threading.Thread(target=opt_out.close) for _ in range(2)]
        closers[0].start()
        self.assertTrue(entered.wait(5))
        closers[1].start()                      # the first close is still under way
        closers[1].join(.2)
        go_on.set()
        for thread in closers:
            thread.join(5)
        self.assertEqual(PowerThrottlingOptOut._holders, 0)
        following = PowerThrottlingOptOut(platform="nt", set_state=set_state)
        following.start()
        following.close()
        self.assertEqual(asked, [5, 0, 5, 0])

    def test_missing_winmm_is_a_refusal(self):
        def missing(_name):
            raise OSError("winmm")
        request = TimerResolutionRequest(1, platform="nt", library_loader=missing)
        request.start()
        request.close()
        self.assertEqual(request.status, "request_failed")


class SessionReleaseTests(unittest.TestCase):
    """Whatever fails while a call starts or ends, the process gets its timer, power setting and collector back."""

    def session(self):
        from modem_dce import OnlineAudioSession
        self.winmm, self.asked = _FakeWinMM(), []
        was = gc.isenabled()
        gc.enable()
        self.addCleanup(gc.enable if was else gc.disable)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sock.close)
        environment = patch.dict("os.environ", {"EL_MODEM_GC_PAUSE": "1"})
        environment.start()
        self.addCleanup(environment.stop)
        session = OnlineAudioSession(sock, ("127.0.0.1", 9), "originate", "answer")
        session._timer_resolution_request = TimerResolutionRequest(1, platform="nt",
                                                                   library_loader=lambda _name: self.winmm)
        session._power_throttling = PowerThrottlingOptOut(
            platform="nt", set_state=lambda mask: self.asked.append(mask) or True)
        return session

    def assert_released(self):
        self.assertEqual(self.winmm.timeBeginPeriod.calls, self.winmm.timeEndPeriod.calls)
        self.assertEqual(self.winmm.timeEndPeriod.calls, [1])
        self.assertEqual(self.asked, [5, 0])
        self.assertEqual(PowerThrottlingOptOut._holders, 0)
        self.assertTrue(gc.isenabled())

    def test_normal_call(self):
        session = self.session()
        session.start()
        self.assertFalse(gc.isenabled())
        session.stop()
        self.assert_released()

    def test_recording_that_cannot_be_closed(self):
        from pcm_capture import PcmCapture
        with tempfile.TemporaryDirectory() as root:
            session = self.session()
            session._capture = capture = PcmCapture(str(Path(root)/"call"), "test")
            session.start()
            capture.stem = Path(root)/"gone"/"call"        # its closing note cannot be written
            session.stop()
            self.assert_released()
            self.assertIn("recording note not written", session._capture_stats["error"])

    def test_sender_that_cannot_be_joined(self):
        session = self.session()
        session.start()
        sender = session._thread

        class Unjoinable:
            is_alive = staticmethod(lambda: True)

            def join(self, timeout=None):
                raise RuntimeError("join")
        session._thread = Unjoinable()
        with self.assertRaises(RuntimeError):
            session.stop()
        sender.join(2)
        self.assert_released()

    def test_sender_that_cannot_be_started(self):
        session = self.session()
        with patch.object(session._thread, "start", side_effect=RuntimeError("no thread")):
            with self.assertRaises(RuntimeError):
                session.start()
        self.assert_released()

    def test_one_failing_release_does_not_keep_the_other(self):
        closed = []

        class Request:
            def __init__(self, name, fails):
                self.name, self.fails = name, fails

            def close(self):
                closed.append(self.name)
                if self.fails:
                    raise OSError(self.name)
        with self.assertRaisesRegex(OSError, "timer"):
            release(Request("timer", True), None, Request("power", False))
        self.assertEqual(closed, ["timer", "power"])


if __name__ == "__main__":
    unittest.main()
