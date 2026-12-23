"""What a call asks of the Windows scheduler: a 1 ms timer and no power throttling, only while the call lasts.

Without them the 20 ms packet clock runs on 15.6 ms ticks, and Windows 11 runs a process with no visible window at a
fraction of the CPU speed (7x slower measured on an i7-13620H, 2026-12-22), so start-up work misses its deadlines.
A request that Windows refuses is reported in the call metrics; the call goes on without it.
"""
from __future__ import annotations

import ctypes
import os
import threading


class TimerResolutionRequest:
    """Pair WinMM timeBeginPeriod/timeEndPeriod within one active call.

    The request is process-scoped on current Windows versions and held only while a real-time audio session is active.
    ``EL_MODEM_WINDOWS_TIMER_RESOLUTION_MS`` picks another period (1-15) or turns it off (0).
    """

    def __init__(self, milliseconds: int, *, platform: str | None = None,
                 library_loader=None):
        if isinstance(milliseconds, bool) or not isinstance(milliseconds, int):
            raise ValueError("timer resolution must be an integer number of milliseconds")
        if not 1 <= milliseconds <= 15:
            raise ValueError("timer resolution must be between 1 and 15 milliseconds")
        self.milliseconds = milliseconds
        self.platform = os.name if platform is None else platform
        self._library_loader = library_loader
        self._winmm = None
        self.status = "not_started"
        self.begin_result = None
        self.end_result = None

    @classmethod
    def from_environment(cls, environ=None, **kwargs):
        environ = os.environ if environ is None else environ
        raw = environ.get("EL_MODEM_WINDOWS_TIMER_RESOLUTION_MS")
        if raw is None or raw == "":
            return cls(1, **kwargs) if kwargs.get("platform", os.name) == "nt" else None
        try:
            milliseconds = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("EL_MODEM_WINDOWS_TIMER_RESOLUTION_MS must be an integer") from exc
        if milliseconds == 0:
            return None
        return cls(milliseconds, **kwargs)

    def start(self) -> None:
        if self.status != "not_started":
            raise RuntimeError("timer-resolution request already started")
        if self.platform != "nt":
            self.status = "unsupported_platform"
            return
        loader = self._library_loader or ctypes.WinDLL
        try:
            winmm = loader("winmm")
            begin = winmm.timeBeginPeriod
            end = winmm.timeEndPeriod
        except (OSError, AttributeError):
            self.status = "request_failed"
            return
        begin.argtypes = [ctypes.c_uint]
        begin.restype = ctypes.c_uint
        end.argtypes = [ctypes.c_uint]
        end.restype = ctypes.c_uint
        result = int(begin(self.milliseconds))
        self.begin_result = result
        if result != 0:
            self.status = "request_failed"
            return
        self._winmm = winmm
        self.status = "active"

    def close(self) -> None:
        if self.status != "active":
            return
        result = int(self._winmm.timeEndPeriod(self.milliseconds))
        self.end_result = result
        self.status = "released" if result == 0 else "release_failed"
        self._winmm = None

    def report(self) -> dict:
        return {
            "period_ms": self.milliseconds,
            "platform": self.platform,
            "status": self.status,
            "begin_result": self.begin_result,
            "end_result": self.end_result,
        }


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]


class PowerThrottlingOptOut:
    """Run this process at full speed, and keep its timer request honoured, while any call is active.

    The setting belongs to the process, so overlapping calls (one tearing down as the next starts) share it: the first
    one in asks for it and the last one out hands the choice back to Windows. Where the timer flag is refused
    (Windows 10 does not have it), the speed flag is asked for alone.
    """
    PROCESS_POWER_THROTTLING = 4
    EXECUTION_SPEED = 1
    IGNORE_TIMER_RESOLUTION = 4
    _lock = threading.Lock()                    # guards the two below and every instance's status
    _holders = 0
    _accepted = 0                               # flags Windows accepted, shared by all holders

    def __init__(self, *, platform: str | None = None, set_state=None):
        self.platform = os.name if platform is None else platform
        self._set_state = set_state or self._set_process_state
        self.status = "not_started"
        self.flags = 0

    @classmethod
    def _set_process_state(cls, control_mask: int) -> bool:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        call = kernel32.SetProcessInformation
        call.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        call.restype = ctypes.c_int
        state = _PowerThrottlingState(1, control_mask, 0)
        return bool(call(kernel32.GetCurrentProcess(), cls.PROCESS_POWER_THROTTLING,
                         ctypes.byref(state), ctypes.sizeof(state)))

    def start(self) -> None:
        shared = PowerThrottlingOptOut
        with self._lock:
            if self.status != "not_started":
                raise RuntimeError("power-throttling opt-out already started")
            if self.platform != "nt":
                self.status = "unsupported_platform"
                return
            if shared._holders == 0:
                shared._accepted = self._request()
            if not shared._accepted:
                self.status = "request_failed"
                return
            shared._holders += 1
            self.flags = shared._accepted
            self.status = "active"

    def _request(self) -> int:
        """The flags Windows accepted, 0 for none."""
        try:
            for flags in (self.EXECUTION_SPEED | self.IGNORE_TIMER_RESOLUTION, self.EXECUTION_SPEED):
                if self._set_state(flags):
                    return flags
        except (OSError, AttributeError):       # a Windows without the call
            pass
        return 0

    def close(self) -> None:
        shared = PowerThrottlingOptOut
        with self._lock:
            if self.status != "active":
                return
            shared._holders -= 1
            released = True
            if shared._holders == 0:
                shared._accepted = 0
                try:
                    released = self._set_state(0)
                except (OSError, AttributeError):
                    released = False
            self.status = "released" if released else "release_failed"

    def report(self) -> dict:
        return {"platform": self.platform, "status": self.status, "flags": self.flags}


def release(*requests) -> None:
    """Close every request that was made (None: not made), each one even if closing another raises."""
    failure = None
    for request in requests:
        if request is not None:
            try:
                request.close()
            except Exception as exc:            # noqa: BLE001 -- the others still close; re-raised below
                failure = failure or exc
    if failure is not None:
        raise failure
