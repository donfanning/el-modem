#!/usr/bin/env python3
"""Linux PTY and a small Hayes-style DCE command interpreter for the lab."""

import _thread
import argparse
import contextlib
import cmath
import copy
import hashlib
import json
import math
import os
import re
import select
import signal
import socket
import struct
import sys
import threading
import time
import textwrap
from collections import deque
from collections.abc import Callable
from queue import SimpleQueue

# ``bell103.py`` lives alongside this file in the Docker image (everything is
# flattened into /app/) but lives in the audio-peer/ subdirectory in the
# source tree, so fall back to adding that directory to the import path for
# local/non-Docker runs.
_AUDIO_PEER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio-peer")
if os.path.isdir(_AUDIO_PEER_DIR) and _AUDIO_PEER_DIR not in sys.path:
    sys.path.append(_AUDIO_PEER_DIR)
import media_time  # noqa: E402  network-rate media clock (see media_time.py)

from bell103 import Bell103Receiver, Bell103StreamTransmitter  # noqa: E402
from bell212 import Bell212Receiver, Bell212StreamTransmitter  # noqa: E402
from call_progress import AnsweredCallVoiceWatch, OutgoingCallProgressMonitor  # noqa: E402
from pcm_slip import delay_steps  # noqa: E402
from g711 import LAWS as G711_LAWS, linear_to_ulaw, ulaw_to_linear  # noqa: E402,F401  (tests take the last two here)
from lapm_lite import ArqSession  # noqa: E402
from negotiation import (  # noqa: E402
    MODE_BELL103,
    MODE_BELL212,
    ModeNegotiator,
    line_speed,
)
from pcm_capture import capture_from_env  # noqa: E402
from sip_uac import SipOriginateCall  # noqa: E402
from sip_uas import SipIncomingCallServer  # noqa: E402
from iax_transport import IaxMediaSocket, IaxTransport  # noqa: E402

from windows_timer import PowerThrottlingOptOut, TimerResolutionRequest, release as release_windows_requests  # noqa: E402
from modem_build import build_timestamp  # noqa: E402
from modem_pnp import identification as pnp_identification  # noqa: E402
from modem_diagnostics import finite, line_metrics, pcm_dbfs, recorded_fallbacks  # noqa: E402
from modem_help import help_screen  # noqa: E402


MAX_COMMAND_BYTES = 256


def _note_call_end(session, reason: str, **detail) -> None:
    """Record why a call ended on the session, for its final metrics. The first reason wins."""
    if session is None or getattr(session, "call_end", None) is not None:
        return
    created = getattr(session, "_created", None)
    session.call_end = {"reason": reason, **detail,
                        "at_seconds": None if created is None else round(time.monotonic() - created, 3)}


def _write_json_durable(path, value) -> None:
    """Write JSON so a reader never sees half a file and a crash or kill right after still finds it on disk:
    a temporary file in the same directory, flushed and fsynced, renamed over the target, then the directory
    fsynced so the rename itself is durable."""
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    temporary = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, default=_metrics_json_default)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass                                    # some filesystems refuse a directory fsync; the file itself is synced
    finally:
        os.close(descriptor)


class TerminationGuard:
    """A stop signal becomes KeyboardInterrupt in the main thread at whatever bytecode it is running: SIGTERM (docker
    stop, service stop), Windows' Ctrl+Break, Ctrl+C, and interrupt_main() when the parent process has gone. Inside a held section it waits until the section ends: a stop that lands in the middle of a call's
    teardown no longer cuts the call report short (2026-11-23: the DTE hangup and the stop arrive together, and the
    interrupt aborted the teardown before the report was written, with the session already dropped)."""

    _depth = 0
    _pending = False
    # Reentrant: Python runs the handler in the main thread between bytecodes, possibly while that same thread
    # holds this lock inside held()/_leave(); a plain Lock would deadlock the shutdown there.
    _lock = threading.RLock()

    @classmethod
    def install(cls) -> None:
        for name in ("SIGTERM", "SIGBREAK", "SIGINT"):          # SIGBREAK: Windows only
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), cls.handle_stop)

    @classmethod
    def handle_stop(cls, signum=None, frame=None) -> None:
        with cls._lock:
            if cls._depth:
                cls._pending = True
                return
        raise KeyboardInterrupt

    @classmethod
    @contextlib.contextmanager
    def held(cls):
        with cls._lock:
            cls._depth += 1
        released = False
        try:
            yield
        except BaseException:
            released = True
            if cls._leave():
                _thread.interrupt_main()        # another error is propagating: deliver the held stop after it
            raise
        finally:
            if not released and cls._leave():
                if threading.current_thread() is threading.main_thread():
                    raise KeyboardInterrupt
                _thread.interrupt_main()        # the shutdown belongs to the main thread, not this one

    @classmethod
    def _leave(cls) -> bool:
        """Leave a held section; True when it was the outermost and a stop arrived meanwhile."""
        with cls._lock:
            cls._depth -= 1
            if cls._depth or not cls._pending:
                return False
            cls._pending = False
            return True


# The call report's one-line stderr summary: enough to judge a call from the container log alone.
CALL_SUMMARY_KEYS = ("call_end", "tx_rate", "rx_rate", "error_control", "v42_mode", "call_measurements")


def _per_call_capture_paths(capture) -> str | None:
    """Point this call's diagnostic captures at the call's own PCM stem.

    ``--dsp-capture`` and ``--metrics-file`` name one prefix for the whole worker run, so every call overwrote the
    previous call's DSP capture (``.dsp.npz``/``.dsp.json``/TRN dumps) and metrics: only the last call of a run kept
    them (TODO "Fix first" item 16). The V.34 engine reads ``EL_MODEM_DSP_CAPTURE`` when it attaches during the call,
    so setting it per call here, before the engine exists, gives each call ``<stem>.dsp*`` next to its
    ``<stem>.rx.raw``. A worker runs one call at a time, so the process-wide variable is safe. The run-level prefix
    is kept in ``EL_MODEM_DSP_CAPTURE_RUN`` (its ``.armed.json``/``.ready.json`` markers stay there). Returns the
    call stem, or None when this call records no PCM."""
    if capture is None:
        return None
    run_prefix = os.environ.get('EL_MODEM_DSP_CAPTURE_RUN')
    if run_prefix is None and os.environ.get('EL_MODEM_DSP_CAPTURE'):
        run_prefix = os.environ['EL_MODEM_DSP_CAPTURE']
        os.environ['EL_MODEM_DSP_CAPTURE_RUN'] = run_prefix
    if run_prefix:
        os.environ['EL_MODEM_DSP_CAPTURE'] = capture.stem + '.dsp'
    return capture.stem


def _metrics_json_default(value):
    """Encode non-JSON telemetry values without failing DCE teardown."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return {"byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"metrics value {type(value).__name__} is not JSON serializable")
PRODUCT = "EL-MODEM"
VERSION = "1.2.0"
PRODUCT_CODE = "0120"          # four digits: major, minor, patch (V1.2.0)
STORED_NUMBER_SLOTS = 4        # phone-number slots 0-3 (AT&Zn=, ATDSn)
PNP_ID = "ELM0001"            # three-letter vendor tag + number; not registered with any PnP authority
PROJECT_URL = "https://github.com/donfanning/el-modem"

_RUNTIME_CLOCK_INFO = {
    "source": "time.monotonic",
    "implementation": time.get_clock_info("monotonic").implementation,
    "resolution_seconds": time.get_clock_info("monotonic").resolution,
}


# Transmit backlog (bits) at which the DTE is made to wait: CTS drops on backends that have the line, and the
# same figure DriverSerial, ComSerial and PipeSerial use.
DTE_BACKLOG_BITS = 40960


def dte_read_fds(ser, *, online, flow_control, backlog_bits, data_mode=True, dtr_ends_it=True, break_ends_it=False):
    """The DTE descriptors to read on this pass of the main loop.

    A backend with a CTS line (driver, pipe, COM, device) makes the terminal wait by dropping CTS. A PTY or a
    TCP socket has no such line, so with flow control on (any &K but 0) El-Modem stops reading it while the
    transmit backlog is over the CTS threshold: the DTE's writes then block in its own buffers, as they would
    on CTS. Without that, a host pushing a file (sz into a 14400 bit/s call) had the whole file swallowed in
    seconds and gave up waiting for the far end's acknowledgement while minutes of it were still queued.
    ``backlog_bits`` is a callable, asked only when the gate can apply.
    """
    hold_input = getattr(ser, "hold_input", None)
    if hold_input is not None:              # holds the data back itself, and still hears DTR and BREAK
        hold_input(bool(online and flow_control and backlog_bits() >= DTE_BACKLOG_BITS), data_mode,
                   dtr_ends_it=dtr_ends_it, break_ends_it=break_ends_it, call_up=online)
    elif (online and flow_control and not getattr(ser, "supports_modem_control", False)
            and backlog_bits() >= DTE_BACKLOG_BITS):
        return []
    return list(ser.fds())


class ReceivePacer:
    """Spread what error control delivers a frame at a time over the time the line took to carry it.

    All of a frame reaches the terminal at once, when its check sequence has been seen: at 2400 bit/s 32 octets every
    130 ms, at 9600 a far end's 128 every 110 ms. lrzsz 0.13 allows 0.1 s between two bytes of an XMODEM block (0.12
    about a second), so with V.42 at 2400 every XMODEM transfer failed at its first block. Holding a frame's tail until
    the next frame is due makes it a stream again. No octet waits longer than one frame takes, and none waits where
    frames are too short to notice.
    """

    PAUSE = 0.05            # half the shortest limit known (lrzsz's): the rest is for the loop and the network's jitter
    BITS = 10               # of line time for an octet: 8, and the frame's own octets, a fifth of the short ones

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.span, self.speed, self.credit, self.at = 0.0, None, 0.0, 0.0

    def arrived(self, octets: int, line_rate: float, queued: int, now: float, longest: int | None = None) -> None:
        """``octets`` have come at once; ``queued`` are waiting, these included. Without error control a delivery is
        a packet's worth, 20 ms, and nothing waits. ``longest``: what a frame can hold, where decompression made more
        of it than the line carried."""
        took = self.BITS * min(octets, longest or octets) / line_rate if line_rate > 0 else 0.0
        self.span = max(took, self.span * 7 / 8)            # frames differ: the longest of the last few
        earlier = 0.0
        if self.speed is not None and queued > octets:      # what still waits is not put off by what came after it
            earlier = self.speed
            self.credit += earlier * max(0.0, now - self.at)
        else:
            self.credit = 1.0                               # the first one at once
        self.at = now
        self.speed = max(queued / self.span, 1 / self.PAUSE, earlier) if self.span > self.PAUSE else None

    def due(self, queued: int, now: float) -> int:
        """How many of the ``queued`` octets the terminal gets now."""
        if self.speed is None:
            return queued
        self.credit += self.speed * max(0.0, now - self.at)
        self.at = now
        count = min(queued, int(self.credit))
        self.credit -= count
        return count


def v42_release_blocks_dte_data(session) -> bool:
    """Whether an established LAPM stream has released to an undecoded mode.

    V.42 startup is allowed to fall back to raw asynchronous data when the
    peer never establishes LAPM. After LAPM was established, however, a DISC
    or failed link must not expose the raw demodulator's post-release noise to
    the terminal. Compression recovery remains eligible to re-establish LAPM.
    """
    if session is None:
        return False
    auto = getattr(session, "_auto", None)
    engine = getattr(auto, "engine", None) if auto is not None else None
    if engine is None:
        engine = getattr(session, "_v22", None)
    engine = getattr(engine, "engine", None) or engine
    if engine is None:
        return False
    mode = getattr(engine, "v42_mode", None)
    established = getattr(engine, "v42_ever_established", None)
    if established is None:
        established = getattr(engine, "_v42_ever_established", False)
    return bool(established) and mode not in ("lapm", "recovering")


def _configure_runtime_clock(*, platform=None, monotonic_info=None, perf_counter_info=None):
    """Use a fine-grained monotonic clock for the 20 ms modem runtime.

    CPython 3.11/3.12 on Windows implements ``time.monotonic`` with
    ``GetTickCount64`` (typically 15.625 ms resolution). ``perf_counter`` is
    monotonic and uses the high-resolution performance counter there. Select
    it only when it is measurably finer; changing the shared ``time`` module
    keeps every dynamically imported modem component on one clock domain.
    """
    global _RUNTIME_CLOCK_INFO
    platform = os.name if platform is None else platform
    monotonic_info = monotonic_info or time.get_clock_info("monotonic")
    perf_counter_info = perf_counter_info or time.get_clock_info("perf_counter")
    if platform == "nt" and perf_counter_info.resolution < monotonic_info.resolution:
        previous_monotonic = time.monotonic
        time.monotonic = time.perf_counter
        # threading imports ``monotonic`` into its private _time alias. If it
        # was imported before this runtime setup, timed Event/Condition waits
        # would otherwise keep using GetTickCount64 while modem deadlines use
        # QueryPerformanceCounter. Keep those timeout calculations aligned.
        threading_clock_updated = (
            getattr(threading, "_time", None) is previous_monotonic
        )
        if threading_clock_updated:
            threading._time = time.perf_counter
        _RUNTIME_CLOCK_INFO = {
            "source": "time.perf_counter",
            "implementation": perf_counter_info.implementation,
            "resolution_seconds": perf_counter_info.resolution,
            "replaced_implementation": monotonic_info.implementation,
            "replaced_resolution_seconds": monotonic_info.resolution,
            "threading_clock_updated": threading_clock_updated,
        }
    else:
        _RUNTIME_CLOCK_INFO = {
            "source": "time.monotonic",
            "implementation": monotonic_info.implementation,
            "resolution_seconds": monotonic_info.resolution,
        }
    return dict(_RUNTIME_CLOCK_INFO)


def _sip_setup_trace(event: str, **fields: object) -> None:
    """Opt-in call-setup diagnostics; never include numbers, headers, or SDP."""
    if os.environ.get("EL_MODEM_SIP_TRACE") != "1":
        return
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"SIPTRACE side=dce event={event} {details}".rstrip(), file=sys.stderr, flush=True)

# Network settings live in string S-registers 100-129 (ATS100=host, ATS100? to read). Passwords read back masked.
NET_REGISTERS = {
    100: ("SIP SERVER", "5060 default port in S101"), 101: ("SIP PORT", ""), 102: ("SIP USER", ""),
    103: ("SIP PASSWORD", ""), 104: ("SIP REGISTRAR", "host[:port]; empty = do not register"),
    105: ("SIP CALLER NUMBER", ""), 106: ("SIP CONTACT HOST", "address providers send incoming calls to"),
    110: ("IAX SERVER", ""), 111: ("IAX PORT", ""), 112: ("IAX USER", ""), 113: ("IAX PASSWORD", ""),
    114: ("IAX CALLER NUMBER", ""), 115: ("IAX REGISTER", "0/1"),
    120: ("TRUNK", "0 = SIP, 1 = IAX"),
}
NET_SECRETS = (103, 113)
NET_DEFAULTS = {101: "5060", 111: "4569", 115: "0", 120: "0"}

CALL_RESULTS = {"RING", "BUSY", "VOICE", "NO ANSWER", "NO CARRIER", "CONNECT", "NO DIALTONE"}
FINAL_CALL_RESULTS = {"BUSY", "VOICE", "NO ANSWER", "NO CARRIER", "CONNECT", "NO DIALTONE"}
RTP_FRAME_SECONDS = 0.02
# A held packet is due just when the packet that takes its place should come. One that waits this much longer for it is
# one wake-up and one look at the buffer for both; a packet that has not come by then goes missing as before.
DEADLINE_SLACK_SECONDS = 0.004
IFC_HOLD_LOW = 16384                    # octets held for the terminal: at twice this the far end is asked to wait
TIMESTAMP_SPACE = socket.CMSG_SPACE(16) if hasattr(socket, "CMSG_SPACE") else 0       # the kernel's time of arrival
# How often the main loop looks at everything while packets bring nothing for the terminal and nothing waits. What comes
# in the meantime wakes it, and the speed a V.34 line carries is looked at more often. The front panel is told as often.
CALM_LOOK_SECONDS, RATE_LOOK_SECONDS = 0.5, 0.2
# With error control and data coming in, the received packets are taken two at a time: that saves every second wake-up,
# and the time a processor takes to find its way back into the work. None waits longer than one of them takes. The
# second one has a little time to come.
PAIR_SECONDS = 2 * RTP_FRAME_SECONDS + 0.0015
# Waiting for the next frame: a sleep costs less than waiting on an Event. Not on Windows, where the sender's timer
# settings (TimerResolutionRequest) were measured with the Event.
PAUSE = None if sys.platform == "win32" else time.sleep
RTP_SAMPLES_PER_FRAME = 160
RTP_CLOCK_RATE = 8000
RTP_HEADER = struct.Struct("!BBHII")          # version and flags, marker and payload type, sequence, timestamp, SSRC
V23_RTP_SAMPLES_PER_FRAME = 80  # 10 ms cadence for V.23 circuit-109 timing
XON = 0x11
XOFF = 0x13
# Watermarks are in queued *bits* (10 bits/char at Bell 103 8N1): ~1s of
# buffering triggers a pause request, draining back to ~1/3s resumes. These
# only matter when a DTE pushes data into the PTY faster than the 300 bps
# line can carry it (e.g. a host serial port or terminal emulator left at a
# much higher baud rate than the negotiated line speed).
FLOW_XOFF_HIGH_WATER_BITS = 300
FLOW_XON_LOW_WATER_BITS = 100
BELL212_DTE_BAUD_MIN = 1170
BELL212_DTE_BAUD_MAX = 1212


def bell212_dte_baud_for_serial(serial) -> int:
    """Return a supported Bell 212A DTE rate, defaulting to 1200.

    Backends without baud metadata retain the historical 1200-baud model.
    Only the narrow 1170..1212 rate mismatch is currently modeled; a
    high-speed buffered DTE is not a physical clock mismatch. PTY termios
    reports the application's nominal setting, not a measured or enforced
    physical clock.
    """
    get_baud = getattr(serial, "get_dte_baud", None)
    try:
        baud = get_baud() if callable(get_baud) else None
    except (OSError, ValueError):
        baud = None
    if isinstance(baud, int) and BELL212_DTE_BAUD_MIN <= baud <= BELL212_DTE_BAUD_MAX:
        return baud
    return 1200


def prepare_v42_break_dte_order(event: dict, serial, undelivered: bytearray) -> bool:
    """Apply the D/S buffer action that can be decided when BRK is indicated.

    D=1 discards data accumulated but not delivered. S=1,D=0 moves native
    serial output still queued in the OS behind the next BREAK. Byte-only
    transports cannot provide that ordering and return False.
    """
    if event.get("destructive"):
        discard = getattr(serial, "discard_output", None)
        try:
            applied = discard is not None and discard()
        except OSError:
            applied = False
        if applied:
            undelivered.clear()
            event["dte_action_prepared"] = True
        return applied
    if event.get("expedited"):
        reorder = getattr(serial, "place_break_before_pending_output", None)
        try:
            applied = reorder is not None and reorder()
        except OSError:
            applied = False
        if applied:
            event["dte_action_prepared"] = True
        return applied
    return True


def v42_break_can_be_delivered(event: dict, serial, undelivered: bytearray) -> bool:
    """Check that a non-destructive in-sequence BREAK follows prior DTE data."""
    if event.get("dte_action_failed"):
        return False
    if event.get("destructive") or event.get("expedited"):
        return bool(event.get("dte_action_prepared"))
    pending = getattr(serial, "output_pending", None)
    try:
        queued = pending() if pending is not None else None
    except OSError:
        queued = None
    return queued == 0 and not undelivered


def v42_break_options_for_k(value: int) -> tuple[bool, bool] | None:
    """Map Hayes ``\\K`` to V.42 (destructive, expedited) BREAK options."""
    if value in (0, 2, 4):
        return None
    if value == 1:
        return True, True
    if value == 3:
        return False, True
    if value == 5:
        return False, False
    raise ValueError("break control must be 0..5")


def v42_manual_break_options_for_k(value: int) -> tuple[bool, bool]:
    """Map Hayes ``\\B`` handling (destructive, expedited) for an online link."""
    if value in (0, 1):
        return True, True
    if value in (2, 3):
        return False, True
    if value in (4, 5):
        return False, False
    raise ValueError("break control must be 0..5")


class V42BreakRequestQueue:
    """Bound and serialize local DTE BREAK requests on one LAPM link."""

    def __init__(self, capacity: int = 8) -> None:
        self.capacity = max(1, int(capacity))
        self.pending: list[tuple[int | None, bool, bool]] = []
        self.in_flight = False

    @property
    def available(self) -> int:
        return max(0, self.capacity - len(self.pending) - int(self.in_flight))

    def enqueue(self, *, length_ms: int | None = None,
                destructive: bool, expedited: bool) -> bool:
        if self.available <= 0:
            return False
        self.pending.append((None if length_ms is None else int(length_ms),
                             bool(destructive), bool(expedited)))
        return True

    def service(self, request: Callable[..., bool]) -> bool:
        if self.in_flight or not self.pending:
            return False
        length_ms, destructive, expedited = self.pending[0]
        if not request(length_ms=length_ms, destructive=destructive,
                       expedited=expedited):
            return False
        self.pending.pop(0)
        self.in_flight = True
        return True

    def complete(self) -> bool:
        if not self.in_flight:
            return False
        self.in_flight = False
        return True

    def reset(self) -> None:
        self.pending.clear()
        self.in_flight = False


def v34_rx_timing_slips(engine) -> dict | None:
    """Snapshot timing slips and optional sampled equalizer-stage timings."""
    by_core = {}
    step_profile_by_core = {}
    slip_events_by_core = {}
    timing_state_by_core = {}
    timing_anomalies_by_core = {}
    timing_low_power_by_core = {}
    cores = [(name, getattr(engine, name, None))
             for name in ("caller", "answerer")]
    # V.90's V.34 fallback wraps a V34Modem, whose V34Caller owns the live
    # Phase-3 and Phase-4 receivers. Include those equalizers so the same
    # diagnostics work on the fallback path, not just a standalone V.34 call.
    fallback = getattr(engine, "_v34_fallback_engine", None)
    fallback_call = getattr(fallback, "caller", None)
    if fallback_call is not None:
        cores.extend((name, getattr(fallback_call, attr, None)) for name, attr in (
            ("v34_fallback_phase3", "_p3_rcv"),
            ("v34_fallback_phase4", "_p4rcv"),
        ))
    # V.90 analogue-caller fallback owns a V34AnswerModem, whose Phase-3
    # receiver is nested under answerer._p3['rcv'] rather than caller._p3_rcv.
    # Include that path too; otherwise the exact receiver-side fallback that
    # can block RTP TX has no per-stage profile in the call metrics.
    fallback_answerer = getattr(fallback, "answerer", None)
    fallback_answerer_p3 = getattr(fallback_answerer, "_p3", None)
    if isinstance(fallback_answerer_p3, dict):
        cores.extend((name, receiver) for name, receiver in (
            ("v34_fallback_answerer_phase3", fallback_answerer_p3.get("rcv")),
            ("v34_fallback_answerer_phase4",
             getattr(fallback_answerer, "_p4rcv", None)),
        ))
    for name in ("caller", "answerer"):
        core = dict(cores).get(name)
        receiver = getattr(core, "_p4rcv", None) if core is not None else None
        equalizer = getattr(receiver, "eq", None) if receiver is not None else None
        if equalizer is None:
            continue
        _record_equalizer_timing(name, equalizer, by_core,
                                 step_profile_by_core, slip_events_by_core,
                                 timing_state_by_core, timing_anomalies_by_core,
                                 timing_low_power_by_core)

    for name, receiver in cores[2:]:
        equalizer = getattr(receiver, "eq", None) if receiver is not None else None
        if equalizer is None:
            continue
        _record_equalizer_timing(name, equalizer, by_core,
                                 step_profile_by_core, slip_events_by_core,
                                 timing_state_by_core, timing_anomalies_by_core,
                                 timing_low_power_by_core)

    if not by_core:
        return None
    result = {"by_core": by_core, "total": sum(by_core.values())}
    if step_profile_by_core:
        result['symbol_eq_step_profile_by_core'] = step_profile_by_core
    fallback_phase3 = getattr(fallback_call, "_p3", None)
    fallback_startup_profile = getattr(
        fallback_phase3, "_startup_stage_profile", None)
    if fallback_startup_profile is not None:
        result['v34_fallback_phase3_startup_stages'] = list(
            fallback_startup_profile)
    fallback_answerer_phase3_rx = (
        fallback_answerer_p3.get("R")
        if isinstance(fallback_answerer_p3, dict) else None)
    fallback_answerer_startup_profile = getattr(
        fallback_answerer_phase3_rx, "_startup_stage_profile", None)
    if fallback_answerer_startup_profile is not None:
        result['v34_fallback_answerer_phase3_startup_stages'] = list(
            fallback_answerer_startup_profile)
    if slip_events_by_core:
        result['slip_events_by_core'] = slip_events_by_core
    if timing_state_by_core:
        result['timing_state_samples_by_core'] = timing_state_by_core
    if timing_anomalies_by_core:
        result['timing_anomalies_by_core'] = timing_anomalies_by_core
    if timing_low_power_by_core:
        result['timing_low_power_events_by_core'] = timing_low_power_by_core
    return result


def _record_equalizer_timing(name, equalizer, by_core, step_profile_by_core,
                             slip_events_by_core, timing_state_by_core,
                             timing_anomalies_by_core, timing_low_power_by_core):
    slips = getattr(equalizer, "slips", None)
    if isinstance(slips, int) and not isinstance(slips, bool):
        by_core[name] = slips
    profile = getattr(equalizer, "_step_profile", None)
    if profile is not None and profile.count:
        step_profile_by_core[name] = profile.report()
    trace = getattr(equalizer, "_timing_slip_trace", None)
    if trace is not None:
        slip_events_by_core[name] = list(trace)
    state_trace = getattr(equalizer, "_timing_state_trace", None)
    if state_trace is not None:
        timing_state_by_core[name] = list(state_trace)
    anomalies = getattr(equalizer, "_timing_anomaly_trace", None)
    if anomalies is not None:
        timing_anomalies_by_core[name] = list(anomalies)
    low_power = getattr(equalizer, "_timing_low_power_trace", None)
    if low_power is not None:
        timing_low_power_by_core[name] = list(low_power)


# Modulation switch guard times. After the CONFIRM exchange the sender lets
# the final old-mode frame drain, then goes silent for TX_GUARD_FRAMES (20 ms
# each) before the new carrier starts. The receive deaf interval covers the
# tail of the old-mode CONFIRM; Bell 212 then waits for the guard silence before
# acquiring its new carrier.
TX_GUARD_FRAMES = 10
RX_DEAF_SAMPLES = 480

# How far behind its schedule the RTP sender may fall and still catch up by sending frames back to back. Beyond it
# (the process was stopped, a debugger, a long host stall) the far end has long since played out what it had, and a
# burst of stale frames would only grow its jitter buffer, so the schedule restarts instead.
TX_CATCH_UP_SECONDS = 0.2


class EscapeSequenceDetector:
    """Detects the Hayes "+++" guard-time escape sequence without blocking.

    A match requires the configured plus character three times in a row,
    preceded and followed by at least ``guard_time`` seconds with no other
    bytes on the line. ``feed()`` is called with every chunk of terminal
    data (returning the bytes that are *not* part of a candidate sequence,
    so they can still be sent as online data), and ``poll()`` should be
    called periodically (e.g. once per select-loop iteration) so the
    trailing silence can be recognized even when no further bytes arrive.
    """

    def __init__(self, guard_time: float = 1.0, plus_char: int = 0x2B, plus_count: int = 3):
        self.guard_time = guard_time
        self.plus_char = plus_char
        self.plus_count = plus_count
        self._pending_plus = 0
        self._candidate = False
        self._last_byte_time = 0.0

    def feed(self, data: bytes, now: float) -> bytes:
        if (data and self.guard_time > 0 and not self._candidate                # a sequence starts after a silence:
                and (data[0] != self.plus_char or now - self._last_byte_time < self.guard_time)):       # not within ``data``
            self._last_byte_time = now
            return bytes(data)
        passthrough = bytearray()
        for byte in data:
            gap = now - self._last_byte_time
            self._last_byte_time = now
            if not self._candidate:
                if byte == self.plus_char and gap >= self.guard_time:
                    self._candidate = True
                    self._pending_plus = 1
                    continue
                passthrough.append(byte)
                continue
            if byte == self.plus_char and self._pending_plus < self.plus_count:
                self._pending_plus += 1
                continue
            # A non-'+' byte, or a 4th '+', cancels the candidate; whatever
            # was tentatively withheld is ordinary data after all.
            passthrough.extend(bytes([self.plus_char]) * self._pending_plus)
            passthrough.append(byte)
            self._candidate = False
            self._pending_plus = 0
        return bytes(passthrough)

    def poll(self, now: float) -> bool:
        if (
            self._candidate
            and self._pending_plus == self.plus_count
            and now - self._last_byte_time >= self.guard_time
        ):
            self._candidate = False
            self._pending_plus = 0
            self._last_byte_time = now
            return True
        return False

    def complete(self) -> bool:
        """The whole sequence is here; only the silence after it is not yet."""
        return self._candidate and self._pending_plus == self.plus_count


# V.250 5.6.1: what the terminal sends this soon after a command line, such as its line feed, does not abort it.
ABORT_IGNORE_SECONDS = 0.125


def dial_abort_applies(active_outbound, online_session, online, connect_pending, iax_dial_pending=False) -> bool:
    """Whether DTE input before connect must break the chain like a Hayes
    break: hang up and report NO CARRIER. Fires while an originate attempt is
    in flight, or while a session is up but CONNECT is still held for
    negotiation. Never once connected, and never for answer-pending states
    (those never set active_outbound and have no session)."""
    if online_session is not None and connect_pending:
        return True                                  # an answered call is `online` from the answer, not from CONNECT
    return (not online and online_session is None and not connect_pending
            and (active_outbound is not None or bool(iax_dial_pending)))


def v8_menu_names(menu: int | None) -> list[str]:
    """V.8 modulation bits as names, for the log and the call record."""
    from v8 import V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34  # noqa: PLC0415
    names = ((V8_MOD_V34, "V.34"), (V8_MOD_V32, "V.32bis"), (V8_MOD_V22, "V.22bis"), (V8_MOD_V21, "V.21"))
    return [name for bit, name in names if int(menu or 0) & bit]


# The RTP identities one call may have retired when the next is dialled (Codex review 1297). A call produces one or
# two (its stream, an SSRC restart, early media); the cap only stops an arbitrary datagram source from growing the
# set without bound. Past it the call is marked as overflowed: not all of it can be retired, so the next dial is
# refused once (NO CARRIER, no INVITE) instead of being exposed to an old stream (Codex reviews 1304/1306).
CALL_STREAMS_MAX = 64
STREAMS_OVERFLOW = ("overflow", None)


class PreAnswerCapture:
    """With --capture (MODEM_CAPTURE), the far end's audio of each outgoing call before it answers, as raw G.711
    mu-law: the call-progress classifier decides BUSY/VOICE on it, and nothing else kept it (a VOICE result on an
    automode fallback, 2026-12-13, could not be identified). One file per dial, bounded like the PCM capture."""

    def __init__(self) -> None:
        self.prefix = os.environ.get("MODEM_CAPTURE") or None
        try:
            self.limit = int(float(os.environ.get("MODEM_CAPTURE_SECONDS", "120")) * 8000)
        except ValueError:
            self.limit = 120 * 8000
        self._file = None
        self._written = 0
        self.path: str | None = None

    def start(self, label: str) -> None:
        self.stop()
        if not self.prefix:
            return
        self.path = f"{self.prefix}.preanswer.{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.{label}.ulaw"
        try:
            self._file = open(self.path, "wb")
        except OSError as exc:
            print(f"[capture] pre-answer audio not recorded: {exc}", file=sys.stderr, flush=True)
            self._file, self.path = None, None
        self._written = 0

    def write(self, payload: bytes) -> None:
        if self._file is None or self._written >= self.limit:
            return
        chunk = payload[: self.limit - self._written]
        try:
            self._file.write(chunk)
        except OSError:
            self.stop()
            return
        self._written += len(chunk)

    def stop(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            print(f"[capture] pre-answer audio: {self.path} ({self._written / 8000:.2f} s)", file=sys.stderr,
                  flush=True)
        self._file = None


class EscapeHold:
    """Holds received line bytes while the DCE sits in online command mode
    (after "+++" or &D1), instead of scrolling them over the OK prompt and
    any command being typed. Flushed in order on return-to-online (ATO),
    dropped on hangup or a new call. Bounded: keeps the most recent bytes."""

    LIMIT = 65536

    def __init__(self) -> None:
        self._buf = bytearray()
        self.dropped = 0

    def hold(self, data: bytes) -> int:
        dropped = 0
        if data:
            self._buf += data
            excess = max(0, len(self._buf) - self.LIMIT)
            if excess:
                del self._buf[:excess]
                self.dropped += excess
                dropped = excess
        return dropped

    def flush(self) -> bytes:
        data = bytes(self._buf)
        self._buf.clear()
        return data

    def clear(self) -> None:
        self._buf.clear()
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._buf)


V22_CONNECT_TIMEOUT_SECONDS = 45.0
# The connect watchdog is a no-progress bound, not a handshake timer. It counts from the handshake's latest progress:
# a new stage in the chain or the engine it selected, or a training restart (a retrain or a rate renegotiation the
# engine reports through ``training_restarts``). The engines' own protocol timers, which follow the measured round
# trip, pace the handshake; this bound only ends a call that stopped moving. A peer that retrains late is not cut off
# mid-handshake (2026-11-22: Astound's renegotiation after our retry was killed 2.4 s in, just as its CPd arrived),
# and an engine that cycles without learning anything ends itself (V.34: v34_cycles.TrainingCycles). The whole
# attempt is bounded by S7, the DTE's wait-for-carrier time, as on a Hayes modem.
# Lost-packet concealment for the V.22 modes: a gap of up to this many frames
# (100 ms) is filled by repeating the last received frame; longer gaps are
# filled with silence. See OnlineAudioSession.handle_rtp_packet.
CONCEAL_MAX_FRAMES = 5
# Shown after the speed in CONNECT (ATX1-ATX4) when V.42 LAPM error control is
# up; connect_result_text() builds the USR form from it (&A3: "CONNECT 2400/ARQ/LAPM"). ATX0 stays "CONNECT".
def usr_modulation_token(name: str) -> str:
    """The modulation token a USR modem printed in its CONNECT result, or '' where it had none."""
    upper = (name or "").upper().replace(".", "").replace(" ", "")
    for token in ("V92", "V90", "V34"):
        if token in upper:
            return token
    if upper.startswith("V32"):
        return "V32"                    # USR used V32 for V.32bis too
    return ""


CONNECT_LAPM_SUFFIX = "/LAPM"
CONNECT_V42BIS_SUFFIX = "/V42BIS"
CONNECT_MNP_SUFFIX = "/MNP"
# P0 (both directions), P1 (codewords), P2 (longest string) offered under AT%C1
V42BIS_PARAMS = (3, 1024, 8)
# Hayes numeric result codes for CONNECT at each line speed (ATV0).
NUMERIC_CONNECT_CODES = {300: 1, 1200: 5, 2400: 10, 4800: 11, 9600: 12, 14400: 13}
# Once a line has connected, losing its carrier for longer than this drops
# the call (NO CARRIER), as a real modem does after S10. Generous, because a
# retrain after a bad patch of packet loss legitimately takes a few seconds.
# An engine that has given up is not waited for (link_lost).
CARRIER_LOSS_SECONDS = 10.0


def _env_enabled(name: str) -> bool:
    """Treat common explicit false strings as disabled environment flags."""
    return os.environ.get(name, "").strip().lower() not in {"", "0", "false", "no", "off"}


class _V22Transmitter:
    """Presents a V22bisModem's transmit side as a stream transmitter."""

    def __init__(self, modem):
        self._modem = modem

    def feed_bytes(self, data: bytes) -> None:
        self._modem.feed_bytes(data)

    def pending(self) -> int:
        # The V.90/V.92 digital engines expose pending_bits as a property, every other engine as a method; the DTE
        # flow check calls this on all of them (calling the property's int crashed the digital answerer).
        pending = self._modem.pending_bits
        return int(pending() if callable(pending) else pending)

    def flow_state(self):
        state = getattr(self._modem, "v42_flow_state", None)
        return state() if state is not None else None

    def feed_bits(self, bits) -> None:
        self._modem.feed_bits(bits)

    def samples(self, count: int) -> list[int]:
        return self._modem.tx_samples(count)

    @property
    def prologue_remaining(self) -> int:
        return int(getattr(self._modem, "prologue_remaining", 0))

    def stop_calling_tone(self) -> None:
        stop = getattr(self._modem, "stop_calling_tone", None)
        if stop is not None:
            stop()

    def release_call_sequence(self) -> None:
        release = getattr(self._modem, "release_call_sequence", None)
        if release is not None:
            release()

    def set_tx_media_deadline(self, deadline: float) -> None:
        setter = getattr(self._modem, "set_tx_media_deadline", None)
        if setter is not None:
            setter(deadline)

    @property
    def tx_g711(self):
        """Expose a selected engine's optional exact-codeword RTP transmitter."""
        return getattr(self._modem, "tx_g711", None)


class _V22Receiver:
    """Presents a V22bisModem's receive side as a streaming receiver."""

    def __init__(self, modem):
        self._modem = modem

    def feed_pcm(self, pcm: bytes) -> bytes:
        return self._modem.feed_pcm(pcm)

    def set_rx_media_deadline(self, deadline: float) -> None:
        setter = getattr(self._modem, "set_rx_media_deadline", None)
        if setter is not None:
            setter(deadline)

    def note_concealed_rx(self, n: int) -> None:
        note = getattr(self._modem, 'note_concealed_rx', None)
        if note is not None:note(n)

    def note_transport_discontinuity_rx(self, n: int = 0) -> None:
        note = getattr(self._modem, 'note_transport_discontinuity_rx', None)
        if note is not None:note(n)


class _DynamicEngineRawG711Receiver:
    """Expose a selected chain engine's raw G.711 interface with handoff pre-roll.

    A chain can select its PCM engine while processing an RTP frame. The raw
    receiver is activated on the next frame, so retain a short exact-codeword
    tail and replay it after selection; otherwise the new engine misses the
    leading samples of a frame that straddles the V.8 handoff.
    """

    # V.8 selects the engine at a packet boundary. Two 20 ms packets preserve
    # the packet carrying the handoff plus a preceding detector window without
    # replaying a long stretch of unrelated V.8 audio into the new modem.
    PRE_ROLL_RECORDS = 2

    def __init__(self, engine):
        self._engine = engine
        self._pre_roll = deque(maxlen=self.PRE_ROLL_RECORDS)
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return (callable(getattr(self._engine, "feed_g711", None))
                and callable(getattr(self._engine, "feed_gap", None)))

    def feed_g711(self, payload: bytes, codec: str, context: dict) -> bytes:
        receiver = getattr(self._engine, "feed_g711", None)
        if not callable(receiver):
            raise RuntimeError("selected engine has no raw G.711 receive path")
        with self._lock:
            records = tuple(self._pre_roll)
            self._pre_roll.clear()
        output = bytearray()
        for kind, data, record_codec, record_context in records:
            feed = (getattr(self._engine, "feed_g711", None) if kind == "payload"
                    else getattr(self._engine, "feed_gap", None))
            if not callable(feed):
                raise RuntimeError(f"selected engine cannot replay raw G.711 {kind}")
            result = feed(data, record_codec, record_context)
            if not isinstance(result, (bytes, bytearray, memoryview)):
                raise TypeError("selected engine returned non-bytes from G.711 pre-roll")
            output.extend(result)
        result = receiver(bytes(payload), codec, context)
        if not isinstance(result, (bytes, bytearray, memoryview)):
            raise TypeError("selected engine returned non-bytes from raw G.711 receive")
        output.extend(result)
        return bytes(output)

    def observe_g711(self, payload: bytes, codec: str, context: dict) -> None:
        """``context`` is kept: the caller's own copy."""
        with self._lock:
            self._pre_roll.append(("payload", bytes(payload), codec, context))

    def observe_gap(self, samples: int, codec: str, context: dict) -> None:
        with self._lock:
            self._pre_roll.append(("gap", int(samples), codec, dict(context)))

    def feed_gap(self, samples: int, codec: str, context: dict) -> bytes:
        receiver = getattr(self._engine, "feed_gap", None)
        if not callable(receiver):
            raise RuntimeError("selected engine has no raw G.711 gap path")
        with self._lock:
            records = tuple(self._pre_roll)
            self._pre_roll.clear()
        output = bytearray()
        for kind, data, record_codec, record_context in records:
            feed = (getattr(self._engine, "feed_g711", None) if kind == "payload"
                    else getattr(self._engine, "feed_gap", None))
            if not callable(feed):
                raise RuntimeError(f"selected engine cannot replay raw G.711 {kind}")
            result = feed(data, record_codec, record_context)
            if not isinstance(result, (bytes, bytearray, memoryview)):
                raise TypeError("selected engine returned non-bytes from G.711 pre-roll")
            output.extend(result)
        result = receiver(samples, codec, context)
        if not isinstance(result, (bytes, bytearray, memoryview)):
            raise TypeError("selected engine returned non-bytes from raw G.711 gap")
        output.extend(result)
        return bytes(output)


class OnlineAudioSession:
    """Bridges a connected call's RTP media to a Bell 103 modem pair.

    ``tx_role``/``rx_role`` follow the Bell 103 convention already used in
    the test suite: the side that originated the call transmits as
    "originate" and must listen for an "answer"-role transmitter, and vice
    versa for the side that answered the call.
    """

    # An outgoing call's AnsweredCallVoiceWatch, set by the DCE from the answer (None otherwise).
    answered_voice_watch = None
    _rtp_follows = None                 # how the next packet begins, see _expect_next
    _plain_engine = None                # the engine of a call past its start, see _only_a_modem
    _plain_ahead = b""                  # the next frame to send, made together with the last one
    _plain_waits = b""                  # a received packet's samples that the engine gets with the next packet's
    _plain_raw = None                   # what takes its codewords, for V.90 and V.92: (feed_g711, tx_g711)

    def __init__(
        self,
        sock: socket.socket,
        remote_addr: tuple[str, int],
        tx_role: str,
        rx_role: str,
        negotiate: bool = False,
        supported_modes: tuple[int, ...] = (MODE_BELL103, MODE_BELL212),
        line_mode: str = "bell103",
        v22_rate: int = 1200,
        v23_rate: int = 1200,
        v42: bool = False,
        v42_frame_size: int | None = None,
        v42bis: bool = False,
        v42_xid_fallback: bool = True,
        v42_default_parameters: bool = False,
        mnp: bool = False,
        carrier_loss_seconds: float = CARRIER_LOSS_SECONDS,
        v32_rates: tuple[int, ...] = (9600, 7200, 4800),
        bell212_char_bits: int = 10,
        bell212_parity: str = "E",
        bell212_dte_baud: int = 1200,
        bell212_leased_line: bool = False,
        chain: dict | None = None,
        calling_tone: bool = False,
        v25_call_sequence: bool | None = None,
        v23_switched_call_setup: bool = True,
        v23_backward_channel: bool = True,
        guard_tone: int = 0,
        v22_min_rate: int | None = None,
        v34_rate: int | None = None,
        v34_min_rate: int = 2400,
        g711_codec: str = "pcmu",
        wait_for_carrier: float | None = None,
    ):
        if g711_codec not in ("pcmu", "pcma"):
            raise ValueError("g711_codec must be 'pcmu' or 'pcma'")
        self._g711_codec = g711_codec
        self._rtp_payload_type = 0 if g711_codec == "pcmu" else 8
        self._sock = sock
        self._remote_addr = remote_addr
        # Start at SDP; qualify a consecutive RTP source before learning a
        # symmetric destination. Pin the address/port for this call; permit an
        # SSRC restart from that same endpoint only after fresh packet probation.
        # The probation queue preserves startup samples rather than dropping them.
        self._send_addr = remote_addr
        self._rtp_peer = None
        self._rtp_candidate = []
        self._rtp_source_last = None
        self._rtp_endpoints = None
        self._tx_role = tx_role
        self._rx_role = rx_role
        self._line_mode = line_mode
        # V.23's forward received-line-signal detector must release in
        # 5–15 ms. Use 10-ms RTP packets so packet delivery does not impose a
        # 20-ms minimum observation delay. Other modes retain 20-ms packets.
        self._rtp_frame_samples = (
            V23_RTP_SAMPLES_PER_FRAME if line_mode == "v23" else RTP_SAMPLES_PER_FRAME
        )
        self._rtp_frame_seconds = self._rtp_frame_samples / RTP_CLOCK_RATE
        self._v22 = None
        self._v25_caller = None
        self._v25_answer = False
        self._bell212_char_bits = bell212_char_bits if line_mode == "bell212a" else 10
        self._bell212_dte_baud = bell212_dte_baud if line_mode == "bell212a" else 1200
        if bell212_leased_line and line_mode != "bell212a":
            raise ValueError("Bell 212A leased-line startup requires the Bell 212A line mode")
        self._bell212_leased_line = bool(bell212_leased_line)
        # Both directions of the linear audio, whatever engine we end up loading: the only way
        # to tell after the fact why a real-PSTN call failed (pcm_capture.py).
        self._capture = capture_from_env(f"{tx_role}-{line_mode}", f"peer={remote_addr}")
        self._call_stem = _per_call_capture_paths(self._capture)
        self._last_pcm = b""  # most recent received frame, for concealment
        self._last_rx_payload_samples: int | None = None
        self._v23_detector_transitions: list[dict] = []
        # Dense V.34 constellations cannot tolerate decoding reordered audio.
        # Hold two frames so short network/sender scheduling jitter can settle
        # before an absent packet is treated as lost.
        # None (automode only): the hold follows the engine the chain selected; see _rtp_jitter_samples.
        self._rtp_jitter_fixed: int | None = None if line_mode == "chain" else (2 * RTP_SAMPLES_PER_FRAME if line_mode == "v34" else 0)
        if os.environ.get('EL_MODEM_RTP_JITTER_MS') is not None:
            milliseconds=int(os.environ['EL_MODEM_RTP_JITTER_MS'])
            # Whole 20 ms frames; a deeper hold rides out sender/relay scheduling jitter at the cost of delay.
            if milliseconds % 20 or not 0 <= milliseconds <= 200:raise ValueError('RTP jitter must be a multiple of 20 ms in 0..200')
            self._rtp_jitter_fixed=milliseconds*8
        # Above the engine's ordering floor, the hold follows measured lateness (rtp_hold.py); an explicit
        # EL_MODEM_RTP_JITTER_MS or a fixed line mode pins it instead, for diagnosis.
        from rtp_hold import AdaptiveRtpHold
        self._rtp_hold = AdaptiveRtpHold()
        self._rtp_buffer: dict[int, bytes] = {}
        self._rtp_deadline_drain = os.environ.get('EL_MODEM_RTP_DEADLINE_DRAIN') == '1'
        self._rtp_counts=dict(received_packets=0,decoded_packets=0,late_or_duplicate_packets=0,
            concealed_samples=0,timestamp_gap_samples=0,maximum_buffered_packets=0,
            deadline_drain_enabled=self._rtp_deadline_drain,deadline_released_packets=0,
            rejected_foreign_source=0,rejected_ssrc_restart=0)
        # Default: requalify an SSRC change from the pinned address/port on three consecutive packets of the new
        # stream even when its sequence/timestamp do not continue the old one. Confirmed on a Patton dial-in line
        # (2026-11-21): the stream to us restarts ~2 s into the answer tone on some calls, and the contiguous-only rule
        # dropped all 2134 later packets. EL_MODEM_RTP_SSRC_RESTART=contiguous restores that strict rule.
        restart = os.environ.get('EL_MODEM_RTP_SSRC_RESTART', 'requalify')
        if restart not in ('contiguous', 'requalify'):
            raise ValueError('EL_MODEM_RTP_SSRC_RESTART must be contiguous or requalify')
        self._rtp_ssrc_requalify = restart == 'requalify'
        self._rx_pcm_sum_squares = 0
        self._rx_pcm_samples = 0
        self._rtp_latest: int | None = None
        self._rtp_ssrc: int | None = None
        self._v22_events_seen = 0
        self._last_auto_state = None
        self._want_v42 = v42 or mnp  # try V.42/LAPM (or MNP, V.42 Annex A) once the line is up
        self._want_mnp = mnp
        self._v8_local_protocols = 0
        if line_mode == "v23" and self._want_v42:
            raise ValueError("V.23 currently supports raw asymmetric channels; V.42/MNP is not implemented")
        self._v42_started = False
        self._v42_frame_size = v42_frame_size
        self._v42bis = v42bis
        self._v42_xid_fallback = bool(v42_xid_fallback)
        self._v42_default_parameters = bool(v42_default_parameters)
        self._carrier_loss_seconds = carrier_loss_seconds
        self._was_up = False
        self._carrier_down_at = None
        self._last_rtp_at = None  # monotonic time of the last received RTP packet (None until the first)
        # Debug capture of the V.42 detection phase (see v42_detect.py): send
        # ODP right after CONNECT and log what the peer sends back.
        self._v42_probe = _env_enabled("MODEM_V42_PROBE")
        self._odp_sent_at = None
        self._probe_rx = bytearray()
        self._probe_logged = 0
        self._adp_verdict = None
        self._created = time.monotonic()
        self._training_restarts_seen = 0
        self._training_restart_at = None
        self._progress_marker = None    # the handshake position last seen (see _handshake_marker)
        self._progress_at = None        # monotonic time it last changed
        self._wait_for_carrier = wait_for_carrier
        self._connect_timeout_why = None
        self.debug = _env_enabled("MODEM_DEBUG")
        self._auto = None
        # What this call has measured (dynamic adaptation step 2): one object for the whole call, shared by its engines.
        from call_measurements import CallMeasurements  # noqa: PLC0415
        self.call_measurements = CallMeasurements()
        media_time.CLOCK.new_call()
        if line_mode == "chain":
            # V.8 first, then the best common modulation, else legacy V.22 (autochain.py).
            from autochain import V8Chain  # noqa: PLC0415
            from v8 import (V8_MOD_V22, V8_MOD_V32, V8_MOD_V34,
                            V8_PROTOCOL_LAPM_V42)  # noqa: PLC0415

            chain_options = dict(chain or {})
            # The experimental V.90 digital answerer is explicit per-call
            # configuration. No profile means the existing V.8 advertisement
            # and modem selection are unchanged.
            from v90_dce_factory import install_v90_digital_answerer  # noqa: PLC0415
            install_v90_digital_answerer(
                chain_options, tx_role=tx_role, law=self._g711_codec,
                v42bis=self._v42bis,
                compression_recovery=(self._v42bis
                                      and os.environ.get("V42_CERROR_RECOVERY", "0") == "1"))
            from v90_dce_factory import install_v90_analogue_caller  # noqa: PLC0415
            install_v90_analogue_caller(
                chain_options, tx_role=tx_role, law=self._g711_codec)
            # LAPM is an optional V.8 protocol capability. Do not offer it for
            # MNP-only or raw sessions, nor when the configured automode menu
            # contains no modulation on which this DCE implements V.42.
            v8_allowed = chain_options.get("allow", V8_MOD_V22 | V8_MOD_V32 | V8_MOD_V34)
            if v42 and not mnp and v8_allowed & (V8_MOD_V22 | V8_MOD_V32 | V8_MOD_V34):
                chain_options["protocols"] = int(chain_options.get("protocols", 0)) | V8_PROTOCOL_LAPM_V42
            else:
                chain_options["protocols"] = int(chain_options.get("protocols", 0)) & ~V8_PROTOCOL_LAPM_V42
            self._v8_local_protocols = int(chain_options["protocols"])
            self._v22 = V8Chain(tx_role == "originate", debug=self.debug, measurements=self.call_measurements,
                                **chain_options)
            self._install_v34_evidence()
            self.transmitter = _V22Transmitter(self._v22)
            self.receiver = _V22Receiver(self._v22)
            self._dsp_capture_pending = _env_enabled('EL_MODEM_DSP_CAPTURE')
            self._dsp_capture_attach_state = {
                'pending': self._dsp_capture_pending,
                'target': None,
                'error': None,
            }
            self._dsp_capture_attach_lock = threading.Lock()
            negotiate = False
        elif line_mode == "v32":
            # Our own streaming V.32 caller (v32_stream.py): 4800/7200/9600 bps with trellis coding.
            # Test-only opt-in: V32_RATES="4800" (comma list) pins the rates offered; unset keeps the default.
            if os.environ.get("V32_RATES"):
                v32_rates = tuple(int(r) for r in os.environ["V32_RATES"].split(",") if r.strip())
            if tx_role == "originate":
                from v32_stream import V32Modem  # noqa: PLC0415

                self._v22 = V32Modem(fs=8000, my_rates=v32_rates, debug=self.debug, echo=True)
            else:
                from v32_answer import V32Answerer  # noqa: PLC0415

                self._v22 = V32Answerer(fs=8000, my_rates=v32_rates, debug=self.debug, echo=True)
            self.transmitter = _V22Transmitter(self._v22)
            self.receiver = _V22Receiver(self._v22)
            negotiate = False
        elif line_mode == "v34":
            # Our V.34 caller and answerer: V.8, phase 2-4 start-up and data mode up to 33600 bit/s.
            from v8 import V8_PROTOCOL_LAPM_V42  # noqa: PLC0415

            v8_protocols = V8_PROTOCOL_LAPM_V42 if v42 and not mnp else 0
            self._v8_local_protocols = v8_protocols
            if tx_role == "originate":
                from v34_modem import V34Modem  # noqa: PLC0415

                engine = V34Modem
            else:
                from v34_answer_modem import V34AnswerModem  # noqa: PLC0415

                engine = V34AnswerModem
            self._v22 = engine(fs=8000, data_rate=v34_rate, min_data_rate=v34_min_rate,
                               debug=self.debug, v8_protocols=v8_protocols)
            self._install_v34_evidence()
            from v34_diagnostic import configured as diagnostic_capture
            self._dsp_capture = diagnostic_capture(self._v22)
            self.transmitter = _V22Transmitter(self._v22)
            self.receiver = _V22Receiver(self._v22)
            negotiate = False
        elif line_mode in ("v22bis", "bell212a", "auto"):
            # Our own V.22/V.22bis engine (v22.py): it runs the real
            # handshake itself, so no lab negotiation is used.
            from v22 import V22Modem  # noqa: PLC0415

            self._v22 = V22Modem(
                calling_party=(tx_role == "originate"),
                bit_rate=v22_rate,
                min_rate=v22_min_rate,
                profile="bell212a" if line_mode == "bell212a" else ("v22" if v22_rate < 2400 else "v22bis"),
                guard_tone=guard_tone,
                bell212_char_bits=bell212_char_bits,
                bell212_parity=bell212_parity,
                bell212_dte_baud=self._bell212_dte_baud,
                bell212_leased_line=self._bell212_leased_line,
            )
            if line_mode == "auto" and tx_role == "originate":
                # Listen to the answerer, then respond in kind (V.22, V.21,
                # or Bell 103); see autodetect.py.
                from autodetect import AutoCallerLine  # noqa: PLC0415

                self._auto = AutoCallerLine(
                    self._v22,
                    lambda: Bell103StreamTransmitter(tx_role),
                    lambda: Bell103Receiver(rx_role),
                    v21_tx_factory=lambda: Bell103StreamTransmitter(
                        tx_role, standard="v21", v25_call_sequence=True),
                    v21_rx_factory=lambda: Bell103Receiver(rx_role, standard="v21"),
                )
                self.transmitter = _V22Transmitter(self._auto)
                self.receiver = _V22Receiver(self._auto)
            else:
                self.transmitter = _V22Transmitter(self._v22)
                self.receiver = _V22Receiver(self._v22)
            negotiate = False
        elif line_mode == "v23":
            from v23 import V23Modem  # noqa: PLC0415

            self._v22 = V23Modem(
                calling_party=(tx_role == "originate"), forward_baud=v23_rate,
                backward_channel=v23_backward_channel,
                switched_call_setup=v23_switched_call_setup,
                # On a dialled call the caller takes whichever channel the answerer leaves free.
                listen_for_channel=(v23_switched_call_setup and tx_role == "originate"),
            )
            if v23_switched_call_setup and tx_role == "originate":
                from v25 import V25CallerProcedure  # noqa: PLC0415
                self._v25_caller = V25CallerProcedure()
            elif v23_switched_call_setup:
                self._v25_answer = True
            self.transmitter = _V22Transmitter(self._v22)
            self.receiver = _V22Receiver(self._v22)
            negotiate = False
        else:
            std = "v21" if line_mode == "v21" else "bell103"
            # ITU-T V.21 answerers transmit a continuous 1800 Hz guard tone to
            # disable echo suppressors (matters on international circuits, not
            # domestic digital trunks). Bell 103 has no guard tone.
            guard = (1800.0, 6000.0) if (std == "v21" and tx_role == "answer") else (0.0, 0.0)
            use_v25_call = (
                std == "v21" and tx_role == "originate"
                if v25_call_sequence is None else bool(v25_call_sequence)
            )
            if use_v25_call:
                from v25 import V25CallerProcedure  # noqa: PLC0415
                self._v25_caller = V25CallerProcedure()
            self._v25_answer = std == "v21" and tx_role == "answer"
            self.transmitter = Bell103StreamTransmitter(tx_role, standard=std,
                                                        guard_hz=guard[0], guard_amp=guard[1],
                                                        v25_answer=(std == "v21" and tx_role == "answer"),
                                                        v25_call_sequence=use_v25_call,
                                                        calling_tone=(3 if (calling_tone and not use_v25_call
                                                                            and tx_role == "originate"
                                                                            and std in ("v21", "bell103"))
                                                                      else 0))
            self.receiver = Bell103Receiver(rx_role, standard=std)
        if self._v22 is not None and line_mode != "chain":
            try:
                self._v22.call_measurements = self.call_measurements
            except AttributeError:
                pass
        # Modulation negotiation (see negotiation.py). Without it the
        # session is plain Bell 103 from the first sample, as before.
        self.mode = MODE_BELL103
        self._negotiator: ModeNegotiator | None = None
        self._pending_tx_mode: int | None = None
        self._tx_drain_done = False
        self._guard_frames = 0
        self._rx_switched = not negotiate
        self._tx_switched = not negotiate
        if self._v25_caller is not None:
            # The DTE may send before ANS is complete; buffer it until the
            # interrupted answer tone and its trailing silence have ended.
            self._tx_switched = False
        self._rx_deaf_samples = 0
        self._held = bytearray()
        self._held_lock = threading.Lock()
        if negotiate:
            self._negotiator = ModeNegotiator(supported_modes)
            self.transmitter.feed_bytes(self._negotiator.start(time.monotonic()))
        self._sequence = 0
        self._timestamp = 0
        self._ssrc = int.from_bytes(os.urandom(4), "big")
        self._last_raw_g711_payload: bytes | None = None
        self._pre_raw_g711_transmitter = None
        self._raw_g711_receiver = (
            _DynamicEngineRawG711Receiver(self._v22)
            if line_mode == "chain" else None
        )
        self._stop = threading.Event()
        self._timer_resolution_request = TimerResolutionRequest.from_environment()
        self._power_throttling = PowerThrottlingOptOut()
        from v34_realtime import RealtimeStats
        self.realtime=RealtimeStats()
        from runtime_timing import TimingTrace
        self.timing_trace = TimingTrace() if os.environ.get('EL_MODEM_TIMING_TRACE') == '1' else None
        self._tx_active = None
        self._tx_watchdog = (threading.Thread(target=self._watch_tx, daemon=True)
            if self.timing_trace is not None and os.environ.get('EL_MODEM_TX_WATCHDOG') == '1'
            else None)
        try:
            self._tx_watchdog_threshold = max(.005, min(5.0,
                float(os.environ.get('EL_MODEM_TX_WATCHDOG_THRESHOLD_MS', '100')) / 1000.0))
        except (TypeError, ValueError):
            self._tx_watchdog_threshold = .100
        self._rtp_arrivals={}
        self._rtp_trace_context = {}
        self._rx_context = {}
        self._rx_arrival=None
        from v34_online_control import OnlineControl
        self._online_control = OnlineControl(
            lambda: getattr(self._v22, 'engine', None) or self._v22,
            allow_v34=os.environ.get('V34_CONNECTED_RATE') == '1',
            allow_v32_rate=os.environ.get('V32_CONNECTED_RATE') == '1')
        # Keep a small, bounded trace of unusually slow media-thread lock
        # operations. Aggregate maxima say that a stall happened, but not
        # which engine stage held the lock when it happened.
        self._online_control_slow_ops = deque(maxlen=64)
        self._automatic_rate = None
        if os.environ.get('V34_CONNECTED_RATE') == '1':
            if os.environ.get('V34_AUTO_RATE') == '1':
                from v34_auto_rate import AutomaticRate
                self._automatic_rate = AutomaticRate(self._online_control)
                self._auto_traffic = (0, None, 0)
                self._auto_loaded_until = self._auto_transport_until = 0.
                self._auto_transport = (0, 0)
        elif os.environ.get('V34_AUTO_RATE') == '1':
            raise ValueError('V34_AUTO_RATE requires V34_CONNECTED_RATE=1')
        self._thread = threading.Thread(target=self._send_loop, daemon=True)
        self.xoff_asserted = False
        self._last_rx_timestamp: int | None = None

    @property
    def _rtp_jitter_samples(self) -> int:
        if self._rtp_jitter_fixed is not None:
            return self._rtp_jitter_fixed
        # Automode V.22: no hold. nist-12 and nist-13 connected with 0 ms; nist-9 and nist-10 failed at 40 ms
        # (lab/V22BIS_V8_AUTOMODE_RESEARCH_2026_10_11.md). V.32/V.34 and the
        # V.34 upstream of V.90 need ordered media, so those selected engines
        # keep 40 ms.
        kind = getattr(self._v22, "kind", None)
        if kind not in ("v32", "v34", "v90"):
            return 0
        # Those engines' floor is two frames; above it, the measured lateness of this call decides.
        hold = getattr(self, "_rtp_hold", None)
        return hold.hold if hold is not None and hold.hold > 2 * RTP_SAMPLES_PER_FRAME else 2 * RTP_SAMPLES_PER_FRAME

    @_rtp_jitter_samples.setter
    def _rtp_jitter_samples(self, samples: int) -> None:
        self._rtp_jitter_fixed = samples

    @property
    def rtp_payload_type(self) -> int:
        """Static RTP payload type for this session's selected G.711 law."""
        return self._rtp_payload_type

    def _gc_pause_begin(self) -> None:
        """Opt-in (--gc-pause): no automatic cyclic collection while the call runs. A full collection takes about 50 ms with the
        diagnostic capture's rows alive and starves the RTP sender (lab/V34_PHASE4_TX_GAP_GC.md); collect now, before the audio starts,
        and again when the call ends."""
        if os.environ.get('EL_MODEM_GC_PAUSE') != '1' or getattr(self, '_gc_pause', None) is not None:
            return
        import gc
        started = time.monotonic()
        self._gc_pause = dict(was_enabled=gc.isenabled(), collected_at_start=gc.collect(),
                              start_collect_ms=round((time.monotonic() - started) * 1000, 1), resumed=False)
        gc.disable()
        self._gc_pause_t0 = time.monotonic()

    def _gc_pause_end(self) -> None:
        state = getattr(self, '_gc_pause', None)
        if state is None or state['resumed']:
            return
        import gc
        state['resumed'] = True
        state['paused_seconds'] = round(time.monotonic() - self._gc_pause_t0, 2)
        if state['was_enabled']:
            gc.enable()
        started = time.monotonic()
        state['collected_at_end'] = gc.collect()
        state['end_collect_ms'] = round((time.monotonic() - started) * 1000, 1)

    def start(self) -> None:
        try:
            self._power_throttling.start()
            if self._timer_resolution_request is not None:
                self._timer_resolution_request.start()
            self._gc_pause_begin()
            self._thread.start()
            if self._tx_watchdog is not None:self._tx_watchdog.start()
        except BaseException:
            self._stop.set()
            try:
                if self._thread.is_alive():self._thread.join(timeout=1)
            finally:
                try:
                    self._gc_pause_end()
                finally:
                    release_windows_requests(self._timer_resolution_request, self._power_throttling)
            raise

    def _watch_tx(self) -> None:
        """Optional bounded stack metadata during a live stall; never retain locals."""
        seen = None
        while not self._stop.wait(.025):
            active = self._tx_active
            if active is None or active[0] == seen:continue
            age = time.monotonic()-active[0]
            if age < self._tx_watchdog_threshold:continue
            frames = sys._current_frames()
            stacks = []
            for thread in threading.enumerate():
                if thread.ident == threading.get_ident():continue
                frame = frames.get(thread.ident)
                stack = []
                while frame is not None and len(stack)<16:
                    stack.append(dict(file=os.path.basename(frame.f_code.co_filename),
                                      function=frame.f_code.co_name,line=frame.f_lineno))
                    frame = frame.f_back
                stacks.append(dict(thread_id=thread.ident,native_id=thread.native_id,
                                   name=thread.name,stack=stack))
            # Frame references would otherwise keep other threads' locals alive.
            frame = None
            del frames
            # Ignore a frame that finished while its stack metadata was collected.
            current = self._tx_active
            if current is None or current[0] != active[0]:continue
            seen = active[0]
            self.timing_trace.event('tx_watchdog_data' if active[2] else 'tx_watchdog_startup',
                age,dict(started=active[0],sequence=active[1],data=active[2],stage=active[3],
                         observed=time.monotonic(),tx_thread_id=self._thread.ident,
                         threads=stacks))

    @property
    def negotiation_complete(self) -> bool:
        """True once the modulation is settled (immediately when the session
        was created without negotiation). For the SpanDSP V.22bis engine it
        means training has succeeded."""
        if not self._line_up():
            return False
        v25_caller = getattr(self, "_v25_caller", None)
        if v25_caller is not None and v25_caller.state != "complete":
            return False
        if (getattr(self, "_v25_answer", False)
                and self.transmitter.prologue_remaining):
            return False
        if self._strict_xid_failed():
            return False
        if self._v42_active():
            # CONNECT is held until error control is resolved, so the result
            # can say /LAPM -- as a real modem in auto-reliable mode does.
            return self._v42_started and self._v22.v42_resolved
        return True

    def _line_up(self) -> bool:
        if self._auto is not None:
            return self._auto.connected
        if self._v22 is not None:
            # Settled, not just trained: a tone can fake a training success,
            # and a 2400 link first trains at 1200 (see spandsp_v22.py).
            return self._v22.is_settled()
        return self._rx_switched and self._tx_switched

    def dte_dcd_state(self, online: bool, force_on: bool = False, output_pending: bool = False) -> bool:
        """Return the DCD level exposed to a connected DTE.

        V.23 has an explicit receive-carrier detector (circuit 109 or 122,
        depending on the receiving channel). Keep that detector visible on
        DCD when &C1 is selected instead of holding DCD high for the whole
        SIP call. V.250 §6.2.8 also requires DCD to remain on until previously
        received bytes have been delivered to the DTE, so a falling carrier
        cannot clear an asserted DCD while output is pending.
        """
        engine = getattr(self._v22, "engine", None) or self._v22
        if type(engine).__name__ == "V23Modem":
            carrier = bool(engine.connected)
        else:
            carrier = bool(online)
        if force_on or carrier:
            level = True
        elif getattr(self, "_dte_dcd_asserted", False) and output_pending:
            level = True
        else:
            level = False
        self._dte_dcd_asserted = level
        return level

    def _v42_active(self) -> bool:
        """Whether V.42 applies to this session (a V.22 line, V.42 wanted)."""
        return (
            self._want_v42
            and self._v22 is not None
            # V.90 owns LAPM inside its Phase 4 state machine. Starting the
            # generic V.22/V.32 V.42 manager here would create competing link
            # lifecycles and call start_v42() on the V.90 adapter.
            and not getattr(self._v22, "v42_managed_by_engine", False)
            and getattr(self._v22, "supports_v42", True)
            and not getattr(self._v22, "bell103_fallback", False)
            and (self._auto is None or self._auto.state == "v22")
        )

    def _negotiated_v8_protocols(self) -> int | None:
        """Return V.8's common protocols; None means this call did not finish V.8."""
        engine = self._v22
        chain_protocols = getattr(engine, "negotiated_protocols", None)
        if chain_protocols is not None:
            return int(chain_protocols)
        negotiator = getattr(engine, "_v8", None)
        result = getattr(negotiator, "result", None) if negotiator is not None else None
        if result and result.get("status") == 2:
            return int(result.get("protocols", 0))
        return None

    @property
    def link_lost(self) -> bool:
        """True if the line is gone for good after CONNECT (drop the call):
        the V.42 link failed, the modulation gave up, or carrier has been missing too long."""
        # The peer cleared down, or the retrains are used up: there is no carrier left to wait for.
        return self.carrier_lost or (self._was_up and self._engine_failed())

    @property
    def carrier_lost(self) -> bool:
        """link_lost, except that a modulation which gave up has the time of a missing carrier: the longest that data
        the terminal has not taken yet may hold up the end of the call."""
        if self._v22 is not None and self._v22.v42_lost:
            return True
        if time.monotonic() - (self._last_rtp_at or self._created) > self._carrier_loss_seconds and self.negotiation_complete:
            return True  # the far end's media stopped (a dead leg): a modem that hears nothing has lost carrier.
            # This applies to the Bell 103 / V.21 path too (its engine is None): a V.21 call whose peer
            # hangs up after CONNECT used to hold the dead call forever, because the engine-based
            # checks below never ran. RTP flowing still means alive on every path.
        if self._v22 is None:
            return False
        return (
            self._carrier_down_at is not None
            and time.monotonic() - self._carrier_down_at > self._carrier_loss_seconds
        )

    def _track_carrier(self) -> None:
        if self._v22 is None:
            return
        up = self._auto.connected if self._auto is not None else self._v22.connected
        if up:
            self._was_up = True
            self._carrier_down_at = None
        elif self._was_up and self._carrier_down_at is None:
            self._carrier_down_at = time.monotonic()

    @property
    def connect_suffix(self) -> str:
        if self._v22 is not None and self._v22.v42_mode == "lapm":
            if self._want_mnp:
                return CONNECT_MNP_SUFFIX
            return CONNECT_LAPM_SUFFIX + (CONNECT_V42BIS_SUFFIX if self._v22.v42_compression else "")
        return ""

    @property
    def compressed_frame(self) -> int | None:
        """How many octets a frame of the far end's can hold, when V.42bis makes more of them; None without it."""
        if self._v22 is None or not getattr(self._v22, "v42_compression", None):
            return None
        return getattr(getattr(self._v22, "_v42", None), "rx_n401", None) or 128

    def fallback_menu(self, remote_hangup: bool = False) -> int | None:
        """The V.8 modulation menu a fallback call may offer after this attempt, or None for no fallback (TODO 15).

        Only when V.8 completed, the chain ran V.34 (no PCM role was negotiated), and the V.34 start-up ended before
        data mode for a typed training reason (V34Modem.training_failed). The menu is what the far end's JM offered
        in common with ours, within the user's AT+MS mask, without V.34: measured, never wider than configured, and
        empty (None) when the far end offered nothing else."""
        chain = self._v22
        if chain is None or getattr(chain, "kind", None) != "v34" or self.negotiation_complete:
            return None
        result = getattr(chain, "v8_result", None) or {}
        if result.get("status") != 2 or result.get("pcm_negotiated"):
            return None
        engine = getattr(chain, "engine", None)
        # The session's no-progress watchdog (V22_CONNECT_TIMEOUT_SECONDS) can end a V.34 start-up that stalled
        # silently before the engine's own SETUP_TIMEOUT types it (Codex review 1284). After a completed V.8, a V.34
        # core still in its start-up phases (not V.8, not data, not failed for some other reason) that made no
        # progress is the same evidence. S7 is the DTE's own limit and never counts.
        in_start_up = getattr(engine, "_phase", None) == "p2" and not getattr(engine, "reached_data", False)
        stalled = getattr(self, "_connect_timeout_kind", None) == "no-progress" and in_start_up
        # The far end hanging up while our start-up recovers from a Phase-4 stall it caused (no MP after its TRN)
        # has itself given up on V.34 with us (Neo-Vintage, 2026-12-13).
        abandoned = remote_hangup and in_start_up and bool(getattr(engine, "p4_stall_seen", False))
        if not (getattr(engine, "training_failed", False) or stalled or abandoned):
            return None
        from v8 import V8_MOD_V34  # noqa: PLC0415
        menu = int(result.get("modulations", 0)) & int(getattr(chain, "allow", 0)) & ~V8_MOD_V34
        return menu or None

    def peer_ended_start_up(self) -> bool:
        """The far end ended the call itself during the V.34 start-up (11.7): the line did train."""
        engine = getattr(self._v22, "engine", None) or self._v22            # automode, or V.34 alone
        engine = getattr(engine, "_v34_fallback_engine", None) or engine    # in a V.90 call
        return getattr(engine, "failure_kind", None) == "startup-cleardown"

    def failure_cause(self) -> str:
        """Which rule made ``failed`` true, for the call metrics (2026-11-21: metrics never said)."""
        if self._v22 is not None and getattr(self._v22, "state", "") == "failed":
            return f"engine failed: {getattr(self._v22, 'failed_reason', None) or 'state failed'}"
        if (self._v22 is not None and getattr(self._v22, "kind", None) == "v90"
                and getattr(self._v22, "failed_reason", None)):
            return f"V.90/V.92 failed: {self._v22.failed_reason}"
        if self._strict_xid_failed():
            return "strict V.42: raw fallback after XID refused"
        v25_caller = getattr(self, "_v25_caller", None)
        if v25_caller is not None and v25_caller.state == "failed":
            return "V.25 calling sequence failed"
        if self._v22 is not None and not self.negotiation_complete and self._connect_timed_out():
            return f"connect timeout: {getattr(self, '_connect_timeout_why', None) or 'no negotiation'}"
        return "unknown"

    def _engine_failed(self) -> bool:
        """The modulation engine has given up for good: no engine leaves this state again."""
        return self._v22 is not None and (
            getattr(self._v22, "state", "") == "failed"
            or (getattr(self._v22, "kind", None) == "v90" and bool(getattr(self._v22, "failed_reason", None))))

    @property
    def failed(self) -> bool:
        """True if a SpanDSP-backed session has not trained in time."""
        if self._engine_failed():
            return True
        if self._strict_xid_failed():
            return True
        v25_caller = getattr(self, "_v25_caller", None)
        if v25_caller is not None and v25_caller.state == "failed":
            return True
        return (
            self._v22 is not None
            and not self.negotiation_complete
            and self._connect_timed_out()
        )

    def _connect_timed_out(self) -> bool:
        """The connect watchdog: no handshake progress for V22_CONNECT_TIMEOUT_SECONDS, or S7 (wait for carrier) used
        up since the call started without the carrier coming up. Progress is any change of _handshake_marker."""
        now = time.monotonic()
        try:
            restarts = self._engine_training_restarts()
        except Exception:                                   # the deadline must never fail open on a diagnostic
            restarts = self._training_restarts_seen
        if restarts > self._training_restarts_seen:
            self._training_restarts_seen = restarts
            self._training_restart_at = now
        try:
            marker = self._handshake_marker()
        except Exception:
            marker = None
        previous = getattr(self, "_progress_marker", None)
        if marker is not None and marker != previous:
            self._progress_marker = marker
            if previous is not None:                        # the first look is where it started, not progress
                self._progress_at = now
        moved = max(t for t in (self._created, self._training_restart_at, getattr(self, "_progress_at", None))
                    if t is not None)
        if now - moved > V22_CONNECT_TIMEOUT_SECONDS:
            self._connect_timeout_kind = "no-progress"
            self._connect_timeout_why = (f"no handshake progress for {V22_CONNECT_TIMEOUT_SECONDS:g} s"
                                         + (f" (after {self._training_restarts_seen} training restarts)"
                                            if self._training_restarts_seen else ""))
            return True
        if not getattr(self, "_carrier_seen", False):
            try:
                self._carrier_seen = bool(self._line_up())
            except Exception:
                self._carrier_seen = False
        wait = getattr(self, "_wait_for_carrier", None)
        # S7 is the wait for carrier: once the carrier has come up it no longer applies (Hayes). Retrains and the
        # V.42 negotiation after it are bounded by the no-progress watchdog and the engines' own recovery. Heights
        # and Party Bowl BBS (2026-12-09) had data mode at 16 s and 21 s and were cut off by S7 at 60 s while V.42
        # was starting after the far end's retrains.
        if wait and not self._carrier_seen and now - self._created > wait:
            self._connect_timeout_kind = "s7"
            self._connect_timeout_why = f"no carrier within S7 = {wait:g} s"
            return True
        return False

    def _handshake_marker(self) -> tuple:
        """Where the handshake is: the chain's selected kind and V.8 stage, and the selected engine's state and its
        core's stage. Any change counts as progress for the connect watchdog."""
        parts = [self._training_restarts_seen]
        for obj in (self._v22, getattr(self._v22, "engine", None)):
            if obj is None:
                parts.append(None)
                continue
            core = getattr(obj, "caller", None) or getattr(obj, "answerer", None)
            for value in (getattr(obj, "kind", None), getattr(obj, "state", None), getattr(obj, "_phase", None),
                          getattr(getattr(obj, "_v8", None), "_stage", None), getattr(core, "stage", None)):
                parts.append(value if isinstance(value, str) else None)
        return tuple(parts)

    def _engine_training_restarts(self) -> int:
        """Training restarts reported by the engine. In the default automode the session engine is the V.8 chain,
        which has no count of its own: the count lives on the engine it selected (V.32, V.34, V.90), so read it
        there. Reading only the chain meant no retrain ever restarted the connect deadline in automode (Particles
        BBS, 2026-12-08: data mode at 42.6 s after two V.34 retrains, cut off by the 45 s deadline at 45.0 s)."""
        for engine in (self._v22, getattr(self._v22, "engine", None)):
            value = getattr(engine, "training_restarts", None) if engine is not None else None
            if value is not None:
                return int(value or 0)
        return 0

    def _strict_xid_failed(self) -> bool:
        link = getattr(self._v22, "_v42", None) if self._v22 is not None else None
        # Any raw fallback after XID was sent is unsafe under strict policy,
        # whether the LAPM link ended in `down` or another layer failure path
        # left it idle/released. A peer that never offered V.42 has sent us no
        # XID and retains the ordinary raw fallback.
        return (self._want_v42 and not self._v42_xid_fallback
                and getattr(self._v22, "v42_mode", None) == "failed"
                and getattr(link, "_xid_sent", 0) > 0)

    @property
    def modulation_name(self) -> str:
        """Which modulation carries the call, for ATI6/ATI11."""
        if getattr(self, "_line_mode", None) == "v21":
            return "V.21"
        eng = self._auto.state if self._auto is not None else self._v22
        if isinstance(eng, str):
            return {"v21": "V.21", "v22": "V.22/V.22BIS",
                    "bell103": "BELL 103"}.get(eng, eng.upper())
        if eng is None:
            return {MODE_BELL103: "BELL 103", MODE_BELL212: "BELL 212A"}.get(self.mode, "FSK")
        eng = getattr(eng, "engine", None) or eng                      # V8Chain hands over to a real engine
        name = type(eng).__name__
        if name == "Bell103Engine":
            return "V.21" if getattr(eng, "standard", "bell103") == "v21" else "BELL 103"
        if name.startswith("V34"):
            return "V.34"
        if name.startswith("V32"):
            return "V.32BIS" if eng.bit_rate > 9600 else "V.32"
        if name == "V23Modem":
            return "V.23"
        if name == "V22Modem" and getattr(eng, "bell103_fallback", False):
            return "BELL 103 (212A FALLBACK)"
        if name == "V22Modem":
            profile = getattr(eng, "profile", None)
            return {"v22": "V.22", "v22bis": "V.22BIS", "bell212a": "BELL 212A"}.get(
                profile, "V.22BIS" if eng.bit_rate >= 2400 else "V.22"
            )
        if ("V90" in name.upper() or "V92" in name.upper()) and getattr(eng, "_v34_fallback_engine", None) is not None:
            # V.90 9.2.2.1.9: INFO1a chose V.34 (no V.90 rate, or V.90's startup failed on this line); the call is V.34
            # (Neo-Vintage BBS, 2026-12-20, showed CONNECT 28800/ARQ/V90/LAPM for a V.34 fallback).
            return "V.34"
        if "V90" in name.upper() or "V92" in name.upper():
            # A PCM call: V.92 when it was negotiated (the digital side's report; the analogue caller's selection of
            # V.92 Phase 3), V.90 otherwise. CONNECT's USR token (/V92, /V90) follows from this.
            report = getattr(eng, "v92_report", None)
            if (isinstance(report, dict) and report.get("negotiated")) or getattr(eng, "_v92_selected", False) \
                    or "V92" in name.upper():
                return "V.92"
            return "V.90"
        return name.upper()

    def link_stats(self) -> dict:
        eng = self._v22
        eng = getattr(eng, "engine", None) or eng
        if getattr(self, '_auto', None) is not None and self._auto.state != 'v22':
            eng = None  # Do not report a dormant V.22 engine on another call mode.

        stats: dict = {"error_control": None, "compression": None,
                       "rtp": dict(self._rtp_counts), "rtp_hold": (self._rtp_hold.report() if getattr(self, "_rtp_hold", None) else None),
                       "realtime": self.realtime.report()}
        stats["v8_protocols"] = {
            "local": self._v8_local_protocols,
            "negotiated": self._negotiated_v8_protocols(),
            "lapm_direct_start": bool(getattr(self, "_v42_started_from_v8", False)),
        }
        stats['rx_pcm_samples'] = self._rx_pcm_samples
        stats['rx_pcm_dbfs'] = pcm_dbfs(self._rx_pcm_sum_squares, self._rx_pcm_samples)
        stats["rtp_packetization_ms"] = self._rtp_frame_seconds * 1000
        stats["runtime_clock"] = dict(_RUNTIME_CLOCK_INFO)
        if self._v23_detector_transitions:
            stats["v23_detector_transitions"] = list(self._v23_detector_transitions)
        if self._timer_resolution_request is not None:
            stats['windows_timer_resolution'] = self._timer_resolution_request.report()
        throttling = getattr(self, '_power_throttling', None)
        if throttling is not None and throttling.status != 'unsupported_platform':
            stats['windows_power_throttling'] = throttling.report()
        if self.timing_trace is not None:
            stats['timing_trace'] = self.timing_trace.report()
        if eng is None:
            return stats
        timing_slips = v34_rx_timing_slips(eng)
        if timing_slips is not None:
            stats["v34_rx_timing_slips"] = timing_slips
        stats.update(line_metrics(eng))
        phase2 = getattr(eng, "_phase2", None)
        phase2_adapter = getattr(eng, "_adapter", None)
        if phase2 is not None and phase2_adapter is not None:
            stats["v90_phase2"] = {
                "state": str(getattr(phase2, "state", "unknown")),
                "failed": bool(getattr(eng, "_failed", False)),
                "controller_timing": {
                    name: getattr(phase2, name, None)
                    for name in ("rtd_samples", "b_reversal_at", "l2_started_at",
                                 "_second_l2_echo_complete_at",
                                 "_tone_a_during_second_l2",
                                 "_tone_a_deadline_at")
                },
                "trace_enabled": bool(getattr(phase2_adapter,
                                               "trace_events", False)),
                "events": list(getattr(phase2_adapter, "event_trace", ())),
                "signal_trace": list(getattr(phase2_adapter,
                                             "signal_trace", ())),
                "engine_failures": [
                    str(value) for name, value in getattr(eng, "events", ())
                    if name in ("phase2-failed", "phase3-failed")
                ],
                "engine_failure_diagnostics": list(getattr(
                    eng, "_failure_diagnostics", ())),
                "v34_fallback_startup": [
                    value for name, value in getattr(eng, "events", ())
                    if name == "phase3-v34-fallback-started"
                ],
                "info1d_projection": [
                    value for name, value in getattr(eng, "events", ())
                    if name == "phase2-info1d-projection"
                ],
                "rx_gap_events": [
                    {"event": name, "details": value}
                    for name, value in getattr(eng, "events", ())
                    if name in ("phase3-rx-gap", "retrain-rx-gap")
                ],
                "v92": getattr(eng, "v92_report", None),
                "phase2_history": [dict(h) for h in getattr(eng, "phase2_history", ())],
                "phase2_start_at": getattr(eng, "_phase2_start_at", None),
                "media_clock": {
                    "selection_sample": getattr(eng, "_media_at", None),
                    "origin_monotonic": getattr(
                        getattr(eng, "_clock", None), "origin", None),
                    "rx_mapping_intercept": getattr(
                        getattr(eng, "_clock", None), "intercept", None),
                    "rx_mapping_slope": getattr(
                        getattr(eng, "_clock", None), "slope", None),
                    "last_fit": getattr(
                        getattr(eng, "_clock", None), "last_fit", None),
                    "phase1_silence_samples": getattr(
                        eng, "_phase1_silence_samples", 0),
                },
                "retrain_count": int(getattr(eng, "retrain_count", 0)),
                "retrain_events": [
                    {"event": name, "details": value}
                    for name, value in getattr(eng, "events", ())
                    if str(name).startswith("retrain")
                ],
            }
            phase3 = getattr(eng, "_phase3", None)
            phase3_digital = getattr(phase3, "_p3", None)
            v34_fallback_engine = getattr(eng, "_v34_fallback_engine", None)
            v34_fallback_caller = getattr(v34_fallback_engine, "caller", None)
            v34_fallback_receiver = getattr(v34_fallback_caller, "_p4rcv", None)
            v34_fallback_eq = getattr(v34_fallback_receiver, "eq", None)
            v34_gap_feedback_guard = getattr(
                v34_fallback_eq, "_transport_guard", None)
            v34_gap_feedback_report = (
                None if v34_gap_feedback_guard is None
                else v34_gap_feedback_guard.report())
            v34_fallback_b1 = getattr(
                v34_fallback_caller, "rx_qualification", None)
            if not isinstance(v34_fallback_b1, dict):
                v34_fallback_b1 = None
            stats["v90_phase3"] = {
                "started": phase3 is not None,
                "state": (None if phase3 is None
                          else str(getattr(phase3, "state", "unknown"))),
                "transmit_ready": (None if phase3 is None else bool(
                    getattr(phase3, "transmit_ready", False))),
                "fractional_rx_timing": (
                    None if phase3_digital is None or not hasattr(
                        phase3_digital, "fractional_rx_timing_diagnostics")
                    else phase3_digital.fractional_rx_timing_diagnostics()),
                "fractional_rx_reacquisition": getattr(
                    phase3_digital, "fractional_rx_reacquisition", None),
                "dsp_stage_timing": (
                    None if phase3_digital is None or not callable(getattr(
                        phase3_digital, "stage_timing_report", None))
                    else phase3_digital.stage_timing_report()),
                "engine_lock_timing": (
                    eng.v92_lock_timing_report()
                    if callable(getattr(eng, "v92_lock_timing_report", None))
                    else None),
                "phase3_events": ([] if phase3 is None else [
                    {"event": name, "details": value}
                    for name, value in getattr(phase3, "events", ())]),
                "engine_failures": [
                    {"event": name, "details": value}
                    for name, value in getattr(eng, "events", ())
                    if name in ("phase2-failed", "phase3-failed")],
                "phase4_state": (None if phase3 is None
                                 or getattr(phase3, "phase4", None) is None
                                 else str(phase3.phase4.state)),
                "phase4_events": ([] if phase3 is None
                                   or getattr(phase3, "phase4", None) is None
                                   else list(phase3.phase4.events)),
                "v34_fallback": (None if v34_fallback_engine is None else {
                    "state": getattr(v34_fallback_engine, "state", None),
                    "connected": bool(getattr(
                        v34_fallback_engine, "connected", False)),
                    "tx_rate": int(getattr(v34_fallback_engine, "bit_rate", 0)),
                    "rx_rate": int(getattr(v34_fallback_engine, "rx_bit_rate", 0)),
                    "caller_stage": getattr(
                        getattr(v34_fallback_engine, "caller", None),
                        "stage", None),
                    "caller_data_rx_stage_profile": (None if v34_fallback_caller is None
                        else getattr(v34_fallback_caller,
                                     "_data_rx_stage_profile", None)),
                    "caller_phase4_state": getattr(
                        getattr(v34_fallback_engine, "caller", None),
                        "_p4_state", None),
                    "caller_b1_qualification": (None if v34_fallback_b1 is None
                        else {key: value for key, value in v34_fallback_b1.items()
                              if key not in ("error_bit_indices",
                                             "first_decoded_point_deltas",
                                             "first_divergence")}),
                    "caller_b1_error_bit_indices": (None if v34_fallback_b1 is None
                        else list(v34_fallback_b1.get(
                            "error_bit_indices", ())[:32])),
                    "caller_b1_first_divergence": (None if not isinstance(
                        None if v34_fallback_b1 is None else
                        v34_fallback_b1.get("first_divergence"), dict) else {
                        key: value for key, value in
                        v34_fallback_b1["first_divergence"].items()
                        if key in ("symbol", "interval")}),
                    "caller_phase4_rx": (None if v34_fallback_receiver is None else {
                        "symbols_seen": len(getattr(
                            v34_fallback_engine.caller._p4rcv, "idx", ())),
                        "trn_end": getattr(
                            v34_fallback_engine.caller._p4rcv, "trn_end", None),
                        "end_estimate": getattr(
                            v34_fallback_engine.caller._p4rcv, "_end_est", None),
                        "frames": list(getattr(
                            v34_fallback_engine.caller._p4rcv,
                            "frames", ())[-8:]),
                        "b1_symbol": getattr(
                            v34_fallback_engine.caller._p4rcv,
                            "b1_symbol", None),
                        "timing_slips": int(getattr(getattr(
                            v34_fallback_engine.caller._p4rcv, "eq", None),
                            "slips", 0)),
                        "gap_feedback": v34_gap_feedback_report,
                    }),
                    "mp_state": {
                        "mp_call": getattr(
                            getattr(v34_fallback_engine, "caller", None),
                            "mp_call", None),
                        "mp_answer": getattr(
                            getattr(v34_fallback_engine, "caller", None),
                            "mp_ans", None),
                        "ack": getattr(
                            getattr(v34_fallback_engine, "caller", None),
                            "_mp_ack", None),
                        "ack_frame_sent": getattr(
                            getattr(v34_fallback_engine, "caller", None),
                            "_mp_ack_sent", None),
                        "e_sent": getattr(
                            getattr(v34_fallback_engine, "caller", None),
                            "e_sent", None),
                    },
                    "events": list(getattr(v34_fallback_engine, "events", ())),
                }),
                "phase4_error": (None if phase3 is None else
                                 getattr(phase3, "phase4_error", None)),
                "upstream_delay_steps": delay_steps(phase3),
                "phase4_rx_diagnostics": (None if phase3 is None else {
                    "cpt_acquired": bool(getattr(
                        phase3, "_phase4_cpt_acquired", False)),
                    "symbol_origin": getattr(
                        phase3, "_phase4_symbol_origin", None),
                    "decoder_bits_seen": int(getattr(
                        getattr(phase3, "phase4_receiver", None),
                        "bits_seen", 0)),
                    "candidate_count": len(getattr(
                        phase3, "_phase4_cpt_candidates", ())),
                    "phase4_start_symbol": getattr(
                        phase3, "_phase4_start_symbol_index", None),
                    "phase4_arm_symbol": getattr(
                        phase3, "_phase4_arm_symbol_index", None),
                    "scheduled_rearm": bool(getattr(
                        phase3, "_phase4_scheduled_rearm", False)),
                    "active_run": getattr(
                        phase3, "_phase4_cpt_active_run", None),
                    "quiet_count": int(getattr(
                        phase3, "_phase4_cpt_quiet_count", 0)),
                    "upstream_stage_timing": (
                        None if getattr(getattr(phase3, "upstream", None), "receiver", None) is None
                        else phase3.upstream.receiver.timing_report()),
                    "upstream_startup_trace": (
                        None if getattr(phase3, "upstream", None) is None
                        else phase3.upstream.startup_trace_report()),
                    "phase4_stage_timing": (
                        phase3.stage_timing_report()
                        if hasattr(phase3, "stage_timing_report") else None),
                    "cpt_candidate_trace": (
                        phase3.cpt_candidate_trace_report()
                        if hasattr(phase3, "cpt_candidate_trace_report") else None),
                    "observations": list(getattr(
                        phase3, "_phase4_observation_trace", ())),
                    "decision_trace": list(getattr(
                        phase3, "_phase4_decision_trace", ())),
                }),
                "lapm_stats": (None if phase3 is None
                               or getattr(getattr(phase3, "lapm", None), "_v42", None) is None
                               else {"state": str(getattr(phase3.lapm._v42, "state", None)),
                                     **{key: value for key, value in dict(
                                         getattr(phase3.lapm._v42, "stats", {})).items()
                                        if isinstance(value, (int, float)) and value}}),
                "lapm_diagnostics": (None if phase3 is None
                                     or getattr(phase3, "lapm", None) is None
                                     else phase3.lapm.diagnostics()),
                "pcm_upstream_rx": (None if getattr(
                    getattr(getattr(phase3, "_p4", None), "data_rx", None),
                    "rx", None) is None else {
                        key: getattr(phase3._p4.data_rx.rx, key, None)
                        for key in ("state", "frames", "lost_frames",
                                    "consecutive_lost_frames",
                                    "max_consecutive_lost_frames", "b1_errors",
                                    "trellis_violations", "failure",
                                    "loss_trace")}),
                "upstream_data_state": (None if phase3 is None
                                        or getattr(phase3, "upstream_data", None) is None
                                        else str(phase3.upstream_data.state)),
                "upstream_data_events": ([] if phase3 is None
                                          or getattr(phase3, "upstream_data", None) is None
                                          else list(phase3.upstream_data.events)),
                "upstream_data_diagnostics": (None if phase3 is None
                    or getattr(phase3, "upstream_data", None) is None else {
                        "failure_reason": phase3.upstream_data.failure_reason,
                        "state": phase3.upstream_data.state,
                        "b1_start_symbol": phase3.upstream_data.b1_start_symbol,
                        "next_symbol": phase3.upstream_data.next_symbol,
                        "b1_symbols_collected": len(phase3.upstream_data._b1),
                        "equalized_trace": list(phase3._upstream_b1_trace),
                        "expected_mapper": [
                            [float(point.real), float(point.imag)]
                            for point in phase3.upstream_data.receiver.expected_mapper
                        ],
                        "receiver": dict(
                            phase3.upstream_data.receiver.diagnostics),
                    }),
                "session_events": [
                    {"event": name, "details": value}
                    for name, value in getattr(eng, "events", ())
                    if name in ("phase3-session-created",
                                "phase3-handoff", "phase3-unavailable",
                                "phase3-preroll-replayed",
                                "phase3-preroll-unavailable")
                ],
                "upstream_phase3": (None if phase3 is None else {
                    "state": getattr(getattr(phase3, "upstream", None), "state", None),
                    "failure_reason": getattr(
                        getattr(phase3, "upstream", None), "failure_reason", None),
                    "samples_seen": getattr(
                        getattr(phase3, "upstream", None), "samples_seen", None),
                    "training_mse": getattr(
                        getattr(phase3, "upstream", None), "training_mse", None),
                    "detected_trn_role": getattr(
                        getattr(phase3, "upstream", None), "detected_trn_role", None),
                    "descriptor_count": len(getattr(
                        getattr(phase3, "upstream", None), "descriptors", ())),
                }),
            }
        analogue_caller_controller = getattr(eng, "_controller", None)
        analogue_caller_adapter = getattr(eng, "_adapter", None)
        if (type(eng).__name__ == "V90AnalogueCallerPhase2Engine"
                and analogue_caller_controller is not None):
            phase3_controller = getattr(eng, "_phase3_controller", None)
            phase4_controller = getattr(eng, "_phase4_controller", None)
            v34_fallback = getattr(eng, "v34_fallback_diagnostics", None)
            stats["v90_analogue_caller"] = {
                "state": str(getattr(analogue_caller_controller, "state", "unknown")),
                "failed": bool(getattr(eng, "_failed", False)),
                "failure_reason": getattr(eng, "failed_reason", None),
                "rx_samples": int(getattr(eng, "_rx_at", 0)),
                "tx_samples": int(getattr(eng, "_tx_media", 0)),
                "media_origin_monotonic": getattr(
                    getattr(eng, "_clock", None), "origin", None),
                "renderer_cursor": int(getattr(
                    getattr(eng, "_renderer", None), "cursor", 0)),
                "tx_completions": dict(getattr(
                    getattr(eng, "_renderer", None), "_completion", {})),
                "phase2_timing": {
                    name: getattr(analogue_caller_controller, name, None)
                    for name in ("rtde_samples", "l2_samples",
                                 "_info0a_complete_at", "_tone_a_reversal_at",
                                 "_deadline_at", "_deadline_kind",
                                 "late_l2_echo_policy", "late_l2_echo_max_samples",
                                 "late_l2_echo_samples",
                                 "l2_echo_advanced_without_echo",
                                 "accept_early_peer_recovery",
                                 "early_peer_recovery_accepted",
                                 "_l2_echo_deadline_at")
                },
                "phase2_rtp_gap_policy": getattr(
                    eng, "_phase2_gap_policy", "fail"),
                "phase2_rtp_gap_max_samples": getattr(
                    eng, "_phase2_gap_max_samples", 0),
                "media_clock": {
                    "selection_sample": getattr(eng, "_media_at", None),
                    "origin_monotonic": getattr(
                        getattr(eng, "_clock", None), "origin", None),
                    "rx_mapping_intercept": getattr(
                        getattr(eng, "_clock", None), "intercept", None),
                    "rx_mapping_slope": getattr(
                        getattr(eng, "_clock", None), "slope", None),
                    "low_delay_percentile": getattr(
                        getattr(eng, "_clock", None),
                        "low_delay_percentile", None),
                    "max_rate_error_ppm": getattr(
                        getattr(eng, "_clock", None),
                        "max_rate_error", 0.002) * 1_000_000.0,
                    "last_fit": getattr(
                        getattr(eng, "_clock", None), "last_fit", None),
                    "phase1_silence_samples": getattr(
                        eng, "_phase1_silence_samples", 0),
                    "phase2_start_sample": getattr(eng, "_phase2_start_at", None),
                },
                "phase2_events": list(getattr(analogue_caller_adapter,
                                               "event_trace", ())),
                "phase2_signal_trace": list(getattr(analogue_caller_adapter,
                                                      "signal_trace", ())),
                "engine_events": list(getattr(eng, "events", ())),
                # The V.90-to-V.34 path is owned by a V34AnswerModem, not the
                # ordinary analogue caller Phase-3 controller. Use the public
                # state property so fallback captures report the active V.34
                # answerer stage instead of a misleading null.
                "phase3_state": getattr(eng, "phase3_state", None),
                "phase4_state": (None if phase4_controller is None else
                                 str(getattr(phase4_controller, "state", "unknown"))),
                "phase4_events": ([] if phase4_controller is None else
                                  list(getattr(phase4_controller, "events", ()))),
                "v92_pcm_upstream": {
                    "requested": bool(getattr(eng, "_v92_requested", False)),
                    "selected": bool(getattr(eng, "_v92_selected", False)),
                    "stage": (None if getattr(eng, "_v92_session", None) is None
                              else getattr(eng._v92_session, "stage", None)),
                    "phase4_diagnostics": (None if getattr(eng, "_v92_session", None) is None
                                            else eng._v92_session.phase4_diagnostics()),
                    "events": ([] if getattr(eng, "_v92_session", None) is None
                               else list(getattr(eng._v92_session, "events", ()))),
                    "lapm": (None if getattr(eng, "_v92_session", None) is None
                             or getattr(eng._v92_session, "lapm", None) is None
                             else eng._v92_session.lapm.diagnostics()),
                    "pending_bits": (None if getattr(eng, "_v92_session", None) is None
                                     or getattr(eng._v92_session, "lapm", None) is None
                                     else int(eng._v92_session.lapm.pending_bits())),
                    "phase2_peer_capabilities": [
                        {"event": name, "details": value}
                        for name, value in getattr(eng, "events", ())
                        if name in ("v92-caller-capability-check",
                                    "v92-caller-selected",
                                    "v92-caller-fallback-v90")],
                },
                "lapm_diagnostics": (None if phase4_controller is None
                                     or getattr(phase4_controller, "lapm", None) is None
                                     else phase4_controller.lapm.diagnostics()),
                "v34_fallback": v34_fallback,
            }
        if getattr(self, 'call_end', None) is not None:stats['call_end']=dict(self.call_end)
        v92_session=getattr(eng,'_v92_session',None)
        if v92_session is not None and hasattr(v92_session,'link_report'):
            stats['v92_link']=v92_session.link_report()
        if getattr(self, '_gc_pause', None) is not None:stats['gc_pause']=dict(self._gc_pause)
        recorder=getattr(self,'_capture',None)
        recording=recorder.report() if recorder is not None else getattr(self,'_capture_stats',None)
        if recording is not None:stats['pcm_capture']=recording
        dsp=getattr(eng,'receive_dsp',None)
        if dsp is not None:stats['receive_dsp']=dsp.report()
        distance_backend=getattr(eng,'distance_backend',None)
        if distance_backend is not None:stats['v32_distance_backend']=distance_backend
        echo_stats=getattr(eng,'echo_stats',None)
        if echo_stats is not None:stats['v32_echo']=echo_stats
        if getattr(eng,'is_v32',False):
            stats['v32_retrain']=eng.retrain_stats
            stats['v32_line']=dict(tx_rate=eng.tx.data_rate,rx_rate=eng.bit_rate,
                state=eng.state,profile_rates=list(eng._configured_rates))
        trn_clock=getattr(eng,'_trn_clock',None)
        if trn_clock is not None:stats['v32_trn_clock']=trn_clock.report()
        capture=getattr(self,'_dsp_capture',None)
        if capture is not None:
            stats['dsp_capture']=capture.report()
            stats['engine_state']=getattr(eng,'state',None)
            stats['engine_failed_reason']=getattr(eng,'failed_reason',None)
            stats['engine_events']=getattr(eng,'events',[])
        attach_state=getattr(self, '_dsp_capture_attach_state', None)
        if attach_state is not None:
            stats['dsp_capture_attachment']=dict(attach_state)
        budget=getattr(eng,'_retrain_budget',None)
        if budget is not None:stats['v34_retrain_budget']=budget.report()
        ladder=getattr(eng,'_ladder',None) or (getattr(eng,'__dict__',{}) or {}).get('_call_ladder')
        if ladder is not None:stats['ladder']=ladder.report()
        measured=getattr(self,'call_measurements',None)
        if measured is not None:stats['call_measurements']=measured.report()
        if getattr(eng, 'is_v34', False):
            stats['v34_retrain'] = eng.retrain_stats
        mode = getattr(eng, "v42_mode", "off")
        stats["v42_mode"] = mode
        # error_control is the negotiated call result (the protocol reported
        # by CONNECT), not merely whether the link object is currently in its
        # connected state. Preserve it after a post-connect C-ERROR or release;
        # v42_session.final_mode reports the final live state separately.
        established_history = getattr(eng, "_v42_ever_established", None)
        if established_history is None:
            established_history = getattr(eng, "v42_ever_established", mode == "lapm")
        v42_ever_established = bool(established_history)
        stats["error_control"] = (
            ("MNP" if self._want_mnp else "V.42 LAPM")
            if mode == "lapm" or v42_ever_established else "NONE"
        )
        stats["compression"] = "V.42BIS" if getattr(eng, "v42_compression", None) else "NONE"
        if type(eng).__name__ == "V23Modem":
            stats["v23_channels"] = dict(
                forward_baud=eng.forward_baud, tx_baud=eng.tx_baud,
                rx_baud=eng.rx_baud,
                backward_channel=("enabled" if eng.backward_channel_enabled else "disabled"),
            )
        link = getattr(eng, "_v42", None)
        if link is not None:
            stats["v42_session"] = {
                "requested": "MNP" if self._want_mnp else ("V.42 LAPM" if self._want_v42 else None),
                "ever_established": v42_ever_established,
                "final_mode": mode,
                "final_state": getattr(link, "state", None),
            }
        recovery_stats = getattr(eng, "_v42_recovery_stats", None)
        if recovery_stats is None:
            recovery_stats = getattr(eng, "v42_recovery_stats", None)
        if recovery_stats is not None:
            stats["v42_recovery"] = dict(recovery_stats)
        # Keep a compact snapshot of the ODP/ADP detector.  The detailed
        # V42_DEBUG trace is too expensive on a real-time call; these bounded
        # counters and the last marker characters are enough to tell whether
        # detection was never armed, rejected the received ADP, or timed out.
        if link is not None and hasattr(eng, "_v42_bits"):
            detector = getattr(eng, "_v42_adp_detector", None)
            stats["v42_detection"] = {
                "calling": getattr(eng, "_v42_calling", None),
                "link_calling": getattr(link, "calling", None),
                "mode": mode,
                "bits_emitted": getattr(eng, "_v42_bits", None),
                "deadline_bits": getattr(eng, "_v42_detect_deadline", None),
                "adp_armed": getattr(eng, "_v42_adp_armed", None),
                "adp_detector_result": getattr(detector, "result", None),
                "adp_marker_tail_hex": bytes(getattr(detector, "_buf", b""))[-16:].hex(),
                "adp_gap_tail_bits": list(getattr(detector, "_gaps", ()))[-15:],
                "link_phase": getattr(link, "_phase", None),
                "link_bits_sent": getattr(link, "bits_sent", None),
                "link_detect_bits": getattr(link, "_detect_bit_count", None),
                "link_marker_tail_hex": bytes(getattr(link, "_chars", ()))[-16:].hex(),
                "link_gap_tail_bits": list(getattr(link, "_char_gaps", ()))[-15:],
                "answerer_adp_count": getattr(link, "_adp_count", None),
                "answerer_adp_started": getattr(link, "_answer_adp", None),
                "adp_seen": getattr(link, "adp_seen", None),
            }
        if link is not None:
            stats["v42_state"] = getattr(link, "state", None)
            stats["v42_parameters"] = {
                "n401_tx": getattr(link, "tx_n401", None),
                "n401_rx": getattr(link, "rx_n401", None),
                "k_tx": getattr(link, "tx_k", None),
                "k_rx": getattr(link, "rx_k", None),
            }
            events = getattr(link, "events", None)
            if events:
                stats["v42_events"] = list(events[-32:])
        trace = getattr(eng, "v42_adp_trace", None)
        if trace is not None:
            trace = trace()
            if trace is not None:
                stats["v42_adp_detector_trace"] = trace
        blocks = getattr(link, "stats", None)
        if blocks:
            stats["blocks"] = dict(blocks)
        lapm_trace = getattr(link, "bad_frame_trace_report", None)
        if callable(lapm_trace):
            report = lapm_trace()
            if report is not None:
                stats["v42_lapm_bad_frame_trace"] = report
        event_trace = getattr(link, "lapm_event_trace_report", None)
        if callable(event_trace):
            report = event_trace()
            if report is not None:
                stats["v42_lapm_event_trace"] = report
        for part in ("caller", "answerer"):
            core=getattr(eng,part,None)
            baud = getattr(core, "call_baud", None)
            if baud:
                stats["symbol_rate"] = baud
            if core is not None:
                from dataclasses import asdict
                negotiated=getattr(core,'negotiated',None)
                if negotiated is not None:stats['negotiated']=asdict(negotiated)
                connected_rate=getattr(core,'_connected_rate',None)
                if connected_rate is not None:
                    exchange=getattr(connected_rate,'exchange',None)
                    active_origin=(None if exchange is None else
                                   ('local' if exchange.initiating else 'peer'))
                    stats.setdefault('v34_connected_rate', {})[part]=dict(
                        phase=connected_rate.phase,
                        active_origin=active_origin,
                        completed=[{key:event[key] for key in
                                    ('tx_rate','rx_rate','origin','completed_monotonic','b1_symbol')
                                    if key in event}
                                   for event in connected_rate.completed])
                stats['rx_qualification']=getattr(core,'rx_qualification',None)
                eq=getattr(getattr(core,'_p4rcv',None),'eq',None)
                if eq is not None:stats['equalizer_backend']=getattr(eq,'arithmetic_backend','legacy')
                guard=getattr(eq,'_input_guard',None)
                if guard is not None:stats['v34_input_power_guard']=guard.report()
                transport=getattr(eq,'_transport_guard',None)
                if transport is not None:stats['v34_gap_feedback']=transport.report()
                phase3=getattr(core,'_p3',None)
                R=getattr(core,'_p4R',None) or (phase3.get('R') if isinstance(phase3,dict) else phase3)
                stats['streaming_storage']=dict(pcm_samples=len(core._rx),pcm_origin=getattr(core,'_rx_origin',0),
                    baseband_samples=len(getattr(R,'_bb_storage',[])))
                state=getattr(core,'_rx_state',None)
                if state is not None:
                    quality = state.get('quality')
                    if quality is not None:stats['v34_data_quality'] = quality.report()
                    data_trace=getattr(core,'_data_state_trace',None)
                    if data_trace is not None:stats['v34_data_state_trace']=data_trace.report()
                    vit=state['vit']
                    stats['receive_backend']=vit.backend
                    stats['v34_survivor_state_streaming']=dict(enabled=vit.emit_states,
                        queued_points=len(vit.decided),queued_states=len(vit.decided_states),
                        retained_snapshots=len(vit.snapshots))
        if getattr(self, '_online_control', None) is not None:
            stats['online_control'] = self._online_control.report()
        slow_ops = getattr(self, '_online_control_slow_ops', None)
        if slow_ops:
            stats['online_control_lock_slow_operations'] = list(slow_ops)
        if getattr(self, '_automatic_rate', None) is not None:
            stats['automatic_rate'] = self._automatic_rate.report()
            received,link,acknowledged=self._auto_traffic
            stats['automatic_rate_activity']=dict(
                received_chars=received,wire_acked=acknowledged,
                source='delivered inbound bytes or valid advancing outbound LAPM acknowledgements',
                activity_hold_seconds=.5)
        stats['fallback_events'] = recorded_fallbacks(
            eng, stats.get('online_control'))
        if stats['fallback_events'] is not None:
            stats['fallback_scope'] = 'retained post-connect transitions; startup rate selection is not classified'
        stats['rtp']=dict(self._rtp_counts)
        return stats

    def request_online_control(self, parameter):
        owner = getattr(self, '_online_control', None)
        return owner is not None and owner.request(parameter)

    def request_v42_release(self) -> bool:
        """Start an orderly LAPM release when this session has an active V.42 link."""
        owner = getattr(self, '_online_control', None)
        if owner is None:
            return False
        engine = owner.engine()
        release = getattr(engine, 'v42_release', None)
        return bool(release is not None and release())

    def request_v42_parameters(self, *, tx_n401: int, rx_n401: int,
                                tx_k: int, rx_k: int) -> bool:
        """Issue the control-function L-SETPARM request on an active LAPM link."""
        owner = getattr(self, '_online_control', None)
        engine = owner.engine() if owner is not None else None
        request = getattr(engine, 'v42_renegotiate_parameters', None)
        return bool(request is not None and request(
            tx_n401=tx_n401, rx_n401=rx_n401, tx_k=tx_k, rx_k=rx_k
        ))

    def request_v42_break(self, *, length_ms: int | None = None,
                          destructive: bool = False, expedited: bool = False) -> bool:
        """Request a DTE BREAK transfer through the active LAPM control function."""
        owner = getattr(self, '_online_control', None)
        engine = owner.engine() if owner is not None else None
        request = getattr(engine, 'v42_request_break', None)
        return bool(request is not None and request(length_ms=length_ms,
                                                    destructive=destructive,
                                                    expedited=expedited))

    def read_v42_break_events(self) -> list[dict]:
        """Read deferred L-SIGNAL events for the DCE/terminal bridge."""
        owner = getattr(self, '_online_control', None)
        engine = owner.engine() if owner is not None else None
        read = getattr(engine, 'v42_read_break_events', None)
        return read() if read is not None else []

    def acknowledge_v42_break(self) -> bool:
        """Confirm one remote L-SIGNAL after its DTE action has been applied."""
        owner = getattr(self, '_online_control', None)
        engine = owner.engine() if owner is not None else None
        acknowledge = getattr(engine, 'v42_acknowledge_break', None)
        return bool(acknowledge is not None and acknowledge())

    def v42_break_available(self) -> bool:
        owner = getattr(self, '_online_control', None)
        engine = owner.engine() if owner is not None else None
        return getattr(engine, 'v42_mode', None) == 'lapm'

    def send_bell212_break(self) -> bool:
        """Transmit a raw Bell 212A Mode-B BREAK on the active modem."""
        engine = getattr(self, '_v22', None)
        send = getattr(engine, 'bell212_feed_break', None)
        return bool(send is not None and send())

    def read_bell212_break_events(self) -> list[dict]:
        """Drain raw Bell 212A Mode-B BREAK detections from the modem engine."""
        engine = getattr(self, '_v22', None)
        read = getattr(engine, 'bell212_read_break_events', None)
        return read() if read is not None else []

    def v42_release_complete(self) -> bool:
        """Whether LAPM has completed its local release and returned to raw mode."""
        owner = getattr(self, '_online_control', None)
        if owner is None:
            return True
        engine = owner.engine()
        return getattr(engine, 'v42_mode', 'off') != 'lapm'

    def v42_release_timeout(self) -> float:
        """Bound the wait through T401/N400 retries, with a small scheduling margin."""
        owner = getattr(self, '_online_control', None)
        engine = owner.engine() if owner is not None else None
        link = getattr(engine, '_v42', None)
        rate = max(1, int(getattr(link, 'rate', self.line_speed)))
        t401_bits = max(0, int(getattr(link, '_t401_bits', 0)))
        retries = max(0, int(getattr(link, 'N400', 10)))
        if not t401_bits:
            return 2.0
        # This deadline is a final DCE safety bound, not a shorter policy than
        # LAPM's retry procedure. At low negotiated rates, maximum N401 makes
        # the required (N400 + 1) T401 interval exceed 20 seconds.
        return (t401_bits / rate) * (retries + 1) + 0.5

    V42_N401_MIN, V42_N401_MAX = 32, 128
    V42_RTT_UNMEASURED_S = 0.3

    def _dynamic_v42_frame_size(self) -> int:
        """N401 to offer: LAPM keeps at most k frames unacknowledged, so k x N401 must cover what the line carries
        in one round trip, or the window, not the line, sets the throughput (live 2026-11-25: N401 32 held a 33600
        link at 6.9 kbit/s over a 366 ms round trip; between two modems on one computer, 2026-12-30: N401 34 held one
        at 16 kbit/s over 76 ms). The round trip is that of an acknowledgement (``acknowledged_after``); never below
        the 32 bytes that keep a frame short on a lossy path, never above V.42's 128 default."""
        from v42_lapm import DEFAULT_K, acknowledged_after  # noqa: PLC0415
        try:
            rate = int(max(getattr(self._v22, "bit_rate", 0) or self.line_speed,
                           getattr(self._v22, "v42_top_rate", None) or 0))
        except Exception:  # noqa: BLE001 - sizing must never stop the link
            rate = 0
        measured = getattr(self, "call_measurements", None)
        rtt = measured.rtt_upper() if measured is not None else None
        rtt = rtt if rtt else self.V42_RTT_UNMEASURED_S
        need = math.ceil(rate * acknowledged_after(rtt) / 8 / DEFAULT_K) if rate > 0 else self.V42_N401_MIN
        size = max(self.V42_N401_MIN, min(self.V42_N401_MAX, need))
        if self.debug:
            print(f"[v42] N401 {size}: {rate} bit/s x {rtt * 1000:.0f} ms round trip over a window of {DEFAULT_K}",
                  file=sys.stderr, flush=True)
        return size

    def poll_online_control(self):
        owner = getattr(self, '_online_control', None)
        return owner.poll() if owner is not None else None

    def poll_automatic_rate(self, *, active, mode, received_chars):
        policy = getattr(self, '_automatic_rate', None)
        if policy is None:return None
        now=time.monotonic()
        link=getattr(self._online_control.engine(),'_v42',None)
        acknowledged=getattr(link,'stats',{}).get('wire_acked',0)
        previous_rx,previous_link,previous_ack=self._auto_traffic
        outbound_progress=(acknowledged>previous_ack if link is previous_link else acknowledged>0)
        self._auto_traffic=(received_chars,link,acknowledged)
        if received_chars>previous_rx or outbound_progress:
            self._auto_loaded_until=now+.5
        counts=self._rtp_counts
        continuity=(counts.get('concealed_samples',0),counts.get('late_or_duplicate_packets',0))
        if continuity!=self._auto_transport:
            self._auto_transport=continuity
            self._auto_transport_until=now+2.
        return policy.tick(active=active,mode=mode,loaded=now<self._auto_loaded_until,
                           transport_ok=now>=self._auto_transport_until,now=now)

    @property
    def line_speed(self) -> int:
        if self._auto is not None:
            return self._auto.bit_rate
        if self._v22 is not None:
            # CONNECT reports the receive rate. For an asymmetric V.90 link
            # that is the downstream (digital-to-analogue) rate, not the V.34
            # upstream; rx_bit_rate is 0 for symmetric engines, so they keep
            # reporting their single bit_rate.
            return getattr(self._v22, "rx_bit_rate", 0) or self._v22.bit_rate
        return line_speed(self.mode)

    def poll(self, now: float) -> None:
        """Drives negotiation retries/timeouts; call regularly."""
        v25_caller = getattr(self, "_v25_caller", None)
        if v25_caller is not None:
            # V25CallerProcedure timestamps ANS transitions with
            # time.monotonic() while processing received PCM.  Keep its
            # watchdog in that same clock domain; `now` may be a simulated
            # modem-time value in offline PCM replay.
            v25_caller.poll()
        if self._v22 is not None and self.debug:
            events = self._v22.events
            while self._v22_events_seen < len(events):
                ev = events[self._v22_events_seen]
                name = ev[1] if isinstance(ev[0], float) else ev[0]     # V32Modem logs (time, text)
                self._v22_events_seen += 1
                try:
                    rx_power = f"{float(self._v22.rx_signal_power_dbm0):.1f}dBm0"
                except (AttributeError, TypeError, ValueError):
                    # Some selected engines (including the experimental V.90
                    # caller) do not yet expose a calibrated power estimate.
                    # Diagnostics must not terminate an otherwise live call.
                    rx_power = "n/a"
                print(
                    f"[modem +{time.monotonic() - self._created:5.2f}s] {name}"
                    f" mode={self._auto.state if self._auto else self._line_mode}"
                    f" rate={self._v22.bit_rate}"
                    f" rxpower={rx_power}",
                    file=sys.stderr,
                    flush=True,
                )
        if self._auto is not None and self.debug and self._auto.state != self._last_auto_state:
            self._last_auto_state = self._auto.state
            print(
                f"[auto +{time.monotonic() - self._created:5.2f}s] mode -> "
                f"{self._auto.state}: {self._auto.reason or 'listening'}",
                file=sys.stderr,
                flush=True,
            )
        self._track_carrier()
        if self._v42_probe and self._v22 is not None:
            self._poll_v42_probe()
        if (self._v22 is not None and self._v22.capture_detect_bits
                and self._v22.v42_mode == "failed" and not getattr(self, "_rle_logged", False)):
            self._rle_logged = True
            print(f"[v42] detection failed; rx bits during detection (RLE): "
                  f"{self._v22.detect_bits_rle()}", file=sys.stderr, flush=True)
        if not self._v42_started and self._v42_active() and self._line_up():
            v8_protocols = self._negotiated_v8_protocols()
            # V.8's mutually agreed LAPM protocol category permits skipping
            # V.42 ODP/ADP detection. LAPM's XID exchange still negotiates
            # link parameters. Without that agreement, retain ordinary V.42
            # detection as an alternate negotiation path.
            from v8 import V8_PROTOCOL_LAPM_V42  # noqa: PLC0415

            v8_lapm = v8_protocols is not None and bool(v8_protocols & V8_PROTOCOL_LAPM_V42)
            v42_options = dict(
                calling_party=getattr(
                    self._v22, "v42_calling_party",
                    self._tx_role == "originate"),
                frame_size=self._v42_frame_size or self._dynamic_v42_frame_size(),
                xid_fallback=self._v42_xid_fallback,
                compression_recovery=(
                    self._v42bis and os.environ.get("V42_CERROR_RECOVERY", "0") == "1"
                ),
                **({"protocol": "mnp"} if self._want_mnp else
                   {"compression": V42BIS_PARAMS} if self._v42bis else {}),
            )
            # V.42 derives its originator/answerer role from the physical
            # carrier handshake as assigned by the modulation Recommendation
            # (V.42 §7.2.1.1). Use a modulation engine's explicit assignment
            # when available; the SIP/DCE direction is only the generic
            # fallback. Keep an explicit diagnostic override for controlled
            # role-polarity comparisons.
            v42_role_override = os.environ.get("V42_ROLE_OVERRIDE", "").strip().lower()
            if v42_role_override:
                if self._want_mnp:
                    raise ValueError("V42_ROLE_OVERRIDE is only valid for LAPM")
                if v42_role_override not in ("originator", "answerer"):
                    raise ValueError(
                        "V42_ROLE_OVERRIDE must be 'originator' or 'answerer'")
                v42_options["calling_party"] = v42_role_override == "originator"
            # Diagnostic interoperability probe: some peers may advertise
            # LAPM in V.8 but still expect the ordinary V.42 ODP/ADP exchange
            # before LAPM. Keep the standards-based V.8 shortcut as the
            # default; this opt-in lets paired and field captures compare the
            # two startup paths without changing modem profiles.
            force_v42_detection = (
                os.environ.get("V42_FORCE_DETECT_AFTER_V8", "0") == "1")
            if v8_lapm:
                v42_options["detect"] = force_v42_detection
            if getattr(self, "_v42_default_parameters", False) and not self._want_mnp:
                # Configured for this number: some peers never answer XID and
                # hang up before the unanswered-XID fallback reaches SABME, so
                # establish with the V.42 standard defaults (SABME first).
                # Compression is negotiated only by XID, so none is offered.
                v42_options["default_parameters"] = True
                v42_options.pop("compression", None)
                v42_options["compression_recovery"] = False
            self._v22.start_v42(**v42_options)
            self._v42_started = True
            self._v42_started_from_v8 = v8_lapm
            if self.debug:
                start_mode = (
                    "LAPM with standard defaults (no XID) for this number"
                    if v42_options.get("default_parameters") else
                    "detection despite V.8 LAPM agreement"
                    if v8_lapm and force_v42_detection else
                    "LAPM directly from V.8 agreement"
                    if v8_lapm else "detection")
                print(f"[v42 +{time.monotonic() - self._created:5.2f}s] starting V.42 "
                      f"{start_mode} at {self.line_speed} bps",
                      file=sys.stderr, flush=True)
        if getattr(self, '_online_control', None) is not None:
            self._online_control.activate()
        negotiator = self._negotiator
        if negotiator is None or self.negotiation_complete:
            return
        out = negotiator.poll(now)
        if out:
            self.transmitter.feed_bytes(out)
        self._advance_negotiation()

    def _poll_v42_probe(self) -> None:
        from v42_detect import AdpDetector, odp_bits  # noqa: PLC0415

        if self._odp_sent_at is None:
            if self.negotiation_complete:
                self.transmitter.feed_bits(odp_bits(100))  # ~1.5 s at 2400 bps
                self._odp_sent_at = time.monotonic()
                self._adp = AdpDetector()
                print(
                    f"[v42 +{time.monotonic() - self._created:5.2f}s] ODP sent at "
                    f"{self.line_speed} bps",
                    file=sys.stderr, flush=True,
                )
            return
        if len(self._probe_rx) > self._probe_logged and self._probe_logged < 400:
            chunk = bytes(self._probe_rx[self._probe_logged:self._probe_logged + 400])
            self._probe_logged += len(chunk)
            print(
                f"[v42 +{time.monotonic() - self._odp_sent_at:5.2f}s after ODP] rx "
                f"{len(chunk)}B: {chunk.hex(' ')}",
                file=sys.stderr, flush=True,
            )
        verdict = self._adp.result
        if verdict and verdict != self._adp_verdict:
            self._adp_verdict = verdict
            print(f"[v42] ADP detected: {verdict}", file=sys.stderr, flush=True)

    def _advance_negotiation(self) -> None:
        negotiator = self._negotiator
        if negotiator is None or not negotiator.complete:
            return
        mode = negotiator.mode
        assert mode is not None
        if negotiator.fell_back:
            # Nothing was ever agreed: stay on Bell 103 for good.
            self.mode = MODE_BELL103
            self._rx_switched = True
            self._release_held()
            return
        if not self._rx_switched:
            # The peer's CONFIRM has just been decoded; from here it will
            # move to the agreed modulation after its own guard time.
            self.mode = mode
            if mode == MODE_BELL212:
                self.receiver = Bell212Receiver(
                    self._rx_role, require_silence_before_carrier=True
                )
                self._rx_deaf_samples = RX_DEAF_SAMPLES
            self._rx_switched = True
        if self._pending_tx_mode is None and not self._tx_switched:
            self._pending_tx_mode = mode

    def _release_held(self) -> None:
        # Flip the mode flag under the same lock feed_terminal_bytes uses.
        with self._held_lock:
            self._tx_switched = True
        self._flush_held_terminal_bytes()

    def _dte_transmit_ready(self) -> bool:
        ready = getattr(self._v22, "dte_transmit_ready", None)
        return True if ready is None else bool(ready)

    def _flush_held_terminal_bytes(self) -> None:
        # V.22bis circuit 106 remains OFF during retraining. Retain terminal
        # writes until the transmit training interval has ended and receive
        # requalification is complete, then release them in order.
        if not self._tx_switched or not self._dte_transmit_ready():
            return
        # Hand the held bytes over under the lock new writes take, so a write
        # racing this flush cannot reach the transmitter ahead of them.
        with self._held_lock:
            held = bytes(self._held)
            self._held.clear()
            if held:
                self.transmitter.feed_bytes(held)

    def set_raw_g711_transmitter(self, transmitter) -> None:
        """Select an opt-in transmitter that emits exact negotiated G.711 octets.

        The transmitter must retain the normal DTE-facing ``feed_bytes`` and
        ``pending`` methods and additionally provide ``tx_g711(count, codec)``
        which returns exactly ``count`` octets for ``codec`` (``pcmu`` or
        ``pcma``). It is responsible for choosing this mode only after any
        voiceband startup it needs. Passing ``None`` restores the transmitter
        that was active before this raw mode. Ordinary sessions keep the
        existing signed-linear conversion path.
        """
        if transmitter is not None:
            for method in ("feed_bytes", "pending", "tx_g711"):
                if not callable(getattr(transmitter, method, None)):
                    raise TypeError(f"raw G.711 transmitter must provide {method}()")
            if getattr(self.transmitter, "tx_g711", None) is None:
                self._pre_raw_g711_transmitter = self.transmitter
            self.transmitter = transmitter
            self._plain_engine = None
        elif self._pre_raw_g711_transmitter is not None:
            self.transmitter = self._pre_raw_g711_transmitter
            self._pre_raw_g711_transmitter = None

    def set_raw_g711_receiver(self, receiver) -> None:
        """Opt in to an ordered, codeword-preserving receive path.

        ``receiver`` must provide ``feed_g711(payload, codec, context)`` and
        ``feed_gap(samples, codec, context)``. The first receives the exact
        PCMU/PCMA octets after RTP ordering and before linear-PCM conversion;
        the second marks missing 8 kHz sample intervals. Each method returns
        bytes for the DTE receive path. When installed, this receiver owns
        demodulation and the ordinary voiceband receiver is bypassed; decoded
        PCM capture and level accounting remain active. No receiver is
        installed by default.
        """
        if receiver is not None:
            for method in ("feed_g711", "feed_gap"):
                if not callable(getattr(receiver, method, None)):
                    raise TypeError(f"raw G.711 receiver must provide {method}()")
        self._raw_g711_receiver = receiver
        self._plain_engine = None

    def _endpoint_name(self) -> str:
        role = getattr(self, "_tx_role", None)
        if role == "originate":
            return "caller"
        if role == "answer":
            return "answerer"
        return "unknown"

    def _media_phase(self) -> str:
        """Return the active modem phase for timing attribution.

        ``connected`` is too coarse for PCM V.90/V.92: those engines can spend
        many seconds exchanging Phase 2/3/4 media before CONNECT. Preserve the
        protocol phase in timing rows instead of marking all training as an
        undifferentiated startup period.
        """
        chain = self._v22
        if chain is None:
            return "startup"
        kind = getattr(chain, "kind", None)
        engine = getattr(chain, "engine", None)
        if kind in ("v90", "v92") or type(engine).__name__.startswith("V90"):
            session = getattr(engine, "_v92_session", None)
            if session is None:
                session = getattr(engine, "_phase3_session", None)
            if session is None:
                session = getattr(engine, "_phase3", None)
            stage = getattr(session, "stage", None)
            if stage in ("phase3", "phase4", "data"):
                return stage
            phase4 = getattr(engine, "_phase4_controller", None)
            if phase4 is not None:
                if (str(getattr(phase4, "state", "")).lower() == "data"
                        or bool(getattr(engine, "connected", False))):
                    return "data"
                return "phase4"
            return "phase2"
        if bool(getattr(chain, "connected", False)):
            return "data"
        return "startup"

    def _feed_raw_g711(self, payload: bytes) -> bytes | None:
        receiver = getattr(self, "_raw_g711_receiver", None)
        if receiver is None:
            return None
        context = dict(self._rx_context)
        if not getattr(receiver, "active", True):
            observe = getattr(receiver, "observe_g711", None)
            if callable(observe):
                observe(bytes(payload), self._g711_codec, context)
            return None
        feed = receiver.feed_g711
        diagnostic = self._attach_dsp_capture_if_ready()
        if diagnostic is not None:
            raw_feed = feed

            def feed(payload_bytes, codec, feed_context):
                return diagnostic.call(
                    raw_feed, payload_bytes, codec, feed_context,
                    sample_count=feed_context.get(
                        "payload_samples", len(payload_bytes)))

        control = self._online_control
        if control is None:
            output = feed(bytes(payload), self._g711_codec, context)
        elif getattr(getattr(self, 'realtime', None), 'thread_timing', False):
            output = self._call_under_online_control_lock(
                'rx_online_control', control, feed, bytes(payload),
                self._g711_codec, context)
        else:
            with control.lock:
                output = feed(bytes(payload), self._g711_codec, context)
        if not isinstance(output, (bytes, bytearray, memoryview)):
            raise TypeError("raw G.711 receiver feed_g711() must return bytes-like DTE data")
        return bytes(output)

    def _feed_raw_g711_gap(self, samples: int, context: dict) -> bytes:
        receiver = getattr(self, "_raw_g711_receiver", None)
        if receiver is None or samples <= 0:
            return b""
        if not getattr(receiver, "active", True):
            observe = getattr(receiver, "observe_gap", None)
            if callable(observe):
                observe(samples, self._g711_codec, dict(context))
            return b""
        feed = receiver.feed_gap
        control = self._online_control
        if control is None:
            output = feed(samples, self._g711_codec, dict(context))
        elif getattr(getattr(self, 'realtime', None), 'thread_timing', False):
            output = self._call_under_online_control_lock(
                'rx_gap_online_control', control, feed, samples,
                self._g711_codec, dict(context))
        else:
            with control.lock:
                output = feed(samples, self._g711_codec, dict(context))
        if not isinstance(output, (bytes, bytearray, memoryview)):
            raise TypeError("raw G.711 receiver feed_gap() must return bytes-like DTE data")
        return bytes(output)

    def _call_under_online_control_lock(self, metric_prefix, control, function,
                                        *args):
        """Measure contention separately from DSP work on the RTP path.

        Online-control locking deliberately serializes live parameter changes
        with media operations. When thread timing is enabled, expose how much
        time a media thread waits for that serialization and how long it owns
        the lock. This is diagnostic-only; the normal path keeps its existing
        ``with lock`` implementation and timing behavior.
        """
        wall_start = time.perf_counter()
        monotonic_start = time.monotonic()
        cpu_start = time.thread_time()
        control.lock.acquire()
        acquired_wall = time.perf_counter()
        acquired_monotonic = time.monotonic()
        acquired_cpu = time.thread_time()
        try:
            return function(*args)
        finally:
            released_wall = time.perf_counter()
            released_monotonic = time.monotonic()
            released_cpu = time.thread_time()
            wait_seconds = acquired_wall - wall_start
            hold_seconds = released_wall - acquired_wall
            # Attribute only material delays. Snapshotting engine state is
            # intentionally outside the normal timing path and is protected
            # by the same lock whose hold time is being measured.
            if max(wait_seconds, hold_seconds) >= 0.020:
                try:
                    engine = control.engine()
                    core = control.core(engine)
                    snapshot = {
                        'engine': type(engine).__name__,
                        'engine_stage': getattr(engine, 'stage', None),
                        'engine_state': getattr(engine, '_state', None),
                        'connected': getattr(engine, 'connected', None),
                        'bit_rate': getattr(engine, 'bit_rate', None),
                        'rx_bit_rate': getattr(engine, 'rx_bit_rate', None),
                    }
                    phase2 = getattr(engine, '_phase2', None)
                    if phase2 is not None:
                        snapshot['phase2_state'] = getattr(phase2, 'state', None)
                        snapshot['rx_sample'] = getattr(engine, '_rx_at', None)
                        snapshot['tx_sample'] = getattr(engine, '_tx_media', None)
                    phase3 = getattr(engine, '_phase3', None)
                    if phase3 is not None:
                        snapshot['phase3_state'] = getattr(phase3, 'state', None)
                    fallback = getattr(engine, '_v34_fallback_engine', None)
                    if fallback is not None:
                        snapshot['fallback_engine'] = type(fallback).__name__
                        fallback_core = control.core(fallback)
                        if fallback_core is not None:
                            snapshot['fallback_stage'] = getattr(fallback_core, 'stage', None)
                            snapshot['fallback_rx_b1'] = getattr(fallback_core, '_rx_b1', None)
                    if core is not None:
                        snapshot['core'] = type(core).__name__
                        for name in ('stage', '_state', '_rx_b1', '_retraining',
                                      '_k', '_rx_samples'):
                            value = getattr(core, name, None)
                            if isinstance(value, (str, int, float, bool)) or value is None:
                                snapshot[name] = value
                        p4rcv = getattr(core, '_p4rcv', None)
                        eq = getattr(p4rcv, 'eq', None)
                        if eq is not None:
                            snapshot['eq_k'] = getattr(eq, 'k', None)
                            snapshot['eq_phase'] = getattr(eq, 'phase', None)
                    self._online_control_slow_ops.append({
                        'operation': metric_prefix,
                        'started_monotonic': monotonic_start,
                        'acquired_monotonic': acquired_monotonic,
                        'released_monotonic': released_monotonic,
                        'wait_ms': wait_seconds * 1000.0,
                        'hold_ms': hold_seconds * 1000.0,
                        'thread_cpu_ms': (released_cpu - acquired_cpu) * 1000.0,
                        'engine_state': snapshot,
                    })
                except Exception as exc:
                    # Diagnostics must never change modem behavior.
                    self._online_control_slow_ops.append({
                        'operation': metric_prefix,
                        'started_monotonic': monotonic_start,
                        'acquired_monotonic': acquired_monotonic,
                        'released_monotonic': released_monotonic,
                        'wait_ms': wait_seconds * 1000.0,
                        'hold_ms': hold_seconds * 1000.0,
                        'thread_cpu_ms': (released_cpu - acquired_cpu) * 1000.0,
                        'snapshot_error': type(exc).__name__,
                    })
            control.lock.release()
            data = bool(getattr(self._v22, 'connected', False))
            self.realtime.add(metric_prefix + '_lock_wait_seconds',
                              wait_seconds, data=data)
            self.realtime.add(metric_prefix + '_lock_wait_thread_cpu_seconds',
                              acquired_cpu - cpu_start, data=data)
            self.realtime.add(metric_prefix + '_lock_hold_seconds',
                              hold_seconds, data=data)
            self.realtime.add(metric_prefix + '_lock_hold_thread_cpu_seconds',
                              released_cpu - acquired_cpu, data=data)

    def stop(self) -> None:
        # Order matters. The call report is on disk before anything slow or optional runs (the DSP diagnostic
        # dump, the end-of-call garbage collection), and a stop signal that arrives meanwhile waits until it is
        # (TerminationGuard). 2026-11-23: a container stop landing in the teardown lost the report on about a
        # third of data calls. Each step is timed on stderr, so a slow teardown is measured, not guessed at.
        steps: list[tuple[str, float]] = []

        def timed(name, action):
            started = time.monotonic()
            try:
                return action()
            finally:
                steps.append((name, time.monotonic() - started))

        def join_threads():
            if self._thread.is_alive():
                self._thread.join(timeout=1)
            if self._tx_watchdog is not None and self._tx_watchdog.is_alive():
                self._tx_watchdog.join(timeout=1)

        def attempt(name, action):
            """One step whose failure must not cost the steps after it, the call report above all; re-raised at the end."""
            nonlocal failure
            try:
                timed(name, action)
                return True
            except Exception as exc:            # noqa: BLE001
                print(f"[teardown] {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                failure = failure or exc
                return False

        def close_pcm_capture():
            try:
                capture.close()
            finally:
                self._capture_stats = capture.report()

        diagnostic = getattr(self, '_dsp_capture', None)
        metrics_path = os.environ.get('EL_MODEM_METRICS_FILE')
        failure = None
        collecting = False
        try:
            with TerminationGuard.held():
                self._stop.set()
                try:
                    attempt("threads", join_threads)
                    capture = self._capture
                    self._capture = None
                    if capture is not None:
                        attempt("pcm_capture", close_pcm_capture)
                    writer = getattr(self, '_write_v34_evidence', None) # absent on test stand-ins for a session
                    if writer is not None:
                        attempt("v34_events", writer)
                finally:
                    # The process outlives the call and nothing else holds this session: a failed recording must
                    # not leave the timer and the power setting changed for good.
                    release_windows_requests(self._timer_resolution_request,
                                             getattr(self, '_power_throttling', None))
                reported = attempt("report", lambda: self._write_call_report(metrics_path, final=False, summary=True))
            try:
                if diagnostic is not None:
                    timed("dsp_capture", diagnostic.close)
            finally:
                collecting = True
                timed("gc", self._gc_pause_end)  # the DCE outlives the call: never leave collection switched off
            if metrics_path and reported:
                timed("report_final", lambda: self._write_call_report(metrics_path, final=True))
            call_stem = getattr(self, '_call_stem', None)
            if metrics_path and reported and call_stem:
                # The run-level file above is rewritten by every call; keep this call's own copy beside its PCM.
                try:
                    timed("report_call", lambda: self._write_call_report(call_stem + '.metrics.json', final=True))
                except Exception:       # noqa: BLE001 -- a lost per-call copy must not fail the teardown
                    pass
        except Exception:
            if not collecting:                  # a failed step; a stop signal ends the process, so it does not wait
                self._gc_pause_end()
            raise
        finally:
            print("[teardown] " + " ".join(f"{name} {seconds:.2f}s" for name, seconds in steps),
                  file=sys.stderr, flush=True)
        if failure is not None:
            raise failure

    V34_EVIDENCE_MAX_RECORDS = 200_000

    def _install_v34_evidence(self) -> None:
        """Keep the V.34 engine's per-call evidence records (audio-peer/V34_EVIDENCE.md) when this call is recorded.

        The callback runs on the DSP thread, so it only appends to a bounded list with its arrival time; the records
        are written to ``<call stem>.v34events.jsonl`` beside the call's PCM at teardown."""
        self._v34_events: list | None = None
        self._v34_events_dropped = 0
        if not getattr(self, '_call_stem', None):
            return
        install = getattr(self._v22, 'set_v34_event_sink', None)
        if install is None:
            return
        events: list = []
        limit = self.V34_EVIDENCE_MAX_RECORDS

        def sink(record, _events=events, _now=time.monotonic):
            if len(_events) < limit:
                _events.append((_now(), record))
            else:
                self._v34_events_dropped += 1

        self._v34_events = events
        install(sink)

    def _write_v34_evidence(self) -> None:
        events = getattr(self, '_v34_events', None)
        stem = getattr(self, '_call_stem', None)
        if not stem or events is None:
            return
        try:
            with open(stem + '.v34events.jsonl', 'w') as fh:
                for arrival, record in list(events):
                    line = dict(record) if isinstance(record, dict) else {'record': record}
                    line['arrival_monotonic'] = round(arrival, 6)
                    fh.write(json.dumps(line, default=_metrics_json_default) + '\n')
                if self._v34_events_dropped:
                    fh.write(json.dumps({'event': 'capture-limit', 'dropped': self._v34_events_dropped}) + '\n')
        except OSError as exc:      # evidence never fails a teardown
            print(f"[capture] v34 events not written for {stem}: {exc}", file=sys.stderr, flush=True)

    def _write_call_report(self, metrics_path, *, final: bool, summary: bool = False) -> dict:
        """Build the call report; print its one-line summary to stderr and/or write it durably to the metrics
        file. The first write comes before the slow steps (DSP diagnostic dump, garbage collection); ``final`` marks
        the rewrite after them, which a harness waiting for the report waits for."""
        report = self.link_stats()
        if summary:
            line = {key: report.get(key) for key in CALL_SUMMARY_KEYS if key in report}
            print("[measurements] " + json.dumps(line, separators=(",", ":"), default=_metrics_json_default),
                  file=sys.stderr, flush=True)
        if metrics_path:
            try:
                _write_json_durable(metrics_path, report)
            except Exception as exc:
                print(f"[metrics] final call report failed for {metrics_path}: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
                raise
            label = "final call report" if final else "call report (teardown continuing)"
            print(f"[metrics] wrote {label}: {metrics_path}", file=sys.stderr, flush=True)
        return report

    def _attach_dsp_capture_if_ready(self):
        """Attach the opt-in V.34 capture once auto-selection creates its engine.

        V.8 can choose a V.90 wrapper first and that wrapper creates its V.34
        fallback on the transmit-side media clock. Check around receive blocks
        and register a creation callback so the handoff cannot be missed.
        """
        chain = getattr(self, '_v22', None)
        if not getattr(self, '_dsp_capture_pending', False):
            diagnostic = getattr(self, '_dsp_capture', None)
            selected = getattr(chain, 'engine', None)
            if (diagnostic is not None and selected is not None and getattr(chain, 'kind', None) == 'v34'
                    and getattr(diagnostic, 'engine', selected) is not selected):
                diagnostic.engine = selected            # V.8 was done again for a lost CJ: its V.34 is a new one
            return diagnostic
        if chain is None:
            state = getattr(self, '_dsp_capture_attach_state', None)
            if state is not None:
                state.update(chain_present=False)
            return None
        kind = getattr(chain, 'kind', None)
        selected = getattr(chain, 'engine', None)
        state = getattr(self, '_dsp_capture_attach_state', None)
        if state is not None:
            state.update(
                chain_present=True,
                observed_kind=kind,
                selected_type=(None if selected is None else
                               type(selected).__name__),
                fallback_present=(getattr(selected, '_v34_fallback_engine', None)
                                  is not None))
        # Prefer the nested fallback by structure. The selector's public kind
        # can lag or be wrapped during a handoff, while the actual fallback
        # object is the authoritative receiver to instrument.
        nested_fallback = getattr(selected, '_v34_fallback_engine', None)
        if nested_fallback is not None:
            capture_engine = nested_fallback
        elif kind == 'v34':
            capture_engine = selected
        else:
            capture_engine = None
        if (capture_engine is None and kind == 'v90' and selected is not None
                and hasattr(selected, '_v34_fallback_engine')):
            # The V.90 engine creates its fallback from the transmit-side
            # media clock. Register at selection time so a receive-thread
            # polling interval cannot miss that cross-thread transition.
            selected._dce_v34_fallback_capture_callback = (
                self._attach_dsp_capture_engine)
        if capture_engine is None:
            return None
        return self._attach_dsp_capture_engine(capture_engine, kind=kind)

    def _attach_dsp_capture_engine(self, capture_engine, *, kind='v34'):
        lock = getattr(self, '_dsp_capture_attach_lock', None)
        if lock is None:
            return None
        with lock:
            if not getattr(self, '_dsp_capture_pending', False):
                return getattr(self, '_dsp_capture', None)
            from v34_diagnostic import configured
            diagnostic = configured(capture_engine)
            self._dsp_capture_pending = False
            self._dsp_capture = diagnostic
            state = getattr(self, '_dsp_capture_attach_state', None)
            if state is not None:
                state.update(pending=False, target=kind, error=None)
            return diagnostic

    def feed_terminal_bytes(self, data: bytes) -> None:
        # While modulation is being negotiated the Bell 103 channel belongs
        # to the negotiation frames; hold DTE data until the switch is done.
        if self._bell212_char_bits == 9:
            data = bytes(value & 0x7f for value in data)
        with self._held_lock:
            # Anything still held goes first: a write while bytes are held joins them.
            if self._held or not self._tx_switched or not self._dte_transmit_ready():
                self._held.extend(data)
                return
            self.transmitter.feed_bytes(data)

    def flow_control_signal(self, extra_pending_bits: int = 0) -> bytes | None:
        """Checks the queued-but-not-yet-transmitted bit count against the
        XOFF/XON watermarks and returns a single control byte to send to the
        DTE if a transition is warranted, else ``None``. Only meaningful
        when the caller has confirmed that Hayes ``&K`` or V.250 ``+IFC``
        selects software flow control. ``extra_pending_bits`` lets
        a caller fold in backlog sitting in a layer above the transmitter
        (e.g. the ARQ session's own send queue) so flow control reacts to
        the real end-to-end backlog, not just what has reached the
        transmitter's bit queue."""
        state = getattr(self.transmitter, "flow_state", None)
        state = state() if state is not None else None
        if state is not None:                   # LAPM: unsent backlog against frame-sized watermarks
            pending, high, low = state
            pending += extra_pending_bits
        else:
            pending = self.transmitter.pending() + extra_pending_bits
            high, low = FLOW_XOFF_HIGH_WATER_BITS, FLOW_XON_LOW_WATER_BITS
        if not self.xoff_asserted and pending > high:
            self.xoff_asserted = True
            return bytes((XOFF,))
        if self.xoff_asserted and pending < low:
            self.xoff_asserted = False
            return bytes((XON,))
        return None

    def set_dte_receive_busy(self, busy: bool) -> None:
        """Propagate a paused DTE receive path to LAPM as RNR/RR."""
        modem = self._v22
        set_busy = getattr(modem, "v42_set_local_busy", None)
        if set_busy is not None:
            set_busy(busy)

    def handle_rtp_payload(self, payload: bytes) -> bytes:
        # The IAX adapter has already removed packet headers and jitter, so it
        # enters here with raw PCMU rather than a complete RTP packet. Keep the
        # same carrier-liveness clock used by handle_rtp_packet(); otherwise
        # every IAX call is falsely declared lost after CARRIER_LOSS_SECONDS.
        self._last_rtp_at = time.monotonic()
        started = time.monotonic()
        rx_thread_started=(time.thread_time()
                           if getattr(getattr(self, 'realtime', None),
                                      'thread_timing', False) is True else None)
        timing_trace = getattr(self, 'timing_trace', None)
        trace_thread_started=(time.thread_time()
                              if timing_trace is not None
                              and rx_thread_started is None else None)
        codec = getattr(self, "_g711_codec", "pcmu")
        raw_output = self._feed_raw_g711(payload)
        pcm, energy = G711_LAWS["pcmu" if codec == "pcmu" else "pcma"].decode_measured(payload)
        # Decoded PCMU input to the modem engine, before DSP-specific
        # filtering; an audio-interface level, not analog loop dBm0.
        self._rx_pcm_sum_squares += energy
        self._rx_pcm_samples += len(payload)
        self._last_pcm = pcm
        watch = self.answered_voice_watch
        if watch is not None:
            watch.feed_pcm(pcm)
        if raw_output is not None:
            capture = self._capture
            if capture is not None:
                capture.rx(pcm, dict(self._rx_context, pcm_source="raw_g711"))
            ended = time.monotonic()
            thread_cpu_seconds=(time.thread_time()-rx_thread_started
                                if rx_thread_started is not None else None)
            phase = self._media_phase()
            data_phase = phase == "data"
            self.realtime.add("rx_seconds", ended - started, data=data_phase)
            if thread_cpu_seconds is not None:
                self.realtime.add("rx_thread_cpu_seconds",
                                  thread_cpu_seconds, data=data_phase)
            if timing_trace is not None:
                row = dict(self._rx_context, endpoint=self._endpoint_name(),
                           phase=phase, raw_g711=True,
                           payload_samples=len(payload), started=started,
                           ended=ended)
                row['thread_cpu_seconds']=(
                    thread_cpu_seconds if thread_cpu_seconds is not None else
                    (time.thread_time()-trace_thread_started
                     if trace_thread_started is not None else None))
                timing_trace.threshold("rx_processing", ended - started,
                                       row)
            return raw_output
        return self._receive_pcm(pcm)

    def _gap_fill(self, missing: int) -> bytes:
        """PCM standing in for ``missing`` lost samples.

        Silence makes a V.22 modem see its carrier vanish, so it drops carrier
        and retrains (seconds of no data, each time); at only a few percent
        loss that dominated the link. For a short gap, repeating the previous
        frame instead keeps the carrier continuous -- 20 ms is a whole number
        of carrier cycles (1200/2400 Hz) and of 600-baud symbols, so the phase
        is preserved -- and costs only some bit errors, which V.42 repairs.
        (Measured in lossy_sim.py: 11/20 -> 19/20 trials intact at 3% frame
        loss.) Bell 103 keeps the original silence fill. Long gaps get silence
        too: there dropping carrier is the right outcome."""
        zeros = b"\x00\x00" * missing
        if (
            self._v22 is None
            or not self._last_pcm
            or missing > CONCEAL_MAX_FRAMES * RTP_SAMPLES_PER_FRAME
        ):
            return zeros
        frame = self._last_pcm
        repeats = -(-missing * 2 // len(frame))
        return (frame * repeats)[: missing * 2]

    def _receive_pcm(self, pcm: bytes) -> bytes:
        skipped = 0
        capture = self._capture
        if self._rx_deaf_samples > 0:
            skipped = min(self._rx_deaf_samples, len(pcm) // 2)
            self._rx_deaf_samples -= skipped
            pcm = pcm[skipped * 2 :]
            if not pcm:
                if capture is not None:
                    capture.rx(pcm,dict(self._rx_context,skipped_samples=skipped))
                return b""
        if capture is not None:
            capture.rx(pcm,dict(self._rx_context,skipped_samples=skipped))
        rx_media_deadline = self._rx_context.get("packet_playout_deadline_monotonic")
        set_rx_media_deadline = getattr(self.receiver, "set_rx_media_deadline", None)
        if rx_media_deadline is not None and set_rx_media_deadline is not None:
            input_samples = len(pcm) // 2 + skipped
            packet_samples = int(self._rx_context.get("payload_samples", input_samples))
            if self._rx_context.get("pcm_source") == "concealment":
                # A gap-fill block ends at the current packet's playout time.
                media_start = float(rx_media_deadline) - input_samples / 8000 + skipped / 8000
            else:
                # _drain_rtp can join several contiguous packets. Its context
                # describes the last packet, so back up over preceding PCM.
                media_start = (float(rx_media_deadline)
                               - max(0, input_samples - packet_samples) / 8000
                               + skipped / 8000)
            set_rx_media_deadline(media_start)
        v25_caller = getattr(self, "_v25_caller", None)
        if v25_caller is not None and v25_caller.state not in ("complete", "failed"):
            previous = v25_caller.state
            state = v25_caller.feed_pcm(pcm)
            if previous == "waiting_answer" and state == "answer_tone":
                self.transmitter.stop_calling_tone()
            elif state == "complete":
                self.transmitter.release_call_sequence()
                self._release_held()
        started=media_time.CLOCK.now()

        rx_thread_started=(time.thread_time()
                           if getattr(getattr(self, 'realtime', None),
                                      'thread_timing', False) is True else None)
        # Wall time alone cannot tell whether a long receive interval was DSP
        # work or a descheduled Python worker. Capture thread CPU only when
        # the opt-in trace is active.
        thread_cpu_started=time.thread_time() if self.timing_trace is not None else None

        phase = self._media_phase()
        data_phase = phase == "data"
        age = None
        if self._rx_arrival is not None:
            age=max(0.,started-self._rx_arrival-self._rtp_jitter_samples/8000)
            self.realtime.add('queue_age_seconds',age,data=data_phase)
        diagnostic=self._attach_dsp_capture_if_ready()
        if self._rx_context.get('pcm_source') == 'concealment':
            note = getattr(self.receiver, 'note_concealed_rx', None)
            if note is not None:note(len(pcm)//2)
        v23_engine = self._v22 if type(self._v22).__name__ == "V23Modem" else None
        v23_samples_before = getattr(v23_engine, "_rx_samples", 0)
        decoded = (diagnostic.feed(pcm,self.receiver) if diagnostic is not None
                   else self.receiver.feed_pcm(pcm))
        if diagnostic is None:
            # Autochain can instantiate the fallback during this call. Attach
            # immediately for the next PCM block, even if this block caused a
            # timeout/failure that prevents another receive iteration.
            self._attach_dsp_capture_if_ready()
        thread_cpu_seconds=(time.thread_time()-thread_cpu_started
                            if thread_cpu_started is not None else None)
        ended = media_time.CLOCK.now()
        if v23_engine is not None:
            for transition in v23_engine.take_carrier_transitions():
                row = dict(transition)
                row.update(
                    sample_offset_in_packet=transition["sample_index"] - v23_samples_before,
                    rtp_timestamp=self._rx_context.get("timestamp"),
                    pcm_source=self._rx_context.get("pcm_source", "unknown"),
                    packet_received_monotonic=self._rx_arrival,
                    state_processed_monotonic=ended,
                )
                if self._rx_arrival is not None:
                    row["packet_to_state_ms"] = max(0.0, (ended - self._rx_arrival) * 1000.0)
                self._v23_detector_transitions.append(row)
            if len(self._v23_detector_transitions) > 64:
                del self._v23_detector_transitions[:-64]
        self.realtime.add('rx_seconds',ended-started,data=data_phase)
        if rx_thread_started is not None:
            self.realtime.add('rx_thread_cpu_seconds',time.thread_time()-rx_thread_started,
                              data=data_phase)
        if self.timing_trace is not None:
            row = dict(self._rx_context, endpoint=self._endpoint_name(), phase=phase,
                       started=started, ended=ended,
                       samples=len(pcm)//2, data=data_phase, queue_age=age)
            row['thread_cpu_seconds']=thread_cpu_seconds
            self.timing_trace.threshold('rx_processing', ended-started, row)
            if age is not None:
                self.timing_trace.threshold('queue', age, row, data=data_phase)
        if self._v42_probe and self._odp_sent_at is not None and decoded:
            self._probe_rx += decoded
            self._adp.feed(decoded)
        negotiator = self._negotiator
        if negotiator is not None and not self._rx_switched:
            # Still on Bell 103 and negotiating: decoded bytes are
            # negotiation frames, not user data.
            reply = negotiator.feed(decoded, time.monotonic())
            if reply:
                self.transmitter.feed_bytes(reply)
            self._advance_negotiation()
            return b""
        if self._bell212_char_bits == 9:
            decoded = bytes(value & 0x7f for value in decoded)
        return decoded

    def handle_rtp_packet(self, packet: bytes, *, received_at=None, clock_context=None) -> bytes:
        """Order V.34 packets within a 40 ms window before gap concealment."""
        if (len(packet) < 12 or packet[0] >> 6 != 2
                or packet[1] & 0x7F != self._rtp_payload_type):
            return b""
        _, _, sequence, timestamp, ssrc = RTP_HEADER.unpack_from(packet)
        self._rtp_counts['received_packets']+=1
        self._last_rtp_at = time.monotonic()
        context = dict(clock_context or ())
        context.update(sequence=sequence, timestamp=timestamp, ssrc=ssrc,
                       payload_samples=len(packet)-12, received_at=received_at)
        if self.timing_trace is not None:
            context["dequeued"] = time.monotonic()
            self.timing_trace.packet(context)
        if self._rtp_ssrc != ssrc:
            if self._rtp_ssrc is not None:
                note=getattr(self.receiver,'note_transport_discontinuity_rx',None)
                if note is not None:note()
            if self.debug:
                print(f"[rtp] source {ssrc}, initial timestamp {timestamp}", file=sys.stderr, flush=True)
            self._rtp_ssrc = ssrc
            self._rtp_buffer.clear()
            self._rtp_arrivals.clear()
            self._rtp_trace_context.clear()
            self._rtp_latest = None
            self._last_rx_timestamp = None
            self._last_rx_payload_samples = None
        measured = getattr(self, "call_measurements", None)
        if measured is not None:
            measured.note_packet(received_at if received_at is not None else media_time.CLOCK.now(), timestamp, ssrc,
                                 len(packet) - 12)
        if self._rtp_jitter_fixed is None and getattr(self, "_rtp_hold", None) is not None:
            self._rtp_hold.note(received_at if received_at is not None else media_time.CLOCK.now(), timestamp, ssrc)
        if self._last_rx_timestamp is not None:
            advance = (timestamp - self._last_rx_timestamp) & 0xFFFFFFFF
            if advance == 0 or advance >= 0x80000000:
                self._rtp_counts['late_or_duplicate_packets']+=1
                note=getattr(self.receiver,'note_transport_discontinuity_rx',None)
                if note is not None:note()
                return b""  # duplicate/late packets must never rewind the clock
        # A chain fallback can disable the hold with older packets still queued.
        # Include this packet in the ordered drain until that queue is empty;
        # bypassing it would skip real audio and conceal an artificial gap.
        if not self._rtp_jitter_samples and not self._rtp_buffer:
            self._rx_arrival=received_at if received_at is not None else media_time.CLOCK.now()
            self._rx_context = context
            self._rx_context.update(
                packet_release_monotonic=media_time.CLOCK.now(),
                packet_playout_deadline_monotonic=self._rx_arrival,
                jitter_buffer_samples=0,
            )
            return self._decode_rtp_packet(packet)
        if self._rtp_deadline_drain and timestamp in self._rtp_buffer:
            self._rtp_counts['late_or_duplicate_packets']+=1
            note=getattr(self.receiver,'note_transport_discontinuity_rx',None)
            if note is not None:note()
            return b""  # a duplicate must not postpone an existing deadline
        if self._rtp_latest is None or 0 < ((timestamp - self._rtp_latest) & 0xFFFFFFFF) < 0x80000000:
            self._rtp_latest = timestamp
        self._rtp_buffer[timestamp] = packet
        self._rtp_counts['maximum_buffered_packets']=max(self._rtp_counts['maximum_buffered_packets'],len(self._rtp_buffer))
        self._rtp_arrivals[timestamp]=received_at if received_at is not None else media_time.CLOCK.now()
        # Keep packet identity and arrival metadata through the reorder/jitter
        # buffer even when the optional timing trace is disabled. PCM capture
        # needs these fields to relate an RX sample offset to RTP time.
        self._rtp_trace_context[timestamp] = context
        return self._drain_rtp(media_time.CLOCK.now() if self._rtp_deadline_drain else None)

    def rtp_deadline_delay(self, now):
        """Time until the oldest held packet is due; None keeps legacy polling."""
        if not self._rtp_deadline_drain or not self._rtp_buffer:
            return None
        latest = self._rtp_latest
        oldest = min(self._rtp_buffer) if len(self._rtp_buffer) == 1 else max(
            self._rtp_buffer, key=lambda ts: (latest - ts) & 0xFFFFFFFF)
        return max(0.,self._rtp_arrivals[oldest]+self._rtp_jitter_samples/8000-now)

    def drain_rtp_deadline(self, now):
        if not self._rtp_deadline_drain or not self._rtp_buffer:
            return b""
        return self._drain_rtp(now)

    def _oldest_held(self):
        """The packet to play out next and how many samples it is behind the latest; (None, -1) with none held."""
        latest, oldest, behind = self._rtp_latest, None, -1
        for ts in self._rtp_buffer:
            age = (latest - ts) & 0xFFFFFFFF
            if behind < age < 0x80000000:
                oldest, behind = ts, age
        return oldest, behind

    def _drain_rtp(self, now=None):
        out = b""
        while True:
            ts, age = self._oldest_held()
            if ts is None:
                return out
            hold = self._rtp_jitter_samples             # read again for each: a packet can change the engine
            if age < hold:
                if now is None or now - self._rtp_arrivals[ts] < hold / 8000:
                    return out                          # never skip an older held packet to drain a newer one
                self._rtp_counts['deadline_released_packets']+=1
            self._rx_arrival = arrival = self._rtp_arrivals.pop(ts)
            packet, context = self._rtp_buffer.pop(ts), self._rtp_trace_context.pop(ts, None)
            if context is None:                     # _next_packet took it in
                context = self._packet_context(packet, arrival)
            self._rx_context = context
            self._rx_context.update(
                packet_release_monotonic=media_time.CLOCK.now(),
                packet_playout_deadline_monotonic=arrival + hold / 8000,
                jitter_buffer_samples=hold,
            )
            out += self._decode_rtp_packet(packet)

    def _decode_rtp_packet(self, packet: bytes) -> bytes:
        """Parses a raw RTP packet and feeds its audio to the Bell 103
        receiver, first inserting silence for any gap implied by the RTP
        timestamp.

        The receiver tracks bit timing as a continuously incrementing PCM
        sample count. If an RTP packet is lost in transit, simply decoding
        whatever arrives next -- without accounting for the missing
        samples -- shifts every subsequent sample's position relative to
        the sender's clock by the size of the gap, which permanently
        desyncs start-bit/character framing rather than corrupting only
        the lost bytes. Zero-filling the gap (silence, which looks like no
        carrier rather than a valid tone) keeps the sample clock aligned so
        the demodulator can resynchronize on the next real start bit."""
        if (len(packet) < 12 or packet[0] >> 6 != 2
                or packet[1] & 0x7F != self._rtp_payload_type):
            return b""
        timestamp = RTP_HEADER.unpack_from(packet)[3]
        if self._capture is not None:
            self._capture.rtp("rx", packet, self._rx_context)
        filled = b""
        raw_gap_output = b""
        if self._last_rx_timestamp is not None:
            gap = (timestamp - self._last_rx_timestamp) & 0xFFFFFFFF
            # A peer may use a different packetization interval than our TX.
            # Compare timestamp spacing with its previous payload duration.
            expected = self._last_rx_payload_samples or self._rtp_frame_samples
            if self.timing_trace is not None and gap != expected:
                self.timing_trace.event('rtp_decode_step', gap,
                                       dict(self._rx_context, timestamp_step=gap))
            if self.debug and gap != expected:
                signed_gap = gap if gap < 0x80000000 else gap - 0x100000000
                print(f"[rtp] timestamp step {signed_gap} samples "
                      f"(expected {expected})", file=sys.stderr, flush=True)
            missing = gap - expected
            if missing > 0:
                # Count timestamp loss independently of how the selected
                # modem engine handles it. Raw-G.711 V.90/V.34 engines fill
                # their own gaps, so the legacy PCM concealment counter alone
                # understated media loss on those calls.
                self._rtp_counts["timestamp_gap_samples"] += missing
                raw_receiver = getattr(self, "_raw_g711_receiver", None)
                raw_active = (raw_receiver is not None
                              and getattr(raw_receiver, "active", True))
                if raw_receiver is not None:
                    # Preserve the exact gap ordering for a raw engine that is
                    # selected on the next V.8 packet. Before selection, also
                    # continue the legacy PCM concealment path below.
                    raw_gap_output = self._feed_raw_g711_gap(
                        missing, dict(self._rx_context, pcm_source='packet_gap', missing_samples=missing))
                # Cap how much silence we will manufacture for one gap (1
                # second) so a dropped call/huge reorder doesn't stall the
                # loop computing a multi-minute silence buffer.
                if not raw_active and missing <= 8000:
                    self._rtp_counts['concealed_samples']+=missing
                    # Keep what the modem decodes from the filled gap. With
                    # concealment the modem keeps running through it, so a whole
                    # error-controlled frame can complete -- and be acknowledged --
                    # inside the gap; discarding the result silently dropped
                    # that frame's payload (32 bytes at a time).
                    self._rx_context['pcm_source'] = 'concealment'
                    filled = self._receive_pcm(self._gap_fill(missing))
        self._last_rx_timestamp = timestamp
        self._last_rx_payload_samples = len(packet) - 12
        self._rtp_counts['decoded_packets']+=1
        self._rx_context['pcm_source'] = 'packet'
        return raw_gap_output + filled + self.handle_rtp_payload(packet[12:])

    def note_rtp_source(self, addr, packet, received_at=None, clock_context=None):
        """Admit PCMU from a qualified address/SSRC, returning buffered packets.

        Three consecutive sequence numbers from one endpoint within one second
        establish the peer. After that, foreign addresses or SSRCs cannot
        redirect the transmitter or inject samples. A same-address/port SSRC
        restart is requalified only when sequence and timestamp continuity from
        the previous packet is exact and three more consecutive packets pass
        probation. This accommodates an RTP mixer/B2BUA replacing its SSRC
        during an established call while rejecting unrelated endpoints and
        discontinuous streams. This is source probation, not authentication;
        deployments must still restrict reachable RTP ports.
        Each returned tuple retains its original arrival time/clock metadata.
        """
        established = self._rtp_peer
        if (established is not None and addr == established[0] and len(packet) > 12 and packet[0] == 0x80
                and packet[1] & 0x7f == self._rtp_payload_type and packet[8:12] == established[1]):
            return [self._established_packet(addr, packet, received_at, clock_context)]
        try:
            host, port = addr[0], int(addr[1])
            numeric = socket.inet_pton(socket.AF_INET, host)
        except (TypeError, ValueError, IndexError, OSError):
            return []
        if numeric == bytes(4) or numeric[0] >= 224 or not 1 <= port <= 65535:
            return []
        # The existing decoder consumes a fixed 12-byte header. Do not admit
        # CSRC/extension/padding layouts and interpret their bytes as audio.
        if (len(packet) <= 12 or packet[0] != 0x80
                or packet[1] & 0x7f != self._rtp_payload_type):
            return []
        seq, timestamp = struct.unpack_from('!H', packet, 2)[0], struct.unpack_from('!I', packet, 4)[0]
        ssrc = packet[8:12]
        peer = ((host, port), ssrc)
        if self._rtp_peer is not None and peer == self._rtp_peer:
            return [self._established_packet(peer[0], packet, received_at, clock_context)]
        row = (packet, received_at, {**(clock_context or {}), **self._endpoints(peer[0])})
        now = media_time.CLOCK.now() if received_at is None else received_at

        if self._rtp_peer is not None:
            # The network endpoint is pinned for the call. An SSRC change from
            # that endpoint is accepted only as a contiguous stream restart.
            if peer[0] != self._rtp_peer[0]:
                self._rtp_candidate.clear()
                self._rtp_counts['rejected_foreign_source'] += 1
                return []
            if self._rtp_candidate:
                old_peer, old_seq, old_timestamp, old_samples, old_at, _ = self._rtp_candidate[-1]
                # Only the new stream's first packet may reset its timestamp
                # relative to the old SSRC; inside the probation each packet
                # must continue the last one exactly (review #992: 0/160/32000
                # was accepted).
                continuous = (peer == old_peer
                              and seq == (old_seq + 1) & 0xffff
                              and timestamp == (old_timestamp + old_samples) & 0xffffffff
                              and 0 <= now - old_at <= 1)
            else:
                previous = self._rtp_source_last
                continuous = (self._rtp_ssrc_requalify
                              or (previous is not None
                                  and seq == (previous[0] + 1) & 0xffff
                                  and timestamp == (previous[1] + previous[2]) & 0xffffffff))
            if not continuous:
                self._rtp_candidate.clear()
                self._rtp_counts['rejected_ssrc_restart'] += 1
                if not self._rtp_ssrc_requalify:
                    return []
                self._rtp_candidate.append((peer, seq, timestamp, len(packet) - 12, now, row))
                return []
            self._rtp_candidate.append(
                (peer, seq, timestamp, len(packet) - 12, now, row)
            )
            if len(self._rtp_candidate) < 3:
                return []
            self._rtp_peer = peer
            self._rtp_source_last = (seq, timestamp, len(packet) - 12)
            accepted = [item[5] for item in self._rtp_candidate]
            self._rtp_candidate.clear()
            return accepted

        if self._rtp_candidate:
            old_peer, old_seq, _old_timestamp, _old_samples, old_at, _ = self._rtp_candidate[-1]
            if peer != old_peer or seq != (old_seq + 1) & 0xffff or not 0 <= now-old_at <= 1:
                self._rtp_candidate.clear()
        self._rtp_candidate.append((peer, seq, timestamp, len(packet) - 12, now, row))
        if len(self._rtp_candidate) < 3:
            return []
        self._rtp_peer = peer
        self._send_addr = peer[0]
        last = self._rtp_candidate[-1]
        self._rtp_source_last = (last[1], last[2], last[3])
        accepted = [item[5] for item in self._rtp_candidate]
        self._rtp_candidate.clear()
        return accepted

    def _established_packet(self, addr, packet, received_at, clock_context):
        """A packet from the established stream cancels any incomplete SSRC candidate. Track only forward sequence
        progress so reordering or duplicates do not move the continuity anchor backward."""
        if self._rtp_candidate:
            self._rtp_candidate.clear()
        _, _, seq, timestamp, _ = RTP_HEADER.unpack_from(packet)
        previous = self._rtp_source_last
        if previous is None or 0 < ((seq - previous[0]) & 0xffff) < 0x8000:
            self._rtp_source_last = (seq, timestamp, len(packet) - 12)
            self._expect_next(seq, timestamp, packet[8:12], len(packet))
        return packet, received_at, {**(clock_context or {}), **self._endpoints(addr)}

    def _endpoints(self, addr) -> dict:
        """Where a packet from ``addr`` came from and where it arrived, as its record names them. Kept once our socket
        has its port: asking for that is a call to the kernel."""
        known = self._rtp_endpoints
        if known is not None and known[0] == addr:
            return known[1]
        ends = dict(source_address=addr[0], source_port=addr[1])
        try:
            local_addr = self._sock.getsockname()
            if isinstance(local_addr, tuple) and len(local_addr) >= 2:
                ends.update(local_address=local_addr[0], local_port=int(local_addr[1]))
        except (OSError, AttributeError):
            pass
        if ends.get("local_port"):
            self._rtp_endpoints = addr, ends
        return ends

    def _expect_next(self, sequence, timestamp, ssrc, size):
        """Note how the packet after this one begins when none is lost, late or double: almost every packet of a call."""
        sequence, timestamp = (sequence + 1) & 0xffff, (timestamp + size - 12) & 0xffffffff
        number = int.from_bytes(ssrc, "big")
        self._rtp_follows = (RTP_HEADER.pack(0x80, self._rtp_payload_type, sequence, timestamp, number), size,
                             ssrc, number, sequence, timestamp)

    def _only_a_modem(self) -> bool:
        """The call is past its start: an engine is chosen, and nothing else listens or records. Then a packet can go
        straight through (_next_packet, _plain_frame). What does not change with the engine is looked at once for
        each."""
        chain = self._v22
        engine = self.receiver if chain is None else getattr(chain, "engine", chain)
        if engine is None or self._capture is not None:
            return False
        watch = self.answered_voice_watch
        if watch is not None:
            if not watch.stopped:
                return False
            self.answered_voice_watch = None                    # it has heard a modem, or the call has its result
        if engine is self._plain_engine:                            # a V.90 that went on as V.34 takes the general way
            return self._plain_raw is None or getattr(engine, "_v34_fallback_engine", None) is None
        raw = self._raw_g711_receiver
        if (raw is not None and getattr(raw, "active", True) or getattr(chain, "kind", None) in ("v90", "v92")
                or type(engine).__name__.startswith("V90")):
            if (type(raw) is not _DynamicEngineRawG711Receiver or not raw.active or raw._pre_roll
                    or getattr(self.transmitter, "tx_g711", None) is None or chain is None
                    or getattr(engine, "_v34_fallback_engine", None) is not None):
                return False
            self._plain_raw = raw._engine.feed_g711, self.transmitter.tx_g711
        else:
            self._plain_raw = None
        v25 = self._v25_caller
        if (not (chain is None or getattr(chain, "connected", False)) or self.timing_trace is not None
                or self._tx_watchdog is not None or self.realtime.thread_timing or self._rtp_frame_samples != 160
                or getattr(self, "_dsp_capture_pending", False) or getattr(self, "_dsp_capture", None) is not None
                or self._rx_deaf_samples or self._negotiator is not None or self._v42_probe
                or v25 is not None and v25.state not in ("complete", "failed")
                or self._bell212_char_bits == 9 or type(chain).__name__ == "V23Modem"
                or self._plain_raw is None and (self._raw_g711_receiver is not None and chain is None
                                                or getattr(self.transmitter, "tx_g711", None) is not None)
                or self._pending_tx_mode is not None or self._guard_frames):
            return False
        self._plain_law = G711_LAWS[self._g711_codec]
        self._plain_holds = self._rtp_jitter_fixed is not None or getattr(chain, "kind", None) in ("v32", "v34", "v90")
        self._plain_measure, self._plain_alaw = self._plain_law.measurer(), self._g711_codec == "pcma"
        hears, sends = getattr(self.receiver, "_modem", self.receiver), getattr(self.transmitter, "_modem", None)
        self._plain_feed = hears.feed_pcm                   # without _V22Receiver and _V22Transmitter between
        self._plain_samples = self.transmitter.samples if sends is None else sends.tx_samples
        unheard = lambda deadline: None                     # noqa: E731
        self._plain_rx_deadline = getattr(hears, "set_rx_media_deadline", unheard)
        self._plain_tx_deadline = getattr(sends or self.transmitter, "set_tx_media_deadline", unheard)
        self._plain_deadlines = self._plain_raw is None and any(
            callable(getattr(engine, f"set_{way}_media_deadline", None)) for way in ("rx", "tx"))
        self._plain_reference = getattr(engine, "receive_dsp", None)
        # An engine that makes codewords in one step: a list of samples takes longer to make and read than V.22bis itself.
        can = callable(getattr(engine if chain is not None else self.transmitter, "tx_coded", None))
        self._plain_coded = (chain or self.transmitter).tx_coded if can and callable(
            getattr(chain or self.transmitter, "tx_coded", None)) else None
        # An engine that says when two packets may go through it in one step.
        self._plain_sends_two = getattr(engine, "sends_in_pairs", None) if self._plain_coded is not None else None
        self._plain_hears_two = getattr(engine, "hears_in_pairs", None) if self._plain_raw is None else None
        self._plain_carrier = engine if hasattr(engine, "connected") else chain
        self._plain_engine = engine                 # last: the sending thread goes by it, and needs all of the above
        return True

    @staticmethod
    def _packet_context(packet, arrival, **more):
        return dict(sequence=packet[2] << 8 | packet[3], timestamp=int.from_bytes(packet[4:8], "big"),
                    ssrc=int.from_bytes(packet[8:12], "big"), payload_samples=len(packet) - 12, received_at=arrival, **more)

    def next_two(self, first, second) -> bytes | None:
        """_next_packet for two that came one after the other, with their arrival times and where they came from; the
        engine gets both in one step. None, and nothing done: take them one at a time."""
        follows = self._rtp_follows
        if (follows is None or not self._only_a_modem() or self._plain_hears_two is None or self._rtp_buffer
                or self._plain_holds and self._rtp_jitter_samples or not self._plain_hears_two()):
            return None
        (packet, at, peer), (later, later_at, later_peer) = first, second
        _, size, ssrc, number, sequence, timestamp = follows
        after = (sequence + 1) & 0xffff, (timestamp + size - 12) & 0xffffffff
        if (size != 172 or not packet.startswith(follows[0]) or len(packet) != size or (peer, ssrc) != self._rtp_peer
                or not later.startswith(RTP_HEADER.pack(0x80, self._rtp_payload_type, *after, number))
                or len(later) != size or later_peer != peer):
            return None
        clock = media_time.CLOCK
        clock.observe(at, timestamp, number)
        out = self._next_packet(packet, clock.to_media(at), ssrc, number, sequence, timestamp, two=True)
        clock.observe(later_at, after[1], number)
        return out + self._next_packet(later, clock.to_media(later_at), ssrc, number, *after)

    def _next_packet(self, packet, arrival, ssrc, number, sequence, timestamp, two=False) -> bytes:
        """handle_rtp_packet for the packet that follows the last one, in a call that is past its start. The same work in
        one place: the steps of the general way took longer than the slow modulations themselves. ``two``: what it says
        can wait for the next packet, which is there (next_two)."""
        counts, size = self._rtp_counts, len(packet)
        samples = size - 12
        if self._rtp_candidate:
            self._rtp_candidate.clear()
        self._rtp_source_last = (sequence, timestamp, samples)
        after = (sequence + 1) & 0xffff, (timestamp + samples) & 0xffffffff          # as _expect_next
        self._rtp_follows = (RTP_HEADER.pack(0x80, self._rtp_payload_type, *after, number), size, ssrc, number, *after)
        now = media_time.CLOCK.now()
        if arrival is None:
            arrival = now
        previous = self._last_rx_timestamp
        if self._rtp_ssrc != number or previous is None or not 0 < (timestamp - previous) & 0xffffffff < 0x80000000:
            return self.handle_rtp_packet(packet, received_at=arrival)
        counts['received_packets'] += 1
        self._last_rtp_at = time.monotonic()
        self.call_measurements.note_packet(arrival, timestamp, number, samples)
        if self._rtp_jitter_fixed is None:
            self._rtp_hold.note(arrival, timestamp, number)
        hold, held, more = self._rtp_jitter_samples if self._plain_holds else 0, self._rtp_buffer, False
        if hold or held:
            self._rtp_latest = timestamp
            held[timestamp] = packet
            arrivals = self._rtp_arrivals
            arrivals[timestamp] = arrival
            if len(held) > counts['maximum_buffered_packets']:
                counts['maximum_buffered_packets'] = len(held)
            latest, timestamp = timestamp, (timestamp - hold) & 0xffffffff
            row = [(latest - back) & 0xffffffff for back in range(0, hold + 1, samples)] if len(held) > 1 else (timestamp,)
            if len(held) != len(row) or row[-1] != timestamp or not all(map(held.__contains__, row)):  # a loss, other sizes
                return self._drain_rtp(now if self._rtp_deadline_drain else None)
            packet, arrival = held.pop(timestamp), arrivals.pop(timestamp)
            self._rtp_trace_context.pop(timestamp, None)
            more = self._rtp_deadline_drain and now - arrivals[(timestamp + samples) & 0xffffffff] >= hold / 8000
        self._rx_arrival, deadline = arrival, arrival + hold / 8000
        if (timestamp - previous) & 0xffffffff != self._last_rx_payload_samples or len(packet) != size:
            self._rx_context = self._packet_context(packet, arrival, packet_release_monotonic=now,
                                                    packet_playout_deadline_monotonic=deadline, jitter_buffer_samples=hold)
            out = self._decode_rtp_packet(packet)
        else:
            self._rx_context = {}
            self._last_rx_timestamp, self._last_rx_payload_samples = timestamp, samples
            counts['decoded_packets'] += 1
            pcm, energy = self._plain_measure(packet[12:], self._plain_alaw)
            deadlines = [deadline]
            if more and samples == 160 and self._plain_hears_two is not None and self._plain_hears_two():
                second = held[(timestamp + samples) & 0xffffffff]
                if len(second) == size and not any(p.count(p[-1]) == samples for p in (packet[12:], second[12:])):
                    # Both are due, and neither is silence: the engine gets them in one step.
                    timestamp = (timestamp + samples) & 0xffffffff
                    del held[timestamp]
                    deadlines.append(arrivals.pop(timestamp) + hold / 8000)
                    later = arrivals.get((timestamp + samples) & 0xffffffff)
                    more = later is not None and now - later >= hold / 8000
                    self._rtp_trace_context.pop(timestamp, None)
                    self._last_rx_timestamp, both = timestamp, self._plain_measure(second[12:], self._plain_alaw)
                    counts['decoded_packets'] += 1
                    counts['deadline_released_packets'] += 1
                    self._rx_pcm_samples += samples
                    pcm, energy = pcm + both[0], energy + both[1]
            self._rx_pcm_sum_squares += energy
            self._rx_pcm_samples += samples
            self._last_pcm = pcm[-2 * samples:]
            if self._plain_deadlines and not self._plain_waits:         # it is for the first sample the engine gets
                self._plain_rx_deadline(deadline)
            data = self._v22 is not None and bool(self._plain_carrier.connected)
            if self._plain_raw is not None:
                with self._online_control.lock:
                    out = self._plain_raw[0](packet[12:], self._g711_codec, self._packet_context(
                        packet, arrival, packet_release_monotonic=now, packet_playout_deadline_monotonic=deadline,
                        jitter_buffer_samples=hold, pcm_source="packet"))
            elif two:
                self._plain_waits, out = pcm, b""
            else:
                if not data:
                    self._track_carrier()
                if self._plain_waits:
                    pcm, self._plain_waits = self._plain_waits + pcm, b""
                out = self._plain_feed(pcm)
            took = (media_time.CLOCK.now() - now) / len(deadlines)
            for deadline in deadlines:
                late = now - deadline
                self.realtime.add_all(self.realtime.RECEIVED, (
                    None if self._plain_raw is not None else late if late > 0. else 0., took), data)
        return out + self._drain_rtp(media_time.CLOCK.now()) if more else out

    def handle_rtp_datagram(self, addr, packet, received_at=None, clock_context=None):
        """Apply source admission before PCM/capture/decoder state is touched."""
        follows = self._rtp_follows
        if (follows is not None and packet.startswith(follows[0]) and len(packet) == follows[1]
                and (addr, follows[2]) == self._rtp_peer and self._only_a_modem()):
            return self._next_packet(packet, received_at, *follows[2:])
        output = b""
        for admitted, arrival, context in self.note_rtp_source(addr, packet, received_at, clock_context):
            output += self.handle_rtp_packet(admitted, received_at=arrival, clock_context=context)
        return output

    def _next_frame_samples(self, media_deadline: float | None = None) -> list[int]:
        self._last_raw_g711_payload = None
        if self._pending_tx_mode is not None and self.transmitter.pending() == 0:
            # The CONFIRM has been fully queued out of the transmitter; give
            # its last bit one more frame to finish, then switch.
            if self._tx_drain_done:
                if self._pending_tx_mode == MODE_BELL212:
                    self.transmitter = Bell212StreamTransmitter(self._tx_role)
                    # Silence lets the peer's Bell 212 receiver see a clean
                    # carrier onset. Staying on Bell 103 needs no guard --
                    # and must not have one: the Bell 103 receiver needs
                    # idle mark before a start bit, or it misses the byte.
                    self._guard_frames = TX_GUARD_FRAMES
                self._pending_tx_mode = None
                self._release_held()
            else:
                self._tx_drain_done = True
        if self._guard_frames > 0:
            self._guard_frames -= 1
            return [0] * self._rtp_frame_samples
        if media_deadline is not None:
            set_tx_media_deadline = getattr(self.transmitter, "set_tx_media_deadline", None)
            if set_tx_media_deadline is not None:
                set_tx_media_deadline(media_deadline)
        tx_g711 = getattr(self.transmitter, "tx_g711", None)
        if tx_g711 is not None:
            if getattr(self, '_online_control', None) is not None:
                if getattr(getattr(self, 'realtime', None), 'thread_timing', False):
                    payload = self._call_under_online_control_lock(
                        'tx_online_control', self._online_control, tx_g711,
                        self._rtp_frame_samples, self._g711_codec)
                else:
                    with self._online_control.lock:
                        payload = tx_g711(self._rtp_frame_samples, self._g711_codec)
            else:
                payload = tx_g711(self._rtp_frame_samples, self._g711_codec)
            if not isinstance(payload, (bytes, bytearray, memoryview)):
                raise TypeError("tx_g711() must return bytes-like G.711 codewords")
            payload = bytes(payload)
            if len(payload) != self._rtp_frame_samples:
                raise ValueError("tx_g711() must return one codeword per RTP sample")
            self._last_raw_g711_payload = payload
            samples = G711_LAWS[self._g711_codec].decode(payload)
        elif getattr(self, '_online_control', None) is not None:
            with self._online_control.lock:
                samples = self.transmitter.samples(self._rtp_frame_samples)
        else:
            samples = self.transmitter.samples(self._rtp_frame_samples)
        self._flush_held_terminal_bytes()
        return samples

    def _plain_frame(self, next_frame, last_packet_sent_at):
        """One frame of _send_loop in a call that is past its start (_only_a_modem). When it was sent; None: it could
        not be."""
        started = media_time.CLOCK.now()
        data = self._v22 is not None and bool(self._plain_carrier.connected)
        if self._plain_deadlines and not self._plain_ahead:        # it is for the next sample that is made
            self._plain_tx_deadline(next_frame)
        with self._online_control.lock:
            if self._plain_ahead:
                payload, self._plain_ahead = self._plain_ahead, b""
            elif self._plain_raw is not None:
                payload = self._plain_raw[1](160, self._g711_codec)
            elif self._plain_sends_two is not None and self._plain_sends_two():
                payload = self._plain_coded(320, self._plain_alaw)
                if payload is not None:
                    payload, self._plain_ahead = payload[:160], payload[160:]
            else:
                payload = None if self._plain_coded is None else self._plain_coded(160, self._plain_alaw)
            samples = self._plain_samples(160) if payload is None else None
        if self._held:
            self._flush_held_terminal_bytes()
        if payload is None:
            payload = self._plain_law.encode(samples)
        try:
            self._sock.sendto(RTP_HEADER.pack(0x80, self._rtp_payload_type, self._sequence, self._timestamp, self._ssrc)
                              + payload, self._send_addr)
        except OSError:
            return None
        sent_at = media_time.CLOCK.now()
        reference = self._plain_reference
        if reference is not None and reference.keeps_tx:
            reference.commit_tx(self._plain_law.decode(payload))
        late, age = started - next_frame, sent_at - next_frame
        self.realtime.add_all(self.realtime.SENT, (
            late if late > 0. else 0., age if age > 0. else 0.,
            None if last_packet_sent_at is None else sent_at - last_packet_sent_at if sent_at > last_packet_sent_at else 0.,
            (sent_at if reference is None else media_time.CLOCK.now()) - started), data)
        return sent_at

    def _send_loop(self) -> None:
        next_frame = media_time.CLOCK.now()
        last_packet_sent_at = None
        while not self._stop.is_set():
            if self._plain_ahead or self._plain_engine is not None and self._only_a_modem():
                last_packet_sent_at = self._plain_frame(next_frame, last_packet_sent_at)
                if last_packet_sent_at is None:
                    return
                next_frame = self._frame_sent(next_frame, PAUSE or self._stop.wait)
                continue
            started=media_time.CLOCK.now()
            tx_thread_started=(time.thread_time()
                               if getattr(getattr(self, 'realtime', None),
                                          'thread_timing', False) is True else None)
            trace = self.timing_trace
            stamps = [(started,time.thread_time())] if trace is not None else None
            phase = self._media_phase()
            data_phase = phase == "data"
            if self._tx_watchdog is not None:
                self._tx_active = (started,self._sequence,data_phase,'samples')
            linear = self._next_frame_samples(next_frame)
            if stamps is not None:stamps.append((media_time.CLOCK.now(),time.thread_time()))
            if self._tx_watchdog is not None:self._tx_active = (started,self._sequence,data_phase,'g711')
            raw_payload = self._last_raw_g711_payload
            payload = (raw_payload if raw_payload is not None else
                       G711_LAWS[self._g711_codec].encode(linear))
            if stamps is not None:stamps.append((media_time.CLOCK.now(),time.thread_time()))
            if self._tx_watchdog is not None:self._tx_active = (started,self._sequence,data_phase,'recording')
            capture = self._capture
            if capture is not None:
                capture.tx(struct.pack(f"<{len(linear)}h", *linear),
                    dict(sequence=self._sequence,timestamp=self._timestamp,
                         ssrc=self._ssrc,deadline=next_frame,
                         pcm_source=('raw_g711_codewords_decoded_for_capture'
                                     if raw_payload is not None else 'before_g711')))
            if stamps is not None:stamps.append((media_time.CLOCK.now(),time.thread_time()))
            if self._tx_watchdog is not None:self._tx_active = (started,self._sequence,data_phase,'send')
            header = RTP_HEADER.pack(0x80, self._rtp_payload_type, self._sequence, self._timestamp, self._ssrc)
            try:
                self._sock.sendto(header + payload, self._send_addr)
            except OSError:
                self._tx_active = None
                return
            sent_at = media_time.CLOCK.now()
            start_lateness = max(0., started - next_frame)
            send_lateness = max(0., sent_at - next_frame)
            packet_gap = (None if last_packet_sent_at is None else
                          max(0., sent_at - last_packet_sent_at))
            last_packet_sent_at = sent_at
            self.realtime.add('sender_start_lateness_seconds', start_lateness,
                              data=data_phase)
            self.realtime.add('sender_lateness_seconds', send_lateness,
                              data=data_phase)
            if packet_gap is not None:
                self.realtime.add('tx_packet_gap_seconds', packet_gap,
                                  data=data_phase)
                if self.timing_trace is not None:
                    self.timing_trace.threshold('tx_packet_gap', packet_gap,
                        dict(endpoint=self._endpoint_name(), phase=phase,
                             sequence=self._sequence, timestamp=self._timestamp,
                             deadline=next_frame, started=started,
                             sent_at=sent_at, packet_gap_seconds=packet_gap,
                             data=data_phase))
            if capture is not None:
                try:
                    local_addr = self._sock.getsockname()
                except (OSError, AttributeError):
                    local_addr = ("", 0)
                capture.rtp("tx", header + payload, dict(
                    sequence=self._sequence, timestamp=self._timestamp,
                    ssrc=self._ssrc,
                    pcm_sample_offset=self._sequence * self._rtp_frame_samples,
                    local_address=(local_addr[0] if isinstance(local_addr, tuple) else ""),
                    local_port=(int(local_addr[1]) if isinstance(local_addr, tuple) and len(local_addr) >= 2 else 0),
                    destination_address=self._send_addr[0],
                    destination_port=self._send_addr[1],
                    deadline=next_frame,
                    pcm_source=('raw_g711_codewords_decoded_for_capture'
                                if raw_payload is not None else 'before_g711')))
            if stamps is not None:stamps.append((media_time.CLOCK.now(),time.thread_time()))
            if self._tx_watchdog is not None:self._tx_active = (started,self._sequence,data_phase,'reference')
            engine=getattr(self._v22,'engine',None) or self._v22
            dsp=getattr(engine,'receive_dsp',None)
            if dsp is not None and dsp.keeps_tx:
                dsp.commit_tx(G711_LAWS[self._g711_codec].decode(payload))
            ended = media_time.CLOCK.now()
            self._tx_active = None
            self.realtime.add('tx_seconds',ended-started,data=data_phase)
            if tx_thread_started is not None:
                self.realtime.add('tx_thread_cpu_seconds',time.thread_time()-tx_thread_started,
                                  data=data_phase)
            if self.timing_trace is not None:
                stamps.append((ended,time.thread_time()))
                row = dict(sequence=self._sequence, timestamp=self._timestamp,
                           endpoint=self._endpoint_name(), phase=phase,
                           deadline=next_frame, started=started, sent_at=sent_at,
                           ended=ended, start_lateness_seconds=start_lateness,
                           send_lateness_seconds=send_lateness,
                           packet_gap_seconds=packet_gap, data=data_phase)
                names = ('samples','g711','recording','send','reference')
                row['stages_seconds'] = {name:stamps[i+1][0]-stamps[i][0]
                                         for i,name in enumerate(names)}
                row['stages_cpu_seconds'] = {name:stamps[i+1][1]-stamps[i][1]
                                             for i,name in enumerate(names)}
                row['engine_timing'] = getattr(self._v22,'_tx_timing',None)
                self.timing_trace.record('tx', row)
                self.timing_trace.threshold('tx_processing', ended-started, row)
                self.timing_trace.threshold('sender_late', send_lateness, row)
            next_frame = self._frame_sent(next_frame, self._stop.wait)

    def _frame_sent(self, next_frame, wait):
        """Wait until the next frame is due; when that is."""
        self._sequence = (self._sequence + 1) & 0xFFFF
        self._timestamp = (self._timestamp + self._rtp_frame_samples) & 0xFFFFFFFF
        next_frame += self._rtp_frame_seconds
        delay = next_frame - media_time.CLOCK.now()
        if delay > 0:
            wait(media_time.CLOCK.raw_delay(delay))
        elif -delay > TX_CATCH_UP_SECONDS:
            next_frame = media_time.CLOCK.now()           # a stall too long to make up: start the schedule afresh
        # else behind by less: send the next frame now and keep the schedule, so a frame that ran past the next
        # deadline (a long DSP step, the receive thread holding the interpreter) costs no time. Restarting the
        # schedule on every such frame lost that time for good: a lab host 2026-12-02, V.32 training sent 20.218 ms
        # per 20 ms frame on Windows, the far end padded the 1.1 % it was short, and our far echo moved 40 ms
        # every few seconds, out of the canceller.
        return next_frame


class AtDce:
    def __init__(
        self,
        dial: Callable[[str], bool | str | None] | None = None,
        answer: Callable[[], bool] | None = None,
        hangup: Callable[[], None] | None = None,
        supports_hardware_flow_control: bool = False,
        set_dte_baud: Callable[[int], bool] | None = None,
        get_dte_baud: Callable[[], int | None] | None = None,
        dte_baud_rates: tuple[int, ...] = (),
        set_dte_character_format: Callable[[int, int], bool] | None = None,
        dte_character_formats: tuple[int, ...] = (),
        dte_parity_values: tuple[int, ...] = (),
    ):
        self._dial = dial
        self._answer = answer
        self._hangup = hangup
        self.supports_hardware_flow_control = bool(supports_hardware_flow_control)
        self._set_dte_baud = set_dte_baud
        self._get_dte_baud = get_dte_baud
        self._dte_baud_rates = tuple(sorted(set(int(rate) for rate in dte_baud_rates if int(rate) > 0)))
        self._pending_dte_baud: int | None = None
        self._set_dte_character_format = set_dte_character_format
        self._dte_character_formats = tuple(sorted(set(dte_character_formats)))
        self._dte_parity_values = tuple(sorted(set(dte_parity_values)))
        self._port_character_format: tuple[int, int] | None = None      # what the port was last told
        self._resume_online: Callable[[], None] | None = None
        self._online_action = None
        self._v42_break_action: Callable[..., bool] | None = None
        self._software_test_loop_action: Callable[[bool], bool] | None = None
        self._local_digital_loop_action: Callable[[bool], bool] | None = None
        self.software_test_loop_state = "off"
        self.digital_test_loop_state = "off"
        self.digital_test_loop_bytes = 0
        self.online_return_pending = False
        self._input = bytearray()
        self._overflow = False
        self._notifications: SimpleQueue[bytes] = SimpleQueue()
        self._hung_up_here = False       # ATH ended the call, and its OK is all the terminal hears of that
        self._lock = threading.RLock()
        self._answering = False
        self._auto_answer_pending = False
        # Set by the call layer when it will announce CONNECT itself once
        # modulation negotiation finishes (so the result can carry the
        # negotiated speed) instead of AtDce announcing it on answer.
        self.defer_connect = False
        self.connect_speed = 300
        self.connect_suffix = ""  # e.g. "/LAPM" when error control is up
        # What \N resets to (ATZ). 1 = the lab's own ARQ framing, which only
        # works between two lab modems; real-modem line modes set this to 0
        # (raw) so no lab ARQ frames are sent to, and no real data is
        # discarded from, a real peer. See default_error_control_for().
        self.default_error_control = 3 if os.environ.get("EL_MODEM_FACTORY_NATIVE") == "1" else 1
        # What %E resets to. Every AtDce has to know it, not only the one main() makes: the settings file is read into
        # a fresh one (config_file.profile_snapshot), and what the file does not name comes from there. In the product
        # it is one value for every process and modem: dsp.auto_rate (V34_AUTO_RATE) is a setting of one modem.
        self.default_auto_rate = 2 if "1" in (os.environ.get("EL_MODEM_FACTORY_NATIVE"),
                                              os.environ.get("V34_AUTO_RATE")) else 0
        self.profile_path: str | None = None        # where &W keeps the stored profiles (JSON); None = in memory only
        self.profiles: dict[int, dict] = {}
        # Non-volatile memory. Without a backend, --profile-file's JSON (the old layout); with one (el-modem.toml,
        # config_nvram.TomlNvram) &W/&Z/&Y go through it and ATZ rereads it. &Y picks the profile power-up and a
        # bare ATZ load.
        self.nvram = None
        self.power_up_profile = 0
        # Call diagnostics for ATI6/ATI11 and configuration for ATI10, filled in by the call layer.
        self.connect_modulation = ""
        self.link_stats: Callable[[], dict] | None = None
        self.config_lines: list[str] = []
        self.last_call: dict | None = None
        # This call's V.34 start-up failed to train with a far end that offered other modulations (diagnostics only:
        # nothing carries into the next call, which always negotiates from the full configured menu).
        self.call_fallback: dict | None = None
        self.terminal_kind = "PTY"                      # shown by ATI4: PTY, TCP or COM (any serial port)
        self.net_defaults: dict[int, str] = {}         # seeded from the command line / environment by run_pty
        self.on_network_change: Callable[[], None] | None = None
        self.stored_numbers: dict[int, str] = {}        # AT&Zn=<number>; dial with ATDSn
        self.last_dialed = ""                           # ATDL redials it
        self.calling_tone_once = False                 # `^` dial modifier: V.25 calling tone, this attempt only
        self.caller_id: dict | None = None             # last incoming call's caller ID (ATI15)
        self._call: dict | None = None
        self.auto_answered = False                      # the call was answered by S0, not by a typed ATA
        self._direction = ""
        self._number = ""
        self.extended_settings = {}
        self._factory_reset()

    def at_factory(self) -> "AtDce":
        """Another modem object at the factory settings of this one. Some depend on the port (+IFC, and which stored
        +ICF is one), so what reads or saves settings for a modem has to ask that modem."""
        other = AtDce(supports_hardware_flow_control=self.supports_hardware_flow_control,
                      dte_baud_rates=self._dte_baud_rates, dte_character_formats=self._dte_character_formats,
                      dte_parity_values=self._dte_parity_values)
        other.default_error_control = self.default_error_control
        other.default_auto_rate = self.default_auto_rate
        other._factory_reset()
        return other

    def _factory_reset(self) -> None:
        # ATZ without a saved profile and AT&F restore the same modulation
        # settings as power-up; _load_profile applies stored settings next.
        self.ms = ({"mod": "V34", "auto": 1, "min": 300, "max": 33600}
                   if os.environ.get("EL_MODEM_FACTORY_NATIVE") == "1" else
                   {"mod": "V32B", "auto": 1, "min": 300, "max": 14400})
        self.extended_settings = {}
        self.net = {r: self.net_defaults.get(r, NET_DEFAULTS.get(r, "")) for r in NET_REGISTERS}
        self.echo = True
        self.quiet = False
        self.verbose = True
        self.result_mode = 4
        self.registers = {
            0: 0, 1: 0, 2: 43, 3: 13, 4: 10, 5: 8, 6: 2, 7: 60, 8: 2, 9: 6, 10: 14, 11: 70, 12: 50, 19: 0, 25: 5,
            32: 17, 33: 19, 36: 7, 37: 0,
        }
        self.online = False
        self.outgoing_pending = False
        self.answered_voice_watch = None    # AnsweredCallVoiceWatch of the answered outgoing call, until its result
        self.calling_tone_once = False
        self.online_return_pending = False
        self.incoming_ringing = False
        # ATH1: off hook while idle (busy-out). New calls get a busy signal until ATH0.
        self.busy_out = False
        self.ring_count = 0
        # RI is asserted for one ring burst after each ring, as a modem's RI
        # pin follows the ringing voltage rather than the whole incoming call.
        self._ri_until = 0.0
        self._answering = False
        self._auto_answer_pending = False
        self.carrier_detect = 1
        # USR &A: how much the CONNECT result says (with X1-X4). &A0 the rate only; &A1 adds /ARQ under error
        # control; &A2 also the modulation (V32, V34, V90, V92); &A3, the USR default, also the protocol
        # (LAPM, MNP) and compression (V42BIS): CONNECT 26400/ARQ/V34/LAPM.
        self.arq_results = 3
        self.dtr_behavior = 2
        # &S0: DSR on whenever the modem is ready (Hayes default); &S1: DSR
        # on only while a call is being set up or is connected.
        self.dsr_mode = 0
        self.flow_control = 3
        self.break_control = 5
        self.icf = (3, 3)  # V.250 recommended 8N1 default
        # Project extensions for preliminary Bell 212A async DTE framing:
        # 9/10 = 7/8 data bits without parity; 11/12 = 8 data + parity +
        # one/two stop bits. +BPAR chooses the parity type for 11/12.
        self.bell212_char_bits = 10
        self.bell212_parity = "E"
        # Hayes &L: 0=switched line; 1=two-wire leased line. The media path
        # still has to be established by the host (e.g. SIP/IAX); this selects
        # Bell 212A's role-led startup once that audio circuit is present.
        self.bell212_line_type = 0
        # Hayes &G: national V.22/V.22bis guard-tone option (0 off, 1 550 Hz,
        # 2 1800 Hz). The engine applies it only in high-channel answer mode.
        self.guard_tone = 0
        # Project extension: the V.23 75-baud backward channel is optional.
        # When disabled, the answerer continues to transmit idle mark.
        self.v23_backward_channel = True
        # Software-loop endpoint role: 0=caller (forward DTE TX),
        # 1=answerer (75-baud backward DTE TX).
        self.v23_software_loop_role = 0
        # V.250 +CLIP defaults off; the last incoming identity remains
        # available through ATI15 whether or not unsolicited reports are on.
        self.clip_enabled = False
        # USR #CID: caller ID to the terminal between the first and second RING. 0 off (the USR default),
        # 1 formatted (DATE/TIME/NMBR/NAME), 2 unformatted (the caller ID message in hex), 3 formatted without NAME.
        self.cid_mode = 0
        # Project extension: allow a legacy peer that ignores XID to establish
        # LAPM with defaults, or require the XID exchange to complete.
        self.v42_xid_fallback = os.environ.get("V42_XID_FALLBACK", "1") != "0"
        # V.250 +IFC: DCE_by_DTE controls modem-to-terminal delivery;
        # DTE_by_DCE controls terminal-to-modem transmission. Use the
        # standard RTS/CTS default only where the endpoint exposes both lines.
        self.ifc = (2, 2) if self.supports_hardware_flow_control else (0, 0)
        self.ifc_dte_paused = False
        # \N error-control mode: 0 disables the lab's simplified ARQ layer
        # (raw Bell 103 passthrough, as before); 1 (default) enables it.
        # NOTE: this is NOT real ITU-T V.42/LAPM -- see lapm_lite.py's
        # module docstring. It does not negotiate error control with real
        # hardware modems, and it does not yet make this modem
        # tolerant of real RTP packet loss: dropping audio samples can
        # desync the Bell 103 demodulator's bit timing badly enough that
        # CRC/retransmission above it cannot recover a clean byte stream
        # (see test_rtp_gap_fill_prevents_permanent_receiver_desync and
        # test_arq_layer_round_trips_byte_exact_over_live_audio_path in
        # test_modem_dce.py). What it does provide: CRC-checked framing
        # and automatic retransmission over an otherwise-clean channel,
        # and (via handle_rtp_packet's timestamp-gap silence fill plus a
        # receiver watchdog) the receiver no longer wedges permanently
        # after a single lost packet the way it used to.
        self.error_control = self.default_error_control
        self.compression = 0            # %C: V.42bis off by default (ARQ/FEC matter more than compression on VoIP)
        self.auto_rate_mode = self.default_auto_rate

    def software_flow_control_enabled(self) -> bool:
        """&K2/4/5/6 select (some variant of) XON/XOFF software flow
        control. On a bare Linux PTY there are no hardware modem-control
        lines (TIOCMGET/TIOCMSET both fail with ENOTTY on master and slave
        alike -- confirmed experimentally), so &K1/3 (RTS/CTS) are accepted
        without error for terminal-program compatibility but have no
        enforceable effect there. The driver and COM backends drive real
        CTS/RTS lines, so &K1/3 are enforceable on those backends."""
        return self.flow_control in (2, 4, 5, 6)

    def dte_flow_control_enabled(self) -> bool:
        """Whether +IFC's second field lets the DCE throttle DTE-to-DCE input."""
        return self.ifc[1] == 1

    def _normalize_stored_settings(self) -> None:
        """Discard stored DTE options unsupported by this modem endpoint."""
        try:
            icf = tuple(int(value) for value in self.icf)
        except (TypeError, ValueError):
            icf = (3, 3)
        formats = self._dte_character_formats or (3,)
        parities = self._dte_parity_values or (3,)
        valid_icf = (len(icf) == 2 and icf[0] in formats and icf[1] in (0, 1, 2, 3)
                     and (icf[0] not in (2, 5) or icf[1] in parities))
        self.icf = icf if valid_icf else (3, 3)
        fallback = (2, 2) if self.supports_hardware_flow_control else (0, 0)
        try:
            values = tuple(int(value) for value in self.ifc)
        except (TypeError, ValueError):
            values = fallback
        if len(values) != 2:
            values = fallback
        first = (0, 1, 2, 3) if self.supports_hardware_flow_control else (0, 1, 3)
        second = (0, 1, 2) if self.supports_hardware_flow_control else (0, 1)
        self.ifc = (values[0] if values[0] in first else fallback[0],
                    values[1] if values[1] in second else fallback[1])
        try:
            char_bits = int(self.bell212_char_bits)
        except (TypeError, ValueError):
            char_bits = 10
        self.bell212_char_bits = char_bits if char_bits in (9, 10, 11, 12) else 10
        parity = str(getattr(self, "bell212_parity", "E")).upper()
        self.bell212_parity = parity if parity in ("E", "O", "M", "S") else "E"
        try:
            line_type = int(getattr(self, "bell212_line_type", 0))
        except (TypeError, ValueError):
            line_type = 0
        self.bell212_line_type = line_type if line_type in (0, 1) else 0
        try:
            guard_tone = int(self.guard_tone)
        except (TypeError, ValueError):
            guard_tone = 0
        self.guard_tone = guard_tone if guard_tone in (0, 1, 2) else 0
        try:
            break_control = int(getattr(self, "break_control", 5))
        except (TypeError, ValueError):
            break_control = 5
        self.break_control = break_control if break_control in range(6) else 5
        self.v42_xid_fallback = bool(self.v42_xid_fallback)
        self.v23_backward_channel = bool(self.v23_backward_channel)
        try:
            loop_role = int(self.v23_software_loop_role)
        except (TypeError, ValueError):
            loop_role = 0
        self.v23_software_loop_role = loop_role if loop_role in (0, 1) else 0
        self.clip_enabled = bool(getattr(self, "clip_enabled", False))

    def filter_ifc_input(self, data: bytes) -> bytes:
        """Apply DTE XON/XOFF for +IFC's DCE-output direction.

        The first +IFC field selects whether the DTE can pause data flowing
        from the DCE to the DTE. These control bytes arrive as input from the
        DTE, but govern the opposite direction's output queue.
        """
        mode = self.ifc[0]
        if mode not in (1, 3):
            return data
        out = bytearray()
        for value in data:
            if value == XOFF:
                self.ifc_dte_paused = True
                if mode == 3:
                    out.append(value)
            elif value == XON:
                self.ifc_dte_paused = False
                if mode == 3:
                    out.append(value)
            else:
                out.append(value)
        return bytes(out)

    def connect_result_text(self) -> str:
        """ATX0 reports a bare CONNECT (classic "blind dial" behavior); X1-X4 append the negotiated line speed
        (300 for Bell 103, 1200 for Bell 212A), and USR &A decides what follows it:

            &A0  CONNECT 26400
            &A1  CONNECT 26400/ARQ                      /ARQ only under error control
            &A2  CONNECT 26400/ARQ/V34                  plus the modulation, where USR had a token
            &A3  CONNECT 26400/ARQ/V34/LAPM[/V42BIS]    plus protocol and compression (the USR default)

        USR's modulation tokens were V32 (also V.32bis), V34, V90 and V92; V.22bis and the FSK modes had none, so
        a 2400 bps call is CONNECT 2400/ARQ/LAPM. A link that is not one of these (the software audio loop) keeps
        its own suffix."""
        if self.result_mode == 0:
            return "CONNECT"
        suffix = self.connect_suffix or ""
        protocol = [part for part in suffix.split("/") if part]
        if protocol and not set(protocol) <= {"LAPM", "MNP", "V42BIS"}:
            return f"CONNECT {self.connect_speed}{suffix}"
        level = self.arq_results
        parts = [str(self.connect_speed)]
        error_control = any(p in ("LAPM", "MNP") for p in protocol)
        if level >= 1 and error_control:
            parts.append("ARQ")
        if level >= 2:
            token = usr_modulation_token(self.connect_modulation)
            if token:
                parts.append(token)
        if level >= 3:
            parts.extend(protocol)
        return "CONNECT " + "/".join(parts)

    def busy_detect_enabled(self) -> bool:
        """ATX3/X4 enable busy-cadence detection; X0-X2 are "blind dial"
        modes that do not report BUSY (a real USR modem would instead just
        keep waiting and eventually report NO CARRIER/timeout)."""
        return self.result_mode in (3, 4)

    def dialtone_detect_enabled(self) -> bool:
        """ATX2/X4 report NO DIALTONE; X0/X1/X3 do not look for a dial tone, so a missing line shows as NO CARRIER."""
        return self.result_mode in (2, 4)

    def filter_call_result(self, result: str) -> str:
        """Apply the ATX level: results the level does not report become NO CARRIER (X0/X1: neither BUSY nor
        NO DIALTONE; X2: NO DIALTONE only; X3: BUSY only; X4: both)."""
        if result == "BUSY" and not self.busy_detect_enabled():
            return "NO CARRIER"
        if result == "NO DIALTONE" and not self.dialtone_detect_enabled():
            return "NO CARRIER"
        return result

    def feed(self, data: bytes) -> bytes:
        with self._lock:
            return self._feed(data)

    # Questions, and what only changes how results are shown.
    RELEASE_COMMANDS = re.compile(r"AT(?:\s|[EQVX][0-9]?|I[0-9]*|S[0-9]+\?|&V[0-9]?)*|AT\+[A-Z0-9]+(?:\?|=\?)")

    def feed_during_release(self, data: bytes) -> tuple[bytes, bytes]:
        """feed() for the seconds after ATH while LAPM's release still uses the call.

        Harmless commands are answered. The first line that could disturb the call (a new ATD, a setting) waits
        with everything after it: returns (output, the input to feed() once the release has ended)."""
        with self._lock:
            output = bytearray()
            for index, value in enumerate(data):
                if value in (self.registers[3], 10) and not self._overflow:
                    line = bytes(self._input).decode("ascii", "ignore").strip().upper()
                    if line.startswith("AT") and not self.RELEASE_COMMANDS.fullmatch(line):
                        return bytes(output), bytes(data[index:])     # the line stays typed; its CR runs it later
                output.extend(self._feed(bytes((value,))))
            return bytes(output), b""

    # Questions only. A setting could hide the CONNECT (ATQ1), and then what is typed next goes out as data.
    TRAINING_COMMANDS = re.compile(r"AT(?:\s|I[0-9]*|S[0-9]+\?|&V[0-9]?)*|AT\+[A-Z0-9]+(?:\?|=\?)|AT\s*H0?")

    def feed_while_training(self, data: bytes) -> bytes:
        """feed() from the moment S0 answers a call until CONNECT. No typed command waits for it, so no key aborts it.

        Questions are answered and ATH hangs up. ATA gets the result that is coming anyway."""
        def execute(line: str) -> bytes:
            text = line.upper()
            if not text.startswith("AT") or self.TRAINING_COMMANDS.fullmatch(text):
                return self._execute(line)
            return b"" if re.fullmatch(r"AT\s*A", text) else self._result("ERROR")
        with self._lock:
            return self._feed(data, execute)

    def discard_input(self, *, to_line_end: bool = False) -> None:
        """Forget the command being typed; ``to_line_end``: and what is still to come of it, which gets ERROR."""
        with self._lock:
            self._input.clear()
            self._overflow = to_line_end

    def first_line(self, data: bytes) -> tuple[bytes, bytes]:
        """(the first command line with its terminator, the rest)."""
        end = next((index + 1 for index, value in enumerate(data) if value in (self.registers[3], 10)), len(data))
        return data[:end], data[end:]

    def _feed(self, data: bytes, execute: Callable[[str], bytes] | None = None) -> bytes:
        output = bytearray()
        for value in data:
            if self.echo:
                output.append(value)
            if value in (self.registers[3], 10):
                line = bytes(self._input).decode("ascii", "ignore").strip()
                self._input.clear()
                if self._overflow:
                    output.extend(self._result("ERROR"))
                elif line:
                    output.extend((execute or self._execute)(line))
                self._overflow = False
            elif value == self.registers[5]:
                if self._input:
                    self._input.pop()
            elif value >= 32:
                if len(self._input) < MAX_COMMAND_BYTES:
                    self._input.append(value)
                else:
                    self._overflow = True
        return bytes(output)

    def take_notifications(self) -> bytes:
        output = bytearray()
        while not self._notifications.empty():
            output.extend(self._notifications.get_nowait())
        return bytes(output)

    def take_pending_dte_baud(self) -> int | None:
        """Return a requested +IPR change after its result is sent at old speed."""
        rate = self._pending_dte_baud
        self._pending_dte_baud = None
        return rate

    def take_pending_dte_character_format(self) -> tuple[int, int] | None:
        """The framing the port has to change to, once the result is queued with the old one; None if it has it.
        +ICF changes by the command, but also by ATZ, AT&F and a change of the settings file."""
        if self._set_dte_character_format is None or self.icf == self._port_character_format:
            return None
        self._port_character_format = self.icf
        return self.icf

    RING_BURST_S = 2.0

    def ring_indicator(self, now: float | None = None) -> bool:
        """RI: on for one ring burst after each ring of an incoming call."""
        now = time.monotonic() if now is None else now
        return bool(self.incoming_ringing and now < self._ri_until)

    def dsr_ready(self) -> bool:
        """DSR per &S: always on (&S0), or only while a call is being set up
        or is connected (&S1)."""
        if self.dsr_mode == 0:
            return True
        return bool(self.online or self.outgoing_pending or self._answering)

    def notify_incoming_ring(self) -> None:
        with self._lock:
            self._ri_until = time.monotonic() + self.RING_BURST_S
            self._hung_up_here = False
            self.incoming_ringing = True
            self.ring_count = min(255, self.ring_count + 1)
            self.registers[1] = self.ring_count
            self._notifications.put(self._result("RING"))
            if self.ring_count == 1 and self.clip_enabled:
                indication = self._clip_indication()
                if indication:
                    self._notifications.put(indication)
            if self.ring_count == 1 and self.cid_mode:
                self._notifications.put(self._usr_caller_id())
            auto_answer_rings = self.registers[0]
            if (
                auto_answer_rings
                and self.ring_count >= auto_answer_rings
                and not self._answering
                and not self._auto_answer_pending
            ):
                self._auto_answer_pending = True
                threading.Thread(target=self._answer_automatically, daemon=True).start()

    @staticmethod
    def _clip_quote(value: object, limit: int = 40) -> str:
        """Bound and quote SIP identity text before exposing it as an AT result."""
        text = str(value or "").encode("ascii", "ignore").decode("ascii")
        text = "".join(ch for ch in text if 32 <= ord(ch) < 127)
        return text[:limit].replace("\\", "\\\\").replace('"', '\\"')

    def _clip_indication(self) -> bytes:
        caller = self.caller_id or {}
        if caller.get("presentation") == "restricted":
            number, name, number_type, validity = "", "", 128, 1
        else:
            raw_number = self._clip_quote(caller.get("number"))
            international = raw_number.startswith("+")
            number = raw_number[1:] if international else raw_number
            name = self._clip_quote(caller.get("name"))
            number_type = 145 if international else 129
            validity = 0 if number else 2
        # V.250's optional subaddress fields are empty; alpha and validity
        # fields distinguish a withheld identity from unavailable caller ID.
        return self._line(f'+CLIP: "{number}",{number_type},,,"{name}",{validity}')

    def _usr_cid_fields(self) -> tuple[str, str, str, str]:
        """Date, time, number and name as a USR modem reported them: PRIVATE for a withheld identity and
        OUT OF AREA when no caller ID arrived, in place of both number and name."""
        caller = self.caller_id or {}
        lt = time.localtime(caller.get("wall") or time.time())
        if caller.get("presentation") == "restricted":
            number = name = "PRIVATE"
        else:
            number = self._clip_quote(caller.get("number"), 20) or "OUT OF AREA"
            name = self._clip_quote(caller.get("name"), 15) or ("OUT OF AREA" if number == "OUT OF AREA" else "")
        return time.strftime("%m%d", lt), time.strftime("%H%M", lt), number, name

    def _usr_caller_id(self) -> bytes:
        """The #CID report for this call: formatted tag/value lines (#CID=1, or without NAME at #CID=3), or the
        caller ID message itself in hex (#CID=2), built as the Bell 202 MDMF message a line would carry."""
        date, clock, number, name = self._usr_cid_fields()
        if self.cid_mode == 2:
            def parameter(kind: int, text: str) -> bytes:
                data = text.encode("ascii", "ignore")[:255]
                return bytes((kind, len(data))) + data
            caller = self.caller_id or {}
            body = parameter(0x01, date + clock)
            if number in ("PRIVATE", "OUT OF AREA"):
                reason = "P" if number == "PRIVATE" else "O"
                body += parameter(0x04, reason) + parameter(0x08, reason)
            else:
                body += parameter(0x02, number)
                if name and name != "OUT OF AREA":
                    body += parameter(0x07, name)
            message = bytes((0x80, len(body))) + body
            message += bytes(((-sum(message)) & 0xFF,))
            return self._line("MESG = " + message.hex().upper()) + b"\r\n"
        lines = [f"DATE = {date}", f"TIME = {clock}", f"NMBR = {number}"]
        if self.cid_mode != 3 and name:
            lines.append(f"NAME = {name}")
        # As on a Courier: the tag/value lines back to back, then the line end before the next RING.
        return b"".join(self._line(line) for line in lines) + b"\r\n"

    def begin_incoming_call(self, caller: dict | None = None) -> None:
        with self._lock:
            identity = dict(caller or {})
            raw_number = str(identity.get("number", "")).strip().lower()
            restricted = (identity.get("presentation") == "restricted"
                          or raw_number in ("anonymous", "restricted", "unavailable"))
            if restricted:
                identity.update(number="", name="", presentation="restricted")
            self.caller_id = dict(identity, wall=time.time())
            self._hung_up_here = False
            self.incoming_ringing = True
            self.ring_count = 0
            self.registers[1] = 0

    def attach_call_control(
        self,
        answer: Callable[[], bool | None],
        hangup: Callable[[], None],
    ) -> None:
        with self._lock:
            self._answer = answer
            self._hangup = hangup

    def attach_dial(self, dial: Callable[[str], bool | str | None]) -> None:
        with self._lock:
            self._dial = dial

    def attach_resume_online(self, resume: Callable[[], None]) -> None:
        with self._lock:
            self._resume_online = resume

    def attach_online_control(self, action):
        with self._lock:
            self._online_action = action

    def attach_v42_break_action(self, action: Callable[..., bool]) -> None:
        with self._lock:
            self._v42_break_action = action

    def request_v42_break(self, *, length_ms: int | None = None,
                          destructive: bool = False, expedited: bool = False) -> bool:
        action = self._v42_break_action
        if action is None or not self.online:
            return False
        return bool(action(length_ms=length_ms, destructive=destructive,
                           expedited=expedited))

    def attach_software_test_loop(self, action: Callable[[bool], bool]) -> None:
        """Attach the explicitly software-only diagnostic audio-loop control."""
        with self._lock:
            self._software_test_loop_action = action

    def attach_local_digital_loop(self, action: Callable[[bool], bool]) -> None:
        """Attach Hayes &T3's local DTE loop; this is not a V.54 line loop."""
        with self._lock:
            self._local_digital_loop_action = action

    def enter_online_command_mode(self) -> bool:
        """Return the DTE to command mode without releasing the active call."""
        with self._lock:
            if not self.online or self.online_return_pending:
                return False
            self._notifications.put(self._result("OK"))
            return True

    def finish_online_control(self, speed, suffix):
        with self._lock:
            self.online_return_pending = False
            self.connect_speed, self.connect_suffix = speed, suffix
            if self._resume_online is not None:
                self._resume_online()
            if self._call is not None:
                self._call.update(speed=speed, suffix=suffix)
            self._notifications.put(self._result('CONNECT'))

    def _drop_no_carrier(self) -> None:
        """A NO CARRIER the terminal has not been sent yet: the OK of its ATH takes its place."""
        for _ in range(self._notifications.qsize()):
            waiting = self._notifications.get_nowait()
            if waiting != self._result("NO CARRIER"):
                self._notifications.put(waiting)

    def hang_up_for_terminal(self) -> None:
        """The dashboard hangs up: the terminal typed no ATH and gets NO CARRIER, once."""
        with self._lock:
            self._execute("ATH0")
            ended_here, self._hung_up_here = self._hung_up_here, False
            self.notify_call_progress("NO CARRIER")
            self._hung_up_here = ended_here

    def notify_call_progress(self, result: str) -> None:
        result = result.upper()
        if result not in CALL_RESULTS:
            raise ValueError(f"unsupported call progress result: {result}")
        with self._lock:
            # ATX0-X2 are "blind dial" modes for BUSY (a real modem would not recognise the busy cadence and
            # would report NO CARRIER); NO DIALTONE needs X2 or X4.
            result = self.filter_call_result(result)
            if result != "RING":
                watch, self.answered_voice_watch = self.answered_voice_watch, None
                if watch is not None:
                    watch.stop()
                    if result == "NO CARRIER" and watch.voice:
                        # Answered by speech and no modem answer signal ever heard (AnsweredCallVoiceWatch).
                        print("[modem] the far end answered with a voice, no modem answer signal: VOICE",
                              file=sys.stderr, flush=True)
                        result = "VOICE"
            if result in ("RING", "CONNECT"):
                self._hung_up_here = False
            if not self._hung_up_here:                  # else the far end hung up while LAPM's release went on
                self._notifications.put(self._result(result))
            if result == "RING":
                return
            self.outgoing_pending = False
            self.online_return_pending = False
            if result == "CONNECT":
                self.online = True
                self._call = {"start": time.monotonic(), "wall": time.time(), "speed": self.connect_speed,
                              "suffix": self.connect_suffix, "modulation": self.connect_modulation,
                              "direction": self._direction, "number": self._number,
                              "dte_rx_dropped": 0}
            else:
                self.online = False
                self.incoming_ringing = False
                self._answering = False
                self.call_ended(result)

    def _answer_incoming(self) -> bool | None:
        with self._lock:
            if self._answering:
                return None                             # S0 was first: its result is this command's too
            if not self.incoming_ringing or self._answer is None:
                return False
            self._answering, self.auto_answered = True, False
            answer = self._answer
        return self._finish_answer(answer)

    def _answer_automatically(self) -> None:
        with self._lock:
            self._auto_answer_pending = False
            if not self.incoming_ringing or self._answer is None or self._answering:
                return
            self._answering = self.auto_answered = True
            answer = self._answer
        self._finish_answer(answer)

    def _finish_answer(self, answer: Callable[[], bool | None]) -> bool | None:
        """None: answered, and the far end has yet to confirm it. complete_answer() or a call result follows."""
        self._direction, self._number = "answer", ""
        try:
            answered = answer()
        except (OSError, TimeoutError):
            answered = False
        if answered is None:
            return None
        with self._lock:
            if answered:
                return self.complete_answer()
            self._answering = False
            return False

    def complete_answer(self) -> bool:
        """The incoming call is up; False if it was given up while the far end's confirmation was awaited."""
        with self._lock:
            if not self._answering:
                return False
            self._answering = False
            self.incoming_ringing = False
            self.online = True
            if not self.defer_connect:
                self._notifications.put(self._result("CONNECT"))
            return True

    def _result(self, code: str) -> bytes:
        if self.quiet:
            return b""
        numeric = {
            "OK": "0",
            "CONNECT": "1",
            "RING": "2",
            "NO CARRIER": "3",
            "ERROR": "4",
            "NO DIALTONE": "6",
            "BUSY": "7",
            "NO ANSWER": "8",
            "VOICE": "10",
        }
        if code == "CONNECT":
            if self.verbose:
                text = self.connect_result_text()
            elif self.result_mode == 0:
                text = numeric["CONNECT"]
            else:
                text = str(NUMERIC_CONNECT_CODES.get(self.connect_speed, 1))
        else:
            text = code if self.verbose else numeric.get(code, "4")
        return self._line(text) + bytes((self.registers[3], self.registers[4]))

    PROFILE_FIELDS = ("echo", "quiet", "verbose", "result_mode", "arq_results", "dtr_behavior", "dsr_mode", "flow_control", "break_control", "ifc", "icf", "error_control",
                      "compression", "carrier_detect", "auto_rate_mode", "bell212_char_bits", "bell212_parity", "bell212_line_type", "guard_tone", "v42_xid_fallback",
                      "v23_backward_channel", "v23_software_loop_role", "clip_enabled", "cid_mode")

    def _profile_snapshot(self) -> dict:
        snap = {name: getattr(self, name) for name in self.PROFILE_FIELDS}
        snap["registers"] = dict(self.registers)
        snap["extended_settings"] = dict(self.extended_settings)
        snap["ms"] = dict(self.ms)
        snap["net"] = {str(k): v for k, v in self.net.items()}
        return snap

    def load_profiles(self, path: str | None) -> None:
        """Remember where stored profiles live and load profile 0 now (power-up behaviour)."""
        self.profile_path = path
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                if "profiles" in data:
                    self.profiles = {int(k): v for k, v in data["profiles"].items()}
                    self.stored_numbers = {int(k): v for k, v in data.get("numbers", {}).items()}
                    self.power_up_profile = 1 if data.get("power_up") == 1 else 0
                else:                                                  # first layout: profiles only
                    self.profiles = {int(k): v for k, v in data.items()}
            except (OSError, ValueError):
                self.profiles = {}
        self._load_profile(self.power_up_profile)

    def attach_nvram(self, nvram) -> None:
        """Use a non-volatile memory backend (load(), save(profiles, numbers, power_up, changed)) and power up."""
        self.nvram = nvram
        nvram.factory = self.at_factory
        self.profiles, self.stored_numbers, self.power_up_profile = nvram.load()
        self._load_profile(self.power_up_profile)

    def _store_profile(self, n: int) -> None:
        previous = self.profiles.get(n)
        self.profiles[n] = self._profile_snapshot()
        try:
            self._save_nvram(("profile", n))
        except ValueError:
            if previous is None: self.profiles.pop(n, None)
            else: self.profiles[n] = previous
            raise

    def _save_nvram(self, changed=("numbers",)) -> None:
        """The modem's non-volatile memory: stored profiles and stored phone numbers (a JSON file when --profile-file,
        el-modem.toml through self.nvram). ``changed`` says what this save is for: ("profile", n), ("numbers",) or
        ("power_up",); a backend that merges with other writers uses it to touch only that part."""
        if self.nvram is not None:
            try:
                self.nvram.save(self.profiles, self.stored_numbers, self.power_up_profile, changed)
            except (OSError, ValueError, TimeoutError) as exc:
                raise ValueError("profile could not be saved") from exc
            return
        if self.profile_path:
            try:
                from modem_storage import atomic_json
                atomic_json(self.profile_path, {"profiles": {str(k): v for k, v in self.profiles.items()},
                                               "numbers": {str(k): v for k, v in self.stored_numbers.items()},
                                               "power_up": self.power_up_profile})
            except OSError as exc:
                raise ValueError("profile could not be saved") from exc

    def _load_profile(self, n: int) -> None:
        self._factory_reset()
        if self.nvram is not None:
            # ATZ adopts what is saved now, including changes setup made since power-up (plan 12.8).
            try:
                self.profiles, self.stored_numbers, self.power_up_profile = self.nvram.load()
            except (OSError, ValueError, TimeoutError):
                pass                                                   # keep the copy already in memory
        snap = self.profiles.get(n)
        if snap:
            for name in self.PROFILE_FIELDS:
                if name in snap:
                    setattr(self, name, snap[name])
            self._normalize_stored_settings()
            self.registers.update({int(k): v for k, v in snap.get("registers", {}).items()})
            self.extended_settings.update(snap.get("extended_settings", {}))
            self.ms.update(snap.get("ms", {}))
            self.net.update({int(k): v for k, v in snap.get("net", {}).items()})
        self._net_changed()

    def _net_changed(self) -> None:
        if self.on_network_change is not None:
            try:
                self.on_network_change()
            except Exception:                                              # noqa: BLE001 -- settings must still apply
                pass

    def _set_net(self, register: int, value: str) -> bool:
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if register in (101, 111):
            if value and not (value.isdigit() and 1 <= int(value) <= 65535):
                return False
        elif register in (115, 120):
            if value not in ("0", "1"):
                return False
        elif len(value) > 80 or any(ord(c) < 32 for c in value):
            return False
        self.net[register] = value
        self._net_changed()
        return True

    def _net_lines(self, net: dict | None = None) -> list[str]:
        net = self.net if net is None else net
        def shown(r: int) -> str:
            v = net.get(r, "")
            return ("*" * 8 if v else "") if r in NET_SECRETS else v
        return [f"S{r}: {NET_REGISTERS[r][0]} = {shown(r)}" for r in sorted(NET_REGISTERS)]

    def _network_screen(self) -> list[str]:
        sip_host, iax_host = self.net[100], self.net[110]
        lines = ["SIP SETTINGS (S100-S106):"] + self._net_lines()[:7] + ["IAX SETTINGS (S110-S115):"] + self._net_lines()[7:13]
        lines.append(f"TRUNK FOR ATD: {'IAX2' if self.net[120] == '1' else 'SIP'} (S120)")
        lines.append("SIP: " + ("CONFIGURED" if sip_host else "USING COMMAND-LINE DIAL HOST") +
                     (f", REGISTRATION USER {self.net[102]}" if self.net[104] and self.net[102] else ", NO REGISTRATION CONFIGURED"))
        lines.append("IAX: " + ("CONFIGURED" if iax_host else "NOT CONFIGURED") + " - RFC 5456 / G.711 U-LAW")
        return lines

    # -- call diagnostics and the ATI screens --------------------------------------------------------------------------
    def count_chars(self, sent: int = 0, received: int = 0) -> None:
        """Characters passed between the terminal and the line during the current call (ATI6)."""
        call = self._call
        if call is not None:
            call["chars_sent"] = call.get("chars_sent", 0) + sent
            call["chars_received"] = call.get("chars_received", 0) + received

    def count_dte_rx_dropped(self, count: int) -> None:
        """Count modem-to-DTE bytes discarded by an observed local bounded queue."""
        if count > 0 and self._call is not None:
            self._call['dte_rx_dropped'] = self._call.get('dte_rx_dropped', 0) + int(count)

    def note_call_fallback(self, **detail) -> None:
        """This call's V.34 start-up failed to train; the far end also offered ``detail['far_end_also_offered']``."""
        with self._lock:
            self.call_fallback = dict(detail)

    def call_ended(self, reason: str, stats: dict | None = None) -> None:
        """Record the call that just ended (connected or not) for ATI6/ATI11. Safe to call more than once."""
        with self._lock:
            self.online_return_pending = False
            call = self._call
            if call is None:
                if self._direction == "originate" and self._number and reason not in ("RING", "ATH"):
                    self.last_call = {"direction": "originate", "number": self._number, "connected": False,
                                      "result": reason, "wall": time.time(), "duration": 0.0}
                    if self.call_fallback:
                        self.last_call["fallback"] = dict(self.call_fallback)
                    self.call_fallback = None
                    self._number = ""
                return
            self._call = None
            if stats is None and self.link_stats is not None:
                try:
                    stats = self.link_stats()
                except Exception:                                          # noqa: BLE001 -- diagnostics only
                    stats = None
            self.last_call = dict(call, connected=True, result=reason, duration=time.monotonic() - call["start"],
                                  stats=copy.deepcopy(stats or {}))
            if self.call_fallback:
                self.last_call["fallback"] = dict(self.call_fallback)
            self.call_fallback = None
            self._direction = ""

    @staticmethod
    def _crc16(data: bytes) -> int:
        import binascii  # noqa: PLC0415

        return binascii.crc_hqx(data, 0xFFFF)

    def _program_checksum(self) -> str:
        """ATI1: a CRC-16 over the program image (the executable when frozen, else this source file)."""
        if not hasattr(AtDce, "_checksum_cache"):
            path = sys.executable if getattr(sys, "frozen", False) else __file__
            try:
                with open(path, "rb") as fh:
                    AtDce._checksum_cache = f"{self._crc16(fh.read()):04X}"
            except OSError:
                AtDce._checksum_cache = "UNAVAILABLE"
        return AtDce._checksum_cache

    def _self_test(self) -> str:
        """ATI2: known-answer tests standing in for the RAM test: CRC-CCITT check value, a RAM pattern, the DFT."""
        ok = self._crc16(b"123456789") == 0x29B1
        ram = bytearray(65536)
        for pattern in (0x55, 0xAA, 0x00):
            ram[:] = bytes([pattern]) * len(ram)
            ok = ok and ram.count(pattern) == len(ram)
        # a naive DFT rather than numpy's: the point of the check is that we generate a tone and
        # find its bin, which is pure arithmetic. Keeping numpy out of it means ATI2 answers on a
        # host that has no numpy, where the V.22/V.34 engines are simply unavailable.
        tone = [cmath.exp(2j * cmath.pi * 5 * n / 64) for n in range(64)]
        mags = [abs(sum(t * cmath.exp(-2j * cmath.pi * b * n / 64) for n, t in enumerate(tone))) for b in range(64)]
        ok = ok and mags.index(max(mags)) == 5
        return "OK" if ok else "ERROR"

    def _active_settings(self, get) -> str:
        return (f"E{int(get('echo'))} Q{int(get('quiet'))} V{int(get('verbose'))} X{get('result_mode')} "
                f"&A{get('arq_results')} &C{get('carrier_detect')} &D{get('dtr_behavior')} &K{get('flow_control')} &L{get('bell212_line_type')} &S{get('dsr_mode')} "
                f"\\K{get('break_control')} "
                f"+IFC={get('ifc')[0]},{get('ifc')[1]} +ICF={get('icf')[0]},{get('icf')[1]} "
                f"+BDF={get('bell212_char_bits')} +BPAR={get('bell212_parity')} "
                f"+XID={int(get('v42_xid_fallback'))} +V23BC={int(get('v23_backward_channel'))} "
                f"+V23DIR={get('v23_software_loop_role')} "
                f"+CLIP={int(get('clip_enabled'))} #CID={get('cid_mode')} "
                f"\\N{get('error_control')} %C{get('compression')} %E{get('auto_rate_mode')}")

    def _regs_text(self, regs: dict) -> str:
        return " ".join(f"S{int(k):02d}:{v:03d}" for k, v in sorted((int(k), v) for k, v in regs.items()))

    # -- the information screens (laid out like a Courier-class modem's ATI pages; figures are only ever ones we have) --
    SETTINGS_TITLE = f"{PRODUCT.title()}"

    def _register_grid(self, regs: dict) -> list[str]:
        cells = [f"S{int(k):02d}={v:03d}" for k, v in sorted((int(k), v) for k, v in regs.items())]
        return ["  " + "  ".join(cells[i:i + 7]) for i in range(0, len(cells), 7)]

    def _setting_lines(self, get) -> list[str]:
        return [f"  &A{get('arq_results')}  &C{get('carrier_detect')}  &D{get('dtr_behavior')}  &G{get('guard_tone')}  &K{get('flow_control')}  &L{get('bell212_line_type')}  &S{get('dsr_mode')}  \\K{get('break_control')}",
                f"  E{int(get('echo'))}  Q{int(get('quiet'))}  V{int(get('verbose'))}  X{get('result_mode')}",
                f"  +IFC={get('ifc')[0]},{get('ifc')[1]}",
                f"  +ICF={get('icf')[0]},{get('icf')[1]}  (command/result character format)",
                f"  +BDF={get('bell212_char_bits')}  (Bell 212A character bits)",
                f"  +BPAR={get('bell212_parity')}  (Bell 212A parity: E/O/M/S)",
                f"  +XID={int(get('v42_xid_fallback'))}  (V.42 unanswered-XID compatibility fallback)",
                f"  +V23BC={int(get('v23_backward_channel'))}  (V.23 75-baud backward channel)",
                f"  +V23DIR={get('v23_software_loop_role')}  (software-loop role: 0 caller, 1 answerer)",
                f"  +CLIP={int(get('clip_enabled'))}  (unsolicited incoming SIP caller identity)",
                f"  #CID={get('cid_mode')}  (USR caller ID: 0 off, 1 formatted, 2 hex, 3 without name)",
                f"  %C{get('compression')}  \\N{get('error_control')}",
                f"  %E{get('auto_rate_mode')}  (speed changes during a call: 0 off, 1 retrain only, 2 down and up)"]

    def _number_slots(self) -> list[str]:
        return [f"  {k}= {self.stored_numbers.get(k, '')}".rstrip() if k in self.stored_numbers else f"  {k}= "
                for k in range(STORED_NUMBER_SLOTS)]

    @staticmethod
    def _columns(left: tuple[str, object], right: tuple[str, object] | None = None) -> str:
        text = f"  {left[0]:<22}{str(left[1]):>10}"
        if right:
            text += f"   {right[0]:<22}{str(right[1]):>10}"
        return text

    DISCONNECT_REASONS = {"ATH": "Local Hangup", "HANGUP": "Local Hangup", "NO CARRIER": "Remote Hangup / No Carrier",
                          "BUSY": "Busy", "NO ANSWER": "No Answer", "NO DIALTONE": "No Dial Tone"}

    def _last_call_lines(self) -> list[str]:
        """ATI6: the call that is up, if there is one, else the last one."""
        c, stats = self._live_or_last()
        if c is None:
            return [f"{PRODUCT.title()} Link Diagnostics...", "", "  No call yet", ""]
        lines = [f"{PRODUCT.title()} Link Diagnostics...", ""]
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(c["wall"]))
        lines.append(f"  {c['direction'].title() or 'Call'} {c.get('number', '')}  started {when}".rstrip())
        if not c["connected"]:
            return lines + ["", f"  Not connected: {self.DISCONNECT_REASONS.get(c['result'], c['result'])}", ""]
        b = stats.get("blocks") or {}
        lines.append("")
        lines.append(self._columns(("Chars sent", c.get("chars_sent", 0)), ("Chars received", c.get("chars_received", 0))))

        # These are not maintained end-to-end counters.  A literal zero would
        # claim that the receive path detected no lost characters, which the
        # current byte-stream and modem engines cannot establish.
        lines.append(self._columns(("Chars lost", "N/A")))
        lines.append(self._columns(("DTE RX bytes dropped", c.get('dte_rx_dropped', 0))))

        if b:
            lines.append(self._columns(("Octets sent", b["wire_out"]), ("Octets received", b["wire_in"])))
            lines.append(self._columns(("Blocks sent", b["i_tx"]), ("Blocks received", b["i_rx"])))
            lines.append(self._columns(("Blocks resent", b["i_resent"])))
            lines.append(self._columns(("FCS errors", b["fcs_errors"]), ("REJ sent / received", f"{b['rej_tx']}/{b['rej_rx']}")))
        lines.append("")
        lines.append(self._columns(("Last Tx rate", stats.get('tx_rate') or c["speed"]),
                                   ("Last Rx rate", stats.get('rx_rate') or c["speed"])))
        protocol = (stats.get("error_control") or "None").replace("V.42 LAPM", "V.42")
        lines.append(self._columns(("Modulation", c.get("modulation") or "Unknown"), ("Protocol", protocol)))
        comp = "V.42 bis" if stats.get("compression") == "V.42BIS" else "None"

        lines.append(self._columns(("Compression", comp), ("Line Conditioned", 'N/A')))
        retrain = stats.get('retrain') or stats.get('v32_retrain') or {}
        events = retrain.get('events', [])
        completed = retrain.get('completed',
                                sum('completed_seconds' in event for event in events)
                                if 'events' in retrain else 'N/A')
        lines.append(self._columns(("Retrain attempts", retrain.get('attempts', stats.get('retrain_attempts', 'N/A'))),
                                   ("Retrains completed", completed)))
        if any(key in retrain for key in ('local_started', 'peer_started', 'failed')):
            lines.append(self._columns(("Retrain local/peer", f"{retrain.get('local_started', 0)}/{retrain.get('peer_started', 0)}"),
                                       ("Failed", retrain.get('failed', 0))))
            lines.append(self._columns(("Retrain auto starts", retrain.get('automatic_started', 0)),
                                       ("Completed", retrain.get('completed', completed))))
        fallback_events = stats.get('fallback_events')
        lines.append(self._columns(("Post-connect fallbacks", len(fallback_events)
                                    if isinstance(fallback_events, list) else 'N/A')))
        if isinstance(fallback_events, list):
            lines.append("  Logged transitions only; startup rate selection is not counted.")
        if c["result"] == "ACTIVE":
            lines.append("  Call in progress")
        else:
            lines.append(self._columns(("Disconnect Reason", self.DISCONNECT_REASONS.get(c["result"], c["result"]))))

        mins, secs = divmod(int(c["duration"] if "duration" in c else time.monotonic() - c["start"]), 60)
        lines.append(self._columns(("Duration", f"{mins:02d}:{secs:02d}")))
        return lines + [""]

    def _live_or_last(self) -> tuple[dict | None, dict]:
        """(call record, link stats) for the live call if there is one, else the last finished call."""
        if self._call is not None and self.link_stats is not None:
            try:
                stats = self.link_stats()
            except Exception:                                              # noqa: BLE001
                stats = {}
            return dict(self._call, connected=True, result="ACTIVE"), stats
        c = self.last_call
        return (c, c.get("stats", {})) if c else (None, {})

    def _support_report(self, section: int) -> list[str]:
        c, stats = self._live_or_last()
        head = f"TECHNICAL SUPPORT REPORT - SECTION {section}"
        if c is None or not c.get("connected"):
            return [head, "  NO LINK", ""]
        b = stats.get("blocks") or {}
        if section == 1:
            tx_rate, rx_rate = stats.get('tx_rate') or c['speed'], stats.get('rx_rate') or c['speed']
            lines = [head, f"  MODULATION: {c.get('modulation') or 'UNKNOWN'}   TX {tx_rate}  RX {rx_rate}"]
            lines.append(f"  DATA OCTETS: TX {c.get('chars_sent', 0)}  RX {c.get('chars_received', 0)}")
            lines.append(f"  DTE RX BYTES DROPPED (LOCAL QUEUES): {c.get('dte_rx_dropped', 0)}")
            duration = c.get('duration')
            if duration is None and c.get('start') is not None:
                duration = time.monotonic() - c['start']
            if duration is not None:
                lines.append(f"  CALL DURATION: {max(0, int(duration))} seconds")
            if stats.get("symbol_rate"):
                lines.append(f"  SYMBOL RATE: {stats['symbol_rate']:.0f}")
            level = stats.get("rx_pcm_dbfs")
            samples = stats.get('rx_pcm_samples', 0)
            lines.append("  RX PCM LEVEL: " + (f"{level:.1f} dBFS RMS ({samples} samples)"
                                                  if finite(level) else "N/A"))
            lines.append("  Decoded PCMU media level; not calibrated analog line level/dBm0.")
            lines.append("  SNR: N/A (NOT MEASURED)   ECHO: N/A (NOT MEASURED)")
            probe_snr = stats.get('probe_snr_db')
            if finite(probe_snr):
                lines.append(f"  PROBE SNR: {probe_snr:.1f} dB (STARTUP ESTIMATE, NOT LIVE DATA SNR)")
            if b and b["i_tx"]:
                lines.append(f"  RETRANSMISSIONS / I-FRAME TX: {100.0 * b['i_resent'] / b['i_tx']:.1f}%")
            lines.extend(self._dsp_report(stats))
            return lines + [""]
        if section == 2:
            timing_slips = stats.get("v34_rx_timing_slips")
            total_slips = timing_slips.get("total") if isinstance(timing_slips, dict) else None
            slip_count = (total_slips if isinstance(total_slips, int)
                          and not isinstance(total_slips, bool) else "N/A")
            lines = [head, f"  TRELLIS ERRORS: N/A   RX TIMING SLIPS: {slip_count}"]
            if b:
                lines.append(f"  V.42 BLOCKS: SENT {b['i_tx']}  RESENT {b['i_resent']}  FCS ERRORS {b['fcs_errors']}  "
                             f"T401 TIMEOUTS {b['t401_expiries']}")
                lines.append(
                    "  RELEASE: DISC TX/RX "
                    f"{b.get('disc_tx', 0)}/{b.get('disc_rx', 0)}  "
                    f"UA TX/RX {b.get('ua_tx', 0)}/{b.get('ua_rx', 0)}  "
                    f"DM TX/RX {b.get('dm_tx', 0)}/{b.get('dm_rx', 0)}"
                )
                if b["wire_in"] and b["bytes_in"]:
                    lines.append(f"  RX COMPRESSION: {b['bytes_in'] / b['wire_in']:.2f}:1")
                if b["wire_out"] and b["bytes_out"]:
                    lines.append(f"  TX COMPRESSION: {b['bytes_out'] / b['wire_out']:.2f}:1")
            else:
                lines.append("  NO ERROR-CONTROL LINK")
            return lines + [""]
        return [head, "  PCM / V.90 / V.92: NOT IMPLEMENTED", ""]

    @staticmethod
    def _dsp_report(stats: dict) -> list[str]:
        """Observable line/DSP facts, without inventing SNR, BER or echo loss."""
        lines = []
        if stats.get('line_state') is not None:
            lines.append(f"  DSP STATE: {stats['line_state']}")
        retrain = stats.get('retrain') or stats.get('v32_retrain') or {}
        attempts = retrain.get('attempts', stats.get('retrain_attempts'))
        if attempts is not None:
            active = retrain.get('active', stats.get('retraining', False))
            lines.append(f"  RETRAIN ATTEMPTS: {attempts}   ACTIVE: {'YES' if active else 'NO'}")
            if any(key in retrain for key in ('local_started', 'peer_started', 'failed')):
                lines.append(f"  RETRAINS LOCAL/PEER/AUTO: {retrain.get('local_started', 0)}/{retrain.get('peer_started', 0)}/{retrain.get('automatic_started', 0)}"
                             f"   COMPLETED/FAILED: {retrain.get('completed', 0)}/{retrain.get('failed', 0)}")
        echo = stats.get('v32_echo') or {}
        if echo:
            lines.append(f"  ECHO CANCELLER: {'ENABLED' if echo.get('enabled') else 'DISABLED'}")
            if echo.get('detected_delay') is not None:
                lines.append(f"  ECHO DETECTED DELAY: {echo['detected_delay']} {echo.get('delay_units', '')}")
            if finite(echo.get('input_power')) and finite(echo.get('output_power')):
                lines.append(f"  EC BASEBAND POWER: IN {echo['input_power']:.6g} OUT {echo['output_power']:.6g}")
                lines.append('  Power includes remote signal; not echo-only loss or SNR.')
        quality = stats.get('v34_data_quality') or {}
        if finite(stats.get('decision_mse')):
            lines.append(f"  V.32 DECISION RESIDUAL MSE (EWMA): {stats['decision_mse']:.6g}")
            lines.append(f"  DECISION SYMBOLS: {stats.get('decision_symbols', 'N/A')}; not SNR or BER.")
        cost = quality.get('path_cost_per_symbol')
        if finite(cost):
            lines.append(f"  V.34 DETECTOR PATH COST / SYMBOL: {cost:.6g}")
            lines.append('  Squared waveform-grid units; not SNR or bit error rate.')
            lines.append(f"  QUALITY SYMBOLS: {quality.get('symbols', 'N/A')}   WINDOWS: {quality.get('windows', 'N/A')}")
        qualification = stats.get('rx_qualification') or {}
        held_out_nmse = qualification.get('held_out_nmse') if isinstance(qualification, dict) else None
        if finite(held_out_nmse) and held_out_nmse >= 0:
            residual_pct = 100.0 * held_out_nmse ** 0.5
            lines.append(f"  V.34 B1 HOLDOUT RESIDUAL: {residual_pct:.2f}% RMS OF REFERENCE")
            lines.append('  Includes noise/model error; not live SNR or BER.')
        rtp = stats.get('rtp') or {}
        if rtp:
            lines.append(f"  RTP PACKETS: RX {rtp.get('received_packets', 'N/A')} DECODED {rtp.get('decoded_packets', 'N/A')}")
            lines.append(f"  RTP LATE/DUPLICATE: {rtp.get('late_or_duplicate_packets', 'N/A')}   CONCEALED SAMPLES: {rtp.get('concealed_samples', 'N/A')}")
        fallbacks = stats.get('fallback_events')
        if isinstance(fallbacks, list):
            lines.append(f"  RECORDED FALLBACK EVENTS: {len(fallbacks)}")
            lines.append("  " + stats.get('fallback_scope', 'Observed transitions only; not a full negotiation history.'))
            for event in fallbacks[-4:]:
                old, new = event.get('from_rate'), event.get('to_rate')
                rates = f" {old}->{new} bit/s" if isinstance(old, int) and isinstance(new, int) else ""
                lines.append(f"    {event.get('kind', 'unknown')}{rates}")
        measurements = (stats.get('realtime') or {}).get('measurements') or {}
        for name, label in (('data_rx_seconds', 'RX DSP'), ('data_tx_seconds', 'TX DSP'),
                            ('data_sender_lateness_seconds', 'TX SENDER LATENESS')):
            row = measurements.get(name) or {}
            if finite(row.get('mean')) and finite(row.get('maximum')):
                lines.append(f"  {label}: MEAN {row['mean']*1000:.3f} ms MAX {row['maximum']*1000:.3f} ms")
        return lines

    def _help_screen(self, stem: str) -> list[str] | None:
        """The AT$ family: reference screens listing what this modem actually implements."""

        return help_screen(stem)

    @staticmethod
    def _screen_lines(lines: list[str]) -> list[str]:
        """80-column human-readable pages, unlimited rows; never truncate values."""
        out = []
        for text in lines:
            text = str(text).encode('ascii', 'backslashreplace').decode('ascii')
            text = ''.join(c if 32 <= ord(c) < 127 else f'\\x{ord(c):02x}' for c in text)
            if len(text) <= 80:
                out.append(text)
            else:
                out.extend(textwrap.wrap(text, width=80, subsequent_indent='  ',
                                         replace_whitespace=False, drop_whitespace=False,
                                         break_on_hyphens=False))
        return out


    def _ati(self, n: int) -> list[str] | None:
        lines = self._ati_page(n)
        # ATI9 is a machine packet; preserve its revision bytes and checksum.
        return lines if lines is None or n == 9 else self._screen_lines(lines)

    def _ati_page(self, n: int) -> list[str] | None:
        title = PRODUCT.title()
        if n == 666:
            from modem_easter_egg import SCREEN
            return ['', *SCREEN, '']
        if n == 0:
            return [PRODUCT_CODE, ""]
        if n == 1:
            return [self._program_checksum(), ""]
        if n == 2:
            return [self._self_test()]                                    # the command's own OK follows
        if n == 3:
            built = build_timestamp()
            return [f"{title} Software Modem", f"Build date: {built}", f"Revision: {VERSION}", PROJECT_URL, ""]
        if n == 4:
            dial = "ONLINE" if self.online else "ON-HOOK"
            out = [f"{title} Active Settings...", "", f"  TERMINAL={self.terminal_kind}  DIAL=TONE   {dial}", ""]
            out += self._register_grid(self.registers) + [""]
            out += self._setting_lines(lambda k: getattr(self, k)) + [""]
            out += [f"  +MS={self.ms['mod']},{self.ms['auto']},{self.ms['min']},{self.ms['max']}", ""]
            out += self._net_lines() + [""]
            return out
        if n == 5:
            out = [f"{title} NVRAM Settings...", ""]
            # A profile managed by the supervisor may omit Hayes fields. On
            # recall, _load_profile() first restores factory defaults and then
            # overlays the stored values, so AT&V must display that same
            # effective profile rather than borrowing the live modem state.
            factory = self.at_factory()
            factory.net_defaults = dict(self.net_defaults)
            factory._factory_reset()
            for k in sorted(self.profiles):
                snap = self.profiles[k]
                registers = dict(factory.registers)
                registers.update({int(reg): value for reg, value in snap.get("registers", {}).items()})
                out += [f"  Stored Profile {k}:"] + self._register_grid(registers) + [""]
                out += self._setting_lines(lambda name: snap.get(name, getattr(factory, name))) + [""]
                if "net" in snap:
                    out += self._net_lines({int(r): v for r, v in snap["net"].items()}) + [""]
            if not self.profiles:
                out += ["  No stored profile", ""]
            return out + ["  Stored Phone Numbers:"] + self._number_slots() + [""]
        if n == 6:
            return self._last_call_lines()
        if n == 7:
            try:
                import numpy as np  # noqa: PLC0415

                numpy_version = np.__version__
            except ImportError:
                numpy_version = "not installed"
            import platform  # noqa: PLC0415

            path = sys.executable if getattr(sys, "frozen", False) else __file__
            try:
                size = f"{os.path.getsize(path) // 1024}KB"
            except OSError:
                size = "unknown"
            built = build_timestamp()
            nvram = self.profile_path or "memory only"
            options = "V.34, V.32bis, V.22bis, V.21, V.8, V.42, V.42bis, MNP2-4"
            return [f"{title} Configuration...", "",
                    "  Product Type:            Software",
                    f"  Options:                 {options}",
                    f"  DSP:                     Python {platform.python_version()}, NumPy {numpy_version}",
                    f"  Platform:                {platform.system()} {platform.machine()}",
                    f"  Program Size:            {size}",
                    f"  NVRAM:                   {nvram}",
                    f"  Build Date:              {built}",
                    "  Program CRC-16:          " + self._program_checksum(),
                    ""] + ["  " + line for line in self.config_lines] + ([""] if self.config_lines else []) + [
                    f"  {PROJECT_URL}", ""]
        if n == 8:
            out = ["DIAL ARRAY LOG:", f"LIST CAPACITIES: MAXIMUM {STORED_NUMBER_SLOTS} ENTRIES"]
            for k in range(STORED_NUMBER_SLOTS):
                if k in self.stored_numbers:
                    out.append(f"{k}: {self.stored_numbers[k]} DELAY: NONE")
            if not self.stored_numbers:
                out.append("(NO STORED NUMBERS)")
            out.append("REDIAL: ATDL" + (f" ({self.last_dialed})" if self.last_dialed else " (NOTHING DIALED YET)"))
            return out + ["BLACK LIST SCREEN: EMPTY", ""]
        if n == 9:
            return [pnp_identification(), ""]
        if n == 10:
            # ATI10 is a Courier-specific security-account screen, not a
            # generic Hayes status page. El-Modem has no account/password,
            # DTMF-authentication, or dialback engine. Do not imply that
            # local access is protected or that a security policy is active.
            return ["DIAL SECURITY STATUS:", "STATUS:         NOT IMPLEMENTED",
                    "INBOUND ACCESS: NOT PASSWORD-PROTECTED BY MODEM",
                    "AUTOPASS:       NOT AVAILABLE", "DIALBACK:       NOT AVAILABLE",
                    "DTMF SECURITY:  NOT AVAILABLE", ""]
        if n == 11:
            return self._support_report(1)
        if n == 12:
            return self._network_screen() + [""]
        if n == 15:
            c = self.caller_id
            if not c:
                return ["CALLER ID HISTORIC REGISTER:", "  EMPTY", ""]
            lt = time.localtime(c["wall"])
            restricted = c.get("presentation") == "restricted"
            number = "RESTRICTED" if restricted else c.get("number", "")
            name = "RESTRICTED" if restricted else c.get("name", "")
            return ["CALLER ID HISTORIC REGISTER:", f"DATE={time.strftime('%m%d', lt)}", f"TIME={time.strftime('%H%M', lt)}",
                    f"NMBR={number}", f"NAME={name}", ""]
        if n == 16:
            return self._support_report(2)
        if n == 17:
            return self._support_report(3)
        if n == 18:
            return [f"SOFTWARE AUDIO LOOP: {self.software_test_loop_state.upper()}",
                    f"LOCAL DIGITAL LOOP (&T3): {self.digital_test_loop_state.upper()}  BYTES {self.digital_test_loop_bytes}",
                    "Bell 103, V.21, V.22/V.22bis, Bell 212A, V.23: paired DSP + PCMU",
                    "&T3 loops DTE bytes locally; it is not a V.54 line loop.",
                    "Physical V.54 remote/analog loop procedures are not implemented.", ""]
        return None

    def _view_config(self) -> bytes:
        """AT&V: the active configuration and every stored profile (the same text as ATI4 and ATI5)."""
        return b"".join(self._line(text) for text in (self._ati(4) or []) + (self._ati(5) or []))

    def _line(self, text: str) -> bytes:
        if self.quiet:
            return b""
        cr = self.registers[3]
        lf = self.registers[4]
        return bytes((cr, lf)) + text.encode("ascii")

    def _execute(self, line: str) -> bytes:
        command = line.upper()
        if command.startswith("AT+CFG"):
            from modem_settings import hayes
            return hayes(self, line)
        if not command.startswith("AT"):
            return self._result("ERROR")
        helped = re.fullmatch(r"AT\s*([&%\\+SD]?)\$", command)
        if helped:                                             # AT$, AT&$, ATS$, AT%$, ATD$, AT\$, AT+$: help screens
            screen = self._help_screen(helped.group(1))
            return b"".join(self._line(t) for t in self._screen_lines(screen)) + self._result("OK") if screen else self._result("ERROR")
        index = 2
        output = bytearray()
        result = "OK"

        while index < len(command):
            current = command[index]
            index += 1
            if current in " \t":
                continue
            if current in "EQVX":
                if index >= len(command) or not command[index].isdigit():
                    return self._result("ERROR")
                value = int(command[index])
                index += 1
                if current == "E" and value in (0, 1):
                    self.echo = bool(value)
                elif current == "Q" and value in (0, 1):
                    self.quiet = bool(value)
                elif current == "V" and value in (0, 1):
                    self.verbose = bool(value)
                elif current == "X" and 0 <= value <= 4:
                    self.result_mode = value
                else:
                    return self._result("ERROR")
            elif current == "S":
                match = re.match(r"\d+", command[index:])
                if not match:
                    return self._result("ERROR")
                register = int(match.group())
                index += len(match.group())
                if register >= 100:                                         # string registers: network settings
                    if register not in NET_REGISTERS:
                        return self._result("ERROR")
                    if index < len(command) and command[index] == "?":
                        index += 1
                        value = self.net[register]
                        output.extend(self._line(("*" * 8 if value else "") if register in NET_SECRETS else value))
                    elif index < len(command) and command[index] == "=":
                        raw = line[index + 1:] if len(line) == len(command) else command[index + 1:]
                        if not self._set_net(register, raw):
                            return self._result("ERROR")
                        index = len(command)                                # the value runs to the end of the line
                    else:
                        return self._result("ERROR")
                    continue
                if not 0 <= register <= 99:
                    return self._result("ERROR")
                if index < len(command) and command[index] == "?":
                    index += 1
                    output.extend(self._line(str(self.registers.get(register, 0))))
                elif index < len(command) and command[index] == "=":
                    index += 1
                    value_match = re.match(r"\d+", command[index:])
                    if not value_match:
                        return self._result("ERROR")
                    value = int(value_match.group())
                    if not 0 <= value <= 255:
                        return self._result("ERROR")
                    self.registers[register] = value
                    index += len(value_match.group())
                else:
                    return self._result("ERROR")
            elif current == "&":
                if index >= len(command) or command[index] not in "AFCDKVWYSTGPRLMQZT":
                    return self._result("ERROR")
                setting = command[index]
                index += 1
                if setting == "Z":
                    match = re.match(r"(\d)=(.*)$", command[index:])
                    if not match or int(match.group(1)) >= STORED_NUMBER_SLOTS:
                        return self._result("ERROR")
                    number = match.group(2).strip()
                    if len(number) > 40:
                        return self._result("ERROR")
                    if number:
                        self.stored_numbers[int(match.group(1))] = number
                    else:
                        self.stored_numbers.pop(int(match.group(1)), None)
                    try: self._save_nvram(("numbers",))
                    except ValueError: return self._result("ERROR")
                    index = len(command)
                elif setting == "T":
                    match = re.match(r"\d?", command[index:])
                    mode = int(match.group() or 0)
                    index += len(match.group())
                    if mode == 1:
                        action = self._software_test_loop_action
                        if action is None or not action(True):
                            return self._result("ERROR")
                        self.software_test_loop_state = "software-audio-loop"
                        self.online = True
                        result = "CONNECT"
                    elif mode == 3:
                        action = self._local_digital_loop_action
                        if action is None or not action(True):
                            return self._result("ERROR")
                        self.digital_test_loop_state = "active"
                        self.digital_test_loop_bytes = 0
                        result = "CONNECT"
                    elif mode == 0:
                        if self.digital_test_loop_state == "active":
                            action = self._local_digital_loop_action
                            if action is None or not action(False):
                                return self._result("ERROR")
                            self.digital_test_loop_state = "off"
                        else:
                            action = self._software_test_loop_action
                            if action is not None and not action(False):
                                return self._result("ERROR")
                            self.software_test_loop_state = "off"
                            self.online = False
                    else:
                        return self._result("ERROR")
                elif setting in "WYVSGPRMQ":
                    match = re.match(r"\d*", command[index:])
                    index += len(match.group())
                    n = int(match.group() or 0)
                    if setting == "V":
                        output.extend(self._view_config())
                    elif setting == "W":
                        if n not in (0, 1):
                            return self._result("ERROR")
                        try: self._store_profile(n)
                        except ValueError: return self._result("ERROR")
                    elif setting == "G":
                        if n not in (0, 1, 2):
                            return self._result("ERROR")
                        self.guard_tone = n
                    elif setting == "S":
                        # &S0 DSR always on, &S1 DSR only during a call. Driven
                        # on backends with a DSR line (virtual COM driver,
                        # serialsim); stored either way.
                        if n not in (0, 1):
                            return self._result("ERROR")
                        self.dsr_mode = n
                    elif setting == "Y":
                        # &Yn: the profile loaded at power-up and by a bare ATZ, kept in non-volatile memory.
                        if n not in (0, 1):
                            return self._result("ERROR")
                        previous_power_up = self.power_up_profile
                        self.power_up_profile = n
                        try: self._save_nvram(("power_up",))
                        except ValueError:
                            self.power_up_profile = previous_power_up
                            return self._result("ERROR")
                    # &P/&R/&M/&Q: accepted, but have no additional behavior on a software line.
                elif setting == "L":
                    match = re.match(r"\d*", command[index:])
                    index += len(match.group())
                    n = int(match.group() or 0)
                    if n not in (0, 1):
                        # &L2 is four-wire leased service. The present engine
                        # models only the two-wire full-duplex interface.
                        return self._result("ERROR")
                    self.bell212_line_type = n
                elif setting == "A":
                    value_match = re.match(r"\d?", command[index:])
                    value = int(value_match.group() or 0)
                    index += len(value_match.group())
                    if value > 3:
                        return self._result("ERROR")
                    self.arq_results = value
                elif setting == "F":
                    self._factory_reset()
                    self._net_changed()
                elif setting in "CDK":
                    value_match = re.match(r"\d+", command[index:])
                    if not value_match:
                        return self._result("ERROR")
                    value = int(value_match.group())
                    index += len(value_match.group())
                    if setting == "C" and value in (0, 1):
                        # &C0=force CD always on, &C1=track real carrier
                        # (default). NOTE: both settings are accepted and
                        # stored, but neither can be *signaled* to the DTE
                        # over a bare PTY -- Linux pseudo-terminals have no
                        # hardware modem-control lines at all (TIOCMGET on
                        # either end of a PTY fails with ENOTTY, confirmed
                        # experimentally), so there is no CD wire to drive.
                        # `online`/NO CARRIER result codes are this lab's
                        # substitute carrier indication.
                        self.carrier_detect = value
                    elif setting == "D" and value in (0, 1, 2, 3):
                        # &D0-3 select what a DTR drop should do (ignore,
                        # command mode, hang up, hang up+reset). The DCE
                        # stores this policy; run_pty applies it when a serial
                        # backend reports a real DTR transition. A bare PTY
                        # cannot report DTR and therefore does not trigger it.
                        self.dtr_behavior = value
                    elif setting == "K" and 0 <= value <= 6:
                        # 0=none, 1=hardware RTS/CTS, 2=software XON/XOFF,
                        # 3=both, 4=XON/XOFF (TX only), 5/6=transparent
                        # variants. Only the software (XON/XOFF) modes are
                        # enforceable over a bare PTY; see
                        # software_flow_control_enabled().
                        self.flow_control = value
                    else:
                        return self._result("ERROR")
            elif current == "D":
                dial_string = command[index:].strip()
                m = re.match(r"([TP]?)S(\d)$", dial_string)
                if m:                                                  # ATDSn: a stored number
                    dial_string = self.stored_numbers.get(int(m.group(2)), "")
                    if not dial_string:
                        return self._result("ERROR")
                elif re.match(r"[TP]?L$", dial_string):                 # ATDL: redial
                    dial_string = self.last_dialed
                    if not dial_string:
                        return self._result("ERROR")
                self.last_dialed = dial_string.replace("^", "")
                # Commercial `^` dial modifier: V.25 calling tone for this dial
                # attempt only. Assigned fresh every dial (never redialled,
                # never sent to the trunk) and held until the session starts.
                self.calling_tone_once = "^" in dial_string
                if self.calling_tone_once:
                    dial_string = dial_string.replace("^", "")
                if self._answering:                                   # the line is taken by the call being answered
                    return self._result("ERROR")
                self.auto_answered = False
                self._direction, self._number = "originate", normalize_dial_number(dial_string)
                self.call_fallback = None                              # a new ATD starts its own record
                dial_string = dial_string[:-1] if dial_string.endswith(";") else dial_string
                if not dial_string:
                    result = "ERROR"
                elif self._dial is not None:
                    _sip_setup_trace("atd_dispatch", callback="attached", digits=len(self._number))
                    self._hung_up_here = False
                    call_result = self._dial(dial_string)
                    if call_result is None:
                        _sip_setup_trace("atd_pending", result="async")
                        self.outgoing_pending = True
                        return bytes(output)
                    if isinstance(call_result, bool):
                        call_result = "CONNECT" if call_result else "NO CARRIER"
                    call_result = call_result.upper()
                    if call_result not in FINAL_CALL_RESULTS:
                        call_result = "NO CARRIER"
                    call_result = self.filter_call_result(call_result)
                    self.online = call_result == "CONNECT"
                    result = call_result
                else:
                    _sip_setup_trace("atd_dispatch", callback="missing", digits=len(self._number))
                    self.online = False
                    result = "NO CARRIER"
                break
            elif current == "A":
                answered = self._answer_incoming()
                if answered or answered is None:         # CONNECT, or the reason there is none, comes later
                    return bytes(output)
                else:
                    self.online = False
                    result = "NO CARRIER"
                break
            elif current == "H":
                off_hook = index < len(command) and command[index] == "1"
                if index < len(command) and command[index] in "01":
                    index += 1
                second_call = self.incoming_ringing and not self._answering     # its end is still to be told
                if (self.online or self.outgoing_pending or self._answering) and not second_call:
                    self._hung_up_here = True
                self._drop_no_carrier()
                if self._hangup is not None:
                    self._hangup()
                self.online = False
                self._answering = False
                self.incoming_ringing = False
                self.call_ended("ATH")
                # ATH1 takes the idle line off hook: callers get busy until ATH0 (or ATZ) puts it back.
                self.busy_out = off_hook
            elif current == "O":
                suffix = command[index:]
                if suffix not in ('', '0', '1', '3', '4', '5') or self.online_return_pending:
                    return self._result('ERROR')
                parameter = int(suffix or 0)
                if not self.online:
                    result = 'NO CARRIER'
                elif parameter:
                    if self._online_action is None or not self._online_action(parameter):
                        return self._result('ERROR')
                    self.online_return_pending = True
                    return bytes(output)  # CONNECT is notified at physical completion.
                else:
                    result = 'CONNECT'
                    if self._resume_online is not None:
                        self._resume_online()
                break
            elif current == "Z":
                # ATZ resets the profile and the rest of the line still runs (ATZE0X4+MS=... must keep its +MS).
                match = re.match(r"\d?", command[index:])
                index += len(match.group())
                self._load_profile(int(match.group()) if match.group() else self.power_up_profile)
            elif current == "I":
                match = re.match(r"\d*", command[index:])
                index += len(match.group())
                lines = self._ati(int(match.group() or 0))
                if lines is None:
                    return self._result("ERROR")
                for text in lines:
                    output.extend(self._line(text))
            elif current == "+":
                rest = command[index:].partition(";")[0]               # V.250 5.4.1: ";" ends an extended command
                m = re.match(r"(MS|GMI|GMM|GMR|GCAP|IPR|IFC|ICF|BDF|BPAR|XID|V23BC|V23DIR|CLIP)(\?|=\?|=.*)?$", rest)
                if not m:
                    return self._result("ERROR")
                name, arg = m.group(1), m.group(2) or ""
                index += len(rest)
                if name == "GMI":
                    output.extend(self._line(PRODUCT))
                elif name == "GMM":
                    output.extend(self._line(PRODUCT))
                elif name == "GMR":
                    output.extend(self._line(VERSION))
                elif name == "GCAP":
                    output.extend(self._line("+GCAP: +MS +CLIP"))
                elif name == "CLIP":
                    if arg == "?":
                        output.extend(self._line(f"+CLIP: {int(self.clip_enabled)}"))
                    elif arg == "=?":
                        output.extend(self._line("+CLIP: (0,1)"))
                    elif arg in ("=0", "=1"):
                        self.clip_enabled = arg == "=1"
                    else:
                        return self._result("ERROR")
                elif name == "MS":
                    if arg == "?":
                        ms = self.ms
                        output.extend(self._line(f"+MS: {ms['mod']},{ms['auto']},{ms['min']},{ms['max']}"))
                    elif arg == "=?":
                        output.extend(self._line("+MS: (B103,B212,V21,V22,V22B,V23,V32,V32B,V34,V90,V92),(0,1),"
                                                 "(300-56000),(300-56000)"))
                    else:
                        fields = arg[1:].split(",")
                        mod = fields[0].strip()
                        if mod not in MS_MODULATIONS:
                            return self._result("ERROR")
                        try:
                            auto = int(fields[1]) if len(fields) > 1 and fields[1] else self.ms["auto"]
                            lo = int(fields[2]) if len(fields) > 2 and fields[2] else self.ms["min"]
                            hi = int(fields[3]) if len(fields) > 3 and fields[3] else ms_max_for(mod, self.ms)
                        except ValueError:
                            return self._result("ERROR")
                        top = 56000 if mod in PCM_MODULATIONS else 33600     # V.90/V.92 downstream reaches 56000
                        if len(fields) > 4 or auto not in (0, 1) or not 300 <= lo <= hi <= top:
                            return self._result("ERROR")
                        selection = {"mod": mod, "auto": auto, "min": lo, "max": hi}
                        if mod in PCM_MODULATIONS:
                            try:
                                line_from_ms(selection)
                            except ValueError:                           # no rate of any kind in this range
                                return self._result("ERROR")
                            warm_pcm_caller_in_background()
                        self.ms = selection
                # V.250 +ICF controls asynchronous command/result framing.
                elif name == "ICF":
                    if arg == "?":
                        output.extend(self._line(f"+ICF: {self.icf[0]},{self.icf[1]}"))
                    elif arg == "=?":
                        formats = self._dte_character_formats or (3,)
                        parities = self._dte_parity_values or (3,)
                        output.extend(self._line(
                            f"+ICF: ({','.join(map(str, formats))}),"
                            f"({','.join(map(str, parities))})"))
                    elif arg.startswith("="):
                        fields = arg[1:].split(",")
                        if len(fields) > 2 or not fields[0]:
                            return self._result("ERROR")
                        try:
                            format_code = int(fields[0])
                            parity_code = int(fields[1]) if len(fields) == 2 and fields[1] else self.icf[1]
                        except ValueError:
                            return self._result("ERROR")
                        formats = self._dte_character_formats or (3,)
                        parities = self._dte_parity_values or (3,)
                        if (format_code not in formats or parity_code not in (0, 1, 2, 3)
                                or (format_code in (2, 5) and parity_code not in parities)):
                            return self._result("ERROR")
                        self.icf = (format_code, parity_code)
                    else:
                        return self._result("ERROR")
                elif name == "IFC":
                    if arg == "?":
                        output.extend(self._line(f"+IFC: {self.ifc[0]},{self.ifc[1]}"))
                    elif arg == "=?":
                        first = [0, 1, 2, 3] if self.supports_hardware_flow_control else [0, 1, 3]
                        second = [0, 1] + ([2] if self.supports_hardware_flow_control else [])
                        output.extend(self._line(
                            f"+IFC: ({','.join(map(str, first))}),({','.join(map(str, second))})"))
                    elif arg.startswith("="):
                        fields = arg[1:].split(",")
                        if len(fields) > 2:
                            return self._result("ERROR")
                        values = list(self.ifc)
                        try:
                            for field_index, field in enumerate(fields):
                                if field.strip():
                                    values[field_index] = int(field)
                        except ValueError:
                            return self._result("ERROR")
                        first_supported = (0, 1, 2, 3) if self.supports_hardware_flow_control else (0, 1, 3)
                        second_supported = (0, 1, 2) if self.supports_hardware_flow_control else (0, 1)
                        if values[0] not in first_supported or values[1] not in second_supported:
                            return self._result("ERROR")
                        self.ifc = tuple(values)
                        self.ifc_dte_paused = False
                    else:
                        return self._result("ERROR")
                elif name == "BDF":
                    if arg == "?":
                        output.extend(self._line(f"+BDF: {self.bell212_char_bits}"))
                    elif arg == "=?":
                        output.extend(self._line("+BDF: (9,10,11,12)"))
                    elif arg.startswith("="):
                        try:
                            value = int(arg[1:])
                        except ValueError:
                            return self._result("ERROR")
                        if value not in (9, 10, 11, 12):
                            return self._result("ERROR")
                        self.bell212_char_bits = value
                    else:
                        return self._result("ERROR")
                elif name == "BPAR":
                    if arg == "?":
                        output.extend(self._line(f"+BPAR: {self.bell212_parity}"))
                    elif arg == "=?":
                        output.extend(self._line("+BPAR: (E,O,M,S)"))
                    elif arg.upper() in ("=E", "=O", "=M", "=S"):
                        self.bell212_parity = arg[1:].upper()
                    else:
                        return self._result("ERROR")
                elif name == "V23BC":
                    if arg == "?":
                        output.extend(self._line(f"+V23BC: {int(self.v23_backward_channel)}"))
                    elif arg == "=?":
                        output.extend(self._line("+V23BC: (0,1)"))
                    elif arg in ("=0", "=1"):
                        self.v23_backward_channel = arg == "=1"
                    else:
                        return self._result("ERROR")
                elif name == "V23DIR":
                    if arg == "?":
                        output.extend(self._line(f"+V23DIR: {self.v23_software_loop_role}"))
                    elif arg == "=?":
                        output.extend(self._line("+V23DIR: (0,1)"))
                    elif arg in ("=0", "=1"):
                        self.v23_software_loop_role = int(arg[1])
                    else:
                        return self._result("ERROR")
                elif name == "XID":
                    if arg == "?":
                        output.extend(self._line(f"+XID: {int(self.v42_xid_fallback)}"))
                    elif arg == "=?":
                        output.extend(self._line("+XID: (0,1)"))
                    elif arg in ("=0", "=1"):
                        self.v42_xid_fallback = arg == "=1"
                    else:
                        return self._result("ERROR")
                elif name == "IPR":
                    if self._set_dte_baud is None or not self._dte_baud_rates:
                        return self._result("ERROR")
                    if arg == "?":
                        try:
                            current = self._get_dte_baud() if self._get_dte_baud else None
                        except (OSError, ValueError):
                            current = None
                        if current not in self._dte_baud_rates:
                            return self._result("ERROR")
                        output.extend(self._line(f"+IPR: {current}"))
                    elif arg == "=?":
                        output.extend(self._line(
                            f"+IPR: ({','.join(map(str, self._dte_baud_rates))})"))
                    elif arg.startswith("="):
                        try:
                            rate = int(arg[1:])
                        except ValueError:
                            return self._result("ERROR")
                        if rate not in self._dte_baud_rates:
                            return self._result("ERROR")
                        # The event loop applies this after writing the final
                        # result so the terminal receives OK at the old speed.
                        self._pending_dte_baud = rate
                    else:
                        return self._result("ERROR")
            elif current == "\\":
                if index >= len(command) or command[index] not in "NKB":
                    return self._result("ERROR")
                option = command[index]
                index += 1
                if option == "N":
                    # 0 raw, 1 lab ARQ (lab-to-lab only), 2 MNP (V.42 Annex A:
                    # MNP 2-4 class link request, falling back to raw), 3
                    # auto-reliable: try V.42/LAPM with a real peer, falling
                    # back to raw.
                    if index >= len(command) or command[index] not in "0123":
                        return self._result("ERROR")
                    self.error_control = int(command[index])
                    index += 1
                elif option == "K":
                    if index >= len(command) or command[index] not in "012345":
                        return self._result("ERROR")
                    self.break_control = int(command[index])
                    index += 1
                elif option == "B":
                    match = re.match(r"\d?", command[index:])
                    index += len(match.group())
                    if not self.online:
                        return self._result("ERROR")
                    destructive, expedited = v42_manual_break_options_for_k(
                        self.break_control)
                    # Hayes reliable-link behavior uses a fixed 300 ms BREAK,
                    # regardless of the raw-mode 100 ms multiplier n.
                    if not self.request_v42_break(length_ms=300,
                                                  destructive=destructive,
                                                  expedited=expedited):
                        return self._result("ERROR")
            elif current == "%":
                # %C0 / %C1: V.42bis data compression off / offered (only meaningful under \\N3)
                if index >= len(command) or command[index] not in "CE":
                    return self._result("ERROR")
                option=command[index]
                index += 1
                if option=='E' and index<len(command) and command[index]=='?':
                    output.extend(self._line(str(self.auto_rate_mode)))
                    index+=1
                    continue
                if index >= len(command) or command[index] not in ("01" if option=='C' else "012"):
                    return self._result("ERROR")
                if option=='C':self.compression = int(command[index])
                else:self.auto_rate_mode = int(command[index])
                index += 1
            elif current == "#":
                # USR #CID: caller ID presentation (0 off, 1 formatted, 2 unformatted, 3 formatted without NAME)
                m = re.match(r"CID(\?|=\?|=\d+)?", command[index:])
                if not m:
                    return self._result("ERROR")
                index += len(m.group())
                arg = m.group(1) or "=0"
                if arg == "?":
                    output.extend(self._line(str(self.cid_mode)))
                elif arg == "=?":
                    output.extend(self._line("(0-3)"))
                elif int(arg[1:]) <= 3:
                    self.cid_mode = int(arg[1:])
                else:
                    return self._result("ERROR")
            elif current in "TPRWM,;":
                continue
            else:
                return self._result("ERROR")

        return bytes(output) + self._result(result)


_DIAL_MODIFIERS = re.compile(r"[TPRWM@!,;()\-\s^]")


def sip_failure_result(reason: str) -> str:
    """Map why a SIP call attempt failed to the modem result code a user would expect.

    ``reason``: "sip CODE", then " cause N" (the ISDN cause of the response's Reason header, Q.850) and " after ringing"
    (a 180 came) where they apply. A cause that says who failed decides; the others leave it to the code. 603 (Decline) is
    also what Asterisk answers, with no cause or 16, when its dial plan rang a number out and then hangs up (a board that
    never answered was reported BUSY, 2026-12-26): a line that rang is not busy. A 603 with cause 21 was refused.
    """
    if reason in ("no line", "no response"):
        return "NO DIALTONE"                    # the trunk/proxy is unreachable or silent: there is no line to dial on
    if reason == "timeout":
        return "NO ANSWER"
    code, *more = reason.removeprefix("sip ").split(" ")
    cause = more[1] if more[:1] == ["cause"] else None
    if cause == "17":
        return "BUSY"                           # user busy
    if cause in ("18", "19", "20"):
        return "NO ANSWER"                      # no user responding, no answer from user, subscriber absent
    if cause in ("34", "38", "41", "42", "47"):
        return "NO DIALTONE"                    # no circuit, network out of order, failure, congestion, no resource
    if code == "603" and cause in (None, "16") and more[-2:] == ["after", "ringing"]:
        return "NO ANSWER"
    if code in ("486", "600", "603"):
        return "BUSY"                           # Busy Here / Busy Everywhere / Decline
    if code in ("503", "502", "504"):
        return "NO DIALTONE"                    # service unavailable, bad gateway, gateway timeout
    if code in ("480", "408"):
        return "NO ANSWER"                      # temporarily unavailable, request timeout
    return "NO CARRIER"


MS_MODULATIONS = ("B103", "B212", "V21", "V22", "V22B", "V23", "V32", "V32B", "V34", "V90", "V92")
PCM_MODULATIONS = ("V90", "V92")


def builtin_pcm_caller_profile(mod: str) -> dict:
    """The analogue-caller profile AT+MS=V92 (or V90) uses for outgoing calls: the profile shipped in profiles/
    (the one live V.92 calls use), with PCM upstream and the other V.92 additions off for V.90."""
    from pathlib import Path
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "profiles"
    try:
        with open(base / "v92-pcm-upstream-analogue-caller.json", encoding="utf-8") as stream:
            profile = json.load(stream)
    except (OSError, ValueError) as exc:
        # A ValueError ends the call with NO CARRIER and this reason; an OSError escaping call setup would leave
        # the modem silent (no result code at all).
        raise ValueError(f"{mod}: the built-in analogue-caller profile cannot be read ({exc})") from None
    if mod == "V90":
        profile = {k: v for k, v in profile.items() if not k.startswith("v92_")}
        profile["v92_pcm_upstream"] = False
    return profile


_PCM_WARM = {"started": False}


def warm_pcm_caller(profile_selected: bool = True) -> None:
    """What main() does before media for an analogue-caller profile, so the first V.90/V.92 call does not import
    or build tables on the RTP thread (see the warm-ups in main)."""
    if not profile_selected:
        return
    from v90_upstream_data import warmup_v90_receiver_power
    warmup_v90_receiver_power()
    import v42_lapm  # noqa: F401
    import v90_analogue_caller_engine  # noqa: F401
    from v34_datarx import prewarm_v34_receive_tables
    prewarm_v34_receive_tables()


def warm_pcm_caller_in_background() -> None:
    """AT+MS=V90/V92 after start: warm up once, off the command path."""
    if _PCM_WARM["started"]:
        return
    _PCM_WARM["started"] = True

    def work():
        try:
            warm_pcm_caller()
        except Exception as exc:                       # noqa: BLE001 -- a call still works, only slower at first
            print(f"[modem] V.90/V.92 warm-up failed: {exc}", file=sys.stderr, flush=True)
    threading.Thread(target=work, name="pcm-warmup", daemon=True).start()


# Highest rate of each +MS standard (config_schema.STANDARD_RATES lists them all).
MS_TOP_RATE = {"V92": 56000, "V90": 56000, "V34": 33600, "V32B": 14400, "V32": 9600, "V22B": 2400, "V22": 1200,
               "B212": 1200, "V23": 1200, "V21": 300, "B103": 300}
V92_UPSTREAM_TOP_RATE = 48000


def pcm_drns(lowest: int, highest: int) -> list[int]:
    """The V.90/V.92 downstream steps (DRN) whose rate lies in this range."""
    from v90_cp import downstream_rate  # noqa: PLC0415
    return [drn for drn in range(1, 23) if lowest <= downstream_rate(drn) <= highest]


def ms_max_for(mod: str, current: dict) -> int:
    """The highest rate when only the standard is changed (``AT+MS=V92``, or modem.modulation on its own).

    A limit below the old standard's top is the user's and stays. Otherwise the new standard starts at its own top:
    carrying V.34's 33600 into V.92 would switch 56k off now that the limit holds for it."""
    highest = int(current["max"])
    if highest >= MS_TOP_RATE.get(current["mod"], 0):
        highest = max(highest, MS_TOP_RATE[mod])
    return min(highest, 56000 if mod in PCM_MODULATIONS else 33600)


def limited_pcm_caller_profile(mod: str, highest: int, chain: dict) -> dict:
    """The built-in caller profile held to the +MS maximum, in both directions and after a fallback to V.34.

    We choose the downstream rate (our CP or CPu), and V.90's upstream follows the rate mask in our CP. V.92's PCM
    upstream is the digital modem's choice: the reference server sent 40000 to a caller whose Ja offered at most
    36000. So below 48000 a V.92 call uses V.90, where the limit can be kept."""
    v92 = mod == "V92" and highest >= V92_UPSTREAM_TOP_RATE
    profile = builtin_pcm_caller_profile("V92" if v92 else "V90")
    drn = pcm_drns(0, highest)[-1]
    profile["phase4_downstream_drn_cap"] = drn
    if v92:
        profile["v92_downstream_drn"] = min(int(profile["v92_downstream_drn"]), drn)
    profile["phase4_upstream_max_rate"] = min(highest, 33600) // 2400 * 2400
    profile["v34_fallback_max_rate"] = int(chain["v34_rate"])
    profile["v34_fallback_min_rate"] = int(chain["v34_min_rate"])
    return profile


def attach_ms_pcm_caller(session_args: dict, tx_role: str, explicit_profile) -> dict:
    """AT+MS=V90/V92: an outgoing call offers V.90/V.92 with the built-in caller profile (an explicit
    --v90-analogue-caller-profile wins); an incoming call answers as V.34. The marker never reaches the session."""
    configured = dict(session_args)
    pcm = configured.pop("ms_pcm", None)
    top = configured["chain"]["v34_rate"] if pcm is not None else 0
    if pcm is not None and tx_role != "originate" and pcm["min"] > top:
        raise ValueError(f"the +MS minimum of {pcm['min']} is above {top}, the most an incoming call can reach")
    if pcm is None or explicit_profile is not None or tx_role != "originate":
        return configured
    profile = limited_pcm_caller_profile(pcm["mod"], pcm["max"], configured["chain"])
    return attach_v90_analogue_caller_profile(configured, profile, tx_role)


def outside_ms_range(ms: dict, receive_rate: int) -> bool:
    """AT+MS=V90/V92: whether a call that trained at this receive rate, on V.90, V.92 or a fallback, breaks the range.

    Training may step the downstream down past the minimum, and nothing there knows of it. V.8 also offers V.34 when
    the range holds no V.34 rate. The other modulations never offer a rate outside the range."""
    return ms["mod"] in PCM_MODULATIONS and not int(ms["min"]) <= receive_rate <= int(ms["max"])


def line_from_ms(ms: dict) -> dict:
    """Turn an AT+MS selection (modulation, automode, min, max rate) into OnlineAudioSession arguments."""
    mod, hi = ms["mod"], ms["max"]
    if mod in PCM_MODULATIONS:
        # V.90/V.92: V.8 automode up to V.34 (what an analogue caller falls back to), and the marker that makes an
        # outgoing call offer PCM with the built-in caller profile (attach_ms_pcm_caller). A range without a PCM
        # rate leaves V.34.
        lo, hi = int(ms["min"]), int(hi)
        pcm = bool(pcm_drns(lo, hi))
        # V.90 and V.92 are offered inside V.34's V.8 menu, and V.90 sends upstream at V.34 rates. So V.34 stays in
        # when only a PCM rate is in range (28000 to 28000), at its highest rate below the maximum; the CONNECT
        # check (outside_ms_range) refuses a call that comes out there.
        line = line_from_ms(dict(ms, mod="V34", auto=1, max=min(hi, 33600),
                                 min=min(lo, min(hi, 33600) // 2400 * 2400) if pcm else lo))
        if pcm:
            line["ms_pcm"] = {"mod": mod, "min": lo, "max": hi}
        return line
    if ms.get("auto") and mod in ("V21", "V22", "V22B", "V32", "V32B", "V34"):
        # Automode: V.8 picks the best modulation both ends offer, no higher than the one selected here.
        from v8 import V8_MOD_V21, V8_MOD_V22, V8_MOD_V32, V8_MOD_V34  # noqa: PLC0415

        ceiling = {"V21": 0, "V22": 1, "V22B": 1, "V32": 2, "V32B": 2, "V34": 3}[mod]
        allow = ((V8_MOD_V22 if ceiling >= 1 else 0)
                 | (V8_MOD_V32 if ceiling >= 2 else 0)
                 | (V8_MOD_V34 if ceiling >= 3 else 0))
        lo = int(ms["min"])
        if lo <= 300 <= hi:
            allow |= V8_MOD_V21
        supported_v22 = tuple(rate for rate in (2400, 1200) if lo <= rate <= hi)
        supported_v32 = tuple(
            rate for rate in (14400, 12000, 9600, 7200, 4800)
            if lo <= rate <= min(hi, 9600 if mod == "V32" else 14400)
        )
        v34_max = min(hi, 33600) // 2400 * 2400
        v34_min = (lo + 2399) // 2400 * 2400
        v34_in_range = 2400 <= v34_min <= v34_max
        if not supported_v22:
            allow &= ~V8_MOD_V22
        if not supported_v32:
            allow &= ~V8_MOD_V32
        if not v34_in_range:
            allow &= ~V8_MOD_V34
        if mod == "V21" and not (allow & V8_MOD_V21):
            raise ValueError("V.21 automode supports 300 bit/s; requested range excludes it")
        if not allow:
            raise ValueError(f"{mod} automode range contains no supported modulation rate")
        if mod == "V22" and not supported_v22:
            raise ValueError("V.22 automode currently supports 1200 bit/s; requested range excludes it")
        if mod == "V22B" and not supported_v22:
            raise ValueError("V.22bis automode range excludes supported rates 1200 and 2400 bit/s")
        v22_rate = supported_v22[0] if supported_v22 else (2400 if hi >= 2400 else 1200)
        return {"line_mode": "chain", "chain": {
            "allow": allow, "v34_rate": max(2400, v34_max), "v34_min_rate": max(2400, v34_min),
            "v32_rates": supported_v32,
            "v22_rate": v22_rate, "v22_min_rate": lo}}
    if mod in ("B103",):
        if not int(ms["min"]) <= 300 <= hi:
            raise ValueError("Bell 103 supports 300 bit/s; requested range excludes it")
        return {"line_mode": "bell103", "negotiate": False}
    if mod == "V21":
        if not int(ms["min"]) <= 300 <= hi:
            raise ValueError("V.21 supports 300 bit/s; requested range excludes it")
        return {"line_mode": "v21"}
    if mod == "V23":
        if ms.get("auto"):
            raise ValueError("V.23 has no V.8 automode negotiation")
        lo = int(ms["min"])
        if lo > 1200 or hi < 600:
            raise ValueError("V.23 supports a 600- or 1200-baud forward channel")
        rate = 1200 if hi >= 1200 and lo <= 1200 else 600
        if lo > rate:
            raise ValueError("V.23 selected baud is below the configured minimum")
        return {"line_mode": "v23", "v23_rate": rate}
    if mod == "B212":
        lo = int(ms["min"])
        if lo > 1200 or hi < 1200:
            raise ValueError("Bell 212A currently requires a 1200 bit/s startup; requested range excludes it")
        return {"line_mode": "bell212a", "v22_rate": 1200, "v22_min_rate": lo}
    if mod == "V22":
        lo = int(ms["min"])
        rates = tuple(rate for rate in (1200, 600) if lo <= rate <= hi)
        if not rates:
            raise ValueError("V.22 requested range excludes supported rates 600 and 1200 bit/s")
        return {"line_mode": "v22bis", "v22_rate": rates[0], "v22_min_rate": lo}
    if mod == "V22B":
        lo = int(ms["min"])
        rates = tuple(rate for rate in (2400, 1200) if lo <= rate <= hi)
        if not rates:
            raise ValueError("V.22bis requested range excludes supported rates 1200 and 2400 bit/s")
        return {"line_mode": "v22bis", "v22_rate": rates[0], "v22_min_rate": lo}
    if mod in ("V32", "V32B"):
        lo = int(ms["min"])
        ceiling = min(hi, 9600 if mod == "V32" else 14400)
        rates = tuple(r for r in (14400, 12000, 9600, 7200, 4800) if lo <= r <= ceiling)
        if not rates:
            raise ValueError(f"{mod} requested range excludes supported rates 4800..{ceiling} bit/s")
        return {"line_mode": "v32", "v32_rates": rates}
    lo = int(ms["min"])
    v34_max = min(33600, hi) // 2400 * 2400
    v34_min = max(2400, (lo + 2399) // 2400 * 2400)
    if v34_min > v34_max:
        raise ValueError("V.34 requested range contains no supported data rate")
    return {"line_mode": "v34", "v34_rate": v34_max, "v34_min_rate": v34_min}


def default_error_control_for(line_mode: str, negotiate: bool) -> int:
    """Whether ``\\N`` defaults to the lab ARQ layer (1) or raw (0).

    The lab ARQ framing (lapm_lite.py) is not V.42, so a real modem neither
    understands it nor sends it: with it on, a real peer's plain data is
    thrown away as malformed ARQ frames (seen live against NIST). It is
    therefore on only where both ends are lab modems by construction -- the
    Bell 103 line mode with lab negotiation -- and off for every real-modem
    path. An explicit ``AT\\N1`` still enables it."""
    return 1 if line_mode == "bell103" and negotiate else 0


def attach_v90_digital_answerer_profile(session_args: dict,
                                        profile: dict | None,
                                        tx_role: str) -> dict:
    """Attach an explicit V.90 profile only to an answer-role V.8 chain.

    This keeps the feature opt-in at the production DCE boundary. It cannot
    silently enable V.90 on a direct V.34 call or on the analogue-caller role.
    """
    configured = dict(session_args)
    if profile is None:
        return configured
    from v90_dce_factory import v90_profile_call_roles

    if tx_role not in v90_profile_call_roles(profile, "answer"):
        raise ValueError(
            f"V.90 digital-answerer profile call_roles do not include the {tx_role} role")
    if configured.get("line_mode") != "chain":
        raise ValueError("V.90 digital answerer requires V.8 chain automode")
    chain = dict(configured.get("chain") or {})
    if "v90_digital_answerer" in chain:
        raise ValueError("V.90 digital-answerer profile was configured twice")
    chain["v90_digital_answerer"] = profile
    configured["chain"] = chain
    return configured


def load_v90_digital_answerer_profile(path: str | None, *, law: str) -> dict | None:
    """Load and validate the optional answerer profile during DCE startup."""
    if path is None:
        return None
    with open(path, encoding="utf-8") as stream:
        profile = json.load(stream)
    if not isinstance(profile, dict):
        raise ValueError("V.90 digital-answerer profile file must contain a JSON object")
    from v90_dce_factory import install_v90_digital_answerer, v90_profile_call_roles

    # Run the same validation used when V8Chain is created, so malformed or
    # incompatible profiles fail before the modem accepts calls.
    for role in v90_profile_call_roles(profile, "answer"):
        probe = {"v90_digital_answerer": profile}
        install_v90_digital_answerer(probe, tx_role=role, law=law)
    return profile


def attach_v90_analogue_caller_profile(session_args: dict,
                                       profile: dict | None,
                                       tx_role: str) -> dict:
    """Carry the experimental caller profile into session construction.

    The V8Chain installer enables it only for outbound sessions, allowing a
    DCE with both SIP listener and dial target to keep its normal answer role.
    """
    configured = dict(session_args)
    if profile is None:
        return configured
    # One DCE may both originate and answer. The profile is a caller offer,
    # so retain it in process configuration but attach it only to outbound
    # sessions; incoming calls keep the ordinary answer capabilities.
    if configured.get("line_mode") != "chain":
        raise ValueError("V.90 analogue caller requires V.8 chain automode")
    chain = dict(configured.get("chain") or {})
    if "v90_analogue_caller" in chain:
        raise ValueError("V.90 analogue-caller profile was configured twice")
    chain["v90_analogue_caller"] = profile
    configured["chain"] = chain
    return configured


def load_v90_analogue_caller_profile(path: str | None, *, law: str) -> dict | None:
    """Load and validate the opt-in Phase 2 caller prototype profile."""
    if path is None:
        return None
    with open(path, encoding="utf-8") as stream:
        profile = json.load(stream)
    if not isinstance(profile, dict):
        raise ValueError("V.90 analogue-caller profile file must contain a JSON object")
    from v90_dce_factory import install_v90_analogue_caller, v90_profile_call_roles

    probe = {"v90_analogue_caller": profile}
    install_v90_analogue_caller(
        probe, tx_role=v90_profile_call_roles(profile, "originate")[0], law=law)
    engine = probe["v90_engine_factory"](
        role="analogue-caller",
        negotiation={"pcm_negotiated_bits": 1 << 5},
        media_at=0, media_origin=0.0)
    engine.close()
    return profile


def v42_default_parameters_for(tx_role: str, number: str,
                                numbers: tuple[str, ...]) -> bool:
    """Whether an originated call to ``number`` starts LAPM with standard defaults."""
    return (tx_role == "originate" and bool(number)
            and normalize_dial_number(number) in {normalize_dial_number(n) for n in numbers})


def normalize_dial_number(dial_string: str) -> str:
    """Strip Hayes dial modifiers (tone/pulse mode, pauses, flash) from a
    dial string, leaving the digits/*/# an FXO line or SIP extension needs."""
    return _DIAL_MODIFIERS.sub("", dial_string)


class DeferredV42Release:
    """Track when a local call may be torn down after LAPM DISC release."""

    def __init__(self) -> None:
        self.deadline: float | None = None

    @property
    def pending(self) -> bool:
        return self.deadline is not None

    def request(self, session, *, now: float | None = None) -> bool:
        """Start orderly release, returning False when immediate teardown is needed."""
        if session is None or not session.request_v42_release():
            self.deadline = None
            return False
        started = time.monotonic() if now is None else now
        bound = max(0.0, float(session.v42_release_timeout()))
        self.started = started
        self.deadline = started + bound
        print(f"[dce] local hangup: LAPM release (DISC) started, safety bound {bound:.2f} s",
              file=sys.stderr, flush=True)
        return True

    def ready(self, session, *, now: float | None = None) -> bool:
        """Whether release completed or its bounded safety deadline expired."""
        if self.deadline is None:
            return False
        current = time.monotonic() if now is None else now
        if session is None:
            outcome = "session gone"
        elif session.v42_release_complete():
            outcome = "complete"
        elif current >= self.deadline:
            outcome = "safety bound expired"
        else:
            return False
        started = getattr(self, "started", None)
        took = "" if started is None else f" after {current - started:.2f} s"
        print(f"[dce] local hangup: LAPM release {outcome}{took}", file=sys.stderr, flush=True)
        return True

    def clear(self) -> None:
        self.deadline = None


def run_pty(
    link: str | None,
    sip_host: str | None = None,
    sip_port: int = 5062,
    media_host: str = "127.0.0.1",
    media_port: int = 16000,
    dial_host: str | None = None,
    dial_port: int = 5060,
    negotiate: bool = True,
    line_mode: str = "bell103",
    v22_rate: int = 1200,
    v42_frame_size: int | None = None,
    v42_default_parameters_numbers: tuple[str, ...] = (),
    tcp_listen: str | None = None,
    tcp_baud_control: bool = False,
    serial_tcp: str | None = None,
    serial_tcp_baud_control: bool = False,
    serial_rfc2217: str | None = None,
    sip_user: str | None = None,
    caller_number: str | None = None,
    sip_register: str | None = None,
    sip_contact_host: str | None = None,
    profile_file: str | None = None,
    nvram=None,
    serial_backend=None,
    control=None,
    iax_host: str | None = None,
    iax_port: int = 4569,
    iax_user: str | None = None,
    iax_password: str | None = None,
    v90_digital_answerer_profile_file: str | None = None,
    v90_analogue_caller_profile_file: str | None = None,
) -> None:
    # SpanDSP's V.22bis runs its own handshake, so lab negotiation is off,
    # but CONNECT is still deferred until it trains.
    announce_later = negotiate or line_mode in (
        "v21", "v22bis", "bell212a", "auto", "v32", "v34", "ms", "chain"
    )
    if v90_digital_answerer_profile_file and not sip_host:
        raise ValueError("V.90 digital answerer profile requires the SIP user agent")
    if v90_digital_answerer_profile_file and line_mode not in ("chain", "ms"):
        raise ValueError("V.90 digital answerer profile requires --line-mode chain or ms")
    if v90_analogue_caller_profile_file and not sip_host:
        raise ValueError("V.90 analogue caller profile requires SIP bind and outbound dial targets")
    if v90_analogue_caller_profile_file and line_mode != "chain":
        raise ValueError("V.90 analogue caller profile requires --line-mode chain")
    negotiate = negotiate and line_mode == "bell103"
    arq_default = 3 if os.environ.get("EL_MODEM_FACTORY_NATIVE") == "1" else default_error_control_for(line_mode, negotiate)
    from serial_port import PtySerial, TcpSerial, open_port_warning  # noqa: PLC0415

    if serial_backend is not None:
        ser = serial_backend() if callable(serial_backend) else serial_backend
    elif serial_rfc2217:
        from modem_serial_rfc2217 import Rfc2217Serial  # noqa: PLC0415

        rfc_host, rfc_port = serial_rfc2217.rsplit(":", 1)
        ser = Rfc2217Serial(rfc_host, int(rfc_port))
        warning = open_port_warning(*ser.address())
        if warning:
            print(f"[dce] {warning}", file=sys.stderr, flush=True)
    elif serial_tcp:
        tcp_h, tcp_p = serial_tcp.rsplit(":", 1)
        ser = TcpSerial(tcp_h, int(tcp_p),
                        baud_control_port=int(tcp_p) + 1 if serial_tcp_baud_control else None)
    else:
        ser = PtySerial(link)
    slave_name = ser.name
    terminal_dropped = lambda: None          # replaced once the SIP side exists
    waiting_output = bytearray()            # what the serial port's own queue had no room for, in order
    ifc_output_hold = bytearray()
    ifc_output_hold_limit = 1 << 20
    pacer = ReceivePacer()

    def serial_write(data):
        """Hand the serial port what its queue has room for, behind what already waits. Returns the octets it took."""
        if waiting_output:
            del waiting_output[:port_takes(waiting_output)]
            if waiting_output:
                return 0
        if not data:
            return 0
        if control is not None and data: control.rd_until = time.monotonic()+.15
        return port_takes(data)

    def port_takes(data):
        """A port says only that a write does not fit, not what would: smaller ones find the room there is."""
        taken, size = 0, len(data)
        while taken < len(data) and size:
            chunk = bytes(data[taken:taken + size])
            try:
                ser.write(chunk)
                taken += len(chunk)
            except BufferError:
                size //= 2
        return taken

    def release_paced():
        """Everything that only waits for its turn goes out now; what the terminal itself has paused stays."""
        pacer.reset()
        queued = None
        while ifc_output_hold and len(ifc_output_hold) != queued:
            queued = len(ifc_output_hold)
            flush_ifc_output_hold()

    def terminal_is_owed():
        """The far end's last words are still here because the terminal does not take them: paused, or in command mode."""
        release_paced()
        return bool(ifc_output_hold or remote_break_post_data or escaped or break_is_owed()
                    or data_mode and escape_detector.complete())        # its OK

    def break_is_owed():
        """The far end's BREAK is on the terminal's line now, or waits for the data before it. One this terminal can
        never be given is not waited for, nor what is queued behind it."""
        if remote_break_deadline > time.monotonic():
            return True
        event = remote_break_waiting[0] if remote_break_waiting else {}
        if (not event or event.get("dte_action_applied") or event.get("dte_action_failed")
                or event.get("dte_action_refused") or getattr(ser, "send_break", None) is None):
            return False
        return bool(event.get("destructive") or event.get("expedited") or getattr(ser, "output_pending", None))

    def break_goes_first():
        """A BREAK waits for the characters that came before it, so what came after it waits for the BREAK. Not for one
        that this terminal cannot be given."""
        event = remote_break_waiting[0] if remote_break_waiting else None
        if (event is None or event.get("dte_action_applied") or event.get("dte_action_failed")
                or event.get("dte_action_refused") or getattr(ser, "send_break", None) is None):
            return False
        pending = getattr(ser, "output_pending", None)
        try:
            return pending is not None and pending() is not None
        except OSError:
            return False

    def let_terminal_send():
        """What a call had stopped the terminal for goes with the call: no later one would send this XON."""
        if getattr(online_session, "xoff_asserted", False):         # whatever +IFC and &K say by now
            online_session.xoff_asserted = False
            term_write(bytes((XON,)))

    def term_write(data):
        if pacer.speed is not None:
            release_paced()                                 # what the line has brought comes before our own words
        rest = data[serial_write(data):]                    # the terminal does not read: it gets this when it does
        if len(waiting_output) + len(rest) <= ifc_output_hold_limit:
            waiting_output.extend(rest)

    def new_dce():
        supported_rates = getattr(ser, "supported_dte_baud_rates", None)
        supported_formats = getattr(ser, "supported_dte_character_formats", None)
        set_rate = getattr(ser, "set_dte_baud", None)
        get_rate = getattr(ser, "get_dte_baud", None)
        set_format = getattr(ser, "set_dte_character_format", None)
        try:
            rates = tuple(supported_rates()) if callable(supported_rates) else ()
        except (OSError, ValueError):
            rates = ()
        try:
            formats, parities = supported_formats() if callable(supported_formats) else ((), ())
        except (OSError, ValueError):
            formats, parities = (), ()
        return AtDce(
            supports_hardware_flow_control=bool(getattr(ser, "supports_modem_control", False)),
            set_dte_baud=set_rate if callable(set_rate) and rates else None,
            get_dte_baud=get_rate if callable(get_rate) else None,
            dte_baud_rates=rates,
            set_dte_character_format=set_format if callable(set_format) else None,
            dte_character_formats=tuple(formats),
            dte_parity_values=tuple(parities),
        )

    def apply_character_format():
        wanted = dce.take_pending_dte_character_format()
        if wanted is not None and not ser.set_dte_character_format(*wanted):
            print(f"[dce] failed to apply DTE framing {wanted}", file=sys.stderr, flush=True)

    media_socket: socket.socket | None = None
    sip_server: SipIncomingCallServer | None = None
    iax_transport: IaxTransport | None = None
    iax_media_socket: IaxMediaSocket | None = None
    registration = None
    registration_key = None
    final_hangup: Callable[[], None] = lambda: None     # set once the SIP side exists; sends BYE on shutdown
    orderly_release = DeferredV42Release()
    # Terminal input typed while LAPM's DISC/UA release drains after ATH or a
    # DTR drop. It runs once the release ends, as on a modem that takes a moment
    # to go on hook; it used to be answered with a bare ERROR and discarded
    # (demo finding 8: AT&F right after ATH0).
    held_during_release = bytearray()
    typed_ahead = b""                       # what came in one read after a command line: each line sees the state
                                            # the one before it made (ATH0's release, ATO's data mode, a dial)
    terminal_read_at = -math.inf            # when we last looked at the terminal's port
    command_ended_at = -math.inf            # when the last command line came
    dce: AtDce
    if tcp_listen and not serial_tcp:
        # Serial port over TCP for terminal programs outside the container (see serial_bridge.py).
        from serial_bridge import serve_pty_over_tcp  # noqa: PLC0415

        tcp_host, tcp_port = tcp_listen.rsplit(":", 1)
        serve_pty_over_tcp(link or slave_name, tcp_host, int(tcp_port),
                           baud_control_port=int(tcp_port) + 1 if tcp_baud_control else None)
    # SIP callbacks arrive on the SIP threads. Ending the online session from there changed
    # ``online_session`` and the DTE state under a main loop that was using it (one run died
    # with an AttributeError at poll_automatic_rate), so those callbacks are posted here and
    # run by the main loop between passes.
    main_loop_calls: SimpleQueue = SimpleQueue()

    def run_on_main_loop(function):
        def post(*args):
            main_loop_calls.put((function, args))
        return post

    if sip_host or iax_host or profile_file or nvram is not None:
        media_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        from udp_reset import no_udp_reset
        no_udp_reset(media_socket)      # a far end's closed RTP port must not end the worker (Windows WSAECONNRESET)
        media_socket.bind((media_host, media_port))
        media_socket.setblocking(False)
        kernel_timestamps=False
        if sys.platform.startswith('linux') and hasattr(media_socket,'recvmsg'):
            try:
                media_socket.setsockopt(socket.SOL_SOCKET,35,1)  # SO_TIMESTAMPNS on Linux
                kernel_timestamps=True
            except OSError:pass
        dce = new_dce()
        dce.default_error_control = dce.error_control = arq_default
        dce.net_defaults = {
            100: dial_host or "", 101: str(dial_port), 102: sip_user or "",
            103: (os.environ.get("EL_MODEM_SIP_PASSWORD") or os.environ.get("SOFTMODEM_SIP_PASSWORD") or "") if sip_user else "",
            104: sip_register or "", 105: caller_number or "", 106: sip_contact_host or "",
            110: iax_host or "", 111: str(iax_port), 112: iax_user or "",
            113: iax_password or "", 114: caller_number or "", 115: "1" if iax_user else "0",
            120: "1" if os.environ.get("EL_MODEM_NETWORK_TRUNK", "sip").lower() == "iax" else "0",
        }
        if nvram is not None:
            dce.attach_nvram(nvram)                     # el-modem.toml (config_nvram.TomlNvram)
        else:
            dce.load_profiles(profile_file)
        if dce.ms.get("mod") in PCM_MODULATIONS:
            warm_pcm_caller_in_background()             # the saved +MS is V.90/V.92: ready before the first call
        sip_g711_codec = os.environ.get("EL_MODEM_SIP_G711_CODEC", "pcmu").lower()
        if sip_g711_codec not in ("pcmu", "pcma"):
            raise ValueError("EL_MODEM_SIP_G711_CODEC must be 'pcmu' or 'pcma'")
        v90_digital_answerer_profile = load_v90_digital_answerer_profile(
            v90_digital_answerer_profile_file, law=sip_g711_codec)
        v90_analogue_caller_profile = load_v90_analogue_caller_profile(
            v90_analogue_caller_profile_file, law=sip_g711_codec)
        from v90_dce_factory import v90_profile_call_roles
        for profile, default in ((v90_digital_answerer_profile, "answer"),
                                 (v90_analogue_caller_profile, "originate")):
            if (profile is not None and not dial_host
                    and "originate" in v90_profile_call_roles(profile, default)):
                raise ValueError("A V.90 profile for outbound calls requires SIP bind and outbound dial targets")

        def sip_packetization_ms() -> int:
            selected = dce.ms.get("mod", "") if line_mode == "ms" else line_mode
            return 10 if selected.upper() == "V23" else 20

        apply_character_format()
        dce.terminal_kind = getattr(ser, "terminal_kind", "PTY")
        dce.config_lines = [
            f"SERIAL: {ser.name}",
            f"LINE MODE: {line_mode.upper()}" + (f" V.22 {v22_rate}" if line_mode == "v22bis" else ""),
            f"SIP: LISTEN {sip_host}:{sip_port}  RTP {media_host}:{media_port}" if sip_host else "SIP: DISABLED",
            f"IAX: {iax_host}:{iax_port}" if iax_host else "IAX: DISABLED",
            f"DIAL VIA: {dial_host or 'NONE'}:{dial_port}" + (f" AS {sip_user}" if sip_user else ""),
            f"SIP G.711: {sip_g711_codec.upper()}" if sip_host else "SIP G.711: N/A",
            f"REGISTRAR: {sip_register}" if sip_register else "REGISTRAR: NONE",
            f"V.42 FRAME SIZE: {v42_frame_size or 'from rate x round trip'}",
        ]
        dce.defer_connect = announce_later
        if sip_host:
            sip_server = SipIncomingCallServer(
                host=sip_host,
                port=sip_port,
                media_host=media_host,
                media_port=media_port,
                packetization_ms=sip_packetization_ms(),
                supported_audio_codecs=(
                    (sip_g711_codec, "pcma" if sip_g711_codec == "pcmu" else "pcmu")
                ),
                on_incoming=lambda: dce.begin_incoming_call(sip_server.last_caller),
                on_ring=dce.notify_incoming_ring,
                busy=lambda: dce.busy_out,
                on_hangup=lambda: dce.notify_call_progress("NO CARRIER"),
            )

        active_outbound: SipOriginateCall | None = None
        call_streams: set[tuple] = set()     # every (source, SSRC) heard since the current call was dialled
        stale_streams: set[tuple] = set()    # the previous call's streams: dropped, never the next call's
        preanswer = PreAnswerCapture()      # with --capture: each outgoing call's audio before answer
        sip_answer: object | None = None    # the SIP answer whose ACK is awaited
        iax_dial_pending = False
        iax_media_active = False
        iax_registered = False      # drives the MR lamp on the IAX path
        online_session: OnlineAudioSession | None = None
        software_loop = None
        local_digital_loop = False
        arq_session: ArqSession | None = None
        data_mode = False
        connect_pending = False
        call_ms = dce.ms                        # the +MS selection this call started with
        bell_dte_framing_active = False
        escape_detector = EscapeSequenceDetector()

        def set_bell_dte_framing(enabled: bool) -> bool:
            """Switch a native UART between command and Bell 212A data framing."""
            nonlocal bell_dte_framing_active
            if enabled:
                if online_session is None or getattr(online_session._v22, "profile", None) != "bell212a":
                    return True
                setter = getattr(ser, "set_bell212_dte_format", None)
                if not callable(setter):
                    return True  # byte-stream and PTY endpoints have no UART framing bits
                if not setter(dce.bell212_char_bits, dce.bell212_parity):
                    return False
                bell_dte_framing_active = True
                return True
            if not bell_dte_framing_active:
                return True
            setter = getattr(ser, "set_dte_character_format", None)
            restored = callable(setter) and setter(*dce.icf)
            if restored:
                bell_dte_framing_active = False
            return bool(restored)

        def start_online_session(
            tx_role: str, rx_role: str, remote_rtp: tuple[str, int],
            g711_codec: str = "pcmu",
        ) -> None:
            nonlocal online_session, arq_session, data_mode, connect_pending
            nonlocal remote_break_deadline
            nonlocal remote_break_waiting, remote_break_post_data
            nonlocal break_transport_warning, call_ms
            call_ms = dict(dce.ms)
            if tx_role == "originate":
                preanswer.stop()                  # answered: the call-progress audio of this dial ends here
            if online_session is not None:
                release_paced()
                let_terminal_send()
                dce.count_dte_rx_dropped(len(escaped) + len(ifc_output_hold)
                                         + len(remote_break_post_data))
                if not set_bell_dte_framing(False):
                    print("[dce] failed to restore command-mode DTE framing before retrain",
                          file=sys.stderr, flush=True)
                dce.call_ended("HANGUP", online_session.link_stats() if dce.online else None)
                online_session.stop()
            try:
                session_args = dict(
                    negotiate=negotiate, line_mode=line_mode, v22_rate=v22_rate,
                    g711_codec=g711_codec,
                )
                if line_mode == "ms":                   # AT+MS= picks the modulation for this call
                    session_args.update(line_from_ms(dce.ms))
                session_args = attach_v90_digital_answerer_profile(
                    session_args, v90_digital_answerer_profile, tx_role)
                session_args = attach_v90_analogue_caller_profile(
                    session_args, v90_analogue_caller_profile, tx_role)
                session_args = attach_ms_pcm_caller(session_args, tx_role, v90_analogue_caller_profile)
                if session_args.get("line_mode") == "v23":
                    session_args["v23_backward_channel"] = dce.v23_backward_channel
                if session_args.get("line_mode") in ("v22bis", "auto"):
                    session_args["guard_tone"] = dce.guard_tone
                if session_args.get("line_mode") == "bell212a":
                    session_args["bell212_char_bits"] = dce.bell212_char_bits
                    session_args["bell212_parity"] = dce.bell212_parity
                    session_args["bell212_dte_baud"] = bell212_dte_baud_for_serial(ser)
                    session_args["bell212_leased_line"] = dce.bell212_line_type == 1
                if dce.calling_tone_once:               # `^`: consumed here, this call only
                    # V.21 already has the mandatory automatic V.25 caller
                    # sequence; the legacy `^` option only adds the tone to
                    # Bell 103 calls, where no V.25 procedure is implicit.
                    if session_args.get("line_mode") != "v21":
                        session_args["calling_tone"] = True
                    dce.calling_tone_once = False
                online_session = OnlineAudioSession(
                    (iax_media_socket if iax_media_active else media_socket),
                    remote_rtp, tx_role, rx_role,
                    **session_args,
                    v42=(dce.error_control == 3), v42_frame_size=v42_frame_size,
                    v42bis=bool(dce.compression), v42_xid_fallback=dce.v42_xid_fallback,
                    v42_default_parameters=v42_default_parameters_for(
                        tx_role, dce._number, v42_default_parameters_numbers),
                    mnp=(dce.error_control == 2),
                    wait_for_carrier=float(dce.registers.get(7, 0) or 0) or None,
                )
            except ValueError as exc:               # e.g. v32 cannot answer
                print(f"[modem] {exc}", file=sys.stderr, flush=True)
                online_session = None
                dce.notify_call_progress("NO CARRIER")
                return
            # Outgoing: watch the answered call for a voice until a modem answer signal is heard.
            dce.answered_voice_watch = AnsweredCallVoiceWatch() if tx_role == "originate" else None
            online_session.answered_voice_watch = dce.answered_voice_watch
            online_session.start()
            escaped.clear()
            ifc_output_hold.clear()
            local_break_requests.reset()
            remote_break_waiting.clear()
            if getattr(ser, "forget_prepared_breaks", None) is not None:
                ser.forget_prepared_breaks()
            remote_break_deadline = 0.0
            remote_break_post_data.clear()
            break_transport_warning = False
            dce.ifc_dte_paused = False
            # With negotiation on, CONNECT is announced from the main loop
            # once the modulation (and so the line speed) is settled.
            connect_pending = announce_later
            pre_connect_rx.clear()
            dce.connect_speed = 300
            dce.connect_suffix = ""
            arq_session = ArqSession() if dce.error_control == 1 else None
            data_mode = True
            escape_detector.__init__()

        def end_online_session() -> None:
            nonlocal online_session, arq_session, data_mode, connect_pending, iax_media_active
            nonlocal remote_break_deadline
            nonlocal remote_break_waiting, remote_break_post_data
            nonlocal break_transport_warning
            session=online_session
            let_terminal_send()
            if not set_bell_dte_framing(False):
                print("[dce] failed to restore command-mode DTE framing", file=sys.stderr, flush=True)
            online_session = None
            arq_session = None
            data_mode = False
            connect_pending = False
            orderly_release.clear()
            iax_media_active = False
            release_paced()                         # the far end's last words, before NO CARRIER
            dce.count_dte_rx_dropped(len(escaped) + len(ifc_output_hold)
                                     + len(remote_break_post_data) + len(pre_connect_rx))
            pre_connect_rx.clear()
            escaped.clear()
            ifc_output_hold.clear()
            local_break_requests.reset()
            remote_break_waiting.clear()
            if getattr(ser, "forget_prepared_breaks", None) is not None:
                ser.forget_prepared_breaks()
            remote_break_deadline = 0.0
            remote_break_post_data.clear()
            break_transport_warning = False
            dce.calling_tone_once = False
            if session is not None:
                session.set_dte_receive_busy(False)
                session.stop()

        def resume_online() -> None:
            nonlocal data_mode
            if online_session is not None:
                if not set_bell_dte_framing(True):
                    print("[dce] failed to restore Bell 212A data framing", file=sys.stderr, flush=True)
                    unified_hangup()
                    dce.notify_call_progress("NO CARRIER")
                    return
                held = escaped.flush()
                data_mode = True
                if held:
                    term_write(held)
                    dce.count_chars(received=len(held))

        dce.attach_resume_online(resume_online)
        dce.attach_online_control(lambda parameter: online_session is not None
                                  and online_session.request_online_control(parameter))
        dce.attach_v42_break_action(
            lambda **options: (online_session is not None and dce.online
                               and online_session.v42_break_available()
                               and local_break_requests.enqueue(**options)))

        def software_test_loop_action(enabled: bool) -> bool:
            nonlocal software_loop, data_mode
            if enabled:
                if online_session is not None or software_loop is not None:
                    return False
                try:
                    selected = (line_from_ms(dce.ms) if line_mode == "ms"
                                else {"line_mode": line_mode})
                    profile = selected.get("line_mode")
                    if profile == "v23":
                        from v23 import V23SoftwareAudioLoop  # noqa: PLC0415

                        software_loop = V23SoftwareAudioLoop(
                            forward_baud=selected.get("v23_rate", 1200),
                            calling_party=(dce.v23_software_loop_role == 0),
                            backward_channel=dce.v23_backward_channel,
                        )
                    elif profile in ("v21", "bell103"):
                        from bell103_engine import SoftwareFskAudioLoop  # noqa: PLC0415

                        software_loop = SoftwareFskAudioLoop(
                            standard=profile, calling_party=True)
                    elif profile in ("v22bis", "bell212a"):
                        from v22_audio_loop import V22SoftwareAudioLoop  # noqa: PLC0415

                        loop_rate = (1200 if profile == "bell212a"
                                     else selected.get("v22_rate", v22_rate))
                        software_loop = V22SoftwareAudioLoop(
                            bit_rate=loop_rate,
                            calling_party=True,
                            profile="bell212a" if profile == "bell212a" else None,
                        )
                    else:
                        return False
                except (ImportError, ValueError):
                    software_loop = None
                    return False
                dce.connect_speed = getattr(
                    software_loop, "forward_baud",
                    getattr(software_loop, "bit_rate", 300))
                dce.connect_suffix = "/SW-LOOP"
                modulation = (
                    software_loop.status()["standard"]
                    if profile in ("v22bis", "bell212a") else {
                        "v23": "V.23", "v21": "V.21", "bell103": "Bell 103",
                    }[profile]
                )
                dce.connect_modulation = f"{modulation} software audio loop"
                dce.software_test_loop_state = "software-audio-loop"
                data_mode = True
                return True
            if software_loop is not None:
                close_loop = getattr(software_loop, "close", None)
                if close_loop is not None:
                    close_loop()
                software_loop = None
                data_mode = False
                dce.connect_suffix = ""
                dce.connect_modulation = ""
                dce.software_test_loop_state = "off"
                escape_detector.__init__()
            return True

        dce.attach_software_test_loop(software_test_loop_action)

        def _terminal_dropped() -> None:
            """The terminal program closed the port: what a DTR drop does on a real modem, per &D."""
            nonlocal data_mode
            mode = dce.dtr_behavior
            busy = (online_session is not None or dce.online or dce.outgoing_pending or dce._answering
                    or local_digital_loop or software_loop is not None)
            if mode == 0 or not busy and mode < 3:
                return
            if mode == 1:
                if not set_bell_dte_framing(False):
                    print("[dce] failed to restore command-mode DTE framing", file=sys.stderr, flush=True)
                    request_local_hangup()
                    return
                data_mode = False               # &D1: back to command mode, the connection stays up
                term_write(dce._result("OK"))
                return
            request_local_hangup()              # &D2/&D3: orderly LAPM release, then hang up
            dce.online = False
            dce._answering = False
            dce.outgoing_pending = False
            set_bell_dte_framing(False)
            data_mode = False
            if mode == 3:
                dce._factory_reset()

        terminal_dropped = _terminal_dropped

        def report_outgoing_progress(result: str) -> None:
            # BUSY/VOICE are DSP-derived final outcomes from call-progress
            # audio; the underlying SIP INVITE is otherwise still open
            # (Asterisk itself hasn't ended it yet), so tear it down here
            # rather than leaving it dangling until the far end times out.
            nonlocal active_outbound
            if result in FINAL_CALL_RESULTS:
                preanswer.stop()
            if result in ("BUSY", "VOICE") and active_outbound is not None:
                call = active_outbound
                active_outbound = None
                dce.notify_call_progress(result)
                call.hangup()
            else:
                dce.notify_call_progress(result)

        def unified_hangup() -> None:
            nonlocal active_outbound
            nonlocal software_loop, data_mode, local_digital_loop, sip_answer
            sip_answer = None                       # an ACK still on its way must not start a session now
            orderly_release.clear()
            try:
                end_online_session()
            finally:
                close_loop = getattr(software_loop, "close", None)
                if close_loop is not None:
                    close_loop()
                software_loop = None
                local_digital_loop = False
                data_mode = False
                dce.software_test_loop_state = "off"
                call=active_outbound
                active_outbound = None
                if call is not None:
                    call.hangup()
                elif sip_server is not None:
                    sip_server.hangup()
                if iax_transport is not None and iax_transport.call_id is not None:
                    iax_transport.hangup()

        def request_local_hangup() -> None:
            """Let LAPM's DISC/UA exchange finish before ending a local call."""
            nonlocal data_mode, arq_session
            session = online_session
            _note_call_end(session, "local-hangup")
            if orderly_release.request(session):
                # ATH/DTR has returned the DTE to command mode. Keep the media
                # pump alive so DISC and its response traverse the modem DSP.
                if not set_bell_dte_framing(False):
                    print("[dce] failed to restore command-mode DTE framing", file=sys.stderr, flush=True)
                    unified_hangup()
                    return
                data_mode = False
                arq_session = None
                return
            unified_hangup()

        def answer_incoming() -> bool | None:
            nonlocal iax_media_active, sip_answer
            if iax_transport is not None and iax_transport.incoming_call_id is not None:
                answered = iax_transport.answer()
                if answered:
                    iax_media_active = True
                return answered
            if sip_server is not None:
                # AT+MS can be changed after startup but before ATA; advertise
                # the selected mode's packet interval in the 200 OK SDP.
                sip_server.packetization_ms = sip_packetization_ms()
            attempt = sip_answer = object()
            if sip_server is None or not sip_server.answer(run_on_main_loop(lambda: sip_answered(attempt))):
                sip_answer = None
                return False
            return None                             # the terminal stays usable while the ACK is awaited

        def sip_answered(attempt: object) -> None:
            """The caller's ACK arrived: the call is up. Runs on the main loop, so the call may be over by now."""
            nonlocal sip_answer
            if attempt is not sip_answer:
                return
            sip_answer = None
            remote_rtp = sip_server.remote_rtp()
            if remote_rtp is None:
                return                              # the caller hung up right after its ACK: NO CARRIER follows
            start_online_session(
                "answer", "originate", remote_rtp,
                g711_codec=sip_server.negotiated_codec or "pcmu",
            )
            if online_session is None:
                unified_hangup()                    # it could not start, and has said NO CARRIER
            elif not dce.complete_answer():         # AT&F or ATZ typed meanwhile
                unified_hangup()
                dce.notify_call_progress("NO CARRIER")

        def forget_sip_answer() -> None:
            nonlocal sip_answer
            sip_answer = None

        dce.attach_call_control(answer_incoming, request_local_hangup)
        final_hangup = unified_hangup
        if sip_server is not None:
            sip_server.on_hangup = run_on_main_loop(
                lambda: (_note_call_end(online_session, "remote-hangup"), forget_sip_answer(), end_online_session(),
                         dce.notify_call_progress("NO CARRIER")))
            sip_server.start()
        def apply_network() -> None:
            """Apply active SIP registration and IAX endpoint settings."""
            nonlocal registration, registration_key, iax_transport, iax_media_socket, iax_registered
            net = dce.net
            key = (net[104], net[102], net[103], net[106] or sip_host) if net[104] and net[102] else None
            if key != registration_key:
                if registration is not None:
                    registration.stop()
                    registration = None
                registration_key = key
                if key and sip_server is not None:
                    from sip_auth import SipRegistration  # noqa: PLC0415

                    reg_host, _, reg_port = key[0].partition(":")
                    registration = SipRegistration(reg_host, int(reg_port or 5060), key[1], key[2], key[3], sip_port)
                    registration.start(shared_with=sip_server)

            iax_key = (net[110], int(net[111] or 4569), net[112], net[113]) if net[110] and net[112] else None
            current_key = getattr(iax_transport, "config_key", None)
            if iax_key != current_key:
                # Do not carry the old endpoint's registration into the new
                # configuration while its REGISTER exchange is pending.
                iax_registered = False
                if iax_transport is not None:
                    iax_transport.close()
                    iax_transport = None
                    iax_media_socket = None
                if iax_key:
                    iax_transport = IaxTransport(*iax_key)
                    iax_transport.config_key = iax_key
                    iax_media_socket = IaxMediaSocket(iax_transport)

        dce.on_network_change = apply_network
        apply_network()

        def remember_fallback(menu: int, cause: str) -> dict:
            """Diagnostics only (TODO item 15): this call's V.34 start-up failed to train with a far end that also
            offered other modulations. Nothing carries into the next call (Don, 2026-12-13): the gap between calls is
            unknown, so every dial negotiates the best it can from the full configured menu, and the redial is the
            terminal program's."""
            names = v8_menu_names(menu)
            dce.note_call_fallback(cause=cause, far_end_also_offered=names)
            print(f"[modem] V.34 start-up {cause}; the far end also offered {'/'.join(names)}",
                  file=sys.stderr, flush=True)
            return {"fallback": {"far_end_also_offered": names}}

        if True:

            def dial_number(number: str) -> str | None:
                nonlocal active_outbound, iax_dial_pending, iax_media_active
                _sip_setup_trace("dial_callback", trunk="iax" if dce.net[120] == "1" else "sip")
                if active_outbound is not None:
                    _sip_setup_trace("dial_rejected", reason="already_active")
                    return
                dce._call_progress_monitor = None
                destination = normalize_dial_number(number)
                # The previous call's streams may still be arriving (its far end keeps sending after our BYE, and a
                # terminal can redial at once): retire them, so they are never this call's call progress or media.
                if STREAMS_OVERFLOW in call_streams:
                    # The previous call saw more RTP identities than can be retired: an unrecorded one, perhaps from
                    # the very endpoint the next call would use, could reach that call's progress or receiver
                    # (Codex reviews 1304/1306). Fail closed: refuse this one dial, no INVITE. The set is cleared, so
                    # the dial after it proceeds normally.
                    call_streams.clear()
                    stale_streams.clear()
                    print(f"[modem] dial refused: the last call saw more than {CALL_STREAMS_MAX} RTP streams, so its "
                          "media could not be isolated from a new call", file=sys.stderr, flush=True)
                    return "NO CARRIER"
                stale_streams.clear()
                stale_streams.update(call_streams)
                call_streams.clear()                     # this call's own streams start here
                preanswer.start("dial")
                dialed_at = time.monotonic()

                def _clear() -> None:
                    nonlocal active_outbound
                    active_outbound = None

                def _on_connected(remote_rtp: tuple[str, int]) -> None:
                    g711_codec = active_outbound.audio_codec if active_outbound is not None else "pcmu"
                    start_online_session(
                        "originate", "answer", remote_rtp, g711_codec=g711_codec,
                    )
                    if not announce_later:
                        dce.notify_call_progress("CONNECT")

                def _on_failed(reason: str) -> None:
                    _clear()
                    preanswer.stop()
                    end_online_session()
                    result = sip_failure_result(reason)
                    print(f"[sip] call failed {time.monotonic() - dialed_at:.1f} s after dialing: {reason} -> {result}",
                          file=sys.stderr, flush=True)
                    dce.notify_call_progress(result)

                def _on_hangup() -> None:
                    _clear()
                    session = online_session
                    # The far end hanging up while our V.34 start-up recovers from a Phase-4 stall (Neo-Vintage,
                    # 2026-12-13: no MP after TRN, our retrain, its BYE) has given up on V.34 itself: the same
                    # evidence as a typed training failure, if its JM offered anything else (TODO item 15).
                    menu = (session.fallback_menu(remote_hangup=True)
                            if session is not None and connect_pending and dce._direction == "originate" else None)
                    detail = {}
                    if menu:
                        detail = remember_fallback(menu, "hung up during the V.34 start-up after a Phase-4 stall")
                    _note_call_end(session, "remote-hangup", **detail)
                    end_online_session()
                    dce.notify_call_progress("NO CARRIER")

                net = dce.net
                if net[120] == "1":
                    if iax_transport is None or not net[110] or not net[112]:
                        _sip_setup_trace("dial_rejected", reason="iax_unconfigured")
                        return "NO DIALTONE"
                    try:
                        iax_media_active = True
                        iax_dial_pending = True
                        iax_transport.dial(destination)
                    except (OSError, ValueError) as exc:
                        iax_dial_pending = False
                        iax_media_active = False
                        print(f"[modem] IAX dial failed: {exc}", file=sys.stderr, flush=True)
                        return "NO CARRIER"
                    return None
                target_host = net[100] or dial_host
                if not target_host or sip_server is None:
                    _sip_setup_trace(
                        "dial_rejected", reason="sip_unconfigured",
                        has_target=bool(target_host), sip_listener=bool(sip_server),
                    )
                    return "NO DIALTONE"
                _sip_setup_trace("originate_scheduled", target=f"{target_host}:{int(net[101] or dial_port)}")
                call = SipOriginateCall(
                    host=sip_host,
                    port=0,
                    target_host=target_host,
                    target_port=int(net[101] or dial_port),
                    media_host=media_host,
                    media_port=media_port,
                    on_connected=_on_connected,
                    on_failed=run_on_main_loop(_on_failed),
                    on_hangup=run_on_main_loop(_on_hangup),
                    username=net[102] or None,
                    password=net[103] or None,
                    caller_number=net[105] or None,
                    packetization_ms=sip_packetization_ms(),
                    audio_codec=sip_g711_codec,
                )
                active_outbound = call
                threading.Thread(
                    target=call.dial, daemon=True,
                    # S7 bounds the ringing; after the answer it bounds the wait for the carrier.
                    args=(destination, float(dce.registers.get(7, 0) or 0) or None),
                ).start()

            dce.attach_dial(dial_number)
    else:
        dce = new_dce()
        online_session = None
        software_loop = None
        local_digital_loop = False
        arq_session = None
        data_mode = False
        iax_dial_pending = False
        iax_media_active = False
        iax_transport = None
        iax_media_socket = None
        # Bound on every path: the main loop reads these unconditionally, and
        # the SIP suite below only assigns them when SIP exists. Without this
        # the standalone daemon dies on the first keystroke (UnboundLocalError).
        active_outbound = None
        def remember_fallback(menu: int, cause: str) -> dict:
            names = v8_menu_names(menu)            # diagnostics only, as on the SIP path
            dce.note_call_fallback(cause=cause, far_end_also_offered=names)
            return {"fallback": {"far_end_also_offered": names}}
        call_streams = set()
        stale_streams = set()
        preanswer = PreAnswerCapture()
        connect_pending = False
        escape_detector = EscapeSequenceDetector()

    def local_digital_loop_action(enabled: bool) -> bool:
        nonlocal local_digital_loop, data_mode
        if enabled:
            if local_digital_loop or online_session is not None or software_loop is not None:
                return False
            local_digital_loop = True
            data_mode = True
            return True
        local_digital_loop = False
        data_mode = False
        escape_detector.__init__()
        return True

    dce.attach_local_digital_loop(local_digital_loop_action)
    if control is not None:
        dce.control_settings = True
    print(slave_name, flush=True)
    escaped = EscapeHold()
    # LAPM payload decoded while CONNECT is still held, delivered right after it (see deliver_received).
    pre_connect_rx = bytearray()
    local_break_requests = V42BreakRequestQueue()
    remote_break_waiting = []
    remote_break_deadline = 0.0
    remote_break_post_data = bytearray()
    break_transport_warning = False

    def local_loop_backlog_bits():
        """&T3 sends the terminal's bytes straight back to it, so what has not reached the terminal yet
        is the loop's transmit backlog: counted toward CTS, it pauses a terminal that sends faster than
        it reads, as the line backlog does in a call."""
        pending = getattr(ser, "output_pending", None)
        try:
            queued = int(pending()) if callable(pending) else 0
        except (OSError, TypeError, ValueError):
            queued = 0
        return (len(ifc_output_hold) + queued) * 10

    def transmit_backlog_bits():
        """What the DTE has handed over that the line has not carried yet, in bits."""
        return ((online_session.transmitter.pending() if online_session else 0) +
                (arq_session.pending_bytes() * 10 if arq_session else 0) +
                (local_loop_backlog_bits() if local_digital_loop else 0))

    def flush_ifc_output_hold():
        if not ifc_output_hold:
            return
        if remote_break_deadline > time.monotonic():
            return
        if dce.ifc_dte_paused:
            return
        # +IFC=2,0 uses the DTE's RTS input as receive backpressure. A
        # missing/unknown line is not interpreted as a pause.
        if dce.ifc[0] == 2:
            try:
                rts = ser.signals().get("RTS")
            except (AttributeError, OSError):
                rts = None
            if rts is False:
                return
        # Serial backends have bounded write queues. Move a small amount per
        # loop so the backend can service its fd between chunks.
        chunk = bytes(ifc_output_hold[:min(4096, pacer.due(len(ifc_output_hold), time.monotonic()))])
        if not chunk:
            return
        del ifc_output_hold[:serial_write(chunk)]

    def update_ifc_dte_backpressure():
        if online_session is None:
            return
        mode = dce.ifc[0]
        if not data_mode:                                           # behind a BREAK that waits for ATO
            if mode in (1, 2, 3) and len(remote_break_post_data) >= 2 * IFC_HOLD_LOW:
                online_session._dte_receive_busy = True
                online_session.set_dte_receive_busy(True)
            return
        paused = dce.ifc_dte_paused
        if mode == 2:
            try:
                paused = paused or ser.signals().get("RTS") is False
            except (AttributeError, OSError):
                pass
        if mode not in (1, 2, 3):
            online_session.set_dte_receive_busy(False)
            return
        held = len(ifc_output_hold) + len(remote_break_post_data)
        busy = paused or held >= 2 * IFC_HOLD_LOW
        if not busy and held > IFC_HOLD_LOW:
            busy = getattr(online_session, "_dte_receive_busy", False)
        online_session._dte_receive_busy = busy
        online_session.set_dte_receive_busy(busy)

    def deliver_received(decoded, from_line=True):
        # Timer and packet drains use the same DTE/ARQ delivery and prompt ACK.
        if not decoded:
            return
        if from_line and v42_release_blocks_dte_data(online_session):
            # Not for what was held here since before the release. V.42 may have returned its receive function to the raw async
            # demodulator after a post-connect DISC/failure. Once LAPM has
            # ever carried this call, never turn that undecoded tail into
            # terminal characters before NO CARRIER.
            dce.count_dte_rx_dropped(len(decoded))
            return
        if connect_pending:
            # Before CONNECT only LAPM payload is kept: it is CRC-checked and already acknowledged to the peer, so
            # dropping it loses it for good, while raw-mode bytes here can be training noise. A V.32 caller holds
            # CONNECT through its whole step-down; the answerer's login banner, decoded on the pass that the final
            # training completed, was acknowledged and then dropped, and the call sat silent until the terminal gave
            # up (live circuit, linesim 9a/11a, 2026-12-02: 3 of 32 calls, banner sent during the last retrain).
            # Once the wait for V.42 has ended without it, CONNECT comes in this pass and these characters are what
            # ended the wait: a board's prompt.
            v42_mode = getattr(getattr(online_session, "_v22", None), "v42_mode", None)
            if ((v42_mode == "lapm" or v42_mode == "failed" and online_session.negotiation_complete)
                    and len(pre_connect_rx) + len(decoded) <= ifc_output_hold_limit):
                pre_connect_rx.extend(decoded)
            else:
                dce.count_dte_rx_dropped(len(decoded))
            return
        if remote_break_deadline > time.monotonic() or from_line and (remote_break_post_data or break_goes_first()):
            if len(remote_break_post_data) + len(decoded) > ifc_output_hold_limit:
                print("[v42] post-BREAK DTE queue exhausted; dropping call", file=sys.stderr, flush=True)
                _note_call_end(online_session, "dte-buffer-exhausted", where="post-break")
                dce.count_dte_rx_dropped(len(remote_break_post_data) + len(decoded))
                remote_break_post_data.clear()
                unified_hangup()
                dce.notify_call_progress("NO CARRIER")
                return
            remote_break_post_data.extend(decoded)
            return
        if arq_session is not None:
            delivered = arq_session.feed_received(decoded)
            framed = arq_session.pump_outgoing(time.monotonic())
            if framed:
                online_session.feed_terminal_bytes(framed)
            if not delivered:
                return
        else:
            delivered = decoded
        if dce.online and not data_mode and online_session is not None:
            # Online command mode (after "+++" or &D1): hold the bytes instead
            # of scrolling them over the OK prompt. Counted on flush.
            dce.count_dte_rx_dropped(escaped.hold(delivered))
            return
        rts_paused = False
        if data_mode and dce.ifc[0] == 2:
            try:
                rts_paused = ser.signals().get("RTS") is False
            except (AttributeError, OSError):
                pass
        if data_mode and from_line and online_session is not None:
            pacer.arrived(len(delivered), online_session.line_speed, len(ifc_output_hold) + len(delivered),
                          time.monotonic(), online_session.compressed_frame)
        if data_mode and (dce.ifc_dte_paused or rts_paused or ifc_output_hold or pacer.speed is not None):
            if len(ifc_output_hold) + len(delivered) > ifc_output_hold_limit:
                print("[modem] DTE receive-flow buffer exhausted; dropping call", file=sys.stderr, flush=True)
                _note_call_end(online_session, "dte-buffer-exhausted", where="flow-control")
                dce.count_dte_rx_dropped(len(ifc_output_hold) + len(delivered))
                ifc_output_hold.clear()
                unified_hangup()
                dce.notify_call_progress("NO CARRIER")
                return
            ifc_output_hold.extend(delivered)
            dce.count_chars(received=len(delivered))
            flush_ifc_output_hold()
            update_ifc_dte_backpressure()
            return
        flush_ifc_output_hold()
        update_ifc_dte_backpressure()
        ifc_output_hold.extend(delivered[serial_write(delivered):])      # the rest: as if the terminal had paused
        if os.environ.get("MODEM_DEBUG") == "1" and online_session is not None and data_mode:
            print(f"[dce] terminal receive bytes={len(delivered)}", file=sys.stderr, flush=True)
        dce.count_chars(received=len(delivered))

    def service_v42_breaks():
        """Bridge serial BREAK sideband and deferred V.42 L-SIGNAL actions."""
        nonlocal data_mode
        nonlocal remote_break_deadline, break_transport_warning
        engine = getattr(online_session, "_v22", None)
        mode = getattr(engine, "v42_mode", None)
        bell_raw = (mode not in ("detect", "lapm") and getattr(engine, "profile", None) == "bell212a"
                    and not getattr(engine, "_bell103_fallback", False))
        take_breaks = getattr(ser, "take_break_events", None)
        if take_breaks is not None:
            try:
                count = max(0, int(take_breaks()))
            except (OSError, TypeError, ValueError):
                count = 0
            if count:
                if mode == "lapm":
                    options = v42_break_options_for_k(dce.break_control)
                    if options is None:
                        if data_mode and dce.enter_online_command_mode():
                            data_mode = False
                            if getattr(ser, "expect_commands", None) is not None:
                                ser.expect_commands()
                            print(f"[v42] DTE BREAK \\K{dce.break_control}: online command mode; no remote BREAK",
                                  file=sys.stderr, flush=True)
                        else:
                            print("[v42] DTE BREAK ignored outside online data mode",
                                  file=sys.stderr, flush=True)
                    elif not dce.online:
                        print("[v42] DTE BREAK ignored outside online data mode",
                              file=sys.stderr, flush=True)
                    else:
                        destructive, expedited = options
                        accepted = 0
                        for _ in range(count):
                            if local_break_requests.enqueue(
                                    destructive=destructive, expedited=expedited):
                                accepted += 1
                        if accepted < count:
                            print(f"[v42] dropped {count - accepted} DTE BREAK event(s): queue full",
                                  file=sys.stderr, flush=True)
                elif bell_raw and data_mode:
                    accepted = 0
                    for _ in range(count):
                        if online_session.send_bell212_break():
                            accepted += 1
                    if accepted < count:
                        print(f"[bell212] could not queue {count - accepted} DTE BREAK event(s)",
                              file=sys.stderr, flush=True)
                else:
                    print(f"[modem] ignored {count} DTE BREAK event(s): no active raw Bell/LAPM data path",
                          file=sys.stderr, flush=True)

        if online_session is None:
            return

        # Consume all link events before starting another local BREAK. Duplicate
        # BRK frames have already been suppressed by LAPM, so each indication
        # here represents one DTE-side action that still needs confirmation.
        for event in online_session.read_v42_break_events():
            kind = event.get("type")
            if kind == "break_indication":
                # All that is held by now came before this BREAK.
                event["held_before"] = 0 if event.get("expedited") else len(remote_break_post_data)
                remote_break_waiting.append(event)
                # D/S data handling happens before BRKACK is allowed. For S=1
                # this requeues any OS-held bytes after BREAK; for D=1 it
                # discards accumulated undelivered data.
                if not prepare_v42_break_dte_order(event, ser, ifc_output_hold):
                    action = "destructive" if event.get("destructive") else "expedited"
                    print(f"[v42] {action} BREAK ordering unavailable; leaving BRK unacknowledged",
                          file=sys.stderr, flush=True)
                    event["dte_action_failed"] = True
                elif event.get("destructive"):
                    escaped.clear()
                    remote_break_post_data.clear()
                    event["held_before"] = 0
            elif kind in ("break_confirmed", "break_failed"):
                local_break_requests.complete()
                if kind == "break_failed":
                    print(f"[v42] local BREAK failed: {event.get('reason', 'no BRKACK')}",
                          file=sys.stderr, flush=True)

        if bell_raw and data_mode:
            # Bell Mode-B BREAK is an in-band start-polarity run, not a LAPM
            # L-SIGNAL. Once decoded, reproduce it as a physical DTE BREAK
            # where the selected serial backend supports that sideband.
            for event in online_session.read_bell212_break_events():
                send_break = getattr(ser, "send_break", None)
                bit_count = max(1, int(event.get("start_bits", 0)))
                duration_ms = max(1, (bit_count * 1000 + 1199) // 1200)
                try:
                    applied = send_break is not None and send_break(duration_ms)
                except (OSError, ValueError, TypeError):
                    applied = False
                if not applied and not break_transport_warning:
                    print("[bell212] terminal transport cannot represent raw Bell BREAK; "
                          "continuing without sideband delivery", file=sys.stderr, flush=True)
                    break_transport_warning = True

        # Hardware DTE BREAKs and command-mode AT\B share one bounded queue;
        # only one LAPM BRK transaction may be outstanding at a time.
        if mode == "lapm" and online_session is not None:
            local_break_requests.service(online_session.request_v42_break)
        elif local_break_requests.pending or local_break_requests.in_flight:
            local_break_requests.reset()

        if remote_break_deadline and time.monotonic() >= remote_break_deadline:
            remote_break_deadline = 0.0
        if remote_break_post_data and not remote_break_deadline:
            # The BREAK before them is over. Those before the next BREAK go now, all of them where none is to come.
            count = remote_break_waiting[0]["held_before"] if break_goes_first() else len(remote_break_post_data)
            queued = bytes(remote_break_post_data[:count])
            del remote_break_post_data[:count]
            for event in remote_break_waiting:
                event["held_before"] = max(0, event["held_before"] - count)
            deliver_received(queued, from_line=False)

        if remote_break_waiting and time.monotonic() >= remote_break_deadline:
            event = remote_break_waiting[0]
            # In online command mode the characters before it go to the terminal with ATO, and it follows them.
            can_apply = not event["held_before"] and (not escaped or event.get("expedited")) and v42_break_can_be_delivered(event, ser, ifc_output_hold)
            if (not can_apply and not event.get("destructive")
                    and not event.get("expedited") and not break_transport_warning):
                pending = getattr(ser, "output_pending", None)
                try:
                    queued = pending() if pending is not None else None
                except OSError:
                    queued = None
                if queued is None:
                    print("[v42] terminal cannot report queued output; BREAK remains "
                          "unacknowledged", file=sys.stderr, flush=True)
                    break_transport_warning = True
            send_break = getattr(ser, "send_break", None)
            length_ms = event.get("length_ms")
            duration_ms = 250 if length_ms is None else max(1, int(length_ms))
            if can_apply and not event.get("dte_action_applied"):
                try:
                    applied = send_break is not None and send_break(duration_ms)
                except OSError:
                    applied = False
                if applied:
                    event["dte_action_applied"] = True
                    remote_break_deadline = max(remote_break_deadline,
                                                time.monotonic() + duration_ms / 1000.0)
                else:
                    event["dte_action_refused"] = True              # tried again, but nothing waits for it
                    if not break_transport_warning:
                        print("[v42] terminal transport has no BREAK signal; "
                              "BRK remains unacknowledged", file=sys.stderr, flush=True)
                        break_transport_warning = True
            if event.get("dte_action_applied") and online_session.acknowledge_v42_break():
                remote_break_waiting.pop(0)


    def take_packet():
        """Read one packet from the media socket and pass it on. Returns what the modem made of it for the terminal."""
        came = receive_packet()
        return pass_on(*came) if came else came

    def take_two():
        """take_packet twice, in one step where the modem can."""
        first = receive_packet()
        second = first and receive_packet()
        if not second:
            return pass_on(*first) if first else first
        both = None if first[3] is not None else online_session.next_two(
            (first[0], first[2], first[1]), (second[0], second[2], second[1]))
        if both is None:
            came = pass_on(*first)
            return pass_on(*second) or came
        if both:
            deliver_received(both)
        return both

    def receive_packet():
        """One packet from the media socket, where it came from, when, and what is known of the clocks then. None: there
        is none."""
        nonlocal taken_at
        try:
            received_at = clock_context = None
            if kernel_timestamps:
                packet,ancillary,_,rtp_from=media_socket.recvmsg(2048,TIMESTAMP_SPACE)
                for level,kind,value in ancillary:
                    if level==socket.SOL_SOCKET and kind==35 and len(value)>=16:
                        sec,nsec=struct.unpack('qq',value[:16])
                        clock_mono = time.monotonic()
                        clock_wall = time.time()
                        waited = clock_wall-sec-nsec/1e9
                        received_at = clock_mono-waited if waited > 0. else clock_mono
                        if online_session is not None and online_session.timing_trace is not None:
                            clock_context = dict(kernel_seconds=sec, kernel_nanoseconds=nsec,
                                clock_mono_before=clock_mono, clock_wall=clock_wall,
                                clock_mono_after=time.monotonic())
            else:packet,rtp_from=media_socket.recvfrom(2048)
        except BlockingIOError:
            return None
        except ConnectionResetError:
            return ()           # Windows: ICMP for an earlier send (no_udp_reset should have stopped it)
        if received_at is None:
            received_at = time.monotonic()
        taken_at = received_at
        return packet, rtp_from, received_at, clock_context

    def pass_on(packet, rtp_from, received_at, clock_context):
        # The packet after this session's last one, from the same place: what follows has looked at that one.
        follows = getattr(online_session, "_rtp_follows", None)
        if (follows is not None and clock_context is None and packet.startswith(follows[0]) and len(packet) == follows[1]
                and (rtp_from, follows[2]) == online_session._rtp_peer and online_session._only_a_modem()):
            media_time.CLOCK.observe(received_at, follows[5], follows[3])
            decoded = online_session._next_packet(packet, media_time.CLOCK.to_media(received_at), *follows[2:])
            if decoded:
                deliver_received(decoded)
            return decoded
        if len(packet) >= 12 and packet[0] >> 6 == 2:
            _, payload_type, _, timestamp, ssrc = RTP_HEADER.unpack_from(packet)
            payload_type &= 0x7F
            stream = (rtp_from, ssrc)
            if stream not in stale_streams and stream not in call_streams:
                if len(call_streams) < CALL_STREAMS_MAX:
                    call_streams.add(stream)  # seen during this call, whether the receiver admits it or not
                else:
                    call_streams.add(STREAMS_OVERFLOW)
            if stream in stale_streams:
                # The previous call still sending after our BYE: not the current call's call progress, media
                # clock or receiver. The boundary is the SIP call: a new call is a new RTP session, whose
                # SSRC is chosen at random (RFC 3550 8.1), so the same source and SSRC is the old call (a
                # collision is about 2**-32).
                pass
            elif (online_session is not None
                    and payload_type == online_session.rtp_payload_type):
                # The far end's sample clock disciplines ours (media_time): learn from this arrival on the host
                # clock, then hand the receive path its media-time stamp.
                media_time.CLOCK.observe(received_at, timestamp, ssrc)
                received_at = media_time.CLOCK.to_media(received_at)
                decoded = online_session.handle_rtp_datagram(rtp_from,packet,received_at=received_at,
                                                             clock_context=clock_context)
                deliver_received(decoded)
                return decoded
            elif payload_type == 0 and dce.outgoing_pending:
                # Call progress of the call being placed, never the previous call's trailing packets (those
                # classified as VOICE and ended a call, 2026-12-13).
                payload = packet[12:]
                preanswer.write(payload)
                pcm = G711_LAWS["pcmu"].decode_pcm(payload)
                monitor = getattr(dce, "_call_progress_monitor", None)
                if monitor is None:
                    monitor = OutgoingCallProgressMonitor(report_outgoing_progress)
                    dce._call_progress_monitor = monitor
                monitor.feed_pcm(pcm)
        return b""

    def only_packets_to_see_to():
        """Nothing that a whole pass of the main loop does is waiting to be done, and what could change that wakes the
        loop. A port whose DTR has to be asked for (``changes_wake`` missing) is asked at every packet, as ever."""
        wakes = getattr(ser, "changes_wake", None)
        return (data_mode and dce.online and not connect_pending and online_session is not None and media_socket
                and wakes is not None and wakes()
                and arq_session is None and software_loop is None and iax_transport is None
                and len(ifc_output_hold) < IFC_HOLD_LOW and not waiting_output
                and not (typed_ahead or held_during_release or remote_break_waiting
                         or remote_break_deadline or pre_connect_rx or local_digital_loop)
                and not (orderly_release.pending or local_break_requests.pending or local_break_requests.in_flight)
                and not (dce.online_return_pending or online_session.xoff_asserted or escape_detector.complete())
                and online_session.timing_trace is None and not ser.write_fds())

    def follow_rate():
        """Look at the line and the speed it carries. What came of it, if anything: 'failed' has ended the call."""
        nonlocal rate_looked_at
        rate_looked_at = time.monotonic()
        result = online_session.poll_automatic_rate(
            active=data_mode and dce.online and not connect_pending and not dce.online_return_pending,
            mode=dce.auto_rate_mode, received_chars=(dce._call or {}).get('chars_received', 0))
        if result is None:
            return None
        if result['status'] == 'failed':
            unified_hangup()
            dce.notify_call_progress('NO CARRIER')
            return 'failed'
        dce.connect_speed = online_session.line_speed
        if dce._call is not None:
            dce._call['speed'] = online_session.line_speed
        return result['status']

    def more_than_packets(session):
        """What came for the terminal has left something for a whole pass to do: the port is full, or the call over."""
        return (session is not online_session or not data_mode or waiting_output or len(ifc_output_hold) > IFC_HOLD_LOW
                or ser.write_fds())

    def packets_alone(readers, until):
        """The main loop between two whole passes: most of a call is packets, and looking at everything else after each of
        them took more time than the modem's own work on it in the slow modulations. ``until``: when the next whole pass
        is due."""
        session, media = online_session, media_socket.fileno()
        link = getattr(session._plain_engine, "_v42", None)
        # Only where the kernel says when a packet came: how late they are is measured from that.
        pairs, heard = kernel_timestamps and hasattr(link, "rx_line_bits"), getattr(link, "rx_line_bits", 0)
        others = [fd for fd in readers if fd != media]
        engine, bell_breaks = session._plain_engine, ()         # a BREAK goes to the terminal before what follows it
        if getattr(engine, "profile", None) == "bell212a" and engine.v42_mode not in ("detect", "lapm"):
            bell_breaks = engine._deframe._break_events
        follows_rate = dce.auto_rate_mode and getattr(session._v22, "kind", None) == "v34"
        now = time.monotonic()
        lights = () if control is None else [light for light in control.LIGHTS if getattr(control, light) > now]
        while main_loop_calls.empty() and not (bell_breaks or getattr(link, "_break_events", None)):
            now = time.monotonic()
            for light in lights:                                # more data keeps it on; the dashboard is told when it goes out
                if getattr(control, light) <= now:
                    return
            if follows_rate and now - rate_looked_at >= RATE_LOOK_SECONDS and follow_rate():
                return
            left = until - now
            if left < RTP_FRAME_SECONDS:
                return                                          # the next packet is for the whole pass
            together = waited = False
            if pairs and link.rx_line_bits != heard:            # data since the last look: no training, no lost carrier
                heard, together = link.rx_line_bits, link.state == "lapm" and not link._tries
                pause = taken_at + PAIR_SECONDS - now if together else 0
                if 0 < pause < left:
                    if select.select(others, (), (), pause)[0]:
                        return
                    now = time.monotonic()
                    left = until - now
                    if left <= 0:                               # woken late, on a busy computer
                        return
                    waited = not session._rtp_buffer            # then two have come, nearly always
            due = session.rtp_deadline_delay(media_time.CLOCK.now()) if session._rtp_buffer else None
            if due is not None:                                 # the next packet lets it go as well, at about that time
                left = min(left, media_time.CLOCK.raw_delay(due) + DEADLINE_SLACK_SECONDS)
            # Without packets nothing else would notice what other threads leave for the main loop, a hangup for one.
            ready = [media] if waited else select.select(readers, (), (), min(left, 3 * RTP_FRAME_SECONDS))[0]
            if ready:
                if len(ready) > 1 or ready[0] != media:
                    return
                if together and session._plain_hears_two is not None:
                    came = take_two()
                else:
                    came = take_packet()
                    if together and not (more_than_packets(session) or getattr(link, "_break_events", None)):
                        came = take_packet() or came
                if came and more_than_packets(session) or session._carrier_down_at is not None:
                    return
            elif due is None:
                return
            else:
                late = session.drain_rtp_deadline(media_time.CLOCK.now())
                if late:
                    deliver_received(late)
                    if more_than_packets(session):
                        return
            if ifc_output_hold:                                 # a frame's characters, let out over the time it took
                flush_ifc_output_hold()
                if ser.write_fds():
                    return

    readable, taken_at = (), 0.0                              # taken_at: when the last packet came
    quiet_until = None                                        # the next whole pass, when only packets come until then
    rate_looked_at = 0.0                                      # when follow_rate last did
    try:
        while True:
            while not main_loop_calls.empty():                # an exception 50 times a second is not free
                posted, posted_args = main_loop_calls.get_nowait()
                posted(*posted_args)
            if control is not None:
                control.poll(dce, ser, registration, online_session, iax_registered,
                             iax_configured=iax_transport is not None,
                             releasing=orderly_release.pending,
                             commands=control.channel.sock in readable)
                if not data_mode:
                    apply_character_format()          # the settings file can have changed it
            if getattr(ser, "data_mode_over", None) is not None and not (data_mode and not connect_pending):
                ser.data_mode_over(dce.online)                # before DCD tells the terminal
            if getattr(ser, "update_lines", None) is not None:
                ser.update_lines(dce.online or not dce.carrier_detect, dce.ring_indicator(), True,
                                 dce.flow_control in (1,3),
                                 transmit_backlog_bits(),
                                 rts_flow=dce.ifc[0] == 2, cts_flow=dce.ifc[1] == 2,
                                 dsr=dce.dsr_ready())
            told = {} if getattr(ser, "hold_input", None) is None else dict(
                data_mode=data_mode and not connect_pending,      # training: still commands
                dtr_ends_it=dce.dtr_behavior != 0,
                break_ends_it=(v42_break_options_for_k(dce.break_control) is None
                               and getattr(getattr(online_session, "_v22", None), "v42_mode", None) == "lapm"))
            readers = dte_read_fds(ser, online=dce.online, flow_control=dce.flow_control,
                                   backlog_bits=transmit_backlog_bits, **told)
            if control is not None:
                readers.append(control.channel.sock)

            if media_socket:
                readers.append(media_socket.fileno())
            if iax_transport is not None:
                # IAX media shares the DSP event loop; include its UDP socket
                # so startup audio wakes us immediately instead of batching
                # it behind the 250 ms idle timeout.
                readers.append(iax_transport.fileno())
            timeout = 0.05 if data_mode else 0.25
            if quiet_until is not None:                       # most of that has gone by; not so short that a packet is late
                timeout = min(timeout, max(1.5 * RTP_FRAME_SECONDS, quiet_until - time.monotonic()))
            quiet_until = None
            if software_loop is not None:
                timeout = min(timeout, software_loop.FRAME_SAMPLES / RTP_CLOCK_RATE)
            if online_session is not None:
                due = online_session.rtp_deadline_delay(media_time.CLOCK.now())
                if due is not None:
                    timeout = min(timeout, media_time.CLOCK.raw_delay(due) + DEADLINE_SLACK_SECONDS)
            if iax_transport is not None and iax_media_active and online_session is not None:
                audio_due = iax_transport.audio_delay()
                if audio_due is not None:
                    timeout = min(timeout, audio_due)
            if typed_ahead:
                timeout = 0
            loop_trace = online_session.timing_trace if online_session is not None else None
            select_started = time.monotonic() if loop_trace is not None else None
            readable, writable, _ = select.select(readers, ser.write_fds(), [], timeout)
            control_started = time.monotonic() if loop_trace is not None else None
            looked_before, terminal_read_at = terminal_read_at, time.monotonic()
            if not typed_ahead:
                data, dropped = ser.service(readable, writable)
            elif getattr(ser, "signals_in_line", False):      # first what came before, also before a DTR drop
                data, dropped = b"", False
            else:                                             # nothing more to read yet, but DTR is a line of its own
                data, dropped = ser.service([], writable)
            serial_write(b"")                                 # what waited for room
            service_v42_breaks()
            if software_loop is not None:
                deliver_received(software_loop.step())
            if control is not None and data: control.sd_until = time.monotonic()+.15
            serial_ended = time.monotonic() if loop_trace is not None else None
            if dropped:
                in_data_mode = data_mode
                terminal_dropped()
                if in_data_mode and not data_mode and getattr(ser, "discard_input", None) is not None:
                    ser.discard_input()
            sent_as_data = data_mode and not connect_pending  # what DTR or a BREAK did to it is already in this
            if iax_transport is not None:
                for event in iax_transport.poll():
                    kind = event.get("type")
                    if kind == "incoming" and dce.busy_out:
                        # Busied out (ATH1): IAX2 has no busy response here, so the call is ended unanswered.
                        iax_transport.hangup()
                    elif kind == "incoming":
                        dce.begin_incoming_call({"number": event.get("from", ""), "technology": "IAX2"})
                        dce.notify_incoming_ring()
                    elif kind == "registered":
                        iax_registered = True
                    if kind == "answered":
                        iax_dial_pending = False
                        iax_media_active = True
                        if online_session is None:
                            roles = ("answer", "originate") if iax_transport.call_direction == "incoming" else ("originate", "answer")
                            start_online_session(*roles, (iax_host or "127.0.0.1", iax_port))
                            if not announce_later:
                                dce.notify_call_progress("CONNECT")
                    elif kind == "ended":
                        was_pending = iax_dial_pending
                        iax_dial_pending = False
                        iax_media_active = False
                        if os.environ.get("MODEM_DEBUG") == "1":
                            rx_frames, tx_frames, jitter_stats = iax_transport.audio_stats()
                            print(f"[iax] call ended reason={event.get('reason', 'unknown')} "
                                  f"audio_rx={rx_frames} audio_tx={tx_frames} "
                                  f"jitter(played,concealed,late,overflow,target_ms,buffered)={jitter_stats}",
                                  file=sys.stderr, flush=True)
                        if online_session is not None:
                            end_online_session()
                        if was_pending or dce.online or dce.outgoing_pending:
                            dce.notify_call_progress("NO CARRIER")
                    elif kind == "register_lost":
                        iax_registered = False
                        print(f"[iax] registration lost: {event.get('reason', 'unknown')}", file=sys.stderr, flush=True)
                if online_session is not None and iax_media_active:
                    for ulaw in iax_transport.drain_audio():
                        deliver_received(online_session.handle_rtp_payload(ulaw))
            if online_session is not None:
                online_session.poll(time.monotonic())
                service_v42_breaks()
                if dce.online_return_pending:
                    completed_control = online_session.poll_online_control()
                    if completed_control is not None:
                        if completed_control['status'] == 'failed':
                            unified_hangup()
                            dce.notify_call_progress('NO CARRIER')
                            continue
                        else:
                            dce.finish_online_control(online_session.line_speed, online_session.connect_suffix)
                if online_session is None:
                    # poll(), the V.42 break service or the online-control completion above can
                    # end the call (LAPM loss, remote hang-up); the rest of this pass needs a session.
                    continue
                if follow_rate() == 'failed':
                    continue
                if connect_pending and not online_session.negotiation_complete:
                    # Why the CONNECT hold is still in force. A 33600/LAPM call reported a bare
                    # "CONNECT 33600" seconds after V.42 detection started, which negotiation_complete
                    # should forbid while v42_mode is "detect" -- v42_resolved is False in that state.
                    # The suspicion is _v42_active(), which is not a stable predicate: it also requires
                    # _auto.state == "v22", so a multi-standard session whose _auto state moves off
                    # "v22" after start_v42 would flip _v42_active() False and release the hold while
                    # V.42 is still detecting. Logging the four values that decide it makes that
                    # visible instead of inferred.
                    _ev = os.environ.get("V42_DEBUG")
                    if _ev:
                        print(f"[v42 +{time.monotonic() - online_session._created:5.2f}s] CONNECT held: "
                              f"v42_mode={getattr(online_session._v22, 'v42_mode', None)!r} "
                              f"v42_started={online_session._v42_started} "
                              f"v42_active={online_session._v42_active()} "
                              f"want_v42={online_session._want_v42} "
                              f"auto_state={getattr(online_session._auto, 'state', None)!r} "
                              f"line_up={online_session._line_up()}",
                              file=sys.stderr, flush=True)
                if connect_pending and online_session.negotiation_complete:
                    connect_pending = False
                    if line_mode == "ms" and outside_ms_range(call_ms, online_session.line_speed):
                        _note_call_end(online_session, "outside-rate-range", rate=online_session.line_speed,
                                       minimum=int(call_ms["min"]), maximum=int(call_ms["max"]))
                        print(f"[dce] trained at {online_session.line_speed} bit/s, outside the +MS range of "
                              f"{call_ms['min']} to {call_ms['max']}", file=sys.stderr, flush=True)
                        unified_hangup()
                        dce.notify_call_progress("NO CARRIER")
                        continue
                    if dce.auto_answered:
                        dce.discard_input()                      # half a command: from here on it is data
                    dce.connect_speed = online_session.line_speed
                    dce.connect_suffix = online_session.connect_suffix
                    if not set_bell_dte_framing(True):
                        print("[dce] Bell 212A DTE framing is unsupported by this serial device",
                              file=sys.stderr, flush=True)
                        unified_hangup()
                        dce.notify_call_progress("NO CARRIER")
                        continue
                    if os.environ.get("V42_DEBUG"):
                        print(f"[v42 +{time.monotonic() - online_session._created:5.2f}s] CONNECT sent: "
                              f"suffix={dce.connect_suffix!r} "
                              f"v42_mode={getattr(online_session._v22, 'v42_mode', None)!r} "
                              f"v42_active={online_session._v42_active()} "
                              f"auto_state={getattr(online_session._auto, 'state', None)!r}",
                              file=sys.stderr, flush=True)
                    dce.connect_modulation = online_session.modulation_name
                    dce.link_stats = online_session.link_stats
                    dce.notify_call_progress("CONNECT")
                elif (not connect_pending and online_session.link_lost
                      and (getattr(online_session, "carrier_lost", True)
                           or not terminal_is_owed())):
                    # The error-controlled link died: drop the call like a
                    # real modem instead of passing on a damaged stream.
                    if os.environ.get("MODEM_DEBUG") == "1":
                        engine = online_session._v22
                        print(f"[modem] link lost: v42_mode={getattr(engine, 'v42_mode', None)!r} "
                              f"v42_lost={getattr(engine, 'v42_lost', None)!r} "
                              f"carrier_down_at={online_session._carrier_down_at!r} "
                              f"last_media_age={time.monotonic() - (online_session._last_rtp_at or online_session._created):.3f}s",
                              file=sys.stderr, flush=True)
                    last_media = (getattr(online_session, "_last_rtp_at", None)
                                  or getattr(online_session, "_created", None))
                    _note_call_end(online_session, "link-lost",
                                   v42_lost=getattr(getattr(online_session, "_v22", None), "v42_lost", None),
                                   carrier_down_at=getattr(online_session, "_carrier_down_at", None),
                                   last_media_age=(None if last_media is None
                                                   else round(time.monotonic() - last_media, 3)))
                    unified_hangup()
                    dce.notify_call_progress("NO CARRIER")
                elif connect_pending and online_session.failed:
                    # The line never trained: give up like a real modem. A V.34 start-up that failed to train with a
                    # far end whose JM offered other modulations is recorded as such; the next call (the terminal
                    # program's redial) still negotiates from the full configured menu.
                    connect_pending = False
                    cause = online_session.failure_cause()
                    menu = online_session.fallback_menu() if dce._direction == "originate" else None
                    detail = remember_fallback(menu, f"ended without data mode ({cause})") if menu else {}
                    _note_call_end(online_session, "remote-cleardown" if online_session.peer_ended_start_up()
                                   else "training-failed", cause=cause, **detail)
                    unified_hangup()
                    dce.notify_call_progress("NO CARRIER")
            if orderly_release.pending:
                session = online_session
                if orderly_release.ready(session):
                    # The peer acknowledged DISC, LAPM exhausted its bounded
                    # retry procedure, or the safety deadline expired.
                    unified_hangup()
            if sent_as_data and not data_mode and getattr(ser, "data_mode_over", None) is not None:
                ser.data_mode_over(dce.online)                # before the terminal is told
            notifications = dce.take_notifications()
            if notifications:
                term_write(notifications)
            if getattr(ser, "client_told", None) is not None:
                ser.client_told()
            if pre_connect_rx and not connect_pending and online_session is not None:
                held = bytes(pre_connect_rx)                  # after the CONNECT result code, in order
                pre_connect_rx.clear()
                deliver_received(held, from_line=False)
            escape_detector.guard_time = max(0.02, dce.registers[12] / 50.0)      # S12 in 1/50 s
            escape_detector.plus_char = dce.registers[2]                          # S2
            if sent_as_data and not data_mode:
                data = b""                                    # the call ended in this pass: these are not commands
            if typed_ahead:
                data, typed_ahead = typed_ahead + (data or b""), b""
            if held_during_release and not orderly_release.pending:
                data = bytes(held_during_release) + (data or b"")
                held_during_release.clear()
            if data:
                if orderly_release.pending:
                    # Do not allow a new ATD/ATA to replace the still-active
                    # media session while its orderly LAPM release is draining:
                    # hold it and run it when the release ends. A far end that
                    # never answers DISC can take 17 s, so the rest is answered.
                    if not held_during_release:
                        response, data = dce.feed_during_release(data)
                        if response:
                            term_write(response)
                    if len(held_during_release) + len(data) <= MAX_COMMAND_BYTES * 4:
                        held_during_release.extend(data)
                    else:
                        # The command that waited for the first held byte, its CR, goes too, and so does the rest
                        # of a line cut off here: a later CR must not run either.
                        held_during_release.clear()
                        partial = data[-1] not in (dce.registers[3], 10)
                        dce.discard_input(to_line_end=partial)
                        if not partial:
                            term_write(dce._result("ERROR"))
                elif dce.auto_answered and (connect_pending or dce._answering):
                    line, typed_ahead = dce.first_line(data)
                    response = dce.feed_while_training(line)
                    if response:
                        term_write(response)
                elif dial_abort_applies(active_outbound, online_session, dce.online, connect_pending, iax_dial_pending):
                    if looked_before - command_ended_at < ABORT_IGNORE_SECONDS:
                        continue                    # it may have come that soon: we had not looked since
                    # Break before connect: hang up everything in flight and
                    # report NO CARRIER, ready for the next command. Both legs
                    # are torn down unconditionally once committed: the SIP
                    # attempt object lingers after answer (no clearing runs on
                    # connect) while a session negotiates, so either/or would
                    # leave half a call behind to swallow the next command.
                    # Neuter an orphaned SIP attempt's callbacks first, so a
                    # late answer or failure cannot resurrect it after the
                    # result.
                    if active_outbound is not None:
                        call, active_outbound = active_outbound, None
                        call.on_connected = call.on_failed = call.on_hangup = lambda *a: None
                        call.hangup()
                        dce._call_progress_monitor = None
                    if online_session is not None:
                        _note_call_end(online_session, "break-before-connect")
                        unified_hangup()
                        connect_pending = False
                    elif iax_transport is not None and iax_dial_pending:
                        iax_transport.hangup()
                        iax_dial_pending = False
                        iax_media_active = False
                    dce.outgoing_pending = False
                    preanswer.stop()
                    dce.notify_call_progress("NO CARRIER")
                elif data_mode and (online_session is not None or software_loop is not None or local_digital_loop):
                    passthrough = escape_detector.feed(dce.filter_ifc_input(data), time.monotonic())
                    if passthrough:
                        if os.environ.get("MODEM_DEBUG") == "1":
                            print(f"[dce] terminal transmit bytes={len(passthrough)}", file=sys.stderr, flush=True)
                        if software_loop is not None:
                            software_loop.feed_bytes(passthrough)
                        elif local_digital_loop:
                            # Through the DTE output hold, not straight to the backend: its write
                            # queue is bounded (the pipe raises BufferError when full), and a
                            # terminal may send faster than it reads. Overflowing the hold drops
                            # and counts, as an overrun modem buffer would.
                            if len(ifc_output_hold) + len(passthrough) > ifc_output_hold_limit:
                                dce.count_dte_rx_dropped(len(passthrough))
                            else:
                                ifc_output_hold.extend(passthrough)
                            flush_ifc_output_hold()
                            dce.digital_test_loop_bytes += len(passthrough)
                            dce.count_chars(sent=len(passthrough), received=len(passthrough))
                        elif arq_session is not None:
                            arq_session.feed_terminal_bytes(passthrough)
                            framed = arq_session.pump_outgoing(time.monotonic())
                            if framed:
                                online_session.feed_terminal_bytes(framed)
                        else:
                            online_session.feed_terminal_bytes(passthrough)
                        dce.count_chars(sent=len(passthrough))
                    if (online_session is not None
                            and (dce.software_flow_control_enabled() or dce.dte_flow_control_enabled())):
                        extra = (
                            arq_session.pending_bytes() * 10
                            if arq_session is not None
                            else 0
                        )
                        signal = online_session.flow_control_signal(extra)
                        if signal:
                            term_write(signal)
                else:
                    line, typed_ahead = dce.first_line(data)
                    response = dce.feed(line)
                    if line[-1] in (dce.registers[3], 10):
                        command_ended_at = terminal_read_at
                    if response:
                        term_write(response)
                    pending_baud = dce.take_pending_dte_baud()
                    if pending_baud is not None:
                        if not ser.set_dte_baud(pending_baud):
                            print(f"[dce] failed to apply requested DTE baud {pending_baud}",
                                  file=sys.stderr, flush=True)
                    apply_character_format()
            if (
                data_mode
                and (online_session is not None or software_loop is not None or local_digital_loop)
                and escape_detector.poll(time.monotonic())
            ):
                if online_session is not None and not set_bell_dte_framing(False):
                    print("[dce] failed to restore command-mode DTE framing", file=sys.stderr, flush=True)
                    unified_hangup()
                    dce.notify_call_progress("NO CARRIER")
                    continue
                data_mode = False
                term_write(dce._result("OK"))
            if (
                data_mode
                and online_session is not None
                and online_session.xoff_asserted
                and (dce.software_flow_control_enabled() or dce.dte_flow_control_enabled())
            ):
                # Re-check even if the DTE sent nothing this cycle: once
                # paused with XOFF it won't send more until it sees XON.
                extra = arq_session.pending_bytes() * 10 if arq_session is not None else 0
                signal = online_session.flow_control_signal(extra)
                if signal:
                    term_write(signal)
            flush_ifc_output_hold()
            update_ifc_dte_backpressure()
            if data_mode and online_session is not None and arq_session is not None:
                # Drives retransmission timeouts and queued acks even when
                # the DTE sends nothing this cycle.
                framed = arq_session.pump_outgoing(time.monotonic())
                if framed:
                    online_session.feed_terminal_bytes(framed)
            if loop_trace is not None:
                control_ended = time.monotonic()
                loop_row = dict(select_started=select_started, control_started=control_started,
                                serial_ended=serial_ended, control_ended=control_ended,
                                data_mode=data_mode, serial_bytes=len(data),
                                media_ready=bool(media_socket and media_socket.fileno() in readable))
                loop_trace.record('main', loop_row)
                loop_trace.threshold('main_control', control_ended-control_started, loop_row)
            if media_socket and media_socket.fileno() in readable:
                take_packet()
            if online_session is not None:
                deliver_received(online_session.drain_rtp_deadline(media_time.CLOCK.now()))
            if only_packets_to_see_to():
                quiet_until = terminal_read_at + CALM_LOOK_SECONDS
                packets_alone(readers, quiet_until)
            if loop_trace is not None:
                loop_ended = time.monotonic()
                loop_trace.threshold('main_active', loop_ended-control_started,
                                     dict(loop_row, ended=loop_ended))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            preanswer.stop()
        except NameError:                       # the worker stopped before its call state existed
            pass
        try:
            final_hangup()                      # never leave a call up at the far end (BYE / CANCEL)
        except Exception as exc:                # noqa: BLE001 -- shutting down regardless
            print(f"[modem] hangup on shutdown failed: {exc}", file=sys.stderr, flush=True)
        if registration is not None:
            registration.stop()
        if iax_transport is not None:
            iax_transport.close()
        if sip_server:
            sip_server.close()
        if online_session:
            online_session.stop()
        if media_socket:
            media_socket.close()
        if control is not None: control.close()
        ser.close()


def preimport_v34_modules() -> None:
    """Move known first-call imports off the RTP generation/receive threads."""
    from importlib import import_module
    for name in ('mnp_link', 'v34_preemphasis', 'v34_preemphasis_coefficients',
                 'v34_streaming', 'v42_lapm', 'v42bis',
                 # V.90 analogue fallback loads this only when the peer's
                 # Phase-2 exchange hands off to V.34. That handoff runs
                 # under the shared RX/TX media lock. Importing it here also
                 # builds the bounded V.34 shell-mapping tables at startup.
                 'v34_answer_modem',
                 # V.92 digital answerer: first used at Phase 3/4 or on a rate change.
                 'v92_equaliser', 'v92_renegotiation', 'v92_fast_parameter_exchange',
                 # ...and the session itself, which v90_dce_factory imports when the answerer commits to
                 # V.92 PCM: 86 ms of CPU on the RTP thread, the one >40 ms step in every V.92 digital
                 # split-gate run since 11-18 (51-79 ms, on the packet before digital codewords start;
                 # never on V.90). review-11-27.
                 'v92_digital_session', 'v92_info',
                 # Connected-rate control attaches at the start of V.34 data mode, exactly while V.42 establishes
                 # (2026-12-14: first-use work there put the receiver behind T401).
                 'v34_rate_live', 'v34_rate_change', 'v34_power_table',
                 # What choosing the line mode imported on the RTP thread (up to 38 ms in replayed calls, 2026-12-30).
                 'v34_modem', 'v34_receive_dsp', 'v34_trn_clock', 'v34_auto_rate', 'v34_net_rate', 'v34_realtime',
                 'v34_online_control', 'v34_no_v8_detector',
                 'v32_stream', 'v32_answer', 'v32_rate_session', 'v32_rate_change', 'v32_retrain', 'v32_trn_clock',
                 'v8', 'v22', 'v23', 'bell103_engine', 'audio_path_impairment', 'rtp_hold', 'call_measurements'):
        import_module(name)
    import dsp_native
    dsp_native.load("v32_train")                          # the compiled module, if it is installed
    from v32_stream import prewarm_v32_tables
    prewarm_v32_tables()
    # One-time tables every V.34 call builds on first use: the receive point tables (B1 qualification, on the RTP
    # thread) and the far-echo canceller's notch kernels (45 ms on a 2015 i5, at the start of Phase 2).
    from v34_datarx import prewarm_v34_receive_tables
    prewarm_v34_receive_tables()
    from v34_echo import _notch_kernels
    _notch_kernels()


def _prewarm_v34_receiver_tables_for_v90_profiles(args) -> None:
    """Prewarm the V.34 B1 mapper when either experimental V.90 profile is active."""
    if args.v90_digital_answerer_profile or args.v90_analogue_caller_profile:
        from v34_datarx import prewarm_v34_receive_tables
        prewarm_v34_receive_tables()


def _warm_before_media(args) -> None:
    """Every import, table and native kernel a call would otherwise build on first use on the media threads.
    main() runs it before opening DTE or media; the self-test real-time gate runs it before its stopwatch."""
    from v34_equalizer_backend import warmup as warm_equalizer_backend
    warm_equalizer_backend()  # Fail/prepare explicit opt-in before opening DTE or media.
    from dsp_native import without_numba
    own = without_numba('V34_NATIVE', 'V34Points') is not None       # then a call doesn't need Numba: a second and 100 MB to load
    if os.environ.get('V34_NATIVE_FEEDBACK')=='1' and not own:
        from v34_feedback_native import warmup as warm_feedback
        warm_feedback()
    if os.environ.get('V34_NATIVE_DECISION_FEEDBACK')=='1':
        import numpy as np
        from v34_data import QUARTER
        from v34_decision_feedback_native import warmup as warm_decision_feedback
        warm_decision_feedback(np.asarray(QUARTER[:4],dtype=np.complex128))
    if args.v90_digital_answerer_profile or args.v90_analogue_caller_profile:
        # Precompute deterministic V.34 power estimates before media starts.
        # The digital answerer needs them when CP selects an analogue rate;
        # the analogue-caller profile can select a V.34 answerer fallback,
        # whose first DataTx estimate would otherwise run inside Phase 4 on
        # the RTP receive callback.
        from v90_upstream_data import warmup_v90_receiver_power
        warmup_v90_receiver_power()
        # Both V.90 profiles can transition into a V.34/V.42 session. The
        # answerer fallback otherwise imports LAPM and its detector on the
        # first media callback that starts V.42, which can hold the RTP/DSP
        # path for tens of milliseconds.
        import v42_lapm  # noqa: F401
    if args.v90_digital_answerer_profile:
        # V.90 creates the LAPM adapter when a valid CP profile is accepted.
        # Import it here so its V.42 module graph cannot pause the RTP receive
        # loop at the live Phase 4 -> LAPM transition.
        import v90_lapm  # noqa: F401
        import v90_digital_phase2_engine  # noqa: F401
        import v92_pair_session  # noqa: F401
    if args.v90_analogue_caller_profile:
        # Import the caller adapter before SIP media starts, avoiding a
        # first-use module import on the RTP callback during V.8 selection.
        import v90_analogue_caller_engine  # noqa: F401
    if args.v90_digital_answerer_profile or args.v90_analogue_caller_profile:
        # B1 qualification creates the V.34 data receiver on the RTP thread.
        # Its immutable point dictionaries can trigger a costly GC cycle after
        # Phase 2/3 allocations, so build every supported mapper table before
        # opening media. The cache is shared by all profiles using the same M/q.
        _prewarm_v34_receiver_tables_for_v90_profiles(args)
    if not own and (os.environ.get('V34_TRN_GRADIENT') in ('1','auto')
            or os.environ.get('V34_TRN_CLOCK_NATIVE')=='1'
            or os.environ.get('V34_SYMBOL_INTERP_NATIVE')=='1'):
        from v34_interp_native import warmup as warm_interpolation
        warm_interpolation()
    if os.environ.get('V34_NATIVE_TRELLIS')=='1' and not (own and all(os.environ.get(name, '0') == '0' for name in (
            'V34_DATA_TRACE', 'V34_DATA_STATE_TRACE', 'V34_B1_QUALIFICATION_SNAPSHOTS', 'V34_GAP_RECOVERY',
            'V34_GAP_TRELLIS_HOLD', 'V34_RX_NONLINEAR'))):
        from v34_trellis_native import warmup                    # these experiments run in the detector Numba compiles
        warmup()
    if os.environ.get('V34_B1_NOISE_PREDICTIVE')=='1':
        from v34_noise_kernel import warmup
        warmup()
    if os.environ.get('V34_GAP_PRECODER_TRELLIS')=='1':
        from v34_transport import per_survivor_precoder_erasure_enabled
        if not per_survivor_precoder_erasure_enabled():
            raise ValueError('V34_GAP_PRECODER_TRELLIS requires V34_GAP_RECOVERY=1')
        from v34_noise_kernel import available, warmup
        if not available() or not warmup():
            raise RuntimeError('per-survivor precoder erasure requires Numba')
        import v34_noise_stream  # noqa: F401 -- avoid first-use import in the media callback
    if args.v34_preimport or os.environ.get("V34_PREIMPORT") == "1":     # V34_PREIMPORT=1 is the same switch for runners that cannot pass a flag
        preimport_v34_modules()


def main(serial_backend=None, control=None, nvram=None) -> None:
    _configure_runtime_clock()
    parser = argparse.ArgumentParser(prog="el-modem", description=f"{PRODUCT} V{VERSION} - open-source software modem ({PROJECT_URL})")

    def v42_frame_size(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be an integer from 1 to 128") from exc
        if not 1 <= parsed <= 128:
            raise argparse.ArgumentTypeError("must be from 1 to 128 bytes")
        return parsed

    parser.add_argument("--self-test", action="store_true", help="exercise all offline engine factories without opening network or serial ports")
    parser.add_argument("--self-test-payload", action="store_true", help="also verify exact local PCM payload through the all-in-one profile (no network)")
    parser.add_argument("--link", help="create a symlink to the allocated PTY")
    parser.add_argument("--tcp-listen", metavar="HOST:PORT",
                        help="also serve the modem's serial port over TCP (for serial_bridge.py on the host)")
    parser.add_argument("--tcp-baud-control", action="store_true",
                        help="with --tcp-listen, also mirror DTE baud on TCP data-port+1")
    parser.add_argument("--serial-tcp", metavar="HOST:PORT",
                        help="use a TCP listener as the serial port instead of a PTY (the only mode on Windows; "
                        "a client disconnecting is a DTR drop)")
    parser.add_argument("--serial-tcp-baud-control", action="store_true",
                        help="with --serial-tcp, also mirror nominal DTE baud on TCP data-port+1 (outdated: use "
                        "--serial-rfc2217, which carries the speed and the signals on one connection)")
    parser.add_argument("--serial-rfc2217", metavar="HOST:PORT",
                        help="use a network serial port with its signals (Telnet, RFC 2217) instead of a PTY. It has no "
                        "password: an address other than 127.0.0.1 lets others dial on your line")
    parser.add_argument("--sip-user", help="digest username for outbound calls to a SIP trunk provider; the password is "
                        "read from the EL_MODEM_SIP_PASSWORD environment variable (SOFTMODEM_SIP_PASSWORD also works) (never from the command line)")
    parser.add_argument("--sip-register", metavar="HOST[:PORT]",
                        help="register with this SIP registrar (needs --sip-user) so a provider can deliver incoming calls")
    parser.add_argument("--sip-contact-host", help="address the provider should send calls to (default: --sip-host)")
    parser.add_argument("--profile-file", default=os.environ.get("EL_MODEM_PROFILE") or os.environ.get("SOFTMODEM_PROFILE"),
                        help="where AT&W stores profiles (JSON); default: kept in memory only")
    parser.add_argument("--v90-digital-answerer-profile",
                        default=os.environ.get("EL_MODEM_V90_DIGITAL_ANSWERER_PROFILE"),
                        metavar="JSON",
                        help="explicit experimental V.90 digital-answerer V.8 profile (requires SIP and chain automode; disabled by default)")
    parser.add_argument("--v90-analogue-caller-profile",
                        default=os.environ.get("EL_MODEM_V90_ANALOGUE_CALLER_PROFILE"),
                        metavar="JSON",
                        help="experimental V.90 analogue-caller data profile (requires outbound SIP and chain automode; disabled by default)")
    parser.add_argument("--caller-number", help="number to present as the calling party")
    parser.add_argument("--sip-host", help="enable the incoming SIP user agent")
    parser.add_argument("--sip-port", type=int, default=5062)
    parser.add_argument("--media-host", default="127.0.0.1")
    parser.add_argument("--media-port", type=int, default=16000)
    parser.add_argument(
        "--dial-host",
        help="Asterisk (or other SIP proxy) address used as the ATD originate target",
    )
    parser.add_argument("--dial-port", type=int, default=5060)
    parser.add_argument("--iax-host", default=os.environ.get("EL_MODEM_IAX_HOST"), help="Asterisk IAX2 server (UDP; credentials from --iax-user and EL_MODEM_IAX_PASSWORD)")
    parser.add_argument("--iax-port", type=int, default=int(os.environ.get("EL_MODEM_IAX_PORT", "4569")))
    parser.add_argument("--iax-user", default=os.environ.get("EL_MODEM_IAX_USER"), help="IAX2 endpoint username")
    parser.add_argument(
        "--line-mode",
        choices=["bell103", "v21", "v22bis", "auto", "v32", "v34", "ms", "chain"],
        default="bell103",
        help="bell103: lab Bell 103 (+ lab negotiation); v22bis: our own "
        "V.22/V.22bis/Bell 212A; auto: caller listens to "
        "the answerer and picks V.22 or Bell 103; v32: our own "
        "V.32/V.32bis caller or answerer, 4800-14400 bps; v34: our own V.34 caller or answerer (needs numpy; rate via "
        "V34_RATE); v21: ITU-T V.21 300 bps FSK (the Bell 103 "
        "engine on the V.21 tones); chain: V.8 picks the best of V.34/V.32bis/V.22bis, with a legacy V.22 fallback; ms: the modulation is chosen per call by AT+MS=",
    )
    parser.add_argument(
        "--v22-rate",
        type=int,
        choices=[600, 1200, 2400],
        default=1200,
        help="V.22/V.22bis rate to use (600 is initial asynchronous Mode iv)",
    )
    parser.add_argument(
        "--v42-frame-size",
        type=v42_frame_size,
        default=None,
        help="LAPM information-field size (N401, 1-128 bytes) to offer under \\N3; default: sized per call so "
        "the window covers the line rate times the measured round trip (32 when that is enough)",
    )
    parser.add_argument(
        "--v42-default-parameters-number",
        action="append", default=[], metavar="NUMBER",
        help="originated calls to NUMBER start LAPM with the V.42 standard defaults "
        "(SABME first, no XID, no compression) for peers that never answer XID; repeatable",
    )
    parser.add_argument(
        "--no-negotiate",
        action="store_true",
        help="stay on Bell 103 (300 bps) with no modulation negotiation",
    )
    parser.add_argument('--v34-native-trellis',action='store_true',help='use the optional compiled V.34 receiver')
    parser.add_argument('--v34-cancel',action='store_true',help='enable guarded actual-TX V.34 cancellation')
    parser.add_argument('--v34-trn-gradient-auto',action='store_true',help='activate startup derivative tracking on repeated TRN errors after a CRC grace interval')
    parser.add_argument('--v34-trn-gradient',action='store_true',help='enable derivative-based phase-four startup timing only')
    parser.add_argument('--v34-trn-clock',action='store_true',help='enable guarded TRN-only timing and tap handoff')
    parser.add_argument('--v34-b1-noise-predictive',action='store_true',help='enable guarded TRN-trained B1 prediction (an experiment: only from source, with Numba installed)')
    parser.add_argument('--v34-preimport', action='store_true',
                        help='pre-import V.34/data-link modules before accepting calls (opt-in)')
    parser.add_argument('--gc-pause',action='store_true',help='pause automatic garbage collection for the duration of a call (collect before it starts and when it ends); opt-in')
    parser.add_argument('--metrics-file',help='write final per-call timing and DSP measurements as JSON')
    parser.add_argument('--timing-trace',action='store_true',help='retain bounded packet/clock/event-loop metadata around timing outliers')
    parser.add_argument('--dsp-capture',help='export live V.34 TRN/E/B1 and initial-data sampling state to this prefix')
    parser.add_argument('--capture',help='record both local PCM directions to this prefix')
    parser.add_argument('--capture-seconds',type=float,default=120,help='PCM recording cap per direction (default 120 seconds)')
    args = parser.parse_args()
    if args.tcp_baud_control and not args.tcp_listen:
        parser.error("--tcp-baud-control requires --tcp-listen")
    if args.serial_tcp_baud_control and not args.serial_tcp:
        parser.error("--serial-tcp-baud-control requires --serial-tcp")
    if args.serial_rfc2217 and (args.serial_tcp or args.tcp_listen):
        parser.error("--serial-rfc2217 cannot be combined with --serial-tcp or --tcp-listen")
    for enabled,name in ((args.v34_native_trellis,'V34_NATIVE_TRELLIS'),
            (args.v34_trn_gradient,'V34_TRN_GRADIENT'),(args.v34_trn_clock,'V34_TRN_CLOCK'),(args.v34_cancel,'V34_DUPLEX_CANCEL'),(args.v34_b1_noise_predictive,'V34_B1_NOISE_PREDICTIVE')):
        if enabled:os.environ[name]='1'
    if os.environ.get('V34_B1_NOISE_PREDICTIVE')=='1':
        from dsp_native import numba_there
        if not numba_there():                           # the receiver would leave it out of every call, and say so nowhere
            parser.error('--v34-b1-noise-predictive (V34_B1_NOISE_PREDICTIVE) needs Numba, which the downloads do not '
                         'contain: run from source with Numba installed')
    if args.v34_trn_gradient_auto:os.environ['V34_TRN_GRADIENT']='auto'
    if args.gc_pause:os.environ['EL_MODEM_GC_PAUSE']='1'
    if args.self_test or args.self_test_payload:
        from modem_selftest import run as self_test
        from contextlib import redirect_stdout
        with redirect_stdout(sys.stderr):
            report = self_test(OnlineAudioSession, line_from_ms, AtDce,
                               with_payload=args.self_test_payload,
                               warm=lambda: _warm_before_media(args))
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report['status'] == 'PASS' else 1)
    if args.metrics_file:os.environ['EL_MODEM_METRICS_FILE']=args.metrics_file
    if args.timing_trace:os.environ['EL_MODEM_TIMING_TRACE']='1'
    if args.dsp_capture:os.environ['EL_MODEM_DSP_CAPTURE']=args.dsp_capture
    if args.capture:
        if args.capture_seconds<=0:parser.error('capture seconds must be positive')
        os.environ['MODEM_CAPTURE']=args.capture
        os.environ['MODEM_CAPTURE_SECONDS']=str(args.capture_seconds)
        os.environ['MODEM_CAPTURE_REQUIRED']='1'
        os.environ['MODEM_CAPTURE_TIMELINE']='1'
        os.environ['MODEM_CAPTURE_RTP_TIMELINE']='1'
    if args.dsp_capture or args.capture:
        from pathlib import Path
        import tempfile
        for prefix in (args.dsp_capture,args.capture):
            if prefix:
                directory=Path(prefix).parent
                directory.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryFile(dir=directory) as probe:
                    probe.write(b'capture preflight\n');probe.flush()
        if args.dsp_capture:
            from v34_diagnostic import _install_hooks
            _install_hooks()
            Path(args.dsp_capture+'.armed.json').write_text(json.dumps(dict(
                schema=1,dsp_export_available=True,pcm_capture_required=bool(args.capture),
                pcm_capture_limit_seconds=args.capture_seconds))+'\n')
    if os.environ.get('V34_DATA_TRACE'):
        from v34_data_trace import install as install_data_trace
        install_data_trace()
    _warm_before_media(args)
    TerminationGuard.install()
    try:
        run_pty(
            args.link,
            args.sip_host,
            args.sip_port,
            args.media_host,
            args.media_port,
            args.dial_host,
            args.dial_port,
            negotiate=not args.no_negotiate,
            line_mode=args.line_mode,
            v22_rate=args.v22_rate,
            v42_frame_size=args.v42_frame_size,
            v42_default_parameters_numbers=tuple(args.v42_default_parameters_number),
            tcp_listen=args.tcp_listen,
            tcp_baud_control=args.tcp_baud_control,
            sip_user=args.sip_user,
            profile_file=args.profile_file,
            sip_register=args.sip_register,
            sip_contact_host=args.sip_contact_host,
            caller_number=args.caller_number,
            serial_tcp=args.serial_tcp or ("127.0.0.1:9100" if os.name == "nt" else None),
            serial_tcp_baud_control=args.serial_tcp_baud_control,
            serial_rfc2217=args.serial_rfc2217,
            serial_backend=serial_backend, control=control, nvram=nvram,
            iax_host=args.iax_host,
            iax_port=args.iax_port,
            iax_user=args.iax_user,
            iax_password=os.environ.get("EL_MODEM_IAX_PASSWORD", ""),
            v90_digital_answerer_profile_file=args.v90_digital_answerer_profile,
            v90_analogue_caller_profile_file=args.v90_analogue_caller_profile,
        )
    except FileExistsError as exc:
        parser.error(f"refusing to replace existing path: {exc.filename}")
    except OSError as exc:
        # Anything the run loop raises lands here, not only a port that could not be created: say what it was.
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(f"modem stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
