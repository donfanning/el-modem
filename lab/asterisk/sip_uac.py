#!/usr/bin/env python3
"""Minimal outbound SIP user agent (originate) for the isolated modem lab.

This intentionally mirrors the style of ``sip_uas.py``: it is a lab-scale
implementation of just enough SIP to place one call through the Asterisk
test PBX and track its progress, not a production SIP stack. It has no
authentication, retransmission timers, or multi-dialog support, matching the
single-line modem this project is building.
"""

import collections
import logging
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable

from sip_uas import (ALLOWED_METHODS, contact_uri, header_tag, in_dialog_request, keeps_media, parse_cseq,
                     parse_message, parse_remote_audio, record_routes, top_via)
from udp_reset import no_udp_reset

logger = logging.getLogger(__name__)


def _sip_trace(event: str, **fields: object) -> None:
    """Emit opt-in SIP setup metadata without headers, SDP, or credentials."""
    if os.environ.get("EL_MODEM_SIP_TRACE") != "1":
        return
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"SIPTRACE side=caller event={event} {details}".rstrip(), file=sys.stderr, flush=True)


@dataclass
class _Dialog:
    call_id: str
    from_tag: str
    invite_branch: str
    cseq: int = 1
    to_header: str = ""
    uri: str = ""                                       # the INVITE's Request-URI and To; a CANCEL repeats it
    from_uri: str = ""
    remote_target: str = ""                             # the answer's Contact: in-dialog requests go to it (12.1.2)
    routes: tuple[str, ...] = ()                        # the answer's proxies, ours first (12.1.2)
    ack_branch: str = ""                                # the ACK of the 2xx: a transaction of its own (13.2.2.4)

    remote_cseq: int = -1                               # the highest CSeq of the far end's requests (12.2.2)
    remote_media: tuple[str, int] | None = None         # where the answer said its audio is

    def answered_by(self, headers: dict[str, str]) -> None:
        """Take the far end's side of the dialog from its 2xx."""
        self.to_header = headers.get("to", "")
        self.remote_target = contact_uri(headers)
        self.routes = tuple(reversed(record_routes(headers)))
        self.ack_branch = "z9hG4bK" + uuid.uuid4().hex

    def owns(self, headers: dict[str, str]) -> bool:
        """Whether a request belongs to this dialog: the Call-ID and both tags (12.2.2)."""
        return (headers.get("call-id") == self.call_id
                and header_tag(headers.get("to", "")) == self.from_tag
                and header_tag(headers.get("from", "")) == header_tag(self.to_header))


@dataclass
class _Reinvite:
    """An INVITE the far end sent inside the call, and our final response: sent again when the INVITE is, and an
    acceptance also until its ACK (RFC 3261 13.3.1.4)."""
    transaction: tuple
    source: tuple[str, int]
    headers: dict[str, str]
    status: str
    extra: tuple[str, ...]
    body: str
    interval: float
    resend_at: float                                    # inf: nothing to resend
    deadline: float


# RFC 3261 17.1.2.2: a non-INVITE client transaction (our BYE) retransmits at T1, doubling up to T2, and gives up
# after Timer F = 64*T1. These are the protocol's own bounds, not ours to tune.
SIP_T1 = 0.5
SIP_T2 = 4.0
SIP_TIMER_F = 64 * SIP_T1


def q850_cause(reason: str) -> int | None:
    """The ISDN cause in a SIP Reason header (RFC 3326): ``SIP;cause=603, Q.850;text="Network, busy";cause=17`` -> 17.
    Several protocols and any order of parameters are allowed; quoted text may hold every delimiter."""
    bare = re.sub(r'"(?:\\.|[^"\\])*"', '""', reason)
    for value in bare.split(","):
        protocol, *parameters = (part.strip() for part in value.split(";"))
        if protocol.lower() == "q.850":
            for name, _, number in (part.partition("=") for part in parameters):
                if name.strip().lower() == "cause" and re.fullmatch(r"[0-9]{1,3}", number.strip()):
                    return int(number)
    return None


class SipOriginateCall:
    """Places one outbound call and reports ringing/answer/failure/hangup."""

    def __init__(
        self,
        host: str,
        port: int,
        target_host: str,
        target_port: int,
        media_host: str,
        media_port: int,
        on_connected: Callable[[tuple[str, int]], None],
        on_failed: Callable[[str], None],
        on_hangup: Callable[[], None],
        username: str | None = None,
        password: str | None = None,
        caller_number: str | None = None,
        packetization_ms: int = 20,
        audio_codec: str = "pcmu",
    ):
        if packetization_ms not in (10, 20):
            raise ValueError("SIP audio packetization must be 10 or 20 ms")
        if audio_codec not in ("pcmu", "pcma"):
            raise ValueError("SIP audio codec must be 'pcmu' or 'pcma'")
        # Optional digest credentials: with them a 401/407 challenge is answered (SIP trunk providers).
        self.username, self._password, self.caller_number = username, password, caller_number
        self.host = host
        self.port = port
        self.target_host = target_host
        self.target_port = target_port
        self.media_host = media_host
        self.media_port = media_port
        self.packetization_ms = packetization_ms
        self.audio_codec = audio_codec
        self.negotiated_codec: str | None = None
        self.on_connected = on_connected
        self.on_failed = on_failed
        self.on_hangup = on_hangup
        self._socket: socket.socket | None = None
        self._lock = threading.RLock()
        self._dialog: _Dialog | None = None
        self._answered = False
        self._finished = False
        # Set once this attempt's signalling worker has finished with the call. For an ANSWERED dialog that means
        # the dialog is over on the wire: the BYE we sent got its final response (or Timer F ran out), or the far
        # end's BYE was answered. After a CANCEL it means the INVITE got its final response (or Timer F ran out), and
        # that an answer which crossed the CANCEL has been hung up.
        self.cleared = threading.Event()
        self._bye: tuple[bytes, tuple, float] | None = None      # (request, transaction, sent at) awaiting a response
        self._cancel: tuple[bytes, float] | None = None    # (request, sent at): the INVITE's final response is due
        self._reinvite: _Reinvite | None = None            # the latest one; only the signalling thread uses it
        self._answers: collections.deque = collections.deque(maxlen=16)     # (transaction, status, extra) to the others
        self.bye_result: str | None = None                 # final status of our BYE, or "timeout"

    def _invite_sdp(self) -> str:
        payload_type, codec_name = (0, "PCMU") if self.audio_codec == "pcmu" else (8, "PCMA")
        return (
            "v=0\r\n"
            f"o=modem-lab 1 1 IN IP4 {self.media_host}\r\n"
            "s=Bell103Modem\r\n"
            f"c=IN IP4 {self.media_host}\r\n"
            "t=0 0\r\n"
            f"m=audio {self.media_port} RTP/AVP {payload_type}\r\n"
            f"a=rtpmap:{payload_type} {codec_name}/8000\r\n"
            f"a=ptime:{self.packetization_ms}\r\n"
            "a=sendrecv\r\n"
        )

    def dial(self, number: str, timeout: float | None = None) -> None:
        """Send the INVITE and run this call's signaling to completion.

        ``timeout`` is how long it may ring (the modem passes S7). Then the call is cancelled and reported as
        "timeout". None rings until the network ends the call.

        Intended to run in its own thread; reports outcomes only through the
        on_connected/on_failed/on_hangup callbacks.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        no_udp_reset(sock)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
        except OSError as exc:
            _sip_trace("bind_failed", local=f"{self.host}:{self.port}", error=type(exc).__name__)
            raise
        sock.settimeout(0.5)
        with self._lock:
            self._socket = sock
        call_id = f"{uuid.uuid4()}@modem-lab"
        from_tag = uuid.uuid4().hex[:12]
        branch = "z9hG4bK" + uuid.uuid4().hex
        dialog = _Dialog(call_id=call_id, from_tag=from_tag, invite_branch=branch)
        with self._lock:
            self._dialog = dialog
        local_port = sock.getsockname()[1]
        _sip_trace("bound", local=f"{sock.getsockname()[0]}:{local_port}")
        sdp = self._invite_sdp()
        from_user = self.caller_number or self.username or "modem"
        dialog.from_uri = f"sip:{from_user}@{self.target_host if self.username else self.host}"
        uri = dialog.uri = f"sip:{number}@{self.target_host}"

        def build_invite(auth_header: str | None = None) -> str:
            lines = (
                f"INVITE {uri} SIP/2.0\r\n"
                f"Via: SIP/2.0/UDP {self.host}:{local_port};branch={dialog.invite_branch};rport\r\n"
                f"From: <{dialog.from_uri}>;tag={from_tag}\r\n"
                f"To: <sip:{number}@{self.target_host}>\r\n"
                f"Call-ID: {call_id}\r\n"
                f"CSeq: {dialog.cseq} INVITE\r\n"
                f"Contact: <sip:{from_user}@{self.media_host}:{local_port}>\r\n"
                "Max-Forwards: 70\r\n"
            )
            if auth_header:
                lines += auth_header + "\r\n"
            return lines + f"Content-Type: application/sdp\r\nContent-Length: {len(sdp.encode())}\r\n\r\n{sdp}"

        try:
            sock.sendto(build_invite().encode(), (self.target_host, self.target_port))
            _sip_trace("invite_sent", target=f"{self.target_host}:{self.target_port}", local_port=local_port)
        except OSError as exc:                             # network unreachable, no route: there is no line
            _sip_trace("invite_send_failed", target=f"{self.target_host}:{self.target_port}", error=type(exc).__name__)
            self._fail_once("no line")
            sock.close()
            return
        challenged = False
        rang = False                                       # 180: the far end's line is free (183 may be an announcement)
        heard, unread = False, None
        first_deadline = time.monotonic() + 8.0            # no reply at all to the INVITE in this time: no line

        deadline = math.inf if timeout is None else time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                with self._lock:
                    if self._finished:
                        return
                try:
                    data, source = sock.recvfrom(65535)
                except socket.timeout:
                    if not heard and time.monotonic() > first_deadline:
                        self._fail_once("no response")
                        return
                    continue
                except (ConnectionRefusedError, ConnectionResetError): # Linux/Windows ICMP port unreachable
                    self._fail_once("no line")
                    return
                except OSError:
                    return
                with self._lock:
                    if self._finished:                     # hung up while we waited: this may be the final response
                        unread = data
                        return
                heard = True
                start_line, headers, body = parse_message(data)
                fields = start_line.split(" ", 2)
                status = fields[1] if len(fields) > 1 and fields[0] == "SIP/2.0" else "non_response"
                _sip_trace("response_received", status=status, source=f"{source[0]}:{source[1]}")
                if not start_line.startswith("SIP/2.0") or headers.get("call-id") != call_id:
                    continue
                fields = start_line.split(" ", 2)
                if len(fields) < 2:
                    continue
                code = fields[1]
                to_header = headers.get("to", "")
                if code in ("401", "407") and self.username and not challenged:
                    _sip_trace("auth_challenge", status=code)
                    challenged = True
                    from sip_auth import digest_response, parse_challenge  # noqa: PLC0415

                    chal = headers.get("www-authenticate") or headers.get("proxy-authenticate", "")
                    name = "Authorization" if code == "401" else "Proxy-Authorization"
                    # Under the lock: a hangup either comes first (then the challenge is the INVITE's final response
                    # and _finish_cancel ACKs it) or sees the new transaction, so its CANCEL names the INVITE we sent.
                    with self._lock:
                        if self._finished:
                            unread = data
                            return
                        self._send_ack(sock, dialog, with_route=False)
                        dialog.cseq += 1
                        dialog.invite_branch = "z9hG4bK" + uuid.uuid4().hex
                        sock.sendto(build_invite(f"{name}: " + digest_response(
                            self.username, self._password or "", "INVITE", uri, parse_challenge(chal))).encode(),
                            (self.target_host, self.target_port))
                    continue
                if code.startswith("1"):
                    rang = rang or code == "180"
                    if "tag=" in to_header:
                        dialog.to_header = to_header
                    continue
                if code.startswith("2"):
                    _sip_trace("answered", status=code)
                    remote_addr, answer_codecs = parse_remote_audio(body)
                    has_audio_media = any(line.strip().startswith("m=audio ") for line in body.splitlines())
                    if has_audio_media and self.audio_codec not in answer_codecs:
                        with self._lock:
                            if self._finished:                 # hung up after reading it: _finish_cancel takes it
                                unread = data
                                return
                            dialog.answered_by(headers)
                            self._answered = True
                            self._send_ack(sock, dialog, with_route=True)
                        self.hangup()
                        self.on_failed("sip g711 codec mismatch")
                        _sip_trace("failed", reason="g711_codec_mismatch")
                        return
                    self.negotiated_codec = self.audio_codec
                    with self._lock:
                        if self._finished:                     # hung up after reading it: _finish_cancel takes it
                            unread = data
                            return
                        dialog.answered_by(headers)
                        dialog.remote_media = remote_addr
                        # Publish answer state before ACK becomes visible to a
                        # peer/control thread; hangup must then choose BYE.
                        self._answered = True
                        self._send_ack(sock, dialog, with_route=True)
                        if self._finished:                     # hung up during the ACK: hangup() sent the BYE
                            return
                    self.on_connected(remote_addr or (self.target_host, self.target_port))
                    self._wait_for_hangup(sock, dialog)
                    return
                # Any other final response (4xx/5xx/6xx) ends the attempt.
                with self._lock:
                    if self._finished:                         # hung up after reading it: _finish_cancel ACKs it
                        unread = data
                        return
                    self._finished = True
                if "tag=" in to_header:
                    dialog.to_header = to_header
                self._send_ack(sock, dialog, with_route=False)
                cause = q850_cause(headers.get("reason", ""))
                self.on_failed(f"sip {code}" + (f" cause {cause}" if cause is not None else "")
                               + (" after ringing" if rang else ""))
                _sip_trace("failed", reason=f"sip_{code}")
                return
            if not heard:
                self._fail_once("no response")
                return
            # Only we stop waiting: without a CANCEL the far end rings on and answers to silence (Party Bowl,
            # 2026-12-16, which takes 30 s to answer).
            with self._lock:
                if self._finished:
                    return
                self.hangup()
            _sip_trace("failed", reason="timeout")
            self.on_failed("timeout")
        finally:
            try:
                self._finish_cancel(sock, unread)
                self._finish_bye(sock)
            finally:
                with self._lock:
                    self._socket = None
                sock.close()
                self.cleared.set()

    def _fail_once(self, reason: str) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
        _sip_trace("failed", reason=reason.replace(" ", "_"))
        self.on_failed(reason)

    def _send_ack(self, sock: socket.socket, dialog: _Dialog, with_route: bool) -> None:
        local_port = sock.getsockname()[1]
        # A 2xx's ACK goes to the answer's Contact, as a transaction of its own; a non-2xx's ACK repeats the INVITE's
        # Request-URI and branch (17.1.1.3).
        branch = dialog.ack_branch if with_route else dialog.invite_branch
        target, route = in_dialog_request(dialog.remote_target or dialog.uri or f"sip:{self.target_host}",
                                          dialog.routes if with_route else ())
        ack = (
            f"ACK {target} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.host}:{local_port};branch={branch};rport\r\n"
            f"{route}"
            f"From: <{dialog.from_uri}>;tag={dialog.from_tag}\r\n"
            f"To: {dialog.to_header}\r\n"
            f"Call-ID: {dialog.call_id}\r\n"
            f"CSeq: {dialog.cseq} ACK\r\n"
            "Max-Forwards: 70\r\nContent-Length: 0\r\n\r\n"
        )
        sock.sendto(ack.encode(), (self.target_host, self.target_port))

    def _wait_for_hangup(self, sock: socket.socket, dialog: _Dialog) -> None:
        sock.settimeout(0.5)
        while True:
            with self._lock:
                if self._finished:
                    return
            self._repeat_reinvite_answer(sock)
            try:
                data, source = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            request_line, headers, body = parse_message(data)
            if headers.get("call-id") != dialog.call_id:
                continue
            if self._bye_final(request_line, headers):
                return                                           # our BYE's response arrived before we looked
            if self._repeated_answer(request_line, headers, dialog):
                # Our ACK was lost and the answerer retransmits its 200 OK
                # (RFC 3261 13.2.2.4): ACK it again. Media is already running.
                with self._lock:
                    resend = not self._finished
                    if resend:
                        try:
                            self._send_ack(sock, dialog, with_route=True)
                        except OSError as exc:
                            # Keep listening: the next retransmission gets another try,
                            # and the far end's BYE must still be heard.
                            logger.warning("SIP ACK for a repeated 200 OK not sent: %s", exc)
                            resend = False
                if resend:
                    _sip_trace("ack_resent")
                continue
            method = request_line.split(" ", 1)[0].upper()
            if method != "BYE":
                try:
                    self._handle_request(sock, source, method, headers, body, dialog)
                except OSError as exc:                       # the far end asks again; the call is not affected
                    logger.warning("SIP answer to %s not sent: %s", method, exc)
            elif not dialog.owns(headers):
                self._send_stateless(sock, source, headers, "481 Call/Transaction Does Not Exist")
            else:
                self._send_stateless(sock, source, headers)
                with self._lock:
                    if self._finished:
                        if self._bye is not None and self.bye_result is None:
                            self.bye_result = "crossed"      # both ends hung up: the dialog is over
                        return
                    self._finished = True
                self.on_hangup()
                return

    def _handle_request(self, sock: socket.socket, source: tuple[str, int], method: str, headers: dict[str, str],
                        body: str, dialog: _Dialog) -> None:
        """Answer what the far end asks inside the call, other than BYE. Without an answer it may take the call for
        dead: a session timer that gets none ends it (RFC 4028 10)."""
        if method.startswith("SIP/") or not method:
            return
        number = int(parse_cseq(headers.get("cseq", ""))[0] or 0)
        transaction = (*top_via(headers), number)
        last = self._reinvite
        if method == "ACK":
            if last is not None and number == last.transaction[-1] and dialog.owns(headers):
                last.resend_at = math.inf
            return
        if method == "INVITE" and last is not None and last.transaction == transaction:
            self._send_stateless(sock, source, headers, last.status, last.extra, last.body)
            return
        if method == "CANCEL":                           # an INVITE of theirs already has its final response (9.2)
            known = last is not None and last.transaction == transaction
            self._send_stateless(sock, source, headers,
                                 "200 OK" if known else "481 Call/Transaction Does Not Exist")
            return
        for known, status, extra in self._answers:
            if known == (method, transaction):           # our answer was lost: the same one again (17.2.2)
                self._send_stateless(sock, source, headers, status, extra)
                return
        extra, answer = (), ""
        if not dialog.owns(headers):
            status = "481 Call/Transaction Does Not Exist"
        elif number <= dialog.remote_cseq:
            status = "500 Server Internal Error"         # 12.2.2: older than what this dialog has seen
        else:
            dialog.remote_cseq = number
            if method == "OPTIONS":
                status, extra = "200 OK", (ALLOWED_METHODS, "Accept: application/sdp")
            elif method != "INVITE":
                status, extra = "405 Method Not Allowed", (ALLOWED_METHODS,)
            elif keeps_media(body, dialog.remote_media, self.audio_codec):
                status, answer = "200 OK", self._invite_sdp()
                dialog.remote_target = contact_uri(headers) or dialog.remote_target     # 12.2.2
                contact = f"Contact: <sip:modem@{self.media_host}:{sock.getsockname()[1]}>"
                extra = (contact, ALLOWED_METHODS, "Content-Type: application/sdp")
            else:
                # A hold, another address or a switch to fax: refused, and the call stays as it is (14.2).
                status = "488 Not Acceptable Here"
        _sip_trace("request_answered", method=method, status=status.split(" ", 1)[0])
        if method == "INVITE":
            now = time.monotonic()
            self._reinvite = _Reinvite(transaction, source, headers, status, extra, answer, SIP_T1,
                                       now + SIP_T1 if answer else math.inf, now + SIP_TIMER_F)
        else:
            self._answers.append(((method, transaction), status, extra))
        self._send_stateless(sock, source, headers, status, extra, answer)

    def _repeat_reinvite_answer(self, sock: socket.socket) -> None:
        """Send our 200 OK to their INVITE again while its ACK is missing, and set how long to wait for a message."""
        last, now = self._reinvite, time.monotonic()
        if last is not None and now >= last.deadline:
            last.resend_at = math.inf                    # no ACK came; nothing in the call depends on it
        if last is not None and now >= last.resend_at:
            last.interval = min(last.interval * 2, SIP_T2)
            last.resend_at = now + last.interval
            try:
                self._send_stateless(sock, last.source, last.headers, last.status, last.extra, last.body)
            except OSError as exc:
                logger.warning("SIP 200 OK not sent again: %s", exc)
        sock.settimeout(max(0.01, min(0.5, last.resend_at - now)) if last is not None else 0.5)

    @staticmethod
    def _repeated_answer(first: str, headers: dict[str, str], dialog: _Dialog) -> bool:
        """True when this is a retransmitted 2xx to our INVITE, for this dialog."""
        parts = first.split()
        if len(parts) < 2 or parts[0].upper() != "SIP/2.0" or not parts[1].startswith("2"):
            return False
        number, method = parse_cseq(headers.get("cseq", ""))
        if method != "INVITE" or number != str(dialog.cseq):
            return False
        to_tag = header_tag(headers.get("to", ""))
        return (headers.get("call-id") == dialog.call_id
                and header_tag(headers.get("from", "")) == dialog.from_tag
                and to_tag != "" and to_tag == header_tag(dialog.to_header))

    def _bye_final(self, first: str, headers: dict[str, str]) -> bool:
        """True (and bye_result recorded) when this message is the final response to the BYE we sent."""
        with self._lock:
            bye = self._bye
        if bye is None or not first.upper().startswith("SIP/2.0"):
            return False
        parts = first.split()
        code = parts[1] if len(parts) > 1 else ""
        if (top_via(headers), parse_cseq(headers.get("cseq", ""))) == bye[1] and code[:1] in "23456" and code:
            self.bye_result = code
            _sip_trace("bye_final", status=code)
            return True
        return False

    def _finish_cancel(self, sock: socket.socket, data: bytes | None = None) -> None:
        """After hangup() sent a CANCEL: repeat it until it is answered, and take the INVITE's final response.

        That is normally 487. An answer may cross the CANCEL, and then the call is up and needs a BYE (RFC 3261 9.1).
        ``data`` is a message the dial loop had already read."""
        with self._lock:
            cancel, dialog = self._cancel, self._dialog
        if cancel is None or dialog is None:
            return
        request, start = cancel
        interval, resend_at, confirmed = SIP_T1, start + SIP_T1, False
        while (now := time.monotonic()) < start + SIP_TIMER_F:
            if not confirmed and now >= resend_at:
                try:
                    sock.sendto(request, (self.target_host, self.target_port))
                except OSError:
                    pass
                interval = min(interval * 2, SIP_T2)
                resend_at = now + interval
            wake = start + SIP_TIMER_F if confirmed else min(resend_at, start + SIP_TIMER_F)
            sock.settimeout(max(0.01, wake - now))
            try:
                message, data = data or sock.recvfrom(65535)[0], None
            except socket.timeout:
                continue
            except OSError:
                return
            first, headers, _ = parse_message(message)
            fields, cseq = first.split(), headers.get("cseq", "").split()
            if (headers.get("call-id") != dialog.call_id or not first.startswith("SIP/2.0") or len(fields) < 2
                    or len(cseq) != 2 or cseq[0] != str(dialog.cseq) or fields[1].startswith("1")):
                continue
            if cseq[1].upper() == "CANCEL":
                confirmed = True
            elif cseq[1].upper() == "INVITE":
                _sip_trace("cancel_final", status=fields[1])
                answered = fields[1].startswith("2")
                if answered:
                    dialog.answered_by(headers)
                elif "tag=" in headers.get("to", ""):
                    dialog.to_header = headers["to"]
                self._send_ack(sock, dialog, with_route=answered)
                if answered:
                    with self._lock:
                        self._send_bye(sock, dialog)
                return
        _sip_trace("cancel_timeout")

    def _send_bye(self, sock: socket.socket, dialog: _Dialog) -> None:
        """Send the BYE; _finish_bye then retransmits it and takes its final response. Caller holds the lock."""
        dialog.cseq += 1
        branch = "z9hG4bK" + uuid.uuid4().hex
        target, route = in_dialog_request(dialog.remote_target or dialog.uri or f"sip:{self.target_host}",
                                          dialog.routes)
        request = (
            f"BYE {target} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.host}:{sock.getsockname()[1]};branch={branch};rport\r\n"
            f"{route}"
            f"From: <{dialog.from_uri}>;tag={dialog.from_tag}\r\n"
            f"To: {dialog.to_header}\r\n"
            f"Call-ID: {dialog.call_id}\r\n"
            f"CSeq: {dialog.cseq} BYE\r\n"
            "Max-Forwards: 70\r\nContent-Length: 0\r\n\r\n"
        ).encode()
        self._bye = (request, (top_via(parse_message(request)[1]), (str(dialog.cseq), "BYE")), time.monotonic())
        try:
            sock.sendto(request, (self.target_host, self.target_port))
        except OSError:
            pass

    def _finish_bye(self, sock: socket.socket) -> None:
        """Run the BYE that hangup() sent as a non-INVITE client transaction on this call's own socket."""
        with self._lock:
            bye, dialog = self._bye, self._dialog
        if bye is None or dialog is None or self.bye_result is not None:
            return
        request, _transaction, start = bye                  # timers run from the BYE's own transmission
        interval = SIP_T1
        resend_at = start + interval
        while True:
            now = time.monotonic()
            if now - start >= SIP_TIMER_F:
                self.bye_result = "timeout"
                _sip_trace("bye_timeout")
                return
            sock.settimeout(max(0.01, min(resend_at, start + SIP_TIMER_F) - now))
            try:
                data, source = sock.recvfrom(65535)
            except socket.timeout:
                if time.monotonic() >= resend_at:
                    try:
                        sock.sendto(request, (self.target_host, self.target_port))
                    except OSError:
                        pass
                    interval = min(interval * 2, SIP_T2)
                    resend_at = time.monotonic() + interval
                continue
            except OSError:
                self.bye_result = "socket closed"
                return
            first, headers, _ = parse_message(data)
            if headers.get("call-id") != dialog.call_id:
                continue
            if self._bye_final(first, headers):
                return
            if first.upper().startswith("SIP/2.0"):
                continue
            if first.split(" ", 1)[0].upper() == "BYE":          # the far end hung up as well: the dialog is over
                if not dialog.owns(headers):
                    self._send_stateless(sock, source, headers, "481 Call/Transaction Does Not Exist")
                    continue
                self._send_stateless(sock, source, headers)
                self.bye_result = "crossed"
                return

    @staticmethod
    def _send_stateless(sock: socket.socket, source: tuple[str, int], headers: dict[str, str],
                        status: str = "200 OK", extra: tuple[str, ...] = (), body: str = "") -> None:
        lines = [
            f"SIP/2.0 {status}",
            f"Via: {headers.get('via', '')}",
            f"From: {headers.get('from', '')}",
            f"To: {headers.get('to', '')}",
            f"Call-ID: {headers.get('call-id', '')}",
            f"CSeq: {headers.get('cseq', '')}",
            *extra,
            f"Content-Length: {len(body.encode())}",
            "",
            body,
        ]
        sock.sendto("\r\n".join(lines).encode(), source)

    def hangup(self) -> None:
        """Locally end the call: CANCEL if still ringing, BYE if answered."""
        with self._lock:
            if self._finished:
                return
            answered = self._answered
            dialog = self._dialog
            sock = self._socket
            # Keep socket ownership until the terminating request is sent.
            # dial() observes _finished under this same lock, then closes
            # its socket in finally; publishing it earlier races CANCEL/BYE.
            if sock is None or dialog is None:
                self._finished = True
                return
            self._finished = True
            if answered:
                # The dial thread, still holding this socket in _wait_for_hangup, completes the transaction
                # (retransmits, final response or Timer F) and then sets ``cleared``.
                self._send_bye(sock, dialog)
                return
            request = (
                f"CANCEL {dialog.uri} SIP/2.0\r\n"
                f"Via: SIP/2.0/UDP {self.host}:{sock.getsockname()[1]};branch={dialog.invite_branch};rport\r\n"
                f"From: <{dialog.from_uri}>;tag={dialog.from_tag}\r\n"
                f"To: <{dialog.uri}>\r\n"
                f"Call-ID: {dialog.call_id}\r\n"
                f"CSeq: {dialog.cseq} CANCEL\r\n"
                "Max-Forwards: 70\r\nContent-Length: 0\r\n\r\n"
            ).encode()
            self._cancel = (request, time.monotonic())     # _finish_cancel does the rest, as for the BYE
            try:
                sock.sendto(request, (self.target_host, self.target_port))
            except OSError:
                pass
