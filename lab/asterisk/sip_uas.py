#!/usr/bin/env python3
"""Minimal inbound SIP user agent for the isolated modem lab."""

import collections
import logging
import os
import re
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)


def _sip_trace(event: str, **fields: object) -> None:
    """Emit opt-in SIP setup metadata without headers, SDP, or credentials."""
    if os.environ.get("EL_MODEM_SIP_TRACE") != "1":
        return
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"SIPTRACE side=answerer event={event} {details}".rstrip(), file=sys.stderr, flush=True)


def parse_caller(from_header: str, *, privacy: str = "") -> dict:
    """Caller ID from a SIP From header: ``"Name" <sip:number@host>;tag=x`` -> {'name': 'Name', 'number': 'number'}."""
    import re  # noqa: PLC0415

    m = re.search(r'sips?:([^@>;\s]+)', from_header)
    name = re.match(r'\s*"([^"]*)"', from_header)
    if not name:
        name = re.match(r'\s*([^<"]+?)\s*<', from_header)
    number = m.group(1) if m else ""
    display = name.group(1).strip() if name else ""
    restricted = "id" in {token.strip().lower() for token in re.split(r"[;,]", privacy)}
    restricted = restricted or number.lower() in ("anonymous", "restricted", "unavailable")
    if restricted:
        return {"number": "", "name": "", "presentation": "restricted", "technology": "SIP"}
    return {"number": number, "name": display, "presentation": "allowed", "technology": "SIP"}


def header_tag(value: str) -> str:
    """The tag parameter of a From/To header value, or "".

    The parameter name is case-insensitive and may have whitespace around
    "=" (RFC 3261 7.3.1, 25.1); the tag value itself is compared exactly.
    """
    value = value or ""
    opened = value.find("<")
    closed = value.find(">", opened) if opened >= 0 else -1
    if closed >= 0:
        value = value[closed + 1:]                       # header parameters follow the <URI>
    match = re.search(r";\s*tag\s*=\s*([^;>\s,]+)", value, re.IGNORECASE)
    return match.group(1) if match else ""


def parse_cseq(value: str) -> tuple[str, str]:
    """(sequence number, METHOD) of a CSeq header; ("", "") if malformed."""
    parts = (value or "").split()
    if len(parts) != 2 or not re.fullmatch(r"[0-9]+", parts[0]):
        return "", ""
    number = parts[0].lstrip("0") or "0"
    if len(number) > 10:                                 # 8.1.1.5: below 2**31
        return "", ""
    return number, parts[1].upper()


def top_via(headers: dict[str, str]) -> tuple[str, str]:
    """(sent-by, branch) of the topmost Via: with the CSeq they name a transaction (RFC 3261 17.1.3, 17.2.3)."""
    value = headers.get("via", "").split(",", 1)[0]
    sent_by = re.match(r"\s*SIP\s*/\s*2\.0\s*/\s*\w+\s+([^;\s]+)", value, re.IGNORECASE)
    branch = re.search(r";\s*branch\s*=\s*([^;\s]+)", value, re.IGNORECASE)
    return sent_by.group(1).lower() if sent_by else "", branch.group(1) if branch else ""


def contact_uri(headers: dict[str, str]) -> str:
    """The URI of a Contact header ("<sip:...>;params" or a bare URI), or ""."""
    value = (headers.get("contact") or headers.get("m") or "").strip()
    match = re.search(r"<([^<>]*)>", value)
    return (match.group(1) if match else value.split(";", 1)[0]).strip()


def record_routes(headers: dict[str, str]) -> tuple[str, ...]:
    """The URIs of the Record-Route headers, in the order the message carries them."""
    return tuple(uri.strip() for uri in re.findall(r"<([^<>]*)>", headers.get("record-route", "")) if uri.strip())


def in_dialog_request(remote_target: str, routes: tuple[str, ...]) -> tuple[str, str]:
    """(Request-URI, Route header lines) of a request inside a dialog (RFC 3261 12.2.1.1).

    The request names the far end's Contact and passes the proxies that recorded themselves. A first proxy without
    ``lr`` is a strict router: it takes the Request-URI, and the Contact goes last in the route."""
    if routes and not re.search(r";\s*lr\s*(?:[=;?]|$)", routes[0], re.IGNORECASE):
        remote_target, routes = routes[0], (*routes[1:], remote_target)
    return remote_target, "".join(f"Route: <{uri}>\r\n" for uri in routes)


ALLOWED_METHODS = "Allow: INVITE, ACK, CANCEL, BYE, OPTIONS"


@dataclass
class SipInvite:
    source: tuple[str, int]
    headers: dict[str, str]
    request_uri: str
    body: str
    to_tag: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    answered: bool = False
    cancelled: bool = False
    ring_deadline: float = 0.0
    negotiated_codec: str | None = None
    # From the 200 OK until its ACK (SipIncomingCallServer._run_timers):
    answer_sdp: str = ""
    on_confirmed: Callable[[], None] | None = None
    resend_at: float = 0.0
    resend_interval: float = 0.0
    ack_deadline: float = 0.0
    hung_up: bool = False                                # we hung up before the ACK: the BYE waits for it
    final: str = ""                                      # the refusal it got: a repeated INVITE gets it again
    remote_cseq: int = 0                                 # the highest CSeq the far end used in this dialog
    ended_by: tuple = ()                                 # the far end's BYE transaction; a repeat gets 200 again
    refreshes: "SipInvite | None" = None                 # a repeated INVITE inside this call, accepted
    forget_at: float = 0.0                               # until then a late message still finds the ended call

    def __post_init__(self) -> None:
        self.remote_cseq = int(parse_cseq(self.headers.get("cseq", ""))[0] or 0)


@dataclass
class _Bye:
    """A BYE we sent, resent until its final response (RFC 3261 17.1.2)."""
    request: bytes
    target: tuple[str, int]
    invite: SipInvite
    via: tuple[str, str]
    resend_at: float
    resend_interval: float
    deadline: float


def parse_message(data: bytes) -> tuple[str, dict[str, str], str]:
    text = data.decode("utf-8", "replace")
    head, _, body = text.partition("\r\n\r\n")
    lines = head.split("\r\n")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        key, separator, value = line.partition(":")
        if separator:
            normalized = key.strip().lower()
            if normalized in headers:
                headers[normalized] += "," + value.strip()
            else:
                headers[normalized] = value.strip()
    return lines[0] if lines else "", headers, body


def parse_remote_audio(body: str) -> tuple[tuple[str, int] | None, tuple[str, ...]]:
    """Return the first IPv4 audio target and recognized static G.711 offers."""
    session_ip = None
    media_ip = None
    remote_port = None
    audio_payloads: list[int] = []
    rtpmap: dict[int, tuple[str, int]] = {}
    in_audio = False
    found_audio = False
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line.startswith("m="):
            if line.startswith("m=audio ") and not found_audio:
                parts = line.split()
                if len(parts) >= 4 and parts[2].upper() == "RTP/AVP":
                    try:
                        remote_port = int(parts[1].split("/", 1)[0])
                        audio_payloads = [int(item) for item in parts[3:]]
                        found_audio = in_audio = remote_port > 0
                    except ValueError:
                        in_audio = False
            else:
                in_audio = False
        elif line.startswith("c=IN IP4 "):
            ip = line.rsplit(" ", 1)[-1]
            if in_audio:
                media_ip = ip
            elif not found_audio:
                session_ip = ip
        elif in_audio and line.startswith("a=rtpmap:"):
            payload_text, separator, encoding = line[len("a=rtpmap:"):].partition(" ")
            if not separator:
                continue
            try:
                payload = int(payload_text)
                name, _, rate_text = encoding.partition("/")
                rate = int(rate_text.split("/", 1)[0])
            except ValueError:
                continue
            rtpmap[payload] = (name.lower(), rate)

    remote_ip = media_ip or session_ip
    remote = (remote_ip, remote_port) if remote_ip and remote_port and remote_port > 0 else None
    if remote is None:
        audio_payloads = []
    codecs: list[str] = []
    for payload in audio_payloads:
        mapped = rtpmap.get(payload)
        static_codec = {0: "pcmu", 8: "pcma"}.get(payload)
        if static_codec is not None:
            # RFC 3551 assigns these static payload types; an rtpmap must not
            # silently relabel them as the other G.711 law.
            codec = static_codec if mapped in (None, (static_codec, 8000)) else None
        elif mapped is None:
            codec = None
        else:
            # Only static G.711 payloads are currently implemented by the
            # media session. Dynamic mappings need payload-type negotiation.
            codec = None
        if codec is not None and codec not in codecs:
            codecs.append(codec)
    return remote, tuple(codecs)


def keeps_media(body: str, remote: tuple[str, int] | None, codec: str | None) -> bool:
    """Whether the SDP of a request inside a call leaves the media as it is, so that it can be accepted.

    That is what a session timer sends (RFC 4028 7.4): the same address and codec again. A hold, another address, a
    further stream or a switch to T.38 fax is a change. So may be a request without SDP: it asks for our offer, and
    only its ACK says where the audio goes then, when it is too late to refuse."""
    lines = [line.strip() for line in body.splitlines()]
    if (sum(line.startswith("m=") for line in lines) != 1
            or any(line in ("a=sendonly", "a=recvonly", "a=inactive") for line in lines)):
        return False
    address, codecs = parse_remote_audio(body)
    return address is not None and address == remote and codec in codecs


def parse_remote_rtp(body: str) -> tuple[str, int] | None:
    """Return the first IPv4 RTP target from an SDP body."""
    return parse_remote_audio(body)[0]


class SipIncomingCallServer:
    def __init__(
        self,
        host: str,
        port: int,
        media_host: str,
        media_port: int,
        on_incoming: Callable[[], None],
        on_ring: Callable[[], None],
        on_hangup: Callable[[], None],
        ring_interval: float = 6.0,
        packetization_ms: int = 20,
        supported_audio_codecs: tuple[str, ...] = ("pcmu", "pcma"),
        busy: Callable[[], bool] | None = None,
    ):
        if packetization_ms not in (10, 20):
            raise ValueError("SIP audio packetization must be 10 or 20 ms")
        if not supported_audio_codecs or any(
            codec not in ("pcmu", "pcma") for codec in supported_audio_codecs
        ):
            raise ValueError("SIP supports only PCMU and PCMA audio codecs")
        self.host = host
        self.port = port
        self.media_host = media_host
        self.media_port = media_port
        self.packetization_ms = packetization_ms
        self.supported_audio_codecs = tuple(dict.fromkeys(supported_audio_codecs))
        self.on_incoming = on_incoming
        self.on_ring = on_ring
        self.on_hangup = on_hangup
        # True while the modem is busied out (ATH1): every new call is answered 486 Busy Here.
        self.busy = busy
        self.ring_interval = ring_interval
        self._socket: socket.socket | None = None
        self.last_caller: dict = {}              # {'number','name'} of the most recent INVITE's From header
        self.registration = None                # a SipRegistration sharing this socket (see sip_auth.py)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._invite: SipInvite | None = None          # the call that rings or is up: one line
        self._unacked: list[SipInvite] = []             # answered, no ACK yet; may outlive the call on the line
        self._byes: list[_Bye] = []
        self._ended: collections.deque[SipInvite] = collections.deque(maxlen=64)    # calls that are over or refused
        self._closing = False

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        from udp_reset import no_udp_reset
        no_udp_reset(sock)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(0.2)
        self._socket = sock
        _sip_trace("bound", local=f"{sock.getsockname()[0]}:{sock.getsockname()[1]}")
        self._thread = threading.Thread(target=self._serve, name="sip-uas", daemon=True)
        self._thread.start()

    def _send_response(
        self,
        invite: SipInvite,
        status: str,
        body: str = "",
        extra_headers: tuple[tuple[str, str], ...] = (),
    ) -> None:
        if self._socket is None:
            return
        lines = [
            f"SIP/2.0 {status}",
            f"Via: {invite.headers.get('via', '')}",
            f"From: {invite.headers.get('from', '')}",
            f"To: {self._tagged_to(invite)}",
            f"Call-ID: {invite.headers.get('call-id', '')}",
            f"CSeq: {invite.headers.get('cseq', '')}",
        ]
        lines.extend(f"{key}: {value}" for key, value in extra_headers)
        if invite.headers.get("record-route") and not status.startswith("100") and status[0] in "12":
            lines.append(f"Record-Route: {invite.headers['record-route']}")     # 12.1.1: the caller's route set too
        if body:
            lines.extend(
                (
                    "Contact: <sip:modem@{}:{}>".format(self.media_host, self.port),
                    "Content-Type: application/sdp",
                )
            )
        lines.extend((f"Content-Length: {len(body.encode())}", "", body))
        self._socket.sendto("\r\n".join(lines).encode(), invite.source)
        _sip_trace("response_sent", status=status.split(" ", 1)[0], target=f"{invite.source[0]}:{invite.source[1]}")

    @staticmethod
    def _tagged_to(invite: SipInvite) -> str:
        to_value = invite.headers.get("to", "")
        if header_tag(to_value):
            return to_value
        return f"{to_value};tag={invite.to_tag}"

    @property
    def negotiated_codec(self) -> str | None:
        with self._lock:
            return self._invite.negotiated_codec if self._invite is not None else None

    def _answer_sdp(self, codec: str = "pcmu") -> str:
        if codec not in ("pcmu", "pcma"):
            raise ValueError("SIP supports only PCMU and PCMA audio codecs")
        payload_type, codec_name = (0, "PCMU") if codec == "pcmu" else (8, "PCMA")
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

    # RFC 3261 17.1.1.1, 13.3.1.4: an unanswered message goes out again after T1, doubling up to T2, for 64*T1. A 200 OK
    # waits for its ACK that way, and a BYE for its response.
    resend_s = 0.5
    resend_cap_s = 4.0
    transaction_timeout_s = 64 * resend_s

    def answer(self, on_confirmed: Callable[[], None]) -> bool:
        """Send the 200 OK and return; False if there is no call to answer.

        ``on_confirmed()`` follows when the ACK arrives. If it never does, or the caller hangs up first,
        ``on_hangup()`` follows instead. The caller of this method (ATA) is never held up."""
        with self._lock:
            invite = self._invite
            if invite is None or invite.cancelled or invite.answered:
                return False
            _, offered_codecs = parse_remote_audio(invite.body)
            invite.negotiated_codec = next(
                (codec for codec in self.supported_audio_codecs if codec in offered_codecs),
                None,
            )
            if invite.negotiated_codec is None:
                self._refuse(invite, "488 Not Acceptable Here")
                return False
            now = time.monotonic()
            invite.answered = True
            invite.on_confirmed = on_confirmed
            invite.answer_sdp = self._answer_sdp(invite.negotiated_codec)
            invite.resend_interval = self.resend_s
            invite.resend_at = now + self.resend_s
            invite.ack_deadline = now + self.transaction_timeout_s
            self._unacked.append(invite)
            self._send_logged(invite, "200 OK", invite.answer_sdp)
        return True

    def _run_timers(self) -> None:
        """Resend what is still unanswered, and give up on what has waited too long. Runs on the SIP thread."""
        now, lost = time.monotonic(), False
        with self._lock:
            for invite in list(self._unacked):
                if now >= invite.ack_deadline:
                    # The dialog exists once a 2xx is sent: end it with BYE and
                    # forget the call. Keeping it made auto-answer answer it again
                    # on every ring, forever, and the modem was busy for everyone.
                    self._unacked = [i for i in self._unacked if i is not invite]
                    if invite.refreshes is not None:    # nothing in the call depends on it: the call goes on
                        self._end(invite)
                        _sip_trace("ack_timeout", source=f"{invite.source[0]}:{invite.source[1]}")
                        continue
                    on_the_line = self._invite is invite
                    self._end(invite)
                    self._send_bye(invite)
                    _sip_trace("ack_timeout", source=f"{invite.source[0]}:{invite.source[1]}")
                    if on_the_line:
                        logger.warning("SIP ACK timed out for incoming modem call; ended it")
                        lost = True
                elif now >= invite.resend_at:
                    invite.resend_interval = min(invite.resend_interval * 2, self.resend_cap_s)
                    invite.resend_at = now + invite.resend_interval
                    self._send_logged(invite, "200 OK", invite.answer_sdp)
            for bye in list(self._byes):
                if now >= bye.deadline:
                    self._byes.remove(bye)
                    _sip_trace("bye_timeout")
                elif now >= bye.resend_at:
                    bye.resend_interval = min(bye.resend_interval * 2, self.resend_cap_s)
                    bye.resend_at = now + bye.resend_interval
                    self._send_request(bye)
        if lost:
            self.on_hangup()

    def _send_logged(self, invite: SipInvite, status: str, body: str = "") -> None:
        """Send a response; a failed send is logged, and retransmission or the
        ACK timeout then decides the call, never a stuck slot."""
        try:
            self._send_response(invite, status, body)
        except OSError as exc:
            logger.warning("SIP %s not sent: %s", status, exc)

    def remote_rtp(self) -> tuple[str, int] | None:
        """RTP address the current/last answered caller advertised in its
        INVITE SDP, i.e. where this side should send outgoing media."""
        with self._lock:
            invite = self._invite
            if invite is None:
                return None
            return parse_remote_audio(invite.body)[0]

    def hangup(self) -> None:
        """End the call from our side. on_hangup() is for what the far end does: whoever calls this knows already."""
        with self._lock:
            invite, self._invite = self._invite, None
            if invite is None:
                return
            if not invite.answered:
                self._refuse(invite, "487 Request Terminated")
            elif any(waiting is invite for waiting in self._unacked):
                invite.hung_up = True                   # RFC 3261 15: no BYE before the ACK or its timeout
            else:
                self._end(invite)
                self._send_bye(invite)

    def _end(self, invite: SipInvite) -> None:
        """The call is over: take it off the line, and know it for as long as its messages can still arrive."""
        if self._invite is invite:
            self._invite = None
        self._unacked = [i for i in self._unacked if i.refreshes is not invite]
        if not any(ended is invite for ended in self._ended):
            invite.forget_at = time.monotonic() + self.transaction_timeout_s
            self._ended.append(invite)

    def _refuse(self, invite: SipInvite, status: str) -> None:
        """End an unanswered call with this final response."""
        invite.cancelled, invite.final = True, status
        self._end(invite)
        self._send_logged(invite, status)

    def _calls(self) -> list[SipInvite]:
        """Every call a message can still belong to, the one on the line first. The caller holds the lock."""
        now = time.monotonic()
        while self._ended and self._ended[0].forget_at <= now:
            self._ended.popleft()
        return [*([self._invite] if self._invite is not None else []), *self._unacked, *self._ended]

    def _call_of_transaction(self, headers: dict[str, str]) -> SipInvite | None:
        """The call whose INVITE this is again, or whose INVITE this CANCEL names (RFC 3261 17.2.3, 9.2)."""
        def key(message: dict[str, str]) -> tuple:
            return message.get("call-id"), top_via(message), parse_cseq(message.get("cseq", ""))[0]
        return next((invite for invite in self._calls() if key(invite.headers) == key(headers)), None)

    def _in_dialog(self, invite: SipInvite, headers: dict[str, str]) -> bool:
        """Whether a request belongs to this call's dialog: the Call-ID and both tags (RFC 3261 12)."""
        return (headers.get("call-id") == invite.headers.get("call-id")
                and header_tag(headers.get("to", "")) == header_tag(self._tagged_to(invite))
                and header_tag(headers.get("from", "")) == header_tag(invite.headers.get("from", "")))

    def _send_bye(self, invite: SipInvite) -> None:
        """Send the BYE that ends an answered call; _run_timers resends it. The caller holds the lock."""
        # The far end's Contact, not the INVITE's Request-URI: that one names us. A far end that sent no Contact
        # still gets the address its From names.
        remote_target = contact_uri(invite.headers) or contact_uri({"contact": invite.headers.get("from", "")})
        uri, route = in_dialog_request(remote_target, record_routes(invite.headers))
        via = f"SIP/2.0/UDP {self.host}:{self.port};branch=z9hG4bK{uuid.uuid4().hex};rport"
        request = (
            f"BYE {uri} SIP/2.0\r\n"
            f"Via: {via}\r\n"
            f"{route}"
            f"From: {self._tagged_to(invite)}\r\n"
            f"To: {invite.headers.get('from', '')}\r\n"
            f"Call-ID: {invite.headers.get('call-id', '')}\r\n"
            "CSeq: 2 BYE\r\n"
            "Max-Forwards: 70\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        now = time.monotonic()
        # To where the INVITE came from, whatever the Contact says: behind a NAT that is the only address that works.
        bye = _Bye(request, invite.source, invite, top_via({"via": via}), now + self.resend_s, self.resend_s,
                   now + self.transaction_timeout_s)
        self._byes.append(bye)
        self._send_request(bye)

    def _send_request(self, bye: _Bye) -> None:
        if self._socket is None:
            return
        try:
            self._socket.sendto(bye.request, bye.target)
        except OSError as exc:
            logger.warning("SIP BYE not sent: %s", exc)

    def _take_bye_response(self, status_line: str, headers: dict[str, str]) -> bool:
        """True when this response is for a BYE of ours; a final one ends the resending."""
        if parse_cseq(headers.get("cseq", ""))[1] != "BYE":
            return False
        with self._lock:
            bye = next((b for b in self._byes if b.via == top_via(headers)), None)     # 17.1.3
            if bye is None:
                return False
            code = (status_line.split() + ["", ""])[1]
            if code[:1] in ("2", "3", "4", "5", "6"):
                self._byes.remove(bye)
                _sip_trace("bye_final", status=code)
        return True

    def _serve(self) -> None:
        assert self._socket is not None
        while not self._stop.is_set():
            try:
                self._run_timers()
                self._emit_periodic_ring()
            except Exception:                              # noqa: BLE001
                logger.exception("SIP timers failed")
            try:
                data, source = self._socket.recvfrom(65535)
            except socket.timeout:
                continue
            except ConnectionResetError:
                # Winsock surfaces a prior UDP send's ICMP error here. Keep
                # the listener available to new callers rather than killing it.
                continue
            except OSError:
                if not self._stop.is_set():
                    logger.exception("SIP modem socket failed")
                return
            try:
                self._handle_message(data, source)
            except Exception:                              # noqa: BLE001
                # One bad message or failed send must not end the listener: the modem would take no more calls.
                logger.exception("SIP message not handled")

    def _handle_message(self, data: bytes, source: tuple[str, int]) -> None:
        request_line, headers, body = parse_message(data)
        method = request_line.split(" ", 1)[0].upper()
        if method in {"INVITE", "ACK", "CANCEL", "BYE"}:
            _sip_trace("request_received", method=method, source=f"{source[0]}:{source[1]}")
        if request_line.startswith("SIP/2.0"):
            if not self._take_bye_response(request_line, headers) and self.registration is not None:
                self.registration.deliver(data)         # responses to our REGISTERs
        elif len(request_line.split()) != 3:
            _sip_trace("malformed_request")             # no method, URI and version: nothing to answer
        elif method == "INVITE":
            self._handle_invite(request_line, headers, body, source)
        elif method == "ACK":
            self._handle_ack(headers)
        elif method == "CANCEL":
            self._handle_cancel(headers, source)
        elif method == "BYE":
            self._handle_bye(headers, source)
        elif method == "OPTIONS":
            self._handle_options(headers, source)
        else:
            self._send_stateless(source, headers, "405 Method Not Allowed", extra=(ALLOWED_METHODS,))

    def _handle_options(self, headers: dict[str, str], source: tuple[str, int]) -> None:
        """Is this modem, or this call, still there? A repeated question gets the same answer."""
        with self._lock:
            invite = next((i for i in self._calls() if self._in_dialog(i, headers)), None)
        if header_tag(headers.get("to", "")) and (invite is None or invite is not self._invite):
            self._send_stateless(source, headers, "481 Call/Transaction Does Not Exist")
        else:
            self._send_stateless(source, headers, "200 OK", invite, (ALLOWED_METHODS, "Accept: application/sdp"))

    def _emit_periodic_ring(self) -> None:
        now = time.monotonic()
        with self._lock:
            invite = self._invite
            if (
                invite is None
                or invite.answered
                or invite.cancelled
                or now < invite.ring_deadline
            ):
                return
            invite.ring_deadline = now + self.ring_interval
        self.on_ring()
        with self._lock:
            if self._invite is invite and not invite.answered and not invite.cancelled:
                self._send_logged(invite, "180 Ringing")

    def _handle_invite(
        self,
        request_line: str,
        headers: dict[str, str],
        body: str,
        source: tuple[str, int],
    ) -> None:
        request_uri = request_line.split()[1]
        with self._lock:
            again = self._call_of_transaction(headers)
            if again is not None:                       # our response was lost: the same one again (17.2.1)
                if again.final:
                    self._send_response(again, again.final)
                elif not again.answered:
                    self._send_response(again, "180 Ringing")
                elif any(waiting is again for waiting in self._unacked):
                    self._send_response(again, "200 OK", again.answer_sdp)
                return
            temporary = SipInvite(source, headers, request_uri, body)
            if header_tag(headers.get("to", "")):       # inside a dialog: never a new call
                self._handle_reinvite(temporary)
                return
            current = self._invite
            if current is not None or self._closing or (self.busy is not None and self.busy()):
                self._refuse(temporary, "486 Busy Here")
                return
            invite = SipInvite(
                source=source,
                headers=headers,
                request_uri=request_uri,
                body=body,
                ring_deadline=time.monotonic() + self.ring_interval,
            )
            self._invite = invite
            self._send_logged(invite, "100 Trying")
        self.last_caller = parse_caller(headers.get("from", ""), privacy=headers.get("privacy", ""))
        self.on_incoming()
        self.on_ring()
        with self._lock:                                # the terminal may have answered or refused it by now
            if self._invite is invite and not invite.answered and not invite.cancelled:
                self._send_logged(invite, "180 Ringing")

    def _handle_reinvite(self, request: SipInvite) -> None:
        """An INVITE inside a call that is up. One that leaves the media as it is (a session timer asking whether the
        call still stands) is accepted; a change (hold, another media address) is not supported, and 488 leaves the
        call as it is (RFC 3261 14.2). The caller holds the lock."""
        invite = next((i for i in self._calls() if self._in_dialog(i, request.headers)), None)
        if invite is None or invite is not self._invite:
            status = "481 Call/Transaction Does Not Exist"
        elif request.remote_cseq <= invite.remote_cseq:
            status = "500 Server Internal Error"        # 12.2.2: older than what this dialog has seen
        else:
            invite.remote_cseq = request.remote_cseq
            if invite.answered and keeps_media(request.body, parse_remote_rtp(invite.body), invite.negotiated_codec):
                self._accept(request, invite)
                return
            status = "488 Not Acceptable Here"
        self._refuse(request, status)

    def _accept(self, request: SipInvite, invite: SipInvite) -> None:
        """Say 200 OK to a repeated INVITE of a call; _run_timers resends it until its ACK. The caller holds the lock."""
        now = time.monotonic()
        if contact_uri(request.headers):                # our BYE goes to the latest one (12.2.2)
            invite.headers["contact"] = f"<{contact_uri(request.headers)}>"
        request.answered, request.refreshes = True, invite
        request.answer_sdp = self._answer_sdp(invite.negotiated_codec)
        request.resend_interval = self.resend_s
        request.resend_at, request.ack_deadline = now + self.resend_s, now + self.transaction_timeout_s
        self._unacked.append(request)
        self._send_logged(request, "200 OK", request.answer_sdp)

    def _handle_ack(self, headers: dict[str, str]) -> None:
        with self._lock:
            # The ACK for our 2xx: same dialog (both tags) and the INVITE's
            # CSeq number. A stray ACK with only a reused Call-ID is not it.
            number, method = parse_cseq(headers.get("cseq", ""))
            invite = next((i for i in self._unacked if self._in_dialog(i, headers) and method == "ACK"
                           and (number, "INVITE") == parse_cseq(i.headers.get("cseq", ""))), None)
            if invite is None:
                if any(i.headers.get("call-id") == headers.get("call-id") for i in self._unacked):
                    _sip_trace("ack_ignored", reason="dialog_mismatch")
                return
            self._unacked = [i for i in self._unacked if i is not invite]
            confirmed = invite.on_confirmed
            if invite.refreshes is not None:
                self._end(invite)                       # a late copy of it is still known
            elif invite.hung_up:
                self._end(invite)
                self._send_bye(invite)
                confirmed = None
        _sip_trace("ack_matched")
        if confirmed is not None:
            confirmed()

    def _handle_cancel(self, headers: dict[str, str], source: tuple[str, int]) -> None:
        with self._lock:
            invite = self._call_of_transaction(headers)
            if invite is None:
                self._send_stateless(source, headers, "481 Call/Transaction Does Not Exist")
                return
            self._send_stateless(source, headers, "200 OK", invite)
            if invite.answered or self._invite is not invite:
                return                                  # ATA or a hangup came first
            self._refuse(invite, "487 Request Terminated")
        self.on_hangup()

    def _handle_bye(self, headers: dict[str, str], source: tuple[str, int]) -> None:
        with self._lock:
            invite = next((i for i in self._calls() if self._in_dialog(i, headers)), None)
            number = parse_cseq(headers.get("cseq", ""))[0]
            transaction = (*top_via(headers), number)
            if invite is None:
                self._send_stateless(source, headers, "481 Call/Transaction Does Not Exist")
                return
            if invite.ended_by != transaction:          # else our 200 was lost: the same answer again
                if not number or int(number) <= invite.remote_cseq:
                    self._send_stateless(source, headers, "500 Server Internal Error", invite)      # 12.2.2
                    return
                invite.remote_cseq, invite.ended_by = int(number), transaction
            self._send_stateless(source, headers, "200 OK", invite)
            # The caller hung up: nothing is owed in this dialog any more.
            self._unacked = [i for i in self._unacked if i is not invite]
            self._byes = [b for b in self._byes if b.invite is not invite]
            on_the_line = self._invite is invite
            if on_the_line and not invite.answered:
                self._refuse(invite, "487 Request Terminated")          # 15.1.2: its INVITE is still open
            self._end(invite)
        if on_the_line:
            self.on_hangup()

    def _send_stateless(self, source: tuple[str, int], headers: dict[str, str], status: str,
                        invite: SipInvite | None = None, extra: tuple[str, ...] = ()) -> None:
        """Answer a request that is not an INVITE. ``invite``: the call it belongs to, whose tag the answer carries."""
        if self._socket is None:
            return
        to_value = headers.get("to", "")
        if not header_tag(to_value):
            to_value += f";tag={uuid.uuid4().hex[:12] if invite is None else header_tag(self._tagged_to(invite))}"
        lines = [
            f"SIP/2.0 {status}",
            f"Via: {headers.get('via', '')}",
            f"From: {headers.get('from', '')}",
            f"To: {to_value}",
            f"Call-ID: {headers.get('call-id', '')}",
            f"CSeq: {headers.get('cseq', '')}",
            *extra,
            "Content-Length: 0",
            "",
            "",
        ]
        try:
            self._socket.sendto("\r\n".join(lines).encode(), source)
        except OSError as exc:
            logger.warning("SIP %s not sent: %s", status, exc)

    def close(self) -> None:
        """Stop. A call we answered may still owe us its ACK, and only then may the BYE go (RFC 3261 15).

        So wait for it, but not the 32 s after which the BYE may go without one: the program is ending. The bound is
        long enough to repeat a lost 200 OK twice. A caller whose ACK has not come by then gets no BYE, and has to
        notice for itself that the call is gone."""
        with self._lock:
            self._closing = True
            for invite in self._unacked:
                invite.hung_up = True
        deadline = time.monotonic() + 4 * self.resend_s
        while (self._unacked and self._thread is not None and self._thread.is_alive()
                and time.monotonic() < deadline):
            time.sleep(0.01)
        self._stop.set()
        with self._lock:
            unacked, self._unacked = self._unacked, []
            for invite in unacked:
                logger.warning("SIP: stopped before %s:%d confirmed our answer. The call ends without a BYE, and the "
                               "caller may take a while to notice", *invite.source)
                _sip_trace("closed_without_ack", source=f"{invite.source[0]}:{invite.source[1]}")
        if self._socket is not None:
            self._socket.close()
        if self._thread is not None:
            self._thread.join(timeout=2)
