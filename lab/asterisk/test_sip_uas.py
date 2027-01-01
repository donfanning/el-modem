#!/usr/bin/env python3
"""Exercise incoming SIP call signaling through the modem DCE."""

import contextlib
import socket
import threading
import time
import unittest
from unittest.mock import Mock
import uuid

from modem_dce import AtDce
from sip_uac import SipOriginateCall
from sip_uas import (SipIncomingCallServer, SipInvite, contact_uri, header_tag, parse_caller, parse_cseq,
                     parse_message, parse_remote_audio)


class SipIncomingCallTests(unittest.TestCase):
    def test_caller_identity_and_sip_privacy(self) -> None:
        caller = parse_caller('"Desk Phone" <sip:+12025550100@example.net>;tag=abc')
        self.assertEqual(caller, {"number": "+12025550100", "name": "Desk Phone",
                                  "presentation": "allowed", "technology": "SIP"})
        for privacy in ("id", "user;id", "user,id"):
            with self.subTest(privacy=privacy):
                restricted = parse_caller('"Private" <sip:5551212@example.net>', privacy=privacy)
                self.assertEqual(restricted["presentation"], "restricted")
                self.assertEqual((restricted["number"], restricted["name"]), ("", ""))

    def setUp(self) -> None:
        self.client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.client.bind(("127.0.0.1", 0))
        self.client.settimeout(3)
        self.client_ip, self.client_port = self.client.getsockname()
        self.call_id = f"{uuid.uuid4()}@test"
        self.from_tag = uuid.uuid4().hex[:12]
        self.cseq = 1
        self.dce = AtDce()
        self.dce.feed(b"ATE0\r")
        self.server = SipIncomingCallServer(
            "127.0.0.1",
            0,
            "127.0.0.1",
            16000,
            lambda: self.dce.begin_incoming_call(self.server.last_caller),
            self.dce.notify_incoming_ring,
            lambda: self.dce.notify_call_progress("NO CARRIER"),
            ring_interval=0.2,
        )
        self.server.start()
        self.server.port = self.server._socket.getsockname()[1]
        self.dce.attach_call_control(
            lambda: None if self.server.answer(self.dce.complete_answer) else False, self.server.hangup)
        self.target = ("127.0.0.1", self.server.port)

    def tearDown(self) -> None:
        self.server.close()
        self.client.close()

    def _invite(self, codec: str = "pcmu") -> bytes:
        branch = "z9hG4bK" + uuid.uuid4().hex
        payload_type, codec_name = (0, "PCMU") if codec == "pcmu" else (8, "PCMA")
        sdp = (
            "v=0\r\n"
            f"o=test 1 1 IN IP4 {self.client_ip}\r\n"
            "s=test\r\n"
            f"c=IN IP4 {self.client_ip}\r\n"
            "t=0 0\r\n"
            f"m=audio {self.client_port} RTP/AVP {payload_type}\r\n"
            f"a=rtpmap:{payload_type} {codec_name}/8000\r\n"
        )
        return (
            f"INVITE sip:modem@127.0.0.1:{self.server.port} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.client_ip}:{self.client_port};branch={branch};rport\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={self.from_tag}\r\n"
            f"To: <sip:modem@127.0.0.1:{self.server.port}>\r\n"
            f"Call-ID: {self.call_id}\r\n"
            f"CSeq: {self.cseq} INVITE\r\n"
            f"Contact: <sip:caller@{self.client_ip}:{self.client_port}>\r\n"
            "Content-Type: application/sdp\r\n"
            f"Content-Length: {len(sdp.encode())}\r\n\r\n{sdp}"
        ).encode()

    def test_busied_out_modem_answers_busy_and_never_rings(self) -> None:
        self.dce.feed(b"ATH1\r")
        self.assertTrue(self.dce.busy_out)
        self.server.busy = lambda: self.dce.busy_out
        self.client.sendto(self._invite(), self.target)
        _, start = self._recv()
        self.assertTrue(start.startswith("SIP/2.0 486"), start)
        self.assertFalse(self.dce.incoming_ringing)
        self.dce.feed(b"ATH0\r")
        self.assertFalse(self.dce.busy_out)

    def test_pcma_offer_is_answered_with_pcma_payload_type(self) -> None:
        self.client.sendto(self._invite("pcma"), self.target)
        while True:
            _, start = self._recv()
            if start.startswith("SIP/2.0 180"):
                break
        confirmed = threading.Event()
        self.assertTrue(self.server.answer(confirmed.set))
        response = b""
        response_headers = {}
        while not response.startswith(b"SIP/2.0 200"):
            response, _ = self.client.recvfrom(65535)
            _, response_headers, _ = parse_message(response)
        text = response.decode()
        self.assertIn("m=audio 16000 RTP/AVP 8", text)
        self.assertIn("a=rtpmap:8 PCMA/8000", text)
        self.assertEqual(self.server.negotiated_codec, "pcma")
        ack = (
            f"ACK sip:modem@127.0.0.1:{self.server.port} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.client_ip}:{self.client_port};branch=z9hG4bKack\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={self.from_tag}\r\n"
            f"To: {response_headers['to']}\r\n"
            f"Call-ID: {self.call_id}\r\nCSeq: {self.cseq} ACK\r\n"
            "Content-Length: 0\r\n\r\n"
        )
        self.client.sendto(ack.encode(), self.target)
        self.assertTrue(confirmed.wait(2))

    def test_pcma_offer_is_rejected_when_only_pcmu_is_enabled(self) -> None:
        self.server.supported_audio_codecs = ("pcmu",)
        self.client.sendto(self._invite("pcma"), self.target)
        while True:
            _, start = self._recv()
            if start.startswith("SIP/2.0 180"):
                break
        self.assertFalse(self.server.answer(self.fail))
        _, status = self._recv()
        self.assertEqual(status, "SIP/2.0 488 Not Acceptable Here")

    def test_parse_remote_audio_identifies_static_g711_payloads(self) -> None:
        sdp = (
            "v=0\r\nc=IN IP4 192.0.2.2\r\nt=0 0\r\n"
            "m=audio 9000 RTP/AVP 8 0\r\n")
        self.assertEqual(parse_remote_audio(sdp), (("192.0.2.2", 9000), ("pcma", "pcmu")))

    def test_parse_remote_audio_does_not_mislabel_dynamic_payload(self) -> None:
        sdp = (
            "v=0\r\nc=IN IP4 192.0.2.2\r\nt=0 0\r\n"
            "m=audio 9000 RTP/AVP 96\r\na=rtpmap:96 opus/48000/2\r\n")
        self.assertEqual(parse_remote_audio(sdp), (("192.0.2.2", 9000), ()))
        dynamic_pcma = (
            "v=0\r\nc=IN IP4 192.0.2.2\r\nt=0 0\r\n"
            "m=audio 9000 RTP/AVP 96\r\na=rtpmap:96 PCMA/8000\r\n")
        self.assertEqual(parse_remote_audio(dynamic_pcma), (("192.0.2.2", 9000), ()))

    def test_parse_remote_audio_rejects_static_payload_relabel(self) -> None:
        sdp = (
            "v=0\r\nc=IN IP4 192.0.2.2\r\nt=0 0\r\n"
            "m=audio 9000 RTP/AVP 8\r\na=rtpmap:8 PCMU/8000\r\n")
        self.assertEqual(parse_remote_audio(sdp), (("192.0.2.2", 9000), ()))

    def test_parse_remote_audio_rejects_inactive_or_secure_media(self) -> None:
        inactive = (
            "v=0\r\nc=IN IP4 192.0.2.2\r\nt=0 0\r\n"
            "m=audio 0 RTP/AVP 8\r\n")
        secure = (
            "v=0\r\nc=IN IP4 192.0.2.2\r\nt=0 0\r\n"
            "m=audio 9000 RTP/SAVP 8\r\n")
        self.assertEqual(parse_remote_audio(inactive), (None, ()))
        self.assertEqual(parse_remote_audio(secure), (None, ()))

    def test_answer_sdp_uses_selected_packetization(self) -> None:
        self.assertIn("a=ptime:20\r\n", self.server._answer_sdp())
        self.server.packetization_ms = 10
        self.assertIn("a=ptime:10\r\n", self.server._answer_sdp())

    def test_clip_uses_sip_from_identity_on_first_ring(self) -> None:
        self.dce.feed(b"AT+CLIP=1\r")
        self.client.sendto(self._invite(), self.target)
        while True:
            _, start = self._recv()
            if start.startswith("SIP/2.0 180"):
                break
        notifications = self.dce.take_notifications()
        self.assertIn(b"RING", notifications)
        self.assertIn(b'+CLIP: "caller",129,,,"",0', notifications)

    def _until(self, condition, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        return bool(condition())

    def _ring_and_answer(self, **headers: str) -> dict[str, str]:
        """Ring the modem and send it ATA; returns the 200 OK's headers. ``headers`` are added to the INVITE."""
        extra = "".join(f"{name.replace('_', '-')}: {value}\r\n" for name, value in headers.items())
        self.client.sendto(self._invite().replace(b"Call-ID:", extra.encode() + b"Call-ID:", 1), self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        self.dce.take_notifications()
        self.assertEqual(self.dce.feed(b"ATA\r"), b"")
        while True:
            answer, start = self._recv()
            if start.startswith("SIP/2.0 200"):
                return answer

    def _ack(self, to_header: str) -> None:
        self.client.sendto((
            f"ACK sip:modem@127.0.0.1:{self.server.port} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.client_ip}:{self.client_port};branch=z9hG4bKack\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={self.from_tag}\r\n"
            f"To: {to_header}\r\nCall-ID: {self.call_id}\r\nCSeq: {self.cseq} ACK\r\n"
            "Content-Length: 0\r\n\r\n").encode(), self.target)

    def _next_bye(self) -> tuple[str, dict[str, str]]:
        while True:
            headers, start = self._recv()
            if start.startswith("BYE "):
                return start, headers

    def _answer_bye(self, headers: dict[str, str]) -> None:
        self.client.sendto(("SIP/2.0 200 OK\r\n" + "".join(
            f"{name}: {headers[name.lower()]}\r\n" for name in ("Via", "From", "To", "Call-ID", "CSeq"))
            + "Content-Length: 0\r\n\r\n").encode(), self.target)

    def _recv(self) -> tuple[dict[str, str], str]:
        data, _ = self.client.recvfrom(65535)
        start_line, headers, body = parse_message(data)
        return headers, start_line

    def test_incoming_invite_rings_until_serial_ata_then_hangup(self) -> None:
        self.client.sendto(self._invite(), self.target)
        statuses = []
        while not any("180 Ringing" in status for status in statuses):
            headers, start = self._recv()
            if start.startswith("SIP/2.0"):
                statuses.append(start)
        self.assertTrue(any("100 Trying" in status for status in statuses))
        self.assertTrue(self.dce.incoming_ringing)
        self.assertEqual(self.dce.take_notifications(), b"\r\nRING\r\n")

        self.assertEqual(self.dce.feed(b"ATA\r"), b"")
        response = b""
        response_headers: dict[str, str] = {}
        while not response.startswith(b"SIP/2.0 200"):
            response, _ = self.client.recvfrom(65535)
            _, response_headers, _ = parse_message(response)
        self.assertIn("m=audio 16000 RTP/AVP 0", response.decode())
        to_header = response_headers["to"]
        ack = (
            f"ACK sip:modem@127.0.0.1:{self.server.port} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.client_ip}:{self.client_port};branch=z9hG4bKack\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={self.from_tag}\r\n"
            f"To: {to_header}\r\n"
            f"Call-ID: {self.call_id}\r\n"
            f"CSeq: {self.cseq} ACK\r\n"
            "Content-Length: 0\r\n\r\n"
        )
        self.assertFalse(self.dce.online, "up before the caller's ACK")
        self.client.sendto(ack.encode(), self.target)
        self.assertTrue(self._until(lambda: self.dce.online))
        self.assertEqual(self.dce.take_notifications(), b"\r\nCONNECT 300\r\n")

        bye = (
            f"BYE sip:modem@127.0.0.1:{self.server.port} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP {self.client_ip}:{self.client_port};branch=z9hG4bKbye\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={self.from_tag}\r\n"
            f"To: {to_header}\r\n"
            f"Call-ID: {self.call_id}\r\n"
            "CSeq: 2 BYE\r\n"
            "Content-Length: 0\r\n\r\n"
        )
        self.client.sendto(bye.encode(), self.target)
        _, bye_status = self._recv()
        self.assertEqual(bye_status, "SIP/2.0 200 OK")
        reported = bytearray()                                  # the terminal hears of it after the BYE is answered
        self.assertTrue(self._until(lambda: reported.extend(self.dce.take_notifications()) or reported))
        self.assertEqual(bytes(reported), b"\r\nNO CARRIER\r\n")
        self.assertTrue(self._until(lambda: not self.dce.online))


    def test_unacknowledged_answer_is_retransmitted_then_ended(self) -> None:
        # A caller that gives up after our 200 OK never sends ACK. Retransmit
        # the 200 OK, then end the call with BYE and report NO CARRIER; the
        # modem must not go on ringing and answering a call that is gone.
        self.server.transaction_timeout_s = 1.6
        self._ring_and_answer()
        oks = 1
        while True:
            _, start = self._recv()
            if start.startswith("BYE "):
                break
            oks += start.startswith("SIP/2.0 200")
        self.assertGreaterEqual(oks, 2, "200 OK was not retransmitted")
        self.assertTrue(self._until(lambda: not self.dce.incoming_ringing))
        self.assertFalse(self.dce.online)
        self.assertFalse(self.dce._answering)
        self.assertEqual(self.dce.take_notifications(), b"\r\nNO CARRIER\r\n")

    def test_the_terminal_is_not_held_while_the_ack_is_awaited(self) -> None:
        # ATA used to wait here for up to 8 s, and nothing typed was answered.
        started = time.monotonic()
        answer = self._ring_and_answer()
        self.assertIn(b"OK", self.dce.feed(b"AT\r"))
        self.assertIn(b"ERROR", self.dce.feed(b"ATD5551212\r"), "the line is taken")
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertFalse(self.dce.online)
        self._ack(answer["to"])
        self.assertTrue(self._until(lambda: self.dce.online))
        self.assertEqual(self.dce.take_notifications(), b"\r\nCONNECT 300\r\n")

    def test_a_hangup_before_the_ack_sends_the_bye_after_it(self) -> None:
        # RFC 3261 15: no BYE from the answering side before the ACK or its timeout.
        answer = self._ring_and_answer()
        self.dce.feed(b"ATH\r")
        self.assertIsNone(self.server._invite, "the line is free at once")
        self.assertFalse(self.dce._answering)
        self.client.settimeout(0.3)
        with self.assertRaises(socket.timeout):
            self._next_bye()
        self.client.settimeout(3)
        self._ack(answer["to"])
        _, headers = self._next_bye()
        self._answer_bye(headers)
        self.assertTrue(self._until(lambda: not self.server._byes))
        self.assertFalse(self.dce.online, "a late ACK must not bring the call back")

    def test_a_lost_bye_is_sent_again_until_it_is_answered(self) -> None:
        self.server.resend_s = 0.1
        answer = self._ring_and_answer()
        self._ack(answer["to"])
        self.assertTrue(self._until(lambda: self.dce.online))
        self.server.hangup()
        first, second = self._next_bye(), self._next_bye()
        self.assertEqual(first, second, "a retransmission is the same request")
        self._answer_bye(second[1])
        self.assertTrue(self._until(lambda: not self.server._byes))

    def test_the_bye_goes_to_the_callers_contact_through_its_proxies(self) -> None:
        # It used to name the INVITE's Request-URI, which is this modem.
        loose = ("<sip:edge.example;lr>, <sip:core.example:5080;lr=on>", "sip:caller@10.0.0.7:5999",
                 "<sip:edge.example;lr>,<sip:core.example:5080;lr=on>")
        strict = ("<sip:old.example>, <sip:core.example;lr>", "sip:old.example",
                  "<sip:core.example;lr>,<sip:caller@10.0.0.7:5999>")
        for record_route, uri, route in (loose, strict, ("", "sip:caller@10.0.0.7:5999", None)):
            with self.subTest(record_route=record_route):
                self.call_id = f"{uuid.uuid4()}@test"
                extra = {"Record_Route": record_route} if record_route else {}
                answer = self._ring_and_answer(Contact='"Desk" <sip:caller@10.0.0.7:5999>;expires=60', **extra)
                self.assertEqual(answer.get("record-route", ""), record_route, "the caller needs the route too")
                self._ack(answer["to"])
                self.assertTrue(self._until(lambda: self.dce.online))
                self.dce.feed(b"ATH\r")
                start, headers = self._next_bye()
                self.assertEqual(start, f"BYE {uri} SIP/2.0")
                self.assertEqual(headers.get("route"), route)
                self.assertEqual((headers["from"], headers["to"]),
                                 (answer["to"], f"<sip:caller@127.0.0.1>;tag={self.from_tag}"))
                self._answer_bye(headers)
                self.assertTrue(self._until(lambda: not self.server._byes))
                self.dce.take_notifications()

    def test_malformed_messages_do_not_stop_the_listener(self) -> None:
        # A bare "INVITE" line used to end the SIP thread: the modem took no more calls until it was restarted.
        for bad in (b"INVITE\r\n\r\n", b"INVITE sip:modem\r\n\r\n", b"\r\n\r\n", b"", b"SIP/2.0\r\nCSeq: 2 BYE\r\n\r\n",
                    b"ACK sip:x SIP/2.0\r\nCSeq: \xc2\xb2 ACK\r\nTo: >x<y\r\n\r\n", b"\xff\xfe\x00"):
            self.client.sendto(bad, self.target)
        answer = self._ring_and_answer()
        self.client.sendto(f"ACK sip:x SIP/2.0\r\nCall-ID: {self.call_id}\r\nCSeq: {'9' * 5000} ACK\r\n"
                           "From: >x<y\r\nTo: >x<y\r\n\r\n".encode(), self.target)
        self._ack(answer["to"])
        self.assertTrue(self._until(lambda: self.dce.online))

    def _request(self, method: str, to: str, cseq: str, *, branch: str = "z9hG4bKreq", from_tag: str | None = None,
                 invite: bytes | None = None) -> str:
        """Send a request in this call and return the status it gets. ``invite``: take Via and CSeq number from it."""
        via = f"SIP/2.0/UDP {self.client_ip}:{self.client_port};branch={branch};rport"
        if invite is not None:
            via = parse_message(invite)[1]["via"]
        self.client.sendto((
            f"{method} sip:modem@127.0.0.1:{self.server.port} SIP/2.0\r\nVia: {via}\r\n"
            f"From: <sip:caller@127.0.0.1>;tag={from_tag or self.from_tag}\r\nTo: {to}\r\n"
            f"Call-ID: {self.call_id}\r\nCSeq: {cseq} {method}\r\nContent-Length: 0\r\n\r\n").encode(), self.target)
        while True:
            headers, start = self._recv()
            if start.startswith("SIP/2.0") and headers["cseq"] == f"{cseq} {method}" and headers["via"] == via:
                return start.split()[1]

    def _connected(self) -> str:
        answer = self._ring_and_answer()
        self._ack(answer["to"])
        self.assertTrue(self._until(lambda: self.dce.online))
        self.dce.take_notifications()
        return answer["to"]

    def test_only_a_bye_of_this_dialog_ends_the_call(self) -> None:
        # RFC 3261 12.2.2, 15.1.2. The Call-ID alone used to be enough.
        to = self._connected()
        bare = to.split(";tag=")[0]
        self.assertEqual(self._request("BYE", bare + ";tag=other", "2"), "481")
        self.assertEqual(self._request("BYE", bare, "2"), "481")
        self.assertEqual(self._request("BYE", to, "2", from_tag="other"), "481")
        self.assertEqual(self._request("BYE", to, "1"), "500", "the CSeq must go up")
        self.assertTrue(self.dce.online)
        self.assertEqual(self.dce.take_notifications(), b"")
        self.assertEqual(self._request("BYE", to, "2", branch="z9hG4bKb2"), "200")
        self.assertTrue(self._until(lambda: not self.dce.online))
        self.assertEqual(self.dce.take_notifications(), b"\r\nNO CARRIER\r\n")
        # Our 200 was lost and the BYE comes again: the same answer, and nothing for the terminal.
        self.assertEqual(self._request("BYE", to, "2", branch="z9hG4bKb2"), "200")
        self.assertEqual(self.dce.take_notifications(), b"")

    def test_an_old_calls_bye_leaves_the_next_call_alone(self) -> None:
        old = self._connected()
        self.assertEqual(self._request("BYE", old, "2"), "200")
        self.assertTrue(self._until(lambda: not self.dce.online))
        self.dce.take_notifications()
        self._connected()                                       # the same Call-ID and caller, a dialog of its own
        self.assertEqual(self._request("BYE", old, "3", branch="z9hG4bKb3"), "200", "the old call is over")
        self.assertTrue(self.dce.online)
        self.assertEqual(self.dce.take_notifications(), b"")

    def test_only_a_cancel_of_this_invite_stops_the_ringing(self) -> None:
        # RFC 3261 9.2: the same transaction, which is the branch and the CSeq number.
        invite = self._invite()
        self.client.sendto(invite, self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        self.dce.take_notifications()
        to = parse_message(invite)[1]["to"]
        self.assertEqual(self._request("CANCEL", to, "1", branch="z9hG4bKother"), "481")
        self.assertEqual(self._request("CANCEL", to, "2", invite=invite), "481")
        self.assertIsNotNone(self.server._invite)
        self.assertNotIn(b"NO CARRIER", self.dce.take_notifications())
        self.assertEqual(self._request("CANCEL", to, "1", invite=invite), "200")
        while not self._recv()[1].startswith("SIP/2.0 487"):
            pass
        self.assertTrue(self._until(lambda: not self.dce.incoming_ringing))
        self.assertIn(b"NO CARRIER", self.dce.take_notifications())
        # The INVITE comes once more (its 487 was lost). It must not ring again.
        self.client.sendto(invite, self.target)
        while not self._recv()[1].startswith("SIP/2.0 487"):
            pass
        self.assertIsNone(self.server._invite)

    def test_a_repeated_invite_of_a_call_we_ended_is_not_a_new_call(self) -> None:
        # Its ACK is still due when the next call rings; it used to get 486 from a dialog that did not exist.
        invite = self._invite()
        self.client.sendto(invite, self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        self.dce.feed(b"ATA\r")
        while True:
            first, start = self._recv()
            if start.startswith("SIP/2.0 200"):
                break
        self.dce.feed(b"ATH\r")
        old_id, self.call_id = self.call_id, f"{uuid.uuid4()}@test"
        self.client.sendto(self._invite(), self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        ringing = self.server._invite
        self.server._unacked[0].resend_at += 60                 # so that what comes now answers the INVITE
        self.client.sendto(invite, self.target)
        while True:
            headers, start = self._recv()
            if headers["call-id"] == old_id and not start.startswith("SIP/2.0 180"):
                break
        self.assertTrue(start.startswith("SIP/2.0 200"), start)
        self.assertEqual(headers["to"], first["to"])
        self.assertIs(self.server._invite, ringing)

    def test_a_reinvite_is_refused_in_its_own_name_and_the_call_goes_on(self) -> None:
        to = self._connected()
        again = self._invite().replace(b"CSeq: 1 INVITE", b"CSeq: 5 INVITE")
        again = again.replace(b"To: <sip:modem@127.0.0.1:%d>" % self.server.port, b"To: " + to.encode())
        again = again.replace(b"m=audio ", b"a=inactive\r\nm=audio ")   # a hold
        self.client.sendto(again, self.target)
        headers, start = self._recv()
        self.assertEqual((start.split()[1], headers["cseq"], headers["via"]),
                         ("488", "5 INVITE", parse_message(again)[1]["via"]))
        self.assertTrue(self.dce.online)
        self.assertEqual(self._request("BYE", to, "5"), "500", "the re-INVITE moved the CSeq on")
        self.assertEqual(self._request("BYE", to, "6", branch="z9hG4bKb6"), "200")

    def test_a_session_timers_reinvite_is_accepted_and_the_call_goes_on(self) -> None:
        # RFC 4028: the same INVITE again asks whether the call still stands. Refusing it ends the call at some switches.
        self.server.resend_s = 0.1
        to = self._connected()
        again = self._invite().replace(b"CSeq: 1 INVITE", b"CSeq: 5 INVITE")
        again = again.replace(b"To: <sip:modem@127.0.0.1:%d>" % self.server.port, b"To: " + to.encode())
        self.client.sendto(again, self.target)
        for _ in range(3):                                      # resent until its ACK
            headers, start = self._recv()
            self.assertEqual((start.split()[1], headers["cseq"]), ("200", "5 INVITE"))
        self.assertEqual(headers["to"], to)
        self.client.sendto(again.replace(b"INVITE sip", b"ACK sip").replace(b"5 INVITE", b"5 ACK"), self.target)
        self.assertTrue(self._until(lambda: not self.server._unacked))
        self.assertTrue(self.dce.online)
        self.client.settimeout(0.05)
        while True:
            try:
                self._recv()
            except socket.timeout:
                break
        self.client.settimeout(3)
        self.assertEqual(self._request("BYE", to, "6", branch="z9hG4bKb6"), "200")

    def test_a_session_timers_reinvite_without_an_ack_does_not_end_the_call(self) -> None:
        to = self._connected()
        self.server.resend_s, self.server.transaction_timeout_s = 0.05, 0.3
        again = self._invite().replace(b"CSeq: 1 INVITE", b"CSeq: 5 INVITE")
        again = again.replace(b"To: <sip:modem@127.0.0.1:%d>" % self.server.port, b"To: " + to.encode())
        self.client.sendto(again, self.target)
        self.assertTrue(self._until(lambda: self.server._unacked))
        self.assertTrue(self._until(lambda: not self.server._unacked))
        self.assertTrue(self.dce.online)
        self.assertEqual(self.server._byes, [])

    def test_a_refresh_can_bring_another_contact(self) -> None:
        to = self._connected()
        again = self._invite().replace(b"CSeq: 1 INVITE", b"CSeq: 5 INVITE")
        again = again.replace(b"To: <sip:modem@127.0.0.1:%d>" % self.server.port, b"To: " + to.encode())
        head, _, sdp = again.partition(b"\r\n\r\n")
        head = b"\r\n".join(line for line in head.split(b"\r\n") if not line.lower().startswith((b"contact", b"content-")))
        # one without SDP is refused: where it would send the audio is not known until its ACK
        bare = head.replace(b"5 INVITE", b"6 INVITE").replace(b"branch=", b"branch=x")
        for request, code in ((head + b"\r\nContact: <sip:moved@127.0.0.2:5099>\r\n\r\n" + sdp, "200"),
                              (bare + b"\r\n\r\n", "488")):
            self.client.sendto(request, self.target)
            self.assertEqual(self._recv()[1].split()[1], code)
            if code == "200":
                self.client.sendto(head.replace(b"INVITE sip", b"ACK sip").replace(b"5 INVITE", b"5 ACK") + b"\r\n\r\n",
                                   self.target)
        self.assertTrue(self.dce.online)
        self.server.hangup()
        self.assertTrue(self._next_bye()[0].startswith("BYE sip:moved@127.0.0.2:5099 "))

    def test_options_is_answered_with_and_without_a_call(self) -> None:
        self.assertEqual(self._request("OPTIONS", "<sip:modem@127.0.0.1>", "1"), "200")
        to = self._connected()
        for _ in range(2):
            self.assertEqual(self._request("OPTIONS", to, "7"), "200")
        self.assertEqual(self._request("OPTIONS", "<sip:modem@127.0.0.1>;tag=other", "8"), "481")
        self.assertTrue(self.dce.online)

    def test_nothing_provisional_follows_the_answer(self) -> None:
        # ATA or S0 can answer while the SIP thread is still ringing the terminal. 100 and 180 then came after the 200.
        self.server.on_ring = lambda: self.server.answer(lambda: None)
        self.client.sendto(self._invite(), self.target)
        self.assertEqual([self._recv()[1].split()[1] for _ in range(2)], ["100", "200"])
        self.client.settimeout(0.3)
        with self.assertRaises(socket.timeout):
            self._recv()

    def test_another_transactions_response_does_not_settle_our_bye(self) -> None:
        self.server.resend_s = 0.1
        self._connected()
        self.server.hangup()
        _, headers = self._next_bye()
        self._answer_bye(dict(headers, via=headers["via"].replace("branch=z9hG4bK", "branch=z9hG4bKx")))
        self.assertFalse(self._until(lambda: not self.server._byes, 0.3))
        self._answer_bye(headers)
        self.assertTrue(self._until(lambda: not self.server._byes))

    def test_closing_waits_for_the_ack_before_the_bye(self) -> None:
        answer = self._ring_and_answer()
        closing = threading.Thread(target=self.server.close)
        closing.start()
        self.client.settimeout(0.3)
        with self.assertRaises(socket.timeout):
            self._next_bye()
        self.client.settimeout(3)
        self._ack(answer["to"])
        self.assertEqual(self._byes_until_quiet(), 1)
        closing.join(1)
        self.assertFalse(closing.is_alive(), "nothing left to wait for")
        self.assertFalse(self.dce.online)

    def _byes_until_quiet(self, seconds: float = 0.3) -> int:
        self.client.settimeout(seconds)
        byes = 0
        with contextlib.suppress(socket.timeout):
            while True:
                byes += self._recv()[1].startswith("BYE ")
        return byes

    def test_closing_without_an_ack_is_bounded_and_sends_no_bye(self) -> None:
        # RFC 3261 15 allows the BYE after the ACK or the full 32 s, and the program does not stay for those.
        self.server.resend_s = 0.1
        self._ring_and_answer()
        started = time.monotonic()
        with self.assertLogs("sip_uas", "WARNING") as logged:
            self.server.close()
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertIn("without a BYE", "".join(logged.output))
        self.assertEqual(self._byes_until_quiet(), 0)

    def test_closing_when_the_ack_time_runs_out_sends_the_bye(self) -> None:
        self.server.transaction_timeout_s = 0.6
        self._ring_and_answer()
        self.server.close()
        self.assertEqual(self._byes_until_quiet(), 1)

    def test_a_hangup_without_an_ack_sends_the_bye_at_the_timeout(self) -> None:
        self.server.transaction_timeout_s = 0.8
        started = time.monotonic()
        self._ring_and_answer()
        self.dce.feed(b"ATH\r")
        self._next_bye()
        self.assertGreaterEqual(time.monotonic() - started, 0.8)

    def test_failed_sends_still_end_the_call_once(self) -> None:
        self.server.transaction_timeout_s = 0.6
        self.server.resend_s = 0.2
        hangups = []
        original = self.server.on_hangup
        self.server.on_hangup = lambda: (hangups.append(True), original())
        self.client.sendto(self._invite(), self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        self.dce.take_notifications()
        real = self.server._socket
        self.server._socket = Mock(wraps=real, sendto=Mock(side_effect=OSError("network is unreachable")))
        try:
            self.assertEqual(self.dce.feed(b"ATA\r"), b"")
            self.assertTrue(self._until(lambda: hangups and not self.server._byes))
        finally:
            self.server._socket = real
        self.assertEqual(len(hangups), 1)
        self.assertIsNone(self.server._invite)
        self.assertFalse(self.dce.incoming_ringing)
        self.assertEqual(self.dce.take_notifications(), b"\r\nNO CARRIER\r\n")


class PairedLossTests(unittest.TestCase):
    """El-Modem calling El-Modem over SIP through a relay that loses one datagram."""

    @staticmethod
    def _free_udp_port() -> int:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        return port

    def _call_through_relay(self, drop, prepare=None) -> dict:
        counts = {"200": 0, "ACK": 0, "dropped": 0}
        relay = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        relay.bind(("127.0.0.1", 0))
        relay.settimeout(0.05)
        caller_port = self._free_udp_port()
        ringing = threading.Event()
        server = SipIncomingCallServer("127.0.0.1", 0, "127.0.0.1", 16100,
                                       ringing.set, lambda: None, lambda: None, ring_interval=0.2)
        server.resend_s = 0.1
        server.transaction_timeout_s = 2.0
        server.start()
        server_addr = ("127.0.0.1", server._socket.getsockname()[1])
        stop = threading.Event()

        def run_relay() -> None:
            while not stop.is_set():
                try:
                    data, source = relay.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    return
                first = data.split(b"\r\n", 1)[0]
                if first.startswith(b"SIP/2.0 200") and b"INVITE" in data.split(b"CSeq:", 1)[-1][:20]:
                    counts["200"] += 1
                if first.startswith(b"ACK "):
                    counts["ACK"] += 1
                if drop(first, counts):
                    counts["dropped"] += 1
                    continue
                relay.sendto(data, server_addr if source[1] == caller_port else ("127.0.0.1", caller_port))

        connected: list = []
        hung_up: list = []
        failed: list = []
        call = SipOriginateCall("127.0.0.1", caller_port, "127.0.0.1", relay.getsockname()[1],
                                "127.0.0.1", 16200, connected.append, failed.append,
                                lambda: hung_up.append(True))
        if prepare is not None:
            prepare(call)
        threads = [threading.Thread(target=run_relay, daemon=True),
                   threading.Thread(target=call.dial, args=("202",), daemon=True)]
        try:
            for thread in threads:
                thread.start()
            self.assertTrue(ringing.wait(3), "the answerer never saw the INVITE")
            confirmed = threading.Event()
            counts["answered"] = server.answer(confirmed.set) and confirmed.wait(3)
            time.sleep(0.5)                         # let any late retransmission land
            counts["connected"] = len(connected)
            counts["hung_up"] = len(hung_up)
            counts["failed"] = list(failed)
        finally:
            call.hangup()
            stop.set()
            threads[1].join(timeout=3)
            server.close()
            relay.close()
        return counts

    def test_lost_200_ok_is_retransmitted(self) -> None:
        counts = self._call_through_relay(
            lambda first, c: first.startswith(b"SIP/2.0 200") and c["200"] == 1)
        self.assertEqual(counts["dropped"], 1)
        self.assertTrue(counts["answered"])
        self.assertEqual((counts["connected"], counts["hung_up"], counts["failed"]), (1, 0, []))
        self.assertGreaterEqual(counts["200"], 2)

    def test_lost_ack_is_resent_for_the_repeated_200_ok(self) -> None:
        counts = self._call_through_relay(lambda first, c: first.startswith(b"ACK ") and c["ACK"] == 1)
        self.assertEqual(counts["dropped"], 1)
        self.assertTrue(counts["answered"], "the answerer gave up although the caller re-ACKed")
        self.assertEqual((counts["connected"], counts["hung_up"], counts["failed"]), (1, 0, []))
        self.assertGreaterEqual(counts["ACK"], 2)


    def test_failed_re_ack_keeps_listening_and_the_next_one_recovers(self) -> None:
        def prepare(call) -> None:
            original = call._send_ack
            sends = []
            def flaky(sock, dialog, with_route):
                sends.append(True)
                if len(sends) == 2:                      # the first re-ACK fails to send
                    raise OSError("network is unreachable")
                original(sock, dialog, with_route)
            call._send_ack = flaky
        counts = self._call_through_relay(
            lambda first, c: first.startswith(b"ACK ") and c["ACK"] == 1, prepare)
        self.assertTrue(counts["answered"])
        self.assertEqual((counts["connected"], counts["hung_up"], counts["failed"]), (1, 0, []))


class DialogMatchingTests(unittest.TestCase):
    def test_tag_and_cseq_parsing_follow_the_grammar(self) -> None:
        self.assertEqual(header_tag("<sip:a@b>;TAG=AbC1"), "AbC1")
        self.assertEqual(header_tag("<sip:a@b> ; tag = xY9 ;foo=1"), "xY9")
        self.assertEqual(header_tag("<sip:a@b;tag=inside>"), "", "a URI parameter is not the header's tag")
        self.assertEqual(header_tag("<sip:a@b>"), "")
        self.assertEqual(header_tag("sip:a@b;tag=bare"), "bare")
        self.assertEqual(parse_cseq("1\tACK"), ("1", "ACK"))
        self.assertEqual(parse_cseq("  01   invite "), ("1", "INVITE"))
        self.assertEqual(parse_cseq("1"), ("", ""))
        self.assertEqual(parse_cseq("x ACK"), ("", ""))
        for bad in ("\u00b2 ACK", "9" * 5000 + " ACK", "-1 ACK", "", None):
            self.assertEqual(parse_cseq(bad), ("", ""), "malformed is reported, never raised")
        self.assertEqual(parse_cseq("0" * 5000 + "7 ACK"), ("7", "ACK"))
        self.assertEqual(header_tag(">x<y;tag=v"), "v")
        self.assertEqual(header_tag("<never;tag=v"), "v")
        self.assertEqual(contact_uri({"contact": ">x<y"}), ">x<y")

    def test_ack_must_be_an_ack_for_the_answered_invite(self) -> None:
        server = SipIncomingCallServer("127.0.0.1", 0, "127.0.0.1", 16000, lambda: None, lambda: None, lambda: None)
        invite = SipInvite(("127.0.0.1", 5060),
                           {"call-id": "c1", "from": "<sip:caller@x>;tag=F1", "cseq": "7 INVITE",
                            "to": "<sip:modem@y>"}, "sip:modem@y", "")
        invite.to_tag = "T1"
        server._invite = invite
        confirmed: list = []
        invite.on_confirmed = lambda: confirmed.append(True)

        def ack(**changes) -> bool:
            confirmed.clear()
            headers = {"call-id": "c1", "from": "<sip:caller@x>;TAG=F1", "to": "<sip:modem@y> ; tag = T1",
                       "cseq": "7\tACK"}
            headers.update(changes)
            server._handle_ack(headers)
            return bool(confirmed)

        self.assertFalse(ack(), "ACK accepted before we answered")
        invite.answered = True
        server._unacked.append(invite)
        self.assertFalse(ack(cseq="7 BYE"))
        self.assertFalse(ack(cseq="8 ACK"))
        self.assertFalse(ack(to="<sip:modem@y>;tag=t1"), "tag values are case-sensitive")
        self.assertFalse(ack(**{"from": "<sip:caller@x>;tag=F2"}))
        self.assertFalse(ack(**{"call-id": "c2"}))
        self.assertTrue(ack())
        self.assertFalse(ack(), "a repeated ACK starts nothing twice")


class WindowsUdpListenerTests(unittest.TestCase):
    def test_reset_does_not_stop_udp_listener(self):
        server=Mock();server._stop=threading.Event()
        # Stop only after the second (timeout) path has been serviced.
        passes=[]
        server._emit_periodic_ring.side_effect=lambda:(passes.append(True),len(passes)==3 and server._stop.set())
        server._socket.recvfrom.side_effect=[ConnectionResetError('ICMP unreachable'),socket.timeout(),socket.timeout()]
        SipIncomingCallServer._serve(server)
        self.assertEqual(server._socket.recvfrom.call_count,3)
        self.assertEqual(server._run_timers.call_count,3)

if __name__ == "__main__":
    unittest.main()
