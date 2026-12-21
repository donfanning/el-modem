#!/usr/bin/env python3
"""Exercise incoming SIP call signaling through the modem DCE."""

import socket
import threading
import time
import unittest
from unittest.mock import Mock
import uuid

from modem_dce import AtDce
from sip_uac import SipOriginateCall
from sip_uas import (SipIncomingCallServer, SipInvite, header_tag, parse_caller, parse_cseq, parse_message,
                     parse_remote_audio)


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
        self.dce.attach_call_control(self.server.answer, self.server.hangup)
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
        result = []
        answer_thread = threading.Thread(target=lambda: result.append(self.server.answer()))
        answer_thread.start()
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
        answer_thread.join(timeout=2)
        self.assertFalse(answer_thread.is_alive())
        self.assertEqual(result, [True])

    def test_pcma_offer_is_rejected_when_only_pcmu_is_enabled(self) -> None:
        self.server.supported_audio_codecs = ("pcmu",)
        self.client.sendto(self._invite("pcma"), self.target)
        while True:
            _, start = self._recv()
            if start.startswith("SIP/2.0 180"):
                break
        self.assertFalse(self.server.answer())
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

        answer_result: list[bytes] = []
        answer_thread = threading.Thread(
            target=lambda: answer_result.append(self.dce.feed(b"ATA\r"))
        )
        answer_thread.start()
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
        self.client.sendto(ack.encode(), self.target)
        answer_thread.join(timeout=3)
        self.assertFalse(answer_thread.is_alive())
        self.assertEqual(answer_result, [b""])
        self.assertTrue(self.dce.online)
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
        self.assertEqual(self.dce.take_notifications(), b"\r\nNO CARRIER\r\n")
        self.assertFalse(self.dce.online)


    def test_unacknowledged_answer_is_retransmitted_then_ended(self) -> None:
        # A caller that gives up after our 200 OK never sends ACK. Retransmit
        # the 200 OK, then end the call with BYE and report NO CARRIER; the
        # modem must not go on ringing and answering a call that is gone.
        self.server.ack_timeout_s = 1.6
        self.client.sendto(self._invite(), self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        self.dce.take_notifications()
        answer_result: list[bytes] = []
        answer_thread = threading.Thread(target=lambda: answer_result.append(self.dce.feed(b"ATA\r")))
        answer_thread.start()
        oks = 0
        bye = False
        self.client.settimeout(4.0)
        try:
            while not bye:
                data, _ = self.client.recvfrom(65535)
                if data.startswith(b"SIP/2.0 200"):
                    oks += 1
                elif data.startswith(b"BYE "):
                    bye = True
        except socket.timeout:
            pass
        answer_thread.join(timeout=3)
        self.assertFalse(answer_thread.is_alive())
        self.assertGreaterEqual(oks, 2, "200 OK was not retransmitted")
        self.assertTrue(bye, "no BYE after the ACK timeout")
        self.assertFalse(self.dce.online)
        self.assertFalse(self.dce.incoming_ringing)
        self.assertIn(b"NO CARRIER", self.dce.take_notifications())


    def test_failed_bye_after_ack_timeout_still_ends_the_call_once(self) -> None:
        self.server.ack_timeout_s = 0.6
        self.server.ack_retransmit_s = 0.2
        self.server._send_in_dialog = Mock(side_effect=OSError("network is unreachable"))
        hangups = []
        original = self.server.on_hangup
        self.server.on_hangup = lambda: (hangups.append(True), original())
        self.client.sendto(self._invite(), self.target)
        while not self.dce.incoming_ringing:
            self._recv()
        self.dce.take_notifications()
        self.assertFalse(self.server.answer())
        self.assertEqual(len(hangups), 1)
        self.assertIsNone(self.server._invite)
        self.assertFalse(self.dce.incoming_ringing)
        self.assertIn(b"NO CARRIER", self.dce.take_notifications())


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
        server.ack_retransmit_s = 0.1
        server.ack_timeout_s = 2.0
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
            counts["answered"] = server.answer()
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

    def test_ack_must_be_an_ack_for_the_answered_invite(self) -> None:
        server = SipIncomingCallServer("127.0.0.1", 0, "127.0.0.1", 16000, lambda: None, lambda: None, lambda: None)
        invite = SipInvite(("127.0.0.1", 5060),
                           {"call-id": "c1", "from": "<sip:caller@x>;tag=F1", "cseq": "7 INVITE",
                            "to": "<sip:modem@y>"}, "sip:modem@y", "")
        invite.to_tag = "T1"
        server._invite = invite

        def ack(**changes) -> bool:
            invite.acked.clear()
            headers = {"call-id": "c1", "from": "<sip:caller@x>;TAG=F1", "to": "<sip:modem@y> ; tag = T1",
                       "cseq": "7\tACK"}
            headers.update(changes)
            server._handle_ack(headers)
            return invite.acked.is_set()

        self.assertFalse(ack(), "ACK accepted before we answered")
        invite.answered = True
        self.assertTrue(ack())
        self.assertFalse(ack(cseq="7 BYE"))
        self.assertFalse(ack(cseq="8 ACK"))
        self.assertFalse(ack(to="<sip:modem@y>;tag=t1"), "tag values are case-sensitive")
        self.assertFalse(ack(**{"from": "<sip:caller@x>;tag=F2"}))
        self.assertFalse(ack(**{"call-id": "c2"}))


class WindowsUdpListenerTests(unittest.TestCase):
    def test_reset_does_not_stop_udp_listener(self):
        server=Mock();server._stop=threading.Event()
        def stop_after_reset(*args):
            server._stop.set();raise socket.timeout()
        server._socket.recvfrom.side_effect=[ConnectionResetError('ICMP unreachable'),socket.timeout()]
        # Make the second (timeout) path stop only after it has been serviced.
        server._emit_periodic_ring.side_effect=server._stop.set
        SipIncomingCallServer._serve(server)
        self.assertEqual(server._socket.recvfrom.call_count,2)
        server._emit_periodic_ring.assert_called_once()

if __name__ == "__main__":
    unittest.main()
