#!/usr/bin/env python3
"""Direct signaling tests for the outbound SIP user agent (SipOriginateCall)."""

import socket
import threading
import time
import unittest
from unittest.mock import Mock,patch

from sip_uac import SipOriginateCall
from sip_uas import parse_message


class FakeUas:
    """A tiny scripted SIP UAS used only to drive SipOriginateCall's states."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(3)
        self.host, self.port = self.sock.getsockname()

    def close(self) -> None:
        self.sock.close()

    def recv_invite(self) -> tuple[str, dict[str, str], tuple[str, int]]:
        data, source = self.sock.recvfrom(65535)
        start, headers, _ = parse_message(data)
        assert start.startswith("INVITE"), start
        return start, headers, source

    def send(self, status: str, headers: dict[str, str], source: tuple[str, int], body: str = "",
             extra: tuple[str, ...] = ()) -> None:
        lines = [
            f"SIP/2.0 {status}",
            f"Via: {headers.get('via', '')}",
            f"From: {headers.get('from', '')}",
            f"To: {headers.get('to', '') + (';tag=uas' if 'tag=' not in headers.get('to', '') else '')}",
            f"Call-ID: {headers.get('call-id', '')}",
            f"CSeq: {headers.get('cseq', '')}",
            *extra,
        ]
        if body:
            lines.append("Content-Type: application/sdp")
        lines.extend((f"Content-Length: {len(body.encode())}", "", body))
        self.sock.sendto("\r\n".join(lines).encode(), source)

    def recv_any(self) -> tuple[str, dict[str, str], tuple[str, int]]:
        data, source = self.sock.recvfrom(65535)
        start, headers, _ = parse_message(data)
        return start, headers, source

    def send_bye(self, headers: dict[str, str], client_addr: tuple[str, int], *, our_tag: str = "uas",
                 their_tag: str | None = None) -> None:
        to = headers.get("from", "")
        lines = [
            "BYE sip:modem@test SIP/2.0",
            f"Via: SIP/2.0/UDP {self.host}:{self.port};branch=z9hG4bKuasbye",
            f"From: {headers.get('to', '')};tag={our_tag}",
            f"To: {to if their_tag is None else to.split(';tag=')[0] + ';tag=' + their_tag}",
            f"Call-ID: {headers.get('call-id', '')}",
            "CSeq: 2 BYE",
            "Content-Length: 0",
            "",
            "",
        ]
        self.sock.sendto("\r\n".join(lines).encode(), client_addr)


class SipOriginateCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.uas = FakeUas()

    def tearDown(self) -> None:
        self.uas.close()

    def _make_call(self, on_connected=None, on_failed=None, on_hangup=None,
                   audio_codec="pcmu") -> SipOriginateCall:
        return SipOriginateCall(
            host="127.0.0.1",
            port=0,
            target_host=self.uas.host,
            target_port=self.uas.port,
            media_host="127.0.0.1",
            media_port=17500,
            on_connected=on_connected or (lambda addr: None),
            on_failed=on_failed or (lambda reason: None),
            on_hangup=on_hangup or (lambda: None),
            audio_codec=audio_codec,
        )

    def test_invite_sdp_uses_selected_packetization(self) -> None:
        call = self._make_call()
        self.assertIn("m=audio 17500 RTP/AVP 0\r\n", call._invite_sdp())
        self.assertIn("a=rtpmap:0 PCMU/8000\r\n", call._invite_sdp())
        self.assertIn("a=ptime:20\r\n", call._invite_sdp())
        call.packetization_ms = 10
        self.assertIn("a=ptime:10\r\n", call._invite_sdp())

    def test_requests_inside_the_dialog_follow_the_answers_contact_and_proxies(self) -> None:
        # The answer lists the proxies nearest the far end first, so the caller uses them in reverse (12.1.2).
        connected = threading.Event()
        call = self._make_call(on_connected=lambda addr: connected.set())
        thread = threading.Thread(target=call.dial, args=("105",))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("200 OK", headers, source, extra=(
            "Record-Route: <sip:far.example;lr>", "Record-Route: <sip:near.example;lr>",
            "Contact: <sip:board@192.0.2.9:5070>"), body=(
            "v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            "m=audio 17777 RTP/AVP 0\r\n"))
        route = "<sip:near.example;lr>,<sip:far.example;lr>"
        ack, ack_headers, _ = self.uas.recv_any()
        self.assertEqual((ack, ack_headers.get("route")), ("ACK sip:board@192.0.2.9:5070 SIP/2.0", route))
        self.assertTrue(connected.wait(2))
        call.hangup()
        bye, bye_headers, _ = self.uas.recv_any()
        self.assertEqual((bye, bye_headers.get("route")), ("BYE sip:board@192.0.2.9:5070 SIP/2.0", route))
        self.uas.send("200 OK", bye_headers, source)
        thread.join(3)
        self.assertFalse(thread.is_alive())

    def test_invite_sdp_can_offer_pcma(self) -> None:
        call = SipOriginateCall(
            host="127.0.0.1", port=0, target_host=self.uas.host,
            target_port=self.uas.port, media_host="127.0.0.1", media_port=17500,
            on_connected=lambda _addr: None, on_failed=lambda _reason: None,
            on_hangup=lambda: None, audio_codec="pcma")
        self.assertIn("m=audio 17500 RTP/AVP 8\r\n", call._invite_sdp())
        self.assertIn("a=rtpmap:8 PCMA/8000\r\n", call._invite_sdp())

    def test_invite_sdp_rejects_unknown_audio_codec(self) -> None:
        with self.assertRaisesRegex(ValueError, "audio codec"):
            SipOriginateCall(
                host="127.0.0.1", port=0, target_host=self.uas.host,
                target_port=self.uas.port, media_host="127.0.0.1", media_port=17500,
                on_connected=lambda _addr: None, on_failed=lambda _reason: None,
                on_hangup=lambda: None, audio_codec="g729")

    def test_pcma_answer_is_recorded_as_negotiated_codec(self) -> None:
        connected = []
        call = self._make_call(on_connected=connected.append, audio_codec="pcma")
        thread = threading.Thread(target=call.dial, args=("105",))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("200 OK", headers, source, body=(
            "v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\n"
            "c=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            "m=audio 17777 RTP/AVP 8\r\na=rtpmap:8 PCMA/8000\r\n"))
        ack, _, _ = self.uas.recv_any()
        self.assertTrue(ack.startswith("ACK"), ack)
        for _ in range(30):
            if connected:
                break
            time.sleep(.01)
        self.assertEqual(connected, [("127.0.0.1", 17777)])
        self.assertEqual(call.negotiated_codec, "pcma")
        call.hangup()
        bye, bye_headers, bye_source = self.uas.recv_any()
        self.assertTrue(bye.startswith("BYE"), bye)
        self.uas.send("200 OK", bye_headers, bye_source)
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_uac_rejects_answer_with_unoffered_g711_codec(self) -> None:
        failures = []
        connected = []
        call = self._make_call(
            on_connected=connected.append, on_failed=failures.append, audio_codec="pcma")
        thread = threading.Thread(target=call.dial, args=("105",))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("200 OK", headers, source, body=(
            "v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\n"
            "c=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            "m=audio 17777 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"))
        received = [self.uas.recv_any(), self.uas.recv_any()]
        requests = [r[0] for r in received]
        self.assertTrue(requests[0].startswith("ACK"), requests)
        self.assertTrue(requests[1].startswith("BYE"), requests)
        self.uas.send("200 OK", received[1][1], received[1][2])
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(connected, [])
        self.assertEqual(failures, ["sip g711 codec mismatch"])

    def test_ringing_then_answer_then_remote_bye(self) -> None:
        connected: list[tuple[str, int]] = []
        hung_up = threading.Event()

        call = self._make_call(
            on_connected=connected.append,
            on_hangup=hung_up.set,
        )
        thread = threading.Thread(target=call.dial, args=("105",))
        thread.start()

        _, headers, source = self.uas.recv_invite()
        self.uas.send("180 Ringing", headers, source)
        sdp = (
            "v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\n"
            "c=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            "m=audio 17777 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"
        )
        self.uas.send("200 OK", headers, source, body=sdp)

        ack_start, ack_headers, _ = self.uas.recv_any()
        self.assertTrue(ack_start.startswith("ACK"), ack_start)
        self.assertEqual(ack_headers.get("call-id"), headers.get("call-id"))

        for _ in range(50):
            if connected:
                break
            thread.join(timeout=0.1)
        self.assertEqual(connected, [("127.0.0.1", 17777)])

        self.uas.send_bye(headers, source)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertTrue(hung_up.wait(1))

    def test_busy_final_response_reports_failure(self) -> None:
        failures: list[str] = []
        call = self._make_call(on_failed=failures.append)
        thread = threading.Thread(target=call.dial, args=("105",))
        thread.start()

        _, headers, source = self.uas.recv_invite()
        self.uas.send("486 Busy Here", headers, source)

        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, ["sip 486"])

    def test_a_call_that_rang_out_is_no_answer_not_busy(self) -> None:
        """C64 Pub, 2026-12-26: it rang for a minute, then the PBX hung up without a cause, which Asterisk sends as 603.
        Five Alarm and 4d2 were busy, the second only after it had rung for 26 s."""
        from modem_dce import sip_failure_result
        for rings, final, extra, reason, result in (
                ((), "603 Decline", (), "sip 603", "BUSY"),
                (("180 Ringing",), "603 Decline", (), "sip 603 after ringing", "NO ANSWER"),
                (("180 Ringing",), "603 Decline", ("Reason: Q.850;cause=16",), "sip 603 cause 16 after ringing", "NO ANSWER"),
                (("180 Ringing",), "603 Decline", ("Reason: Q.850;cause=21",), "sip 603 cause 21 after ringing", "BUSY"),
                (("183 Session Progress",), "603 Decline", (), "sip 603", "BUSY"),        # an announcement is no ringing
                (("183 Session Progress", "180 Ringing"), "603 Decline", (), "sip 603 after ringing", "NO ANSWER"),
                (("180 Ringing", "183 Session Progress"), "486 User Busy", (), "sip 486 after ringing", "BUSY"),
                (("180 Ringing",), "603 Decline", ('Reason: Q.850;cause=17;text="User busy"',),
                 "sip 603 cause 17 after ringing", "BUSY"),
                ((), "603 Decline", ('Reason: SIP;cause=603, q.850; cause=19',), "sip 603 cause 19", "NO ANSWER"),
                ((), "480 Temporarily Unavailable", ("Reason: SIP;cause=480",), "sip 480", "NO ANSWER")):
            with self.subTest(rings=rings, final=final, extra=extra):
                failures: list[str] = []
                call = self._make_call(on_failed=failures.append)
                thread = threading.Thread(target=call.dial, args=("105",))
                thread.start()
                _, headers, source = self.uas.recv_invite()
                for status in ("100 Trying", *rings):
                    self.uas.send(status, headers, source)
                self.uas.send(final, headers, source, extra=extra)
                self.assertTrue(self.uas.recv_any()[0].startswith("ACK"))
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
                self.assertEqual(failures, [reason])
                self.assertEqual(sip_failure_result(failures[0]), result)

    def test_the_cause_in_a_reason_header(self) -> None:
        from modem_dce import sip_failure_result
        from sip_uac import q850_cause
        for header, cause in (
                ("", None), ("SIP;cause=603", None), ("Q.850;cause=16", 16), ("Q.850;cause=017", 17),
                ("q.850 ; Cause = 19 ; text=x", 19), ('Q.850;text="Network, busy";cause=17', 17),
                ('Q.850;text="a \\" ;cause=18, b";cause=17', 17), ("Q.850;cause=", None), ("Q.850;cause=x", None),
                ('SIP;cause=603;text="Q.850;cause=17", Q.850;cause=19', 19), ("SIP;cause=603, Q.850;cause=34", 34),
                ("X-Q.850;cause=17", None), ("Q.850;mycause=17", None), ('Q.850;text="cut off;cause=17', 17)):
            with self.subTest(header=header):
                self.assertEqual(q850_cause(header), cause)
        for reason, result in (("sip 603 cause 20", "NO ANSWER"), ("sip 603 cause 34 after ringing", "NO DIALTONE"),
                               ("sip 500 cause 42", "NO DIALTONE"), ("sip 486 cause 16 after ringing", "BUSY"),
                               ("sip 404 cause 1", "NO CARRIER")):
            with self.subTest(reason=reason):
                self.assertEqual(sip_failure_result(reason), result)

    def test_timeout_without_any_response(self) -> None:
        failures: list[str] = []
        call = self._make_call(on_failed=failures.append)
        thread = threading.Thread(target=call.dial, args=("105", 0.5))
        thread.start()
        self.uas.recv_invite()
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, ["no response"])            # not even a 100 Trying: there is no line

    def test_ringing_but_unanswered_is_a_timeout(self) -> None:
        failures: list[str] = []
        call = self._make_call(on_failed=failures.append)
        thread = threading.Thread(target=call.dial, args=("105", 1.0))
        thread.start()
        invite, headers, source = self.uas.recv_invite()
        self.uas.send("180 Ringing", headers, source)
        cancel, cancel_headers, _ = self.uas.recv_any()        # it must not ring on, to be answered to silence
        self.assertEqual(cancel, invite.replace("INVITE", "CANCEL"))
        self.assertEqual(cancel_headers["to"], headers["to"])
        self.assertEqual(cancel_headers["via"], headers["via"])
        self.uas.send("200 OK", cancel_headers, source)
        self.uas.send("487 Request Terminated", headers, source)
        ack, _, _ = self.uas.recv_any()
        self.assertTrue(ack.startswith("ACK"), ack)
        thread.join(timeout=4)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, ["timeout"])                # it rang and nobody answered: NO ANSWER

    def test_an_answer_that_crosses_the_cancel_is_hung_up(self) -> None:
        connected, failures = [], []
        call = self._make_call(on_connected=connected.append, on_failed=failures.append)
        thread = threading.Thread(target=call.dial, args=("105", 1.0))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("180 Ringing", headers, source)
        cancel, _, _ = self.uas.recv_any()
        self.assertTrue(cancel.startswith("CANCEL"), cancel)
        self.uas.send("200 OK", headers, source)
        ack, _, _ = self.uas.recv_any()
        bye, bye_headers, _ = self.uas.recv_any()
        self.assertTrue(ack.startswith("ACK"), ack)
        self.assertTrue(bye.startswith("BYE"), bye)
        self.assertIn("tag=uas", bye_headers["to"])
        self.uas.send("200 OK", bye_headers, source)
        self.assertTrue(call.cleared.wait(2))
        self.assertEqual((connected, failures, call.bye_result), ([], ["timeout"], "200"))
        thread.join(timeout=2)

    def _hangup_while_the_answer_is_read(self, audio_codec: str, body: str) -> tuple[list, list, SipOriginateCall]:
        # Codex 1455: the modem hangs up after dial() has read the 200 but before it takes the lock. The answer was
        # consumed, so unless it is handed on it is never ACKed or hung up.
        import sip_uac
        connected, failures = [], []
        call = self._make_call(on_connected=connected.append, on_failed=failures.append, audio_codec=audio_codec)
        original = sip_uac.parse_remote_audio

        def hang_up_then_parse(text):
            call.hangup()
            return original(text)

        with patch.object(sip_uac, "parse_remote_audio", side_effect=hang_up_then_parse):
            thread = threading.Thread(target=call.dial, args=("105", 5))
            thread.start()
            _, headers, source = self.uas.recv_invite()
            self.uas.send("180 Ringing", headers, source)
            self.uas.send("200 OK", headers, source, body=body)
            got = [self.uas.recv_any() for _ in range(3)]
            self.assertEqual([g[0].split()[0] for g in got], ["CANCEL", "ACK", "BYE"])
            self.assertIn("tag=uas", got[2][1]["to"])
            self.uas.send("200 OK", got[2][1], got[2][2])
            self.assertTrue(call.cleared.wait(3))
            thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        return connected, failures, call

    def test_an_answer_read_as_the_modem_hangs_up_is_acked_and_hung_up(self) -> None:
        sdp = ("v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
               "m=audio 17777 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n")
        connected, failures, call = self._hangup_while_the_answer_is_read("pcmu", sdp)
        self.assertEqual((connected, failures, call.bye_result), ([], [], "200"))

    def test_a_mismatched_answer_read_as_the_modem_hangs_up_is_acked_and_hung_up(self) -> None:
        sdp = ("v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
               "m=audio 17777 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n")
        connected, failures, call = self._hangup_while_the_answer_is_read("pcma", sdp)
        self.assertEqual((connected, failures, call.bye_result), ([], [], "200"))

    def test_in_dialog_requests_go_to_the_answers_contact(self) -> None:
        call = self._make_call()
        thread = threading.Thread(target=call.dial, args=("105", 5))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("200 OK", headers, source, extra=("Contact: <sip:pbx@127.0.0.9:5070;transport=udp>",))
        ack, _, _ = self.uas.recv_any()
        call.hangup()
        bye, bye_headers, bye_source = self.uas.recv_any()
        self.uas.send("200 OK", bye_headers, bye_source)
        thread.join(timeout=3)
        self.assertEqual(ack.split()[:2], ["ACK", "sip:pbx@127.0.0.9:5070;transport=udp"])
        self.assertEqual(bye.split()[:2], ["BYE", "sip:pbx@127.0.0.9:5070;transport=udp"])

    def test_a_failure_ack_repeats_the_invite_request_uri(self) -> None:
        call = self._make_call()
        thread = threading.Thread(target=call.dial, args=("105", 5))
        thread.start()
        invite, headers, source = self.uas.recv_invite()
        self.uas.send("486 Busy Here", headers, source)
        ack, _, _ = self.uas.recv_any()
        thread.join(timeout=3)
        self.assertEqual(ack.split()[1], invite.split()[1])

    def test_a_hangup_during_the_challenge_cancels_the_reissued_invite(self) -> None:
        # Codex 1455: the authenticated INVITE must not be sent after a CANCEL that names the first one.
        import sip_auth
        call = SipOriginateCall(
            host="127.0.0.1", port=0, target_host=self.uas.host, target_port=self.uas.port,
            media_host="127.0.0.1", media_port=17500, on_connected=lambda addr: None,
            on_failed=lambda reason: None, on_hangup=lambda: None, username="u", password="p")
        original = sip_auth.digest_response
        hanger = threading.Thread(target=call.hangup)

        def slow_digest(*args, **kwargs):
            hanger.start()                                 # another thread hangs up while the INVITE is built
            time.sleep(0.2)
            return original(*args, **kwargs)

        with patch.object(sip_auth, "digest_response", side_effect=slow_digest):
            thread = threading.Thread(target=call.dial, args=("105", 5))
            thread.start()
            _, headers, source = self.uas.recv_invite()
            self.uas.send("401 Unauthorized", headers, source,
                          extra=('WWW-Authenticate: Digest realm="t", nonce="n"',))
            got = [self.uas.recv_any() for _ in range(3)]
            self.assertEqual([g[0].split()[0] for g in got], ["ACK", "INVITE", "CANCEL"])
            invite_headers, cancel_headers = got[1][1], got[2][1]
            self.assertEqual(cancel_headers["cseq"].split()[0], invite_headers["cseq"].split()[0])
            self.assertEqual(cancel_headers["via"].split("branch=")[1].split(";")[0],
                             invite_headers["via"].split("branch=")[1].split(";")[0])
            self.uas.send("200 OK", cancel_headers, source)
            self.uas.send("487 Request Terminated", invite_headers, source)
            self.assertTrue(call.cleared.wait(3))
            thread.join(timeout=2)
            hanger.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_a_lost_cancel_is_repeated_and_bounded(self) -> None:
        import sip_uac
        with patch.object(sip_uac, "SIP_T1", 0.02), patch.object(sip_uac, "SIP_T2", 0.08), \
                patch.object(sip_uac, "SIP_TIMER_F", 64 * 0.02):
            call = self._make_call()
            thread = threading.Thread(target=call.dial, args=("105", 1.0))
            thread.start()
            _, headers, source = self.uas.recv_invite()
            self.uas.send("180 Ringing", headers, source)
            cancels = [self.uas.recv_any()[0] for _ in range(4)]
            self.assertTrue(all(c.startswith("CANCEL") for c in cancels), cancels)
            self.assertTrue(call.cleared.wait(3))
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_without_a_limit_it_rings_until_the_network_ends_it(self) -> None:
        failures: list[str] = []
        call = self._make_call(on_failed=failures.append)
        thread = threading.Thread(target=call.dial, args=("105",))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("180 Ringing", headers, source)
        time.sleep(1.2)
        self.assertEqual(failures, [])
        self.uas.send("480 Temporarily Unavailable", headers, source)
        thread.join(timeout=3)
        self.assertEqual(failures, ["sip 480 after ringing"])

    def test_local_hangup_before_answer_sends_cancel(self) -> None:
        call = self._make_call()
        thread = threading.Thread(target=call.dial, args=("105", 5))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("180 Ringing", headers, source)

        call.hangup()
        cancel_start, cancel_headers, _ = self.uas.recv_any()
        self.assertTrue(cancel_start.startswith("CANCEL"), cancel_start)
        self.assertEqual(cancel_headers.get("call-id"), headers.get("call-id"))

        self.uas.send("487 Request Terminated", headers, source)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())

    def test_hangup_during_ack_uses_bye_and_does_not_publish_connection(self) -> None:
        connected=[];call=self._make_call(on_connected=connected.append);original_ack=call._send_ack
        def ack_then_hangup(*args,**kwargs):
            original_ack(*args,**kwargs);call.hangup()
        with patch.object(call,'_send_ack',side_effect=ack_then_hangup):
            thread=threading.Thread(target=call.dial,args=('105',5));thread.start()
            _,headers,source=self.uas.recv_invite()
            self.uas.send('200 OK',headers,source)
            ack,_,_=self.uas.recv_any();bye,bye_headers,bye_source=self.uas.recv_any()
            self.uas.send('200 OK',bye_headers,bye_source)
            thread.join(timeout=3)
        self.assertTrue(ack.startswith('ACK'),ack)
        self.assertTrue(bye.startswith('BYE'),bye)
        self.assertFalse(thread.is_alive())
        self.assertFalse(call._socket)
        self.assertEqual(connected,[])

    def test_local_hangup_after_answer_sends_bye(self) -> None:
        call = self._make_call()
        thread = threading.Thread(target=call.dial, args=("105", 5))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        sdp = (
            "v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\n"
            "c=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            "m=audio 17778 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"
        )
        self.uas.send("200 OK", headers, source, body=sdp)
        ack_start, _, _ = self.uas.recv_any()
        self.assertTrue(ack_start.startswith("ACK"))

        call.hangup()
        bye_start, bye_headers, _ = self.uas.recv_any()
        self.assertTrue(bye_start.startswith("BYE"), bye_start)
        self.assertEqual(bye_headers.get("call-id"), headers.get("call-id"))
        self.uas.send("200 OK", bye_headers, source)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())


class WindowsUdpFailureTests(unittest.TestCase):
    def test_udp_reset_reports_no_line_once(self):
        endpoint=Mock();endpoint.getsockname.return_value=('127.0.0.1',15000)
        endpoint.recvfrom.side_effect=ConnectionResetError('ICMP unreachable')
        outcomes=[]
        call=SipOriginateCall('127.0.0.1',0,'127.0.0.1',5060,'127.0.0.1',16000,
            on_connected=lambda address:outcomes.append('connected'),on_failed=outcomes.append,on_hangup=lambda:None)
        with patch('sip_uac.socket.socket',return_value=endpoint):call.dial('test',2)
        self.assertEqual(outcomes,['no line'])
        endpoint.close.assert_called()


class ByeTransactionTests(unittest.TestCase):
    setUp = SipOriginateCallTests.setUp
    tearDown = SipOriginateCallTests.tearDown
    _make_call = SipOriginateCallTests._make_call

    # -- the BYE as a non-INVITE client transaction and the ``cleared`` event (TODO item 15) --------------------
    def _answered_call(self, **callbacks):
        call = self._make_call(**callbacks)
        thread = threading.Thread(target=call.dial, args=("105", 5))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("200 OK", headers, source, body=(
            "v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\n"
            "c=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            "m=audio 17779 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"))
        ack, _, _ = self.uas.recv_any()
        self.assertTrue(ack.startswith("ACK"), ack)
        return call, thread, headers, source

    def test_cleared_waits_for_the_bye_final_response(self) -> None:
        call, thread, _, _ = self._answered_call()
        self.assertFalse(call.cleared.is_set())
        call.hangup()
        bye, bye_headers, bye_source = self.uas.recv_any()
        self.assertTrue(bye.startswith("BYE"), bye)
        time.sleep(0.2)
        self.assertFalse(call.cleared.is_set())               # still waiting for the far end's answer
        self.uas.send("200 OK", bye_headers, bye_source)
        self.assertTrue(call.cleared.wait(2))
        self.assertEqual(call.bye_result, "200")
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_unanswered_bye_is_retransmitted_then_bounded_by_timer_f(self) -> None:
        import sip_uac
        with patch.object(sip_uac, "SIP_T1", 0.02), patch.object(sip_uac, "SIP_T2", 0.08), \
                patch.object(sip_uac, "SIP_TIMER_F", 64 * 0.02):
            call, thread, _, _ = self._answered_call()
            call.hangup()
            byes = 0
            self.uas.sock.settimeout(1.0)
            while True:
                try:
                    start, _, _ = self.uas.recv_any()
                except socket.timeout:
                    break
                byes += start.startswith("BYE")
            self.assertTrue(call.cleared.wait(3))
        self.assertEqual(call.bye_result, "timeout")
        self.assertGreaterEqual(byes, 4)                       # T1, 2T1, 4T1, then T2 each
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_crossed_bye_clears_the_dialog_without_a_late_hangup_callback(self) -> None:
        hung_up = []
        call, thread, headers, source = self._answered_call(on_hangup=lambda: hung_up.append(1))
        call.hangup()
        bye, _, client = self.uas.recv_any()
        self.assertTrue(bye.startswith("BYE"), bye)
        self.uas.send_bye(headers, client)                    # the far end hangs up at the same moment
        ok, _, _ = self.uas.recv_any()
        self.assertTrue(ok.startswith("SIP/2.0 200"), ok)
        self.assertTrue(call.cleared.wait(2))
        self.assertEqual(call.bye_result, "crossed")
        self.assertEqual(hung_up, [])                         # a local hangup is final: no remote-hangup report
        thread.join(timeout=2)

    def test_cleared_is_set_when_the_far_end_hangs_up(self) -> None:
        hung_up = threading.Event()
        call, thread, headers, source = self._answered_call(on_hangup=hung_up.set)
        self.uas.send_bye(headers, source)
        ok, _, _ = self.uas.recv_any()
        self.assertTrue(ok.startswith("SIP/2.0 200"), ok)
        self.assertTrue(hung_up.wait(2))
        self.assertTrue(call.cleared.wait(2))
        self.assertIsNone(call.bye_result)                    # we sent no BYE

    def test_only_a_bye_of_this_dialog_ends_the_call(self) -> None:
        hung_up = threading.Event()
        call, thread, headers, source = self._answered_call(on_hangup=hung_up.set)
        for wrong in (dict(our_tag="other"), dict(their_tag="other")):
            self.uas.send_bye(headers, source, **wrong)
            status, _, _ = self.uas.recv_any()
            self.assertTrue(status.startswith("SIP/2.0 481"), status)
            self.assertFalse(hung_up.is_set())
        call.hangup()
        bye, _, _ = self.uas.recv_any()
        self.assertTrue(bye.startswith("BYE"), bye)
        self.uas.send_bye(headers, source, our_tag="other")         # nor one that arrives while our BYE is open
        status, _, _ = self.uas.recv_any()
        self.assertTrue(status.startswith("SIP/2.0 481"), status)
        self.uas.send_bye(headers, source)
        thread.join(timeout=2)
        self.assertEqual(call.bye_result, "crossed")

    MEDIA = ("v=0\r\no=uas 1 1 IN IP4 127.0.0.1\r\ns=uas\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
             "m=audio 17779 RTP/AVP 0 101\r\na=rtpmap:0 PCMU/8000\r\n")

    def _ask(self, method, headers, client, cseq, body="", tag="uas", branch=None):
        """One request from the far end inside the call."""
        self.uas.sock.sendto("\r\n".join([
            f"{method} sip:modem@test SIP/2.0",
            f"Via: SIP/2.0/UDP {self.uas.host}:{self.uas.port};branch=z9hG4bK{branch or cseq}",
            f"From: {headers['to']};tag={tag}", f"To: {headers['from']}", f"Call-ID: {headers['call-id']}",
            f"CSeq: {cseq} {method}", f"Content-Length: {len(body)}", "", body]).encode(), client)

    def _answer(self):
        start, headers, body = parse_message(self.uas.sock.recvfrom(65535)[0])
        return start.split()[1], headers, body

    def test_a_session_timers_reinvite_is_accepted_until_its_ack(self) -> None:
        # RFC 4028: it asks whether the call still stands. It used to get no answer at all.
        import sip_uac
        with patch.object(sip_uac, "SIP_T1", 0.05):
            hung_up = []
            call, thread, headers, client = self._answered_call(on_hangup=lambda: hung_up.append(1))
            for cseq, offer in ((7, self.MEDIA), (8, self.MEDIA)):
                self._ask("INVITE", headers, client, cseq, offer)
                for _ in range(3):
                    code, answer, body = self._answer()
                    self.assertEqual((code, answer["cseq"]), ("200", f"{cseq} INVITE"))
                    self.assertIn("m=audio 17500 RTP/AVP 0\r\n", body)
                    self.assertIn("contact", answer)
                self._ask("ACK", headers, client, cseq, branch="ack")
                self.uas.sock.settimeout(0.3)
                with self.assertRaises(socket.timeout):
                    while True:
                        self._answer()
                self.uas.sock.settimeout(3)
            self.uas.send_bye(headers, client)
            self.assertEqual(self._answer()[0], "200")
            thread.join(3)
        self.assertEqual(hung_up, [1])

    def test_our_bye_goes_to_the_contact_of_the_latest_refresh(self) -> None:
        call, thread, headers, client = self._answered_call()
        self.uas.sock.sendto("\r\n".join([
            "INVITE sip:modem@test SIP/2.0", f"Via: SIP/2.0/UDP {self.uas.host}:{self.uas.port};branch=z9hG4bKr",
            f"From: {headers['to']};tag=uas", f"To: {headers['from']}", f"Call-ID: {headers['call-id']}",
            "Contact: <sip:moved@127.0.0.2:5099>", "CSeq: 3 INVITE", f"Content-Length: {len(self.MEDIA)}", "",
            self.MEDIA]).encode(), client)
        self.assertEqual(self._answer()[0], "200")
        call.hangup()
        bye, headers, client = self.uas.recv_any()
        self.assertTrue(bye.startswith("BYE sip:moved@127.0.0.2:5099 "), bye)
        self.uas.send("200 OK", headers, client)
        thread.join(3)

    def test_a_repeated_request_gets_the_same_answer(self) -> None:
        call, thread, headers, client = self._answered_call()
        for method, code in (("OPTIONS", "200"), ("INFO", "405")):
            cseq = {"OPTIONS": 3, "INFO": 4}[method]
            for _ in range(3):
                self._ask(method, headers, client, cseq)
                got, answer, _ = self._answer()
                self.assertEqual((got, "allow" in answer), (code, True))
        self._ask("OPTIONS", headers, client, 3)                         # even after a later one
        self.assertEqual(self._answer()[0], "200")
        self.uas.send_bye(headers, client)
        thread.join(3)

    def test_a_change_of_the_media_is_refused_and_the_call_goes_on(self) -> None:
        call, thread, headers, client = self._answered_call()
        fax = "m=image 17779 udptl t38\r\n"
        for cseq, offer in enumerate((self.MEDIA + "a=sendonly\r\n", self.MEDIA.replace("17779", "17781"),
                                      self.MEDIA.replace("127.0.0.1", "0.0.0.0"), self.MEDIA + fax,
                                      self.MEDIA.split("m=")[0] + fax,
                                      self.MEDIA.replace("AVP 0 101", "AVP 8"), ""), 2):
            self._ask("INVITE", headers, client, cseq, offer)
            self.assertEqual(self._answer()[0], "488", offer)
        self._ask("INVITE", headers, client, cseq, offer)               # our answer was lost: the same one again
        self.assertEqual(self._answer()[0], "488")
        self.assertFalse(call.cleared.is_set())
        self.uas.send_bye(headers, client)
        thread.join(3)

    def test_other_requests_inside_the_call_are_answered(self) -> None:
        call, thread, headers, client = self._answered_call()
        for method, cseq, tag, code in (("OPTIONS", 0, "uas", "200"), ("INFO", 1, "uas", "405"),
                                        ("OPTIONS", 1, "uas", "500"), ("INVITE", 9, "other", "481"),
                                        ("CANCEL", 5, "uas", "481")):
            self._ask(method, headers, client, cseq, tag=tag)
            got, answer, _ = self._answer()
            self.assertEqual((got, "allow" in answer), (code, code in ("200", "405")), method)
        self.assertFalse(call.cleared.is_set())
        self.uas.send_bye(headers, client)
        thread.join(3)

    def test_another_transactions_response_does_not_settle_our_bye(self) -> None:
        call, thread, _, _ = self._answered_call()
        call.hangup()
        _, headers, source = self.uas.recv_any()
        self.uas.send("200 OK", dict(headers, via=headers["via"].replace("branch=", "branch=x")), source)
        self.assertFalse(call.cleared.wait(0.3))
        self.uas.send("200 OK", headers, source)
        self.assertTrue(call.cleared.wait(2))
        thread.join(timeout=2)

    def test_the_ack_of_an_answer_is_a_transaction_of_its_own(self) -> None:
        # RFC 3261 13.2.2.4, 8.1.1.7. The ACK of a failure belongs to the INVITE's (17.1.1.3).
        for status, own in (("200 OK", True), ("486 Busy Here", False)):
            with self.subTest(status=status):
                call = self._make_call()
                thread = threading.Thread(target=call.dial, args=("105", 5))
                thread.start()
                _, headers, source = self.uas.recv_invite()
                self.uas.send(status, headers, source, body=(
                    "v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio 17779 RTP/AVP 0\r\n") if own else "")
                start, ack, _ = self.uas.recv_any()
                self.assertTrue(start.startswith("ACK"), start)
                self.assertEqual(ack["via"] != headers["via"], own)
                self.assertIn("branch=z9hG4bK", ack["via"])
                if own:
                    self.uas.send(status, headers, source)          # our ACK was lost
                    self.assertEqual(self.uas.recv_any()[1]["via"], ack["via"], "the same ACK again")
                    self.uas.send_bye(headers, source)
                    self.assertTrue(self.uas.recv_any()[0].startswith("SIP/2.0 200"))
                thread.join(timeout=2)
                self.assertFalse(thread.is_alive())

    def test_cleared_is_set_after_cancel_before_answer(self) -> None:
        call = self._make_call()
        thread = threading.Thread(target=call.dial, args=("105", 5))
        thread.start()
        _, headers, source = self.uas.recv_invite()
        self.uas.send("180 Ringing", headers, source)
        time.sleep(0.1)
        call.hangup()
        cancel, _, _ = self.uas.recv_any()
        self.assertTrue(cancel.startswith("CANCEL"), cancel)
        self.assertFalse(call.cleared.wait(0.2))              # the INVITE is still open
        self.uas.send("487 Request Terminated", headers, source)
        self.assertTrue(call.cleared.wait(2))
        thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
