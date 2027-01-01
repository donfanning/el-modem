"""Symmetric RTP destination latching; no network or call needed."""
import os
import socket
import struct
import unittest
from unittest.mock import Mock, patch

from modem_dce import OnlineAudioSession


def make_session():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    session = OnlineAudioSession(
        sock, ("192.0.2.9", 10000), "originate", "answer",
        negotiate=False, line_mode="bell103",
    )
    session._stop.set()  # never started; make doubly sure no thread runs
    return session, sock


class SymmetricRtpTests(unittest.TestCase):
    @staticmethod
    def packet(seq, ssrc=1234):
        return struct.pack('!BBHII',0x80,0,seq,(seq*160)&0xffffffff,ssrc)+bytes(160)

    def test_initial_destination_is_sdp_address(self):
        session, sock = make_session()
        try:
            self.assertEqual(session._send_addr, ("192.0.2.9", 10000))
        finally:
            sock.close()

    def test_a_packet_says_where_it_came_from_and_where_it_arrived(self):
        session, sock = make_session()
        try:
            addr, port = ("192.0.2.21", 10004), sock.getsockname()[1]
            rows = [row for seq in range(5) for row in session.note_rtp_source(addr, self.packet(seq), 1.0, dict(kernel=seq))]
            self.assertEqual([row[2] for row in rows], [
                dict(kernel=seq, source_address=addr[0], source_port=addr[1], local_address="127.0.0.1", local_port=port)
                for seq in range(5)])
        finally:
            sock.close()

    def test_latches_to_observed_source(self):
        session, sock = make_session()
        try:
            # Documentation-only TEST-NET address; never expose lab topology.
            addr=("192.0.2.21",10004)
            for seq in range(2):
                self.assertEqual(session.note_rtp_source(addr,self.packet(seq)),[])
                self.assertEqual(session._send_addr,("192.0.2.9",10000))
            accepted=session.note_rtp_source(addr,self.packet(2))
            self.assertEqual([x[0] for x in accepted],[self.packet(x) for x in range(3)])
            self.assertEqual(session._send_addr, ("192.0.2.21", 10004))
            # A different address/port cannot hijack the destination. A new
            # SSRC from this same RTP endpoint must pass three-packet probation.
            for seq in range(3,6):
                self.assertEqual(session.note_rtp_source((addr[0],10008),self.packet(seq)),[])
            self.assertEqual(session.note_rtp_source(addr,self.packet(3,5678)),[])
            self.assertEqual(session.note_rtp_source(addr,self.packet(4,5678)),[])
            accepted=session.note_rtp_source(addr,self.packet(5,5678))
            self.assertEqual([x[0] for x in accepted], [
                self.packet(3,5678), self.packet(4,5678), self.packet(5,5678)])
            self.assertEqual(session._rtp_peer,(addr,struct.pack('!I',5678)))
            self.assertEqual(session.note_rtp_source(addr,self.packet(6,1234)),[])
            self.assertEqual(session.note_rtp_source((addr[0],10008),self.packet(6,5678)),[])
            self.assertEqual(session._send_addr, addr)
        finally:
            sock.close()

    def test_requalifies_contiguous_ssrc_change_from_same_endpoint(self):
        session, sock = make_session()
        try:
            addr = ("192.0.2.21", 10004)
            for seq in range(3):
                session.note_rtp_source(addr, self.packet(seq), 10.0 + seq * .02)
            self.assertEqual(session._rtp_peer, (addr, struct.pack('!I', 1234)))

            # PBX/B2BUA SSRC change: same source socket and uninterrupted RTP
            # sequence/timestamp timeline. Buffer 3 packets, then admit them.
            self.assertEqual(session.note_rtp_source(addr, self.packet(3, 5678), 10.06), [])
            self.assertEqual(session.note_rtp_source(addr, self.packet(4, 5678), 10.08), [])
            accepted = session.note_rtp_source(addr, self.packet(5, 5678), 10.10)
            self.assertEqual([row[0] for row in accepted],
                             [self.packet(seq, 5678) for seq in range(3, 6)])
            self.assertEqual(session._rtp_peer, (addr, struct.pack('!I', 5678)))

            # The port/address remains pinned after the SSRC transition.
            for seq in range(6, 9):
                self.assertEqual(session.note_rtp_source((addr[0], 10008),
                                                         self.packet(seq, 5678),
                                                         10.0 + seq * .02), [])
        finally:
            sock.close()

    def test_ssrc_change_requires_contiguous_sequence_and_timestamp(self):
        # The strict policy, now opt-in (EL_MODEM_RTP_SSRC_RESTART=contiguous).
        with patch.dict(os.environ, {"EL_MODEM_RTP_SSRC_RESTART": "contiguous"}):
            session, sock = make_session()
        try:
            addr = ("192.0.2.21", 10004)
            for seq in range(3):
                session.note_rtp_source(addr, self.packet(seq), 10.0 + seq * .02)
            # Same endpoint and SSRC change alone are insufficient; a stream
            # restart with discontinuous RTP clocks is not injected into DSP.
            for seq in range(100, 106):
                self.assertEqual(session.note_rtp_source(addr, self.packet(seq, 5678),
                                                         11.0 + seq * .02), [])
            self.assertEqual(session._rtp_peer, (addr, struct.pack('!I', 1234)))
        finally:
            sock.close()

    def test_default_requalifies_a_restarted_stream(self):
        # Confirmed live 2026-11-21: on some calls to a Patton dial-in line the stream to us restarts SSRC/sequence ~2 s
        # into the answer tone; the contiguous-only rule then dropped 2134 packets and the call went deaf.
        os.environ.pop("EL_MODEM_RTP_SSRC_RESTART", None)
        session, sock = make_session()
        try:
            self.assertTrue(session._rtp_ssrc_requalify)
        finally:
            sock.close()

    def test_contiguous_policy_counts_the_rejected_restart_packets(self):
        with patch.dict(os.environ, {"EL_MODEM_RTP_SSRC_RESTART": "contiguous"}):
            session, sock = make_session()
        try:
            addr = ("192.0.2.21", 10004)
            for seq in range(3):
                session.note_rtp_source(addr, self.packet(seq), 10.0 + seq * .02)
            for seq in range(100, 106):
                session.note_rtp_source(addr, self.packet(seq, 5678), 11.0 + seq * .02)
            session.note_rtp_source((addr[0], 10008), self.packet(7), 13.0)
            self.assertEqual(session._rtp_counts['rejected_ssrc_restart'], 6)
            self.assertEqual(session._rtp_counts['rejected_foreign_source'], 1)
        finally:
            sock.close()

    def test_requalify_probation_requires_timestamp_progress_within_the_new_stream(self):
        # Review #992: continuous sequence numbers with timestamps 0/160/32000
        # were admitted. The first packet may reset the clock; the rest must follow it.
        def pkt(seq, ts, ssrc=5678):
            return struct.pack('!BBHII', 0x80, 0, seq, ts & 0xffffffff, ssrc) + bytes(160)
        for name, stamps, admitted in (("jump", (0, 160, 32000), False),
                                       ("contiguous", (0, 160, 320), True),
                                       ("wrap", (0xffffff60, 0, 160), True)):
            with self.subTest(name), patch.dict(os.environ, {"EL_MODEM_RTP_SSRC_RESTART": "requalify"}):
                session, sock = make_session()
                try:
                    addr = ("192.0.2.21", 10004)
                    for seq in range(3):
                        session.note_rtp_source(addr, self.packet(seq), 10.0 + seq * .02)
                    out = []
                    for i, ts in enumerate(stamps):
                        out = session.note_rtp_source(addr, pkt(4000 + i, ts), 10.1 + i * .02)
                    self.assertEqual(bool(out), admitted)
                    self.assertEqual(session._rtp_peer[1] == struct.pack('!I', 5678), admitted)
                finally:
                    sock.close()

    def test_requalify_admits_a_discontinuous_restart_from_the_pinned_endpoint(self):
        """A Patton dial-in pool: the far stream restarts ~2 s into the answer tone on some calls (confirmed 2026-11-21)."""
        with patch.dict(os.environ, {"EL_MODEM_RTP_SSRC_RESTART": "requalify"}):
            session, sock = make_session()
        try:
            addr = ("192.0.2.21", 10004)
            for seq in range(3):
                session.note_rtp_source(addr, self.packet(seq), 10.0 + seq * .02)
            restart = [struct.pack('!BBHII', 0x80, 0, 4000 + i, 777777 + 160 * i, 5678) + bytes(160)
                       for i in range(3)]
            self.assertEqual(session.note_rtp_source(addr, restart[0], 10.10), [])
            self.assertEqual(session.note_rtp_source(addr, restart[1], 10.12), [])
            accepted = session.note_rtp_source(addr, restart[2], 10.14)
            self.assertEqual([row[0] for row in accepted], restart)
            self.assertEqual(session._rtp_peer, (addr, struct.pack('!I', 5678)))
            # The address/port stays pinned, and a gap inside the new stream's probation still restarts it.
            for seq in range(3):
                self.assertEqual(session.note_rtp_source((addr[0], 10008), self.packet(seq, 9999),
                                                         10.2 + seq * .02), [])
        finally:
            sock.close()

    def test_requalify_needs_three_consecutive_packets_of_the_new_stream(self):
        with patch.dict(os.environ, {"EL_MODEM_RTP_SSRC_RESTART": "requalify"}):
            session, sock = make_session()
        try:
            addr = ("192.0.2.21", 10004)
            for seq in range(3):
                session.note_rtp_source(addr, self.packet(seq), 10.0 + seq * .02)
            for seq, at in ((500, 10.1), (502, 10.12), (503, 10.14)):
                self.assertEqual(session.note_rtp_source(addr, self.packet(seq, 5678), at), [])
            self.assertEqual(session._rtp_peer, (addr, struct.pack('!I', 1234)))
            self.assertEqual(len(session.note_rtp_source(addr, self.packet(504, 5678), 10.16)), 3)
        finally:
            sock.close()

    def test_restart_policy_rejects_unknown_values(self):
        with patch.dict(os.environ, {"EL_MODEM_RTP_SSRC_RESTART": "loose"}):
            with self.assertRaises(ValueError):
                make_session()

    def test_rejects_garbage(self):
        session, sock = make_session()
        try:
            for bad in (None, (), ("host",), ("", 10000), ("0.0.0.0", 10000),
                        ("host", 0), ("host", 65536), ("host", -1),
                        ("host", "notaport"), (12345, 10000), ('224.0.0.1',1234)):
                self.assertEqual(session.note_rtp_source(bad,self.packet(0)),[])
                self.assertEqual(session._send_addr, ("192.0.2.9", 10000),
                                 "accepted %r" % (bad,))
        finally:
            sock.close()

    def test_probation_rejects_gaps_duplicates_and_stale_streams(self):
        session,sock=make_session();addr=('127.0.0.1',1234)
        try:
            for seq,at in ((0,1.),(0,1.02),(3,1.04),(4,3.)):
                self.assertEqual(session.note_rtp_source(addr,self.packet(seq),at),[])
            self.assertIsNone(session._rtp_peer)
            self.assertEqual(session.note_rtp_source(addr,self.packet(5),3.02),[])
            self.assertEqual(len(session.note_rtp_source(addr,self.packet(6),3.04)),3)
        finally:sock.close()

    def test_wrap_and_buffered_metadata_reach_decoder_once(self):
        session,sock=make_session();addr=('127.0.0.1',1234)
        session.handle_rtp_packet=Mock(return_value=b'output')
        try:
            for index,seq in enumerate((65535,0,1)):
                result=session.handle_rtp_datagram(addr,self.packet(seq),10.+index*.02,{'index':index})
                self.assertEqual(result,b'' if index<2 else b'output'*3)
            self.assertEqual(session.handle_rtp_packet.call_count,3)
            local_address, local_port = sock.getsockname()
            for index,call in enumerate(session.handle_rtp_packet.call_args_list):
                self.assertEqual(call.kwargs, dict(
                    received_at=10. + index * .02,
                    clock_context={
                        'index': index,
                        'source_address': addr[0],
                        'source_port': addr[1],
                        'local_address': local_address,
                        'local_port': local_port,
                    },
                ))
            session.handle_rtp_datagram(('127.0.0.2',1234),self.packet(2))
            self.assertEqual(session.handle_rtp_packet.call_count,3)
            session.handle_rtp_datagram(addr,self.packet(2))
            self.assertEqual(session.handle_rtp_packet.call_count,4)
        finally:sock.close()

    def test_unsupported_headers_and_empty_payload_do_not_learn(self):
        session,sock=make_session();addr=('127.0.0.1',1234)
        try:
            for seq in range(5):
                packet=self.packet(seq)
                for bad in (b'',packet[:12],bytes([0x81])+packet[1:],
                            bytes([0x90])+packet[1:],bytes([0xa0])+packet[1:],
                            packet[:1]+bytes([8])+packet[2:]):
                    self.assertEqual(session.note_rtp_source(addr,bad),[])
            self.assertIsNone(session._rtp_peer)
        finally:sock.close()


if __name__ == "__main__":
    unittest.main()
