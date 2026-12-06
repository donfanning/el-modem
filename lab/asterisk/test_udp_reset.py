"""A UDP socket on Windows must not report an earlier send's ICMP "port unreachable" on its next receive."""
import socket
import sys
import time
import unittest

from udp_reset import no_udp_reset


def closed_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def receive_after_unreachable(guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        if guard:
            assert no_udp_reset(sock)
        sock.bind(('127.0.0.1', 0))
        sock.settimeout(0.3)
        sock.sendto(b'rtp', ('127.0.0.1', closed_port()))
        time.sleep(0.1)
        try:
            sock.recvfrom(2048)
        except socket.timeout:
            return 'timeout'
        except ConnectionResetError:
            return 'reset'
        return 'data'
    finally:
        sock.close()


@unittest.skipUnless(sys.platform == 'win32', 'Winsock behaviour')
class UdpResetTests(unittest.TestCase):
    def test_unguarded_socket_reports_the_reset(self):
        # The failure this guards against. It depends on the ICMP reply arriving within the wait, so a busy host
        # may need another try.
        results = [receive_after_unreachable(False) for _ in range(5)]
        self.assertIn('reset', results)

    def test_guarded_socket_just_times_out(self):
        self.assertEqual([receive_after_unreachable(True) for _ in range(5)], ['timeout'] * 5)


class ElsewhereTests(unittest.TestCase):
    def test_nothing_to_do_off_windows(self):
        if sys.platform == 'win32':
            self.skipTest('Windows')
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            self.assertFalse(no_udp_reset(s))


if __name__ == '__main__':
    unittest.main()
