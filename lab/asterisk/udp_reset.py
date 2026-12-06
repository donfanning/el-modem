"""Windows: stop a UDP socket reporting a peer's ICMP "port unreachable" as an error on its next receive.

Winsock turns the ICMP reply to an earlier sendto (the far end closed its RTP or SIP port, say after hanging up)
into WSAECONNRESET (10054) on the socket's next recvfrom, even for unrelated datagrams. A modem worker's media
loop died of it after a live call ended (2026-12-05, a lab host, Astound via our SIP trunk: "[WinError 10054]"), and the SIP
client's listener stops on it. SIO_UDP_CONNRESET off makes UDP behave as on Linux: the ICMP is ignored.
Python's socket.ioctl does not accept this code, so it goes through WSAIoctl. Elsewhere this does nothing."""
import sys

SIO_UDP_CONNRESET = 0x9800000C          # _WSAIOW(IOC_VENDOR, 12)


def no_udp_reset(sock):
    """Turn off WSAECONNRESET on a UDP socket (Windows). Returns True when it was turned off."""
    if sys.platform != 'win32':
        return False
    try:
        handle = int(sock.fileno())
    except (TypeError, ValueError, OSError):       # closed, or not a real socket
        return False
    import ctypes
    from ctypes import wintypes
    ws2 = ctypes.WinDLL('ws2_32')
    off = wintypes.BOOL(False)
    returned = wintypes.DWORD()
    result = ws2.WSAIoctl(ctypes.c_size_t(handle), wintypes.DWORD(SIO_UDP_CONNRESET), ctypes.byref(off),
                          ctypes.sizeof(off), None, 0, ctypes.byref(returned), None, None)
    return result == 0
