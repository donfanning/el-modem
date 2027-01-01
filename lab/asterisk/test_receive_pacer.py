"""What error control delivers a frame at a time reaches the terminal as a stream, whole and in order."""
import random
import socket
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from modem_dce import OnlineAudioSession, ReceivePacer, run_pty

LOOP = .02                                          # the main loop turns with every packet
STRICTEST = .1                                      # lrzsz 0.13: the longest pause inside an XMODEM block


def play(frames, rate, loop=LOOP, longest=None):
    """Run (arrival, octets) through a pacer. Returns when each octet came and when the terminal got it."""
    pacer, came, went, queued, now = ReceivePacer(), [], [], 0, 0.
    frames = list(frames)
    while frames or queued:
        while frames and frames[0][0] <= now:
            octets = frames.pop(0)[1]
            queued += octets
            came += [now] * octets
            pacer.arrived(octets, rate, queued, now, longest)
        count = pacer.due(queued, now)
        queued -= count
        went += [now] * count
        now += loop
    return came, went


def back_to_back(octets, rate, start=1.):
    """Arrival times of these frames, one after another on the line, with their overhead."""
    out = []
    for n in octets:
        start += 8 * (n + 7) * 1.02 / rate
        out.append((start, n))
    return out


def pauses(times):
    return max(b - a for a, b in zip(times, times[1:]))


class ReceivePacerTests(unittest.TestCase):
    def test_a_long_run_of_frames_has_no_pause_a_terminal_program_gives_up_at(self):
        for octets, rate in ((32, 1200), (32, 2400), (32, 4800), (128, 2400), (128, 9600), (128, 14400), (64, 4800)):
            with self.subTest(octets=octets, rate=rate):
                frames = back_to_back([octets] * 40, rate)
                came, went = play(frames, rate)
                self.assertEqual(len(went), 40 * octets)
                self.assertLess(pauses(went), STRICTEST - LOOP)
                if octets * 8 / rate > STRICTEST:
                    self.assertGreater(pauses(came), STRICTEST, 'or this shows nothing')

    def test_decompressed_data_waits_no_longer_than_its_frame_took(self):
        for octets, rate in ((32, 2400), (128, 2400), (128, 9600)):
            with self.subTest(octets=octets, rate=rate):
                frames = [(at, 7 * octets) for at, _ in back_to_back([octets] * 40, rate)]
                came, went = play(frames, rate, longest=octets)
                self.assertLess(pauses(went), STRICTEST - LOOP)
                self.assertLess(max(b - a for a, b in zip(came, went)), ReceivePacer.BITS * octets / rate + 2 * LOOP)

    def test_an_xmodem_block_with_its_short_last_frame(self):
        start, frames = 0., []
        for _ in range(10):                         # 133 octets, then the wait for the answer
            block = back_to_back([32, 32, 32, 32, 5], 2400, start)
            frames.append(block)
            start = block[-1][0] + .6
        _, went = play([f for b in frames for f in b], 2400)
        for n in range(10):
            self.assertLess(pauses(went[133 * n:133 * n + 133]), STRICTEST - LOOP)

    def test_a_short_frame_in_between_leaves_no_pause_before_the_next_long_one(self):
        _, went = play(back_to_back([32, 32, 5] * 20, 2400), 2400)
        self.assertLess(pauses(went), STRICTEST - LOOP)

    def test_no_octet_waits_longer_than_a_frame_takes(self):
        rng = random.Random(1)
        for rate in (1200, 2400, 9600):
            sizes = [rng.choice((1, 5, 17, 32, 32, 32)) for _ in range(300)]
            came, went = play(back_to_back(sizes, rate), rate)
            self.assertEqual(len(went), sum(sizes))
            self.assertLessEqual(max(b - a for a, b in zip(came, went)), 10 * 32 / rate + LOOP)

    def test_nothing_waits_where_frames_are_short(self):
        for octets, rate in ((128, 33600), (32, 9600), (5, 2400), (1, 300), (3, 1200)):
            with self.subTest(octets=octets, rate=rate):
                came, went = play(back_to_back([octets] * 50, rate), rate)
                self.assertEqual(came, went)

    def test_typing_is_echoed_at_once(self):
        came, went = play([(.5 * n, 1) for n in range(1, 9)], 2400)
        self.assertEqual(came, went)
        came, went = play(back_to_back([128] * 20, 2400) + [(12. + .3 * n, 3) for n in range(20)], 2400)
        self.assertLess(max(b - a for a, b in zip(came[2560:], went[2560:])), 3 * ReceivePacer.PAUSE)
        self.assertEqual(came[-3:], went[-3:])      # the long frames are forgotten

    def test_an_unknown_rate_holds_nothing(self):
        pacer = ReceivePacer()
        pacer.arrived(500, 0, 500, 1.)
        self.assertEqual(pacer.due(500, 1.), 500)


class TerminalTests(unittest.TestCase):
    """The same through the modem's main loop, with a terminal at one end and frames at the other."""

    FRAMES = [bytes(65 + (7 * n + k) % 26 for k in range(32)) for n in range(6)]

    def call(self, commands=b'AT\r', on_frame=None, on_write=None, pause=.13, frames=None, wakes=False):
        frames, log, shared = frames or self.FRAMES, [], dict(sent=0, end=False, session=None, passes=0)
        self.shared = shared

        class Terminal:
            name, supports_modem_control = 'paced-test', False

            def __init__(self):
                self.modem, self.dte = socket.socketpair()
                self.modem.setblocking(False)
                self.dte.sendall(commands)
                self.answered = False

            if wakes:
                def changes_wake(self):
                    return True

            def fds(self):
                return [self.modem.fileno()]

            def write_fds(self):
                return []

            def write(self, data):
                log.append((time.monotonic(), bytes(data)))
                if not self.answered and b'OK' in data:
                    self.answered = True
                    self.dte.sendall(b'ATA\r')
                if on_write:
                    on_write(self, shared, data)

            def service(self, readable, writable=()):
                if shared.get('hangup'):
                    if shared['hangup'] < time.monotonic():
                        raise KeyboardInterrupt
                try:
                    return (self.modem.recv(4096) if self.modem.fileno() in readable else b''), False
                except BlockingIOError:
                    return b'', False

            def close(self):
                self.modem.close()

        class Server:
            negotiated_codec, last_caller = 'pcmu', {'number': 'test', 'technology': 'SIP'}

            def __init__(self, *args, **kwargs):
                self.on_incoming, self.on_ring = kwargs['on_incoming'], kwargs['on_ring']
                self.peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.peer.bind(('127.0.0.1', 0))

            def start(self):
                self.on_incoming()
                self.on_ring()

            def answer(self, on_confirmed):
                on_confirmed()
                return True

            def remote_rtp(self):
                return self.peer.getsockname()

            def hangup(self):
                shared.setdefault('hangup', time.monotonic() + .2)

            def close(self):
                self.peer.close()

        class Session:
            compressed_frame = OnlineAudioSession.compressed_frame

            def __init__(self, media_socket, remote_rtp, *args, **kwargs):
                self.media_socket, self.remote_rtp = media_socket, remote_rtp
                self.negotiation_complete, self.failed, self.line_speed = True, False, 2400
                self.connect_suffix, self.modulation_name, self.timing_trace = '', 'V.22bis', None
                self.transmitter = types.SimpleNamespace(pending=lambda: 0)
                self.rtp_payload_type, self.xoff_asserted, self.signal = 0, False, b''
                self._v22 = types.SimpleNamespace(v42_mode='lapm', _v42_ever_established=True)
                self.link_lost = False
                shared['session'] = self

            def start(self):
                def send():
                    time.sleep(.3)
                    for number in range(len(frames)):
                        packet = b'\x80\x00' + number.to_bytes(2, 'big') + bytes(8) + bytes(160)
                        shared['server'].peer.sendto(packet, self.media_socket.getsockname())
                        time.sleep(pause)
                threading.Thread(target=send, daemon=True).start()

            def handle_rtp_datagram(self, peer, packet, **kwargs):
                number = shared['sent']
                shared['sent'] += 1
                if on_frame:
                    on_frame(self, number)
                return frames[number]

            def flow_control_signal(self, extra=0):
                signal, self.signal = self.signal, b''
                return signal

            def poll(self, now): pass
            def poll_automatic_rate(self, **kwargs): shared['passes'] += 1
            _rtp_buffer, _plain_engine, _carrier_down_at, _v22 = (1,), None, None, None
            def rtp_deadline_delay(self, now): return shared.get('due')
            def drain_rtp_deadline(self, now): return shared.pop('held', b'')
            def set_dte_receive_busy(self, busy): pass
            def read_v42_break_events(self): return []
            def request_v42_break(self, **options): return False
            def link_stats(self): return {'v42_state': 'lapm'}
            def stop(self): pass

        def make_server(*args, **kwargs):
            shared['server'] = Server(*args, **kwargs)
            return shared['server']

        terminal = self.terminal = Terminal()
        with tempfile.TemporaryDirectory(prefix='modem-pace-') as folder, \
                mock.patch('modem_dce.SipIncomingCallServer', side_effect=make_server), \
                mock.patch('modem_dce.OnlineAudioSession', Session):
            try:
                run_pty(None, sip_host='127.0.0.1', media_host='127.0.0.1', media_port=0, line_mode='v22bis',
                        negotiate=False, serial_backend=terminal, profile_file=str(Path(folder, 'profiles.json')))
            finally:
                terminal.dte.close()
        text = b''.join(data for _, data in log)
        start = text.index(b'CONNECT')
        start = text.index(b'\n', start) + 1
        times = [t for t, data in log for _ in data]
        return text[start:], times[start:]

    def test_frames_arrive_as_a_stream_and_the_last_words_before_no_carrier(self):
        def end(session, number):
            session.link_lost = number == len(self.FRAMES) - 1      # gone with the last frame, most of it still held
        text, times = self.call(on_frame=end)
        said = b''.join(self.FRAMES)
        self.assertEqual(text[:len(said)], said)
        self.assertEqual(text[len(said):].strip(), b'NO CARRIER')
        spread = [t for t in times[:len(said) - 32]]
        self.assertGreater(len(set(spread)), 3 * (len(self.FRAMES) - 1), 'frames came in one piece')

    def test_compressed_frames_take_the_time_the_line_took(self):
        frames, came = [bytes([65 + n]) * 232 for n in range(6)], []

        def begin(session, number):
            came.append(time.monotonic())
            session._v22.v42_compression, session._v22._v42 = (3, 1024, 8), types.SimpleNamespace(rx_n401=32)
            session.link_lost = number == len(frames) - 1
        text, times = self.call(frames=frames, on_frame=begin)
        self.assertEqual(text[:6 * 232], b''.join(frames))
        for number in range(5):                             # the last one goes out at once with NO CARRIER
            self.assertLess(times[(number + 1) * 232 - 1] - came[number], .25)

    def test_the_modems_own_words_do_not_cut_into_a_frame(self):
        def end(session, number):
            if number == 2:
                session.xoff_asserted, session.signal = True, b'\x11'
            session.link_lost = number == len(self.FRAMES) - 1
        text, _ = self.call(commands=b'AT&K4\r', on_frame=end)
        said = b''.join(self.FRAMES)
        self.assertEqual(text.replace(b'\x11', b'')[:len(said)], said)
        self.assertEqual(text.index(b'\x11'), 3 * 32)

    def test_what_the_terminal_has_paused_stays_paused(self):
        paused = []

        def pause(terminal, shared, data):
            if shared['sent'] == 2 and not paused:
                paused.append(time.monotonic())
                terminal.dte.sendall(b'\x13')

        def end(session, number):
            session.link_lost = number == len(self.FRAMES) - 1
        text, times = self.call(commands=b'AT+IFC=1,1\r', on_frame=end, on_write=pause)
        said = text.split(b'\r')[0]
        self.assertTrue(b''.join(self.FRAMES).startswith(said))
        self.assertLess(len(said), 3 * 32)          # XOFF came with the second frame
        self.assertIn(b'NO CARRIER', text)


class QuietPassTests(unittest.TestCase):
    """Packets that carry nothing for the terminal do not each take the whole main loop; what does comes through at
    once all the same."""

    call = TerminalTests.call

    def quiet(self, wakes, on_frame=None, on_write=None, count=100, **frames):
        rows = [b''] * count
        for number, data in frames.items():
            rows[int(number[1:])] = data
        came = []

        def note(session, number):
            came.append((time.monotonic(), self.shared['passes']))
            session.link_lost = number == count - 1
            if on_frame:
                on_frame(session, number)
        text, times = self.call(commands=b'ATE0\r', frames=rows, pause=.01, wakes=wakes, on_frame=note, on_write=on_write)
        return text, times, came, came[-1][1] - came[0][1]

    def test_a_whole_pass_twice_a_second(self):
        text, _, came, passes = self.quiet(True)
        self.assertLess(passes, 3 * (came[-1][0] - came[0][0]) + 3)
        self.assertEqual(text.strip(), b'NO CARRIER')
        _, _, _, passes = self.quiet(False)                     # this terminal's DTR has to be asked for
        self.assertGreater(passes, 90)

    def test_what_is_for_the_terminal_gets_there_at_once(self):
        text, times, came, _ = self.quiet(True, f20=b'a', f33=b'b', f34=b'c', f71=b'd')
        self.assertEqual(text[:4], b'abcd')
        for number, at in zip((20, 33, 34, 71), times):
            self.assertLess(at - came[number][0], .03)

    def test_what_the_terminal_sends_is_taken_at_once(self):
        sent, taken = [], []

        def on_frame(session, number):
            if number in (25, 52):
                sent.append(time.monotonic())
                self.terminal.dte.sendall(b'x')
            session.feed_terminal_bytes = lambda data: taken.append((time.monotonic(), bytes(data)))
        self.quiet(True, on_frame=on_frame)
        self.assertEqual([data for _, data in taken], [b'x', b'x'])
        for (at, _), was in zip(taken, sent):
            self.assertLess(at - was, .03)

    def test_a_held_packet_goes_out_when_it_is_due(self):
        def on_frame(session, number):
            self.shared['due'] = None
            if number == 40:
                self.shared.update(due=.004, held=b'held')
        text, _, _, _ = self.quiet(True, on_frame=on_frame)
        self.assertEqual(text[:4], b'held')


if __name__ == '__main__':
    unittest.main()
