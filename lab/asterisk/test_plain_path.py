"""A call past its start takes a short way for each packet: what reaches the modem, the line and the counters is the same."""
import random
import socket
import struct
import types
import unittest
from unittest import mock

import modem_dce
from modem_dce import OnlineAudioSession

PEER = ("192.0.2.9", 10000)
KEYS = ("received_packets", "decoded_packets", "late_or_duplicate_packets", "maximum_buffered_packets")


class Receiver:
    """Keeps what it hears, and what it is told about it."""
    def __init__(self):
        self.heard = []

    def feed_pcm(self, pcm):
        self.heard.append(pcm)
        return pcm[:1]

    def set_rx_media_deadline(self, deadline):
        self.heard.append(round(deadline, 6))

    def note_concealed_rx(self, n):
        self.heard.append(("concealed", n))

    def note_transport_discontinuity_rx(self, n=0):
        self.heard.append(("discontinuity", n))


class Coded:
    """A chain with an engine that takes and makes codewords, as V.90 does."""
    kind, connected = "v90", True
    _phase3_session = types.SimpleNamespace(stage="data")

    def __init__(self):
        self.heard, self.engine, self.sent = [], self, 0

    def feed_g711(self, payload, codec, context):
        self.heard.append((payload, codec, {key: round(value, 6) if type(value) is float else value
                                            for key, value in context.items() if not key.endswith(("_address", "_port"))}))
        return payload[:1]

    def feed_gap(self, samples, codec, context):
        self.heard.append((samples, codec))
        return b""

    def tx_g711(self, count, codec):
        self.sent += 1
        return random.Random(self.sent).randbytes(count)


def packets(seed, faults):
    """(datagram, arrival) in order of arrival. ``faults``: lost, late, double, another stream, another source, a call
    whose time jumps, packets of 10 and of 20 ms."""
    rng, rows, at, ssrc, size = random.Random(seed), [], 0, 1234, 160
    for seq in range(1000):
        at += size
        if "sizes" in faults and rng.random() < .05:
            size = 240 - size
        if "jump" in faults and seq in (300, 700):
            at += 160 * (7 if seq == 300 else 4000)
        if "stream" in faults and seq == 500:
            ssrc, at = 777, 99999
        data = struct.pack("!BBHII", 0x80, 0, (65000 + seq) & 0xffff, (2 ** 32 - 30000 + at) & 0xffffffff, ssrc)
        row = [data + rng.randbytes(size), 10 + seq * .02 + rng.random() * .004, PEER]
        if "lost" in faults and rng.random() < .01:
            continue
        if "late" in faults and seq > 100 and rng.random() < .01:
            row[1] += rng.choice((.03, .07))
        rows.append(row)
        if "double" in faults and rng.random() < .01:
            rows.append([row[0], row[1] + .001, PEER])
        if "stranger" in faults and rng.random() < .01:
            rows.append([row[0], row[1] + .001, ("192.0.2.77", 4)])
    return sorted(rows, key=lambda row: row[1])


def hear(rows, plain, adaptive=False, coded=False, **env):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    time_is = [0.0]
    with sock, mock.patch.dict("os.environ", env), mock.patch.object(modem_dce.media_time, "CLOCK", modem_dce.media_time.MediaTime(lambda: time_is[0])):
        sock.bind(("127.0.0.1", 0))
        session = OnlineAudioSession(sock, PEER, "originate", "answer", negotiate=False, line_mode="bell103")
        session._stop.set()
        if adaptive:
            session._rtp_jitter_fixed = None                    # as with V.34: what this call has shown to need
            session._v22 = types.SimpleNamespace(kind="v34", engine=Receiver(), connected=True)
        session.receiver, took = Receiver(), 0
        if coded:
            session._rtp_jitter_fixed, chain = None, Coded()
            session._v22, session._raw_g711_receiver = chain, modem_dce._DynamicEngineRawG711Receiver(chain)
            session.receiver, session.transmitter = modem_dce._V22Receiver(chain), modem_dce._V22Transmitter(chain)
            chain.feed_pcm = chain.tx_samples = None                    # never asked for
        out, held = b"", []
        next_packet = session._next_packet

        def counted(*args):
            nonlocal took
            took += 1
            return next_packet(*args)
        session._next_packet = counted
        if not plain:
            session._only_a_modem = lambda: False
        for data, arrival, source in rows:
            time_is[0] = arrival + .0005
            out += session.drain_rtp_deadline(time_is[0]) + session.handle_rtp_datagram(source, data, received_at=arrival)
            held.append((session._rtp_jitter_samples, len(session._rtp_buffer)))
        report = session.call_measurements
        return dict(heard=(session._v22 if coded else session.receiver).heard, out=out, held=held, counts={key: session._rtp_counts[key] for key in KEYS},
                    power=(session._rx_pcm_sum_squares, session._rx_pcm_samples), last=session._last_rx_timestamp,
                    hold=session._rtp_hold.report(), jitter=report.timing_uncertainty(0.0),
                    noted={name: (row.count, round(row.maximum, 6)) for name, row in session.realtime.values.items()
                           if name.endswith("queue_age_seconds")}), took


class SamePacketsTests(unittest.TestCase):
    maxDiff = 2000

    def test_what_arrives(self):
        for seed, faults in enumerate(((), ("lost",), ("late",), ("double", "stranger"), ("jump",), ("stream",),
                                       ("sizes",), ("sizes", "lost"), ("sizes", "lost", "late"),
                                       ("lost", "late", "double", "stranger", "jump", "stream"))):
            for env in ({}, dict(adaptive=True), dict(coded=True), dict(EL_MODEM_RTP_JITTER_MS="60"), dict(EL_MODEM_RTP_DEADLINE_DRAIN="1")):
                with self.subTest(faults=faults, **env):
                    rows = packets(seed, faults)
                    (old, none), (new, took) = hear(rows, False, **env), hear(rows, True, **env)
                    for key in old:
                        self.assertEqual(old[key], new[key], key)
                    self.assertEqual(none, 0)
                    self.assertGreater(took, 700)
                    self.assertGreater(len(new["heard"]), 900 if "coded" in env else 1500)


    def test_packets_of_another_size(self):
        """80 samples each, then 160, at a hold that is let go by its deadline."""
        def row(number, at, size, arrival):
            return [struct.pack("!BBHII", 0x80, 0, number, 8000 + at, 7) + bytes((number * 7 + n) & 0xff for n in range(size)),
                    10 + arrival / 1000, PEER]
        before = [row(n, 80 * n, 80, 10 * n) for n in range(100)]                       # the last: 7920, at 990 ms
        late = [(7920 + 80 + 160 * n, ms) for n, ms in enumerate((1035, 1036, 1037, 1060, 1080, 1100, 1120, 1140))]
        lost = [(7840 + 320 + 160 * n, ms) for n, ms in enumerate((1035, 1038, 1060, 1080, 1100, 1120, 1140))]
        for hold, after, first in (("40", late, 100), ("60", lost, 101)):
            with self.subTest(hold=hold):
                rows = before + [row(first + n, at, 160, ms) for n, (at, ms) in enumerate(after)]
                env = dict(EL_MODEM_RTP_JITTER_MS=hold, EL_MODEM_RTP_DEADLINE_DRAIN="1")
                (old, _), (new, took) = hear(rows, False, **env), hear(rows, True, **env)
                self.assertEqual(old, new)
                self.assertGreater(took, 90)
                self.assertEqual(any(part[0] == "concealed" for part in new["heard"] if type(part) is tuple), hold == "60")


class SameInPairsTests(unittest.TestCase):
    def hear(self, rows, pairs, allowed=lambda: True, held=False):
        """``held``: with V.34, which has two packets wait to be put in order: two are due when two come."""
        sock, time_is = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), [0.0]
        with sock, mock.patch.dict("os.environ", EL_MODEM_RTP_DEADLINE_DRAIN="1"), mock.patch.object(
                modem_dce.media_time, "CLOCK", modem_dce.media_time.MediaTime(lambda: time_is[0])):
            sock.bind(("127.0.0.1", 0))
            session = OnlineAudioSession(sock, PEER, "originate", "answer", negotiate=False, line_mode="bell103")
            session._stop.set()
            session.receiver = Receiver()
            session.receiver.hears_in_pairs = allowed
            if held:
                session._rtp_jitter_fixed = None
                session._v22 = types.SimpleNamespace(kind="v34", engine=session.receiver, connected=True)
            at, together, out = 0, 0, b""
            while at < len(rows):
                two = rows[at:at + 2]
                time_is[0] = two[-1][1] + .0005
                both = session.next_two(*two) if pairs and len(two) == 2 else None
                self.assertFalse(held and both)
                if both is not None:
                    at, together, out = at + 2, together + 1, out + both
                    continue
                data, arrival, source = rows[at]
                modem_dce.media_time.CLOCK.observe(arrival, int.from_bytes(data[4:8], "big"), int.from_bytes(data[8:12], "big"))
                out += session.handle_rtp_datagram(source, data, received_at=arrival)
                at += 1
                if held and at % 2:                         # both were there when the first was taken
                    time_is[0] = rows[min(at, len(rows) - 1)][1] + .0005
            heard, told = b"", []
            for part in session.receiver.heard:
                if type(part) is bytes:
                    heard += part
                    together += held and len(part) == 640
                elif type(part) is tuple:
                    told.append((len(heard), part))
            return dict(heard=heard, told=told, counts={key: session._rtp_counts[key] for key in KEYS}, left=session._plain_waits,
                        power=(session._rx_pcm_sum_squares, session._rx_pcm_samples), last=session._last_rx_timestamp,
                        clock=modem_dce.media_time.CLOCK._ext), together

    def test_what_arrives(self):
        for seed, faults in enumerate(((), ("lost",), ("late",), ("double", "stranger"), ("jump",), ("stream",),
                                       ("sizes", "lost", "late"), ("lost", "late", "double", "stranger", "jump", "stream"))):
            with self.subTest(faults=faults):
                rows = packets(seed, faults)
                (one, none), (two, together) = self.hear(rows, False), self.hear(rows, True)
                self.assertEqual(one, two)
                self.assertEqual((none, two["left"]), (0, b""))
                self.assertGreater(together, 150 if "sizes" in faults else 380)
                turn = random.Random(seed)
                some, fewer = self.hear(rows, True, lambda: turn.random() < .5)
                self.assertEqual(one, some)
                self.assertLess(fewer, together)

    def test_what_was_held(self):
        for seed, faults in enumerate(((), ("lost",), ("late",), ("double", "stranger"), ("jump",), ("stream",),
                                       ("sizes", "lost", "late"), ("lost", "late", "double", "stranger", "jump", "stream"))):
            with self.subTest(faults=faults):
                rows = packets(seed, faults)
                one, none = self.hear(rows, False, lambda: False, held=True)
                two, together = self.hear(rows, False, held=True)
                self.assertEqual(one, two)
                self.assertEqual(none, 0)
                self.assertGreater(together, 60)

    def session(self, **env):
        sock, time_is = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), [0.0]
        self.addCleanup(sock.close)
        for patch in (mock.patch.dict("os.environ", env), mock.patch.object(
                modem_dce.media_time, "CLOCK", modem_dce.media_time.MediaTime(lambda: time_is[0]))):
            patch.start()
            self.addCleanup(patch.stop)
        sock.bind(("127.0.0.1", 0))
        session = OnlineAudioSession(sock, PEER, "originate", "answer", negotiate=False, line_mode="bell103")
        session._stop.set()
        session.receiver = Receiver()
        session.receiver.hears_in_pairs = lambda: True
        return session, time_is

    @staticmethod
    def packet(number, size=160):
        return struct.pack("!BBHII", 0x80, 0, number, 8000 + size * number, 7) + bytes((number * 7 + n) & 0xff for n in range(size))

    def test_two_that_wait_for_nothing_keep_the_time_of_the_first(self):
        session, time_is = self.session(EL_MODEM_RTP_JITTER_MS="0")
        for number in range(5):
            time_is[0] = 10 + .02 * number
            session.handle_rtp_datagram(PEER, self.packet(number), received_at=time_is[0])
        session.receiver.heard.clear()
        time_is[0] = 10.121
        self.assertIsNotNone(session.next_two((self.packet(5), 10.1, PEER), (self.packet(6), 10.12, PEER)))
        self.assertEqual([part if type(part) is float else len(part) for part in session.receiver.heard], [10.1, 640])

    def test_all_that_are_due_go_in_one_pass(self):
        """The program was held up: of the packets that wait 60 ms, three are due when it looks again."""
        session, time_is = self.session(EL_MODEM_RTP_JITTER_MS="60", EL_MODEM_RTP_DEADLINE_DRAIN="1")
        for number in range(10):
            time_is[0] = 10 + .02 * number
            session.handle_rtp_datagram(PEER, self.packet(number), received_at=time_is[0])
        session.receiver.heard.clear()
        time_is[0] = 10.265
        session.handle_rtp_datagram(PEER, self.packet(10), received_at=10.2)
        self.assertEqual([len(part) for part in session.receiver.heard if type(part) is bytes], [640, 320, 320])
        self.assertEqual([part for part in session.receiver.heard if type(part) is float], [10.2, 10.24, 10.26])
        self.assertEqual(session._rtp_buffer, {})

    def test_longer_packets_than_20_ms_go_one_at_a_time(self):
        session, time_is = self.session(EL_MODEM_RTP_JITTER_MS="0")
        for number in range(5):
            time_is[0] = 10 + .06 * number
            session.handle_rtp_datagram(PEER, self.packet(number, 480), received_at=time_is[0])
        self.assertIsNotNone(session._rtp_follows)
        self.assertIsNone(session.next_two((self.packet(5, 480), 10.3, PEER), (self.packet(6, 480), 10.36, PEER)))

    def test_the_sender_goes_the_short_way_only_when_all_is_known(self):
        """The two threads look at the engine on their own: the sign that it has been looked at comes last."""
        session, _ = self.session()
        session._guard_frames, missing = 0, []
        names = ("_plain_sends_two", "_plain_hears_two", "_plain_carrier", "_plain_coded", "_plain_samples", "_plain_law")

        class Watched(type(session)):
            def __setattr__(self, name, value):
                if name == "_plain_engine" and value is not None:
                    missing.append([each for each in names if each not in self.__dict__])
                super().__setattr__(name, value)
        session.__class__ = Watched
        self.assertTrue(session._only_a_modem())
        self.assertEqual(missing, [[]])


class Line:
    """The media socket: keeps what is sent and ends the sender after so many frames."""
    def __init__(self, session, frames):
        self.session, self.frames, self.sent = session, frames, []

    def sendto(self, data, to):
        self.sent.append((data, to))
        if len(self.sent) == 30:
            self.session.transmitter.feed_bytes(b"The quick brown fox")
        if len(self.sent) == self.frames:
            self.session._stop.set()
        return len(data)


class SameFramesTests(unittest.TestCase):
    def send(self, plain, codec, coded=False):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        with sock, mock.patch.object(modem_dce, "PAUSE", lambda seconds: None):
            sock.bind(("127.0.0.1", 0))
            session = OnlineAudioSession(sock, PEER, "originate", "answer", negotiate=False, line_mode="bell103",
                                         g711_codec=codec)
            if coded:
                session._v22 = chain = Coded()
                chain.tx_samples, chain.feed_pcm = None, None
                session._raw_g711_receiver = modem_dce._DynamicEngineRawG711Receiver(chain)
                session.transmitter = modem_dce._V22Transmitter(chain)
                session.transmitter.feed_bytes = lambda data: None
            session._sequence, session._timestamp, session._ssrc = 65500, 2 ** 32 - 900, 5
            session._sock, session._guard_frames = Line(session, 200), 0
            session._stop.wait = lambda seconds: None
            look, looks = session._only_a_modem, []
            session._only_a_modem = lambda: plain and (looks.append(1) or look())
            session._plain_engine = session._plain_engine if plain and look() else None
            session._send_loop()
        rows = session.realtime.values
        return session._sock.sent, len(looks), {name: rows[f"{'data' if coded else 'startup'}_{name}"].count for name in (
            "tx_seconds", "sender_lateness_seconds", "sender_start_lateness_seconds", "tx_packet_gap_seconds")}

    def test_two_frames_made_in_one_step(self):
        """Also where the call leaves the short way with the second of them still to go."""
        for leaves in (None, 51, 52):
            with self.subTest(leaves=leaves):
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                with sock, mock.patch.object(modem_dce, "PAUSE", lambda seconds: None):
                    sock.bind(("127.0.0.1", 0))
                    session = OnlineAudioSession(sock, PEER, "originate", "answer", negotiate=False, line_mode="bell103")
                    made, sizes = [0], []

                    def frames(count):
                        sizes.append(count)
                        made[0] += count // 160
                        return b"".join(bytes([n % 256]) * 160 for n in range(made[0] - count // 160, made[0]))
                    session.transmitter = types.SimpleNamespace(
                        tx_coded=lambda count, alaw: frames(count), feed_bytes=lambda data: None, pending=lambda: 0,
                        samples=lambda count: modem_dce.G711_LAWS["pcmu"].decode(frames(count)))
                    session.receiver.sends_in_pairs = lambda: True
                    session._ssrc, session._sock, session._guard_frames = 5, Line(session, 200), 0
                    session._stop.wait = lambda seconds: None
                    look = session._only_a_modem
                    look()
                    session._only_a_modem = lambda: (leaves is None or len(session._sock.sent) < leaves) and look()
                    session._send_loop()
                codes = modem_dce.G711_LAWS["pcmu"]
                self.assertEqual([codes.decode(data[12:13]) for data, _ in session._sock.sent],
                                 [codes.decode(bytes([n % 256])) for n in range(200)])
                self.assertIn(320, sizes)
                self.assertEqual(160 in sizes, leaves is not None)

    def test_what_is_sent(self):
        for codec, coded in (("pcmu", False), ("pcma", False), ("pcmu", True)):
            with self.subTest(codec, coded=coded):
                old, none, counts = self.send(False, codec, coded)
                new, looks, counted = self.send(True, codec, coded)
                self.assertEqual(old, new)
                self.assertEqual(counts, counted)
                self.assertEqual((none, looks), (0, 200))
                self.assertGreater(len({data[12:] for data, _ in new}), 30)


if __name__ == "__main__":
    unittest.main()
