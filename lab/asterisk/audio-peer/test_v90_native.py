"""The compiled mappers of V.90 and V.92 (V92_NATIVE=1) give what the Python ones give."""
import copy
import os
import unittest
from unittest import mock

import numpy as np

import dsp_native
import v90_digital_phase4 as down
import v90_digital_phase4_rx as down_rx
import v92_analogue_session
import v92_phase4_controller
import v92_pcm_upstream as pu
from v90_analogue_phase4 import V90AnaloguePhase4Controller
from v90_lapm import V90LapmLink
from v90_media_clock import RtpMediaClock


def both(make):
    made = []
    for switch in "01":
        with mock.patch.dict(os.environ, V92_NATIVE=switch):
            made.append(make())
    assert made[0]._native is None and made[1]._native is not None
    return made


@unittest.skipUnless(dsp_native.load("V90Frames"), "the compiled module is not installed")
class NativeDownstreamTests(unittest.TestCase):
    def profile(self, rng, law):
        maps = [sorted(rng.choice(128, size=int(rng.integers(3, 129)), replace=False).tolist()) for _ in range(6)]
        capacity = int(np.prod([len(m) for m in maps], dtype=object)).bit_length() - 1
        bits = int(rng.integers(max(1, capacity - 4), min(capacity, 39) + 1))
        return dict(kind="cp", codec=law, spectral_sign_bits=0, lookahead=0, rate=(bits + 6) * 8000 / 6,
                    interval_constellations=list(range(6)), codec_constellations=maps)

    def test_same_codewords_and_bits(self):
        rng = np.random.default_rng(90)
        for case in range(60):
            law = ("pcmu", "pcma")[case % 2]
            profile = self.profile(rng, law)
            tx = both(lambda: down.V90DigitalPhase4Encoder(profile, law))
            rx = both(lambda: down_rx.V90DigitalPhase4Receiver(profile, law))
            for _ in range(12):
                bits = rng.integers(0, 2, int(rng.integers(0, 400))).tolist()
                sent = [encoder.encode_bits(bits) for encoder in tx]
                self.assertEqual(*sent)
                self.assertEqual(*((e.gpc.state, e.previous_sign5, list(e._pending_bits)) for e in tx))
                cut = int(rng.integers(0, len(sent[0]) + 1))
                for part in (sent[0][:cut], list(sent[0][cut:])):
                    self.assertEqual(*(receiver.decode_codewords(part) for receiver in rx))

    def test_copies_go_their_own_way(self):
        """A caller tries the start of B1d with copies of its receiver."""
        profile = self.profile(np.random.default_rng(5), "pcmu")
        sent = down.V90DigitalPhase4Encoder(profile, "pcmu").encode_bits([1, 0, 0] * 200)
        said = []
        for receiver in both(lambda: down_rx.V90DigitalPhase4Receiver(profile, "pcmu")):
            other = copy.deepcopy(receiver)
            said.append((other.decode_codewords(sent[:60]), receiver.decode_codewords(sent), other.decode_codewords(sent[60:])))
        self.assertEqual(*said)

    def test_what_is_no_codeword(self):
        rng, refused = np.random.default_rng(91), 0
        for case in range(40):
            law = ("pcmu", "pcma")[case % 2]
            profile = self.profile(rng, law)
            rx = both(lambda: down_rx.V90DigitalPhase4Receiver(profile, law))
            for _ in range(20):
                noise, said = rng.integers(0, 256, 18, dtype=np.uint8).tobytes(), []
                for receiver in rx:
                    try:
                        said.append(receiver.decode_codewords(noise))
                    except ValueError as error:
                        said.append(str(error))
                        receiver.discard_frame()
                self.assertEqual(*said)
                self.assertEqual(*((r._gpc.state, r._previous_sign5) for r in rx))
                refused += isinstance(said[0], str)
        self.assertGreater(refused, 100)

    def test_only_bits(self):
        encoder = both(lambda: down.V90DigitalPhase4Encoder(self.profile(np.random.default_rng(1), "pcmu"), "pcmu"))[1]
        for wrong in ([2], [-1], [0.5], [256], b"\2", np.array([3])):
            with self.assertRaises(ValueError):
                encoder.encode_bits(wrong)
        self.assertEqual(encoder.encode_bits(np.array([1, 0])), b"")
        self.assertEqual(encoder.encode_bits([True, np.int64(0), 1.0]), b"")
        self.assertEqual(list(encoder._pending_bits), [1, 0, 1, 0, 1])


@unittest.skipUnless(dsp_native.load("V90Frames"), "the compiled module is not installed")
class WholePacketTests(unittest.TestCase):
    """The data of a packet goes through in one step: the same as frame by frame."""
    MASKS = (tuple(range(0, 16)), tuple(range(16, 48)), tuple(range(80, 128)))

    def controller(self):
        fields = dict(selectors=(0, 1, 2, 0, 1, 2), tx_masks=self.MASKS, law="pcmu", spectral_sign_bits=0,
                      analog_rate_mask=0x1ff, lookahead=1, gain_q13=0x4000, shape_q6=(0x10, -16, 0x08, -24))
        caller = V90AnaloguePhase4Controller(
            cpt_fields=dict(fields, kind="cpt", drn=7, codec_masks=None, ack=1),
            cp_fields=dict(fields, kind="cp", drn=7, codec_masks=None, ack=0),
            law="pcmu", constellation=4, baud=24000 / 7, carrier=1959.1836734694)
        caller._started, caller._awaiting_trn2d, caller.state = True, False, caller.DATA
        caller._receiver = down_rx.V90DigitalPhase4Receiver(caller.cp_profile, "pcmu")
        caller.lapm, caller.data_fault_hold_frames = V90LapmLink(rate=21600, calling_party=True, detect=False), 30
        return caller

    def call(self, seed, at_once):
        rng, caller, steps = np.random.default_rng(seed), self.controller(), [0]
        rate = int(round(caller.cp_profile["rate"]))
        far = V90LapmLink(rate=rate, calling_party=False, detect=False)
        sender = down.V90DigitalPhase4Encoder(caller.cp_profile, "pcmu")
        size, line, rows, got = sender.s + sender.k, bytearray(), [], bytearray()
        step = caller._frames_of_data

        def counted():
            before = caller._data_frames
            step()
            steps[0] += caller._data_frames > before
        caller._frames_of_data = counted if at_once else lambda: None
        peaks = caller._receiver.peaks()
        for n in range(900):
            if n % 90 == 50:
                far.feed_bytes(rng.bytes(700))
            while len(line) < 200:
                line += bytes(sender.encode_bits(far.read_tx_bits(4 * size)))
            packet = bytearray(line[:160])
            del line[:160]
            fault = rng.integers(0, 120) if n > 60 else 9
            if fault == 0:
                packet[int(rng.integers(0, 160))] ^= 0x55
            elif fault == 1 and seed % 2:
                del packet[:int(rng.integers(1, 6))]
            elif fault == 2:
                packet = bytearray(rng.bytes(160))
            elif fault == 3:
                at = 6 * int(rng.integers(0, 9)) + (-len(caller._downstream_pending)) % 6
                packet[at:at + 36] = peaks[n % 2] * 6
            caller.feed_downstream(packet)
            got += caller.take_received()
            far.feed_line_bits(caller.lapm.read_tx_bits(432))
            slip, receiver = caller._frame_slip, caller._receiver
            rows.append((caller.state, caller._data_frames, caller._r_frames, caller._rd_armed, caller._data_fault_run,
                         list(caller._fault_window), caller._fault_window_sum, len(caller.events), bytes(caller._downstream_pending),
                         receiver._gpc.state, receiver._previous_sign5, slip._ones, slip._faults, slip.waiting, list(slip.recent),
                         list(slip.moves), dict(caller.lapm._v42.stats), caller.lapm.v42_mode, bytes(got)))
        return rows, repr(caller.events), steps[0]

    def test_the_analogue_side_of_v90(self):
        total = 0
        for seed in range(6):
            (old, events, none), (new, now, steps) = self.call(seed, False), self.call(seed, True)
            for n, (one, other) in enumerate(zip(old, new)):
                self.assertEqual(one, other, (seed, n))
            self.assertEqual(events, now)
            self.assertEqual(none, 0)
            self.assertGreater(len(new[-1][-1]), 600)
            total += steps
        self.assertGreater(total, 2000)

    def test_the_analogue_side_of_v92(self):
        for seed in range(8):
            profile = self.controller().cp_profile
            rng, sender = np.random.default_rng(seed), down.V90DigitalPhase4Encoder(profile, "pcmu")
            size = sender.s + sender.k
            bits, ones = [], 0
            while len(bits) < 3000 * size:
                bit = int(rng.integers(0, 2)) if ones < 6 else 0
                ones = ones + 1 if bit else 0
                bits.append(bit)
            for at in rng.integers(0, len(bits), 12 if seed % 2 else 0):         # Astound's fill
                bits[at:at] = [1] * int(rng.integers(size - 2, size + 12)) + [0]
            line = bytearray(sender.encode_bits([1] * (v92_phase4_controller.B1_FRAMES * size) + bits[:3000 * size]))
            if seed % 4 > 1:
                del line[6000:6000 + int(rng.integers(1, 6))]
            line[9000:9003] = b"\x55\x01\xd5"
            said = []
            for at_once in (False, True):
                data, fill = v92_phase4_controller._DownstreamDataRx(profile, "pcmu"), v92_analogue_session.DownstreamMarkFill()
                if not at_once:
                    data._feed_data = lambda: None
                rows, steps = [], 0
                for at in range(0, len(line), 160):
                    data.feed(line[at:at + 160])
                    data.slip.hdlc = True
                    taken = data.take_bits()
                    steps += type(taken) is bytes
                    rows.append((list(taken), list(fill.push(taken, size)), fill._ones, fill.removed, data.slip._ones,
                                 data.slip._faults, data.slip.waiting, list(data.slip.recent), list(data.delay_steps),
                                 data.erased_frames, data.rx._gpc.state, bytes(data.pending)))
                said.append(rows)
            self.assertGreater(steps, 30)
            for n, (one, other) in enumerate(zip(*said)):
                self.assertEqual(one, other, (seed, n))

    def test_the_media_clock(self):
        fitted = 0
        for seed in range(12):
            said = []
            for switch in "01":
                with mock.patch.dict(os.environ, V92_NATIVE=switch):
                    rng, rows = np.random.default_rng(seed), []
                    clock = RtpMediaClock(origin=7.25, media_at=12345, violation_epochs=1 + seed % 3)
                    late = 0.0
                    for n in range(400):
                        if seed % 3 and rng.random() < .01:
                            late = rng.random() * .03
                        deadline = 7.25 + n * .02 * (1.04 if seed == 11 else 1 + 1e-5 * seed) + late + rng.random() * (.0004, .004)[seed % 2]
                        try:
                            clock.observe(160 * n, dict(packet_playout_deadline_monotonic=deadline))
                        except ValueError as error:
                            rows.append(str(error))
                            break
                        rows.append((clock.slope, clock.intercept, clock.last_fit, len(clock.anchors), list(clock.discarded_fits)))
                    fitted += clock.last_fit is not None
                    said.append(rows)
            self.assertEqual(*said)
        self.assertEqual(fitted, 24)


@unittest.skipUnless(dsp_native.load("V92Upstream"), "the compiled module is not installed")
class NativeUpstreamTests(unittest.TestCase):
    def test_same_samples(self):
        rng = np.random.default_rng(92)
        for case in range(60):
            sizes = rng.choice((2, 3, 10, 19, 64), size=rng.integers(1, 7)).tolist()
            levels = tuple(tuple(np.cumsum(rng.integers(1, 6, size=n) * 8.).tolist()) for n in sizes)
            sets = tuple(int(s) for s in rng.integers(0, len(sizes), size=12))
            moduli = tuple(int(rng.integers(max(2, most // 2), most + 1)) if case % 3 else most for most in (
                2 * len(levels[s]) // (2 if i % 4 == 3 else 1) for i, s in enumerate(sets)))
            taps = [tuple((rng.normal(size=int(n)) * .1).tolist()) for n in rng.choice((0, 1, 5, 40), size=4)]
            prof = pu.PcmUpstreamProfile(levels, sets, moduli, trellis=case % 3, gain=float(rng.uniform(.5, 2)),
                                         precoder_z1=taps[0], precoder_p1=taps[1], prefilter_z2=(1., *taps[2]),
                                         prefilter_p2=taps[3])
            python, native = both(lambda: pu.PcmUpstreamTransmitter(prof))
            for turn in range(6):
                bits = rng.integers(0, 2, prof.bits_per_frame * int(rng.integers(1, 8))).tolist()
                self.assertEqual(python.encode_frames(bits), native.encode_frames(bits))
                if turn == 3:                           # RM keeps the same precoder and trellis going
                    rm = pu.rm_intervals(moduli)
                    self.assertEqual(python.encode_intervals(rm), native.encode_intervals(rm))
                for name in ("_u", "_x", "_v", "_sign"):
                    self.assertEqual(getattr(python, name), getattr(native, name))
                self.assertEqual(python.conv.d, native.conv.d)

    def test_sums_round_the_same_on_every_python(self):
        prof = pu.PcmUpstreamProfile(((1., 2.),), (0,) * 12, (4, 4, 4, 2, 1, 4, 4, 2, 4, 4, 4, 2),
                                     precoder_z1=(4., -2. ** -52, 2.))
        python, native = both(lambda: pu.PcmUpstreamTransmitter(prof))
        bits = [(at + 1) % 2 for at in range(4 * prof.bits_per_frame)]
        self.assertEqual(python.encode_frames(bits), native.encode_frames(bits))

    def test_part_of_a_frame(self):
        prof = pu.PcmUpstreamProfile(((8., 16.),), (0,) * 12, (4, 4, 4, 2) * 3)
        for tx in both(lambda: pu.PcmUpstreamTransmitter(prof)):
            with self.assertRaisesRegex(ValueError, "a data frame carries"):
                tx.encode_frames([0] * (prof.bits_per_frame - 1))


if __name__ == "__main__":
    unittest.main()
