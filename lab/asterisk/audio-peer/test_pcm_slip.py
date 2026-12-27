"""The network inserted or removed audio: every receiver must find its place again by itself."""
import random
import unittest
from collections import deque

import numpy as np

import v34_rx
from pcm_slip import FrameSlip
import test_v90_analogue_phase4 as phase4
from test_v92_pcm_upstream_rx import profile, wire
from v90_analogue_phase2_rx import V90AnaloguePhase2SignalRx
from v90_cp import parse_cp, build_cp_frame
from v90_digital_phase4 import V90DigitalPhase4Encoder, ri_codewords
from v90_digital_phase4_rx import V90DigitalPhase4Receiver
from v90_upstream_rx import V90UpstreamPhase3Receiver
from v92_pcm_upstream_rx import PcmUpstreamStreamReceiver


def stuffed(count, seed=1):
    """Random bits with HDLC's zero insertion: never six ones in a row."""
    rng, out, ones = random.Random(seed), [], 0
    while len(out) < count:
        bit = rng.getrandbits(1)
        out.append(bit)
        ones = ones + 1 if bit else 0
        if ones == 5:
            out.append(0)
            ones = 0
    return out[:count]


class FrameSlipTests(unittest.TestCase):
    def setUp(self):
        fields = phase4.V90AnaloguePhase4EncoderTests.fields("cp", ack=0)
        self.profile = parse_cp(build_cp_frame(**fields))
        encoder = V90DigitalPhase4Encoder(self.profile, "pcmu")
        self.width = encoder.s + encoder.k
        self.codes = bytes(encoder.encode_bits(stuffed(400 * self.width)))

    def make(self):
        return V90DigitalPhase4Receiver(self.profile, "pcmu")

    def run_line(self, line, hdlc=True):
        slip, receiver, pending = FrameSlip(self.make, hdlc=hdlc), self.make(), deque(line)
        while len(pending) >= 6:
            frame = bytes(pending.popleft() for _ in range(6))
            slip.feed(frame)
            move = slip.look()
            if move is not None:
                for _ in range(move):
                    pending.popleft()
                receiver.discard_frame()
                continue
            try:
                slip.bits(receiver.decode_codewords(frame))
            except ValueError:
                receiver.discard_frame()
                slip.fault()
        return slip.moves

    def test_an_undisturbed_line_is_left_alone(self):
        self.assertEqual(self.run_line(self.codes), [])

    def test_every_displacement_is_found(self):
        cut = 150 * 6
        for lost in range(1, 6):
            with self.subTest(lost=lost):
                # the frame under way at the cut is gone; the next one starts 6 - lost codewords on
                self.assertEqual(self.run_line(self.codes[:cut] + self.codes[cut + lost:]), [6 - lost])

    def test_ten_milliseconds_more_and_less(self):
        cut = 150 * 6
        more = self.codes[:cut] + self.codes[cut - 80:]
        less = self.codes[:cut] + self.codes[cut + 80:]
        self.assertEqual(self.run_line(more), [80 % 6])
        self.assertEqual(self.run_line(less), [-80 % 6])

    def test_a_burst_of_noise_is_not_a_displacement(self):
        noisy = bytearray(self.codes)
        noisy[900:1080] = random.Random(5).randbytes(180)
        self.assertEqual(self.run_line(bytes(noisy)), [])

    def test_noise_that_suits_a_wrong_boundary_once_does_not_move_it(self):
        # With every level in use only V.42's flags show a fault, and noise in the constellation can
        # leave a wrong boundary with fewer faults than the right one, or none, for one span. These moved it.
        fields = phase4.V90AnaloguePhase4EncoderTests.fields("cp", ack=0, drn=16)
        fields.update(selectors=(0,) * 6, tx_masks=(tuple(range(32)),))
        self.profile = parse_cp(build_cp_frame(**fields))
        encoder = V90DigitalPhase4Encoder(self.profile, "pcmu")
        codes = bytes(encoder.encode_bits(stuffed(400 * (encoder.s + encoder.k))))
        for seed, length in ((7, 320), (27, 320), (1190, 320), (1190, 640), (1051, 1280), (1172, 1280)):
            with self.subTest(seed=seed, length=length):
                noisy, rng = bytearray(codes), random.Random(seed)
                for at in range(900, 900 + length):
                    noisy[at] ^= rng.randrange(32)
                self.assertEqual(self.run_line(bytes(noisy)), [])
        cut = 150 * 6
        for lost in range(1, 6):
            with self.subTest(lost=lost):
                self.assertEqual(self.run_line(codes[:cut] + codes[cut + lost:]), [6 - lost])


class UpstreamPcmSlipTests(unittest.TestCase):
    def test_the_twelve_interval_frame_is_found_again_with_both_decoders(self):
        prof = profile("pcmu")
        k = prof.bits_per_frame
        bits = stuffed(400 * k - 400 * k % 8)
        payload = bytes(sum(bits[i + j] << j for j in range(8)) for i in range(0, len(bits), 8))
        line = wire(prof, "pcmu", payload)
        cut = 12 * (48 + 120)
        for mode in ("hard", "viterbi32"):
            for shift in (80, -80):
                with self.subTest(mode=mode, shift=shift):
                    rx = PcmUpstreamStreamReceiver(prof, "pcmu", decoder_mode=mode)
                    rx.slip.hdlc = True
                    moved = line[:cut] + line[cut - shift:]
                    for at in range(0, len(moved), 160):
                        rx.feed(moved[at:at + 160])
                    self.assertEqual(rx.state, rx.DATA, rx.failure)
                    self.assertEqual(rx.delay_steps, [shift % 12])
                    got = rx.take_bits()
                    tail = got[-100 * k:]
                    text = "".join(map(str, bits))
                    self.assertIn("".join(map(str, tail[:80 * k])), text)


class UpstreamAliasTests(unittest.TestCase):
    def test_displacements_are_searched_only_where_none_aliases_within_the_reach(self):
        # A displacement by a whole number of symbols that turns the carrier by whole quarter turns gives
        # the same decisions. Within +/-24 blocks only 3429 baud has none, so only there is a displacement repaired.
        from types import SimpleNamespace
        from pcm_slip import UpstreamSlip
        from v34_tx import CARRIERS
        exact = {2400: 2400.0, 2743: 2400 * 8 / 7, 2800: 2400 * 7 / 6, 3000: 3000.0, 3200: 3200.0, 3429: 2400 * 10 / 7}
        periods = {}
        for baud, carriers in CARRIERS.items():
            for fc in carriers:
                eq = SimpleNamespace(decision_stats=(0.0, 0.0, 0), R=SimpleNamespace(spl=8000 / exact[baud], fc=fc))
                slip = UpstreamSlip(eq)
                periods.setdefault(baud, []).append(slip.alias_blocks)
                self.assertEqual(slip.searchable, baud == 3429, (baud, fc))
                if not slip.searchable:
                    self.assertIsNone(slip._search(1.0))
        self.assertEqual(periods, {2400: [1, 1], 2743: [35, 7], 2800: [5, 3], 3000: [1, 1], 3200: [7, 5],
                                   3429: [49, 49]})


class FrameSyncTests(unittest.TestCase):
    """V.34 data displaced by whole symbols decides as well as before; only the place of the bit inversions tells."""

    LINES = ((21600, 2400, 0), (24000, 2743, 0), (24000, 2743, 1), (24000, 2800, 0), (24000, 2800, 1), (26400, 3000, 0),
             (28800, 3200, 0), (28800, 3200, 1))
    BAUD = {2400: 2400.0, 2743: 2400 * 8 / 7, 2800: 2400 * 7 / 6, 3000: 3000.0, 3200: 3200.0}

    def line(self, rate, baud, carrier, seconds=4):
        """(symbols of random data, a framing that has seen none of them, symbols per block, alias period)."""
        from types import SimpleNamespace
        import pcm_slip
        import v34_data
        from v34_tx import CARRIERS
        tx, rng = v34_data.DataTx(rate, baud), np.random.default_rng(rate + carrier)
        frames = int(seconds * self.BAUD[baud] / (8 * tx.P)) + 1
        symbols = np.concatenate([tx.data_frame(rng.integers(0, 2, tx.bits_per_data_frame).tolist())
                                  for _ in range(frames)])
        alias = pcm_slip.UpstreamSlip.alias_period(8000 / self.BAUD[baud], CARRIERS[baud][carrier])
        detector = SimpleNamespace(P=tx.P, J=tx.J, _inv=v34_data.INVERSION[tx.J], inv_offset=2 * tx.J - 2)
        reach = pcm_slip.UpstreamSlip.REACH + min(pcm_slip.UpstreamSlip.REACH, (alias - 1) // 2)
        return symbols, pcm_slip.FrameSync(detector, alias, reach), self.BAUD[baud] / 100, alias

    @staticmethod
    def hear(framing, symbols, batch=17, first=0):
        """Every displacement ``framing`` finds as it is fed: (blocks, symbols heard by then)."""
        found = []
        for at in range(0, len(symbols) // 2, batch):
            pairs = symbols[2 * at:2 * (at + batch)].reshape(-1, 2)
            framing.detector.heard.extend((first + at + i, *pair) for i, pair in enumerate(pairs))
            move = framing.look()
            if move is not None:
                found.append((move[0], 2 * (at + batch)))
                framing.restart()
        return found

    def test_every_displacement_the_decisions_cannot_see_is_found(self):
        rng = np.random.default_rng(7)
        for rate, baud, carrier in self.LINES:
            symbols, framing, per_block, alias = self.line(rate, baud, carrier)
            every = {35: (-35, 0, 35)}.get(alias, range(-(24 // alias) * alias, 25, alias))
            for sigma in (0.0, 0.3):                    # 0.3: two decisions in a thousand wrong, before the trellis
                for blocks in every:
                    with self.subTest(baud=baud, carrier=carrier, blocks=blocks, sigma=sigma):
                        framing.restart()
                        cut, n = 2 * int(rng.integers(500, 900)), round(blocks * per_block)
                        moved = np.r_[symbols[:cut], symbols[cut - n:]]
                        moved = moved * 1j ** int(rng.integers(4))              # a quarter turn does not matter
                        moved = moved + sigma * (rng.normal(size=len(moved)) + 1j * rng.normal(size=len(moved)))
                        found = self.hear(framing, moved)
                        if not blocks:
                            self.assertEqual(found, [])
                            continue
                        self.assertEqual((found[0][0] - blocks) % 28, 0, found)         # the superframe is 28 blocks
                        self.assertLessEqual(abs(found[0][0]), abs(blocks))
                        self.assertLess((found[0][1] - cut) / (100 * per_block), 1.0)   # seconds

    def test_nothing_is_found_where_nothing_moved(self):
        rng = np.random.default_rng(3)
        noise = lambda n: rng.normal(size=n) + 1j * rng.normal(size=n)
        for rate, baud, carrier in self.LINES:
            symbols, framing, _, _ = self.line(rate, baud, carrier, seconds=8)
            n = len(symbols)
            heard = {'noisy': symbols + .4 * noise(n), 'very noisy': symbols + .6 * noise(n), 'garbage': 12 * noise(n),
                     'silence': np.zeros(n, dtype=complex), 'S': np.tile([9.3 + 9.3j, -9.3 + 9.3j], n // 2),
                     'one point': np.full(n, 5 + 3j)}
            for name, line in heard.items():
                with self.subTest(baud=baud, carrier=carrier, line=name):
                    framing.restart()
                    self.assertEqual(self.hear(framing, line), [])

    def test_missing_intervals_are_not_read_across(self):
        symbols, framing, _, _ = self.line(21600, 2400, 0)
        self.assertEqual(self.hear(framing, symbols[:2000]), [])
        self.assertEqual(self.hear(framing, symbols[2602:], first=1301), [])      # an erased stretch, then in place
        framing.restart()
        rows = [(i, *symbols[2 * i:2 * i + 2]) for i in range(1500) if i % 100]   # and one interval in a hundred
        for at in range(0, len(rows), 40):
            framing.detector.heard.extend(rows[at:at + 40])
            self.assertIsNone(framing.look())

    def test_the_detector_reports_what_it_hears_on_every_path(self):
        import v34_data
        import v34_viterbi
        tx, rng = v34_data.DataTx(21600, 2400), np.random.default_rng(4)
        symbols = np.array(tx.data_frame(rng.integers(0, 2, tx.bits_per_data_frame).tolist()))
        pairs = (symbols + .1 * rng.normal(size=len(symbols))).reshape(-1, 2)
        backends = ['python']
        try:
            import numba  # noqa: F401
            backends.append('numba')
        except ImportError:
            pass
        for backend in backends:
            for block in (1, 5):
                with self.subTest(backend=backend, block=block):
                    detector = v34_viterbi.TrellisDetector(4 * tx.M * 2 ** tx.q, tx.J, tx.P, backend=backend)
                    detector.record_snapshots = False
                    detector.heard = deque()
                    for at in range(0, len(pairs), block):
                        if block == 1:
                            detector.feed(*pairs[at])
                        else:
                            detector.feed_many(pairs[at:at + block])
                    self.assertEqual([row[0] for row in detector.heard], list(range(len(pairs))))
                    self.assertTrue(np.allclose([row[1:] for row in detector.heard], pairs))


class WholeSymbolStepTests(unittest.TestCase):
    """UpstreamSlip at the rates where a network block can be a whole number of symbols."""

    def slip(self, baud=2400.0, fc=1600.0, level=0.0004):
        from types import SimpleNamespace
        import pcm_slip
        import v34_data
        R = v34_rx.Phase3Rx(baud, fc)
        R.lag = R.delay = 0
        R._span, R.taps = 12, np.ones(24)
        eq = v34_rx.SymbolEq(R, 0)
        eq.decision_stats = [0.0, 0.0, 0]
        J, P = v34_data.FRAMING[min(v34_data.FRAMING, key=lambda b: abs(b - baud))]
        detector = SimpleNamespace(P=P, J=J, _inv=v34_data.INVERSION[J], inv_offset=2 * J - 2)
        slip = pcm_slip.UpstreamSlip(eq, detector)
        slip.history.rows.extend((level, 128, eq.tracking_state()) for _ in range(5))
        slip.moved = []
        slip.echo = lambda shift, lo, hi: None
        slip.echo_moved = lambda shift, stream: slip.moved.append((shift, stream))
        slip.echo_reach = slip.REACH
        slip.bad_since = slip.garbage_since = 0
        return slip

    def search(self, slip, fits, live=0.002, limit=0.001, tries=3):
        from unittest import mock
        with mock.patch.object(slip, '_projected', return_value=(slip.eq.tracking_state(), 0.0, 0.0)), \
                mock.patch.object(slip.history, 'limit', return_value=limit), \
                mock.patch.object(slip, '_nmse', side_effect=lambda st, f, v, blocks, n, echo=None: fits(blocks, echo)):
            for _ in range(tries):
                moved = slip._search(live)
                if moved is not None:
                    return moved

    def test_with_a_framing_every_rate_is_searched_one_of_each_class(self):
        from v34_tx import CARRIERS
        exact = {2400: 2400.0, 2743: 2400 * 8 / 7, 2800: 2400 * 7 / 6, 3000: 3000.0, 3200: 3200.0, 3429: 2400 * 10 / 7}
        reach = {(baud, fc): self.slip(exact[baud], fc).reach for baud, fcs in CARRIERS.items() for fc in fcs}
        for (baud, fc), r in reach.items():             # with the framing's, every step within the reach has its place
            slip = self.slip(exact[baud], fc)
            for step in range(-24, 25):
                left = step - ((step + r) % slip.alias_blocks - r)
                self.assertIn(left % 28, [0] if baud == 3429 else slip.framing.blocks % 28, (baud, fc, step))
        self.assertEqual({baud: sorted({r for (b, _), r in reach.items() if b == baud}) for baud in CARRIERS},
                         {2400: [0], 2743: [3, 17], 2800: [1, 2], 3000: [0], 3200: [2, 3], 3429: [24]})
        for (baud, fc), r in reach.items():
            slip = self.slip(exact[baud], fc)
            self.assertTrue(slip.searchable)
            self.assertEqual(slip.framing is None, baud == 3429)

    def test_our_echo_alone_is_found_where_the_stream_kept_its_place(self):
        # A step towards the far end moves our echo and nothing we receive. The canceller took 3 to 5 s to find that
        # under the far signal, and at 2400 baud the retrain came first, three times in one call of the step matrix.
        for baud, fc in ((2400.0, 1600.0), (3200.0, 1920.0), (24000 / 7, 96000 / 49)):
            for target in (2, -2, 9, -19, 24):
                with self.subTest(baud=baud, target=target):
                    slip = self.slip(baud, fc)
                    before = slip.eq.dt, slip.eq.phase
                    moved = self.search(slip, lambda blocks, echo: np.where(
                        (blocks == 0) & (blocks - target == (99 if echo is None else -echo)), 0.0003, 0.002))
                    self.assertEqual((moved['samples'], moved['echo'], moved['echo_samples']), (0, True, 80 * target))
                    self.assertEqual(slip.moved, [(80 * target, False)])
                    self.assertEqual((slip.eq.dt, slip.eq.phase), before)

    def test_a_stream_the_decisions_show_displaced_takes_the_echo_s_step(self):
        # 3200 baud at 1920 Hz: 5 blocks alias. The echo says it was 7, where the decisions alone say 2.
        slip = self.slip(3200.0, 1920.0)
        moved = self.search(slip, lambda blocks, echo: np.where(
            (blocks % 5 == 2) & (7 == (99 if echo is None else echo)), 0.0003, 0.002))
        self.assertEqual((moved['samples'], moved['echo_samples'], slip.moved), (560, 560, [(560, True)]))
        slip = self.slip(3200.0, 1920.0)
        slip.echo_reach = 0                                 # no canceller: the class, and the framing says the rest
        moved = self.search(slip, lambda blocks, echo: np.where(blocks % 5 == 2, 0.0003, 0.002))
        self.assertEqual((moved['samples'], moved['echo'], slip.eq.dt), (160, False, 160.0))

    def test_a_receiver_that_lost_its_place_is_put_back_when_that_is_clearly_nearer(self):
        # The canceller found our echo 3.7 s after it moved: the good state, projected that far, decoded at 0.00038
        # where the line had been at 0.00014 and the receiver was at 0.002.
        for nmse, garbage, found in ((0.00038, True, True), (0.00038, False, False), (0.0006, True, False),
                                     (0.0002, True, True), (0.0002, False, False)):
            with self.subTest(nmse=nmse, garbage=garbage):
                slip = self.slip(level=0.00014)
                slip.garbage_since = 0 if garbage else None
                slip.eq.phase = 0.7
                moved = self.search(slip, lambda blocks, echo: np.full(len(blocks), nmse if echo is None else 0.002),
                                    limit=0.00022)
                self.assertEqual(moved is not None, found)
                if found:
                    self.assertEqual((moved['samples'], moved['echo'], slip.moved), (0, False, []))
                    # Not again from the same state: put back every window, the rate policy would never see one end.
                    slip.bad_since = slip.garbage_since = 0
                    again = lambda blocks, echo: np.full(len(blocks), nmse if echo is None else 0.002)
                    self.assertIsNone(self.search(slip, again, limit=0.00022))
                    slip.history.rows.append((0.00014, 128, dict(slip.eq.tracking_state(), k=9000)))
                    slip.eq.k = 9000
                    self.assertIsNotNone(self.search(slip, again, limit=0.00022))

    def test_a_step_found_in_the_framing_moves_the_reading_and_nothing_else(self):
        from unittest import mock
        slip = self.slip(3000.0, 1800.0)
        eq = slip.eq
        eq.k, eq.dt, eq.phase, eq.freq, eq.vel, eq._grid = 500, 1.5, 0.3, 1e-4, 2e-5, object()
        taps, kept = eq.h.copy(), [dict(row[2]) for row in slip.history.rows]
        with mock.patch.object(slip.framing, 'look', side_effect=[(-3, 600), None]), \
                mock.patch.object(slip.framing, 'restart') as restart:
            moved = slip.after_feed()
            self.assertIsNone(slip.after_feed())
        restart.assert_called_once_with()
        turn = 2 * np.pi * 1800 * -240 / 8000
        self.assertEqual((moved['samples'], moved['framing'], moved['late_symbols']), (-240, True, 600))
        self.assertEqual((eq.k, eq.dt, eq.freq, eq.vel, eq._grid), (500, -238.5, 1e-4, 2e-5, None))
        self.assertAlmostEqual(eq.phase, 0.3 - turn)
        self.assertTrue(np.array_equal(eq.h, taps))
        for row, old in zip(slip.history.rows, kept):
            self.assertAlmostEqual(row[2]['dt'], old['dt'] - 240)
            self.assertAlmostEqual(row[2]['phase'], old['phase'] - turn)

    def watched(self, baud, fc, rate):
        """(slip, engine, state) as an ordinary V.34 data receiver with a canceller has them."""
        from types import SimpleNamespace
        from unittest import mock
        import pcm_slip
        from v34_quality import DataQuality
        bare = self.slip(baud, fc)
        detector = SimpleNamespace(P=bare.framing.detector.P, J=bare.framing.detector.J, _inv=bare.framing.detector._inv,
                                   inv_offset=bare.framing.detector.inv_offset, m4=0, metric_offset=0.0,
                                   h=[0j] * 3, pts=range(100)) if bare.framing is not None else SimpleNamespace(
                                       m4=0, metric_offset=0.0, h=[0j] * 3, pts=range(100))
        engine = SimpleNamespace(_ec=SimpleNamespace(moves=0), rx_t=0, events=[])
        engine._ev = engine.events.append
        state = dict(drx=SimpleNamespace(h=[0j] * 3), vit=None if bare.framing is None else detector,
                     quality=DataQuality(detector, SimpleNamespace(rate=rate, nonlinear=False), baud))
        with mock.patch.object(pcm_slip.UpstreamSlip, 'after_feed', return_value=None):
            pcm_slip.watch_v34_data(engine, state, bare.eq)
        return state['slip'], engine, state

    def test_a_rollback_after_a_step_keeps_the_new_place(self):
        # The states kept for a rollback stayed where the stream had been, so when the canceller found our
        # echo soon after the step, the rollback undid the repair.
        from unittest import mock
        import pcm_slip
        import v34_quality
        symbols, *_ = FrameSyncTests().line(26400, 3000, 0, seconds=8)
        for step in (60, -60):                                      # symbols: 20 ms, 160 samples
            with self.subTest(step=step), mock.patch.dict('os.environ', V34_ECHO_ROLLBACK='1'):
                slip, engine, state = self.watched(3000.0, 1800.0, 26400)
                eq, detector = slip.eq, state['vit']
                slip._search = lambda live: None                    # the decisions show nothing at this rate

                def run(batches, displaced, nmse=0.0004, until=None):
                    for _ in range(batches):
                        for j in range(eq.k, eq.k + 64, 2):
                            detector.heard.append((j // 2, *symbols[j - displaced:j - displaced + 2]))
                        eq.k += 64
                        detector.m4 += 32
                        eq.decision_stats = [eq.decision_stats[0] + 6400 * nmse, eq.decision_stats[1] + 6400,
                                             eq.decision_stats[2] + 64]
                        if until is not None and _ == batches - 1:
                            until()
                        pcm_slip.watch_v34_data(engine, state, eq)
                        v34_quality.observe(engine, state, eq)
                        if displaced and eq.dt:
                            return

                def echo_found():
                    engine._ec.moves += 1
                eq.k = 128                                          # so that a displaced line has a past to read
                run(112, 0)
                self.assertEqual((eq.dt, engine.events), (0, []))
                run(40, step)
                self.assertEqual(eq.dt, step * 8 / 3)
                turn = 2 * np.pi * 1800 * eq.dt / 8000
                run(8, 0, nmse=0.002, until=echo_found)
                self.assertIn('restored', engine.events[-1])
                self.assertEqual((state['rollback'].restores, eq.dt), (1, step * 8 / 3))
                self.assertAlmostEqual(eq.phase, -turn)
                run(80, 0)                                          # and a later one, from states of the new place
                run(8, 0, nmse=0.002, until=echo_found)
                self.assertEqual((state['rollback'].restores, eq.dt), (2, step * 8 / 3))
                self.assertAlmostEqual(eq.phase, -turn)

    def test_the_states_kept_for_a_rollback_go_along_with_a_step_found_in_the_decisions(self):
        from v34_rollback import StateHistory
        baud, fc = 24000 / 7, 96000 / 49
        for blocks in (2, -2, 0):
            with self.subTest(blocks=blocks):
                slip, engine, state = self.watched(baud, fc, 28800)
                eq = slip.eq
                slip.echo = None
                eq.k, slip.bad_since, slip.garbage_since = 5000, 4000, 4000
                slip.history.rows.extend((0.0004, 128, eq.tracking_state()) for _ in range(5))
                kept = state['rollback'] = StateHistory(engine._ec)
                kept.rows.extend((0.0004, 512, dict(eq.tracking_state(), k=k, dt=k / 1000, phase=0.1))
                                 for k in (3000, 4000, 5000, 5100))
                kept.bad, kept.edge = 1, (0.0, 0.0, 0)
                moved = self.search(slip, lambda at, echo: np.where(at == blocks, 0.0003, 0.002))
                self.assertEqual(moved['samples'], 80 * blocks)
                turn = 2 * np.pi * fc * 80 * blocks / 8000
                # the last was taken after the state the receiver went back to: it may hold the start of the step
                want = (3.0, 4.0, 5.0) if blocks else (3.0, 4.0, 5.0, 5.1)
                self.assertEqual([row[2]['dt'] for row in kept.rows], [dt + 80 * blocks for dt in want])
                for row in kept.rows:
                    self.assertAlmostEqual(row[2]['phase'], 0.1 - turn)
                self.assertEqual((kept.bad, kept.edge), (0, None) if blocks else (1, (0.0, 0.0, 0)))


class ReceiverStateTests(unittest.TestCase):
    def test_only_new_symbols_are_descrambled_and_the_bits_are_the_same(self):
        rx = V90UpstreamPhase3Receiver.__new__(V90UpstreamPhase3Receiver)
        idx = np.random.default_rng(2).integers(0, 4, 1500)
        for role in ("call", "answer"):
            rx.role = role
            for at in (400, 412, 413, 414, 900, 1499):
                rx._ja_symbol_cursor = at
                whole = v34_rx._descramble_at(idx, role, at, 2 * (1500 - at), abs_end=400)
                self.assertTrue(np.array_equal(rx._ja_bits(idx, 400), whole), (role, at))

    def test_ri_is_not_tone_b(self):
        ri = ri_codewords(67, "pcmu", duration_symbols=2400)
        import v34_g711
        x = v34_g711.decode(np.frombuffer(bytes(ri), np.uint8), "pcmu").astype(float)
        self.assertEqual(V90AnaloguePhase2SignalRx().feed(x, rx_at=0, expect="tone_b"), [])
        tone = 900 * np.cos(2 * np.pi * 1200 * np.arange(2400) / 8000 + .7)
        found = V90AnaloguePhase2SignalRx().feed(tone, rx_at=0, expect="tone_b")
        self.assertEqual([event.kind for event in found], ["tone_b"])



class V34DataWatchTests(unittest.TestCase):
    """Ordinary V.34 data takes the V.90 upstream's repair (pcm_slip.watch_v34_data); the paired calls are in
    test_delay_steps_paired and v34_step_matrix."""

    class Engine:
        def __init__(self):
            self.events = []

        def _ev(self, text):
            self.events.append(text)

    def watch(self, state, eq, moved=None):
        from types import SimpleNamespace
        from unittest import mock
        import pcm_slip
        engine = self.Engine()
        slip = SimpleNamespace(after_feed=mock.Mock(return_value=moved))
        with mock.patch.object(pcm_slip, "UpstreamSlip", return_value=slip) as made:
            first = pcm_slip.watch_v34_data(engine, state, eq)
            second = pcm_slip.watch_v34_data(engine, state, eq)
        return engine, made, slip, first, second

    def test_a_qualified_unprecoded_receiver_is_watched_by_one_slip(self):
        from types import SimpleNamespace
        eq = SimpleNamespace(decision_stats=[0.0, 0.0, 0])
        state = {"drx": SimpleNamespace(h=[0j, 0j, 0j])}
        engine, made, slip, first, second = self.watch(state, eq)
        made.assert_called_once_with(eq, None)
        self.assertEqual(slip.after_feed.call_count, 2)
        self.assertIsNone(first)
        self.assertEqual(engine.events, [])

    def test_a_repair_is_reported(self):
        from types import SimpleNamespace
        moved = dict(samples=80, symbol=1000, late_symbols=274, nmse=2e-4, nmse_before=2e-3)
        engine, _, _, first, _ = self.watch({"drx": SimpleNamespace(h=[0j] * 3)},
                                            SimpleNamespace(decision_stats=[0.0, 0.0, 0]), moved)
        self.assertIs(first, moved)
        self.assertIn("network delay step of 80 samples", engine.events[0])

    def test_what_was_found_is_said_and_the_line_judged_afresh_where_the_far_end_may_have_moved_too(self):
        from types import SimpleNamespace
        found = dict(symbol=1000, late_symbols=274, nmse=2e-4, nmse_before=2e-3)
        for moved, said, afresh in (
                (dict(samples=80, echo=False), 'network delay step of 80 samples repaired after 274', 0),
                (dict(samples=80, echo=True), 'our echo moved with it', 0),
                (dict(samples=160, echo=False, framing=True), 'network delay step of 160 samples found in the framing', 1),
                (dict(samples=0, echo=True, echo_samples=-160), 'our echo moved by -160 samples', 1),
                (dict(samples=0, echo=False), 'receiver put back where it was 274 symbols ago', 0)):
            with self.subTest(said=said):
                quality = SimpleNamespace(restores=0)
                quality.receiver_restored = lambda stats, q=quality: setattr(q, 'restores', q.restores + 1)
                state = {"drx": SimpleNamespace(h=[0j] * 3), 'quality': quality}
                engine, *_ = self.watch(state, SimpleNamespace(decision_stats=[0.0, 0.0, 0]), dict(found, **moved))
                self.assertIn(said, engine.events[0])
                self.assertEqual(quality.restores, 2 * afresh)                  # ``watch`` calls it twice

    def test_a_window_that_straddles_a_rollback_is_not_judged(self):
        from types import SimpleNamespace
        eq = SimpleNamespace(decision_stats=[1.0, 2.0, 100])
        state = {"drx": SimpleNamespace(h=[0j] * 3), 'quality': SimpleNamespace(restores=0)}
        _, _, slip, _, _ = self.watch(state, eq)
        self.assertFalse(hasattr(slip, 'edge'))
        import pcm_slip
        state['quality'].restores = 1
        eq.decision_stats = [3.0, 5.0, 160]
        pcm_slip.watch_v34_data(self.Engine(), state, eq)
        self.assertEqual(slip.edge, (3.0, 5.0, 160))

    def test_a_precoded_or_untracked_receiver_is_left_alone(self):
        from types import SimpleNamespace
        for state, eq in (({"drx": SimpleNamespace(h=[0.5 + 0j, 0j, 0j])}, SimpleNamespace(decision_stats=[0.0, 0.0, 0])),
                          ({"drx": SimpleNamespace(h=[0j] * 3)}, SimpleNamespace(decision_stats=None))):
            with self.subTest(state=state, eq=eq):
                _, made, slip, first, second = self.watch(state, eq)
                made.assert_not_called()
                self.assertIsNone(state["slip"])
                self.assertIsNone(first)



class V34EchoWithStepTests(unittest.TestCase):
    """The joint search (a step towards us moves our echo too): the correction it adds to the receiver's baseband."""

    def setup(self, d0=800, tx_samples=30000, rx_samples=30000, x0=7341, kept=16613):
        from types import SimpleNamespace
        import v34_echo
        rng = np.random.default_rng(5)
        ec = v34_echo.FarEchoCanceller(taps=64)
        ec.w = rng.normal(0, .2, ec.L)
        ec.d0, ec.enabled = d0, True
        tx = rng.normal(0, 3000, tx_samples)
        ec.push_tx(tx)
        raw = rng.normal(0, 3000, rx_samples)
        ec._rx.append(raw)
        old = np.r_[np.zeros(ec.L + d0), ec._regressors(ec.L + d0, rx_samples - ec.L - d0, d0) @ ec.w]
        engine = SimpleNamespace(_rx=raw - old, _rx_origin=0, rx_t=rx_samples)
        R = v34_rx.Phase3Rx(3429, 1959.2)
        R._pcm_source_offset = x0
        return ec, engine, R, raw, kept

    def test_the_correction_gives_what_cancelling_at_the_moved_place_gives(self):
        import pcm_slip
        ec, engine, R, raw, kept = self.setup()
        x0, R._bb_origin = R._pcm_source_offset, kept
        for shift in (80, -80, 160, -160):
            with self.subTest(shift=shift):
                lo, hi = 400, 1400
                fix = pcm_slip._echo_change(engine, ec, R, shift, lo, hi)
                end = x0 + kept + 4000                      # baseband from the source offset, as the receiver keeps it
                moved = raw[x0:end] - ec._regressors(x0, end - x0, ec.d0 + shift) @ ec.w
                want = v34_rx.Phase3Rx(3429, 1959.2).update_baseband(moved)[kept + lo:kept + hi]
                have = v34_rx.Phase3Rx(3429, 1959.2).update_baseband(engine._rx[x0:end])[kept + lo:kept + hi]
                self.assertLess(np.max(np.abs(have + fix - want)), 1e-9 * np.max(np.abs(fix)))

    def test_a_shift_without_transmit_history_is_rejected_alone(self):
        import pcm_slip
        ec, engine, R, _, kept = self.setup(d0=160, tx_samples=25054)
        R._bb_origin = kept
        self.assertIsNone(pcm_slip._echo_change(engine, ec, R, -640, 100, 1000))     # needs transmit up to 25474
        self.assertIsNotNone(pcm_slip._echo_change(engine, ec, R, 640, 100, 1000))

    def test_a_repair_re_cancels_from_where_the_equalizer_resumes_reading(self):
        # The canceller follows after the equalizer takes the shift: following first re-cancelled from where the old
        # timing read, and a step to earlier audio then read samples still cancelled at the old place.
        from types import SimpleNamespace
        from unittest import mock
        import pcm_slip
        from v34_streaming import update_data_baseband
        for target in (-640, -160, -80, 80, 160):
            with self.subTest(target=target):
                ec, engine, _, raw, _ = self.setup()
                x0 = 7341
                R = v34_rx.Phase3Rx(24000 / 7, 96000 / 49)
                R.lag = R.delay = 0
                R._span, R.taps = 12, np.ones(24)
                held = 320
                engine._rx, engine.rx_t = engine._rx[:-held], engine.rx_t - held
                update_data_baseband(engine, R, x0)
                eq = v34_rx.SymbolEq(R, 0)
                eq._filter_future = 40
                eq.k = eq.available()
                eq.decision_stats = [0.0, 0.0, 0]
                slip = pcm_slip.UpstreamSlip(eq)
                slip.history.rows.extend((0.0004, 128, eq.tracking_state()) for _ in range(5))
                self.assertTrue(slip.searchable)
                state = {}
                slip.echo = lambda shift, lo, hi: np.zeros(hi - lo, dtype=complex)
                slip.echo_moved = lambda shift, stream: pcm_slip._follow(engine, ec, state, eq, shift, stream)
                slip.echo_reach = 8
                slip.bad_since = eq.k - 128
                fits = lambda st, f, v, blocks, n, echo=None: np.where(
                    (blocks * pcm_slip.BLOCK == target) & (blocks == (99 if echo is None else echo)), 0.0, 1.0)
                with mock.patch.object(slip, '_projected', return_value=(eq.tracking_state(), 0.0, 0.0)), \
                        mock.patch.object(slip.history, 'limit', return_value=.001), \
                        mock.patch.object(slip, '_nmse', side_effect=fits):
                    moved = slip._search(1.0)
                self.assertEqual(moved['samples'], target)
                late = raw[engine.rx_t:engine.rx_t + held]
                engine._rx = np.r_[engine._rx, late - ec._regressors(engine.rx_t, held, ec.d0) @ ec.w]
                engine.rx_t += held
                update_data_baseband(engine, R, x0)
                fresh = v34_rx.Phase3Rx(24000 / 7, 96000 / 49).update_baseband(
                    raw[x0:engine.rx_t] - ec._regressors(x0, engine.rx_t - x0, ec.d0) @ ec.w)
                at = int((R.LEAD + eq.k) * R.spl + eq.dt)
                self.assertLess(np.max(np.abs(R._z[at - 15:at + 16] - fresh[at - 15:at + 16])), 1e-6)

    def test_the_joint_search_reaches_the_full_reach_one_ring_per_search(self):
        # The Diamond Mine call (2026-12-16): 190 ms of zeros inserted towards us moved the far signal and our echo by
        # 19 blocks, beyond one ring. Each search screens one ring, nearest first, at the cost of one; a new bad
        # episode starts again from the nearest.
        from unittest import mock
        import pcm_slip
        R = v34_rx.Phase3Rx(24000 / 7, 96000 / 49)
        R.lag = R.delay = 0
        R._span, R.taps = 12, np.ones(24)
        for target in (19, -19, 24, 8, 9, -1):
            with self.subTest(target=target):
                eq = v34_rx.SymbolEq(R, 0)
                eq.decision_stats = [0.0, 0.0, 0]
                slip = pcm_slip.UpstreamSlip(eq)
                slip.echo = lambda shift, lo, hi: None
                slip.echo_moved = lambda shift, stream: None
                slip.echo_reach = slip.REACH
                slip.history.rows.extend((0.0004, 128, eq.tracking_state()) for _ in range(5))
                slip.bad_since = 100
                screened = []

                def fits(st, f, v, blocks, n, echo=None):
                    if echo is None:
                        return np.ones(len(blocks))
                    if n == slip.SCREEN:
                        screened.append(len(set(echo)))
                    return np.where((blocks == target) & (echo == target), 0.0, 1.0)
                with mock.patch.object(slip, '_projected', return_value=(eq.tracking_state(), 0.0, 0.0)), \
                        mock.patch.object(slip.history, 'limit', return_value=.001), \
                        mock.patch.object(slip, '_nmse', side_effect=fits):
                    tries = 0
                    while (moved := slip._search(1.0)) is None:
                        tries += 1
                        self.assertLess(tries, 3)
                self.assertEqual(moved['samples'], target * pcm_slip.BLOCK)
                self.assertTrue(moved['echo'])
                self.assertEqual(tries, (abs(target) - 1) // pcm_slip.ECHO_RING)
                self.assertTrue(all(n <= 2 * pcm_slip.ECHO_RING for n in screened))

    def test_a_fit_must_stand_apart_from_the_next_by_the_line_s_tolerance(self):
        # Level 0.0004, limit 0.001: the runner-up must be above the limit, and above the fit by more than the
        # limit's margin over the level (0.0006): within it the two cannot be told apart (a forward step that only
        # moved our echo leaves every displacement decoding alike, and one dips under the limit by chance). The same
        # rule for the plain search and the joint one.
        from unittest import mock
        import pcm_slip
        R = v34_rx.Phase3Rx(24000 / 7, 96000 / 49)
        R.lag = R.delay = 0
        R._span, R.taps = 12, np.ones(24)
        cases = ((0.0002, 0.0009, False),       # under the limit: two fit
                 (0.0002, 0.0011, True),
                 (0.00095, 0.0011, False),      # over the limit but within the tolerance of the fit
                 (0.0003, 0.0005, False))       # a fit below the level does not lower the bar under the limit
        for joint in (False, True):
            for best, runner_up, found in cases:
                with self.subTest(joint=joint, best=best, runner_up=runner_up):
                    eq = v34_rx.SymbolEq(R, 0)
                    eq.decision_stats = [0.0, 0.0, 0]
                    slip = pcm_slip.UpstreamSlip(eq)
                    slip.history.rows.extend((0.0004, 128, eq.tracking_state()) for _ in range(5))
                    slip.echo = lambda shift, lo, hi: None
                    slip.echo_moved = lambda shift, stream: None
                    slip.echo_reach = slip.REACH
                    slip.bad_since = 100

                    def fits(st, f, v, blocks, n, echo=None):
                        if (echo is not None) != joint:
                            return np.full(len(blocks), 0.01)
                        with_it = blocks == (blocks if echo is None else echo)
                        return np.select([with_it & (blocks == 3), with_it & (blocks == -6)], [best, runner_up], 0.01)
                    with mock.patch.object(slip, '_projected', return_value=(eq.tracking_state(), 0.0, 0.0)), \
                            mock.patch.object(slip.history, 'limit', return_value=.001), \
                            mock.patch.object(slip, '_nmse', side_effect=fits):
                        moved = slip._search(0.01)
                    self.assertEqual(moved is not None, found)
                    if found:
                        self.assertEqual((moved['samples'], moved['echo']), (3 * pcm_slip.BLOCK, joint))

    def test_the_joint_search_s_rings_restart_with_each_bad_stretch(self):
        # One slip through bad, bad, (good), bad, bad, bad, bad: the rings run 8, 16, then from 8 again, 16, 24, 8.
        from unittest import mock
        import pcm_slip
        R = v34_rx.Phase3Rx(24000 / 7, 96000 / 49)
        R.lag = R.delay = 0
        R._span, R.taps = 12, np.ones(24)
        eq = v34_rx.SymbolEq(R, 0)
        eq.decision_stats = [0.0, 0.0, 0]
        slip = pcm_slip.UpstreamSlip(eq)
        slip.history.rows.extend((0.0004, 128, eq.tracking_state()) for _ in range(5))
        slip.echo = lambda shift, lo, hi: None
        slip.echo_moved = lambda shift, stream: None
        slip.echo_reach = slip.REACH
        radii = []

        def fits(st, f, v, blocks, n, echo=None):
            if echo is not None and n == slip.SCREEN:
                radii.append(int(np.max(np.abs(echo))))
            return np.full(len(blocks), 0.01)
        with mock.patch.object(slip, '_projected', return_value=(eq.tracking_state(), 0.0, 0.0)), \
                mock.patch.object(slip.history, 'limit', return_value=.001), \
                mock.patch.object(slip, '_nmse', side_effect=fits):
            for bad_since in (100, 100, 900, 900, 900, 900):
                slip.bad_since = bad_since
                self.assertIsNone(slip._search(0.01))
        self.assertEqual(radii, [8, 16, 8, 16, 24, 8])

    def test_no_correction_without_the_receiver_s_own_samples(self):
        import pcm_slip
        ec, engine, R, _, kept = self.setup()
        R._bb_origin = kept
        engine._rx_origin = R._pcm_source_offset + kept       # trimmed past the window's filter edge
        engine._rx = engine._rx[engine._rx_origin:]
        self.assertIsNone(pcm_slip._echo_change(engine, ec, R, 80, 10, 500))


if __name__ == "__main__":
    unittest.main()
