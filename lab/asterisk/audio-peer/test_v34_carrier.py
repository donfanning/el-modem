"""Receiver-owned V.34 data-mode carrier presence (v34_carrier).

Party Bowl 2026-12-11 (9c1bcfee): 3 s into data the peer's signal fell to digital silence (-99 dBm0) while RTP kept
flowing; the modem decoded "data" for 10.7 s until the far end hung up."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from v34_carrier import CarrierWatch


def block(level, n=160, rng=np.random.default_rng(1)):
    return rng.normal(0, level, n)


class CarrierWatchUnitTests(unittest.TestCase):
    def watch(self, **kw):
        args = dict(rtd_samples=5000, held_out_nmse=0.00025, path_max_gap_samples=lambda: 368,
                    reference_level=3000.0 ** 2)
        args.update(kw)
        return CarrierWatch(**args)

    def test_steady_data_never_lost(self):
        w = self.watch()
        self.assertFalse(any(w.feed(block(3000)) for _ in range(2000)))

    def test_silence_is_lost_after_rtd_plus_path_gap(self):
        w = self.watch()
        for _ in range(100):
            w.feed(block(3000))
        fed = 0
        while not w.feed(np.zeros(160)):
            fed += 160
        self.assertEqual(w.lost_evidence['hold_samples'], 5000 + 368 + 160)
        self.assertGreater(fed + 160, 5528)
        self.assertLessEqual(fed, 5528 + 160)

    def test_comfort_noise_far_below_the_data_level_is_lost(self):
        w = self.watch()
        for _ in range(100):
            w.feed(block(3000))
        self.assertTrue(any(w.feed(block(30)) for _ in range(40)))      # 40 dB down: below the 18 dB slicer

    def test_a_level_drop_within_half_the_snr_is_still_present(self):
        w = self.watch()
        for _ in range(100):
            w.feed(block(3000))
        self.assertFalse(any(w.feed(block(3000 / 5)) for _ in range(500)))  # 14 dB down, SNR/2 = 18 dB

    def test_recovered_dropout_lengthens_the_hold(self):
        w = self.watch()
        for _ in range(50):
            w.feed(block(3000))
        for _ in range(20):                                   # 3200 samples: shorter than the 5368 hold
            self.assertFalse(w.feed(np.zeros(160)))
        w.feed(block(3000))
        self.assertEqual(w.longest_recovered, 3200)
        self.assertEqual(w.hold_samples(), 5000 + 368 + 2 * 3200)

    def test_a_peer_retrain_silence_is_never_judged_lost_on_a_short_path(self):
        w = self.watch(rtd_samples=0, path_max_gap_samples=None)
        for _ in range(50):
            w.feed(block(3000))
        self.assertFalse(any(w.feed(np.zeros(80)) for _ in range(7)))     # 70 ms, in 10 ms blocks
        self.assertFalse(w.feed(block(3000)))                             # then its tone

    def test_silence_from_the_very_first_data_block_is_lost(self):
        """Codex 1244: a level taken from the first data block would be 0 here and the watch could never fire."""
        w = self.watch()
        fed = 0
        while not w.feed(np.zeros(160)):
            fed += 160
            self.assertLess(fed, 20000)
        self.assertEqual(w.lost_evidence['hold_samples'], 5000 + 368 + 160)

    def test_without_the_e_b1_reference_the_watch_stays_unarmed(self):
        w = self.watch(reference_level=None)
        self.assertFalse(w.active)
        self.assertFalse(any(w.feed(x) for x in [block(3000)] + [np.zeros(160)] * 1000))

    def test_without_a_b1_measurement_the_watch_is_inactive(self):
        w = self.watch(held_out_nmse=None)
        self.assertFalse(any(w.feed(np.zeros(160)) for _ in range(1000)))
        self.assertFalse(w.active)


def pcm(x):
    return np.clip(np.rint(x), -32768, 32767).astype('<i2').tobytes()


class PairedCarrierTests(unittest.TestCase):
    def run_pair(self, silence_side, silence_blocks, gap_measured=None, from_first_data=False):
        from call_measurements import CallMeasurements
        from v34_answer_modem import V34AnswerModem
        from v34_modem import V34Modem
        with patch.dict(os.environ, {'V34_CALLER_RETRAIN': '1', 'V34_ANSWERER_RETRAIN': '1'}):
            caller, answerer = V34Modem(data_rate=33600), V34AnswerModem(data_rate=33600)
            for m in (caller, answerer):
                m.call_measurements = CallMeasurements()
                if gap_measured is not None:
                    m.call_measurements.max_gap = gap_measured
            up = bytes((73 * i + 19) & 255 for i in range(4096))
            got_up, started, silent_from = bytearray(), set(), None
            for step in range(40 * 50):
                ctx, atx = caller.tx_samples(160), answerer.tx_samples(160)
                if silent_from is not None and 0 <= step - silent_from < silence_blocks:
                    if silence_side == 'answerer':
                        atx = np.zeros(160)
                    else:
                        ctx = np.zeros(160)
                got_up.extend(answerer.feed_pcm(pcm(ctx)))
                caller.feed_pcm(pcm(atx))
                for name, m, calling in (('c', caller, True), ('a', answerer, False)):
                    if m.connected and name not in started:
                        started.add(name)
                        m.start_v42(calling, rate=m.bit_rate, frame_size=128, detect=False)
                victim = caller.caller if silence_side == 'answerer' else answerer.answerer
                if from_first_data:
                    if silent_from is None and getattr(victim, '_rx_state', None) is not None:
                        silent_from = step + 1                  # the receiver's first data block onward
                elif silent_from is None and caller.v42_mode == answerer.v42_mode == 'lapm':
                    caller.feed_bytes(up)
                    silent_from = step + 25                     # half a second of data first
                if silent_from is not None and step > silent_from + silence_blocks + 100:
                    break
            return caller, answerer, bytes(got_up), up

    def test_peer_falling_silent_is_detected_by_the_caller_and_retrained(self):
        caller, answerer, _, _ = self.run_pair('answerer', silence_blocks=30 * 50)
        lost = [e for e in caller.events if 'peer carrier lost' in str(e)]
        self.assertTrue(lost, caller.events[-10:])
        self.assertTrue(any('carrier stream lost: retrain' in str(e) for e in caller.events), caller.events[-10:])

    def test_peer_falling_silent_is_detected_by_the_answerer_and_retrained(self):
        caller, answerer, _, _ = self.run_pair('caller', silence_blocks=30 * 50)
        self.assertTrue(any('peer carrier lost' in str(e) for e in answerer.events), answerer.events[-10:])
        self.assertTrue(any('peer carrier lost: retrain' in str(e) for e in answerer.events), answerer.events[-10:])

    def test_silence_from_the_first_data_block_is_detected_in_both_roles(self):
        for side, wrapper in (('answerer', 'caller'), ('caller', 'answerer')):
            with self.subTest(silent=side):
                caller, answerer, _, _ = self.run_pair(side, silence_blocks=30 * 50, from_first_data=True)
                detector = caller if wrapper == 'caller' else answerer
                self.assertTrue(any('peer carrier lost' in str(e) for e in detector.events), detector.events[-10:])

    def test_measured_path_gap_is_ridden_out_not_declared_lost(self):
        """A dropout no longer than the path's measured gap is a recovered dropout, not a loss (and it lengthens the
        hold). Whether the data receiver itself rides out raw zeros is outside this watch (the DCE conceals loss)."""
        caller, answerer, _, _ = self.run_pair('caller', silence_blocks=3, gap_measured=0.08)   # 3 packets: 80 ms gap
        self.assertFalse(any('peer carrier lost' in str(e) for e in caller.events + answerer.events))
        w = answerer.answerer._carrier_watch
        self.assertGreaterEqual(w.longest_recovered, 3 * 160)
        self.assertGreaterEqual(w.hold_samples(), 640 + 2 * 3 * 160)

if __name__ == '__main__':
    unittest.main()
