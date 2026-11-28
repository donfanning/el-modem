"""V.32 start-up must not depend on how loud the far end arrives.

Found with the line simulator (ITU-T V.56bis): the ordinary 6 dB trunk of combination 1c stopped our caller
from ever seeing the answerer's second transmission (its reference power stayed at a fixed start-up value when
the answerer's TRN was under 3000 symbols), and on the harsher lines neither side heard the other's tones (fixed
amplitude thresholds of about -35 dBm0 per tone). Each direction is attenuated here on its own."""
import struct
import unittest
from collections import deque

from v32_answer import V32Answerer
from v32_stream import V32Modem, TONE_FLOOR_1, TONE_FLOOR_2, SIGNAL_FLOOR_DBM0


class LossyPair:
    def __init__(self, to_caller_db=0.0, to_answerer_db=0.0):
        self.c = V32Modem(use_v8=False, echo=False)
        self.a = V32Answerer(use_v8=False, echo=False)
        self.gc = 10 ** (-to_caller_db / 20)
        self.ga = 10 ** (-to_answerer_db / 20)
        self.to_c = deque([0] * 320)
        self.to_a = deque([0] * 320)

    def step(self):
        self.to_a.extend(round(v * self.ga) for v in self.c.tx_samples(160))
        self.to_c.extend(round(v * self.gc) for v in self.a.tx_samples(160))
        self.c.feed_pcm(struct.pack('<160h', *(self.to_c.popleft() for _ in range(160))))
        self.a.feed_pcm(struct.pack('<160h', *(self.to_a.popleft() for _ in range(160))))

    def connect(self, limit=1500):
        for _ in range(limit):
            self.step()
            if all(m.state == 'data' and m.connected for m in (self.c, self.a)):
                return True
            if 'failed' in (self.c.state, self.a.state):
                return False
        return False


class LevelIndependenceTests(unittest.TestCase):
    def test_caller_connects_with_the_answerer_up_to_25_db_down(self):
        for db in (6.0, 12.0, 25.0):
            p = LossyPair(to_caller_db=db)
            self.assertTrue(p.connect(), (db, p.c.state, p.a.state))
            self.assertEqual(p.c.bit_rate, 14400, db)

    def test_answerer_connects_with_the_caller_up_to_25_db_down(self):
        for db in (6.0, 12.0, 25.0):
            p = LossyPair(to_answerer_db=db)
            self.assertTrue(p.connect(), (db, p.c.state, p.a.state))
            self.assertEqual(p.a.bit_rate, 14400, db)

    def test_reference_power_comes_from_the_training_actually_received(self):
        p = LossyPair(to_caller_db=12.0)
        self.assertTrue(p.connect())
        quiet = LossyPair(to_caller_db=0.0)
        self.assertTrue(quiet.connect())
        # 12 dB down in amplitude is ~16x less power: the reference follows the far end, it is not fixed
        ratio = quiet.c._ref_power / p.c._ref_power
        self.assertGreater(ratio, 8.0)
        self.assertLess(ratio, 32.0)

    def test_tone_floors_sit_at_the_detector_off_level(self):
        # a single tone at the floor and each of two equal tones at it total SIGNAL_FLOOR_DBM0
        self.assertAlmostEqual(TONE_FLOOR_2 / TONE_FLOOR_1, 10 ** (-3.0103 / 20), places=3)
        self.assertLess(SIGNAL_FLOOR_DBM0, -43.0)


if __name__ == '__main__':
    unittest.main()
