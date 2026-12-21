"""The phase-3 S/PP search never starts on a receive backlog (Shurato's fell 6 s behind), and nothing else stops it."""
import unittest
from unittest.mock import patch

import media_time
import v34_call as v
from v34_call import FS


class SearchPacingTests(unittest.TestCase):
    def due(self, c, now, rx_t, arrived):
        """``arrived``: when the packet ending at ``rx_t`` came in (the DCE's anchor for it)."""
        c.rx_t = rx_t
        c._rx_media_anchor = (rx_t, arrived)
        with patch.object(media_time.CLOCK, "now", return_value=now):
            return c._p3_search_due()

    def test_a_search_waits_while_queued_audio_is_taken_in(self):
        c = v.V34Caller()
        self.assertTrue(self.due(c, 100.0, 80000, 100.0))
        # The search took 0.6 s: the packets now in hand arrived up to 0.6 s ago.
        self.assertFalse(self.due(c, 100.6, 80800, 100.1))
        self.assertFalse(self.due(c, 100.61, 82400, 100.3))
        self.assertTrue(self.due(c, 100.62, 84800, 100.6))     # caught up

    def test_a_lasting_change_of_network_delay_does_not_stop_the_search(self):
        # Review: with a lag floor, a 140 ms step blocked every later search. Arrivals move with the delay.
        c = v.V34Caller()
        searched = 0
        for i in range(101):
            arrived = 100 + i * 0.1 + 0.01 * (i % 3) + (0.14 if i else 0)
            searched += self.due(c, arrived + 0.005, 800 * i, arrived)
        self.assertEqual(searched, 101)

    def test_offline_without_a_media_clock_every_interval_searches(self):
        c = v.V34Caller()
        c._rx_media_anchor = None
        for k in range(50):
            c.rx_t = 800 * k
            self.assertTrue(c._p3_search_due())


if __name__ == "__main__":
    unittest.main()
