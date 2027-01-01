"""The transmitter of phase 4 goes on where phase 3's would be: a far end keeps the equalizer it trained in phase 3."""
import unittest

import numpy as np

import v34_tx


class ContinuousClock(unittest.TestCase):
    def test_symbols_and_carrier_go_on_over_the_silence(self):
        rng = np.random.default_rng(1)
        for baud, fc in ((2400, 1800), (3200, 1829), (24000 / 7, 1959.1836734693877)):
            for silence in (1, 160, 777, 4800, 12345):
                with self.subTest(baud=baud, silence=silence):
                    first, second = (rng.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], n) for n in (600, 900))
                    now = [0]
                    a = v34_tx.StreamQam(baud, fc, 1000.).follow(lambda: now[0])
                    a.push(first)
                    a.read(960)
                    now[0] = 960 + silence
                    b = v34_tx.StreamQam(baud, fc, 1000.).follow(lambda: now[0], a)
                    b.push(second)
                    got = b.read(1600)
                    # one that never stopped, with nothing between the two but whole symbols
                    gap = np.zeros(int(np.ceil(now[0] * baud / v34_tx.FS - 1e-9)), complex)
                    one = v34_tx.StreamQam(baud, fc, 1000.)
                    one.push(np.r_[gap, second])
                    want = one.read(now[0] + 1600)[now[0]:]
                    np.testing.assert_allclose(got, want, atol=1e-6)

    def test_another_carrier_or_no_start_begins_afresh(self):
        symbols = np.full(400, 1 + 1j)
        plain = v34_tx.StreamQam(3200, 1829, 1000.)
        plain.push(symbols)
        want = plain.read(800)
        never_sent = v34_tx.StreamQam(3200, 1829, 1000.).follow(lambda: 0)
        other = v34_tx.StreamQam(3200, 1920, 1000.).follow(lambda: 0)
        other.push(symbols)
        other.read(160)
        for before in (None, never_sent, other):
            tx = v34_tx.StreamQam(3200, 1829, 1000.).follow(lambda: 333, before)
            tx.push(symbols)
            np.testing.assert_allclose(tx.read(800), want)


if __name__ == "__main__":
    unittest.main()
