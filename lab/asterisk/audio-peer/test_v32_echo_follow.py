"""The V.32 echo canceller follows a jump of the echo's bulk delay (EchoCanceller.follow).

A packet path moves a far echo in whole packets when a jitter buffer grows or a gap is padded: a lab host 2026-12-02, our
far echo moved 40 ms a few seconds into each retrain, out of the 10 ms the taps cover, and the answerer's second TRN
arrived under it. These drive the canceller with a synthetic echo the way _on_baseband does."""
import random
import unittest

from v32_stream import BAUD, EchoCanceller

FS2 = 2 * BAUD                      # T/2 samples per second


def symbols(rng, n):
    return [complex(rng.choice((-1, 1)), rng.choice((-1, 1))) for _ in range(n)]


class EchoFollowTests(unittest.TestCase):

    def run_canceller(self, jump_at, jump, far_level, seconds=6.0, span=576):
        rng = random.Random(7)
        n = int(seconds * FS2)
        tx = symbols(rng, n)
        far = [far_level * v for v in symbols(rng, n)]
        path = [0.2, 0.5 + 0.1j, 0.15]                  # a short dispersive echo path
        delay0 = 4000
        ec = EchoCanceller()
        ec.configure(delay0 - ec.L // 2)
        residual = []
        moves = []
        for m in range(n):
            ec.push_tx(tx[m])
            d = delay0 + (jump if m >= jump_at else 0)
            echo = sum(h * tx[m - d - k] for k, h in enumerate(path) if m - d - k >= 0)
            u = echo + (far[m] if m > 2 * delay0 else 0)  # the far end starts once the canceller has trained
            e = ec.process(u, m, 0.1 if m < 2 * delay0 else 0.005)
            residual.append(abs(e - (far[m] if m > 2 * delay0 else 0)) ** 2)
            if m % (EchoCanceller.FOLLOW_WINDOW // 2) == 0:
                shift = ec.follow(m, span)
                if shift:
                    moves.append((m, shift))
        return ec, moves, residual

    def test_follows_a_forty_ms_jump_under_the_far_signal(self):
        jump_at, jump = int(3.0 * FS2), int(0.040 * FS2)
        ec, moves, residual = self.run_canceller(jump_at, jump, far_level=3.0)   # echo 14 dB below the far signal
        self.assertEqual(len(moves), 1, moves)
        at, shift = moves[0]
        self.assertEqual(shift, jump)
        self.assertLess(at - jump_at, 0.5 * FS2)        # within half a second
        echo_power = 2 * (0.2 ** 2 + abs(0.5 + 0.1j) ** 2 + 0.15 ** 2)
        tail = residual[-FS2:]
        self.assertLess(sum(tail) / len(tail), 0.1 * echo_power)     # cancelled again, by more than 10 dB

    def test_holds_still_when_the_echo_does_not_move(self):
        _, moves, _ = self.run_canceller(jump_at=10 ** 9, jump=0, far_level=3.0)
        self.assertEqual(moves, [])

    def test_holds_still_with_no_echo_at_all(self):
        rng = random.Random(3)
        ec = EchoCanceller()
        ec.configure(4000)
        far = symbols(rng, 6 * FS2)
        for m in range(len(far)):
            ec.push_tx(complex(rng.choice((-1, 1)), rng.choice((-1, 1))))
            ec.process(far[m], m, 0.005)
            if m % (EchoCanceller.FOLLOW_WINDOW // 2) == 0:
                self.assertEqual(ec.follow(m, 576), 0)


if __name__ == '__main__':
    unittest.main()
