"""V.34's frames as G.711 codewords in one step are those of its samples."""
import unittest
from types import SimpleNamespace

import numpy as np

import dsp_native
from g711 import LAWS
from v34_answer_modem import V34AnswerModem
from v34_modem import V34Modem


@unittest.skipIf(dsp_native.load("g711_encode_signal") is None, "the compiled module is not installed")
class CodedTests(unittest.TestCase):
    def test_same_codewords(self):
        rng = np.random.default_rng(1)
        rows = [rng.normal(size=160) * level for level in (3, 900, 9000, 60000)]
        rows.append(np.r_[np.arange(-40, 40) + .5, np.zeros(78), 1e12, -1e12])
        for kind, core in ((V34Modem, "caller"), (V34AnswerModem, "answerer")):
            for alaw in (False, True):
                modem, told, line = kind(), [], iter([row for row in rows for _ in (0, 1)])
                self.assertIsNone(modem.tx_coded(160, alaw))                # V.8 has its own way
                self.assertEqual(modem._t, 0)
                modem._phase, modem._rtp_media_timing = "p2", True
                setattr(modem, core, SimpleNamespace(tx=lambda count: next(line), set_tx_media_deadline=told.append))
                for n, _ in enumerate(rows):
                    modem.set_tx_media_deadline(float(n))
                    samples = modem.tx_samples(160)
                    modem.set_tx_media_deadline(float(n))
                    self.assertEqual(modem.tx_coded(160, alaw), LAWS["pcma" if alaw else "pcmu"].encode(samples))
                self.assertEqual(modem._t, 320 * len(rows))
                self.assertEqual(told, [float(n) for n in range(len(rows)) for _ in (0, 1)])


if __name__ == "__main__":
    unittest.main()
