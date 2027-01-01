"""With our compiled module a modem never loads Numba: that would cost each one a second and 100 MB. Where Numba isn't
installed, a modem with the compiled code switched off (``dsp.compiled`` = 0) still has the pieces Numba would compile."""
import os
import subprocess
import sys
import unittest

import dsp_native

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGING = os.path.join(HERE, '..', '..', '..', 'packaging')

START = """
import os, sys, types
from native_runtime import NATIVE_ENV
os.environ.update(NATIVE_ENV)
import modem_dce
modem_dce._warm_before_media(types.SimpleNamespace(v90_digital_answerer_profile=True, v90_analogue_caller_profile=True,
                                                   v34_preimport=True))
print('loaded:', *sorted({name.split('.')[0] for name in sys.modules} & {'numba', 'llvmlite', 'scipy'}))
"""

# A call between two modems, with Numba out of reach: data both ways, and a new exchange of rates.
CALL = """
import sys
sys.modules['numba'] = None
import unittest
unittest.main('test_v34_native', argv=['', 'NativeReceiverTests.test_new_rates', 'NativeReceiverTests.test_ordinary_data'])
"""

SWITCHED_OFF = """
import os, sys
sys.modules['numba'] = None
from native_runtime import COMPILED_MODES, NATIVE_ENV
os.environ.update(NATIVE_ENV, **dict.fromkeys(COMPILED_MODES, '0'))
import numpy as np
from v34_ans import V34Answerer
from v34_call import V34Caller
rng = np.random.default_rng(1)
ends = [V34Caller(symbol_rates=[3200], data_rate=21600), V34Answerer(symbol_rates=[3200], data_rate=21600)]
line, sent, got = [np.zeros(200), np.zeros(200)], [[], []], [[], []]
for i, end in enumerate(ends):
    end.bit_source = lambda i=i: sent[i].append(int(rng.integers(2))) or sent[i][-1]
    end.bit_sink = got[i].extend
for _ in range(750):
    for i, out in enumerate([end.tx(160) for end in ends]):
        line[1 - i] = np.concatenate([line[1 - i], out])
    for i, end in enumerate(ends):
        end.rx(line[i][:160])
        line[i] = line[i][160:]
for i, end in enumerate(ends):
    assert end._rx_state['vit']._kept is not None and end._p4rcv.eq._own
    assert bytes(got[i][-3000:-1000]) in bytes(sent[1 - i])
"""


# The one switch of the command line that nothing but Numba can do. It was taken, and then did nothing in any call.
REFUSED = """
import sys
sys.modules['numba'] = None
sys.stderr = sys.stdout
import modem_dce
sys.argv = ['modem_dce.py', '--v34-b1-noise-predictive', '--self-test']
try:
    modem_dce.main()
except SystemExit as end:
    print('exit', end.code)
"""


@unittest.skipUnless(dsp_native.load('v34_echo_scores') and os.path.isdir(PACKAGING), 'needs the compiled module')
class WithoutNumbaTests(unittest.TestCase):
    def python(self, script):
        path = [HERE, os.path.dirname(HERE), PACKAGING, os.environ.get('PYTHONPATH', '')]
        run = subprocess.run([sys.executable, '-c', script], env={**os.environ, 'PYTHONPATH': os.pathsep.join(path)},
                             capture_output=True, text=True, timeout=600)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        return run.stdout

    def test_the_start(self):
        self.assertIn('loaded:\n', self.python(START))

    def test_a_call(self):
        self.python(CALL)

    def test_a_call_with_the_compiled_code_switched_off(self):
        self.python(SWITCHED_OFF)

    def test_the_switch_that_needs_numba_is_refused(self):
        said = self.python(REFUSED)
        self.assertIn('needs Numba', said)
        self.assertIn('exit 2', said)


if __name__ == '__main__':
    unittest.main()
