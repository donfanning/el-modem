"""The worker's one-thread limit must be in place when numpy loads: OpenBLAS never reads it again."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class WorkerBlasThreadsTests(unittest.TestCase):
    def value_when_numpy_loads(self, code):
        env = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'PYTHONPATH')}
        env['PYTHONPATH'] = os.pathsep.join(map(str, (HERE, HERE/'audio-peer', HERE.parents[1]/'packaging')))
        with tempfile.TemporaryDirectory() as root:
            got = subprocess.run([sys.executable, '-c', code, root], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(got.returncode, 0, got.stderr[-2000:])
        return got.stdout.split()[-1]

    WATCH = ('import os,sys\n'
             'class Watch:\n'
             '    def find_spec(self,name,path=None,target=None):\n'
             '        if name=="numpy":\n'
             '            print(os.environ.get("OPENBLAS_NUM_THREADS")); sys.stdout.flush(); os._exit(0)\n'
             'sys.meta_path.insert(0,Watch())\n')

    def test_entry_point_sets_it_before_the_engine_loads(self):
        self.assertEqual(self.value_when_numpy_loads(self.WATCH+'import el_modem, modem_dce\n'), '1')

    def test_worker_sets_it_before_reading_the_configuration_file(self):
        # A value inherited from the user's shell does not reach the worker's engine either.
        code = self.WATCH+(
            'import json\n'
            'from pathlib import Path\n'
            'import el_modem\n'
            'os.environ["OPENBLAS_NUM_THREADS"]="7"\n'
            'root=Path(sys.argv[1]); config=root/"el-modem.toml"\n'
            'config.write_text("schema = 1\\n[[modem]]\\nid = \\"modem-1\\"\\n")\n'
            'job=root/"worker.json"\n'
            'job.write_text(json.dumps(dict(spec=dict(id="modem-1"),directory=str(root),config=str(config))))\n'
            'el_modem.worker(str(job))\n')
        self.assertEqual(self.value_when_numpy_loads(code), '1')


if __name__ == '__main__':
    unittest.main()
