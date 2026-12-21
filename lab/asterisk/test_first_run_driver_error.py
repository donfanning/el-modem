"""A Linux first run without the serialsim prerequisite explains itself and says how to use TCP or PTY."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from modem_supervisor import Supervisor


class MissingDriverTests(unittest.TestCase):
    def test_start_explains_how_to_choose_tcp_or_pty(self):
        with tempfile.TemporaryDirectory() as root:
            supervisor = Supervisor(root + '/el-modem.toml')
            spec = supervisor.add(serial='driver')
            with mock.patch('modem_supervisor.os.access', return_value=False):
                with self.assertRaises(ValueError) as caught:
                    supervisor.start(spec.id)
            supervisor.close()
        text = str(caught.exception)
        for needle in ('serialsim', 'tcp', 'pty', 'el-modem setup', '--serial-backend tcp'):
            self.assertIn(needle, text)

    def test_missing_driver_is_named_even_when_the_sip_port_is_busy(self):
        import socket
        with tempfile.TemporaryDirectory() as root:
            supervisor = Supervisor(root + '/el-modem.toml')
            spec = supervisor.add(serial='driver')
            busy = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                try:
                    busy.bind((spec.sip_host, spec.sip_port))
                except OSError:
                    pass                                  # already busy: the condition this test wants
                with mock.patch('modem_supervisor.os.access', return_value=False):
                    with self.assertRaises(ValueError) as caught:
                        supervisor.start(spec.id)
            finally:
                busy.close()
                supervisor.close()
        self.assertIn('serialsim', str(caught.exception))

    @unittest.skipUnless(sys.platform.startswith('linux') and not os.access('/dev/ttyPipe', os.R_OK | os.W_OK),
                         'needs Linux without the serialsim prerequisite')
    def test_headless_run_exits_with_the_reason_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ, XDG_CONFIG_HOME=root)
            done = subprocess.run([sys.executable, str(Path(__file__).with_name('el_modem.py')),
                                   '--headless', '--modems', '1'],
                                  env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1)
        self.assertNotIn('Traceback', done.stderr)
        self.assertIn('--serial-backend tcp', done.stderr)
        self.assertIn('no modem workers running', done.stderr)


if __name__ == '__main__':
    unittest.main()
