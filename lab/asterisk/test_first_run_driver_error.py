"""A Linux first run without the serialsim prerequisite works over TCP; a modem saved for the driver explains itself."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import modem_serial
from modem_supervisor import Supervisor


def without_driver(present=False):
    return mock.patch('modem_serial.driver_available', return_value=present)


class NewModemTests(unittest.TestCase):
    def test_a_new_modem_uses_the_driver_only_where_it_is(self):
        for platform, present, expected in (('linux', True, 'driver'), ('linux', False, 'tcp'),
                                            ('darwin', False, 'pty'), ('win32', False, 'tcp')):
            with self.subTest(platform=platform, present=present), without_driver(present), \
                    mock.patch.object(sys, 'platform', platform):
                self.assertEqual(modem_serial.new_backend(), expected)

    def test_the_driver_counts_only_if_this_user_may_open_it(self):
        with mock.patch.object(sys, 'platform', 'linux'):
            for allowed in (True, False):
                with mock.patch('modem_serial.os.access', return_value=allowed) as access:
                    self.assertIs(modem_serial.driver_available(), allowed)
                self.assertEqual(access.call_args.args, ('/dev/ttyPipe', os.R_OK | os.W_OK))
        with mock.patch.object(sys, 'platform', 'darwin'), mock.patch('modem_serial.os.access', return_value=True):
            self.assertFalse(modem_serial.driver_available())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'the driver is for Linux')
    def test_the_first_start_makes_a_modem_that_works_here(self):
        import el_modem
        for present, expected in ((True, 'driver'), (False, 'tcp')):
            with self.subTest(present=present), tempfile.TemporaryDirectory() as root, without_driver(present), \
                    mock.patch.object(sys, 'argv', ['el-modem', '--headless', '--config', root + '/config.json']), \
                    mock.patch.object(Supervisor, 'start', side_effect=ValueError('not started: a test')), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    el_modem.main()
                self.assertEqual([m.serial for m in Supervisor(root + '/config.json').specs], [expected])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'the driver is for Linux')
    def test_a_saved_modem_keeps_its_port_type(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, 'el-modem.toml')
            for was, now, kept in ((True, False, 'driver'), (False, True, 'tcp')):
                with without_driver(was):
                    supervisor = Supervisor(path)
                    ident = supervisor.add().id
                    supervisor.close()
                with without_driver(now):
                    supervisor = Supervisor(path)
                    self.assertEqual({s.id: s.serial for s in supervisor.specs}[ident], kept)
                    supervisor.close()
            # A file that names none means the same with and without the driver.
            text = path.read_text()
            path.write_text(text.replace('serial.backend = "tcp"\n', ''))
            self.assertNotEqual(path.read_text(), text)
            for present in (True, False):
                with without_driver(present):
                    supervisor = Supervisor(path)
                    self.assertEqual([s.serial for s in supervisor.specs], ['driver', 'driver'])
                    supervisor.close()


@unittest.skipUnless(sys.platform.startswith('linux'), 'the driver is for Linux')
class WizardTests(unittest.TestCase):
    def wizard(self, present, saved=None):
        import config_file
        import config_schema
        from modem_setup import WIZARD_STEPS, WizardState
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with without_driver(present):
            supervisor = Supervisor(Path(folder.name, 'el-modem.toml'))
            supervisor.add(serial=saved)
            supervisor.close()
            table = config_schema.keys()
            wizard = WizardState(config_file.load(supervisor.toml, table), table, 'modem-1')
        wizard.step = WIZARD_STEPS.index('Port')
        return wizard

    def test_the_port_type_offered_first_works_here(self):
        for present, saved, offered in ((True, None, 'driver'), (False, None, 'tcp'), (False, 'driver', 'tcp'),
                                        (True, 'driver', 'driver'), (False, 'pty', 'pty'), (True, 'tcp', 'tcp')):
            with self.subTest(present=present, saved=saved):
                wizard = self.wizard(present, saved)
                self.assertEqual(wizard.answers['serial.backend'], offered)
                with without_driver(present):
                    self.assertTrue(wizard.next(), wizard.message)

    def test_the_missing_driver_is_last_marked_and_refused(self):
        wizard = self.wizard(False)
        field = wizard.fields()[0]
        self.assertEqual(field.choices, ('tcp', 'pty', 'device', 'driver'))
        self.assertLessEqual(len(field.help), 76)
        with without_driver():
            self.assertIn('not available here', dict(wizard.options(field)[0])['driver'])
            wizard.answer('serial.backend', 'driver')
            self.assertFalse(wizard.next())
            self.assertIn('serialsim', wizard.message)
        with without_driver(True):
            self.assertNotIn('not available', dict(wizard.options(field)[0])['driver'])
            self.assertTrue(wizard.next())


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
                                   '--headless', '--modems', '1', '--serial-backend', 'driver'],
                                  env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1)
        self.assertNotIn('Traceback', done.stderr)
        self.assertIn('--serial-backend tcp', done.stderr)
        self.assertIn('no modem workers running', done.stderr)


if __name__ == '__main__':
    unittest.main()
