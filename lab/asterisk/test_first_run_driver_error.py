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


HEADLESS = """
import sys, time
import el_modem, modem_supervisor as s
s.Supervisor.start = lambda self, ident: None
s.Keeper.alive = lambda self: True
def close(self):
    print('closing', flush=True); time.sleep(1); print('closed', flush=True)
s.Supervisor.close = close
s.Supervisor.poll = lambda self: print('running', flush=True)
el_modem.main()
"""


@unittest.skipIf(sys.platform == 'win32', 'signals to one process')
class StopTests(unittest.TestCase):
    def test_a_stop_signal_that_comes_twice_closes_once_and_quietly(self):
        import signal
        for name in ('SIGINT', 'SIGTERM'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                run = subprocess.Popen([sys.executable, '-c', HEADLESS, '--headless', '--serial-backend', 'tcp', '--config',
                                        root + '/config.json'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                self.assertEqual(run.stdout.readline(), 'running\n')
                run.send_signal(getattr(signal, name))
                while run.stdout.readline() != 'closing\n':
                    pass
                run.send_signal(getattr(signal, name))
                said, errors = run.communicate(timeout=30)
                self.assertEqual((said, run.returncode), ('closed\n', 0), errors)
                self.assertNotIn('Traceback', errors)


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
                    mock.patch.dict(os.environ), \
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
        self.assertEqual(field.choices, ('tcp', 'pty', 'rfc2217', 'device', 'driver'))
        self.assertLessEqual(len(field.help), 76)
        wizard.answer('serial.backend', 'rfc2217')
        self.assertTrue(all(len(f.help) <= 76 for f in wizard.fields()), wizard.fields())
        with without_driver():
            self.assertIn('not available here', dict(wizard.options(field)[0])['driver'])
            wizard.answer('serial.backend', 'driver')
            self.assertFalse(wizard.next())
            self.assertIn('pick tcp or pty', wizard.message)
            self.assertLessEqual(len(wizard.message), 76)
        with without_driver(True):
            self.assertNotIn('not available', dict(wizard.options(field)[0])['driver'])
            self.assertTrue(wizard.next())


@unittest.skipUnless(sys.platform.startswith('linux'), 'the driver is for Linux')
class DriverProblemTests(unittest.TestCase):
    """Each step of the way to a working driver has its own reason and remedy."""

    def problem(self, paths=(), group=None, member=False, secure=False, approved=False):
        import glob
        from types import SimpleNamespace as N
        kernel = os.uname().release
        paths = [p.replace('KERNEL', kernel) for p in paths]

        def stat(path, *a, **k):
            if group is None:
                raise FileNotFoundError(path)
            return N(st_gid=0 if group == 'root' else 20)
        import fnmatch
        with mock.patch.object(sys, 'platform', 'linux'), mock.patch('modem_serial.os.stat', stat), \
                mock.patch('modem_serial.glob.glob', lambda pattern: fnmatch.filter(paths, pattern)), \
                mock.patch('modem_serial.os.path.exists', lambda path: path in paths), \
                mock.patch('modem_serial._secure_boot', return_value=secure), \
                mock.patch('modem_serial._key_approved', return_value=approved), \
                mock.patch('pwd.getpwuid', return_value=N(pw_name='don')), \
                mock.patch('grp.getgrgid', return_value=N(gr_name=group, gr_mem=['don'] if member else [])):
            why, remedy = modem_serial.driver_problem()
        self.assertLessEqual(len(f'driver: {why}; until then pick tcp or pty'), 76)
        return why, remedy.replace(kernel, 'KERNEL')

    def test_every_reason(self):
        source, module = '/usr/src/el-modem-serial-1.0.0', '/lib/modules/KERNEL/updates/dkms/serialsim.ko.zst'
        build, ubuntu, debian = '/lib/modules/KERNEL/build', '/var/lib/shim-signed/mok/MOK.der', '/var/lib/dkms/mok.pub'
        for given, why, remedy in (
                (dict(), 'not installed', 'el-modem-serial-dkms'),
                (dict(paths=[source]), 'not built for this kernel', 'linux-headers-KERNEL'),
                (dict(paths=[source, '/usr/bin/dnf']), 'not built for this kernel', 'dnf install kernel-devel-KERNEL'),
                (dict(paths=[source, '/lib/modules/KERNEL', '/lib/modules/99.10.0-1', '/lib/modules/99.9.0-1',
                             '/lib/modules/99.10.0-1/extra/serialsim.ko.xz']), 'newer kernel', 'Restart'),
                (dict(paths=[source, '/lib/modules/KERNEL', '/lib/modules/2.6.0-1',
                             '/lib/modules/2.6.0-1/extra/serialsim.ko.xz']), 'not built for this kernel', 'linux-headers-KERNEL'),
                (dict(paths=[source, build]), 'not built for this kernel', 'dkms autoinstall'),
                (dict(paths=[source, build, module]), 'not loaded', 'modprobe serialsim'),
                (dict(paths=[source, module, ubuntu, debian], secure=True), 'key is not approved', ubuntu),
                (dict(paths=[source, module, debian], secure=True), 'key is not approved', debian),
                (dict(paths=[source, module, debian], secure=True, approved=True), 'not loaded', 'modprobe serialsim'),
                (dict(paths=[source, module], secure=True), 'does not know its key', 'Sign it'),
                (dict(group='root'), 'only root', 'dialout'),
                (dict(group='dialout'), 'not in the group dialout', 'usermod -aG dialout don'),
                (dict(group='dialout', member=True), 'log out and in', 'next login')):
            with self.subTest(given=given):
                found = self.problem(**given)
                self.assertIn(why, found[0])
                self.assertIn(remedy, found[1])

    def test_of_two_keys_the_one_the_driver_is_signed_with_counts(self):
        from types import SimpleNamespace as N
        ubuntu, debian = '/var/lib/shim-signed/mok/MOK.der', '/var/lib/dkms/mok.pub'
        content = {ubuntu: b'0\x82pc Secure Boot Module Signature key', debian: b'0\x82DKMS module signing key'}
        for signer, key in (b'pc Secure Boot Module Signature key\n', ubuntu), (b'DKMS module signing key\n', debian), (b'', ubuntu):
            with mock.patch('modem_serial.os.path.exists', lambda path: path in content), \
                    mock.patch('modem_serial.subprocess.run', return_value=N(stdout=signer)), \
                    mock.patch('builtins.open', lambda path, mode: mock.mock_open(read_data=content[path])()):
                self.assertEqual(modem_serial._signing_key(), key)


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
        for needle in ('Linux serial driver', 'tcp', 'pty', 'el-modem setup', '--serial-backend tcp'):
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
        self.assertIn('Linux serial driver', str(caught.exception))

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
