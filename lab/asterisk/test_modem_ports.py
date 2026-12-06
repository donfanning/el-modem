"""Phase S5: a new modem's COM port as a transaction over the driver installer (plan 12.6), with a fake installer."""
import os
import tempfile
import threading
import unittest
from pathlib import Path

import config_file
import modem_ports
from modem_ports import ERROR_CANCELLED, Driver, PortError, add_modem, remove_port_of
from modem_supervisor import Supervisor


class FakeInstaller:
    """elmodem-drvinst as the setup sees it: status JSON, and add-port / remove-port behind 'elevation'."""

    def __init__(self, ports=(), answer=0, fail_add=False):
        self.ports = [dict(p) for p in ports]
        self.answer, self.fail_add = answer, fail_add
        self.calls = []
        self.lock = threading.Lock()

    def status(self):
        return dict(installed=True, ports=[dict(p) for p in self.ports])

    def elevate(self, path, args):
        with self.lock:
            self.calls.append(list(args))
            if self.answer:
                return self.answer
            if args[0] == 'add-port':
                if self.fail_add:
                    return 1
                taken = {p['pipe'] for p in self.ports}
                n = 1
                while ('ElModemSerial' if n == 1 else f'ElModemSerial{n}') in taken:
                    n += 1
                pipe = 'ElModemSerial' if n == 1 else f'ElModemSerial{n}'
                self.ports.append(dict(instance_id=f'ROOT\\PORTS\\{n:04}', port=f'COM{n + 2}', pipe=pipe,
                                       present=True, started=True, problem=0))
                return 0
            if args[0] == 'remove-port':
                pipe = args[2]
                self.ports = [p for p in self.ports if p['pipe'].lower() != pipe.lower()]
                return 0
        return 2

    def driver(self):
        d = Driver(path='C:/fake/elmodem-drvinst.exe', elevate=self.elevate)
        d.status = self.status
        return d


def port(n, pipe):
    return dict(instance_id=f'ROOT\\PORTS\\{n:04}', port=f'COM{n + 2}', pipe=pipe, present=True, started=True,
                problem=0)


class PortTransactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.supervisor = Supervisor(Path(self.tmp.name) / 'el-modem.toml')
        self.first = self.supervisor.add(serial='tcp')

    def pipe_modem(self, pipe):
        spec = self.supervisor.add(serial='tcp')
        self.supervisor.configure(spec, dict(serial='pipe', serial_device=pipe))
        return spec

    def test_a_free_existing_port_is_used_without_a_prompt(self):
        self.pipe_modem('ElModemSerial')
        fake = FakeInstaller([port(1, 'ElModemSerial'), port(2, 'ElModemSerial2')])
        spec, notes = add_modem(self.supervisor, driver=fake.driver())
        self.assertEqual(fake.calls, [])
        self.assertEqual((spec.serial, spec.serial_device), ('pipe', 'ElModemSerial2'))
        self.assertIn('COM4 (pipe ElModemSerial2)', notes)

    def test_no_free_port_creates_one_and_the_modem_gets_it(self):
        self.pipe_modem('ElModemSerial')
        fake = FakeInstaller([port(1, 'ElModemSerial')])
        spec, notes = add_modem(self.supervisor, driver=fake.driver())
        self.assertEqual(fake.calls, [['add-port']])
        self.assertEqual(spec.serial_device, 'ElModemSerial2')
        self.assertTrue(any('created' in n for n in notes))
        block = next(m for m in config_file.load(self.supervisor.toml).modems if m.id == spec.id)
        self.assertEqual(block.profiles[0].values['serial.device'], 'ElModemSerial2')

    def test_a_cancelled_prompt_changes_nothing(self):
        before = self.supervisor.toml.read_bytes()
        fake = FakeInstaller([], answer=ERROR_CANCELLED)
        with self.assertRaisesRegex(PortError, 'cancelled'):
            add_modem(self.supervisor, driver=fake.driver())
        self.assertEqual(self.supervisor.toml.read_bytes(), before)
        self.assertEqual(len(self.supervisor.specs), 1)

    def test_a_failed_add_port_changes_nothing(self):
        fake = FakeInstaller([], fail_add=True)
        with self.assertRaisesRegex(PortError, 'could not create'):
            add_modem(self.supervisor, driver=fake.driver())
        self.assertEqual(len(self.supervisor.specs), 1)

    def test_a_failure_after_creating_removes_exactly_that_port(self):
        self.pipe_modem('ElModemSerial')
        fake = FakeInstaller([port(1, 'ElModemSerial'), port(7, 'ElModemSerial7')])
        fake.ports[1]['present'] = False            # not a free port (absent), so a new one is created
        original = self.supervisor.add

        def broken(*args, **kwargs):
            raise ValueError('disk full')
        self.supervisor.add = broken
        try:
            with self.assertRaises(ValueError):
                add_modem(self.supervisor, driver=fake.driver())
        finally:
            self.supervisor.add = original
        created = [c for c in fake.calls if c[0] == 'remove-port']
        self.assertEqual(created, [['remove-port', '--pipe', 'ElModemSerial2']])
        self.assertEqual(sorted(p['pipe'] for p in fake.ports), ['ElModemSerial', 'ElModemSerial7'])

    def test_like_copies_the_setup_onto_the_new_port(self):
        source = self.pipe_modem('ElModemSerial')
        fake = FakeInstaller([port(1, 'ElModemSerial')])
        spec, notes = add_modem(self.supervisor, like=source.id, driver=fake.driver())
        self.assertEqual((spec.serial, spec.serial_device), ('pipe', 'ElModemSerial2'))

    def test_two_setups_at_once_take_different_ports(self):
        self.pipe_modem('ElModemSerial')
        fake = FakeInstaller([port(1, 'ElModemSerial')])
        results, errors = [], []

        def add():
            try:
                supervisor = Supervisor(self.supervisor.toml)          # a second setup process
                results.append(add_modem(supervisor, driver=fake.driver())[0].serial_device)
            except Exception as exc:                                   # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=add) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(sorted(results), ['ElModemSerial2', 'ElModemSerial3'])

    def test_remove_port_of_a_modem(self):
        spec = self.pipe_modem('ElModemSerial2')
        fake = FakeInstaller([port(1, 'ElModemSerial'), port(2, 'ElModemSerial2')])
        remove_port_of(self.supervisor, spec.id, driver=fake.driver())
        self.assertEqual(fake.calls, [['remove-port', '--pipe', 'ElModemSerial2']])
        with self.assertRaisesRegex(PortError, 'no driver port'):
            remove_port_of(self.supervisor, self.first.id, driver=fake.driver())


class DriverLocationTests(unittest.TestCase):
    def test_the_driver_packages_own_folder_is_searched(self):
        # Found installing on a lab host: the driver package installs to "El-Modem Virtual COM Driver", which setup
        # never looked in (the VM test had put elmodem-drvinst beside el-modem.exe), so add said "not installed".
        from unittest import mock
        import modem_ports
        with tempfile.TemporaryDirectory() as root:
            tool = Path(root) / modem_ports.DRIVER_FOLDER / 'elmodem-drvinst.exe'
            tool.parent.mkdir()
            tool.write_bytes(b'')
            with mock.patch.dict(os.environ, {'ProgramFiles': root}, clear=False), \
                    mock.patch.object(modem_ports, 'driver_install_folder', return_value=None):
                os.environ.pop('EL_MODEM_DRVINST', None)
                self.assertEqual(modem_ports.drvinst_path(), tool)
            chosen = Path(root) / 'elsewhere'
            chosen.mkdir()
            (chosen / 'elmodem-drvinst.exe').write_bytes(b'')
            with mock.patch.object(modem_ports, 'driver_install_folder', return_value=chosen):
                self.assertEqual(modem_ports.drvinst_path(), chosen / 'elmodem-drvinst.exe')

    def test_the_app_id_matches_the_driver_installer(self):
        import modem_ports
        path = Path(__file__).resolve().parents[2] / 'packaging' / 'windows-driver' / 'el-modem-driver.iss'
        if not path.exists():
            self.skipTest('this branch does not build the driver package')
        iss = path.read_text()
        self.assertIn('AppId={' + modem_ports.DRIVER_APP_ID, iss)
        self.assertIn('DefaultDirName={autopf}\\' + modem_ports.DRIVER_FOLDER, iss)


class PortChoiceTests(unittest.TestCase):
    def test_pipe_lists_free_el_modem_ports_by_com_name(self):
        from modem_ports import port_choices, _norm
        fake = FakeInstaller([port(1, 'ElModemSerial'), port(2, 'ElModemSerial2'),
                              dict(port(3, 'ElModemSerial3'), present=False)])
        options = port_choices('pipe', used={_norm('ElModemSerial')}, driver=fake.driver())
        self.assertEqual(options, [('ElModemSerial2', 'COM4  El-Modem port')])

    def test_com_lists_other_serial_ports_only(self):
        from modem_ports import port_choices
        fake = FakeInstaller([port(1, 'ElModemSerial')])                 # COM3 is El-Modem's
        options = port_choices('com', used={'com7'}, driver=fake.driver(),
                               com_ports={'COM3': '\\Device\\ElModem0', 'COM1': '\\Device\\Serial0',
                                          'COM7': '\\Device\\VCP0', 'COM10': '\\Device\\VCP1'})
        self.assertEqual([v for v, _ in options], ['COM1', 'COM10'])

    def test_the_current_port_stays_pickable(self):
        from modem_ports import port_choices
        fake = FakeInstaller([])
        options = port_choices('com', current='COM9', driver=fake.driver(), com_ports={})
        self.assertEqual(options, [('COM9', 'COM9  (not found now)')])
        self.assertIsNone(port_choices('tcp', driver=fake.driver()))

    def test_device_lists_ttys(self):
        from modem_ports import port_choices
        self.assertEqual(port_choices('device', devices=['/dev/ttyUSB0'], driver=FakeInstaller().driver()),
                         [('/dev/ttyUSB0', '/dev/ttyUSB0')])


class SetupCommandTests(unittest.TestCase):
    def test_config_works_before_or_after_add_and_remove(self):
        # Found in the S5 VM run: `setup --config F add` fell through to the editor's parser and
        # `setup add --config F` was refused, so add/remove could not reach a file outside the default path.
        from unittest import mock
        import modem_setup
        with tempfile.TemporaryDirectory() as root:
            toml = Path(root) / 'el-modem.toml'
            first = Supervisor(toml)
            first.add(serial='tcp')
            first.close()
            with mock.patch('sys.platform', 'linux'):
                self.assertEqual(modem_setup.main(['--config', str(toml), 'add']), 0)
                self.assertEqual(modem_setup.main(['add', '--config', str(toml)]), 0)
                self.assertEqual(modem_setup.main(['remove', 'modem-3', f'--config={toml}']), 0)
            modems = config_file.load(toml).modems
            self.assertEqual([m.id for m in modems if not m.removed], ['modem-1', 'modem-2'])
            self.assertEqual(len(modems), 3, 'a removed modem keeps its block')

    def com_setup(self, root):
        toml = Path(root) / 'el-modem.toml'
        first = Supervisor(toml)
        spec = first.add(serial='tcp')
        first.configure(spec, dict(serial='com', serial_device='COM7'))
        first.close()
        return toml

    def test_add_like_a_com_modem_takes_the_next_free_serial_port(self):
        # Found by Don: `add --like` copied modem-1's COM port, so the new modem collided with it.
        from unittest import mock
        import modem_setup
        with tempfile.TemporaryDirectory() as root:
            toml = self.com_setup(root)
            with mock.patch('sys.platform', 'linux'), \
                    mock.patch('modem_ports.port_choices', return_value=[('COM8', 'COM8  x')]) as probe:
                self.assertEqual(modem_setup.main(['--config', str(toml), 'add', '--like', 'modem-1']), 0)
            self.assertEqual(probe.call_args.kwargs['used'], {'com7'})
            values = config_file.load(toml).modems[1].profiles[0].values
            self.assertEqual((values['serial.backend'], values['serial.device']), ('com', 'COM8'))

    def test_add_like_a_com_modem_with_no_free_port_says_so(self):
        from unittest import mock
        import io, contextlib, modem_setup
        with tempfile.TemporaryDirectory() as root:
            toml = self.com_setup(root)
            err = io.StringIO()
            with mock.patch('sys.platform', 'linux'), mock.patch('modem_ports.port_choices', return_value=[]), \
                    contextlib.redirect_stderr(err):
                self.assertEqual(modem_setup.main(['--config', str(toml), 'add', '--like', 'modem-1']), 1)
            self.assertIn('no free serial port', err.getvalue())
            self.assertEqual(len(config_file.load(toml).modems), 1)

    def test_a_broken_file_is_an_error_message_not_a_crash(self):
        import io, contextlib, re, modem_setup
        with tempfile.TemporaryDirectory() as root:
            toml = self.com_setup(root)
            toml.write_text(re.sub(r'serial\.device = "[^"]*"', 'serial.device = "1"', toml.read_text()))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(modem_setup.main(['--config', str(toml), 'add', '--like', 'modem-1']), 1)
            self.assertIn("modem-1 in el-modem.toml: invalid COM port '1'", err.getvalue())


if __name__ == '__main__':
    unittest.main()
