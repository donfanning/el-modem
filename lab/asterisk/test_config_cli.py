"""Phase S3: el-modem config, scripted, with no terminal."""
import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import config_cli
import config_file
from modem_supervisor import Supervisor
from secret_store import FileStore
from test_config_file import PASSWORD_1, Workspace


class CliTests(Workspace):
    def setUp(self):
        super().setUp()
        self.report = self.migrate()
        self.env = mock.patch.dict(os.environ, {'EL_MODEM_SECRET_STORE': 'file'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def run_cli(self, *argv, stdin=''):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(sys, 'stdin', io.StringIO(stdin)):
            code = config_cli.main(['--config', str(self.toml), *argv])
        return code, out.getvalue(), err.getvalue()

    def test_set_and_get_round_trip_in_each_scope(self):
        self.assertEqual(self.run_cli('set', 'modem.result_codes', '2')[0], 0)
        self.assertEqual(self.run_cli('get', 'modem.result_codes')[1].strip(), '2')
        self.assertEqual(self.run_cli('set', 's7', '61', '--modem', 'modem-1', '--profile', '1')[0], 0)
        self.assertEqual(self.run_cli('get', 's7', '--modem', 'modem-1', '--profile', '1')[1].strip(), '61')
        self.assertEqual(self.run_cli('set', 'sip.server', 'other.example', '--account', 'pbx')[0], 0)
        self.assertEqual(config_file.load(self.toml).accounts['pbx']['sip.server'], 'other.example')
        code, out, _ = self.run_cli('set', 'display.lamps', 'classic')
        self.assertEqual((code, config_file.load(self.toml).display['lamps']), (0, 'classic'))

    def test_a_new_password_does_not_replace_one_another_profile_uses(self):
        ref = config_file.load(self.toml).modems[0].profiles[0].values['sip.password']

        def change(doc):
            block = doc['modem'][0]
            config_file.set_nested(block['profile_1'], 'sip.password', ref)
            config_file.remove_nested(block, 'sip.password')
        config_file.update(self.toml, change)
        self.assertEqual(self.run_cli('set', 'sip.password', '--modem', 'modem-1', stdin='new\n')[0], 0)
        self.assertEqual(self.store.get(ref), PASSWORD_1)

    def test_a_password_removed_leaves_the_store(self):
        reference = config_file.load(self.toml).modems[0].profiles[0].values['sip.password']
        self.assertEqual(self.run_cli('unset', 'sip.password', '--modem', 'modem-1')[0], 0)
        self.assertIsNone(self.store.get(reference))

    def test_the_highest_rate_follows_the_standard(self):
        def stored():
            values = config_file.load(self.toml).modems[0].profiles[0].values
            return values['modem.modulation'], int(values['modem.max_rate'])

        def put(name, value):
            self.assertEqual(self.run_cli('set', name, value, '--modem', 'modem-1')[0], 0)
        put('modem.modulation', 'V34')
        put('modem.max_rate', '33600')
        put('modem.modulation', 'V92')
        self.assertEqual(stored(), ('V92', 56000))
        put('modem.max_rate', '33600')                              # the user's own limit
        put('modem.modulation', 'V92')
        self.assertEqual(stored(), ('V92', 33600))
        put('modem.max_rate', '56000')
        put('modem.modulation', 'V34')
        self.assertEqual(stored(), ('V34', 33600))
        put('modem.max_rate', '14400')
        put('modem.modulation', 'V92')
        self.assertEqual(stored(), ('V92', 14400))

    def test_a_standard_with_no_rate_beside_it_gets_its_own_top(self):
        for name in ('modem.modulation', 'modem.max_rate'):
            self.assertEqual(self.run_cli('unset', name, '--modem', 'modem-1')[0], 0)
        self.assertEqual(self.run_cli('set', 'modem.modulation', 'V92', '--modem', 'modem-1')[0], 0)
        self.assertEqual(self.run_cli('get', 'modem.max_rate', '--modem', 'modem-1')[1].strip(), '56000')

    def test_scope_mistakes_are_explained(self):
        code, _, err = self.run_cli('set', 'sip.server', 'x')
        self.assertEqual(code, 2)
        self.assertIn('--account', err)
        code, _, err = self.run_cli('set', 'serial.baud', '9600')
        self.assertIn('--modem', err)

    def test_a_bad_value_changes_nothing(self):
        before = self.toml.read_bytes()
        code, _, err = self.run_cli('set', 'modem.result_codes', '9')
        self.assertEqual(code, 2)
        self.assertIn('0..3', err)
        self.assertEqual(self.toml.read_bytes(), before)

    def test_a_port_the_modem_cannot_open_is_refused(self):
        before = self.toml.read_bytes()
        code, _, err = self.run_cli('set', 'serial.device', '1', '--modem', 'modem-1')
        backend = config_file.load(self.toml).modems[0].profiles[0].values.get('serial.backend')
        if backend != 'com':
            self.assertEqual(code, 0)                       # the device is not read while the port type is not com
            code, _, err = self.run_cli('set', 'serial.backend', 'com', '--modem', 'modem-1')
            self.assertEqual(code, 2)
            self.assertIn("modem-1: invalid COM port '1'", err)
            self.assertEqual(config_file.load(self.toml).modems[0].profiles[0].values.get('serial.backend'), backend)
        else:
            self.assertEqual(code, 2)
            self.assertEqual(self.toml.read_bytes(), before)
        self.assertEqual(self.run_cli('set', 'serial.device', 'COM5', '--modem', 'modem-1')[0], 0)
        self.assertEqual(self.run_cli('set', 'serial.backend', 'com', '--modem', 'modem-1')[0], 0)

    def test_bad_text_is_refused(self):
        before = self.toml.read_bytes()
        for args in (('sip.server', 'pbx example', '--account', 'pbx'), ('sip.user', '30 1', '--modem', 'modem-1'),
                     ('modem.modulation', 'V99')):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli('set', *args)[0], 2)
        self.assertEqual(self.toml.read_bytes(), before)

    def test_unset_returns_to_the_inherited_value(self):
        self.run_cli('set', 's8', '5')
        self.run_cli('set', 's8', '7', '--modem', 'modem-1')
        self.assertEqual(self.run_cli('get', 's8', '--modem', 'modem-1')[1].strip(), '7')
        self.run_cli('unset', 's8', '--modem', 'modem-1')
        self.assertEqual(self.run_cli('get', 's8', '--modem', 'modem-1')[1].strip(), '5')

    def test_a_password_comes_from_stdin_and_never_prints(self):
        code, _, err = self.run_cli('set', 'sip.password', 'hunter3', '--modem', 'modem-1')
        self.assertEqual(code, 2)
        self.assertIn('stdin', err)
        old = config_file.load(self.toml).modems[0].profiles[0].values['sip.password']
        code, out, _ = self.run_cli('set', 'sip.password', '--modem', 'modem-1', stdin='brand-new\n')
        self.assertEqual(code, 0)
        new = config_file.load(self.toml).modems[0].profiles[0].values['sip.password']
        self.assertTrue(new.endswith('/v2'))
        self.assertEqual(self.store.get(new), 'brand-new')
        self.assertIsNone(self.store.get(old))
        code, out, _ = self.run_cli('get', 'sip.password', '--modem', 'modem-1')
        self.assertEqual(out.strip(), 'set')
        listing = self.run_cli('list', '--modem', 'modem-1')[1]
        for secret in ('brand-new', PASSWORD_1):
            self.assertNotIn(secret, listing)
            self.assertNotIn(secret, self.toml.read_text())

    def test_list_shows_where_each_value_comes_from(self):
        self.run_cli('set', 's8', '5')
        out = self.run_cli('list', '--modem', 'modem-1')[1]
        self.assertRegex(out, r's8\s+5\s+defaults')
        self.assertRegex(out, r'sip.server\s+"pbx.example"\s+account pbx')
        self.assertRegex(out, r's7\s+45\s+this modem')

    def test_validate(self):
        self.assertEqual(self.run_cli('validate')[0], 0)
        bad = self.root / 'bad.toml'
        bad.write_text('schema = 1\n[defaults]\nmodem.result_codes = 9\n')
        code, out, _ = self.run_cli('validate', str(bad))
        self.assertEqual(code, 3)
        self.assertIn('0..3', out)

    def test_export_leaves_out_passwords(self):
        out = self.run_cli('export')[1]
        self.assertNotIn('secret:', out)
        self.assertNotIn(PASSWORD_1, out)
        self.assertIn('passwords are not included', out)
        self.assertEqual(config_file.parse(out.split('\n', 1)[1])[0].modems[0].id, 'modem-1')

    def test_backups_list_and_the_only_copy_is_kept(self):
        out = self.run_cli('backups')[1]
        self.assertIn('verified', out)
        name = Path(self.report['backup']).name
        code, _, err = self.run_cli('backups', '--remove', name)
        self.assertEqual(code, 2)
        self.assertIn('only verified copy', err)

    def test_rollback_restores_the_old_files(self):
        for path in [self.legacy] + list(self.root.glob('instances/*/profiles.json')):
            path.unlink()
        code, out, _ = self.run_cli('rollback')
        self.assertEqual(code, 0)
        self.assertTrue(self.legacy.exists())
        self.assertTrue((self.root / 'instances' / 'modem-1' / 'profiles.json').exists())
        self.assertFalse(self.toml.exists())
        self.assertEqual(len(list(self.root.glob('el-modem.toml.rolled-back-*'))), 1)
        self.assertEqual(Supervisor(self.legacy).mode, 'json')

    def test_rollback_refuses_while_el_modem_runs(self):
        supervisor = Supervisor(self.legacy)
        supervisor.acquire()
        try:
            code, _, err = self.run_cli('rollback')
        finally:
            supervisor.close()
        self.assertEqual(code, 4)
        self.assertIn('stop it first', err)
        self.assertTrue(self.toml.exists())

    def test_works_with_no_terminal(self):
        env = dict(os.environ, EL_MODEM_SECRET_STORE='file', PYTHONPATH=os.pathsep.join(sys.path))
        entry = Path(__file__).with_name('el_modem.py')
        result = subprocess.run([sys.executable, str(entry), 'config', '--config', str(self.toml), 'get', 's7',
                                 '--modem', 'modem-1'], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                env=env, timeout=120)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, '45'), result.stderr[-500:])
        result = subprocess.run([sys.executable, str(entry), 'config', '--config', str(self.toml), 'set',
                                 'iax.password', '--modem', 'modem-2'], input='piped-secret\n', capture_output=True,
                                text=True, env=env, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        ref = config_file.load(self.toml).modems[1].profiles[0].values['iax.password']
        self.assertEqual(FileStore(self.root / 'secrets.json').get(ref), 'piped-secret')


if __name__ == '__main__':
    unittest.main()
