"""Phase S1: el-modem.toml reading and writing, the secret store, and migration from config.json + profiles.json."""
import json
import multiprocessing
import os
import stat
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import config_file
import config_migrate
from config_file import ConfigError, Conflict, parse, update
from secret_store import FileStore, Journal, SecretError, is_reference, open_store

PASSWORD_1, PASSWORD_1B, PASSWORD_2 = 'hunter2-sip', 'other-p1-sip', 'iax-secret-9'


def at(dce, line):
    response = dce.feed(line.encode() + b'\r')
    assert b'ERROR' not in response, (line, response)
    return response


def legacy_tree(root):
    """A real-shaped old tree: config.json plus profiles.json written by the DCE itself through AT commands."""
    from modem_dce import AtDce
    from modem_supervisor import ModemSpec
    root = Path(root)
    specs = [ModemSpec('modem-1', 'Node 1', sip_port=5062, media_port=16000, serial='tcp', serial_port=9101),
             ModemSpec('modem-2', 'Node 2', sip_port=5064, media_port=16100, serial='tcp', serial_port=9102,
                       enabled=False)]
    (root / 'config.json').write_text(json.dumps({'schema': 1, 'modems': [asdict(s) for s in specs],
                                                  'display': {'lamps': 'grouped'}}))
    one = root / 'instances' / 'modem-1' / 'profiles.json'
    one.parent.mkdir(parents=True)
    dce = AtDce()
    dce.load_profiles(str(one))
    at(dce, 'ATE0')
    for line in ('ATV1&A1S7=45\\N2%C1', 'ATS100=pbx.example', 'ATS101=5070', 'ATS102=201',
                 f'ATS103="{PASSWORD_1}"', 'AT&Z0=5551212', 'AT&Z3=9,18005550000', 'AT+CFG="serial.baud",57600',
                 'AT+CFG="dsp.eq_span",32', 'AT#CID=1', 'AT+ICF=3,1', 'AT&W0',
                 'ATS7=50E1', f'ATS103="{PASSWORD_1B}"', 'AT&W1'):
        at(dce, line)
    two = root / 'instances' / 'modem-2' / 'profiles.json'
    two.parent.mkdir(parents=True)
    dce = AtDce()
    dce.load_profiles(str(two))
    for line in ('ATE0', 'ATS110=iax.example', 'ATS112=202', f'ATS113="{PASSWORD_2}"', 'ATS100=pbx.example',
                 'ATS101=5070', 'AT&W0'):
        at(dce, line)
    # modem-2 keeps the first profiles.json layout (profiles only, no numbers)
    data = json.loads(two.read_text())
    two.write_text(json.dumps(data['profiles']))
    return root / 'config.json'


class Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.legacy = legacy_tree(self.root)
        self.toml = self.root / 'el-modem.toml'
        self.store = FileStore(self.root / 'secrets.json')

    def tearDown(self):
        self.tmp.cleanup()

    def migrate(self, **kw):
        return config_migrate.migrate(self.legacy, self.toml, store=self.store, **kw)


class MigrationTests(Workspace):
    def test_migrates_both_layouts_profiles_numbers_and_secrets(self):
        report = self.migrate()
        self.assertEqual(report['status'], 'migrated')
        self.assertEqual(report['secrets'], 3)
        text = self.toml.read_text()
        for password in (PASSWORD_1, PASSWORD_1B, PASSWORD_2):
            self.assertNotIn(password, text)
        config = config_file.load(self.toml)
        one, two = config.modems
        self.assertTrue(is_reference(one.profiles[0].values['sip.password']))
        self.assertEqual(self.store.get(one.profiles[0].values['sip.password']), PASSWORD_1)
        self.assertEqual(self.store.get(one.profiles[1].values['sip.password']), PASSWORD_1B)
        self.assertEqual(self.store.get(two.profiles[0].values['iax.password']), PASSWORD_2)
        self.assertEqual(one.numbers, {0: '5551212', 3: '9,18005550000'})
        self.assertFalse(two.enabled)
        self.assertEqual(config.display, {'lamps': 'grouped'})
        # the shared server became one account both modems name; credentials stayed with each modem
        # modem-2 also names an IAX server, so its server details form a second account
        self.assertEqual(list(config.accounts), ['pbx', 'pbx-2'])
        self.assertEqual(config.accounts['pbx'], {'sip.server': 'pbx.example', 'sip.port': '5070'})
        self.assertEqual(two.profiles[0].account, 'pbx-2')
        self.assertEqual(one.profiles[0].account, 'pbx')
        self.assertEqual(one.profiles[0].values['sip.user'], '201')
        self.assertNotIn('sip.user', config.accounts['pbx'])
        # and the whole thing is equal, key for key, to what the old files say
        _, _, expected = config_migrate.build(self.legacy)
        self.assertEqual(config_migrate.verify(self.toml.read_text(), self.store, expected), [])

    def test_a_worker_rebuilds_the_same_profile(self):
        """Workers power up with different +MS defaults (EL_MODEM_FACTORY_NATIVE); the file must not depend on it."""
        self.migrate()
        config = config_file.load(self.toml)
        _, _, expected = config_migrate.build(self.legacy)
        with mock.patch.dict(os.environ, {'EL_MODEM_FACTORY_NATIVE': '1'}):
            for modem in config.modems:
                rebuilt = config_migrate.comparable(config_file.profile_snapshot(config, modem, 0, self.store), 0)
                self.assertEqual(rebuilt['ms'], expected['modems'][modem.id]['profiles'][0]['ms'], modem.id)
        self.assertIn('modem.modulation', config.modems[1].profiles[0].values)

    def test_a_worker_keeps_the_old_error_control_and_rate_changes(self):
        """The move leaves out what is at the factory setting; every worker has to have that same factory setting."""
        import config_schema
        from el_modem import use_factory_settings, worker_runtime_environment
        table = config_schema.keys()
        file = self.legacy.parent / 'instances' / 'modem-1' / 'profiles.json'
        original = file.read_text()
        for auto_rate in (0, 1, 2):
            for error_control in (0, 1, 3):
                for switch in ('0', '1'):
                    with self.subTest(auto_rate=auto_rate, error_control=error_control, switch=switch):
                        data = json.loads(original)
                        snapshot = data['profiles']['0']
                        snapshot.update(auto_rate_mode=auto_rate, error_control=error_control)
                        snapshot.setdefault('extended_settings', {})['dsp.auto_rate'] = switch
                        file.write_text(json.dumps(data))
                        with mock.patch.dict(os.environ):
                            use_factory_settings()
                            text, secrets, expected = config_migrate.build(self.legacy, table)
                            store = FileStore(self.legacy.parent / 'trial.json')
                            for ref, value in secrets.items():
                                store.put(ref, value)
                            self.assertEqual(config_migrate.verify(text, store, expected, table), [])
                        config, _ = parse(text, table)
                        with mock.patch.dict(os.environ, worker_runtime_environment({}, {'dsp.auto_rate': switch})):
                            loaded = config_file.profile_snapshot(config, config.modems[0], 0, store, table)
                        self.assertEqual((loaded['auto_rate_mode'], loaded['error_control']),
                                         (auto_rate, error_control))

    def test_the_move_keeps_the_power_up_profile(self):
        profile = self.legacy.parent / 'instances' / 'modem-1' / 'profiles.json'
        data = json.loads(profile.read_text())
        for power_up in (0, 1):
            data['power_up'] = power_up
            profile.write_text(json.dumps(data))
            text, secrets, expected = config_migrate.build(self.legacy)
            store = FileStore(self.legacy.parent / 'trial.json')
            for ref, value in secrets.items():
                store.put(ref, value)
            self.assertEqual(config_migrate.verify(text, store, expected), [])
            self.assertEqual([m.power_up_profile for m in parse(text)[0].modems], [power_up, 0])
            if power_up:
                without = text.replace('power_up_profile = 1\n', '')
                self.assertEqual(config_migrate.verify(without, store, expected),
                                 ['modem-1: power-up profile 0 != 1'])

    def test_the_move_keeps_flow_control_and_framing_of_the_port(self):
        from modem_dce import AtDce
        real = dict(supports_hardware_flow_control=True, dte_character_formats=(1, 2, 3, 4, 5, 6),
                    dte_parity_values=(0, 1, 2, 3))
        profile = self.legacy.parent / 'instances' / 'modem-1' / 'profiles.json'
        specs, original = json.loads(self.legacy.read_text()), profile.read_text()
        for backend, port, flow, framing, named in (
                ('driver', real, (2, 2), (3, 3), False), ('com', real, (0, 0), (5, 1), True),
                ('driver', real, (1, 1), (1, 3), True), ('tcp', {}, (0, 0), (3, 3), False),
                ('tcp', {}, (1, 1), (3, 1), True),
                ('pty', dict(real, supports_hardware_flow_control=False), (0, 0), (5, 1), False)):
            with self.subTest(backend=backend, flow=flow, framing=framing):
                specs['modems'][0].update(serial=backend, serial_device='COM3' if backend == 'com' else '')
                self.legacy.write_text(json.dumps(specs))
                data = json.loads(original)
                data['profiles']['0'].update(ifc=flow, icf=framing)
                profile.write_text(json.dumps(data))
                text, secrets, expected = config_migrate.build(self.legacy)
                store = FileStore(self.legacy.parent / 'trial.json')
                for ref, value in secrets.items():
                    store.put(ref, value)
                self.assertEqual(config_migrate.verify(text, store, expected), [])
                config, _ = parse(text)
                self.assertEqual('modem.ifc' in config.modems[0].profiles[0].values, named)
                loaded = config_file.profile_snapshot(config, config.modems[0], 0, store, fresh=AtDce(**port).at_factory)
                self.assertEqual((tuple(loaded['ifc']), tuple(loaded['icf'])), (flow, framing))

    def test_a_standard_written_by_hand_without_a_rate_loads_at_its_top(self):
        for defaults, block, expected in ((' ', "modulation = 'V92'", ('V92', 56000)),
                                          ("[defaults.modem]\nmodulation = 'V92'", '', ('V92', 56000)),
                                          ("[defaults.modem]\nmax_rate = 14400\nmodulation = 'V34'",
                                           "modulation = 'V92'", ('V92', 14400)),
                                          (' ', "modulation = 'V92'\nmax_rate = 33600", ('V92', 33600))):
            with self.subTest(defaults=defaults, block=block):
                text = f"schema = 1\n{defaults}\n[[modem]]\nid = 'modem-1'\n" + (
                    f'[modem.modem]\n{block}\n' if block else '')
                config, _ = parse(text)
                snapshot = config_file.profile_snapshot(config, config.modems[0], 0, self.store)
                self.assertEqual((snapshot['ms']['mod'], snapshot['ms']['max']), expected)

    def test_a_modem_without_a_saved_profile_gets_no_profile_values(self):
        (self.root / 'instances' / 'modem-2' / 'profiles.json').unlink()
        self.migrate()
        two = config_file.load(self.toml).modems[1]
        self.assertEqual({k for k in two.profiles[0].values if not k.startswith(('instance.', 'serial.', 'sip.'))},
                         set())

    def test_effective_boot_settings_come_from_profile_zero(self):
        self.migrate()
        one = config_file.load(self.toml).modems[0]
        spec = config_file.modem_spec_values(one)
        self.assertEqual(spec['serial_baud'], 57600)                  # from profile 0, not config.json's 115200
        self.assertEqual(spec['serial'], 'tcp')

    def test_second_run_is_a_no_op(self):
        self.migrate()
        before = self.toml.read_bytes()
        self.assertEqual(self.migrate()['status'], 'already migrated')
        self.assertEqual(self.toml.read_bytes(), before)

    def test_dry_run_writes_nothing(self):
        report = self.migrate(dry_run=True)
        self.assertEqual(report['status'], 'dry run')
        self.assertFalse(self.toml.exists())
        self.assertFalse((self.root / 'secrets.json').exists())
        self.assertFalse((self.root / 'backups').exists())
        self.assertNotIn(PASSWORD_1, report['text'])

    def test_backups_are_user_only_and_marked_verified(self):
        report = self.migrate()
        backup = Path(report['backup'])
        manifest = json.loads((backup / 'manifest.json').read_text())
        self.assertTrue(manifest['verified'])
        self.assertEqual(manifest['toml_revision'], report['revision'])
        self.assertIn('instances/modem-1/profiles.json', manifest['files'])
        if os.name == 'posix':
            self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o700)
            for path in backup.rglob('*'):
                if path.is_file():
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path)
            self.assertEqual(stat.S_IMODE((self.root / 'secrets.json').stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(self.toml.stat().st_mode), 0o600)

    def test_old_files_are_left_untouched(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*.json')}
        self.migrate()
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data, path)

    def test_interrupted_migration_recovers(self):
        with mock.patch.object(config_file, 'write_text', side_effect=OSError('power cut')):
            with self.assertRaises(OSError):
                self.migrate()
        self.assertFalse(self.toml.exists())
        journal = Journal(self.root / 'secrets.journal.json')
        self.assertEqual(len(journal.pending_refs()), 3)              # the secrets were written and journalled
        report = self.migrate()                                       # the next run completes
        self.assertEqual(report['status'], 'migrated')
        referenced = config_file.load(self.toml).references
        self.assertEqual(journal.reconcile(self.store, referenced), [])   # every journalled secret is in use
        self.assertEqual(self.store.get(sorted(referenced)[0]) is not None, True)

    def test_reconcile_removes_any_number_of_orphans(self):
        self.migrate()
        journal = Journal(self.root / 'secrets.journal.json')
        orphans = [f'secret:modem-1/p0/sip.password/v{n}' for n in (2, 3, 4)]
        for ref in orphans:
            self.store.put(ref, 'stale')
        journal.begin('retry-a', orphans[:2])
        journal.begin('retry-b', orphans[2:])
        referenced = config_file.load(self.toml).references
        self.assertEqual(sorted(journal.reconcile(self.store, referenced)), sorted(orphans))
        for ref in orphans:
            self.assertIsNone(self.store.get(ref))
        for ref in referenced:
            self.assertIsNotNone(self.store.get(ref))

    def test_reconcile_keeps_a_transaction_in_progress(self):
        self.migrate()
        journal = Journal(self.root / 'secrets.journal.json')
        ref = 'secret:modem-1/p0/sip.password/v2'
        self.store.put(ref, 'new')
        journal.begin('aw-in-progress', [ref])
        journal.reconcile(self.store, set(), keep_pending={'aw-in-progress'})
        self.assertEqual(self.store.get(ref), 'new')

    def test_verification_failure_commits_nothing(self):
        with mock.patch.object(config_migrate, 'verify', return_value=['modem-1: echo 0 -> 1']):
            with self.assertRaises(config_migrate.MigrationError):
                self.migrate()
        self.assertFalse(self.toml.exists())
        self.assertFalse((self.root / 'secrets.json').exists())


class FileTests(Workspace):
    def setUp(self):
        super().setUp()
        self.migrate()

    def test_comments_and_order_survive_a_write(self):
        text = self.toml.read_text().replace('[defaults]', '# my own note\n[defaults]  # shared')
        self.toml.write_text(text)
        update(self.toml, lambda doc: config_file.set_nested(doc['defaults'], 'modem.verbose', 0))
        after = self.toml.read_text()
        self.assertIn('# my own note', after)
        self.assertIn('[defaults]  # shared', after)
        self.assertIn('modem.verbose = 0', after)
        self.assertLess(after.index('[defaults]'), after.index('[[modem]]'))
        self.assertEqual(config_file.load(self.toml).defaults['modem.verbose'], 0)

    def test_set_and_remove_inside_a_modem_block(self):
        update(self.toml, lambda doc: config_file.set_nested(doc['modem'][0], 'modem.echo', 1))
        self.assertEqual(config_file.load(self.toml).modems[0].profiles[0].values['modem.echo'], 1)
        update(self.toml, lambda doc: config_file.remove_nested(doc['modem'][0], 'modem.echo'))
        self.assertNotIn('modem.echo', config_file.load(self.toml).modems[0].profiles[0].values)

    def test_base_revision_detects_a_change(self):
        base = config_file.load(self.toml).revision
        update(self.toml, lambda doc: config_file.set_nested(doc['defaults'], 'modem.verbose', 0))
        with self.assertRaises(Conflict):
            update(self.toml, lambda doc: None, base=base)

    def test_invalid_change_is_not_written(self):
        before = self.toml.read_bytes()
        with self.assertRaises(ConfigError):
            update(self.toml, lambda doc: config_file.set_nested(doc['defaults'], 'modem.result_codes', 9))
        self.assertEqual(self.toml.read_bytes(), before)

    def test_sharing_violation_is_retried(self):
        real = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError(32, 'sharing violation')
            return real(src, dst)
        with mock.patch.object(config_file.os, 'replace', side_effect=flaky):
            update(self.toml, lambda doc: config_file.set_nested(doc['defaults'], 'modem.verbose', 0))
        self.assertEqual(len(calls), 3)
        self.assertEqual(config_file.load(self.toml).defaults['modem.verbose'], 0)
        self.assertEqual([p.name for p in self.root.glob('.el-modem.toml.*')], [])

    def test_concurrent_writers_lose_nothing(self):
        context = multiprocessing.get_context('spawn')
        workers = [context.Process(target=_write_many, args=(str(self.toml), name)) for name in ('s8', 's9')]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
            self.assertEqual(worker.exitcode, 0)
        values = config_file.load(self.toml).defaults
        self.assertEqual((values['s8'], values['s9']), (15, 15))


def _write_many(path, key):
    for value in range(16):
        update(path, lambda doc, v=value: config_file.set_nested(doc['defaults'], key, v))


class ParseTests(unittest.TestCase):
    def test_newer_schema_is_refused(self):
        with self.assertRaisesRegex(ConfigError, 'schema 2'):
            parse('schema = 2\n')

    def test_unknown_keys_are_tolerated_and_listed(self):
        config, _ = parse('schema = 1\n[defaults]\nfuture.knob = 3\nmodem.echo = 0\n')
        self.assertEqual(config.unknown, ['defaults: future.knob'])
        self.assertEqual(config.defaults, {'modem.echo': 0})

    def test_misplaced_and_invalid_keys_are_refused(self):
        with self.assertRaisesRegex(ConfigError, 'sip.server belongs in a account'):
            parse('schema = 1\n[[modem]]\nid = "modem-1"\nsip.server = "x"\n')
        with self.assertRaisesRegex(ConfigError, 'serial.backend belongs in a modem'):
            parse('schema = 1\n[defaults]\nserial.backend = "tcp"\n')
        with self.assertRaisesRegex(ConfigError, 'expected 0..3'):
            parse('schema = 1\n[defaults]\nmodem.result_codes = 7\n')
        with self.assertRaisesRegex(ConfigError, 'not defined'):
            parse('schema = 1\n[[modem]]\nid = "modem-1"\naccount = "nope"\n')

    def test_a_password_in_the_file_is_refused(self):
        with self.assertRaisesRegex(ConfigError, 'secret: reference') as caught:
            parse('schema = 1\n[[modem]]\nid = "modem-1"\nsip.password = "hunter2"\n')
        self.assertNotIn('hunter2', str(caught.exception))


class StoreTests(unittest.TestCase):
    def test_file_store_round_trip_and_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = open_store(Path(tmp) / 'cfg', prefer='file')
            ref = 'secret:modem-1/p0/sip.password/v1'
            self.assertIsNone(store.get(ref))
            store.put(ref, 'pa ss"word\\')
            self.assertEqual(store.get(ref), 'pa ss"word\\')
            if os.name == 'posix':
                self.assertEqual(stat.S_IMODE((Path(tmp) / 'cfg').stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE((Path(tmp) / 'cfg' / 'secrets.json').stat().st_mode), 0o600)
            store.delete(ref)
            self.assertIsNone(store.get(ref))

    def test_an_unusable_system_store_falls_back_to_the_file(self):
        import secret_store

        class Unusable:
            name, plaintext = 'system', False

            def available(self):
                return False
        platform = {'win32': 'WindowsCredentialStore', 'darwin': 'KeychainStore'}.get(sys.platform, 'SecretToolStore')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(secret_store, platform, Unusable):
            store = open_store(tmp)
            self.assertEqual(store.name, 'file')
            with self.assertRaises(SecretError):
                open_store(tmp, prefer='system')

    def test_references_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SecretError):
                FileStore(Path(tmp) / 's.json').put('hunter2', 'x')

    def test_system_store_requested_but_missing(self):
        with mock.patch.dict(os.environ, {'DBUS_SESSION_BUS_ADDRESS': ''}), \
                mock.patch('secret_store.sys.platform', 'linux'):
            with self.assertRaises(SecretError):
                open_store('/nonexistent', prefer='system')

    def test_secret_tool_gets_the_password_on_stdin_only(self):
        import secret_store
        seen = []

        def fake(argv, input=b'', capture_output=True, timeout=10):
            seen.append((argv, input))
            return mock.Mock(returncode=0, stdout=b'', stderr=b'')
        with mock.patch.object(secret_store.subprocess, 'run', side_effect=fake):
            secret_store.SecretToolStore('/usr/bin/secret-tool').put('secret:modem-1/p0/sip.password/v1', 'hunter2')
        argv, stdin = seen[0]
        self.assertNotIn('hunter2', ' '.join(argv))
        self.assertEqual(stdin, b'hunter2')

    def test_keychain_gets_the_password_on_stdin_only(self):
        import secret_store
        seen = []

        def fake(argv, input=b'', capture_output=True, timeout=10):
            seen.append((argv, input))
            return mock.Mock(returncode=0, stdout=b'', stderr=b'')
        with mock.patch.object(secret_store.subprocess, 'run', side_effect=fake):
            secret_store.KeychainStore('/usr/bin/security').put('secret:modem-1/p0/sip.password/v1', 'hunter2')
        argv, stdin = seen[0]
        self.assertEqual(argv, ['/usr/bin/security', '-i'])
        self.assertNotIn(b'hunter2', stdin)
        self.assertIn('hunter2'.encode().hex().encode(), stdin)

    @unittest.skipUnless(os.name == 'nt', 'Windows Credential Manager')
    def test_windows_credential_manager_round_trip(self):
        import secret_store
        store = secret_store.WindowsCredentialStore()
        if not store.available():
            self.skipTest('no credential store in this logon session (network logon, e.g. SSH)')
        ref = 'secret:el-modem-test/p0/sip.password/v1'
        try:
            store.put(ref, 'pässword ✓')
            self.assertEqual(store.get(ref), 'pässword ✓')
        finally:
            store.delete(ref)
        self.assertIsNone(store.get(ref))


if __name__ == '__main__':
    unittest.main()
