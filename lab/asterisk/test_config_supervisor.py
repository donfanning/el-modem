"""Phase S2b: the supervisor, workers' saved settings and provisioning on el-modem.toml; migration on first start."""
import os
import unittest
from unittest import mock

import config_file
import config_migrate
from config_nvram import TomlNvram
from modem_dce import AtDce
from modem_supervisor import Supervisor
from test_config_file import PASSWORD_1, Workspace, at


class FirstStartTests(Workspace):
    def start(self):
        with mock.patch.object(config_migrate, 'open_store', return_value=self.store):
            return config_migrate.on_start(self.legacy)

    def test_first_start_migrates_and_retires_the_old_files(self):
        message = self.start()
        self.assertIn('configuration moved to', message)
        self.assertNotIn(PASSWORD_1, message)
        self.assertTrue(self.toml.exists())
        self.assertFalse(self.legacy.exists())
        self.assertEqual(list(self.root.glob('instances/*/profiles.json')), [])
        backups = list(self.root.glob('backups/*/instances/modem-1/profiles.json'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(self.start(), '')                        # second start: nothing to do

    def test_a_failed_migration_keeps_the_old_files_in_charge(self):
        with mock.patch.object(config_migrate, 'verify', return_value=['modem-1: s7 45 -> 0']):
            message = self.start()
        self.assertIn('not migrated', message)
        self.assertTrue(self.legacy.exists())
        supervisor = Supervisor(self.legacy)
        self.assertEqual(supervisor.mode, 'json')
        self.assertEqual(len(supervisor.specs), 2)

    def test_an_old_file_edited_after_the_backup_is_not_deleted(self):
        report = self.migrate()
        profile = self.root / 'instances' / 'modem-2' / 'profiles.json'
        profile.write_text(profile.read_text() + ' ')
        removed = config_migrate.retire(report, self.legacy)
        self.assertNotIn('instances/modem-2/profiles.json', removed)
        self.assertTrue(profile.exists())


class SupervisorTests(Workspace):
    def setUp(self):
        super().setUp()
        self.assertTrue(config_migrate.retire(self.migrate(), self.legacy))   # the old files are gone

    def test_the_supervisor_runs_from_the_file(self):
        supervisor = Supervisor(self.legacy)                         # the default --config path still works
        self.assertEqual(supervisor.mode, 'toml')
        self.assertEqual([s.id for s in supervisor.specs], ['modem-1', 'modem-2'])
        self.assertFalse(supervisor.specs[1].enabled)
        self.assertEqual(supervisor.specs[0].serial_baud, 57600)
        self.assertEqual(supervisor.display['lamps'], 'grouped')

    def test_a_dashboard_save_keeps_a_workers_boot_setting(self):
        supervisor = Supervisor(self.toml)
        dce = AtDce()
        dce.attach_nvram(TomlNvram(self.toml, 'modem-1', self.store))
        at(dce, 'AT+CFG="serial.baud",38400')
        at(dce, 'AT&W0')
        supervisor.set_display('lamps', 'classic')                  # a stale in-memory spec says 57600
        values = config_file.modem_spec_values(config_file.load(self.toml).modems[0])
        self.assertEqual(values['serial_baud'], 38400)
        self.assertEqual(supervisor.effective(supervisor.specs[0]).serial_baud, 38400)
        self.assertEqual(config_file.load(self.toml).display, {'lamps': 'classic'})
        supervisor.set_display('lamps', 'grouped')                  # and every further one
        self.assertEqual(supervisor.effective(supervisor.specs[0]).serial_baud, 38400)

    def test_a_setting_the_block_does_not_name_can_be_changed(self):
        self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
        supervisor = Supervisor(self.toml)
        supervisor.set_display('lamps', 'grouped')
        self.assertEqual(config_file.load(self.toml).modems[0].profiles[0].values, {})     # nothing spelled out
        supervisor.specs[0].serial_baud = 38400
        supervisor.save()
        self.assertEqual(config_file.load(self.toml).modems[0].profiles[0].values, {'serial.baud': 38400})
        self.assertEqual(Supervisor(self.toml).specs[0].serial_baud, 38400)

    def test_new_modems_get_a_block_and_removed_ones_are_kept(self):
        supervisor = Supervisor(self.toml)
        spec = supervisor.add(serial='tcp')
        self.assertEqual(spec.id, 'modem-3')
        supervisor.remove('modem-3')
        config = config_file.load(self.toml)
        self.assertTrue(next(m for m in config.modems if m.id == 'modem-3').removed)
        again = Supervisor(self.toml)
        self.assertEqual([s.id for s in again.specs], ['modem-1', 'modem-2'])
        self.assertEqual(again.add(serial='tcp').id, 'modem-4')        # an id is never reused

    def test_a_supervisor_started_on_the_toml_itself_can_still_write_it(self):
        supervisor = Supervisor(self.toml)
        supervisor.acquire()                        # its lifetime lock is el-modem.toml.lock
        try:
            dce = AtDce()
            dce.attach_nvram(TomlNvram(self.toml, 'modem-1', self.store))
            at(dce, 'ATS7=41&W0')                   # must not wait on the supervisor's lock
            supervisor.set_display('lamps', 'classic')
            self.assertEqual(config_file.load(self.toml).modems[0].profiles[0].values['s7'], 41)
        finally:
            supervisor.close()

    def test_a_worker_gets_the_file(self):
        supervisor = Supervisor(self.toml)
        documents = []
        with mock.patch('modem_supervisor.atomic_json', side_effect=lambda path, data: documents.append(data)), \
                mock.patch('modem_supervisor.subprocess.Popen', side_effect=OSError('stop here')), \
                mock.patch.object(supervisor, '_bindable', return_value=True):
            with self.assertRaises(OSError):
                supervisor.start('modem-1')
        self.assertEqual(documents[0]['config'], str(self.toml.resolve()))

    def test_provisioning_plans_from_the_file_after_migration(self):
        import json
        import modem_provision
        from config_cli import write_settings
        import config_schema
        table = config_schema.keys()
        write_settings(self.toml, table, [(table['sip.registrar'], 'account', 'pbx', 0, 'pbx.example:5070')])
        mapping = self.root / 'telephony-map.json'
        mapping.write_text(json.dumps({'schema': 1, 'pbx': {'type': 'asterisk', 'host': 'pbx.example', 'port': 5070,
                                                             'context': 'from-modems', 'transport': 'udp'},
                                       'bindings': [{'modem': 'modem-1'}]}))
        self.assertFalse(self.legacy.exists())                     # config.json is gone after migration
        with mock.patch('secret_store.open_store', return_value=self.store):
            _, _, endpoints = modem_provision.load_plan_inputs(self.legacy, mapping)
        self.assertEqual([(e['modem'], e['username'], e['password']) for e in endpoints],
                         [('modem-1', '201', PASSWORD_1)])

    def test_provisioning_reads_credentials_through_the_store(self):
        import modem_provisioning
        with mock.patch('secret_store.open_store', return_value=self.store):
            network = modem_provisioning.read_saved_network_profile(self.legacy, 'modem-1')
        self.assertEqual(network['102'], '201')
        self.assertEqual(network['103'], PASSWORD_1)
        self.assertEqual(network['100'], 'pbx.example')


if __name__ == '__main__':
    unittest.main()
