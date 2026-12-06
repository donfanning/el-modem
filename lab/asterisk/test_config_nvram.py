"""Phase S2a: AT&W, &Z, &Y and ATZ on el-modem.toml, through a real DCE."""
import unittest

import config_file
from config_file import set_nested, update
from config_nvram import TomlNvram
from modem_dce import AtDce
from test_config_file import PASSWORD_1, Workspace, at


class NvramTests(Workspace):
    def setUp(self):
        super().setUp()
        self.migrate()

    def modem(self, ident='modem-1'):
        dce = AtDce()
        dce.attach_nvram(TomlNvram(self.toml, ident, self.store))
        at(dce, 'ATE0')
        return dce

    def values(self, number=0, ident='modem-1'):
        config = config_file.load(self.toml)
        modem = next(m for m in config.modems if m.id == ident)
        return modem.profiles[number].values

    def edit(self, key, value, number=0, ident='modem-1'):
        def change(doc):
            block = next(b for b in doc['modem'] if b['id'] == ident)
            set_nested(block if number == 0 else block['profile_1'], key, value)
        update(self.toml, change)

    def test_power_up_loads_the_saved_profile(self):
        dce = self.modem()
        self.assertEqual(dce.registers[7], 45)
        self.assertEqual(dce.net[103], PASSWORD_1)
        self.assertEqual(dce.stored_numbers[0], '5551212')
        self.assertEqual(dce.icf, (3, 1))

    def test_aw_saves_the_change_and_keeps_comments(self):
        self.toml.write_text(self.toml.read_text().replace('[[modem]]', '# node one\n[[modem]]', 1))
        dce = self.modem()
        at(dce, 'ATS7=60X3&W0')
        self.assertEqual(self.values()['s7'], 60)
        self.assertEqual(self.values()['modem.result_mode'], 3)
        self.assertIn('# node one', self.toml.read_text())
        self.assertNotIn(PASSWORD_1, self.toml.read_text())
        self.assertEqual(self.modem().registers[7], 60)            # a fresh power-up sees it

    def test_a_stale_aw_keeps_a_setup_edit(self):
        dce = self.modem()
        self.edit('s8', 7)                                       # setup, after the modem read the file
        at(dce, 'ATS7=61&W0')                                     # the modem never touched S8
        self.assertEqual((self.values()['s7'], self.values()['s8']), (61, 7))

    def test_same_key_changed_both_ways_is_refused(self):
        dce = self.modem()
        self.edit('s7', 70)
        before = self.toml.read_bytes()
        self.assertIn(b'ERROR', dce.feed(b'ATS7=71&W0\r'))
        self.assertEqual(self.toml.read_bytes(), before)

    def test_atz_adopts_a_saved_change(self):
        dce = self.modem()
        at(dce, 'ATS7=33')                                        # transient
        self.edit('s7', 70)
        self.assertEqual(dce.registers[7], 33)                     # the modem keeps its transient value
        at(dce, 'ATZ')
        self.assertEqual(dce.registers[7], 70)

    def test_aw1_captures_the_running_configuration(self):
        dce = self.modem()
        at(dce, 'ATZ0S9=11&W1')
        running = {r: dce.registers[r] for r in (7, 9)}
        at(dce, 'ATZ1')
        self.assertEqual({r: dce.registers[r] for r in (7, 9)}, running)
        self.assertEqual(self.values(1)['s7'], 45)               # profile 0's value, captured into profile 1

    def test_aw0_and_aw1_with_setup_edits_in_between(self):
        dce = self.modem()
        self.edit('s8', 3, number=1)
        at(dce, 'ATS10=20&W1')
        self.assertEqual((self.values(1)['s10'], self.values(1)['s8']), (20, 3))
        self.edit('s11', 90)
        at(dce, 'ATS10=21&W0')
        self.assertEqual((self.values()['s10'], self.values()['s11']), (21, 90))
        at(dce, 'ATZ1')
        self.assertEqual((dce.registers[10], dce.registers[8]), (20, 3))

    def test_a_new_password_gets_a_new_reference_and_the_old_one_goes(self):
        dce = self.modem()
        old = self.values()['sip.password']
        at(dce, 'ATS103="brand-new"')
        self.assertEqual(self.values()['sip.password'], old)       # transient until &W
        at(dce, 'AT&W0')
        new = self.values()['sip.password']
        self.assertNotEqual(new, old)
        self.assertTrue(new.endswith('/v2'))
        self.assertEqual(self.store.get(new), 'brand-new')
        self.assertIsNone(self.store.get(old))
        self.assertNotIn('brand-new', self.toml.read_text())

    def test_an_unchanged_password_keeps_its_reference(self):
        dce = self.modem()
        old = self.values()['sip.password']
        at(dce, 'ATS7=62&W0')
        self.assertEqual(self.values()['sip.password'], old)

    def test_a_new_server_gets_its_own_account(self):
        dce = self.modem()
        at(dce, 'ATS100=other.example')
        at(dce, 'AT&W0')
        config = config_file.load(self.toml)
        one, two = config.modems
        self.assertNotIn(one.profiles[0].account, ('pbx', 'pbx-2'))
        self.assertEqual(config.accounts[one.profiles[0].account]['sip.server'], 'other.example')
        self.assertEqual(config.accounts['pbx']['sip.server'], 'pbx.example')     # profile 1 still names it

    def test_ay_sets_the_power_up_profile(self):
        dce = self.modem()
        at(dce, 'AT&Y1')
        self.assertEqual(config_file.load(self.toml).modems[0].power_up_profile, 1)
        fresh = self.modem()
        self.assertEqual(fresh.registers[7], 50)                    # profile 1
        at(fresh, 'ATZ0')
        self.assertEqual(fresh.registers[7], 45)
        at(fresh, 'ATZ')
        self.assertEqual(fresh.registers[7], 50)

    def test_stored_numbers_merge(self):
        dce = self.modem()

        def add_slot(doc):
            doc['modem'][0]['numbers']['5'] = '4441234'
        update(self.toml, add_slot)
        at(dce, 'AT&Z1=7770000')
        numbers = config_file.load(self.toml).modems[0].numbers
        self.assertEqual(numbers, {0: '5551212', 1: '7770000', 3: '9,18005550000', 5: '4441234'})

    def test_the_other_modem_is_untouched(self):
        before = self.values(ident='modem-2')
        at(self.modem(), 'ATS7=63&W0')
        self.assertEqual(self.values(ident='modem-2'), before)

    def test_a_first_aw_keeps_the_modems_own_settings(self):
        supervisor_written = dict(self.values(ident='modem-2'))
        own = {k: v for k, v in supervisor_written.items() if k.startswith(('serial.', 'sip.bind', 'sip.media',
                                                                          'instance.'))}
        (self.root / 'secrets.json').exists()
        dce = self.modem('modem-2')
        at(dce, 'ATS7=44&W0')
        after = self.values(ident='modem-2')
        self.assertEqual({k: after.get(k) for k in own}, own)
        self.assertEqual(after['s7'], 44)

    def test_aw_round_trips_without_changes(self):
        before = self.toml.read_text()
        at(self.modem(), 'AT&W0')
        self.assertEqual(self.toml.read_text(), before)


if __name__ == '__main__':
    unittest.main()
