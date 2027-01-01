"""Phase S2a: AT&W, &Z, &Y and ATZ on el-modem.toml, through a real DCE."""
import itertools
import os
import re
import threading
import unittest
from unittest import mock

import config_file
import config_schema
from config_file import set_nested, update
from config_nvram import TomlNvram
from modem_dce import AtDce
from secret_store import Journal, reference
from test_config_file import PASSWORD_1, Workspace, at


class NvramTests(Workspace):
    def setUp(self):
        super().setUp()
        self.migrate()

    def modem(self, ident='modem-1', **port):
        dce = AtDce(**port)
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

    def test_what_the_file_does_not_name_is_at_the_factory_setting(self):
        """In the environment a modem runs in, power-up and ATZ give what AT&F gives, except for what the file says."""
        from el_modem import worker_runtime_environment
        with mock.patch.dict(os.environ, worker_runtime_environment({}), clear=False):
            table = config_schema.keys()
            named = set(self.values()) | {n for n, k in table.items() if k.scope in ('account', 'display') or k.secret}
            dce = self.modem()

            def settings():
                return {n: config_schema.read(dce, n, table) for n in table if n not in named and n != 'modem.echo'}
            power_up = settings()
            at(dce, 'ATZ')
            after_atz = settings()
            at(dce, 'AT&F')
            self.assertEqual(power_up, settings())
            self.assertEqual(after_atz, settings())
            self.assertEqual(power_up['modem.auto_rate'], 2)

    def test_the_status_message_does_not_make_the_list_of_all_settings(self):
        """It asks once a second whether anything is unsaved, on the thread that receives. The list was made again for
        every register, 2 to 4 ms in all: up to a fifth of a packet."""
        import modem_settings
        dce = self.modem()
        dce.registers[7] = 99
        with mock.patch.object(modem_settings, 'registry', side_effect=AssertionError('the whole list')):
            self.assertTrue(dce.nvram.status(dce)['unsaved'])
            dce.registers[7] = 45
            self.assertFalse(dce.nvram.status(dce, now=float('inf'))['unsaved'])

    def test_registers_are_read_by_their_own_name_only(self):
        import modem_settings
        dce = self.modem()
        for name in modem_settings.registry(dce):
            if re.fullmatch(r's\d+', name):
                self.assertEqual(modem_settings.read(dce, name), dce.registers[int(name[1:])])
        for name in ('s1', 's07', 's9999', 's', 's-1'):         # S1 counts rings: it is no setting
            with self.assertRaisesRegex(ValueError, 'unknown setting'):
                modem_settings.read(dce, name)

    def test_automatic_rate_changes_switched_off_stay_off(self):
        from el_modem import worker_runtime_environment
        with mock.patch.dict(os.environ, worker_runtime_environment({}), clear=False):
            dce = self.modem()
            at(dce, 'AT%E0')
            at(dce, 'AT&W')
            self.assertEqual(self.values()['modem.auto_rate'], 0)
            again = self.modem()
            self.assertEqual(again.auto_rate_mode, 0)
            at(again, 'ATZ')
            self.assertEqual(again.auto_rate_mode, 0)

    PORT = dict(supports_hardware_flow_control=True, dte_character_formats=(1, 2, 3, 4, 5, 6),
                dte_parity_values=(0, 1, 2, 3), set_dte_character_format=lambda *_: True)

    def test_a_port_with_flow_control_lines_powers_up_using_them(self):
        """The file names no flow control: the modem has its port's, not that of a modem object without a port."""
        self.edit('modem.icf', '3,3')
        dce = self.modem(**self.PORT)
        self.assertEqual(dce.ifc, (2, 2))
        at(dce, 'ATZ')
        self.assertEqual(dce.ifc, (2, 2))
        self.assertFalse(dce.nvram.status(dce)['unsaved'])
        at(dce, 'AT&W')
        self.assertNotIn('modem.ifc', self.values())
        self.assertEqual(self.modem().ifc, (0, 0))            # the same file on a port without the lines

    def test_flow_control_and_framing_of_a_real_port_are_saved(self):
        for flow, framing in (('0,0', '1,3'), ('1,1', '2,0'), ('0,2', '5,1')):
            with self.subTest(flow=flow, framing=framing):
                dce = self.modem(**self.PORT)
                at(dce, f'AT+IFC={flow}')
                at(dce, f'AT+ICF={framing}')
                self.assertTrue(dce.nvram.status(dce, now=1e9)['unsaved'])
                at(dce, 'AT&W')
                values = self.values()
                self.assertEqual((values['modem.ifc'], values['modem.icf']), (flow, framing))
                again = self.modem(**self.PORT)
                at(again, 'ATZ')
                self.assertEqual((again.ifc, again.icf), (dce.ifc, dce.icf))

    def test_a_changed_flow_control_reaches_a_running_modem(self):
        dce = self.modem(**self.PORT)
        self.edit('modem.ifc', '0,2')
        dce.nvram.reload_live(dce)
        self.assertEqual(dce.ifc, (0, 2))

    def test_an_untouched_aw_does_not_pin_a_default_that_changed_meanwhile(self):
        self.write_defaults(0)
        dce = self.modem()
        self.write_defaults(2)
        at(dce, 'AT&W')
        self.assertNotIn('modem.auto_rate', self.values())
        dce.nvram.reload_live(dce)
        self.assertEqual(dce.auto_rate_mode, 2)
        at(dce, 'AT%E1&W')
        self.assertEqual(self.values()['modem.auto_rate'], 1)

    def write_defaults(self, value, key='modem.auto_rate'):
        update(self.toml, lambda doc: set_nested(doc['defaults'], key, value))

    def test_an_untouched_aw_keeps_a_changed_program_setting(self):
        self.write_defaults('1', 'recording.enabled')
        dce = self.modem()
        self.write_defaults('0', 'recording.enabled')
        at(dce, 'AT&W')
        self.assertNotIn('recording.enabled', self.values())

    def test_an_untouched_aw_keeps_a_changed_account(self):
        details = {'sip.server': 'new.example', 'sip.port': '5070'}
        for old, new, name in (('pbx.example', 'new.example', 'pbx'), ('pbx', 'office', 'office')):
            with self.subTest(old=old, new=new):
                dce = self.modem()
                self.toml.write_text(re.sub(rf'(account\.|account = "|server = "){re.escape(old)}\b', rf'\g<1>{new}',
                                            self.toml.read_text()))
                before = config_file.load(self.toml)
                at(dce, 'AT&W')
                config = config_file.load(self.toml)
                self.assertEqual(config.accounts, before.accounts)
                self.assertEqual(next(m for m in config.modems if m.id == 'modem-1').profiles[0].account, name)
                self.assertEqual(config.accounts[name], details)

    def test_every_further_aw_keeps_what_another_program_changed(self):
        """What counts as our change is measured against what this modem runs with, not against what the file holds."""
        dce = self.modem()
        self.edit('s8', 9)
        self.edit('modem.auto_rate', 1)
        self.toml.write_text(self.toml.read_text().replace('pbx.example', 'new.example'))
        password = reference('modem-1', 0, 'sip.password', 7)
        self.store.put(password, 'set-by-setup')
        self.store.delete(self.values()['sip.password'])       # setup removes the one it replaces
        self.edit('sip.password', password)
        wanted, accounts = self.values(), config_file.load(self.toml).accounts
        for again in range(3):
            at(dce, 'AT&W')
            self.assertEqual(self.values(), wanted, again)
            self.assertEqual(config_file.load(self.toml).accounts, accounts, again)
        with self.assertRaises(AssertionError):
            at(dce, 'ATS8=12&W')                               # changed here and there: refused, as ever
        at(dce, 'ATZ')
        self.assertEqual((dce.registers[8], dce.auto_rate_mode, dce.net[100], dce.net[103]),
                         (9, 1, 'new.example', 'set-by-setup'))
        at(dce, 'ATS8=12&W')
        self.assertEqual(self.values()['s8'], 12)

    def test_every_further_stored_number_keeps_the_others(self):
        dce = self.modem()
        update(self.toml, lambda doc: doc['modem'][0]['numbers'].__setitem__('2', '555'))
        for slot in (1, 3):
            at(dce, f'AT&Z{slot}=18005550{slot}')
        config = config_file.load(self.toml)
        self.assertEqual(sorted(config.modems[0].numbers), [0, 1, 2, 3])

    def test_a_new_account_does_not_take_the_name_of_a_renamed_one(self):
        dce = self.modem()
        self.toml.write_text(re.sub(r'(account\.|account = ")pbx\b', r'\g<1>office', self.toml.read_text()))
        at(dce, 'ATS100=local')
        at(dce, 'AT&W')
        config = config_file.load(self.toml)
        name = config.modems[0].profiles[0].account
        self.assertEqual(config.accounts[name]['sip.server'], 'local')
        self.assertEqual(config.accounts['office']['sip.server'], 'pbx.example')
        self.assertEqual(self.modem().net[100], 'local')

    def test_an_account_is_compared_by_its_details_not_by_its_name(self):
        """Another program renamed this modem's account and gave its old name to another server."""
        for server in ('local', 'third.example'):
            with self.subTest(server=server):
                dce = self.modem()
                text = re.sub(r'(account\.|account = ")pbx\b', r'\g<1>office', self.toml.read_text())
                self.toml.write_text(text + '\n[account.pbx]\nsip.server = "local"\n')
                at(dce, f'ATS100={server}')
                at(dce, 'AT&W')
                self.assertEqual(self.modem().net[100], server)
                self.assertEqual(config_file.load(self.toml).accounts['office']['sip.server'], 'pbx.example')
                self.tearDown()
                self.setUp()

    def test_two_different_changes_of_one_account_are_refused(self):
        dce = self.modem()
        self.toml.write_text(self.toml.read_text().replace('pbx.example', 'new.example'))
        before = self.toml.read_bytes()
        at(dce, 'ATS100=local')
        self.assertIn(b'ERROR', dce.feed(b'AT&W\r'))
        self.assertEqual(self.toml.read_bytes(), before)
        at(dce, 'ATS100=new.example')                          # the same change here and there is none
        at(dce, 'AT&W')
        self.assertEqual(self.toml.read_bytes(), before)

    def test_aw_restores_a_password_the_store_lost(self):
        dce = self.modem()
        self.store.delete(self.values()['sip.password'])
        at(dce, 'ATZ')                                         # a store that does not answer: the copy in memory
        self.assertEqual(dce.net[103], PASSWORD_1)
        with self.assertRaises(ValueError):                    # a refused reload, not the end of the modem
            dce.nvram.reload_live(dce)
        at(dce, 'AT&W')
        self.assertEqual(self.modem().net[103], PASSWORD_1)

    def test_a_password_another_modem_saves_meanwhile_is_not_cleaned_up(self):
        one, two = self.modem(), self.modem('modem-2')
        at(one, 'ATS103=first')
        at(two, 'ATS103=second')
        other = threading.Thread(target=at, args=(two, 'AT&W'))
        reconcile = Journal.reconcile

        def interleaved(*args, **kw):
            if other.ident is None:                            # the other AT&W starts between our reading and deleting
                other.start()
                other.join(0.5)
            return reconcile(*args, **kw)
        with mock.patch.object(Journal, 'reconcile', interleaved):
            at(one, 'AT&W')
            other.join(20)
        self.assertEqual(self.modem().net[103], 'first')
        self.assertEqual(self.modem('modem-2').net[103], 'second')

    def test_a_password_removed_leaves_the_store(self):
        dce = self.modem()
        before = self.values()['sip.password']
        at(dce, 'ATS103=')
        at(dce, 'AT&W')
        self.assertNotIn('sip.password', self.values())
        self.assertIsNone(self.store.get(before))

    def test_a_password_set_elsewhere_that_cannot_be_read_is_not_replaced(self):
        """Another program gave a new server and a new password: the old password must not go to the new server."""
        dce = self.modem()
        self.toml.write_text(self.toml.read_text().replace('pbx.example', 'new.example'))
        ref = reference('modem-1', 0, 'sip.password', 7)
        self.edit('sip.password', ref)
        for lost in (True, False, True):                       # not in the store, there, and lost again
            if not lost:
                self.store.put(ref, 'theirs')
            else:
                self.store.delete(ref)
            at(dce, 'AT&W')
            self.assertEqual(self.values()['sip.password'], ref)
        before = self.toml.read_bytes()
        at(dce, 'ATS103=mine')
        self.assertIn(b'ERROR', dce.feed(b'AT&W\r'))           # changed here and there
        self.assertEqual(self.toml.read_bytes(), before)

    def test_a_password_never_goes_beside_a_server_it_was_not_given_for(self):
        def server(name):
            self.toml.write_text(re.sub(r'server = "[a-z.]*"', f'server = "{name}"', self.toml.read_text()))
        dce = self.modem()
        server('new.example')
        at(dce, 'ATS103=for-old')                              # the password here, the server elsewhere
        self.assertIn(b'ERROR', dce.feed(b'AT&W\r'))
        self.edit('sip.password', self.values()['sip.password'])
        at(dce, 'ATZ')
        ref = self.values()['sip.password']
        server('newer.example')
        self.store.delete(ref)                                 # the server elsewhere, and the password lost
        at(dce, 'AT&W')
        self.assertEqual(self.values()['sip.password'], ref)
        self.assertIsNone(self.store.get(ref))
        self.store.put(ref, 'again')
        at(dce, 'ATZ')
        self.edit('sip.password', reference('modem-1', 0, 'sip.password', 9))
        self.store.put(self.values()['sip.password'], 'rotated')
        at(dce, 'ATS100=mine.example')                         # the server here, the password elsewhere
        self.assertIn(b'ERROR', dce.feed(b'AT&W\r'))

    def test_a_factory_value_written_out_is_no_change(self):
        self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        at(dce, 'ATS103=mine')
        self.edit('sip.user', '')
        at(dce, 'AT&W')
        self.assertEqual(self.modem().net[103], 'mine')

    def test_a_factory_value_written_out_does_not_refuse_our_change_of_it(self):
        for key, command, read in (('sip.user', 'ATS102=alice', lambda dce: dce.net[102] == 'alice'),
                                   ('s7', 'ATS7=61', lambda dce: dce.registers[7] == 61)):
            factory = '' if key == 'sip.user' else AtDce().registers[7]
            for before, after in (('', f'{key} = {factory!r}\n'), (f'{key} = {factory!r}\n', '')):
                with self.subTest(key=key, before=before):
                    head = "schema = 1\n[[modem]]\nid = 'modem-1'\n"
                    self.toml.write_text(head + before)
                    dce = self.modem()
                    at(dce, command)
                    self.toml.write_text(head + after)
                    self.assertIn(b'OK', dce.feed(b'AT&W\r'))
                    self.assertTrue(read(self.modem()))

    def test_an_override_taken_out_for_another_default_is_a_change(self):
        head, modem = "schema = 1\n[defaults]\ns7 = {}\n", "[[modem]]\nid = 'modem-1'\n"
        for default, override, command, answer, s7 in ((50, '', 'ATS7=60', b'ERROR', 50),       # not what we set
                                                       (70, '', 'ATS7=70', b'OK', 70),          # the same change
                                                       (50, 's7 = 45\n', 'ATS7=60', b'OK', 60),  # another default only
                                                       (50, 's7 = 60\n', 'ATS7=60', b'OK', 60)):
            with self.subTest(default=default, override=override):
                self.toml.write_text(head.format(60) + modem + 's7 = 45\n')
                dce = self.modem()
                at(dce, command)
                self.toml.write_text(head.format(default) + modem + override)
                self.assertIn(answer, dce.feed(b'AT&W\r'))
                self.assertEqual(self.modem().registers[7], s7)

    def test_a_standard_set_here_and_a_limit_set_elsewhere_are_refused(self):
        with mock.patch.dict(os.environ, {'EL_MODEM_FACTORY_NATIVE': '1'}):
            self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
            dce = self.modem()
            self.edit('modem.max_rate', 9600)
            at(dce, 'AT+MS=V92')                               # 33600 -> 56000 with it
            self.assertIn(b'ERROR', dce.feed(b'AT&W\r'))

    def test_a_quoted_key_is_the_same_key(self):
        head = "schema = 1\n[[modem]]\nid = 'modem-1'\n"
        for written in ("'sip.user' = 'alice'\n", "'s7' = 45\n'sip.user' = 'alice'\nsip.bind_port = 5070\n",
                        "sip.user = 'bob'\n'sip.user' = 'alice'\n"):
            with self.subTest(written=written):
                self.toml.write_text(head + written)
                dce = self.modem()
                self.assertEqual(dce.net[102], 'alice')
                at(dce, 'ATS102=carol')
                at(dce, 'AT&W')
                self.assertEqual(self.modem().net[102], 'carol')
                at(dce, 'ATS102=')
                at(dce, 'AT&W')
                self.assertEqual(self.modem().net[102], '')
                self.assertNotIn('alice', self.toml.read_text())

    def test_the_factory_settings_switch_off_a_program_setting_the_defaults_give(self):
        self.toml.write_text("schema = 1\n[defaults]\nrecording.enabled = '1'\ndsp.eq_span = 24\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        at(dce, 'AT&F')
        for _ in range(3):                                          # and every further one leaves it so
            at(dce, 'AT&W')
            self.assertEqual(self.values()['recording.enabled'], '0')
            self.assertNotIn('dsp.eq_span', self.values())          # what [defaults] gives is the product's own
        self.assertEqual(self.modem().extended_settings['recording.enabled'], '0')

    def test_a_limit_kept_beside_our_standard_is_kept_by_every_further_aw(self):
        with mock.patch.dict(os.environ, {'EL_MODEM_FACTORY_NATIVE': '0'}):
            self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\nmodem.modulation = 'V34'\n")
            dce = self.modem()
            at(dce, 'AT+MS=V32B')
            self.edit('modem.max_rate', 14400)
            for _ in range(3):
                self.assertIn(b'OK', dce.feed(b'AT&W\r'))
                self.assertEqual(self.values()['modem.max_rate'], 14400)

    def test_a_password_only_an_unknown_key_names_stays(self):
        dce = self.modem()
        ref = self.values()['sip.password']
        self.toml.write_text(self.toml.read_text().replace('id = "modem-1"\n',
                                                           f'id = "modem-1"\nfuture.password = "{ref}"\n', 1))
        at(dce, 'ATS103=')
        at(dce, 'AT&W')
        self.assertEqual(self.store.get(ref), PASSWORD_1)
        at(dce, 'ATS103=another')
        at(dce, 'AT&W')                                        # under a reference nothing else uses
        self.assertNotEqual(self.values()['sip.password'], ref)
        self.assertEqual(self.store.get(ref), PASSWORD_1)

    def test_an_untouched_aw_keeps_a_rate_limit_removed(self):
        for name, value in (('modem.max_rate', 9600), ('modem.modulation', 'V92')):
            with self.subTest(name=name):
                self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
                self.edit(name, value)
                dce = self.modem()
                update(self.toml, lambda doc: config_file.remove_nested(doc['modem'][0], name))
                for _ in range(2):
                    at(dce, 'AT&W')
                    self.assertNotIn(name, self.values())

    def test_a_standard_is_saved_with_the_limit_it_runs_with(self):
        """The limit came from [defaults], which another program raises to the old standard's top meanwhile."""
        self.toml.write_text("schema = 1\n[defaults]\nmodem.max_rate = 9600\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        self.write_defaults(14400, 'modem.max_rate')
        at(dce, 'AT+MS=V92')
        at(dce, 'AT&W')
        self.assertEqual(self.modem().ms['max'], 9600)

    def test_an_untouched_aw_keeps_a_changed_default_rate(self):
        """The +MS values a saved profile spells out are not those [defaults] gives."""
        self.toml.write_text("schema = 1\n[defaults]\nmodem.max_rate = 14400\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        self.write_defaults(9600, 'modem.max_rate')
        for _ in range(2):
            at(dce, 'AT&W')
            self.assertNotIn('modem.max_rate', self.values())
        self.assertIn('modem.modulation', self.values())       # the factory standard depends on who reads the file
        self.assertEqual(self.modem().ms['max'], 9600)

    def test_an_untouched_aw_keeps_a_standard_set_meanwhile(self):
        self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        self.edit('modem.modulation', 'V92')
        at(dce, 'AT&W')
        again = self.modem()
        self.assertEqual((again.ms['mod'], again.ms['max']), ('V92', 56000))

    def test_the_rate_saved_is_the_rate_after_power_up(self):
        settings = itertools.product(
            ('0', '1'), ('', 'modem.max_rate = 33600', 'modem.max_rate = 9600', 'modem.max_rate = 56000',
                         'modem.modulation = "V92"', 'modem.modulation = "V92"\nmodem.max_rate = 33600'),
            ('AT+MS=V92,1,300,33600', 'AT+MS=V34', 'AT+MS=V34,1,300,33600', 'AT+MS=V92,1,300,56000',
             'AT+MS=V32B,0,4800,14400', 'AT'))
        for native, defaults, command in settings:
            with mock.patch.dict(os.environ, {'EL_MODEM_FACTORY_NATIVE': native}):
                with self.subTest(native=native, defaults=defaults, command=command):
                    self.toml.write_text(f"schema = 1\n[defaults]\n{defaults}\n[[modem]]\nid = 'modem-1'\n")
                    dce = self.modem()
                    at(dce, command)
                    at(dce, 'AT&W')
                    self.assertEqual(self.modem().ms, dce.ms)

    def test_a_key_this_version_does_not_know_stays(self):
        dce = self.modem()
        self.toml.write_text(self.toml.read_text().replace('id = "modem-1"\n', 'id = "modem-1"\nfuture_key = 5\n'
                                                           'modem.future = "x"\n', 1))
        before = self.toml.read_bytes()
        at(dce, 'AT&W')
        self.assertEqual(self.toml.read_bytes(), before)

    def test_the_files_defaults_reach_a_profile_never_saved(self):
        self.toml.write_text("schema = 1\n[defaults]\ns8 = 9\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        at(dce, 'ATE1')
        at(dce, 'AT&Y1')
        self.assertFalse(dce.nvram.status(dce, now=1e9)['unsaved'])
        self.assertEqual(self.modem().registers[8], 9)

    def test_an_account_this_modem_made_can_be_edited(self):
        self.toml.write_text("schema = 1\n[[modem]]\nid = 'modem-1'\n")
        dce = self.modem()
        at(dce, 'ATS100=local')
        at(dce, 'AT&W')
        self.toml.write_text(self.toml.read_text().replace('local', 'server.example'))
        before = config_file.load(self.toml).accounts
        for _ in range(2):
            at(dce, 'AT&W')
            self.assertEqual(config_file.load(self.toml).accounts, before)
        dce.nvram.reload_live(dce)
        self.assertEqual(dce.net[100], 'server.example')

    def test_an_account_that_spells_out_a_factory_value_is_still_ours(self):
        self.toml.write_text("schema = 1\n[account.home]\nsip.server = 'pbx.example'\nsip.port = '5060'\n"
                             "[account.plain]\nsip.port = '5060'\n"
                             "[[modem]]\nid = 'modem-1'\naccount = 'home'\n[[modem]]\nid = 'modem-2'\naccount = 'plain'\n")
        for ident, name in (('modem-1', 'home'), ('modem-2', 'plain')):
            at(self.modem(ident), 'AT&W')
            config = config_file.load(self.toml)
            self.assertEqual(sorted(config.accounts), ['home', 'plain'])
            self.assertEqual(next(m for m in config.modems if m.id == ident).profiles[0].account, name)

    def test_the_port_follows_a_framing_from_the_file(self):
        dce = self.modem(**self.PORT)
        dce.take_pending_dte_character_format()                # power-up: the program sets the port to the saved one
        self.assertIsNone(dce.take_pending_dte_character_format())
        self.edit('modem.icf', '5,1')
        dce.nvram.reload_live(dce)
        self.assertEqual(dce.take_pending_dte_character_format(), (5, 1))
        self.assertIsNone(dce.take_pending_dte_character_format())
        at(dce, 'AT+ICF=1,3')
        self.assertEqual(dce.take_pending_dte_character_format(), (1, 3))
        at(dce, 'ATZ')
        self.assertEqual(dce.take_pending_dte_character_format(), (5, 1))

    def test_another_power_up_profile_shows_as_unsaved(self):
        dce = self.modem()
        at(dce, 'AT&W0')
        at(dce, 'AT%E1&W1')
        at(dce, 'ATZ')
        self.assertFalse(dce.nvram.status(dce, now=1e9)['unsaved'])
        at(dce, 'AT&Y1')
        self.assertTrue(dce.nvram.status(dce, now=1e9)['unsaved'])
        at(dce, 'ATZ')
        self.assertFalse(dce.nvram.status(dce, now=2e9)['unsaved'])
        self.assertEqual(dce.auto_rate_mode, 1)

    def test_the_files_defaults_reach_a_modem_without_settings_of_its_own(self):
        self.toml.write_text("schema = 1\n[defaults.modem]\nauto_rate = 0\n[defaults.recording]\nenabled = '1'\n"
                             "[[modem]]\nid = 'modem-1'\n[modem.serial]\nbackend = 'tcp'\ntcp_port = 9101\n")
        from el_modem import worker_runtime_environment
        with mock.patch.dict(os.environ, worker_runtime_environment({}), clear=False):
            dce = self.modem()
            self.assertEqual(dce.auto_rate_mode, 0)
            self.assertEqual(dce.extended_settings['recording.enabled'], '1')
            at(dce, 'AT&F')
            at(dce, 'ATZ')
            self.assertEqual(dce.auto_rate_mode, 0)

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
