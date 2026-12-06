"""Phase S0: the settings table covers everything, round-trips with AT, and its apply classes match the source."""
import re
import unittest
from pathlib import Path

import config_schema
from config_schema import APPLY_CLASSES, SCOPES, apply, at_command, keys, read
from modem_dce import AtDce

# A value different from the factory default for every key that has a native AT command.
SAMPLES = {'modem.echo': 0, 'modem.quiet': 1, 'modem.verbose': 0, 'modem.dtr': 3, 'modem.carrier': 0,
           'modem.flow_control': 0, 'modem.error_control': 0, 'modem.compression': 1, 'modem.auto_rate': 1,
           'modem.result_mode': 2, 'modem.result_codes': 1, 'modem.caller_id': 1, 'modem.clip': 1, 'modem.dsr': 1,
           'modem.break': 3, 'modem.guard_tone': 1, 'modem.xid_fallback': 1, 'bell212.char_bits': 11,
           'bell212.parity': 'O', 'bell212.line_type': 1, 'v23.backward_channel': 0, 'v23.loop_role': 1,
           'modem.ifc': '0,0', 'modem.icf': '3,1'}


def fresh():
    dce = AtDce()
    dce.feed(b'ATE0\r')
    return dce


class TableTests(unittest.TestCase):
    def setUp(self):
        self.table = keys()

    def test_every_profile_field_has_a_key(self):
        covered = set(config_schema.modem_settings.FIELDS.values())
        covered |= {k.field for k in self.table.values() if k.field}
        missing = set(AtDce.PROFILE_FIELDS) - covered
        self.assertEqual(missing, set(), 'every field AT&W saves must have a configuration key')

    def test_classes_scopes_and_secrets(self):
        for key in self.table.values():
            with self.subTest(key=key.name):
                self.assertIn(key.apply, APPLY_CLASSES)
                self.assertIn(key.scope, SCOPES)
        self.assertEqual({k.name for k in self.table.values() if k.secret}, {'sip.password', 'iax.password'})
        self.assertEqual(self.table['sip.server'].scope, 'account')
        self.assertEqual(self.table['sip.user'].scope, 'modem', 'credentials are per modem')
        self.assertEqual(self.table['sip.password'].scope, 'modem')

    def test_keys_without_a_native_command_say_so(self):
        self.assertIsNone(at_command('display.lamps', 'classic', self.table))
        self.assertEqual(self.table['display.lamps'].at, '')
        self.assertFalse(self.table['display.lamps'].cfg)

    def test_at_and_table_agree_both_ways(self):
        for name, value in SAMPLES.items():
            if name not in self.table:
                continue                    # a setting this branch does not have
            with self.subTest(key=name):
                command = at_command(name, value, self.table)
                self.assertIsNotNone(command, f'{name} needs a native AT command')
                by_at = fresh()
                self.assertNotIn(b'ERROR', by_at.feed(command.encode() + b'\r'), command)
                self.assertEqual(str(read(by_at, name, self.table)), str(value), f'{command} then read')
                by_table = fresh()
                apply(by_table, name, value, self.table)
                self.assertEqual(str(read(by_table, name, self.table)), str(value), f'apply then read')
                self.assertEqual(read(by_table, name, self.table), read(by_at, name, self.table))

    def test_s_registers_round_trip(self):
        for register in (0, 2, 7, 10, 12):
            with self.subTest(register=register):
                dce = fresh()
                dce.feed(f'ATS{register}=33\r'.encode())
                self.assertEqual(read(dce, f's{register}', self.table), 33)
                self.assertIn(b'33', dce.feed(f'ATS{register}?\r'.encode()))

    def test_invalid_values_are_refused(self):
        with self.assertRaises(ValueError):
            apply(fresh(), 'modem.result_codes', 4, self.table)
        with self.assertRaises(ValueError):
            apply(fresh(), 'bell212.parity', 'X', self.table)
        with self.assertRaises(ValueError):                  # refused by AT+ICF without a port that offers format 4
            apply(fresh(), 'modem.icf', '4,3', self.table)
        self.assertIn(b'ERROR', fresh().feed(b'AT+ICF=4,3\r'))


SOURCE = Path(__file__).with_name('modem_dce.py').read_text(encoding='utf-8')


def reading_functions(attribute):
    """The functions in modem_dce.py that read ``.attribute`` (not counting plain assignments or the profile lists)."""
    functions, current, out = [], None, set()
    for line in SOURCE.splitlines():
        m = re.match(r'(\s*)def (\w+)\(', line)
        if m:
            depth = len(m.group(1))
            functions = [(d, n) for d, n in functions if d < depth] + [(depth, m.group(2))]
            continue
        if re.search(rf'\.{attribute}\b', line) and not re.search(rf'\.{attribute}\s*=(?!=)', line):
            if 'PROFILE_FIELDS' in line:
                continue
            out.add(functions[-1][1] if functions else '<module>')
    return out


# Where a call starts or connects; a next_call setting may be read only here (and in AT parsing and &V/ATI).
CALL_START = {'start_online_session', 'set_bell_dte_framing', 'post', 'notify_call_progress', 'busy_detect_enabled',
              'software_test_loop_action'}           # AT&T starts a local test session the way a call does
AT_SIDE = {'_execute', 'feed', '_profile_snapshot', '_normalize_stored_settings', '_ati', '_active_settings',
           '_setting_lines', '_factory_reset', 'load_profiles', '_load_profile', '__init__'}


class PickListTests(unittest.TestCase):
    """Settings with a few fixed values are picked from a list; each listed value must be one the modem takes."""

    def setUp(self):
        self.table = keys()

    def test_every_labelled_value_is_one_the_modem_accepts(self):
        for name, labels in config_schema.VALUE_LABELS.items():
            if name not in self.table:
                continue                                    # a setting this branch does not have
            key = self.table[name]
            for value in labels:
                with self.subTest(key=name, value=value):
                    key.check(value)
                    if key.at and key.at != '+MS':
                        apply(fresh(), name, value, self.table)     # the AT parser refuses nothing listed

    def test_meanings_fit_an_80_column_dialog(self):
        for name, labels in config_schema.VALUE_LABELS.items():
            for value, label in labels.items():
                with self.subTest(key=name, value=value):
                    self.assertLessEqual(len(label), 50)

    def test_modulations_and_rates_match_the_ms_command(self):
        from modem_dce import MS_MODULATIONS
        self.assertEqual(set(config_schema.MODULATIONS), set(MS_MODULATIONS))
        for standard, rates in config_schema.STANDARD_RATES.items():
            for rate in rates:
                with self.subTest(standard=standard, rate=rate):
                    dce = fresh()
                    self.assertIn(b'OK', dce._execute(f'AT+MS={standard},1,300,{rate}'))
        self.assertEqual(config_schema.STANDARD_RATES['V92'][0], '56000')

    def test_error_control_says_what_the_modem_does(self):
        labels = dict(config_schema.pick_list(self.table['modem.error_control']))
        self.assertEqual(sorted(labels), ['0', '1', '2', '3'])
        self.assertIn('MNP', labels['2'])
        self.assertIn('V.42', labels['3'])
        self.assertIn('El-Modem', labels['1'])

    def test_small_ranges_are_lists_and_wide_ones_typed(self):
        self.assertEqual([v for v, _ in config_schema.pick_list(self.table['modem.flow_control'])],
                         [str(n) for n in range(7)])
        self.assertIsNone(config_schema.pick_list(self.table['s7']))
        self.assertIsNone(config_schema.pick_list(self.table['sip.server']))
        self.assertIn(('V92', config_schema.VALUE_LABELS['modem.modulation']['V92']),
                      config_schema.pick_list(self.table['modem.modulation']))

    def test_written_text_is_checked(self):
        good = {'sip.server': ['pbx.example.com', '192.168.1.254', '[::1]'], 'sip.port': ['5060'],
                'sip.user': ['301', 'modem.1'], 'sip.registrar': ['sip:pbx.example.com:5060', 'pbx'],
                'sip.caller_number': ['+15551230000'], 'sip.bind_host': ['127.0.0.1'], 'modem.modulation': ['V34'],
                'modem.ifc': ['2,2']}
        bad = {'sip.server': ['pbx example', 'pbx:5060', '-pbx'], 'sip.port': ['0', '70000', 'x'],
               'sip.user': ['30 1', 'a' * 65], 'sip.caller_number': ['555-1230'], 'sip.bind_host': ['localhost'],
               'modem.modulation': ['V99', 'v34'], 'modem.ifc': ['2']}
        for name, values in good.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    self.table[name].check(value)
        for name, values in bad.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.table[name].check(value)

    def test_loading_stays_lenient(self):
        self.assertEqual(self.table['sip.server'].parse('pbx:5060'), 'pbx:5060')


class AuditTests(unittest.TestCase):
    """plans/el-modem-setup-s0-audit.md, kept true by reading the source again."""

    def test_next_call_settings_are_read_only_when_a_call_starts(self):
        table = keys()
        attributes = dict(config_schema.modem_settings.FIELDS)
        attributes.update({k.name: k.field for k in table.values() if k.field})
        for name, attribute in attributes.items():
            if table[name].apply != 'next_call':
                continue
            with self.subTest(key=name):
                readers = reading_functions(attribute) - AT_SIDE
                self.assertTrue(readers, f'{name}: nothing reads {attribute}; it would be stored, not next_call')
                self.assertLessEqual(readers, CALL_START,
                                     f'{name} ({attribute}) is also read in {readers - CALL_START}: not next_call')

    def test_stored_registers_are_read_nowhere(self):
        table = keys()
        for name, key in table.items():
            if not re.fullmatch(r's\d+', name):
                continue
            register = int(name[1:])
            reads = re.findall(rf'registers\[{register}\](?!\s*=[^=])|registers\.get\({register}\b', SOURCE)
            with self.subTest(register=register):
                if key.apply == 'stored':
                    self.assertEqual(reads, [], f'S{register} is read somewhere: give it an apply class')
                else:
                    self.assertTrue(reads, f'S{register} is classed {key.apply} but nothing reads it')


if __name__ == '__main__':
    unittest.main()
