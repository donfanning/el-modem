"""Phase S7: AT+MS=V90 / V92 select the PCM caller the chain already has, with the built-in profile."""
import unittest
from unittest import mock

import modem_dce
from modem_dce import AtDce, attach_ms_pcm_caller, builtin_pcm_caller_profile, line_from_ms


def at(dce, line):
    return dce.feed(line.encode() + b'\r')


class MsPcmTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(modem_dce, 'warm_pcm_caller_in_background')
        self.warm = patcher.start()
        self.addCleanup(patcher.stop)
        self.dce = AtDce()
        at(self.dce, 'ATE0')

    def test_ms_accepts_v90_and_v92_with_56k(self):
        self.assertIn(b'OK', at(self.dce, 'AT+MS=V92,1,300,56000'))
        self.assertEqual(self.dce.ms, {'mod': 'V92', 'auto': 1, 'min': 300, 'max': 56000})
        self.assertIn(b'+MS: V92,1,300,56000', at(self.dce, 'AT+MS?'))
        self.assertIn(b'OK', at(self.dce, 'AT+MS=V90'))
        self.assertTrue(self.warm.called)
        self.assertIn(b'V90,V92', at(self.dce, 'AT+MS=?'))

    def test_56k_is_only_for_pcm(self):
        self.assertIn(b'ERROR', at(self.dce, 'AT+MS=V34,1,300,56000'))
        self.assertIn(b'ERROR', at(self.dce, 'AT+MS=V92,1,300,64000'))

    def test_line_is_v34_automode_with_a_pcm_marker(self):
        line = line_from_ms({'mod': 'V92', 'auto': 1, 'min': 300, 'max': 56000})
        plain = line_from_ms({'mod': 'V34', 'auto': 1, 'min': 300, 'max': 33600})
        self.assertEqual(line.pop('ms_pcm'), 'V92')
        self.assertEqual(line, plain)

    def test_an_outgoing_call_gets_the_builtin_profile_an_incoming_one_does_not(self):
        line = line_from_ms({'mod': 'V92', 'auto': 1, 'min': 300, 'max': 56000})
        out = attach_ms_pcm_caller(line, 'originate', None)
        self.assertNotIn('ms_pcm', out)
        self.assertTrue(out['chain']['v90_analogue_caller']['v92_pcm_upstream'])
        incoming = attach_ms_pcm_caller(line, 'answer', None)
        self.assertNotIn('v90_analogue_caller', incoming['chain'])
        self.assertNotIn('ms_pcm', incoming)

    def test_an_explicit_profile_wins(self):
        line = line_from_ms({'mod': 'V90', 'auto': 1, 'min': 300, 'max': 56000})
        out = attach_ms_pcm_caller(line, 'originate', {'given': True})
        self.assertNotIn('v90_analogue_caller', out['chain'])

    def test_a_missing_builtin_profile_ends_the_call_with_a_reason(self):
        line = line_from_ms({'mod': 'V92', 'auto': 1, 'min': 300, 'max': 56000})
        with mock.patch('builtins.open', side_effect=FileNotFoundError('profiles/x.json')):
            with self.assertRaisesRegex(ValueError, 'built-in analogue-caller profile cannot be read'):
                attach_ms_pcm_caller(line, 'originate', None)

    def test_transmit_backlog_reads_both_kinds_of_engine(self):
        class MethodEngine:
            def pending_bits(self):
                return 12

        class PropertyEngine:                   # the V.90/V.92 digital engines
            @property
            def pending_bits(self):
                return 34
        self.assertEqual(modem_dce._V22Transmitter(MethodEngine()).pending(), 12)
        self.assertEqual(modem_dce._V22Transmitter(PropertyEngine()).pending(), 34)

    def test_a_pcm_call_names_v92_only_when_it_was_negotiated(self):
        from types import SimpleNamespace
        def name_for(engine):
            session = SimpleNamespace(_line_mode='chain', _auto=None, _v22=engine, mode=None)
            return modem_dce.OnlineAudioSession.modulation_name.fget(session)
        Caller = type('V90AnalogueCallerPhase2Engine', (), {})
        Digital = type('V90DigitalPhase2Engine', (), {})
        plain, v92_caller = Caller(), Caller()
        v92_caller._v92_selected = True
        digital_v90, digital_v92 = Digital(), Digital()
        digital_v90.v92_report = {'negotiated': False}
        digital_v92.v92_report = {'negotiated': True}
        self.assertEqual([name_for(e) for e in (plain, v92_caller, digital_v90, digital_v92)],
                         ['V.90', 'V.92', 'V.90', 'V.92'])
        self.assertEqual(modem_dce.usr_modulation_token('V.92'), 'V92')
        # V.90 9.2.2.1.9: INFO1a chose V.34, on either side; the call is V.34 (CONNECT .../V34/...).
        fell_back, digital_fell_back = Caller(), Digital()
        fell_back._v92_selected = True
        fell_back._v34_fallback_engine = object()
        digital_fell_back.v92_report = {'negotiated': False}
        digital_fell_back._v34_fallback_engine = object()
        self.assertEqual([name_for(e) for e in (fell_back, digital_fell_back)], ['V.34', 'V.34'])
        self.assertEqual(modem_dce.usr_modulation_token('V.34'), 'V34')

    def test_v90_profile_has_no_v92_additions(self):
        v90 = builtin_pcm_caller_profile('V90')
        v92 = builtin_pcm_caller_profile('V92')
        self.assertFalse(v90['v92_pcm_upstream'])
        self.assertEqual([k for k in v90 if k.startswith('v92_') and k != 'v92_pcm_upstream'], [])
        self.assertTrue(v92['v92_pcm_upstream'])
        self.assertEqual(v90['info1a_fields'], v92['info1a_fields'])


if __name__ == '__main__':
    unittest.main()
