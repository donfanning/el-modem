"""Phase S7: AT+MS=V90 / V92 select the PCM caller the chain already has, with the built-in profile."""
import unittest
from unittest import mock

import modem_dce
import config_schema
from modem_dce import (AtDce, MS_MODULATIONS, MS_TOP_RATE, attach_ms_pcm_caller, outside_ms_range,
                       builtin_pcm_caller_profile, line_from_ms)
from v90_cp import downstream_rate           # modem_dce puts audio-peer on the path


def modem_dce_v34():
    from v8 import V8_MOD_V34
    return V8_MOD_V34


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
        self.assertEqual(line.pop('ms_pcm'), {'mod': 'V92', 'min': 300, 'max': 56000})
        self.assertEqual(line, plain)

    def test_an_outgoing_call_gets_the_builtin_profile_an_incoming_one_does_not(self):
        line = line_from_ms({'mod': 'V92', 'auto': 1, 'min': 300, 'max': 56000})
        out = attach_ms_pcm_caller(line, 'originate', None)
        self.assertNotIn('ms_pcm', out)
        self.assertTrue(out['chain']['v90_analogue_caller']['v92_pcm_upstream'])
        incoming = attach_ms_pcm_caller(line, 'answer', None)
        self.assertNotIn('v90_analogue_caller', incoming['chain'])
        self.assertNotIn('ms_pcm', incoming)

    def test_a_minimum_above_v34_still_calls_and_is_checked_when_the_call_trains(self):
        # It took V.34 out of the V.8 menu, V.90 and V.92 with it: every call ended before it was dialled (B14).
        ms = {'mod': 'V90', 'auto': 1, 'min': 40000, 'max': 56000}
        line = line_from_ms(ms)
        self.assertEqual((line['chain']['allow'], line['chain']['v34_min_rate']), (modem_dce_v34(), 33600))
        out = attach_ms_pcm_caller(line, 'originate', None)
        self.assertIn('v90_analogue_caller', out['chain'])
        with self.assertRaisesRegex(ValueError, 'above 33600, the most an incoming call can reach'):
            attach_ms_pcm_caller(line, 'answer', None)
        self.assertTrue(outside_ms_range(ms, 38667))
        self.assertFalse(outside_ms_range(ms, 40000))
        self.assertFalse(outside_ms_range(ms, 56000))
        self.assertTrue(outside_ms_range(dict(ms, max=40000), 41333))
        self.assertFalse(outside_ms_range({'mod': 'V34', 'auto': 1, 'min': 9600, 'max': 33600}, 2400))

    def test_every_range_with_a_rate_in_it_can_be_dialled(self):
        # V90,1,28000,28000 said OK and then failed before dialling: it holds no V.34 rate, which V.8 needs (2026-12-23).
        v34 = [int(rate) for rate in config_schema.V34_RATES]
        pcm = [int(rate) for rate in config_schema.PCM_RATES]
        edges = sorted({rate + side for rate in v34[:5] + pcm[-8:] + pcm[:2] for side in (-1, 0, 1)} - {56001})
        for mod in ('V90', 'V92'):
            for low in edges:
                for high in (edge for edge in edges if edge >= low):
                    ms = {'mod': mod, 'auto': 1, 'min': low, 'max': high}
                    with self.subTest(ms=ms):
                        has_pcm = any(low <= rate <= high for rate in pcm)
                        has_v34 = any(low <= rate <= high for rate in v34)
                        reply = at(self.dce, f'AT+MS={mod},1,{low},{high}')
                        self.assertIn(b'OK' if has_pcm or has_v34 else b'ERROR', reply)
                        if not has_pcm and not has_v34:
                            continue
                        line = line_from_ms(ms)
                        self.assertTrue(line['chain']['allow'] & modem_dce_v34())
                        self.assertLessEqual(line['chain']['v34_min_rate'], line['chain']['v34_rate'])
                        profile = attach_ms_pcm_caller(line, 'originate', None)['chain'].get('v90_analogue_caller')
                        self.assertEqual(profile is not None, has_pcm, 'a rate we would refuse was offered')
                        if has_pcm:
                            top = downstream_rate(profile['phase4_downstream_drn_cap'])
                            self.assertFalse(outside_ms_range(ms, top), top)
                        if has_v34:
                            attach_ms_pcm_caller(line, 'answer', None)
                        else:
                            with self.assertRaisesRegex(ValueError, 'the most an incoming call can reach'):
                                attach_ms_pcm_caller(line, 'answer', None)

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

    def pcm_profile(self, mod, highest, lowest=300):
        line = line_from_ms({'mod': mod, 'auto': 1, 'min': lowest, 'max': highest})
        return attach_ms_pcm_caller(line, 'originate', None)['chain'].get('v90_analogue_caller')

    def test_the_maximum_limits_both_directions_and_the_v34_fallback(self):
        # +MS's maximum was accepted for V.90/V.92 and then dropped: every call asked for 56000.
        for highest, drn, upstream in ((56000, 22, 33600), (54667, 21, 33600), (54666, 20, 33600), (30666, 2, 28800),
                                       (33600, 5, 33600), (33333, 5, 31200), (28000, 1, 26400)):
            with self.subTest(highest=highest):
                profile = self.pcm_profile('V90', highest)
                self.assertEqual((profile['phase4_downstream_drn_cap'], profile['phase4_upstream_max_rate'],
                                  profile['v34_fallback_max_rate']), (drn, upstream, upstream))
                self.assertLessEqual(downstream_rate(drn), highest)
        self.assertEqual(self.pcm_profile('V90', 56000, 9600)['v34_fallback_min_rate'], 9600)

    def test_every_listed_pcm_rate_gives_that_rate(self):
        for drn, rate in zip(range(22, 0, -1), config_schema.PCM_RATES):
            self.assertEqual(self.pcm_profile('V90', int(rate))['phase4_downstream_drn_cap'], drn, rate)

    def test_a_maximum_below_the_pcm_rates_leaves_v34(self):
        for mod in ('V90', 'V92'):
            self.assertIsNone(self.pcm_profile(mod, 27999))
            self.assertEqual(line_from_ms({'mod': mod, 'auto': 1, 'min': 300, 'max': 14400}),
                             line_from_ms({'mod': 'V34', 'auto': 1, 'min': 300, 'max': 14400}))

    def test_v92_below_its_upstream_top_uses_v90(self):
        # The digital modem picks V.92's upstream rate, up to 48000, so only V.90 can hold a lower maximum.
        self.assertTrue(self.pcm_profile('V92', 56000)['v92_pcm_upstream'])
        at_48000 = self.pcm_profile('V92', 48000)
        self.assertEqual((at_48000['v92_pcm_upstream'], at_48000['v92_downstream_drn']), (True, 16))
        limited = self.pcm_profile('V92', 46667)
        self.assertEqual((limited['v92_pcm_upstream'], limited['phase4_downstream_drn_cap']), (False, 15))

    def test_at_56000_only_the_limits_are_added_to_the_builtin_profile(self):
        added = {'phase4_downstream_drn_cap', 'phase4_upstream_max_rate', 'v34_fallback_max_rate',
                 'v34_fallback_min_rate'}
        for mod in ('V90', 'V92'):
            builtin, used = builtin_pcm_caller_profile(mod), self.pcm_profile(mod, 56000)
            self.assertEqual({k: v for k, v in used.items() if k not in added},
                             {k: v for k, v in builtin.items() if k not in added})
            self.assertEqual(used['phase4_downstream_drn_cap'], builtin.get('phase4_downstream_drn_cap', 22))

    def test_changing_only_the_standard_moves_an_unlimited_maximum(self):
        for before, command, after in (('V34,1,300,33600', 'V92', 56000), ('V32B,1,300,14400', 'V90', 56000),
                                       ('V92,1,300,56000', 'V34', 33600), ('V34,1,300,14400', 'V92', 14400),
                                       ('V92,1,300,33600', 'V92', 33600), ('V34,1,300,33600', 'V32B', 33600),
                                       ('V34,1,300,33600', 'V92,1,300,33600', 33600)):
            with self.subTest(before=before, command=command):
                at(self.dce, f'AT+MS={before}')
                self.assertIn(b'OK', at(self.dce, f'AT+MS={command}'))
                self.assertEqual(self.dce.ms['max'], after)

    def test_the_settings_command_moves_it_the_same_way(self):
        from modem_settings import set_value
        at(self.dce, 'AT+MS=V34,1,300,33600')
        set_value(self.dce, 'modem.modulation', 'V92')
        self.assertEqual(self.dce.ms, {'mod': 'V92', 'auto': 1, 'min': 300, 'max': 56000})
        set_value(self.dce, 'modem.max_rate', '33600')
        set_value(self.dce, 'modem.modulation', 'V92')
        self.assertEqual(self.dce.ms['max'], 33600)
        set_value(self.dce, 'modem.max_rate', '56000')
        set_value(self.dce, 'modem.modulation', 'V34')
        self.assertEqual(self.dce.ms['max'], 33600)

    def test_the_top_rates_match_the_settings_list(self):
        self.assertEqual(set(MS_TOP_RATE), set(MS_MODULATIONS))
        self.assertEqual(MS_TOP_RATE, {mod: int(rates[0]) for mod, rates in config_schema.STANDARD_RATES.items()})

    def test_v90_profile_has_no_v92_additions(self):
        v90 = builtin_pcm_caller_profile('V90')
        v92 = builtin_pcm_caller_profile('V92')
        self.assertFalse(v90['v92_pcm_upstream'])
        self.assertEqual([k for k in v90 if k.startswith('v92_') and k != 'v92_pcm_upstream'], [])
        self.assertTrue(v92['v92_pcm_upstream'])
        self.assertEqual(v90['info1a_fields'], v92['info1a_fields'])


if __name__ == '__main__':
    unittest.main()
