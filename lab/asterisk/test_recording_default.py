"""Call recordings are off unless a modem asks for them (recording.enabled=1): each call writes about 23 MB and
nothing prunes them, so a default-on server fills its disk (the 2026-12-05 soak did, after 22 h)."""
import unittest

import modem_settings


class RecordingDefaultTests(unittest.TestCase):
    def test_recording_is_off_by_default(self):
        self.assertEqual(modem_settings.ENV['recording.enabled'][:2], ('EL_MODEM_RECORDING', '0'))

    def test_the_worker_takes_its_default_from_the_settings_table(self):
        import inspect
        import el_modem
        source = inspect.getsource(el_modem)
        self.assertIn("os.environ.get('EL_MODEM_RECORDING',SETTING_ENV['recording.enabled'][1])", source)
        self.assertNotIn("os.environ.get('EL_MODEM_RECORDING','1')", source)


if __name__ == '__main__':
    unittest.main()
