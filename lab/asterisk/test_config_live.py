"""Phase S2c: a running modem takes up changes to el-modem.toml by apply class; the supervisor watches the file and
tells each worker; the dashboard shows what is waiting."""
import time
import unittest
from unittest import mock

import config_file
from config_file import set_nested, update
from config_nvram import TomlNvram
from modem_dce import AtDce
from modem_supervisor import Supervisor
from test_config_file import Workspace, at


class LiveReloadTests(Workspace):
    def setUp(self):
        super().setUp()
        self.migrate()
        self.dce = AtDce()
        self.dce.attach_nvram(TomlNvram(self.toml, 'modem-1', self.store))
        at(self.dce, 'ATE0')

    def edit(self, key, value, account=None):
        def change(doc):
            target = doc['account'][account] if account else next(b for b in doc['modem'] if b['id'] == 'modem-1')
            set_nested(target, key, value)
        update(self.toml, change)

    def reload(self):
        return self.dce.nvram.reload_live(self.dce)

    def test_an_immediate_setting_is_taken_up(self):
        self.edit('s8', 9)
        status = self.reload()
        self.assertEqual(self.dce.registers[8], 9)
        self.assertEqual(status['pending_saved'], [])
        self.assertEqual(status['revision'], config_file.load(self.toml).revision)

    def test_a_value_the_modem_changed_itself_is_kept_and_shown_pending(self):
        at(self.dce, 'ATS7=33')
        self.edit('s7', 70)
        status = self.reload()
        self.assertEqual(self.dce.registers[7], 33)
        self.assertEqual(status['pending_saved'], ['s7'])
        self.assertTrue(status['unsaved'])
        at(self.dce, 'ATZ')                                       # ATZ adopts the saved value
        self.assertEqual(self.dce.registers[7], 70)
        self.assertEqual(self.dce.nvram.status(self.dce, now=1e9)['pending_saved'], [])

    def test_a_network_change_waits_for_idle(self):
        calls = []
        self.dce.on_network_change = lambda: calls.append(dict(self.dce.net))
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        status = self.reload()
        self.assertEqual(status['waiting_idle'], ['sip.server'])
        self.assertEqual(self.dce.net[100], 'pbx.example')
        self.assertEqual(calls, [])
        self.dce.online = False
        self.assertTrue(self.dce.nvram.apply_idle(self.dce))
        self.assertEqual(self.dce.net[100], 'new.example')
        self.assertEqual(len(calls), 1)                            # re-registers once

    def test_aw_during_a_call_keeps_what_waits_for_its_end(self):
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        self.reload()
        text = self.toml.read_text()
        for _ in range(2):
            at(self.dce, 'AT&W')
            self.assertEqual(self.toml.read_text(), text)
            self.assertEqual(self.reload()['waiting_idle'], ['sip.server'])
        self.dce.online = False
        self.dce.nvram.apply_idle(self.dce)
        self.assertEqual(self.dce.net[100], 'new.example')
        self.assertEqual(self.reload()['pending_saved'], [])

    def test_a_change_after_aw_during_a_call_is_taken_up(self):
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        self.assertFalse(self.reload()['unsaved'])                 # the modem changed nothing itself
        at(self.dce, 'AT&W')
        self.dce.online = False
        self.dce.nvram.apply_idle(self.dce)
        self.edit('sip.server', 'newer.example', account='pbx')
        self.assertEqual(self.reload()['pending_saved'], [])
        self.assertEqual(self.dce.net[100], 'newer.example')

    def test_a_second_edit_during_a_call_does_not_lose_the_first(self):
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        self.reload()
        self.edit('s8', 9)
        self.assertEqual(self.reload()['waiting_idle'], ['sip.server'])
        self.edit('sip.server', 'newer.example', account='pbx')
        status = self.reload()
        self.assertEqual((status['waiting_idle'], status['pending_saved']), (['sip.server'], []))
        self.dce.online = False
        self.dce.nvram.apply_idle(self.dce)
        self.assertEqual((self.dce.registers[8], self.dce.net[100]), (9, 'newer.example'))

    def test_a_network_setting_changed_at_the_prompt_is_not_overwritten_when_idle(self):
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        self.reload()
        self.dce.net[100] = 'local'                                # ATS100=local after +++
        self.dce.online = False
        self.dce.nvram.apply_idle(self.dce)
        self.assertEqual(self.dce.net[100], 'local')
        self.assertEqual(self.dce.nvram.status(self.dce)['pending_saved'], ['sip.server'])
        self.edit('s8', 9)
        self.assertEqual(self.reload()['pending_saved'], ['sip.server'])    # still shown after another edit
        at(self.dce, 'AT&W')
        self.assertEqual(self.reload()['pending_saved'], [])
        dce = AtDce()
        dce.attach_nvram(TomlNvram(self.toml, 'modem-1', self.store))
        self.assertEqual(dce.net[100], 'local')

    def test_a_server_from_the_file_does_not_get_a_password_typed_for_the_old_one(self):
        for online in (False, True):
            with self.subTest(online=online):
                at(self.dce, 'ATS103=for-old')
                before = self.dce.net[100]
                self.dce.online = online
                self.edit('sip.server', f'new{int(online)}.example', account='pbx')
                self.assertEqual(self.reload()['pending_saved'], ['sip.server'])
                self.dce.online = False
                self.dce.nvram.apply_idle(self.dce)
                self.assertEqual((self.dce.net[100], self.dce.net[103]), (before, 'for-old'))
                at(self.dce, 'ATZ')
                self.assertEqual(self.dce.net[100], f'new{int(online)}.example')
                self.assertNotEqual(self.dce.net[103], 'for-old')

    def test_a_password_typed_while_a_new_server_waits_stays_with_the_old_one(self):
        before = self.dce.net[100]
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        self.assertEqual(self.reload()['waiting_idle'], ['sip.server'])
        self.dce.net[103] = 'for-old'                              # ATS103=for-old after +++
        self.dce.online = False
        self.dce.nvram.apply_idle(self.dce)
        self.assertEqual((self.dce.net[100], self.dce.net[103]), (before, 'for-old'))
        self.assertEqual(self.dce.nvram.status(self.dce)['pending_saved'], ['sip.server'])

    def test_another_power_up_profile_does_not_hide_a_password_typed_meanwhile(self):
        before, other = self.dce.net[100], 'other-p1-sip'          # the password profile 1 has
        self.dce.online = True
        self.edit('sip.server', 'new.example', account='pbx')
        self.reload()
        at(self.dce, 'AT&Y1')
        self.dce.net[103] = other
        at(self.dce, 'AT&W0')
        self.dce.online = False
        self.dce.nvram.apply_idle(self.dce)
        self.assertEqual((self.dce.net[100], self.dce.net[103]), (before, other))
        at(self.dce, 'ATZ0')
        self.assertEqual((self.dce.net[100], self.dce.net[103]), (before, other))

    def test_aw_keeps_what_waits_for_a_restart(self):
        update(self.toml, lambda doc: set_nested(doc['defaults'], 'recording.enabled', '1'))
        self.edit('dsp.eq_span', 40)
        self.reload()
        text = self.toml.read_text()
        for _ in range(2):
            at(self.dce, 'AT&W')
            self.assertEqual(self.toml.read_text(), text)
            self.assertEqual(self.reload()['pending_restart'], ['dsp.eq_span', 'recording.enabled'])
        update(self.toml, lambda doc: set_nested(doc['defaults'], 'recording.enabled', '0'))
        self.reload()
        at(self.dce, 'AT&W')
        self.assertEqual(config_file.load(self.toml).defaults['recording.enabled'], '0')
        self.assertNotIn('recording.enabled', config_file.load(self.toml).modems[0].profiles[0].values)

    def test_a_restart_setting_is_flagged_not_applied(self):
        self.edit('dsp.eq_span', 40)
        status = self.reload()
        self.assertEqual(status['pending_restart'], ['dsp.eq_span'])

    def test_unsaved_follows_at_changes_and_aw(self):
        self.assertFalse(self.dce.nvram.status(self.dce, now=1e9)['unsaved'])
        at(self.dce, 'ATS9=12')
        self.assertTrue(self.dce.nvram.status(self.dce, now=2e9)['unsaved'])
        at(self.dce, 'AT&W0')
        self.assertFalse(self.dce.nvram.status(self.dce, now=3e9)['unsaved'])

    def test_the_writers_own_aw_changes_nothing_on_reload(self):
        at(self.dce, 'ATS7=55&W0')
        status = self.reload()
        self.assertEqual(self.dce.registers[7], 55)
        self.assertEqual((status['pending_saved'], status['pending_restart']), ([], []))


class Channel:
    def __init__(self):
        self.sent = []
        self.closed = False

    def send(self, message):
        self.sent.append(message)

    def flush(self):
        pass

    def receive(self):
        return []


class Process:
    def poll(self):
        return None


class SupervisorWatchTests(Workspace):
    def setUp(self):
        super().setUp()
        self.migrate()
        self.supervisor = Supervisor(self.toml)
        self.channel = Channel()
        self.supervisor.workers['modem-1'] = (Process(), self.channel)
        self.supervisor.states['modem-1'] = dict(state='idle', config=dict(revision=self.supervisor.revision))
        self.supervisor.started.add('modem-1')
        self.now = 1000.0

    def poll(self, seconds=1.5):
        self.now += seconds
        with mock.patch('modem_supervisor.time.monotonic', return_value=self.now):
            self.supervisor.poll()
        return self.supervisor.states['modem-1'].get('config_badge')

    def test_a_file_change_is_told_to_the_worker_and_stale_until_taken_up(self):
        self.poll()
        self.channel.sent.clear()
        update(self.toml, lambda doc: set_nested(doc['defaults'], 's8', 4))
        self.assertEqual(self.poll(), '')                          # told; not stale yet
        self.assertEqual([m['action'] for m in self.channel.sent], ['config'])
        self.assertEqual(self.channel.sent[0]['revision'], self.supervisor.revision)
        self.assertEqual(self.poll(6), 'STALE')                    # no acknowledgement within 5 s
        self.assertEqual([m['action'] for m in self.channel.sent], ['config', 'config'])   # and told again
        self.supervisor.states['modem-1']['config'] = dict(revision=self.supervisor.revision)
        self.assertEqual(self.poll(), '')

    def test_the_modems_own_port_changing_needs_a_restart(self):
        self.poll()
        update(self.toml, lambda doc: set_nested(doc['modem'][0], 'sip.bind_port', 5300))
        self.assertEqual(self.poll(), 'RESTART')

    def test_badges_from_the_workers_status(self):
        state = self.supervisor.states['modem-1']
        state['config'] = dict(revision=self.supervisor.revision, pending_saved=['s7'], unsaved=True)
        self.assertEqual(self.poll(), 'PENDING')
        state = self.supervisor.states['modem-1']
        state['config'] = dict(revision=self.supervisor.revision, unsaved=True)
        self.assertEqual(self.poll(), 'UNSAVED')
        state['config'] = dict(revision=self.supervisor.revision, pending_restart=['dsp.eq_span'])
        self.assertEqual(self.poll(), 'RESTART')


class DashboardBadgeTests(unittest.TestCase):
    def test_the_badge_fits_the_80_column_panel_and_the_rack(self):
        from modem_dashboard import Node, render_panel, render_rack
        for badge in ('RESTART', 'STALE', 'PENDING', 'UNSAVED'):
            node = Node(num=1, ident='modem-1', name='Node 1', running=True, state='idle', badge=badge)
            other = Node(num=2, ident='modem-2', name='Node 2', running=True, state='idle')
            from datetime import datetime
            now = datetime(2026, 12, 3, 9, 0, 0)
            for text in (render_panel(node, [], now, 80, 25), render_rack([node, other], 0, [], now, 80, 25)):
                lines = text.plain.splitlines()
                self.assertTrue(any(badge in line for line in lines), (badge, lines[-2:]))


if __name__ == '__main__':
    unittest.main()
