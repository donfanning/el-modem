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
