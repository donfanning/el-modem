"""The dashboard's drawing, call history and event feed, and the worker's status fields that feed them."""
import json
import re
import os
import tempfile
from pathlib import Path
import sys
import time
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from modem_control import WorkerControl
from modem_dashboard import Node, render_panel, render_rack, short_port
from modem_supervisor import Supervisor

NOW = datetime(2026, 12, 2, 14, 48, 18)
LAST = dict(wall=time.time() - 60, direction='originate', number='5505105', connected=True, result='NO CARRIER',
            duration=763.0, speed=26400, suffix='/LAPM', modulation='V.34', chars_sent=3000, chars_received=182000,
            end_reason='remote-hangup', end_cause='', tx_rate=26400, rx_rate=28800, rtt_ms=142.0, jitter_ms=1.1,
            lost_samples=160, packets=37148)


def node(num=1, **kw):
    base = dict(running=True, state='idle', port=f'COM{2 + num}', registration='registered', owner='external',
                lights={'MR': True, 'TR': True, 'CTS': True, 'AA': True}, auto_answer=2)
    base.update(kw)
    return Node(num, f'modem-{num}', f'Modem {num}', **base)


class DrawingTests(unittest.TestCase):
    def assert_fits(self, text, w, h):
        rows = text.plain.splitlines()
        self.assertEqual(len(rows), h)
        self.assertTrue(all(len(r) <= w for r in rows), max(map(len, rows)))
        return rows

    def test_front_panel_shows_the_call_as_the_terminal_saw_it(self):
        call = dict(speed=26400, suffix='/LAPM', modulation='V.34', chars_sent=4500, chars_received=180700,
                    direction='originate', number='5505105', elapsed=753.0)
        n = node(state='connected', call=call, lights={'MR': True, 'CD': True, 'EC': True})
        for w, h in ((80, 25), (100, 30), (120, 34), (160, 40)):
            rows = self.assert_fits(render_panel(n, [], NOW, w, h), w, h)
            text = '\n'.join(rows)
            self.assertEqual(rows[5].index('CONNECT 26400/LAPM'), 3, 'the result code is the headline, in the frame')
            self.assertTrue(rows[5].endswith('ONLINE  00:12:33  \u2551'), 'state and timer end at a fixed column')
            self.assertEqual(text.count('CONNECT 26400/LAPM'), 1, 'the connect string is said once')
            self.assertEqual(rows[8][2:6], 'Call')
            self.assertEqual(rows[8][11:22], 'OUT 5505105')
            self.assertEqual(rows[9][11:30], 'in 180.7K  out 4.5K')
            self.assertEqual(rows[8][42:46], 'Line')
            self.assertEqual(rows[0][2:10], 'EL-MODEM')
            self.assertEqual(rows[0][10:13], '   ', 'three cells between EL-MODEM and the name')
            self.assertEqual(rows[0][13:20], 'Modem 1')
            # One frame, closed at both ends of every row it spans.
            self.assertTrue(rows[1].startswith('\u2554') and rows[1].endswith('\u2557'))
            self.assertTrue(rows[6].startswith('\u255a') and rows[6].endswith('\u255d'))
            self.assertTrue(all(rows[r][0] in '\u2551\u255f' and rows[r][-1] in '\u2551\u2562' for r in range(2, 6)))
            self.assertEqual(sum(1 for r in rows if r.startswith('\u2554')), 1, 'one frame on the panel')
            self.assertEqual('Path' in rows[8] and 'PBX' in rows[9], w >= 120, 'a third field column only when it fits')
            self.assertEqual('HANDSHAKE' in rows[12], w >= 115, 'the handshake pane only when the calls keep their width')

    def test_live_line_figures_on_the_panel(self):
        call = dict(speed=26400, suffix='/LAPM', modulation='V.34', elapsed=5.0, number='5505105')
        line = dict(tx_rate=26400, rx_rate=28800, retrains=1, rtt_ms=142, jitter_ms=1.1)
        rows = render_panel(node(state='connected', call=call, line=line), [], NOW, 120, 34).plain.splitlines()
        self.assertEqual(rows[8][51:76].rstrip(), 'V.34  tx 26400  rx 28800')
        self.assertEqual(rows[10][51:53], '1 ')
        self.assertEqual(rows[8][91:118].rstrip(), 'RTT 142 ms  jitter 1.1 ms')
        idle = render_panel(node(line=line), [], NOW, 120, 34).plain.splitlines()
        self.assertEqual(idle[8][91:93], '--', 'no live figures once the call is over')

    def test_idle_panel_shows_the_last_call_and_its_line(self):
        n = node(history=[LAST])
        rows = render_panel(n, [], NOW, 80, 25).plain.splitlines()
        self.assertEqual(rows[5][3:5], 'OK')
        self.assertIn('auto-answer on ring 2', rows[5])
        self.assertIn('READY', rows[5])
        # Labels never move with the state: an idle panel keeps them, with dim -- values.
        self.assertEqual([rows[r][2:7].strip() for r in (8, 9, 10)], ['Call', 'Data', 'Since'])
        self.assertEqual(rows[8][11:13], '--')
        heads, call = rows[13], rows[14]
        for col, head in ((2, 'TIME'), (9, 'DIR'), (14, 'NUMBER'), (29, 'RESULT'), (41, 'LINK'), (58, 'LENGTH')):
            self.assertEqual(heads[col:col + len(head)], head, 'heading and value share a left edge')
        self.assertEqual(call[9:12], 'OUT')
        self.assertEqual(call[12:14], '  ', 'a two-cell gutter after DIR')
        self.assertEqual(call[14:21], '5505105')
        self.assertEqual(call[29:39], 'NO CARRIER')
        self.assertEqual(call[41:55], '26400/V34/LAPM', 'USR tokens, never V.34 beside V34')
        self.assertEqual(call[58:66], '00:12:43')
        self.assertEqual(call[68:78], 'remote han', 'cut within its own cells at 80 columns')
        self.assertEqual(heads[68:].rstrip(), 'WHY', 'a heading that does not fit is shortened, never cut')
        wide = render_panel(n, [], NOW, 120, 34).plain.splitlines()
        self.assertTrue(any(r[68:].startswith('WHY IT ENDED') for r in wide), 'in full where it fits')
        self.assertNotEqual(call[0], '!', 'a call that connected is not a failure')

    def test_ringing_shows_the_caller_and_withheld_numbers_stay_withheld(self):
        n = node(state='ringing', caller=dict(number='4255550142', name='CAVE BBS', restricted=False, rings=2))
        row = render_panel(n, [], NOW, 80, 25).plain.splitlines()[5]
        self.assertIn('RING 2  from 4255550142  CAVE BBS', row)
        self.assertIn('RINGING', row)
        n = node(state='ringing', caller=dict(number='', name='', restricted=True, rings=1))
        self.assertIn('RING 1  from withheld', render_panel(n, [], NOW, 80, 25).plain)

    def test_handshake_pane_shows_only_events_that_happened(self):
        t = NOW.timestamp()
        log = [(t - 30, 'modem-1', 'registered with the PBX', 'info', ''),
               (t - 20, 'modem-1', 'dialing 5505105', 'outcome', 'call'),
               (t - 9.5, 'modem-1', 'CONNECT 26400/LAPM  (V.34)', 'outcome', 'call')]
        rows = render_panel(node(), log, NOW, 120, 34).plain.splitlines()
        pane = [r[85:].rstrip() for r in rows[14:17]]
        self.assertEqual(pane[0].split(), ['0.0', 'dialing', '5505105'])
        self.assertEqual(pane[1].split()[:2], ['10.5', 'CONNECT'])
        self.assertEqual(pane[2].strip(), '', 'nothing invented after the last real event')
        self.assertTrue(rows[15].rstrip().endswith('\u2026'), 'a cut event says it was cut')

    def test_busy_out_panel_and_keys(self):
        from modem_dashboard import active_keys
        n = node(state='busy', lights={'MR': True, 'OH': True})
        row = render_panel(n, [], NOW, 80, 25).plain.splitlines()[5]
        self.assertIn('callers get busy', row)
        self.assertIn('BUSY', row)
        self.assertIn(4, active_keys(n))
        self.assertNotIn(2, active_keys(n), 'no dialling while busied out')
        self.assertIn(2, active_keys(node(owner='none')))
        self.assertNotIn(2, active_keys(node(owner='external')), 'a terminal program holds the port')

    def test_arq_flash_is_amber(self):
        from modem_dashboard import AMBER, LIT
        n = node(state='connected', lights={'MR': True, 'ARQ': True, 'ARQ_FLASH': True})
        self.assertEqual(n.lamp_colour('ARQ'), AMBER)
        n.lights['ARQ_FLASH'] = False
        self.assertEqual(n.lamp_colour('ARQ'), LIT)

    def test_failed_worker_says_why_and_its_panel_is_dark(self):
        n = node(running=False, state='failed', error='worker exited with status 1 before reaching ready state')
        text = render_panel(n, [], NOW, 80, 25).plain
        self.assertIn('FAILED', text)
        self.assertIn('worker exited with status 1', text)
        self.assertNotIn('■', text)

    def test_ascii_lamps_for_plain_consoles(self):
        n = node()
        with patch.dict(os.environ, {'EL_MODEM_ASCII': '1'}):
            text = render_panel(n, [], NOW, 80, 25).plain
        self.assertIn('(*)', text)
        self.assertIn('( )', text)
        self.assertNotIn('■', text)

    def test_rack_keeps_node_order_and_fits_eight_nodes_in_80x25(self):
        states = ['connected', 'idle', 'ringing', 'idle', 'connected', 'idle', 'stopped', 'failed']
        nodes = []
        for i, state in enumerate(states, 1):
            call = dict(speed=14400, suffix='/LAPM', elapsed=60.0 * i) if state == 'connected' else {}
            nodes.append(node(i, state=state, running=state not in ('stopped', 'failed'), call=call,
                              caller=dict(number='2065550123') if state == 'ringing' else None))
        log = [(time.time(), 'modem-3', 'RING  caller 2065550123', 'outcome'),
               (time.time(), 'modem-1', 'registered with the PBX', 'info')]
        rows = self.assert_fits(render_rack(nodes, 2, log, NOW, 80, 25), 80, 25)
        self.assertIn('8 nodes   2 online   1 ringing   1 failed   3 ready', rows[0])
        self.assertTrue(rows[0].rstrip().endswith('14:48:18'), 'counts are clipped before the clock')
        numbers = [int(m.group(1)) for r in rows for m in [re.match(r'.[ >] ?(\d) ', r)] if m]
        self.assertEqual(numbers, list(range(1, 9)))
        selected = next(r for r in rows if r[1] == '>')
        self.assertEqual(selected[3], '3')
        self.assertTrue(any(r.endswith('00:01:00 \u2551') for r in rows), 'the call timer fits inside the frame')
        self.assertTrue(all(r.endswith('\u2551') or r.endswith(('\u2557', '\u255d', '\u2562'))
                            for r in rows[1:15]), 'every framed row is closed on the right')
        self.assertTrue(any('RING  caller 2065550123' in r for r in rows), 'rings appear in the activity list')


class CallHistoryTests(unittest.TestCase):
    def test_f6_shows_the_whole_link(self):
        # Demo finding 7: F6 cut 33600/V34/LAPM to 33600/V34/LA.
        from modem_dashboard import call_rows
        calls = [dict(wall=time.time(), direction='originate', number='*613234365249', connected=True,
                      result='NO CARRIER', speed=33600, suffix='/LAPM', modulation='V.34', duration=77)]
        row = call_rows(calls, datetime.now())[0].plain
        self.assertIn('33600/V34/LAPM ', row)


class CallFollowingTests(unittest.TestCase):
    def rows(self, log):
        from modem_dashboard import handshake_rows
        return [(round(sec, 1), text) for sec, text, _ in handshake_rows(log, node(), 10)]

    def test_back_to_back_calls_show_only_the_latest(self):
        t = 1000.0
        log = [(t, 'modem-1', 'dialing 111', 'outcome', 'call'), (t + 9, 'modem-1', 'CONNECT 2400/LAPM', 'outcome', 'call'),
               (t + 60, 'modem-1', 'NO CARRIER after 00:00:51', 'outcome', 'call'),
               (t + 70, 'modem-1', 'dialing 222', 'outcome', 'call'), (t + 72, 'modem-1', 'BUSY  222', 'outcome', 'call')]
        self.assertEqual(self.rows(log), [(0.0, 'dialing 222'), (2.0, 'BUSY  222')])

    def test_repeated_rings_keep_the_first_ring_as_the_start(self):
        t = 1000.0
        log = [(t + i * 6, 'modem-1', 'RING  caller 2065550123', 'outcome', 'call') for i in range(3)]
        log.append((t + 14, 'modem-1', 'CONNECT 14400/LAPM', 'outcome', 'call'))
        rows = self.rows(log)
        self.assertEqual(rows[0][0], 0.0)
        self.assertEqual(rows[-1], (14.0, 'CONNECT 14400/LAPM'))

    def test_other_modems_and_housekeeping_never_appear(self):
        t = 1000.0
        log = [(t, 'modem-1', 'dialing 111', 'outcome', 'call'), (t + 1, 'modem-2', 'RING  caller 9', 'outcome', 'call'),
               (t + 2, 'modem-1', 'registration lost', 'fail', ''), (t + 3, 'modem-1', 'NO CARRIER  111', 'fail', 'call')]
        self.assertEqual([text for _, text in self.rows(log)], ['dialing 111', 'NO CARRIER  111'])

    def test_engine_detail_stays_with_the_call_and_out_of_activity(self):
        from modem_dashboard import notable
        t = 1000.0
        log = [(t, 'modem-1', 'dialing 111', 'outcome', 'call'),
               (t + 4, 'modem-1', 'sending second training and R3 for 14400 bps', 'detail', 'call'),
               (t + 9, 'modem-1', 'CONNECT 14400/ARQ/V32/LAPM', 'outcome', 'call'),
               (t + 20, 'modem-1', 'V32 full retrain: peer request', 'detail', 'call')]
        self.assertEqual([text for _, text in self.rows(log)],
                         ['dialing 111', 'sending second training and R3 for 14400 bps',
                          'CONNECT 14400/ARQ/V32/LAPM', 'V32 full retrain: peer request'])
        self.assertEqual([e[2] for e in notable(log)], ['dialing 111', 'CONNECT 14400/ARQ/V32/LAPM'])

    def test_supervisor_logs_engine_events_as_call_detail(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            s._observe(spec.id, {}, dict(state='dialing', call=dict(number='111'),
                                         engine_events=[[0.1, 'V.8 CM sent'], [1.2, 'JM received']]))
            self.assertEqual([(e[2], e[3], e[4]) for e in s.log][-2:],
                             [('V.8 CM sent', 'detail', 'call'), ('JM received', 'detail', 'call')])
            s.close()

    def test_connect_waits_for_the_result_the_terminal_received(self):
        # Carrier can come up one status before the call record exists; that logged a bare CONNECT, without the speed.
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            result = 'CONNECT 14400/ARQ/V32/LAPM'
            dialing = dict(state='dialing', call=dict(number='105'))
            early, full = dict(state='connected', call={}), dict(state='connected', call=dict(speed=14400, result_text=result))
            steps = [{}, dialing, early, full, full, dialing, full]          # two calls; the second has no early status
            for old, new in zip(steps, steps[1:]):
                s._observe(spec.id, old, new)
            self.assertEqual([e[2] for e in s.log if e[2].startswith('CONNECT')], [result, result])
            s.close()

    def test_no_call_yet_means_an_empty_pane(self):
        self.assertEqual(self.rows([(1.0, 'modem-1', 'ready on COM3', 'info', '')]), [])


class RackPortTests(unittest.TestCase):
    def test_the_port_column_shows_the_part_that_tells_modems_apart(self):
        """The column is six wide: a whole tcp:// address showed only "tcp://" on every row."""
        cases = {'tcp://127.0.0.1:9100': ':9100', 'COM3': 'COM3', 'COM12': 'COM12',
                 '\\\\.\\pipe\\ElModemSerial2': 'pipe2', '\\\\.\\pipe\\ElModemSerial': 'pipe',
                 '/dev/ttyUSB0': 'USB0', '/dev/pts/3': 'pts/3', '': '', None: ''}
        for port, want in cases.items():
            with self.subTest(port=port):
                self.assertEqual(short_port(port), want)


class GridTests(unittest.TestCase):
    def test_wide_and_combining_text_keep_the_columns(self):
        from modem_dashboard import Grid
        g = Grid(20, 1)
        end = g.put(0, 2, '\u65e5\u672c', limit=20)     # two wide characters: four cells
        self.assertEqual(end, 6)
        g.put(0, 6, 'e\u0301x')                            # e + combining acute, then x
        self.assertEqual(g.text().plain, '  \u65e5\u672ce\u0301x' + ' ' * 12)
        from rich.cells import cell_len
        self.assertEqual(cell_len(g.text().plain), 20)
        g2 = Grid(5, 1)
        g2.put(0, 3, '\u65e5\u672c')                      # the second would straddle the edge: not drawn
        self.assertEqual(cell_len(g2.text().plain), 5)

    def test_short_and_narrow_windows_never_overflow(self):
        call = dict(speed=26400, suffix='/LAPM', elapsed=5.0, number='5505105', result_text='CONNECT 26400/LAPM')
        for w, h in ((80, 25), (80, 16), (80, 13), (60, 12), (40, 10), (114, 30), (115, 30), (119, 30), (121, 30)):
            for text in (render_panel(node(state='connected', call=call), [], NOW, w, h),
                         render_rack([node(i) for i in range(1, 9)], 0, [], NOW, w, h)):
                rows = text.plain.splitlines()
                self.assertEqual(len(rows), h, (w, h))
                self.assertTrue(all(len(r) <= w for r in rows), (w, h))
                self.assertTrue(rows[-1].startswith(('1', 'F1')), 'the key row is always the last row')

    def test_the_rack_drops_arq_before_cutting_a_long_connect_string(self):
        n = node(state='connected', call=dict(speed=26400, elapsed=1.0, result_text='CONNECT 26400/ARQ/V34/LAPM'))
        rows = render_rack([n, node(2)], 0, [], NOW, 80, 25).plain.splitlines()
        self.assertIn('26400/V34\u2026', next(r for r in rows if r[1] == '>'))
        wide = render_rack([n, node(2)], 0, [], NOW, 120, 34).plain.splitlines()
        self.assertIn('26400/ARQ/V34/LAPM', next(r for r in wide if r[1] == '>'))

    def test_the_result_code_is_shown_as_the_terminal_received_it(self):
        n = node(state='connected', call=dict(speed=26400, suffix='/LAPM', elapsed=1.0, result_text='CONNECT'))
        self.assertEqual(render_panel(n, [], NOW, 80, 25).plain.splitlines()[5][3:11], 'CONNECT ')
        self.assertNotIn('26400', render_panel(n, [], NOW, 80, 25).plain.splitlines()[5], 'ATX0: a bare CONNECT')


class ChangeTests(unittest.TestCase):
    """The dashboard draws only when something it shows is different, and then only those rows."""
    def test_every_field_of_a_modem_counts(self):
        import dataclasses
        other = dict(num=2, ident='x', name='x', port='x', running=False, state='busy', lights={'RD': True}, owner='x',
                     registration='x', error='x', call={'number': '1'}, caller={'number': '1'}, line={'rtt_ms': 1},
                     last_call=LAST, auto_answer=1, baud=300, badge='STALE', history=[LAST])
        self.assertEqual(set(other), {f.name for f in dataclasses.fields(Node)})
        for name, value in other.items():
            with self.subTest(field=name):
                self.assertNotEqual(dataclasses.replace(node(), **{name: value}).shown(), node().shown())

    def test_the_length_of_a_call_counts_in_whole_seconds(self):
        at = lambda elapsed: node(state='connected', call=dict(number='1', elapsed=elapsed)).shown()
        self.assertEqual(at(5.1), at(5.9))
        self.assertNotEqual(at(5.9), at(6.0))
        self.assertEqual(node(call=dict(elapsed=None)).shown()['call']['elapsed'], 0)

    def test_a_grid_knows_which_rows_look_different(self):
        from modem_dashboard import DIM, Grid
        def grid(w=10, h=4):
            g = Grid(w, h)
            for r in range(h):
                g.put(r, 1, 'text')
            return g
        self.assertEqual(grid().changed(grid()), [])
        self.assertEqual(grid().changed(None), [0, 1, 2, 3])
        self.assertEqual(grid().changed(grid(w=11)), [0, 1, 2, 3])
        g = grid()
        g.put(1, 1, 'next')
        g.put(3, 1, 'text', DIM)
        self.assertEqual(g.changed(grid()), [1, 3])
        g = grid()
        g.select(2, '.')
        self.assertEqual(g.changed(grid()), [2])

    def test_a_name_is_read_again_only_when_its_file_changed(self):
        for file in ('el-modem.toml', 'config.json'):
            with self.subTest(file=file), tempfile.TemporaryDirectory() as root:
                s = Supervisor(root + '/' + file)
                spec = s.add(serial='pty')
                self.assertEqual(s.shown_name(spec), 'Modem 1')
                with patch.object(s, 'effective', wraps=s.effective) as read:
                    for _ in range(5):
                        self.assertEqual(s.shown_name(spec), 'Modem 1')
                    self.assertEqual(read.call_count, 0)
                    if s.mode == 'toml':
                        text = s.toml.read_text()
                        self.assertIn('Modem 1', text)
                        s.toml.write_text(text.replace('Modem 1', 'Attic'))
                    else:
                        profile = Path(root) / spec.id / 'profiles.json'
                        profile.parent.mkdir(exist_ok=True)
                        profile.write_text(json.dumps(
                            {'profiles': {'0': {'extended_settings': {'instance.name': 'Attic'}}}}))
                    self.assertEqual(s.shown_name(spec), 'Attic')
                    self.assertEqual(s.shown_name(spec), s.effective(spec).name)
                    broken = s.toml if s.mode == 'toml' else profile
                    broken.write_text('{ [')
                    self.assertEqual(s.shown_name(spec), spec.name, 'a file that cannot be read')
                s.close()

    @unittest.skipIf(os.name == 'nt', 'Windows keeps no time of the last change but the one programs can set')
    def test_a_name_written_over_in_place_and_a_file_that_was_in_use(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/el-modem.toml')
            spec = s.add(serial='pty')
            text = s.toml.read_text()
            s.toml.write_text(text.replace('Modem 1', 'Attic'))
            self.assertEqual(s.shown_name(spec), 'Attic')
            before = s.toml.stat()
            time.sleep(.02)
            with open(s.toml, 'r+') as f:               # as long as before, and dated as before
                f.write(text.replace('Modem 1', 'Study'))
            os.utime(s.toml, ns=(before.st_atime_ns, before.st_mtime_ns))
            with patch.object(s, 'effective', side_effect=PermissionError('in use')):
                self.assertEqual(s.shown_name(spec), 'Modem 1')
            self.assertEqual(s.shown_name(spec), 'Study')
            s.close()


class LampLayoutTests(unittest.TestCase):
    def test_lamp_layout_is_a_display_choice(self):
        n = node(lights={'MR': True})
        classic = render_panel(n, [], NOW, 80, 25).plain.splitlines()[2]
        grouped = render_panel(n, [], NOW, 80, 25, layout='grouped').plain.splitlines()
        self.assertLess(classic.index('HS'), classic.index('ARQ'))
        self.assertLess(grouped[2].index('MR'), grouped[2].index('HS'))
        for name in ('DTE', 'DATA', 'LINE', 'LINK'):
            self.assertIn(name, grouped[1], 'group names are set into the frame edge')
        rack = render_rack([node(1), node(2)], 0, [], NOW, 80, 25, layout='grouped').plain.splitlines()[2]
        self.assertLess(rack.index('MR'), rack.index('HS'))

    def test_the_choice_is_saved_with_the_modems(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            s.add(serial='pty')
            self.assertEqual(s.display['lamps'], 'classic')
            s.set_display('lamps', 'grouped')
            with self.assertRaises(ValueError):
                s.set_display('lamps', 'sideways')
            s.close()
            self.assertEqual(Supervisor(root + '/config.json').display['lamps'], 'grouped')


class HistoryTests(unittest.TestCase):
    def test_non_record_lines_are_skipped_and_a_torn_tail_does_not_swallow_the_next_call(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            path = s.root / spec.id / 'calls.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('null\n[]\n' + json.dumps(dict(LAST, id='a')) + '\n{"id": "torn')
            self.assertEqual([c['id'] for c in s.calls(spec.id)], ['a'])
            s._observe(spec.id, {}, dict(state='idle', last_call=dict(LAST, id='b')))
            s.close()
            again = Supervisor(root + '/config.json')
            self.assertEqual([c['id'] for c in again.calls(spec.id)], ['a', 'b'])
            again.close()

    def test_a_new_modem_is_set_up_like_the_selected_one(self):
        import config_file
        from config_nvram import TomlNvram
        from modem_dce import AtDce
        from secret_store import FileStore
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            first = s.add(serial='pty')
            second = s.add(serial='pty')
            store = FileStore(Path(root) / 'secrets.json')
            def profile(spec, user, password):                 # saved the way a user does: AT commands, AT&W
                d = AtDce(); d.attach_nvram(TomlNvram(s.toml, spec.id, store))
                for line in ('ATE0', 'ATS100=pbx.example', f'ATS102={user}', f'ATS103="{password}"',
                             'AT&Z0=5505105', 'AT&W0'):
                    self.assertNotIn(b'ERROR', d.feed(line.encode() + b'\r'), line)
            profile(first, '201', 'secret-one')
            profile(second, '202', 'secret-two')
            spec, notes = s.add_like(first.id)
            config = config_file.load(s.toml)
            new = next(m for m in config.modems if m.id == spec.id)
            values = new.profiles[0].values
            self.assertEqual(config.accounts[new.profiles[0].account]['sip.server'], 'pbx.example',
                             'the account is copied')
            self.assertEqual(values['sip.user'], '203', 'the next extension no other modem uses')
            self.assertNotIn('sip.password', values, 'never another extension\'s password')
            self.assertEqual(new.numbers, {0: '5505105'})
            self.assertEqual(values['serial.backend'], 'pty')
            self.assertIn('extension 203', notes)
            self.assertIn('set the password in setup', notes)
            self.assertEqual(len({sp.media_port for sp in s.specs}), 3, 'ports chosen automatically, all distinct')
            self.assertNotEqual(values['sip.bind_port'], config.modems[0].profiles[0].values['sip.bind_port'])
            s.close()

    def test_two_calls_with_the_same_timestamp_are_both_kept(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            s._observe(spec.id, {}, dict(state='idle', last_call=dict(LAST, id='w1-1')))
            s._observe(spec.id, {}, dict(state='idle', last_call=dict(LAST, id='w1-2')))
            s._observe(spec.id, {}, dict(state='idle', last_call=dict(LAST, id='w1-2')))
            self.assertEqual([c['id'] for c in s.calls(spec.id)], ['w1-1', 'w1-2'])
            s.close()

    def test_damaged_history_is_skipped_and_a_failed_write_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            path = s.root / spec.id / 'calls.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(LAST, id='a')) + '\n{"truncated":\n' + json.dumps(dict(LAST, id='b'))[:20])
            self.assertEqual([c['id'] for c in s.calls(spec.id)], ['a'])
            path.unlink()
            path.mkdir()                    # a directory where the file should be: every write fails
            s._observe(spec.id, {}, dict(state='idle', last_call=dict(LAST, id='c')))
            self.assertEqual([c['id'] for c in s.calls(spec.id)], ['a', 'c'], 'kept in memory')
            self.assertTrue(any(e[2].startswith('call log not written') for e in s.log))
            s.close()

    def test_each_finished_call_is_recorded_once_and_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            status = dict(state='idle', registration='registered', last_call=LAST)
            s._observe(spec.id, {}, status)
            s._observe(spec.id, status, status)           # the same call reported again ten times a second
            self.assertEqual(len(s.calls(spec.id)), 1)
            lines = (s.root / spec.id / 'calls.jsonl').read_text().splitlines()
            self.assertEqual([json.loads(x)['number'] for x in lines], ['5505105'])
            texts = [e[2] for e in s.log if e[1] == spec.id]
            self.assertIn('registered with the PBX', texts)
            self.assertIn('NO CARRIER after 00:12:43', texts)
            s.close()
            again = Supervisor(root + '/config.json')
            self.assertEqual(len(again.calls(spec.id)), 1)
            again._observe(spec.id, {}, status)
            self.assertEqual(len(again.calls(spec.id)), 1, 'a call already in the file is not added twice')
            again.close()

    def test_state_changes_become_event_lines(self):
        with tempfile.TemporaryDirectory() as root:
            s = Supervisor(root + '/config.json')
            spec = s.add(serial='pty')
            steps = [dict(state='starting'), dict(state='idle', port='COM3'),
                     dict(state='dialing', call=dict(number='5505105')),
                     dict(state='connected', call=dict(speed=26400, suffix='/LAPM', modulation='V.34')),
                     dict(state='idle', last_call=dict(LAST, connected=False, result='BUSY', wall=1.0)),
                     dict(state='ringing', caller=dict(number='', restricted=True))]
            before = {}
            for step in steps:
                s._observe(spec.id, before, step)
                before = step
            self.assertEqual([(e[2], e[3]) for e in s.log],
                             [('ready on COM3', 'info'), ('dialing 5505105', 'outcome'),
                              ('CONNECT 26400/LAPM', 'outcome'), ('BUSY  5505105', 'outcome'),
                              ('RING  caller withheld', 'outcome')])
            s.close()


class WorkerStatusTests(unittest.TestCase):
    def test_call_view_has_direction_number_and_timer(self):
        dce = SimpleNamespace(outgoing_pending=False, _number='')
        call = dict(start=100.0, speed=26400, suffix='/LAPM', modulation='V.34', chars_sent=1, chars_received=2,
                    direction='originate', number='5505105')
        view = WorkerControl.call_view(dce, call, 112.34)
        self.assertEqual(view['elapsed'], 12.3)
        self.assertEqual((view['direction'], view['number'], view['speed']), ('originate', '5505105', 26400))
        dialing = WorkerControl.call_view(SimpleNamespace(outgoing_pending=True, _number='5505105'), {}, 0)
        self.assertEqual(dialing, dict(direction='originate', number='5505105'))
        self.assertEqual(WorkerControl.call_view(dce, {}, 0), {})

    def test_caller_view_only_while_ringing(self):
        dce = SimpleNamespace(incoming_ringing=False, caller_id=dict(number='4255550142'), ring_count=1)
        self.assertIsNone(WorkerControl.caller_view(dce))
        dce.incoming_ringing = True
        self.assertEqual(WorkerControl.caller_view(dce),
                         dict(number='4255550142', name='', restricted=False, rings=1))

    def test_last_call_view_is_small_and_json_safe(self):
        last = dict(wall=1.5, direction='answer', number='4255550142', connected=True, result='NO CARRIER',
                    duration=12.0, speed=14400, suffix='/LAPM', modulation='V.32bis', chars_sent=10,
                    chars_received=20, stats=dict(call_end=dict(reason='remote-hangup'), tx_rate=14400,
                                                   rx_rate=14400, call_measurements=dict(
                                                       rtt_ms=90.0, path=dict(jitter_ms=0.6, lost_samples=0,
                                                                              packets=900), events=[[1, 'x']] * 500)))
        view = WorkerControl.last_call_view(last)
        self.assertLess(len(json.dumps(view)), 1000)
        self.assertEqual((view['end_reason'], view['rtt_ms'], view['packets']), ('remote-hangup', 90.0, 900))
        self.assertIsNone(WorkerControl.last_call_view(None))

    def test_line_view_reads_only_what_was_measured(self):
        measured = SimpleNamespace(rtt=lambda: 0.1424, path_jitter=lambda: 0.0011)
        eng = SimpleNamespace(bit_rate=26400, rx_bit_rate=28800, retrain_stats={'events': [1, 2]})
        view = WorkerControl.line_view(SimpleNamespace(call_measurements=measured), eng)
        self.assertEqual(view, dict(tx_rate=26400, rx_rate=28800, retrains=2, rtt_ms=142, jitter_ms=1.1))
        nothing = WorkerControl.line_view(SimpleNamespace(call_measurements=SimpleNamespace(
            rtt=lambda: None, path_jitter=lambda: None)), SimpleNamespace())
        self.assertEqual(nothing, dict(tx_rate=None, rx_rate=None, retrains=None, rtt_ms=None, jitter_ms=None))

    def test_engine_event_feed_keeps_prose_once_and_hides_raw_diagnostics(self):
        control = WorkerControl.__new__(WorkerControl)
        control.event_marks = {}
        control.event_session = None
        control.event_seen = set()
        engine = SimpleNamespace(events=[
            (0.0, 'V.8 CM/JM: V.34'),
            (0.1, None),
            (0.2, 71149),
            (0.3, '-1'),
            (0.4, "{'drn_down': 22, 'peer_rate': 36000.0}"),
            (0.5, 'data rx: 200 mapping frames, ones 1.000'),
        ])
        chain = SimpleNamespace(events=[(0.0, 'V.8 CM/JM: V.34')], engine=engine)
        session = SimpleNamespace(_v22=chain)
        self.assertEqual(control.new_engine_events(session), [[0.0, 'V.8 CM/JM: V.34']])

    def test_engine_lines_reach_the_panel_in_words(self):
        # Real lines from the 12-14/15 demo calls; six of these kinds showed a raw dictionary in the recordings.
        mp = ("{'type': 1, 'max_c2a': 12, 'max_a2c': 14, 'aux': 0, 'trellis': 2, 'ack': 1, 'mask': 16382, "
              "'precoder': [0, 0, 0, 0, 0, 0]}")
        for line, shown in (
                ("V.8 complete: {'status': 2, 'modulations': 2048, 'jm_octets': [193, 69], 'pcm_availability': None}",
                 'V.8 complete: V.34'),
                ("V.8 complete: {'status': 2, 'modulations': 2564, 'protocols': 1}", 'V.8 complete: V.34, V.32, V.22'),
                ("V.8 complete: {'status': 3, 'modulations': 0}", 'far end does not use V.8'),
                ("INFO0a received: {'rate2743': 1, 'rate2800': 1}", 'INFO0a received'),
                ("INFO1a received: {'power_min': 0, 'max_rate': 14, 'sym_ans': 5, 'sym_call': 5}", 'INFO1a: 3429 baud'),
                ("INFO1a received: {'max_rate': 9, 'sym_ans': 4, 'sym_call': 5}", 'INFO1a: 3429/3200 baud'),
                ("probe analysis: {'tone_rms': 516.5927198443727, 'snr_db': 38.25167054019151, 'tone_snr_db': {150: 2.0}}",
                 'line probed: SNR 38 dB'),
                ("far-echo canceller: {'delay': 2845, 'erle_db': 28.9, 'enabled': True}", 'far echo cancelled 29 dB'),
                ("far-echo canceller: {'enabled': False}", 'no far echo to cancel'),
                ('answerer TRN length 6416; MP received: ' + mp, 'MP: max tx 28800 rx 33600'),
                ("caller's MP received: " + mp, 'MP: max tx 33600 rx 28800'),       # we answer: we send a-to-c
                ('connected rate peer MP: ' + mp, 'rate change: MP received'),
                ('round trip delay estimate 556.2 ms', 'round trip 556 ms'),
                ('L1 confirmed ranging reversal at sample 4076; round trip delay corrected from 603 to 556 samples',
                 'round trip now 70 ms'),
                ('phase 3: answerer 3428.5714285714284 baud @ 1959.2839899367775 Hz, caller 3428.5714285714284 baud '
                 '@ 1959.1836734693877 Hz', 'phase 3 at 3429 baud'),
                ('receive capability from TRN: fitted NMSE 0.00051318 (running 0.0017409) over symbols 384-768 -> '
                 '31200 bit/s; offering 28800 bit/s', 'offering rx 28800 bit/s'),
                ('negotiated: tx=28800 rx=31200 trellis tx=2 rx=0', 'rates: tx 28800 rx 31200'),
                ('connected rate changed: tx=26400 rx=16800', 'rate now tx 26400 rx 16800'),
                ('tone A phase reversal #1 at sample 4893', 'tone A reversal 1'),
                ('R1 = 0x0FF9', 'R1: up to 14400 bit/s'), ('R3 = 0x0999', 'R3: 14400 bit/s'),
                ('round-trip estimate NT = 360 symbols (150 ms) -> S of 616 symbols', 'round trip 150 ms'),
                ('B1 not received in time: retrain 2/6 (total 3) (the V.42 link stays up)', 'retraining (2/6)'),
                ('answerer initiated a retrain: answering it, retrain 1/6 (total 1) (the V.42 link stays up)',
                 'far end retrains (1/6)'),
                ('carrier stream lost: retrain 1/6 (total 1) (the V.42 link stays up)', 'carrier lost; retrain 1/6'),
                ('retrain offers 28800 bit/s receive (was 31200; B1 NMSE 0.01, 3 errors)', 'retrain offers rx 28800'),
                ('retrain complete: data mode again at 28800 bit/s', 'retrained: 28800 bit/s'),
                ('V32 full retrain: receive quality (carrier and application link retained)', 'retraining'),
                ('V32 full retrain complete at 9600', 'retrained: 9600 bit/s'),
                ('receive quality: no connected rate exchange (one is running); retraining', 'no rate change; retraining'),
                ('answerer sent tone A for 60 ms in data mode: it initiated a retrain (11.5.2.1)', 'far end asks to retrain'),
                ('answerer returned to tone A during phase4 (retrain): answering it (11.5.1.2), retrain 1', 'far end asks to retrain'),
                ('initiating a retrain (11.5.1.1): silence 70 ms, then tone B', 'retrain: sending tone B'),
                ('no INFO1c within 2000 ms + 2 RTD of tone B (11.2.2.2.4): initiating retrain ', 'no INFO1c; retraining'),
                ('FAILED: reserved or zero MP directional rate', 'FAILED: reserved or zero MP directional rate')):
            with self.subTest(line=line[:50]):
                self.assertEqual(WorkerControl._display_engine_event((1.0, line)), (1.0, shown))
                if 'retrain' in line:
                    self.assertLessEqual(len(shown), 27)               # the pane's width
        for line in ('retrain budget renewed after sustained clean LAPM reception',
                     'first qualified LAPM data: start-up used 1/6 retrains, 5 left'):
            self.assertIsNone(WorkerControl._display_engine_event((1.0, line)))

    def test_v32_rate_bits_match_the_engine(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'audio-peer'))
        from v32_caller import RATE_BITS
        import handshake_words
        self.assertEqual({rate: 1 << bit for rate, bit in handshake_words.V32_RATES}, RATE_BITS)

    def test_a_frame_decoded_several_times_shows_once(self):
        control = WorkerControl.__new__(WorkerControl)
        control.event_marks = {}
        control.event_session = None
        line = 'TRN length %d, J_16PT from symbol 7936 seen for 24 symbols (timing slips 0)'
        chain = SimpleNamespace(events=[(6.1 + i / 50, line % (7936 + i)) for i in range(4)] + [(20.0, line % 1)])
        shown = control.new_engine_events(SimpleNamespace(_v22=chain))
        self.assertEqual(shown, [[6.1, 'J received: 16-point TRN'], [20.0, 'J received: 16-point TRN']])

    def test_measurement_traces_stay_in_the_report(self):
        for line in ('answerer TRN tracked (3322 symbols, slips 0), waiting for its MP',     # hid the handshake itself
                     'INFO1c preparation progress: slice 3, steps 35', 'INFO1c projection: [(11, 0), (13, 0)]',
                     "INFO1c preparation complete: {'slices': 4, 'total_seconds': 0.03766802104655653}",
                     'phase-4 TRN NMSE (calibration, symbols): 128-384 0.0027228', 'scheduled B reversal at tx sample 5533',
                     'TRN clock fit bypassed validation improvement -1.2% (gate rejected)'):
            self.assertIsNone(WorkerControl._display_engine_event((1.0, line)), line)

    def test_an_unknown_line_never_shows_a_data_structure(self):
        shown = lambda line: (WorkerControl._display_engine_event((1.0, line)) or (None, None))[1]
        self.assertEqual(shown("new step finished: {'a': 1, 'b': None}"), 'new step finished')
        self.assertEqual(shown('new offers ([(1, 2), (3, 4)])'), 'new offers')
        self.assertEqual(shown('mse 0.02994804001918504 reached'), 'mse 0.0299 reached')
        self.assertEqual(shown("V.8 complete: {'status': broken"), 'V.8 complete')
        self.assertIsNone(shown('result None'))
        self.assertEqual(shown('carrier lost; retrain 1/2'), 'carrier lost; retrain 1/2')

    def test_v92_data_event_is_summarized_with_directional_rates(self):
        event = WorkerControl._display_engine_event((
            'v92-data', {'downstream_rate': 56000, 'upstream_rate': 32000}))
        self.assertEqual(event, (None, 'V.92 data mode established (TX 56,000, RX 32,000 bit/s)'))

    def test_structured_phase_failure_displays_its_reason(self):
        event = WorkerControl._display_engine_event((
            'phase2-failed', {'reason': 'RTP sample gap during Phase 2', 'samples': 160}))
        self.assertEqual(event, (None, 'Phase 2 failed: RTP sample gap during Phase 2'))

    def test_v92_rate_event_displays_renegotiated_rate_when_directional_rates_absent(self):
        event = WorkerControl._display_engine_event((
            'v92-rate-renegotiated', {'drn_down': 48000, 'peer_rate': 31200}))
        self.assertEqual(event, (
            None, 'V.92 line rate changed (DRN down 48,000, peer 31,200 bit/s)'))

    def test_engine_events_are_sent_once_in_bounded_batches(self):
        control = WorkerControl.__new__(WorkerControl)
        control.event_marks = {}
        engine = SimpleNamespace(events=[(0.5 * i, f'event {i}') for i in range(50)])
        # V8Chain forwards its chosen engine's events into its own event list.
        chain = SimpleNamespace(events=[(0.0, 'V.8 CM/JM: V.34'), *engine.events], engine=engine)
        session = SimpleNamespace(_v22=chain)
        first = control.new_engine_events(session)
        self.assertEqual(len(first), WorkerControl.EVENT_BATCH)
        self.assertEqual(first[0], [0.0, 'V.8 CM/JM: V.34'])
        rest = control.new_engine_events(session)
        self.assertEqual([e[1] for e in rest], [f'event {i}' for i in range(39, 50)])
        self.assertEqual(control.new_engine_events(session), [], 'nothing is sent twice')
        engine.events.append((30.0, 'x' * 500))
        chain.events.append(engine.events[-1])
        self.assertEqual(len(control.new_engine_events(session)[0][1]), 160, 'text is clipped')
        session._v22 = SimpleNamespace(events=[(0.0, 'next call')])
        self.assertEqual(control.new_engine_events(session), [[0.0, 'next call']], 'a new engine starts its own count')
        self.assertEqual(control.new_engine_events(None), [])

    def test_each_new_last_call_gets_its_own_identity(self):
        control = WorkerControl.__new__(WorkerControl)
        control.call_nonce, control.call_seq, control.call_last, control.call_id = 'w', 0, None, None
        first, second = dict(wall=5.0), dict(wall=5.0)     # same timestamp, different calls
        a = control.identified(dict(x=1), first)['id']
        self.assertEqual(control.identified(dict(x=1), first)['id'], a, 'the same call keeps its identity')
        self.assertNotEqual(control.identified(dict(x=1), second)['id'], a)


if __name__ == '__main__':
    unittest.main()
