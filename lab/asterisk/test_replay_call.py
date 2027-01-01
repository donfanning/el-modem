"""replay_call.py: a recorded call, fed back in the recorded order, makes the modem send what it sent on the call."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'audio-peer'))
import replay_call as rc
from g711 import linear_to_ulaw
from pcm_capture import PcmCapture

N = 160
START = 1000.0


class ToyModem:
    """Stands in for the modem's session: what it sends says what it had received and decided, and when it was asked."""

    def __init__(self, reads_clock=False, polled=False):
        self._g711_codec, self._rtp_payload_type, self._rtp_ssrc = 'pcmu', 0, None
        self.negotiation_complete, self.line_speed = False, 0
        self.received = self.decided = self.clock = self.started = 0
        self.reads_clock, self.polled, self.sink = reads_clock, polled, None
        self._v22 = self
        self.kind, self.failed_reason, self.events = 'toy', None, []
        self.up_at = None                               # the received block with which the line is up

    def set_v34_event_sink(self, sink):
        self.sink = sink

    def poll(self, now):
        self.started = self.received if self.polled else 0

    def _next_frame_samples(self, deadline):
        return [self.received + 100 * self.decided + 1000 * self.clock + 10000 * self.started] * N

    def _decode_rtp_packet(self, packet):
        self.received += 1
        if self.reads_clock:
            self.clock = int(round((time.monotonic() - START) * 1000)) % 20
        self.negotiation_complete = self.up_at is not None and self.received >= self.up_at
        for part in ('first', 'second'):
            self.decided += 1
            self.events.append((0.0, f'decision {self.decided}'))
            self.sink(event(0, self.received * N, f'{part} decision {self.decided}'))


def event(at, rx_sample, text):
    return dict(event='semantic', direction='rx', rx_sample=rx_sample, arrival_monotonic=at, details=dict(text=text))


def tx(at, block):
    return dict(direction='tx', sample_offset=block * N, samples=N, monotonic=at, context=dict(deadline=at))


def rx(at, block, **context):
    return dict(direction='rx', sample_offset=block * N, samples=N, monotonic=at, context=dict(
        dict(sequence=block, timestamp=block * N, ssrc=7, received_at=at, pcm_source='packet'), **context))


def save(directory, rows, sent, events=(), name='caller.pcm.originate-chain'):
    stem = Path(directory) / name
    np.repeat(np.asarray(sent, dtype='<i2'), N).tofile(f'{stem}.tx.raw')
    np.zeros(N * sum(row['direction'] == 'rx' for row in rows), dtype='<i2').tofile(f'{stem}.rx.raw')
    Path(f'{stem}.timeline.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    Path(f'{stem}.v34events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    return stem


class ToyCall(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.dir = held.name

    def replay(self, stem, modem=ToyModem, **kwargs):
        with mock.patch.object(rc, 'make_session', lambda recording: modem()):
            return rc.replay(rc.Recording(stem), **kwargs)

    def fit(self, stem, modem=ToyModem, **kwargs):
        with mock.patch.object(rc, 'make_session', lambda recording: modem()):
            return rc.fit(rc.Recording(stem), log=lambda *a, **k: None, **kwargs)

    def slow_block(self, sent):
        # The work on the first received block takes from 1.010 to 1.055: decisions at 1.020 and 1.050
        rows = [tx(START, 0), rx(START + .010, 0), tx(START + .020, 1), tx(START + .040, 2), rx(START + .060, 1),
                tx(START + .070, 3)]
        events = [event(START + .015, N, 'first decision 1'), event(START + .050, N, 'second decision 2'),
                  event(START + .061, 2 * N, 'first decision 3'), event(START + .062, 2 * N, 'second decision 4')]
        return save(self.dir, rows, sent, events)


class OrderTests(ToyCall):
    """Where our sender's blocks go against the work on a received one."""

    def test_blocks_made_during_the_work_go_before_it_without_a_place(self):
        result = self.replay(self.slow_block([0, 0, 0, 402]))
        self.assertIsNone(result['differs_at'])
        self.assertEqual((result['blocks'], result['same_blocks']), (4, 4))

    def test_a_place_puts_a_block_between_two_decisions(self):
        stem = self.slow_block([0, 101, 101, 402])
        self.assertAlmostEqual(self.replay(stem)['differs_at'], 0.02)
        for where in (rc.EARLY, rc.LATE):
            sent = {rc.EARLY: [0, 101, 101, 402], rc.LATE: [0, 201, 201, 402]}[where]
            place = {'tx 160': where, 'tx 320': where}
            self.assertIsNone(self.replay(self.slow_block(sent), place=place)['differs_at'], where)

    def test_blocks_are_always_made_in_sequence(self):
        # block 2 goes ahead of the received block, so block 1 does too, whatever its place says
        result = self.replay(self.slow_block([0, 0, 0, 402]), place={'tx 160': rc.LATE, 'tx 320': rc.BEFORE})
        self.assertIsNone(result['differs_at'])

    def test_fit_finds_the_places_and_saves_them(self):
        stem = self.slow_block([0, 101, 201, 402])
        place, reached = self.fit(stem, jobs=2)
        self.assertIsNone(reached)
        self.assertEqual(place['tx 160'], rc.EARLY)
        self.assertEqual(place['tx 320'], rc.LATE)
        self.assertIsNone(self.replay(stem)['differs_at'])             # read back from beside the recording

    def test_fit_says_how_far_it_gets(self):
        place, reached = self.fit(self.slow_block([0, 55, 201, 402]))
        self.assertEqual(place, {})
        self.assertAlmostEqual(reached, 0.02)

    def test_a_g711_row_is_written_after_the_work(self):
        # as V.90 and V.92 calls record it: released at 1.010, row written at 1.030, our block made at 1.020
        rows = [tx(START, 0), tx(START + .020, 1),
                rx(START + .030, 0, pcm_source='raw_g711', packet_release_monotonic=START + .010), tx(START + .040, 2)]

        def clock():
            return ToyModem(reads_clock=True)
        self.assertIsNone(self.replay(save(self.dir, rows, [0, 0, 201]), clock)['differs_at'])   # after block 1: 20 % 20
        rows[1] = tx(START + .031, 1)
        self.assertIsNone(self.replay(save(self.dir, rows, [0, 10201, 10201]), clock)['differs_at'])
        rows[2]['monotonic'] = START + .025
        rows = [rows[0], rows[2], rows[1], rows[3]]
        stem = save(self.dir, rows, [0, 5201, 5201])                   # it read the clock when it was done
        self.assertAlmostEqual(self.replay(stem, clock)['differs_at'], 0.031)
        self.assertEqual(self.fit(stem, clock), ({'rx 0': rc.LATE}, None))

    def test_the_main_loop_comes_by_before_the_next_received_block_or_right_after_this_one(self):
        def polled():
            return ToyModem(polled=True)
        rows = [tx(START, 0), rx(START + .010, 0), tx(START + .020, 1), rx(START + .030, 1), tx(START + .040, 2)]
        self.assertIsNone(self.replay(save(self.dir, rows, [0, 201, 10402]), polled)['differs_at'])
        stem = save(self.dir, rows, [0, 10201, 10402])
        self.assertAlmostEqual(self.replay(stem, polled)['differs_at'], 0.02)
        self.assertEqual(self.fit(stem, polled), ({'poll 0': rc.EARLY}, None))

    def test_audio_made_up_for_a_lost_packet_is_not_fed(self):
        rows = [tx(START, 0), rx(START + .010, 0, pcm_source='concealment'), tx(START + .020, 1)]
        self.assertIsNone(self.replay(save(self.dir, rows, [0, 0]))['differs_at'])

    def test_until_and_to_difference_stop_early(self):
        stem = self.slow_block([0, 0, 9, 402])
        result = self.replay(stem, until=0.045)
        self.assertEqual((result['blocks'], result['reached'], result['complete']), (3, 0.045, False))
        result = self.replay(stem, to_difference=True)
        self.assertEqual((result['blocks'], result['reached']), (3, result['differs_at']))

    def test_a_fit_leaves_the_children_of_others_alone(self):
        other = os.fork()
        if other == 0:
            os._exit(7)
        os.waitid(os.P_PID, other, os.WEXITED | os.WNOWAIT)              # it has ended, and nobody has asked for it yet
        place, reached = self.fit(self.slow_block([0, 55, 201, 402]), jobs=2)
        self.assertIsNotNone(reached)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(other, 0)[1]), 7)

    def test_a_fit_that_is_stopped_leaves_no_children_and_no_open_files(self):
        stem, before = self.slow_block([0, 101, 201, 402]), len(os.listdir('/proc/self/fd'))
        started, fork = [], os.fork
        with mock.patch.object(rc.os, 'fork', lambda: started.append(fork()) or started[-1]), \
                mock.patch.object(rc.select, 'select', side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.fit(stem, jobs=2)
        self.assertEqual(len(started), 2)
        for pid in started:
            with self.assertRaises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        self.assertEqual(len(os.listdir('/proc/self/fd')), before)

    def test_until_holds_inside_the_work_on_a_received_block(self):
        # that block comes at 0.010; two of ours are due while it is worked on, at 0.020 and 0.040
        stem = self.slow_block([0, 0, 9, 402])
        for until, blocks in ((.012, 1), (.03, 2)):
            result = self.replay(stem, until=until)
            self.assertEqual((result['blocks'], result['differs_at'], result['reached']), (blocks, None, until))

    def test_where_it_differs_is_not_rounded(self):
        stem = self.slow_block([0, 0, 0, 402])
        audio = np.fromfile(f'{stem}.tx.raw', dtype='<i2')
        audio[2 * N + 7] += 1
        audio.tofile(f'{stem}.tx.raw')
        result = self.replay(stem)
        self.assertEqual((result['differs_at'], result['differs_sample']), (START + .040 - START, 2 * N + 7))
        audio[0] += 1
        audio.tofile(f'{stem}.tx.raw')
        self.assertEqual(self.replay(stem)['differs_at'], 0.0)           # and at the very start is not nowhere
        self.assertEqual(self.fit(stem), ({}, 0.0))


class CompleteTests(ToyCall):
    """Blocks that are missing from a recording are said to be, not passed over."""

    def without(self, row, sent=(0, 0, 0, 402)):
        stem = self.slow_block(list(sent))
        file = Path(f'{stem}.timeline.jsonl')
        rows = file.read_text().splitlines(True)
        del rows[row]
        file.write_text(''.join(rows))
        return stem

    def test_a_whole_one(self):
        result = self.replay(self.slow_block([0, 0, 0, 402]))
        self.assertEqual((result['complete'], result['faults']), (True, []))

    def test_the_last_transmit_row_is_missing(self):
        result = self.replay(self.without(5))
        self.assertEqual((result['blocks'], result['differs_at'], result['complete']), (3, None, False))
        self.assertIn('tx: whole up to sample 480 of 640', result['faults'][0])
        self.assertNotIn('throughout', rc.summary(result))

    def test_a_row_is_missing_on_the_way(self):
        result = self.replay(self.without(2))                            # our block at 0.020
        self.assertEqual((result['blocks'], result['reached'], result['complete']), (1, .02, False))
        result = self.replay(self.without(1))                            # the far end's first
        self.assertEqual((result['blocks'], result['complete']), (1, False))
        self.assertIn('rx: whole up to sample 0 of 320', result['faults'][0])

    def shorten(self, direction, samples):
        stem = self.slow_block([0, 0, 0, 402])
        file = Path(f'{stem}.{direction}.raw')
        file.write_bytes(file.read_bytes()[:2 * samples])
        return stem

    def test_audio_is_missing(self):
        # the far end's second block comes at 0.060; without all of it nothing after it can be told
        for samples in (N, 2 * N - 1):
            result = self.replay(self.shorten('rx', samples))
            self.assertEqual((result['blocks'], result['complete']), (2, False))
            self.assertAlmostEqual(result['reached'], .03)
            self.assertEqual(result['events'][-1][1], 'decision 2')
            self.assertIn(f'rx: whole up to sample 160 of {samples}', result['faults'][0])
        for samples in (3 * N, 4 * N - 1):
            result = self.replay(self.shorten('tx', samples))
            self.assertEqual((result['blocks'], result['differs_at'], result['complete']), (3, None, False))
        self.assertEqual(self.replay(self.shorten('tx', N + 1))['blocks'], 1)   # the next is due inside the first's work

    def test_a_block_without_its_audio_is_not_used_even_at_the_cutoff(self):
        rows = [tx(START, 0), rx(START, 0), rx(START + .020, 1), tx(START + .020, 1)]
        stem = save(self.dir, rows, [0, 201])
        file = Path(f'{stem}.rx.raw')
        file.write_bytes(file.read_bytes()[:2 * N])
        result = self.replay(stem)
        self.assertAlmostEqual(result['reached'], .02)
        self.assertEqual((result['blocks'], result['events'][-1][1]), (1, 'decision 2'))

    def test_a_missing_block_that_came_early_ends_it_when_it_came(self):
        # packets in a bunch: the second came 5 ms after the first, long before the first had played
        rows = [tx(START, 0), rx(START + .010, 0), rx(START + .015, 1), tx(START + .020, 1)]
        stem = save(self.dir, rows, [0, 7])
        file = Path(f'{stem}.rx.raw')
        file.write_bytes(file.read_bytes()[:2 * N])
        for until in (None, .025):
            result = self.replay(stem, until=until)
            self.assertAlmostEqual(result['reached'], .015)
            self.assertEqual((result['blocks'], result['complete']), (1, False))
        self.assertEqual(self.replay(stem, until=.012)['reached'], .012)

    def test_half_a_sample(self):
        for direction in ('tx', 'rx'):
            stem = self.slow_block([0, 0, 0, 402])
            with open(f'{stem}.{direction}.raw', 'ab') as file:
                file.write(b'\0')
            with self.assertRaisesRegex(ValueError, f'{direction}.raw: .* no whole number of samples'):
                self.replay(stem)

    def test_nothing_was_sent(self):
        stem = save(self.dir, [rx(START, 0)], [])
        self.assertIn('tx: whole up to sample 0 of 0', self.replay(stem)['faults'][0])

    def test_an_incomplete_one_is_not_fitted(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.fit(self.without(5))


class BaselineTests(ToyCall):
    """What fit found belongs to one recording and to the code it was found with."""

    def test_it_is_kept_with_what_it_belongs_to(self):
        stem = self.slow_block([0, 101, 201, 402])
        self.assertIn('no baseline', self.replay(stem)['schedule'])
        self.fit(stem, revision='1.0.1')
        saved = json.loads(Path(f'{stem}.order.json').read_text())
        self.assertEqual((saved['code'], saved['revision'], saved['reached']), (rc.code_identity(), '1.0.1', None))
        self.assertIn('fitted with this code (1.0.1, as recorded throughout)', self.replay(stem)['schedule'])

    def test_it_says_how_far_the_code_of_the_call_got(self):
        stem = self.slow_block([0, 55, 201, 402])
        self.fit(stem, revision='1.0.1')
        self.assertIn('as recorded until 0.02 s', self.replay(stem)['schedule'])

    def test_other_code_uses_it_and_does_not_change_it(self):
        stem = self.slow_block([0, 101, 201, 402])
        self.fit(stem, revision='1.0.1')
        before = Path(f'{stem}.order.json').read_bytes()
        with mock.patch.object(rc, 'code_identity', lambda: 'other'):
            result = self.replay(stem)
            self.assertIsNone(result['differs_at'])
            self.assertIn('fitted with other code, kept as it was (1.0.1', result['schedule'])
            with self.assertRaisesRegex(ValueError, '1.0.1'):
                self.fit(stem)
        self.assertEqual(Path(f'{stem}.order.json').read_bytes(), before)

    def test_not_for_another_recording(self):
        stem = self.slow_block([0, 101, 201, 402])
        self.fit(stem)
        self.slow_block([0, 101, 201, 403])
        with self.assertRaisesRegex(ValueError, 'another recording'):
            self.replay(stem)

    def test_a_number_of_jobs(self):
        stem = self.slow_block([0, 101, 201, 402])
        for jobs in (0, -1):
            with self.assertRaisesRegex(ValueError, 'at least one'):
                self.fit(stem, jobs=jobs)
            with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
                rc.main([str(stem), '--fit', str(jobs)])

    def test_the_code_is_known_by_its_sources(self):
        self.assertRegex(rc.code_identity(), '^[0-9a-f]{16}$')
        with mock.patch.object(rc.subprocess, 'run', side_effect=FileNotFoundError):
            self.assertIsNone(rc.code_revision())


class MainLoopTests(ToyCall):
    """When the terminal gets its CONNECT, and when the modem hangs up."""

    def loop(self, ms='V34', **session):
        self.polls = []

        def policy(**asked):
            self.polls.append(asked)
            return self.done
        self.done = None
        session = types.SimpleNamespace(**dict(dict(poll=lambda now: None, poll_automatic_rate=policy, line_speed=28800,
                                                    negotiation_complete=False, link_lost=False, failed=False), **session))
        recording = types.SimpleNamespace(ms=rc.parse_ms(ms), auto_rate=2, seconds=lambda at: 5.0)
        return session, rc.MainLoop(session, recording)

    def test_a_call_stays_online_until_it_ends(self):
        session, loop = self.loop()
        loop.turn()
        session.negotiation_complete = True
        loop.turn()
        session.negotiation_complete = False                             # as during a retrain
        loop.turn()
        self.assertEqual([p['active'] for p in self.polls], [False, False, True])
        self.assertEqual((loop.connected_at, loop.ended), (5.0, None))
        session.link_lost = True
        loop.turn()
        loop.turn()
        self.assertEqual(loop.ended, ('link lost', 5.0))
        self.assertEqual([p['active'] for p in self.polls][3:], [True, False])

    def test_a_failed_rate_change_ends_it(self):
        session, loop = self.loop(negotiation_complete=True)
        loop.turn()
        self.done = dict(status='failed')
        loop.turn()
        self.assertEqual(loop.ended, ('a rate change failed', 5.0))

    def test_a_speed_outside_the_range_is_no_connect(self):
        for ms, connected in (('V92,1,33600,56000', None), ('V92,1,300,56000', 5.0)):
            _, loop = self.loop(ms, negotiation_complete=True)
            loop.turn()
            self.assertEqual(loop.connected_at, connected)
            self.assertEqual(loop.ended is None, connected is not None)

    def test_no_connection(self):
        _, loop = self.loop(failed=True)
        loop.turn()
        self.assertEqual((loop.connected_at, loop.ended), (None, ('no connection', 5.0)))


class CaseTests(ToyCall):
    """A list of recorded calls with what a replay of each must show."""

    def check(self, sent=(0, 0, 0, 7), up_at=None, **case):
        if 'call' not in case:
            case['call'] = self.slow_block(list(sent)).name
        self.said = []

        def modem(recording):
            toy = ToyModem()
            toy.up_at = up_at
            return toy
        with mock.patch.object(rc, 'make_session', modem):
            return rc.check_case(case, self.dir, log=self.said.append)

    def wrong(self, *patterns, **case):
        found = self.check(**case)
        self.assertEqual(len(found), len(patterns), found)
        for pattern, text in zip(patterns, found):
            self.assertRegex(text, pattern)

    def test_same_until(self):
        self.assertEqual(self.check(same_until=0.05), [])
        self.wrong('differs from 0.07 s on', same_until=1.0)
        self.wrong('differs from 0.07 s on', same_until='end')
        self.assertEqual(self.check((0, 0, 0, 402), same_until='end'), [])

    def test_what_was_not_replayed_was_not_the_same(self):
        # it does differ, at 0.070
        self.wrong('only until 0.04 s', until=.045, same_until='end')
        self.wrong('only until 0.04 s', until=.045, same_until=1.0)
        self.assertEqual(self.check(until=.045, same_until=.045), [])
        self.wrong('only until 0.09 s', sent=(0, 0, 0, 402), same_until=1.0)
        self.wrong('ends at 0.09 s, before 3 s', sent=(0, 0, 0, 402), until=3)

    def test_an_incomplete_recording(self):
        stem = self.slow_block([0, 0, 0, 402])
        file = Path(f'{stem}.timeline.jsonl')
        file.write_text(''.join(file.read_text().splitlines(True)[:-1]))
        self.wrong('incomplete recording: tx', 'only until', call=stem.name, same_until='end')
        self.assertEqual(self.check(call=stem.name, until=.05, same_until=.05), [])
        stem = self.slow_block([0, 0, 0, 402])
        file = Path(f'{stem}.rx.raw')
        file.write_bytes(file.read_bytes()[:2 * N])
        self.wrong('incomplete recording: rx', 'only until 0.03 s', "no event matches 'decision 4'",
                   call=stem.name, until=.075, same_until=.075, seen='decision 4')

    def test_an_incomplete_recording_of_bunched_packets(self):
        rows = [tx(START, 0), rx(START + .010, 0), rx(START + .015, 1), tx(START + .020, 1)]
        stem = save(self.dir, rows, [0, 7])
        file = Path(f'{stem}.rx.raw')
        file.write_bytes(file.read_bytes()[:2 * N])
        self.wrong('incomplete recording: rx', r'only until 0\.0[12]', call=stem.name, until=.025, same_until=.025)
        self.assertEqual(self.check(call=stem.name, until=.012, same_until=.012), [])

    def test_connected(self):
        self.assertEqual(self.check(sent=(0, 0, 0, 402), connected=False), [])
        self.wrong('^did not connect$', sent=(0, 0, 0, 402), connected=True)
        # up with the first received block, seen by the main loop before the second, and only then does ours differ
        self.assertEqual(self.check(up_at=1, connected=True), [])
        self.wrong('connected at 0.0', up_at=1, connected=False)

    def test_what_comes_after_a_difference_shows_nothing(self):
        case = dict(sent=(0, 0, 9, 402), up_at=1)                       # differs at 0.040, connects at 0.060
        self.wrong('did not connect; the transmit differs from 0.04 s on', connected=True, **case)
        self.assertIn('HYPOTHETICAL', self.said[0])
        self.wrong('not known whether it would connect', connected=False, **case)
        self.wrong("no event matches 'decision 4'; the transmit differs", seen='decision 4', **case)
        self.wrong("not known whether an event would match 'decision 9'", unseen='decision 9', **case)
        self.assertEqual(self.check(connected=True, seen='decision 4', unseen='decision 9', beyond=True, **case), [])
        self.assertIn('HYPOTHETICAL', self.said[0])

    def test_events(self):
        case = dict(sent=(0, 0, 0, 402))
        self.assertEqual(self.check(seen='decision 1', unseen=['CONNECT'], **case), [])
        self.wrong('no event', 'matches', seen=['good', 'decision 4'], unseen='decision 2', **case)

    def test_a_misspelt_field_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'conected'):
            self.check(conected=True)


class RecordingTests(unittest.TestCase):
    def test_ms_of_a_call(self):
        self.assertEqual(rc.parse_ms(None), dict(mod='V34', auto=1, min=300, max=33600))
        self.assertEqual(rc.parse_ms('factory'), rc.parse_ms(None))
        self.assertEqual(rc.parse_ms('V92'), dict(mod='V92', auto=1, min=300, max=56000))
        self.assertEqual(rc.parse_ms('V32B,0,4800,9600'), dict(mod='V32B', auto=0, min=4800, max=9600))

    def test_a_call_is_found_by_its_directory(self):
        with tempfile.TemporaryDirectory() as held:
            with self.assertRaisesRegex(ValueError, 'no recorded call'):
                rc.Recording(held)
            save(held, [tx(START, 0)], [0], name='caller.pcm.answer-chain')
            (Path(held) / 'call.json').write_text(json.dumps(dict(ms='V92,1,300,56000')))
            recording = rc.Recording(held)
            self.assertEqual((recording.role, recording.ms['mod']), ('answer', 'V92'))
            self.assertEqual(recording.assumed, ['automatic rate changes in mode 2', 'V.42 on'])
            (Path(held) / 'call.json').write_text(json.dumps(dict(
                product_env=dict(V34_AUTO_RATE='0', TOY_STRIDE='4'), extra_env=['TOY_STRIDE=1'])))
            recording = rc.Recording(held)
            self.assertEqual((recording.auto_rate, recording.assumed), (0, ['AT+MS at the factory setting', 'V.42 on']))
            with mock.patch.dict(os.environ, V34_AUTO_RATE='0', TOY_STRIDE='4'):
                self.assertEqual(recording.other_settings(), ['TOY_STRIDE is 4, was 1 on the call'])
            save(held, [tx(START, 0)], [0], name='second')
            with self.assertRaisesRegex(ValueError, '2 recorded calls'):
                rc.Recording(held)

    def test_info1c_is_prepared_in_the_recorded_steps(self):
        import v34_startup_work as work
        whole = work.StartupWork

        def text(rx_sample, words):
            return event(START, rx_sample, words)
        plans = rc.preparation_plans([text(0, 'INFO1c preparation started'), text(160, 'INFO1c preparation progress 2'),
                                      text(320, 'INFO1c preparation progress 3'), text(480, 'INFO1c preparation complete')])
        self.assertEqual(plans, [dict(steps={160: 2, 320: 3}, end=480)])

        def steps():
            for _ in range(9):
                yield None
            return 'ready'
        with rc.recorded_preparation(plans):
            job = work.StartupWork(steps(), 4000, 0)
            self.assertEqual([(job.advance(at), job.steps_completed, job.done)[1:] for at in (160, 320, 400, 480)],
                             [(2, False), (3, False), (3, False), (9, True)])
            self.assertEqual(job.result, 'ready')
        plans[0]['steps'][320] = 30                              # a version with fewer steps does not answer sooner
        with rc.recorded_preparation(plans):
            job = work.StartupWork(steps(), 4000, 0)
            self.assertEqual([(job.advance(at), job.steps_completed, job.done)[1:] for at in (160, 320, 400, 480)],
                             [(2, False), (9, False), (9, False), (9, True)])
            self.assertEqual(job.result, 'ready')
        self.assertIs(work.StartupWork, whole)


class RealCallTests(unittest.TestCase):
    """Two of the modem's own sessions call each other, the caller recording as it does on a line; then a replay."""

    SECONDS = 5.0
    MS = 'V22B,1,300,2400'

    @classmethod
    def setUpClass(cls):
        cls.held = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.held.cleanup)
        with rc.recorded_clock(START) as clock:
            ends = [rc.make_session(types.SimpleNamespace(role=role, ms=rc.parse_ms(cls.MS)))
                    for role in ('originate', 'answer')]
            caller, answerer = ends
            with mock.patch.dict(os.environ, MODEM_CAPTURE_TIMELINE='1', MODEM_CAPTURE_ASYNC='0'):
                capture = caller._capture = PcmCapture(f'{cls.held.name}/caller.pcm', 'originate-chain')
            for block in range(int(cls.SECONDS * rc.FS / N)):
                now = START + block * N / rc.FS
                clock.set(now)
                sent = [session._next_frame_samples(now) for session in ends]
                capture.tx(np.asarray(sent[0], dtype='<i2').tobytes(), dict(deadline=now, pcm_source='before_g711'))
                for session, heard, late in ((caller, sent[1], .006), (answerer, sent[0], .012)):
                    clock.set(now + late)
                    session.poll(clock())
                    rc._receive(session, bytes(linear_to_ulaw(v) for v in heard), dict(
                        sequence=block, timestamp=block * N, ssrc=7, received_at=clock(), pcm_source='packet',
                        packet_playout_deadline_monotonic=clock(), payload_samples=N))
            cls.events = [text for _, text in rc._texts(getattr(caller._v22, 'engine', None) or caller._v22)]
            caller._capture = None
            capture.close()

    def recording(self):
        return rc.Recording(self.held.name, self.MS)

    def test_the_replay_sends_what_the_call_sent(self):
        recording = self.recording()
        self.assertGreater(int(np.abs(recording.tx).max()), 1000)       # the caller did answer the far end
        result = rc.replay(recording)
        self.assertIsNone(result['differs_at'])
        self.assertEqual(result['same_blocks'], int(self.SECONDS * rc.FS / N))
        self.assertEqual([text for _, text in result['events']], self.events)

    def test_another_far_end_is_another_call(self):
        recording = self.recording()
        recording.rx[:] = 0
        self.assertIsNotNone(rc.replay(recording)['differs_at'])

    def test_a_replay_leaves_the_clock_and_the_environment_alone(self):
        clock, environment = time.monotonic, dict(os.environ)
        with mock.patch.dict(os.environ, MODEM_CAPTURE=f'{self.held.name}/again'):
            rc.replay(self.recording(), until=0.1)
            self.assertIn('MODEM_CAPTURE', os.environ)
        self.assertIs(time.monotonic, clock)
        self.assertEqual(dict(os.environ), environment)
        self.assertEqual(list(Path(self.held.name).glob('again*')), [])


if __name__ == '__main__':
    unittest.main()
