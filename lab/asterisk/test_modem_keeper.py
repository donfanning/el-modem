"""Headless El-Modem restarts a dead worker instead of exiting (Keeper)."""
import sys
import tempfile
import time
import unittest

from modem_supervisor import Keeper, Supervisor


class FakeSupervisor:
    def __init__(self, idents):
        self.workers = {i: object() for i in idents}
        self.started = set()
        self.states = {i: dict(state='starting') for i in idents}
        self.fail_start = {}
        self.starts = []
        self.notes = []

    def start(self, ident):
        self.starts.append(ident)
        if self.fail_start.get(ident):
            raise ValueError('COM port unavailable: gone')
        self.workers[ident] = object()
        self.states[ident] = dict(state='starting')

    def die(self, ident, error='worker exited with status 3221225477 after reaching ready state'):
        self.workers.pop(ident)
        self.started.discard(ident)
        self.states[ident] = dict(state='failed', error=error)

    def note(self, ident, text, kind='info', topic=''):
        self.notes.append((ident, text, kind))


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class KeeperTests(unittest.TestCase):
    def setUp(self):
        self.sup = FakeSupervisor(['modem-1', 'modem-2'])
        self.clock = Clock()
        self.lines = []
        self.keeper = Keeper(self.sup, report=self.lines.append, clock=self.clock)

    def ready(self, ident):
        self.sup.started.add(ident)
        self.keeper.tick()

    def wait(self, seconds):
        self.clock.now += seconds
        self.keeper.tick()

    def test_a_dead_worker_is_restarted_and_the_other_keeps_running(self):
        self.ready('modem-1'); self.ready('modem-2')
        self.sup.die('modem-1')
        self.keeper.tick()
        self.assertTrue(self.keeper.alive())
        self.assertEqual(self.sup.starts, [])
        self.assertIn('restarting in 1 s', self.lines[-1])
        self.wait(1)
        self.assertEqual(self.sup.starts, ['modem-1'])
        self.assertIn('modem-1', self.sup.workers)
        self.assertIn('modem-2', self.sup.workers)

    def test_the_wait_grows_with_each_exit_and_resets_after_a_healthy_run(self):
        waits = []
        for _ in range(8):
            self.ready('modem-1')
            self.sup.die('modem-1')
            self.keeper.tick()
            waits.append(self.keeper.due['modem-1'] - self.clock.now)
            self.wait(waits[-1])
        self.assertEqual(waits, [1, 2, 5, 10, 30, 60, 60, 60])
        self.ready('modem-1')
        self.wait(Keeper.HEALTHY)
        self.sup.die('modem-1')
        self.keeper.tick()
        self.assertEqual(self.keeper.due['modem-1'] - self.clock.now, 1)

    def test_a_modem_that_never_gets_ready_is_given_up_and_the_run_ends(self):
        self.sup.workers.pop('modem-2')                      # only modem-1 in this run
        self.keeper = Keeper(self.sup, report=self.lines.append, clock=self.clock)
        self.sup.fail_start['modem-1'] = True
        self.sup.die('modem-1', error='worker exited with status 1 before reaching ready state')
        for _ in range(20):
            self.wait(60)
        self.assertEqual(len(self.sup.starts), Keeper.GIVE_UP - 1)
        self.assertFalse(self.keeper.alive())
        self.assertIn('not restarting', self.lines[-1])

    def test_a_restart_that_gets_ready_clears_the_unready_count(self):
        for _ in range(Keeper.GIVE_UP - 1):
            self.sup.die('modem-1', error='before reaching ready state')
            self.keeper.tick()
            self.wait(60)
        self.ready('modem-1')
        self.assertIn('running again', self.lines[-1])
        self.sup.die('modem-1')
        self.keeper.tick()
        self.assertIn('modem-1', self.keeper.due)

    def test_modems_that_never_started_are_not_touched(self):
        sup = FakeSupervisor(['modem-1'])
        sup.states['modem-3'] = dict(state='failed', error='bad port')
        keeper = Keeper(sup, clock=self.clock)
        keeper.tick()
        self.assertEqual(sup.starts, [])
        self.assertNotIn('modem-3', keeper.due)


@unittest.skipIf(sys.platform == 'win32', 'pty backend')
class RealWorkerTests(unittest.TestCase):
    def test_a_killed_worker_comes_back_on_the_same_serial_path(self):
        with tempfile.TemporaryDirectory() as root:
            sup = Supervisor(root + '/config.json'); sup.acquire()
            spec = sup.add(serial='pty')
            lines = []
            try:
                sup.start(spec.id)
                keeper = Keeper(sup, report=lines.append)

                def until(test, seconds=90):
                    deadline = time.monotonic() + seconds
                    while time.monotonic() < deadline:
                        sup.poll(); keeper.tick()
                        if test():
                            return True
                        time.sleep(.02)
                    return False

                self.assertTrue(until(lambda: sup.states[spec.id].get('state') == 'idle'))
                first = sup.workers[spec.id][0]
                serial = sup.states[spec.id]['serial']
                first.kill()
                self.assertTrue(until(lambda: spec.id in sup.workers and sup.workers[spec.id][0] is not first
                                      and sup.states[spec.id].get('state') == 'idle'))
                self.assertTrue(keeper.alive())
                self.assertEqual(sup.states[spec.id]['serial'], serial)
                self.assertTrue(any('restarting in 1 s' in line for line in lines), lines)
            finally:
                sup.close()


if __name__ == '__main__':
    unittest.main()
