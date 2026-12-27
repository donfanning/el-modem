"""A serial link left behind by a worker that died uncleanly must not block the next start (demo finding 4)."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modem_supervisor import clear_stale_serial_link


@unittest.skipIf(sys.platform == 'win32', 'serial links are POSIX only')
class StaleSerialLinkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.link = self.dir / 'serial'

    def tearDown(self):
        self.tmp.cleanup()

    def dead_pid(self):
        proc = subprocess.Popen([sys.executable, '-c', 'pass'])
        proc.wait()
        return proc.pid

    def test_nothing_there_is_fine(self):
        clear_stale_serial_link(self.dir)
        self.assertFalse(self.link.is_symlink())

    def test_a_link_to_a_vanished_pty_is_removed(self):
        os.symlink('/dev/pts/987654', self.link)
        clear_stale_serial_link(self.dir)
        self.assertFalse(self.link.is_symlink())

    def test_a_reused_pty_with_a_dead_worker_is_removed(self):
        target = self.dir / 'pts-reused'
        target.write_text('')
        os.symlink(target, self.link)
        (self.dir / 'worker.pid').write_text(str(self.dead_pid()))
        clear_stale_serial_link(self.dir)
        self.assertFalse(self.link.is_symlink())
        self.assertFalse((self.dir / 'worker.pid').exists())

    def test_a_running_worker_keeps_its_link(self):
        target = self.dir / 'pts-live'
        target.write_text('')
        os.symlink(target, self.link)
        worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', '--worker'])
        try:
            (self.dir / 'worker.pid').write_text(str(worker.pid))
            cmdline = Path(f'/proc/{worker.pid}/cmdline')       # empty for a moment after Popen returns
            deadline = time.monotonic() + 10
            while cmdline.exists() and b'--worker' not in cmdline.read_bytes() and time.monotonic() < deadline:
                time.sleep(.001)
            with self.assertRaisesRegex(ValueError, 'running worker'):
                clear_stale_serial_link(self.dir)
            self.assertTrue(self.link.is_symlink())
        finally:
            worker.kill()
            worker.wait()

    def test_a_live_pid_that_is_not_a_worker_does_not_count(self):
        if not Path('/proc/self/cmdline').exists():
            self.skipTest('needs /proc')
        target = self.dir / 'pts-reused'
        target.write_text('')
        os.symlink(target, self.link)
        other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            (self.dir / 'worker.pid').write_text(str(other.pid))
            clear_stale_serial_link(self.dir)
            self.assertFalse(self.link.is_symlink())
        finally:
            other.kill()
            other.wait()

    def test_a_live_target_without_a_pid_record_is_still_refused(self):
        target = self.dir / 'pts-unknown'
        target.write_text('')
        os.symlink(target, self.link)
        with self.assertRaisesRegex(ValueError, 'delete it and start again'):
            clear_stale_serial_link(self.dir)

    def test_a_regular_file_is_never_replaced(self):
        self.link.write_text('not ours')
        with self.assertRaisesRegex(ValueError, 'not a link'):
            clear_stale_serial_link(self.dir)
        self.assertEqual(self.link.read_text(), 'not ours')


if __name__ == '__main__':
    unittest.main()
