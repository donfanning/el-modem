#!/usr/bin/env python3
"""Closing the driver's ports in awkward moments. Needs the loaded driver and access to it (group dialout).

Run it in a virtual machine, not on a computer you need: on a faulty driver it can bring the kernel down. With
slub_debug=FZPU on the kernel command line, use of freed memory is certain to show in the kernel log.

    python3 check_driver.py [rounds]
"""
import array
import fcntl
import os
import subprocess
import sys
import termios
import threading
import time
import tty

ALLOC, SET_NULL, SET_REMOTE = 0x5391, 0x54e4, 0x54e5
GET_REMOTE, GET_OPEN = 0x800454e9, 0x800454ec


def number(fd, request):
    value = array.array('I', [0])
    fcntl.ioctl(fd, request, value, True)
    return value[0]


class Pair:
    """What El-Modem does: ask for a pair, hold side B."""

    def __init__(self):
        self.allocator = os.open('/dev/ttyPipe', os.O_RDWR)
        self.number = fcntl.ioctl(self.allocator, ALLOC, 0)
        self.modem = self.open('B')
        fcntl.ioctl(self.modem, SET_NULL, 0)
        lines = termios.TIOCM_CAR | termios.TIOCM_DSR | termios.TIOCM_CTS
        fcntl.ioctl(self.modem, SET_REMOTE, lines << 16 | lines)

    def open(self, side):
        path, end = f'/dev/ttyPipe{side}{self.number}', time.monotonic() + 5
        while True:
            try:
                fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                break
            except OSError:
                if time.monotonic() > end:
                    raise
                time.sleep(.005)
        tty.setraw(fd)
        attrs = termios.tcgetattr(fd)
        attrs[2] |= termios.CLOCAL | termios.HUPCL
        attrs[4] = attrs[5] = termios.B115200
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        return fd

    def dtr(self):
        return bool(number(self.modem, GET_REMOTE) & termios.TIOCM_DTR)

    def close(self):
        os.close(self.modem)
        os.close(self.allocator)


def write(fd, data):
    try:
        os.write(fd, data)
    except OSError:
        pass


def closing_drops_dtr(rounds):
    """A terminal closes while data for it is arriving: the modem must see DTR fall."""
    pair, missed = Pair(), 0
    for _ in range(rounds):
        terminal = pair.open('A')
        end = time.monotonic() + 1
        while not pair.dtr() and time.monotonic() < end:
            time.sleep(.001)
        assert pair.dtr(), 'DTR did not rise'
        write(pair.modem, bytes(2000))
        time.sleep(.01)
        os.close(terminal)
        end = time.monotonic() + .3
        while pair.dtr() and time.monotonic() < end:
            time.sleep(.001)
        missed += pair.dtr()
        termios.tcflush(pair.modem, termios.TCOFLUSH)
    pair.close()
    return missed


def modem_ends_first(rounds):
    """El-Modem ends while the terminal is open and both are sending; the terminal must only see a hangup."""
    kept = 0
    for turn in range(rounds):
        pair = Pair()
        terminal = pair.open('A')
        for _ in range(3):
            write(pair.modem, bytes(200))
            write(terminal, bytes(200))
        time.sleep(.002 * (turn % 3))
        pair.close()
        try:
            kept += bool(os.write(terminal, b'x'))
        except OSError:
            pass
        os.close(terminal)
    return kept


def used_while_created(rounds):
    """Somebody else opens the terminal's side the instant it appears, and asks for the other side."""
    done = threading.Event()

    def hurry():
        while not done.is_set():
            for name in range(4):
                try:
                    fd = os.open(f'/dev/ttyPipeA{name}', os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                except OSError:
                    continue
                for request, size in ((GET_OPEN, 4), (GET_REMOTE, 4)):
                    try:
                        fcntl.ioctl(fd, request, bytearray(size), True)
                    except OSError:
                        pass
                for request in (0x54ee, 0x54ef, 0x54f0, 0x54f1):
                    try:
                        fcntl.ioctl(fd, request, 0)
                    except OSError:
                        pass
                os.close(fd)
    threads = [threading.Thread(target=hurry) for _ in range(3)]
    for thread in threads:
        thread.start()
    for _ in range(rounds):
        allocator = os.open('/dev/ttyPipe', os.O_RDWR)
        fcntl.ioctl(allocator, ALLOC, 0)
        os.close(allocator)
    done.set()
    for thread in threads:
        thread.join()


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    missed = closing_drops_dtr(rounds)
    print(f'{"PASS" if not missed else "FAIL"}  terminal closes during data: DTR drop missed {missed} of {rounds}', flush=True)
    results = []
    threads = [threading.Thread(target=lambda: results.append(modem_ends_first(rounds))) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    passed = results == [0] * 4
    print(f'{"PASS" if passed else "FAIL"}  modem ends first: {4 * rounds} times, 4 at once', flush=True)
    used_while_created(5 * rounds)
    print(f'DONE  opened while being created: {5 * rounds} times', flush=True)
    log = subprocess.run(['sudo', '-n', 'dmesg'], capture_output=True, text=True).stdout
    faults = [line for line in log.splitlines()
              if any(word in line for word in ('BUG', 'Oops', 'WARNING:', 'Poison', 'general protection', 'detected stall', 'lockup', 'Call Trace'))]
    print(f'{"PASS" if not faults else "FAIL"}  kernel log: {len(faults)} fault lines{" " + faults[0] if faults else ""}', flush=True)
    return 0 if not missed and passed and not faults else 1


if __name__ == '__main__':
    raise SystemExit(main())
