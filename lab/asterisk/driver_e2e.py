#!/usr/bin/env python3
"""The Linux serial driver end to end with a program that is not ours, pyserial. Two temporary modems on this computer
call each other; every signal is checked during that call, and a file crosses each way at once. No outside line.
Needs the loaded driver, membership of its group, and pyserial. Exit 0 when all passed.

    python3 driver_e2e.py [--executable el-modem] [--bytes 131072] [--standard V34]
"""
import argparse
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial                                                       # noqa: E402
from rfc2217_e2e import check, until                                # noqa: E402
from modem_serial_device import decode_parmrk                       # noqa: E402


class Program:
    """A terminal program on a serial port, reading all the time, with RTS/CTS flow control as terminals use."""

    def __init__(self, path):
        self.port = serial.Serial(path, baudrate=115200, timeout=.05, rtscts=True)
        self.got, self.breaks, self.marked, self.running, self.failed = bytearray(), 0, 0, True, None
        self.marking = False
        self.reading = threading.Event()
        self.reading.set()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def mark_breaks(self):
        """From here on count each BREAK. Not for whole files: some kernels (RHEL 9) do not double a data byte ff
        then, so that the program's own reading could not tell data from marks."""
        attrs = termios.tcgetattr(self.port.fd)
        attrs[0] = attrs[0] & ~(termios.IGNBRK | termios.BRKINT) | termios.PARMRK
        termios.tcsetattr(self.port.fd, termios.TCSANOW, attrs)
        self.marking = True

    def _read(self):
        while self.running:
            self.reading.wait()
            try:
                data, breaks = self.port.read(4096), 0
                if self.marking:
                    data, breaks, self.marked = decode_parmrk(data, self.marked)
            except (serial.SerialException, OSError, TypeError) as exc:
                self.failed = exc
                return
            self.got += data
            self.breaks += breaks

    def ask(self, text, answer=b'OK', seconds=5):
        self.got.clear()
        self.port.write(text)
        return until(lambda: answer in self.got, seconds)

    def close(self):
        """As when the program is closed: at once, whatever is on its way."""
        self.running = False
        self.thread.join(2)
        self.port.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--executable')
    p.add_argument('--bytes', type=int, default=131072)
    p.add_argument('--standard', default='V34')
    a = p.parse_args()
    import modem_supervisor
    from config_cli import write_settings
    import config_schema
    from modem_loopback import STANDARDS
    if a.executable:                                                # workers from the packaged program
        real = subprocess.Popen
        modem_supervisor.subprocess.Popen = lambda argv, *args, **kw: real(
            [a.executable] + argv[argv.index('--worker'):] if '--worker' in argv else argv, *args, **kw)
    folder = Path(tempfile.mkdtemp(prefix='el-modem-driver-'))
    supervisor = modem_supervisor.Supervisor(folder / 'el-modem.toml')
    done = threading.Event()
    try:
        modems = [supervisor.add(name=name, serial='driver') for name in ('Caller', 'Answerer')]
        table = config_schema.keys()

        def link(doc):
            next(b for b in doc['modem'] if b['id'] == modems[0].id)['account'] = 'loopback'
        write_settings(supervisor.toml, table, [
            (table['sip.server'], 'account', 'loopback', 0, '127.0.0.1'),
            (table['sip.port'], 'account', 'loopback', 0, str(modems[1].sip_port)),
        ] + [(table[f'modem.{name}'], 'defaults', None, 0, value) for name, value in STANDARDS[a.standard].items()],
            also=link)
        supervisor._load_toml()
        for spec in modems:
            supervisor.start(spec.id)

        def keep():
            while not done.is_set():
                supervisor.poll()
                supervisor.events.clear()
                time.sleep(.05)
        threading.Thread(target=keep, daemon=True).start()

        def ready(spec):
            return supervisor.states.get(spec.id, {}).get('state') == 'idle'
        check('both modems ready', until(lambda: all(map(ready, modems)), 120))
        links = [supervisor.root / s.id / 'serial' for s in modems]
        check('their ports', all(path.is_symlink() for path in links), [os.readlink(path) for path in links])
        caller, answerer = (Program(str(path)) for path in links)
        time.sleep(.3)

        check('AT commands', caller.ask(b'ATE0&K3&D1\r') and answerer.ask(b'ATE0S0=0&K3&D2\r'))
        check('DSR and CTS on, DCD and RI off', until(lambda: (
            caller.port.dsr, caller.port.cts, caller.port.cd, caller.port.ri) == (True, True, False, False), 2))
        try:
            second = os.open(str(links[0]), os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
            os.close(second)
        except OSError:
            second = None
        check('a second program is refused', second is None)
        for baud, bits, parity in ((1200, 7, 'E'), (57600, 8, 'N'), (115200, 8, 'N')):
            caller.port.baudrate, caller.port.bytesize, caller.port.parity = baud, bits, parity
            check(f'{baud} {bits}{parity}1', caller.ask(b'AT\r'))

        caller.got.clear()
        answerer.got.clear()
        caller.port.write(b'ATDT5551234\r')
        rang = until(lambda: answerer.port.ri, 20)
        check('RI and RING', rang and until(lambda: b'RING' in answerer.got, 5))
        answerer.port.write(b'ATA\r')
        connected = until(lambda: b'CONNECT' in caller.got and b'CONNECT' in answerer.got, 90)
        check('CONNECT', connected, bytes(caller.got).decode('latin-1').split('CONNECT')[-1].split('\r')[0])
        check('DCD on at both', until(lambda: caller.port.cd and answerer.port.cd, 3))
        time.sleep(1)

        files = [random.Random(seed).randbytes(a.bytes) for seed in (1, 2)]
        caller.got.clear()
        answerer.got.clear()
        cts_fell, started = False, time.monotonic()
        writers = [threading.Thread(target=x.port.write, args=(data,), daemon=True)
                   for x, data in zip((caller, answerer), files)]
        for writer in writers:
            writer.start()

        def arrived():
            nonlocal cts_fell
            cts_fell = cts_fell or not caller.port.cts
            return len(answerer.got) >= a.bytes and len(caller.got) >= a.bytes
        complete = until(arrived, 60 + a.bytes / 1000)
        check(f'{a.bytes} bytes each way', complete and [bytes(answerer.got), bytes(caller.got)] == files,
              f'{len(answerer.got)}/{len(caller.got)} in {time.monotonic() - started:.0f} s')
        check('CTS made the sender wait', cts_fell)

        block = random.Random(3).randbytes(60000)                   # more than every queue on the way to a slow program
        answerer.got.clear()
        answerer.reading.clear()                                    # it stops reading: the system lowers RTS for it
        threading.Thread(target=caller.port.write, args=(block,), daemon=True).start()
        time.sleep(8)
        answerer.reading.set()
        check('a program that stops reading loses nothing', until(lambda: len(answerer.got) >= len(block), 60)
              and bytes(answerer.got) == block, len(answerer.got))

        for one, other in ((caller, answerer), (answerer, caller)):
            other.mark_breaks()
            other.got.clear()
            other.breaks = 0
            one.port.write(b'before')
            one.port.flush()
            termios.tcsendbreak(one.port.fd, 0)
            one.port.write(b'after')
            check('BREAK crosses the call', until(lambda: other.breaks == 1 and other.got == b'beforeafter', 10),
                  (other.breaks, bytes(other.got)))

        caller.got.clear()
        caller.port.dtr = False
        check('DTR off with &D1: command mode', until(lambda: b'OK' in caller.got, 5) and caller.port.cd)
        caller.port.dtr = True
        check('back to the call', caller.ask(b'AT&D2\r') and caller.ask(b'ATO\r', b'CONNECT'))

        answerer.got.clear()
        caller.port.dtr = False
        check('DTR off hangs up', until(lambda: b'NO CARRIER' in answerer.got, 30))
        check('DCD off at both', until(lambda: not caller.port.cd and not answerer.port.cd, 5))
        caller.port.dtr = True

        def call(what):
            check('modem answers', until(lambda: caller.ask(b'ATE0\r', seconds=2), 30))
            check('auto-answer on', until(lambda: answerer.ask(b'ATE0S0=1\r', seconds=2), 30))
            caller.got.clear()
            answerer.got.clear()
            caller.port.write(b'ATDT5551234\r')
            check(what, until(lambda: b'CONNECT' in caller.got and b'CONNECT' in answerer.got, 90))
            time.sleep(1)

        def keep_sending(program):
            def send():
                try:
                    for _ in range(a.bytes // 1024):
                        program.port.write(b'\rATI3\r' * 146)
                except (serial.SerialException, OSError, TypeError):
                    pass
            thread = threading.Thread(target=send, daemon=True)
            thread.start()
            time.sleep(3)
            return thread

        call('second call')
        caller.got.clear()
        writer = keep_sending(caller)
        answerer.port.dtr = False
        ended = until(lambda: b'NO CARRIER' in caller.got, 30)
        time.sleep(1)
        writer.join(60)
        time.sleep(1)
        check('the far end hanging up ends the call', ended)
        check('the rest of the file is not read as commands', caller.got.split(b'NO CARRIER')[-1].strip() == b'',
              bytes(caller.got[-60:]))
        answerer.port.dtr = True

        call('third call')
        writer = keep_sending(answerer)                             # data is arriving for the program that closes
        answerer.got.clear()
        caller.close()
        check('a program closed during a download hangs up', until(lambda: b'NO CARRIER' in answerer.got, 30))
        writer.join(60)
        caller = Program(str(links[0]))
        call('fourth call, by the next program')

        for spec, program in zip(modems, (caller, answerer)):       # the modem dies while its port is open
            os.kill(supervisor.workers[spec.id][0].pid, signal.SIGKILL)
            check('a modem that dies closes its port', until(lambda: program.failed is not None, 10), program.failed)
        print('ALL PASSED', flush=True)
    except BaseException:
        done.set()
        for spec in supervisor.specs:
            log = supervisor.root / spec.id / 'worker.log'
            if log.exists():
                print(f'--- {spec.id}\n{log.read_text(errors="replace")[-3000:]}', file=sys.stderr)
        raise
    finally:
        done.set()
        time.sleep(.2)
        supervisor.close()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    main()
