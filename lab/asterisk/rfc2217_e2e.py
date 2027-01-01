#!/usr/bin/env python3
"""The network serial port (RFC 2217) end to end with programs that are not ours: pyserial, directly and through
ser2net. Two temporary modems on this computer call each other; every signal is checked during that call, and a file
crosses each way at once. No outside line. Needs pyserial, and ser2net 4 for --ser2net. Exit 0 when all passed.

    python3 rfc2217_e2e.py [--ser2net] [--executable el-modem] [--bytes 131072] [--standard V34]
"""
import argparse
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial                                                       # noqa: E402

BREAK_MASK, MODEM_LINES_MASK, BREAK_SEEN = 10, 11, 0x10


def check(what, passed, detail=''):
    print(f'{"PASS" if passed else "FAIL"}  {what}{"  " + str(detail) if detail != "" else ""}', flush=True)
    if not passed:
        raise SystemExit(1)


def until(test, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(.02)
    return bool(test())


class Program:
    """A terminal program: pyserial, reading all the time."""

    def __init__(self, port):
        self.port = serial.serial_for_url(f'rfc2217://127.0.0.1:{port}', baudrate=115200, timeout=.05, rtscts=False)
        # ser2net reports the lines only to a program that asks, which pyserial does not do by itself.
        self.port.rfc2217_send_subnegotiation(bytes([MODEM_LINES_MASK]), b'\xff')
        self.got, self.running = bytearray(), True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.running:
            try:
                self.got += self.port.read(4096)
            except (serial.SerialException, OSError, AttributeError, TypeError):
                return

    def ask(self, text, answer=b'OK', seconds=5):
        self.got.clear()
        self.port.write(text)
        return until(lambda: answer in self.got, seconds)

    def vanish(self):
        """The program ends without closing anything in order."""
        self.running = False
        self.port._socket.shutdown(socket.SHUT_RDWR)


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def ser2net(folder, ports):
    """One ser2net in front of the modems' ports, speaking RFC 2217 on both sides. Returns (process, its ports)."""
    outer, text = [], '%YAML 1.1\n---\n'
    for number, port in enumerate(ports):
        outer.append(free_port())
        text += (f'connection: &modem{number}\n  accepter: telnet(rfc2217),tcp,127.0.0.1,{outer[-1]}\n'
                 f'  connector: telnet(rfc2217),tcp,127.0.0.1,{port}\n')
    config = Path(folder) / 'ser2net.yaml'
    config.write_text(text)
    process = subprocess.Popen([shutil.which('ser2net') or '/usr/sbin/ser2net', '-n', '-c', str(config)])
    time.sleep(1)
    return process, outer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ser2net', action='store_true')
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
    folder = Path(tempfile.mkdtemp(prefix='el-modem-rfc2217-'))
    supervisor = modem_supervisor.Supervisor(folder / 'el-modem.toml')
    bridge = None
    done = threading.Event()
    try:
        modems = [supervisor.add(name=name, serial='rfc2217') for name in ('Caller', 'Answerer')]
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
        check('both modems ready', until(lambda: all(
            supervisor.states.get(s.id, {}).get('state') == 'idle' for s in modems), 120))
        ports = [s.serial_port for s in modems]
        if a.ser2net:
            bridge, ports = ser2net(folder, ports)
        caller, answerer = (Program(port) for port in ports)

        check('AT commands', caller.ask(b'ATE0&K3&D1\r') and answerer.ask(b'ATE0S0=0&K3&D2\r'))
        check('DSR and CTS on, DCD and RI off', until(lambda: (
            caller.port.dsr, caller.port.cts, caller.port.cd, caller.port.ri) == (True, True, False, False), 2))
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
        complete = until(arrived, 60 + a.bytes * 10 / 1200)
        check(f'{a.bytes} bytes each way', complete and [bytes(answerer.got), bytes(caller.got)] == files,
              f'{len(answerer.got)}/{len(caller.got)} in {time.monotonic() - started:.0f} s')
        check('CTS made the sender wait', cts_fell)

        answerer.got.clear()
        answerer.port.rts = False
        time.sleep(.5)
        caller.port.write(b'held' * 500)
        time.sleep(4)
        held = len(answerer.got)
        answerer.port.rts = True
        check('RTS holds the data and lets it go', held == 0 and until(lambda: answerer.got == b'held' * 500, 15),
              f'{held} then {len(answerer.got)}')

        if not a.ser2net:                                           # ser2net does not pass on that a program asks for it
            answerer.port.rfc2217_send_subnegotiation(bytes([BREAK_MASK]), bytes([BREAK_SEEN]))
            time.sleep(.5)
            caller.port.send_break(.3)
            check('BREAK crosses the call', until(lambda: (answerer.port._linestate or 0) & BREAK_SEEN, 10))

        answerer.got.clear()
        caller.got.clear()
        if a.ser2net:                                               # it does not keep data and signals in order
            caller.port.dtr = False
        else:
            caller.port._internal_raw_write(b'ATH0\r' + b'\xff\xfa\x2c\x05\x09\xff\xf0')
            check('data sent just before DTR off is still data', until(lambda: b'ATH0\r' in answerer.got, 10))
        check('DTR off with &D1: command mode', until(lambda: b'OK' in caller.got, 5) and caller.port.cd)
        caller.port.dtr = True
        if not a.ser2net:
            answerer.got.clear()
            caller.port._internal_raw_write(b'ATO\rATH0\r' + b'\xff\xfa\x2c\x05\x09\xff\xf0')
            check('and so is data after ATO', until(lambda: b'ATH0\r' in answerer.got, 10) and caller.port.cd)
            caller.port.dtr = True
        check('back to the call', caller.ask(b'AT&D2\r') and caller.ask(b'ATO\r', b'CONNECT'))

        answerer.got.clear()
        caller.port.dtr = False
        check('DTR off hangs up', until(lambda: b'NO CARRIER' in answerer.got, 30))
        check('DCD off at both', until(lambda: not caller.port.cd and not answerer.port.cd, 5))
        caller.port.dtr = True

        check('modem answers again', until(lambda: caller.ask(b'AT\r', seconds=2), 30))
        check('auto-answer on', answerer.ask(b'ATS0=1\r'))
        caller.got.clear()
        answerer.got.clear()
        caller.port.write(b'ATDT5551234\r')
        check('second call', until(lambda: b'CONNECT' in caller.got and b'CONNECT' in answerer.got, 90))
        time.sleep(1)

        caller.got.clear()

        def send_file():                                            # in blocks, as a transfer does, until it hears of the end
            for _ in range(a.bytes // 1024):
                if b'NO CARRIER' in caller.got:
                    break
                caller.port.write(b'\rATI3\r' * 146)
        writer = threading.Thread(target=send_file, daemon=True)
        writer.start()
        time.sleep(3)
        answerer.port.dtr = False
        ended = until(lambda: b'NO CARRIER' in caller.got, 30)
        writer.join(30)
        time.sleep(1)
        check('a file the far end cuts off is not read as commands',
              ended and not writer.is_alive() and caller.got.split(b'NO CARRIER')[-1].strip() == b'',
              bytes(caller.got[-60:]))
        answerer.port.dtr = True
        check('and commands work at once', caller.ask(b'AT\r'))
        check('the other modem answers again', until(lambda: answerer.ask(b'ATS0=1\r', seconds=2), 30))
        caller.got.clear()
        answerer.got.clear()
        caller.port.write(b'ATDT5551234\r')
        check('third call', until(lambda: b'CONNECT' in caller.got and b'CONNECT' in answerer.got, 90))
        time.sleep(1)
        caller.vanish()
        check('a program that goes away hangs up', until(lambda: b'NO CARRIER' in answerer.got, 30))
        again = Program(ports[0])
        check('the port is free for the next one', until(lambda: again.ask(b'AT\r', seconds=2), 30))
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
        if bridge is not None:
            bridge.terminate()
            bridge.wait()
        supervisor.close()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    main()
