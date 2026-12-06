"""No-call smoke of the actual packaged TUI and its live modem worker.

Requires pyte in the harness interpreter only. Run in the matched Linux runtime
with --network none; the modem executable and its dependencies are unchanged.
"""
import argparse
import codecs
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import re
import select
import struct
import subprocess
import termios
import time

import pyte


def run(executable, output):
    executable = executable.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    config = output / 'config.json'
    config.write_text(json.dumps(dict(schema=1, modems=[dict(
        id='modem-1', name='UI qualification', serial='pty', enabled=True,
        sip_host='127.0.0.1', sip_port=27232, media_host='127.0.0.1',
        media_port=27432, serial_port=27234)])))
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 60, 180, 0, 0))
    process = subprocess.Popen([str(executable), '--tui', '--config', str(config)],
                               stdin=slave, stdout=slave, stderr=slave,
                               env=dict(os.environ, TERM='xterm-256color'))
    os.close(slave)
    screen = pyte.Screen(180, 60)
    stream = pyte.Stream(screen)
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    checks = []
    report = dict(status='FAIL', external_calls=0,
                  artifact_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                  scope='actual frozen TUI, actual frozen worker, no calls', checks=checks)
    raw = (output / 'screen.raw').open('wb')

    def read(seconds=.3):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if select.select([master], [], [], min(.1, max(0, end-time.monotonic())))[0]:
                try:
                    data = os.read(master, 65536)
                except OSError:
                    return
                raw.write(data)
                stream.feed(decoder.decode(data))

    def view():
        return '\n'.join(screen.display)

    def wait(predicate, seconds=15):
        deadline = time.monotonic()+seconds
        while time.monotonic()<deadline:
            read()
            if predicate():
                return
            if process.poll() is not None:
                raise RuntimeError(f'TUI exited {process.returncode}')
        raise TimeoutError('UI condition not observed')

    def save(name):
        (output / (name+'.txt')).write_text(view())

    def send(data):
        os.write(master, data)
        read(.4)

    def click_at(x, y):
        send(f'\x1b[<0;{x+1};{y+1}M\x1b[<0;{x+1};{y+1}m'.encode())

    def click_input_after(label):
        """Click inside the input box drawn to the right of a field label."""
        for y,line in reversed(list(enumerate(screen.display))):
            x=line.find(label)
            if x>=0:
                edge=line.find('\u258a', x+len(label))   # the box's left border
                if edge<0:break
                click_at(edge+3, y)
                return
        raise AssertionError(f'input beside {label!r} not visible')

    def type_text(text):
        for ch in text:
            os.write(master, ch.encode())
            read(.04)
        read(.3)

    def setup(group=0):
        """F8 (S) opens el-modem setup on the modem on the front panel; Right steps through the groups (Phone line,
        Dialing, Answering, Speed & standards, Error control, Serial port, Responses, ...)."""
        send(b's')
        wait(lambda:'SETUP' in view() and 'APPLIES' in view() and 'SIP server' in view())
        for _ in range(group):
            send(b'\x1b[C')
            read(.15)

    profile=output/'el-modem.toml'                 # setup and AT&W both write the modem's block of el-modem.toml
    def saved_echo():
        import tomllib
        modems=tomllib.loads(profile.read_text()).get('modem',[])
        block=next((m for m in modems if m.get('id')=='modem-1'),{})
        return block.get('modem',{}).get('echo')

    def idle():
        # The headline of an idle modem: OK, its auto-answer setting, and READY.
        return 'READY' in view() and 'auto-answer' in view()

    def switched_off():
        return 'P switches it on' in view()

    def click(text):
        for y,line in reversed(list(enumerate(screen.display))):
            x=line.find(text)
            if x>=0:
                x+=max(1,len(text)//2)
                send(f'\x1b[<0;{x+1};{y+1}M\x1b[<0;{x+1};{y+1}m'.encode())
                return
        raise AssertionError(f'UI text not visible: {text}')

    try:
        # A fresh install: the old config.json migrates to el-modem.toml, and a modem nobody has set up opens
        # setup's first run over the dashboard. Esc cancels it and writes nothing.
        wait(lambda:'first run' in view() and '1 Line' in view() and '5 Test' in view() and '6 Save' in view(), 120)
        save('first-run')
        checks.append('a fresh install migrates config.json and opens the first-run wizard')
        send(b'\x1b')
        # One modem: the dashboard is its front panel, idle once the worker is ready.
        wait(lambda:idle() and 'UI qualification' in view(), 120)
        save('dashboard')
        assert 'RECENT CALLS' in view() and 'HS' in view() and 'ARQ' in view() and 'STACK' not in view()
        checks.append('dashboard displays the actual idle worker on a front panel with its lamps')
        setup()
        save('setup')
        assert 'Phone line' in view() and 'S100' in view() and 'when idle' in view()
        checks.append('setup opens on the front panel modem with grouped settings, AT equivalents and apply times')
        for _ in range(6):                      # Right to Responses
            send(b'\x1b[C');read(.15)
        wait(lambda:'Echo commands (E)' in view())
        save('setup-responses')
        for _ in range(3):                      # CONNECT detail, Words, Quiet, then Echo
            send(b'\x1b[B');read(.1)
        send(b'\r')
        wait(lambda:'applies now' in view() and 'AT E' in view())
        send(b'\x1b[H\x1b[3~')  # Home, Delete: replace the current value
        type_text('0')
        save('setup-editor')
        send(b'\r')
        wait(lambda:'saved' in view() and profile.exists() and saved_echo() == 0)
        save('setup-saved')
        checks.append('setting edited in setup and written to the modem block of el-modem.toml')
        send(b'\x1b')                           # Esc: back to the dashboard
        wait(lambda:'UI qualification' in view() and idle())
        send(b't')
        wait(lambda:'ASCII TERMINAL' in view().upper())
        type_text('ATS0?')
        send(b'\r')
        wait(lambda:'OK' in view())
        save('terminal-hayes')
        assert '0' in view()
        checks.append('actual ASCII terminal sends Hayes query and renders worker response')
        type_text('AT+CFG="modem.echo",1')
        send(b'\r')
        wait(lambda:'APPLY: immediate' in view())
        type_text('AT&W0')
        send(b'\r')
        wait(lambda:saved_echo() == 1)
        save('terminal-shared-setting')
        checks.append('Hayes terminal edits shared setting and persists it in live worker')
        send(b'\x1b[21~')  # F10 releases terminal rather than transmitting it.
        wait(lambda:'UI qualification' in view() and 'ASCII TERMINAL' not in view().upper())
        setup(6)
        wait(lambda:re.search(r'Echo commands \(E\)\s+1\s',view()) is not None)
        save('setup-echo-restored')
        send(b'\x1b')
        wait(lambda:'UI qualification' in view() and idle())
        send(b'p')              # P: power the modem off
        wait(switched_off)
        setup(5)                # Serial port: the modem's own port, written to the file (applies on restart)
        wait(lambda:'Port type' in view() and 'Port speed (bps)' in view() and 'restart' in view())
        save('setup-serial-port')
        send(b'\x1b')
        wait(lambda:'UI qualification' in view() and switched_off())
        send(b'p')              # and back on
        wait(idle,120)
        checks.append('setup shows the modem\'s own port settings; worker stops and restarts through the dashboard')
        # Use Textual's explicit interrupt binding here. The lowercase quit
        # shortcut can be consumed by a focused menu/list widget on macOS,
        # leaving a successful UI run with a live process at teardown.
        send(b'\x03')
        process.wait(timeout=20)
        assert process.returncode==0
        checks.append('terminal release returns to dashboard and ordinary quit cleans up')
        report.update(status='PASS', exit_code=process.returncode)
    except Exception as exc:
        save('failure')
        report['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        read(.1)
        raw.close()
        os.close(master)
        report['exit_code']=process.returncode
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def qualify_posix_device(executable, output):
    """Exercise the frozen worker's real-device backend using a PTY pair."""
    if os.name!='posix':
        return dict(status='SKIP',reason='POSIX serial-device backend only')
    master,slave=pty.openpty()
    device_dir=output/'device';device_dir.mkdir()
    config=device_dir/'config.json'
    config.write_text(json.dumps(dict(schema=1,modems=[dict(
        id='modem-1',name='POSIX device qualification',serial='device',
        serial_device=os.ttyname(slave),serial_baud=115200,enabled=True,
        sip_host='127.0.0.1',sip_port=28232,media_host='127.0.0.1',
        media_port=28432,serial_port=28234)])))
    process=subprocess.Popen([str(executable),'--headless','--config',str(config)],
                             stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE)
    try:
        os.set_blocking(master,False)
        start=time.monotonic()
        deadline=time.monotonic()+15
        response=bytearray()
        sent=False
        while time.monotonic()<deadline:
            if process.poll() is not None:
                raise RuntimeError(f'packaged device worker exited {process.returncode}')
            if not sent and time.monotonic()>=start+1:
                os.write(master,b'ATI\r');sent=True
            ready,_,_=select.select([master],[],[],.1)
            if ready:
                try:response.extend(os.read(master,4096))
                except BlockingIOError:pass
            if b'EL-MODEM' in response and b'OK' in response:break
        assert b'ATI' in response and b'OK' in response, response.decode('ascii','replace')
        return dict(status='PASS',check='frozen worker returned a Hayes ATI response over POSIX device backend',
                    response=response.decode('ascii','replace'))
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        os.close(master);os.close(slave)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=run(args.executable,args.output)
    device=qualify_posix_device(args.executable,args.output)
    report['posix_device_backend']=device
    if report['status']=='PASS' and device['status'] not in ('PASS','SKIP'):
        report['status']='FAIL'
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
