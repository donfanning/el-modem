"""S4/S5 on Windows: drive the packaged el-modem.exe in a real ConPTY (pywinpty), read it through pyte.
First run from an empty folder: wizard Line, Account, Port, Modem, Test (the real loopback call), Save; then
`setup add --like modem-1` twice and the dashboard's rack with three nodes. Run on a Windows host with pywinpty and
pyte in the harness interpreter only: qualify_setup_conpty.py EL-MODEM.EXE NEW-OUTDIR WIDTH HEIGHT"""
import json, os, re, subprocess, sys, time, tomllib
from pathlib import Path
import pyte
from winpty import PtyProcess

EXE, OUT, W, H = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=False)
TOML = OUT / 'cfg' / 'el-modem.toml'
TOML.parent.mkdir()
K = {'F2': '\x1bOQ', 'F3': '\x1bOR', 'F10': '\x1b[21~', 'ESC': '\x1b', 'DOWN': '\x1b[B', 'ENTER': '\r'}
checks = []
report = {'exe': str(EXE), 'size': f'{W}x{H}', 'checks': checks}


class Term:
    def __init__(self, argv):
        import queue, threading
        self.p = PtyProcess.spawn(argv, dimensions=(H, W))
        self.screen = pyte.Screen(W, H)
        self.stream = pyte.Stream(self.screen)
        self.q = queue.Queue()

        def reader():                    # PtyProcess.read blocks while the screen is still
            while True:
                try:
                    data = self.p.read(65536)
                except (EOFError, OSError):
                    self.q.put(None)
                    return
                if data:
                    self.q.put(data)
        threading.Thread(target=reader, daemon=True).start()

    def pump(self, t=0.3):
        import queue
        end = time.time() + t
        while True:
            left = end - time.time()
            if left <= 0:
                return
            try:
                data = self.q.get(timeout=left)
            except queue.Empty:
                return
            if data is None:
                return
            self.stream.feed(data)

    def view(self):
        return '\n'.join(self.screen.display)

    def wait(self, pred, seconds=30, what=''):
        end = time.time() + seconds
        while time.time() < end:
            self.pump(0.3)
            if pred(self.view()):
                return
        raise TimeoutError(f'not seen: {what}')

    def key(self, k, t=0.5):
        self.p.write(K.get(k, k))
        self.pump(t)

    def type(self, text):
        for ch in text:
            self.p.write(ch)
            self.pump(0.05)
        self.pump(0.4)

    def save(self, name):
        (OUT / f'{name}.txt').write_text('\n'.join(l.rstrip() for l in self.screen.display), encoding='utf-8')


def edit(t, text, label):
    t.key('ENTER', 1.0)
    t.wait(lambda v: label in v, 10, f'dialog {label}')
    t.type(text)
    t.key('ENTER', 1.0)


term = None
try:
    # ---- S4: first run from nothing --------------------------------------------------------------------------
    term = Term([str(EXE), 'setup', '--config', str(TOML)])
    t = term
    t.wait(lambda v: 'first run' in v and '1 Line' in v and '6 Save' in v, 120, 'first-run wizard')
    t.save('1-line')
    checks.append('setup on an empty folder opens the first-run wizard')
    t.key('F3')
    t.wait(lambda v: 'PBX server' in v and 'Extension' in v, 10, 'account step')
    edit(t, 'pbx.example', 'PBX server')
    t.wait(lambda v: re.search(r'PBX server\s+pbx\.example', v), 10, 'server typed')
    t.key('DOWN'); t.key('DOWN')
    edit(t, '201', 'Extension')
    t.key('DOWN')
    edit(t, 'wizpw-s4-test', 'Password')
    t.wait(lambda v: re.search(r'Password\s+set', v) and re.search(r'Extension\s+201', v), 10, 'account filled')
    t.save('2-account')
    assert 'wizpw-s4-test' not in t.view()
    checks.append('account step takes server, extension and a masked password')
    t.key('F3')
    t.wait(lambda v: 'Port type' in v and 'Port speed' in v, 10, 'port step')
    if re.search(r'Port type\s+pipe', t.view()):
        # The driver is installed, so its COM ports come first. This run uses TCP: adding modems like a pipe modem
        # would create driver ports, and that needs a person at the Windows prompt.
        t.key('ENTER', 1.0)
        t.wait(lambda v: 'Enter picks' in v, 10, 'port type list')
        t.save('3-port-list')
        t.key('DOWN'); t.key('ENTER', 1.0)
    t.wait(lambda v: re.search(r'Port type\s+tcp', v), 10, 'port type tcp')
    t.save('3-port')
    checks.append('port type is picked from a list')
    t.key('F3')
    t.wait(lambda v: 'Fastest standard' in v and 'Error control' in v, 10, 'modem step')
    t.save('4-modem')
    v = t.view()
    assert re.search(r'Fastest standard\s+V92', v) and re.search(r'Highest rate \(bps\)\s+56000', v), 'defaults'
    assert re.search(r'Error control\s+3\s+V\.42', v), 'error control default is V.42'
    t.key('DOWN'); t.key('DOWN'); t.key('ENTER', 1.0)
    t.wait(lambda v: 'Enter picks' in v and 'MNP' in v, 10, 'error control list')
    t.save('4-error-control-list')
    t.key('ESC', 1.5)
    checks.append('modem step defaults to V92 56000 with V.42; error control is a list with meanings')
    t.key('F3')
    t.wait(lambda v: 'test call' in v.lower() and 'Enter runs' in v, 10, 'test step')
    t.key('ENTER', 1.0)
    t.wait(lambda v: 'passed: F3 to save' in v or 'failed:' in v, 240, 'test call result')
    t.save('5-test')
    assert 'passed: F3 to save' in t.view(), 'loopback test call failed'
    checks.append('the loopback test call passes inside the wizard')
    t.key('F3')
    t.wait(lambda v: 'Ready to save' in v, 10, 'save step')
    t.save('6-save')
    t.key('ENTER', 2.0)
    t.wait(lambda v: 'set up' in v and 'first run' not in v, 20, 'saved, back in setup')
    t.save('7-editor')
    doc = tomllib.loads(TOML.read_text(encoding='utf-8'))
    m1 = next(m for m in doc['modem'] if m['id'] == 'modem-1')
    text = TOML.read_text(encoding='utf-8')
    report['toml'] = text
    assert m1.get('account') == 'pbx' and doc['account']['pbx']['sip']['server'] == 'pbx.example'
    assert m1['sip']['user'] == '201' and str(m1['sip']['password']).startswith('secret:')
    assert 'wizpw-s4-test' not in text
    checks.append('save writes account pbx, extension 201 and a secret reference (no password in the file)')
    t.key('F10', 2.0)
    t.pump(2)
    report['setup_exit'] = t.p.exitstatus if not t.p.isalive() else 'still running'
    if t.p.isalive():
        t.p.terminate(force=True)
    term = None

    # ---- S5 view: two more modems, then the dashboard's rack ---------------------------------------------------
    for n in (2, 3):
        r = subprocess.run([str(EXE), 'setup', '--config', str(TOML), 'add', '--like', 'modem-1'],
                           capture_output=True, text=True, timeout=120)
        report[f'add_{n}'] = f'exit {r.returncode}: {(r.stdout + r.stderr).strip()}'
        assert r.returncode == 0, report[f'add_{n}']
    doc = tomllib.loads(TOML.read_text(encoding='utf-8'))
    users = [m['sip']['user'] for m in doc['modem'] if not m.get('removed')]
    report['users'] = users
    assert users == ['201', '202', '203'], users
    checks.append('setup add --like modem-1 twice gives extensions 202 and 203')
    term = Term([str(EXE), '--tui', '--config', str(TOML)])
    t = term
    t.wait(lambda v: '3 nodes' in v, 120, 'rack with 3 nodes')
    # Workers start one after another; wait for all three rather than a fixed time (a busy host is slower).
    t.wait(lambda v: len(re.findall(r'\u2551[> ] [123] .*waiting', v)) == 3, 120, 'three nodes waiting')
    t.save('8-rack')
    rows = [l for l in t.screen.display if re.match(r'\u2551[> ] ([123]) ', l)]
    report['rack_rows'] = [r.rstrip() for r in rows]
    assert [r[3] for r in rows] == ['1', '2', '3'] and all('waiting' in r for r in rows), 'rack does not list three nodes'
    checks.append('the dashboard opens on a rack of three nodes')
    t.key('2'); t.key('ENTER', 2.0)
    t.wait(lambda v: 'Node 2 of 3' in v or 'of 3' in v, 15, 'node 2 front panel')
    t.save('9-node2')
    checks.append('a node opens from the rack')
    t.key('\x03', 3.0)
    report['status'] = 'PASS'
except Exception as exc:
    report['status'] = 'FAIL'
    report['error'] = f'{type(exc).__name__}: {exc}'
    if term:
        term.save('failure')
finally:
    if term and term.p.isalive():
        term.p.terminate(force=True)
    (OUT / 'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'toml'}, indent=2))
