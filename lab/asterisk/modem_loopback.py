"""The setup test call (phase S4c of plans/el-modem-setup-plan.md): two temporary modems on this machine call each
other over real local SIP signalling and RTP media, train, and carry a fixed payload both ways, compared byte for byte.

Nothing of the user's is touched: the two modems live in a throwaway folder with their own el-modem.toml, free local
ports and TCP serial; their terminals are driven through the supervisor (as the dashboard's terminal is), and the
call ends the way a person ends one (guard time, +++, ATH0). It proves this installation works end to end, the
executable, the DSP, the worker processes and the local network stack, before any PBX is involved.

    el-modem setup --test           runs it with no terminal and prints each step
    el-modem setup --test --standard V32B    the same call trained as V.32bis (or V34, or V22B, the default)
"""
import random
import shutil
import tempfile
import time
from pathlib import Path

PAYLOAD_BYTES = 2048
CALLED_NUMBER = '100'
# The test call's standard: V.22bis 2400 with LAPM. It proves the whole chain (the executable, worker processes, SIP,
# RTP, the DSP and V.42 error correction) and two workers on one machine connect with it in seconds, every time.
# V.32bis and V.34 pairs can be tried with --standard; on a laptop host (a lab host, 2026-12-03) two workers at once ran
# their frames late enough to fail them, so they are not the default check of an installation.
STANDARDS = {
    'V22B': dict(modulation='V22B', automatic='0', min_rate='1200', max_rate='2400'),
    'V32B': dict(modulation='V32B', automatic='0', min_rate='4800', max_rate='14400'),
    'V34': dict(modulation='V34', automatic='0', min_rate='2400', max_rate='33600'),
}
TEST_STANDARD = STANDARDS['V22B']


def payload(seed, size=PAYLOAD_BYTES):
    """Printable text without '+' (the escape character) or XON/XOFF, the same every run."""
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,:-=/#'
    rng = random.Random(seed)
    text = ''.join(rng.choice(alphabet) for _ in range(size - 2))
    return (text + '\r\n').encode('ascii')


class Terminal:
    """One modem's terminal through the supervisor's control channel."""

    def __init__(self, supervisor, ident):
        self.supervisor, self.ident = supervisor, ident
        self.received = bytearray()

    def request(self, action, timeout=10, **fields):
        key = self.supervisor.request(self.ident, action, **fields)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.supervisor.poll()
            if key in self.supervisor.responses:
                response = self.supervisor.responses.pop(key)
                if not response.get('ok'):
                    raise RuntimeError(f'{self.ident} {action}: {response.get("error")}')
                return response.get('value')
            time.sleep(.01)
        raise TimeoutError(f'{self.ident} {action}: no answer')

    def write(self, data):
        self.request('terminal.write', hex=bytes(data).hex())


def _pump(supervisor, terminals):
    supervisor.poll()
    for ident, value in supervisor.events:
        for terminal in terminals:
            if terminal.ident == ident:
                terminal.received.extend(bytes.fromhex(value))
    supervisor.events.clear()


def run(progress=print, timeout=150, work=None, keep=False, standard='V22B'):
    """The test call, tried once more with fresh ports if a modem could not start: Windows reserves port ranges
    that move, so a port that was free when chosen can be refused a moment later (WinError 10013)."""
    result = _run_once(progress, timeout, work, keep, standard)
    if not result['ok'] and 'did not start' in result.get('why', '') and not work:
        progress('a modem could not start (its port was refused); trying again with other ports')
        retry = _run_once(progress, timeout, None, keep, standard)
        retry['steps'] = result['steps'] + retry['steps']
        return retry
    return result


def _run_once(progress=print, timeout=150, work=None, keep=False, standard='V22B'):
    """Run the test call. ``progress(text)`` gets each step. Returns a dict: ok, steps, connect (both sides),
    seconds, and why when it failed."""
    from config_cli import write_settings
    import config_schema
    from modem_supervisor import Supervisor
    started = time.monotonic()
    folder = Path(work) if work else Path(tempfile.mkdtemp(prefix='el-modem-test-call-'))
    result = dict(ok=False, steps=[], connect={}, folder=str(folder))

    def step(text):
        result['steps'].append(text)
        progress(text)

    supervisor = None
    try:
        step('preparing two temporary modems')
        supervisor = Supervisor(folder / 'el-modem.toml')
        caller, answerer = supervisor.add(name='Test caller', serial='tcp'), supervisor.add(name='Test answerer',
                                                                                            serial='tcp')
        table = config_schema.keys()

        def link(doc):
            next(b for b in doc['modem'] if b['id'] == caller.id)['account'] = 'loopback'
        write_settings(supervisor.toml, table, [
            (table['sip.server'], 'account', 'loopback', 0, '127.0.0.1'),
            (table['sip.port'], 'account', 'loopback', 0, str(answerer.sip_port)),
            (table['s0'], 'modem', answerer.id, 0, '1'),
            (table['modem.error_control'], 'modem', caller.id, 0, '3'),
            (table['modem.error_control'], 'modem', answerer.id, 0, '3'),
        ] + [(table[f'modem.{name}'], 'defaults', None, 0, value) for name, value in STANDARDS[standard].items()],
            also=link)
        supervisor._load_toml()
        step(f'starting them (SIP {caller.sip_port} calls SIP {answerer.sip_port} on 127.0.0.1)')
        for spec in (caller, answerer):
            supervisor.start(spec.id)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            supervisor.poll()
            states = [supervisor.states.get(s.id, {}).get('state') for s in (caller, answerer)]
            if all(state == 'idle' for state in states):
                break
            if 'failed' in states:
                errors = [supervisor.states[s.id].get('error') for s in (caller, answerer)]
                raise RuntimeError(f'a modem did not start: {errors}')
            time.sleep(.05)
        else:
            raise TimeoutError('the modems did not become ready within 90 s')
        a, b = Terminal(supervisor, caller.id), Terminal(supervisor, answerer.id)
        for terminal in (a, b):
            terminal.request('terminal.open')
            terminal.write(b'ATE0\r')
        time.sleep(.5)
        _pump(supervisor, (a, b))
        a.received.clear()
        b.received.clear()
        step(f'dialing: ATDT{CALLED_NUMBER}')
        a.write(f'ATDT{CALLED_NUMBER}\r'.encode())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _pump(supervisor, (a, b))
            for terminal in (a, b):
                text = terminal.received.decode('latin-1')
                if 'CONNECT' in text and not result['connect'].get(terminal.ident):
                    line = text[text.index('CONNECT'):].split('\r')[0].split('\n')[0].strip()
                    if '\r' in text[text.index('CONNECT'):] or '\n' in text[text.index('CONNECT'):]:
                        result['connect'][terminal.ident] = line
                        step(f'{"caller" if terminal is a else "answerer"}: {line}')
                for word in ('NO CARRIER', 'BUSY', 'NO DIALTONE', 'NO ANSWER', 'ERROR'):
                    if word in text and not result['connect'].get(terminal.ident):
                        raise RuntimeError(f'{"caller" if terminal is a else "answerer"} said {word}')
            if len(result['connect']) == 2:
                break
            time.sleep(.05)
        else:
            raise TimeoutError(f'no CONNECT on both sides within {timeout} s')
        for terminal in (a, b):
            text = terminal.received.decode('latin-1')
            after = text.index('CONNECT')
            end = min(i for i in (text.find('\r', after), text.find('\n', after)) if i >= 0)
            del terminal.received[:end + 1]
            while terminal.received[:1] in (b'\r', b'\n'):
                del terminal.received[:1]
        up, down = payload(1), payload(2)
        step(f'sending {len(up)} bytes each way')
        a.write(up)
        b.write(down)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            _pump(supervisor, (a, b))
            if len(b.received) >= len(up) and len(a.received) >= len(down):
                break
            time.sleep(.05)
        got_up, got_down = bytes(b.received[:len(up)]), bytes(a.received[:len(down)])
        result['up_ok'], result['down_ok'] = got_up == up, got_down == down
        if not (result['up_ok'] and result['down_ok']):
            raise RuntimeError(f'payload differs: caller to answerer {len(b.received)}/{len(up)} bytes '
                               f'{"exact" if result["up_ok"] else "WRONG"}, answerer to caller '
                               f'{len(a.received)}/{len(down)} {"exact" if result["down_ok"] else "WRONG"}')
        step('both payloads arrived exactly')
        step('hanging up: guard time, +++, ATH0')
        time.sleep(1.2)
        a.write(b'+++')
        time.sleep(1.2)
        a.write(b'ATH0\r')
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            _pump(supervisor, (a, b))
            if b'NO CARRIER' in bytes(b.received) and b'OK' in bytes(a.received):
                break
            time.sleep(.05)
        else:
            raise TimeoutError('the call did not end cleanly within 30 s')
        result['ok'] = True
        step(f'test call passed in {time.monotonic() - started:.0f} s')
    except Exception as exc:                       # noqa: BLE001 -- the result says why, the caller shows it
        result['why'] = f'{type(exc).__name__}: {exc}'
        step(f'test call FAILED: {exc}')
        if supervisor is not None:
            for ident in [s.id for s in supervisor.specs]:        # stopped workers' logs too
                log = supervisor.root / ident / 'worker.log'
                try:
                    result.setdefault('logs', {})[ident] = log.read_text(errors='replace')[-3000:]
                except OSError:
                    pass
    finally:
        result['seconds'] = round(time.monotonic() - started, 1)
        if supervisor is not None:
            try:
                supervisor.close()
            except Exception:                      # noqa: BLE001
                pass
        if not keep and not work:
            shutil.rmtree(folder, ignore_errors=True)
    return result
