"""Packaged supervisor/TUI entrypoint, with legacy DCE CLI compatibility."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

# OpenBLAS reads its thread count once, when numpy loads. Set it before any import can load numpy: every start-up
# fit is small, and spreading one over all cores costs far more than it saves (200x on a throttled Windows host).
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

_PACKAGING=Path(__file__).resolve().parents[2]/'packaging'
if _PACKAGING.is_dir(): sys.path.insert(0,str(_PACKAGING))


WORKER_PASSTHROUGH_ENV=(
    'V34_GAP_FEEDBACK', 'V34_GAP_RECOVERY', 'V34_EQUALIZER_BACKEND',
    'V34_NATIVE_FEEDBACK', 'V34_SYMBOL_INTERP_NATIVE', 'V32_NUMPY_METRICS',
    'EL_MODEM_WINDOWS_TIMER_RESOLUTION_MS', 'EL_MODEM_TIMING_TRACE',
    'EL_MODEM_TX_WATCHDOG', 'EL_MODEM_RECORDING', 'EL_MODEM_RECORDING_SECONDS', 'EL_MODEM_PIPE_TRACE',
)  # explicitly opted-in experiments/diagnostics; all other modem env is scrubbed
WORKER_SCRUB_PREFIXES=('V34_','V42_','MODEM_','EL_MODEM_')


def worker_passthrough_environment(environ=None):
    """Return the small, explicit set of parent settings workers may inherit."""
    environ = os.environ if environ is None else environ
    return {key: environ[key] for key in WORKER_PASSTHROUGH_ENV if key in environ}

def worker_runtime_environment(environ, profile_settings=None):
    """Build an isolated modem environment, then apply explicit per-modem settings."""
    from native_runtime import COMPILED_MODES, NATIVE_ENV
    from modem_settings import ENV
    result={key:value for key,value in environ.items()
            if not key.startswith(WORKER_SCRUB_PREFIXES)}
    result.update(NATIVE_ENV)
    result.update(worker_passthrough_environment(environ))
    for name,value in (profile_settings or {}).items():
        if name in ENV:
            result[ENV[name][0]]=str(value)
    result.update(dict.fromkeys(COMPILED_MODES,result['EL_MODEM_COMPILED']))
    result['EL_MODEM_FACTORY_NATIVE']='1'
    return result

def use_factory_settings():
    """Make a modem object of this process start with the settings a worker's has. Setup, the config command and the
    move from the old files show, compare and save settings against that; workers scrub this and set their own."""
    os.environ['EL_MODEM_FACTORY_NATIVE']='1'

def use_compiled_modes():
    """The modem with its flags on the command line runs in this process: compiled too, unless its environment says no."""
    from native_runtime import COMPILED_MODES
    for name in COMPILED_MODES:
        os.environ.setdefault(name,os.environ.get('EL_MODEM_COMPILED','1'))

def worker_profile_settings(directory):
    """Read the selected modem's persisted extended settings, if present."""
    profile=Path(directory)/'profiles.json'
    if not profile.exists():
        return {}
    return json.loads(profile.read_text()).get('profiles',{}).get('0',{}).get('extended_settings',{})


def saved_blas_threads(document):
    """runtime.blas_threads as this worker powers up with it, or None. A bad file is reported when it is read in full."""
    name='runtime.blas_threads'
    try:
        if document.get('config'):
            from config_file import power_up_value
            value=power_up_value(document['config'],document['spec']['id'],name)
        else:value=worker_profile_settings(Path(document['directory'])).get(name)
        return str(int(value)) if value is not None and 1<=int(value)<=128 else None
    except Exception:       # noqa: BLE001
        return None

def worker(path,fd=None):
    import signal
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    from modem_settings import ENV
    document=json.loads(Path(path).read_text()); spec=document['spec']; directory=Path(document['directory'])

    # Reading el-modem.toml below imports the DCE, and numpy with it, before the full worker environment is applied.
    from native_runtime import NATIVE_ENV
    os.environ['OPENBLAS_NUM_THREADS']=saved_blas_threads(document) or NATIVE_ENV['OPENBLAS_NUM_THREADS']

    profile=directory/'profiles.json'
    nvram=None
    if document.get('config'):
        # el-modem.toml: the power-up profile's switches set the environment; &W/&Z/&Y/ATZ go through the file.
        from config_nvram import TomlNvram
        from secret_store import open_store
        nvram=TomlNvram(document['config'],spec['id'],open_store(Path(document['config']).parent))
        profiles,_,power_up=nvram.load()
        settings=(profiles.get(power_up) or {}).get('extended_settings',{})
    else:settings=worker_profile_settings(directory)
    runtime_env=worker_runtime_environment(os.environ.copy(),settings)
    os.environ.clear()
    os.environ.update(runtime_env)

    boot={'instance.name':'name','serial.backend':'serial','serial.tcp_port':'serial_port','serial.tcp_host':'serial_host',
          'serial.device':'serial_device','serial.baud':'serial_baud',
          'sip.bind_host':'sip_host','sip.bind_port':'sip_port','sip.media_host':'media_host','sip.media_port':'media_port'}
    for name,key in boot.items(): os.environ[ENV[name][0]]=str(spec[key])
    for name,key in boot.items():
        value=os.environ[ENV[name][0]]
        spec[key]=int(value) if key.endswith(('port','baud')) else value
    from modem_supervisor import ModemSpec
    ModemSpec(**spec).validate()
    from modem_control import WorkerControl
    from modem_serial import DriverSerial, LegacySerial
    from modem_dce import main
    link=str(directory/'serial')
    if Path(link).exists() or Path(link).is_symlink():
        raise ValueError(f'refusing to replace existing serial path: {link}')
    if fd is None:
        import socket
        endpoint=document['control']
        connection=socket.create_connection(('127.0.0.1',endpoint['port']),timeout=10)
        connection.sendall(endpoint['token'].encode())
        control=WorkerControl(connection)
    else:control=WorkerControl(fd)
    serial=None
    def create_serial():
        nonlocal serial
        if spec['serial']=='com':
            from modem_serial_com import ComSerial
            serial=ComSerial(device=spec['serial_device'],baud=spec['serial_baud'])
        elif spec['serial']=='pipe':
            from modem_serial_pipe import PipeSerial
            serial=PipeSerial(device=spec['serial_device'],baud=spec['serial_baud'])
        elif spec['serial']=='device':
            from modem_serial_device import DeviceSerial
            serial=DeviceSerial(device=spec['serial_device'],baud=spec['serial_baud'])
        elif spec['serial']=='rfc2217':
            from modem_serial_rfc2217 import Rfc2217Serial
            serial=Rfc2217Serial(spec['serial_host'],spec['serial_port'],spec['serial_baud'])
        else:
            serial=(DriverSerial(link) if spec['serial']=='driver' else
                    LegacySerial(spec['serial'],link=link,address=f'{spec["serial_host"]}:{spec["serial_port"]}'))
        return serial
    try:
        prefix=str(directory/'captures'/f'run-{time.time_ns()}'/'call')
        Path(prefix).parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        sys.argv=['el-modem','--line-mode','ms','--sip-host',spec['sip_host'],'--sip-port',str(spec['sip_port']),
                  '--media-host',spec['media_host'],'--media-port',str(spec['media_port']),
                  '--metrics-file',prefix+'.metrics.json']+([] if nvram else ['--profile-file',str(profile)])
        from modem_settings import ENV as SETTING_ENV
        if os.environ.get('EL_MODEM_RECORDING',SETTING_ENV['recording.enabled'][1])=='1':
            sys.argv += ['--capture',prefix,'--dsp-capture',prefix+'.dsp','--capture-seconds',os.environ.get('EL_MODEM_RECORDING_SECONDS','600')]
        # Publish the serial endpoint only after imports and native warm-up.
        main(serial_backend=create_serial,control=control,nvram=nvram)
        serial=None # DCE owns cleanup after successful entry.
    finally:
        if serial is not None:
            try: serial.close()
            except OSError: pass
        if not control.channel.closed: control.close()

def follow_parent_executable():
    """Stop like Ctrl+C when the process that started us, running this same executable, goes away.

    A one-file Windows build runs as a child of its own bootloader. Killing only the bootloader (Task
    Manager's End task, Stop-Process, a service manager) left this process running, and with it every
    modem and its COM port. A worker's parent is the supervisor, so it follows that too. Started by
    anything else (a shell, Explorer, a test), nothing is watched."""
    if sys.platform!='win32' or not getattr(sys,'frozen',False): return False
    import ctypes,threading,_thread
    from ctypes import wintypes
    k32=ctypes.WinDLL('kernel32',use_last_error=True)
    k32.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k32.OpenProcess.restype=wintypes.HANDLE
    k32.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]
    k32.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];k32.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=k32.OpenProcess(0x00100000|0x1000,False,os.getppid())   # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    if not handle: return False
    name=ctypes.create_unicode_buffer(32768);size=wintypes.DWORD(len(name))
    if (not k32.QueryFullProcessImageNameW(handle,0,name,ctypes.byref(size)) or
            os.path.normcase(os.path.abspath(name.value))!=os.path.normcase(os.path.abspath(sys.executable))):
        k32.CloseHandle(handle);return False
    def watch():
        k32.WaitForSingleObject(handle,0xFFFFFFFF)
        _thread.interrupt_main()
    threading.Thread(target=watch,daemon=True,name='parent-watch').start()
    return True

def stop_on_first_signal():
    """The first Ctrl+C, SIGTERM or Ctrl+Break ends the run; a further one finds it closing and changes nothing. One
    Ctrl+C can arrive twice: the terminal signals every process of the group, and the packaged program's launcher passes
    its own copy on. The second one broke off the closing with a traceback. Closing has its own time limit (stop)."""
    import signal
    stopping=[]
    def stop(*_):
        if not stopping:
            stopping.append(True);raise KeyboardInterrupt
    for name in ('SIGINT','SIGTERM','SIGBREAK'):
        if hasattr(signal,name): signal.signal(getattr(signal,name),stop)

def main():
    # CTRL_BREAK permits orderly cleanup of Windows process groups.
    import signal
    if hasattr(signal,'SIGBREAK'):
        signal.signal(signal.SIGBREAK,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    follow_parent_executable()
    if '--worker' in sys.argv:
        p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--control-fd',type=int)
        a=p.parse_args();worker(a.worker,a.control_fd);return
    if len(sys.argv)>1 and sys.argv[1] in ('setup','config','provision'): use_factory_settings()
    if len(sys.argv)>1 and sys.argv[1]=='setup':
        from modem_setup import main as setup_main
        raise SystemExit(setup_main(sys.argv[2:]))
    if len(sys.argv)>1 and sys.argv[1]=='config':
        from config_cli import main as config_main
        raise SystemExit(config_main(sys.argv[2:]))
    if len(sys.argv)>1 and sys.argv[1]=='provision':
        from modem_provision import main as provision_main
        raise SystemExit(provision_main(sys.argv[2:]))
    supervisor_flags={'--tui','--headless','--config','--modems','--serial-backend','--serial-device','--serial-baud','--help','-h'}
    if len(sys.argv)>1 and not any(x.split('=')[0] in supervisor_flags for x in sys.argv[1:]):
        use_compiled_modes()
        from modem_dce import main as legacy
        legacy();return
    p=argparse.ArgumentParser(prog='el-modem',
        description='EL-MODEM multi-modem dashboard and native DSP runtime',
        epilog='PBX provisioning: el-modem provision {plan,apply,check,rollback} --help')
    ui=p.add_mutually_exclusive_group();ui.add_argument('--tui',action='store_true');ui.add_argument('--headless',action='store_true')
    p.add_argument('--config',default=str(Path(os.environ.get('XDG_CONFIG_HOME',Path.home()/'.config'))/'el-modem'/'config.json'))
    from modem_serial import new_backend
    serial_choices=('tcp','rfc2217','pipe','com') if sys.platform=='win32' else ('driver','pty','tcp','rfc2217','device') if sys.platform.startswith('linux') else ('pty','tcp','rfc2217','device')
    p.add_argument('--modems',type=int);p.add_argument('--serial-backend',choices=serial_choices,default=new_backend())
    p.add_argument('--serial-device',default='',help='COM port, Windows pipe name, or POSIX tty path (e.g. /dev/ttyUSB0 or /dev/cu.usbserial-*)')
    p.add_argument('--serial-baud',type=int,default=115200,help='DTE serial baud rate for COM, pipe, or device backends')
    a=p.parse_args()
    if a.modems is not None and a.modems<1: p.error('--modems must be positive')
    if not a.headless and not sys.stdin.isatty(): p.error('interactive terminal required; use --headless')
    use_factory_settings()
    from modem_supervisor import Supervisor
    from config_migrate import on_start
    message=on_start(a.config)                      # once: config.json + profiles.json -> el-modem.toml
    if message: print(message,file=sys.stderr)
    try:supervisor=Supervisor(a.config)
    except ValueError as exc:
        print(f'el-modem: {exc}',file=sys.stderr);raise SystemExit(1)
    if a.headless: stop_on_first_signal()
    try:
        supervisor.acquire()
        count=a.modems if a.modems is not None else max(1,len(supervisor.specs))
        while len(supervisor.specs)<count: supervisor.add(serial=a.serial_backend,device=a.serial_device,baud=a.serial_baud)
        if a.modems is not None and len(supervisor.specs)>count: p.error('configuration contains more modems; remove them in the TUI')
        for spec in supervisor.specs:
            if not spec.enabled: continue
            try:
                supervisor.start(spec.id)
                warning=supervisor.open_port_warning(supervisor.effective(spec))
                if warning and a.headless: print(f'el-modem: {spec.id}: {warning}',file=sys.stderr,flush=True)
            except (OSError,ValueError) as exc:
                supervisor.states[spec.id]=dict(state='failed',error=str(exc),lights={})
                if a.headless: print(f'el-modem: {spec.id}: {exc}',file=sys.stderr,flush=True)
        if a.headless:
            from modem_supervisor import Keeper
            keeper=Keeper(supervisor,report=lambda text: print(f'el-modem: {text}',file=sys.stderr,flush=True))
            while True:
                supervisor.poll()
                keeper.tick()
                if not keeper.alive():
                    # Each modem's reason was already printed when it failed; exit plainly, not with a traceback.
                    print('el-modem: no modem workers running',file=sys.stderr);raise SystemExit(1)
                time.sleep(.05)
        else:
            from modem_tui import ModemApp
            ModemApp(supervisor).run()
    except KeyboardInterrupt: pass
    finally: supervisor.close()

if __name__=='__main__': main()
