"""A COM port for each new modem (phase S5, plan section 12.6): adding a modem on Windows is a transaction over the
driver installer, the new modem's block and nothing else.

  1. Under a lock (two setups at once must not take the same port), find a driver port no modem uses.
  2. If there is none, create one: elmodem-drvinst add-port, with one Windows (UAC) prompt.
  3. Identify the new port by comparing `status` before and after, and check no modem uses its pipe.
  4. Add the modem on that pipe (its block in el-modem.toml).
  5. If 3 or 4 fails, remove exactly the port this transaction created (remove-port --pipe), never another one.

A cancelled prompt changes nothing. A crash between 2 and 4 leaves a port no modem uses; the next add takes it.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import config_file

ERROR_CANCELLED = 1223                  # the person said No at the Windows prompt


class PortError(Exception):
    pass


def _norm(pipe):
    from modem_serial_pipe import normalize_pipe_name
    return normalize_pipe_name(pipe or '').casefold()


DRIVER_APP_ID = '{0F4B7C2E-9D13-4E8A-B6A1-5E2C7D9F3A64}'      # packaging/windows-driver/el-modem-driver.iss
DRIVER_FOLDER = 'El-Modem Virtual COM Driver'                 # its DefaultDirName under Program Files


def driver_install_folder():
    """Where the driver package was installed: its uninstall record's InstallLocation (the person may have chosen
    another folder), or None."""
    try:
        import winreg
    except ImportError:
        return None
    name = rf'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\{DRIVER_APP_ID}_is1'
    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, name, 0, winreg.KEY_READ | view) as key:
                return Path(winreg.QueryValueEx(key, 'InstallLocation')[0])
        except OSError:
            continue
    return None


def drvinst_path():
    """elmodem-drvinst.exe: EL_MODEM_DRVINST, beside el-modem.exe, or where the driver package installed it."""
    candidates = []
    if os.environ.get('EL_MODEM_DRVINST'):
        candidates.append(Path(os.environ['EL_MODEM_DRVINST']))
    candidates.append(Path(sys.executable).with_name('elmodem-drvinst.exe'))
    folder = driver_install_folder()
    if folder:
        candidates.append(folder / 'elmodem-drvinst.exe')
    for root in (os.environ.get('ProgramFiles'), os.environ.get('ProgramW6432'), os.environ.get('ProgramFiles(x86)')):
        if root:
            candidates.append(Path(root) / DRIVER_FOLDER / 'elmodem-drvinst.exe')
    return next((p for p in candidates if p.is_file()), None)


def run_elevated(path, args):
    """Run an executable with administrator rights (one UAC prompt) and return its exit code; ERROR_CANCELLED when
    the person declines. Windows only."""
    import ctypes
    from ctypes import wintypes

    class SHELLEXECUTEINFOW(ctypes.Structure):
        _fields_ = [('cbSize', wintypes.DWORD), ('fMask', ctypes.c_ulong), ('hwnd', wintypes.HWND),
                    ('lpVerb', wintypes.LPCWSTR), ('lpFile', wintypes.LPCWSTR), ('lpParameters', wintypes.LPCWSTR),
                    ('lpDirectory', wintypes.LPCWSTR), ('nShow', ctypes.c_int), ('hInstApp', wintypes.HINSTANCE),
                    ('lpIDList', ctypes.c_void_p), ('lpClass', wintypes.LPCWSTR), ('hkeyClass', wintypes.HKEY),
                    ('dwHotKey', wintypes.DWORD), ('hIconOrMonitor', wintypes.HANDLE),
                    ('hProcess', wintypes.HANDLE)]
    SEE_MASK_NOCLOSEPROCESS, SW_HIDE, INFINITE = 0x40, 0, 0xFFFFFFFF
    info = SHELLEXECUTEINFOW()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = 'runas'
    info.lpFile = str(path)
    info.lpParameters = subprocess.list2cmdline(args)
    info.nShow = SW_HIDE
    shell32 = ctypes.WinDLL('shell32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        return ctypes.get_last_error() or ERROR_CANCELLED
    try:
        kernel32.WaitForSingleObject(info.hProcess, INFINITE)
        code = wintypes.DWORD()
        kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
        return code.value
    finally:
        kernel32.CloseHandle(info.hProcess)


class Driver:
    """elmodem-drvinst: `status` needs no rights; add-port and remove-port go through one elevation each."""

    def __init__(self, path=None, elevate=run_elevated, runner=subprocess.run):
        self.path = Path(path) if path else drvinst_path()
        self.elevate, self.runner = elevate, runner

    def available(self):
        return self.path is not None

    def status(self):
        if not self.path:
            raise PortError('the El-Modem driver is not installed (no elmodem-drvinst)')
        result = self.runner([str(self.path), 'status'], capture_output=True, text=True, timeout=60)
        try:
            data = json.loads(result.stdout)
        except ValueError:
            raise PortError(f'elmodem-drvinst status gave no answer ({result.returncode})') from None
        if not data.get('installed'):
            raise PortError('the El-Modem driver is not installed')
        return data

    def add_port(self):
        return self.elevate(self.path, ['add-port'])

    def remove_port(self, pipe):
        return self.elevate(self.path, ['remove-port', '--pipe', pipe])


def used_pipes(supervisor):
    return {_norm(s.serial_device) for s in supervisor.specs if s.serial == 'pipe'}


def port_for_new_modem(driver, used):
    """(pipe, COM name, created, reboot). An existing driver port no modem uses first; otherwise a new one."""
    ports = driver.status().get('ports', [])
    free = [p for p in ports if p.get('present') and _norm(p.get('pipe')) not in used]
    if free:
        from modem_serial_pipe import normalize_pipe_name
        free.sort(key=lambda p: normalize_pipe_name(p['pipe']))
        return free[0]['pipe'], free[0].get('port', ''), False, False
    before = {p['instance_id'] for p in ports}
    code = driver.add_port()
    if code == ERROR_CANCELLED:
        raise PortError('cancelled at the Windows prompt; nothing was changed')
    if code not in (0, 3):
        raise PortError(f'the driver could not create a port (elmodem-drvinst add-port exit {code})')
    new = [p for p in driver.status().get('ports', []) if p['instance_id'] not in before]
    if len(new) != 1:
        raise PortError(f'could not identify the port just created ({len(new)} new ports)')
    port = new[0]
    if _norm(port.get('pipe')) in used:                    # cannot happen unless something else raced us
        driver.remove_port(port['pipe'])
        raise PortError('the new port\'s pipe is already used by a modem; it was removed again')
    return port['pipe'], port.get('port', ''), True, code == 3


def add_modem(supervisor, like=None, driver=None, name=None):
    """Add a modem on its own driver port (creating the port if needed), optionally set up like ``like``.
    Returns (spec, notes). On failure after a port was created, that port alone is removed again."""
    driver = driver or Driver()
    lock = supervisor.toml.with_name('el-modem.ports')
    with config_file.locked(lock, timeout=600):            # a UAC prompt may wait on a person
        # Another setup may have added a modem (and taken a port) since this one read the file: read it again under
        # the lock, or that modem's new port would look free.
        if getattr(supervisor, 'mode', 'toml') == 'toml' and supervisor.toml.exists():
            supervisor._load_toml()
        pipe, com, created, reboot = port_for_new_modem(driver, used_pipes(supervisor))
        try:
            if like:
                spec, notes = supervisor.add_like(like, device=pipe)
            else:
                spec, notes = supervisor.add(name=name, serial='pipe', device=pipe), []
        except BaseException:
            if created:
                driver.remove_port(pipe)
            raise
    notes = list(notes) + [f'{com or "its COM port"} (pipe {pipe})' + (', created' if created else '')]
    if reboot:
        notes.append('Windows asks for a restart before the new port works')
    return spec, notes


def remove_port_of(supervisor, ident, driver=None):
    """`setup remove --port`: the removed modem's driver port, if no other modem uses its pipe."""
    driver = driver or Driver()
    spec = next((s for s in supervisor.specs if s.id == ident), None)
    if spec is None or spec.serial != 'pipe':
        raise PortError(f'{ident} has no driver port')
    others = {_norm(s.serial_device) for s in supervisor.specs if s.id != ident and s.serial == 'pipe'}
    if _norm(spec.serial_device) in others:
        raise PortError('another modem uses the same port')
    code = driver.remove_port(spec.serial_device or 'ElModemSerial')
    if code == ERROR_CANCELLED:
        raise PortError('cancelled at the Windows prompt; the port stays')
    if code not in (0, 3):
        raise PortError(f'elmodem-drvinst remove-port exit {code}')
    return code == 3


# ---- what a person picks from: the ports this machine has ----------------------------------------------------------

def windows_com_ports():
    """{COMn: device} from HKLM\\HARDWARE\\DEVICEMAP\\SERIALCOMM, the serial ports Windows has right now."""
    import winreg
    out = {}
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DEVICEMAP\SERIALCOMM')
    except OSError:
        return out
    with key:
        i = 0
        while True:
            try:
                device, port, _ = winreg.EnumValue(key, i)
            except OSError:
                break
            out[str(port).upper()] = str(device)
            i += 1
    return out


def posix_serial_devices():
    import glob
    patterns = ('/dev/ttyUSB*', '/dev/ttyACM*', '/dev/ttyS*', '/dev/cu.*', '/dev/tty.usb*')
    return sorted({p for pattern in patterns for p in glob.glob(pattern)})


def port_choices(backend, used=(), current='', driver=None, platform=None, com_ports=None, devices=None):
    """[(value, label)] a person picks the port from, or None when the backend has no port to pick (tcp, pty, driver).

    pipe: the El-Modem driver's ports, shown by their COM name; ports other modems use are left out.
    com: other serial ports Windows has (El-Modem's own ports are left out: they belong to the pipe type).
    device: /dev/ttyUSB*, ttyACM*, ttyS* and macOS cu.* devices.
    ``current`` stays in the list even when it is not found now, so an existing choice can be kept."""
    platform = platform or sys.platform
    used = {str(u).casefold() for u in used}
    out = []
    if backend == 'pipe':
        driver = driver or Driver()
        try:
            ports = driver.status().get('ports', []) if driver.available() else []
        except (PortError, OSError, subprocess.SubprocessError):
            ports = []
        for p in sorted(ports, key=lambda p: _norm(p.get('pipe'))):
            if not p.get('present') or _norm(p.get('pipe')) in used:
                continue
            out.append((p['pipe'], f'{p.get("port") or "COM?"}  El-Modem port'))
    elif backend == 'com':
        if com_ports is None:
            com_ports = windows_com_ports() if platform == 'win32' else {}
        elmodem = set()
        driver = driver or Driver()
        try:
            if driver.available():
                elmodem = {str(p.get('port', '')).upper() for p in driver.status().get('ports', [])}
        except (PortError, OSError, subprocess.SubprocessError):
            pass
        for port in sorted(com_ports, key=lambda n: (len(n), n)):
            if port in elmodem or port.casefold() in used:
                continue
            out.append((port, f'{port}  {com_ports[port]}'))
    elif backend == 'device':
        for path in (devices if devices is not None else posix_serial_devices()):
            if path.casefold() not in used:
                out.append((path, path))
    else:
        return None
    if current and all(v.casefold() != current.casefold() for v, _ in out):
        out.insert(0, (current, f'{current}  (not found now)'))
    return out
