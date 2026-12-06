"""Where El-Modem keeps passwords: the operating system's store when there is one, otherwise a file only the user can
read. The configuration file holds references (``secret:modem-1/p0/sip.password/v1``), never a password.

No password ever travels in a process argument or an environment variable:
  Windows  Credential Manager through advapi32 (CredWriteW / CredReadW / CredDeleteW), in process
  Linux    Secret Service through ``secret-tool``; the password goes on stdin, the reference is the only argument
  macOS    the login Keychain through ``security -i``; the whole command, password hex-encoded, goes on stdin
  file     ``secrets.json`` with mode 0600 in a 0700 directory (plaintext at rest, like an SSH key; setup says so)

Phase S1 of plans/el-modem-setup-plan.md (sections 6, 12.3 and 12.8).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from modem_storage import atomic_json

PREFIX = 'secret:'
SERVICE = 'El-Modem'
REFERENCE = re.compile(r'secret:[A-Za-z0-9._/-]{1,200}')


class SecretError(Exception):
    """The store refused or is unavailable. The message never contains a password."""


def is_reference(value):
    return isinstance(value, str) and bool(REFERENCE.fullmatch(value))


def reference(modem, profile, key, version):
    return f'{PREFIX}{modem}/p{profile}/{key}/v{version}'


def _check(ref):
    if not is_reference(ref):
        raise SecretError('not a secret reference')
    return ref[len(PREFIX):]


class FileStore:
    name = 'file'
    plaintext = True

    def __init__(self, path):
        self.path = Path(path)

    def available(self):
        return True

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise SecretError(f'secret file unreadable: {type(exc).__name__}') from None
        return data if isinstance(data, dict) else {}

    def get(self, ref):
        return self._read().get(_check(ref))

    def put(self, ref, value):
        data = self._read()
        data[_check(ref)] = str(value)
        try:
            atomic_json(self.path, data)                   # 0600 file in a 0700 directory
        except OSError as exc:
            raise SecretError(f'secret file not written: {type(exc).__name__}') from None

    def delete(self, ref):
        data = self._read()
        if data.pop(_check(ref), None) is not None:
            try:
                atomic_json(self.path, data)
            except OSError as exc:
                raise SecretError(f'secret file not written: {type(exc).__name__}') from None


class WindowsCredentialStore:
    """Generic credentials named ``El-Modem:<reference>``, persisted for this user on this machine."""
    name = 'windows-credential-manager'
    plaintext = False

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ctypes, self.wintypes = ctypes, wintypes

        class CREDENTIAL(ctypes.Structure):
            _fields_ = [('Flags', wintypes.DWORD), ('Type', wintypes.DWORD), ('TargetName', wintypes.LPWSTR),
                        ('Comment', wintypes.LPWSTR), ('LastWritten', wintypes.FILETIME),
                        ('CredentialBlobSize', wintypes.DWORD), ('CredentialBlob', ctypes.POINTER(ctypes.c_char)),
                        ('Persist', wintypes.DWORD), ('AttributeCount', wintypes.DWORD),
                        ('Attributes', ctypes.c_void_p), ('TargetAlias', wintypes.LPWSTR),
                        ('UserName', wintypes.LPWSTR)]
        self.CREDENTIAL = CREDENTIAL
        advapi = ctypes.WinDLL('advapi32', use_last_error=True)
        self.CredWriteW = advapi.CredWriteW
        self.CredWriteW.argtypes = [ctypes.POINTER(CREDENTIAL), wintypes.DWORD]
        self.CredWriteW.restype = wintypes.BOOL
        self.CredReadW = advapi.CredReadW
        self.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   ctypes.POINTER(ctypes.POINTER(CREDENTIAL))]
        self.CredReadW.restype = wintypes.BOOL
        self.CredDeleteW = advapi.CredDeleteW
        self.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        self.CredDeleteW.restype = wintypes.BOOL
        self.CredFree = advapi.CredFree
        self.CredFree.argtypes = [ctypes.c_void_p]

    CRED_TYPE_GENERIC, CRED_PERSIST_LOCAL_MACHINE, ERROR_NOT_FOUND = 1, 2, 1168
    ERROR_NO_SUCH_LOGON_SESSION = 1312

    def available(self):
        """A read of a name nobody has: 'not found' means this logon has a credential store. A network logon (SSH)
        or a service without a loaded profile answers 'no such logon session' (1312) instead."""
        ctypes = self.ctypes
        pointer = ctypes.POINTER(self.CREDENTIAL)()
        if self.CredReadW(f'{SERVICE}:probe', self.CRED_TYPE_GENERIC, 0, ctypes.byref(pointer)):
            self.CredFree(pointer)
            return True
        return ctypes.get_last_error() == self.ERROR_NOT_FOUND

    def _target(self, ref):
        return f'{SERVICE}:{_check(ref)}'

    def get(self, ref):
        ctypes = self.ctypes
        pointer = ctypes.POINTER(self.CREDENTIAL)()
        if not self.CredReadW(self._target(ref), self.CRED_TYPE_GENERIC, 0, ctypes.byref(pointer)):
            error = ctypes.get_last_error()
            if error == self.ERROR_NOT_FOUND:
                return None
            raise SecretError(f'Credential Manager read failed ({error})')
        try:
            credential = pointer.contents
            blob = ctypes.string_at(credential.CredentialBlob, credential.CredentialBlobSize)
            return blob.decode('utf-16-le')
        finally:
            self.CredFree(pointer)

    def put(self, ref, value):
        ctypes = self.ctypes
        blob = str(value).encode('utf-16-le')
        buffer = ctypes.create_string_buffer(blob, len(blob))
        credential = self.CREDENTIAL()
        credential.Type = self.CRED_TYPE_GENERIC
        credential.TargetName = self._target(ref)
        credential.CredentialBlobSize = len(blob)
        credential.CredentialBlob = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))
        credential.Persist = self.CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = 'el-modem'
        if not self.CredWriteW(ctypes.byref(credential), 0):
            raise SecretError(f'Credential Manager write failed ({ctypes.get_last_error()})')

    def delete(self, ref):
        if not self.CredDeleteW(self._target(ref), self.CRED_TYPE_GENERIC, 0):
            error = self.ctypes.get_last_error()
            if error != self.ERROR_NOT_FOUND:
                raise SecretError(f'Credential Manager delete failed ({error})')


def _run(argv, stdin=b'', timeout=10):
    try:
        return subprocess.run(argv, input=stdin, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SecretError(f'{Path(argv[0]).name} failed: {type(exc).__name__}') from None


class SecretToolStore:
    """Linux Secret Service (GNOME Keyring, KWallet's bridge, KeePassXC) through libsecret's ``secret-tool``."""
    name = 'secret-service'
    plaintext = False

    def __init__(self, tool=None):
        self.tool = tool or shutil.which('secret-tool')

    def available(self):
        if not self.tool or not os.environ.get('DBUS_SESSION_BUS_ADDRESS'):
            return False
        # A lookup of a name nobody has: 1 = not found (the service answered); anything else = no usable keyring.
        try:
            probe = _run([self.tool, 'lookup', 'service', SERVICE, 'ref', 'probe'], timeout=5)
        except SecretError:
            return False
        return probe.returncode in (0, 1) and not probe.stderr.strip()

    def get(self, ref):
        result = _run([self.tool, 'lookup', 'service', SERVICE, 'ref', _check(ref)])
        if result.returncode == 0:
            return result.stdout.decode('utf-8')
        if result.returncode == 1 and not result.stderr.strip():
            return None
        raise SecretError('Secret Service lookup failed')

    def put(self, ref, value):
        result = _run([self.tool, 'store', f'--label={SERVICE} {_check(ref)}', 'service', SERVICE, 'ref',
                       _check(ref)], stdin=str(value).encode('utf-8'))
        if result.returncode != 0:
            raise SecretError('Secret Service store failed')

    def delete(self, ref):
        result = _run([self.tool, 'clear', 'service', SERVICE, 'ref', _check(ref)])
        if result.returncode not in (0, 1):
            raise SecretError('Secret Service clear failed')


class KeychainStore:
    """macOS login Keychain. ``security -i`` reads commands on stdin, so the password (hex, ``-X``) is never an
    argument; reads print only the password."""
    name = 'macos-keychain'
    plaintext = False

    def __init__(self, tool='/usr/bin/security'):
        self.tool = tool

    def available(self):
        if not Path(self.tool).exists():
            return False
        try:
            return _run([self.tool, 'show-keychain-info'], timeout=5).returncode == 0
        except SecretError:
            return False

    def get(self, ref):
        result = _run([self.tool, 'find-generic-password', '-s', SERVICE, '-a', _check(ref), '-w'])
        if result.returncode == 0:
            return result.stdout.decode('utf-8').rstrip('\n')
        if result.returncode == 44:                        # errSecItemNotFound
            return None
        raise SecretError('Keychain read failed')

    def put(self, ref, value):
        command = (f'add-generic-password -U -s {SERVICE} -a {_check(ref)} '
                   f'-X {str(value).encode("utf-8").hex()}\n')
        result = _run([self.tool, '-i'], stdin=command.encode('ascii'))
        if result.returncode != 0 or result.stderr.strip():
            raise SecretError('Keychain write failed')

    def delete(self, ref):
        result = _run([self.tool, 'delete-generic-password', '-s', SERVICE, '-a', _check(ref)])
        if result.returncode not in (0, 44):
            raise SecretError('Keychain delete failed')


def open_store(directory, prefer=None):
    """The store for this machine. ``prefer`` (or EL_MODEM_SECRET_STORE) may force 'file' or 'system'."""
    prefer = prefer or os.environ.get('EL_MODEM_SECRET_STORE', '')
    fallback = FileStore(Path(directory) / 'secrets.json')
    if prefer == 'file':
        return fallback
    candidates = []
    if sys.platform == 'win32':
        candidates.append(WindowsCredentialStore)
    elif sys.platform == 'darwin':
        candidates.append(KeychainStore)
    else:
        candidates.append(SecretToolStore)
    for make in candidates:
        try:
            store = make()
            if store.available():
                return store
        except (OSError, AttributeError, SecretError):
            continue
    if prefer == 'system':
        raise SecretError('no system secret store is available')
    return fallback


class Journal:
    """Every secret written is journalled before the configuration file that names it is committed. Start-up and
    cleanup reconcile the journal: a secret no persisted profile, pending transaction or backup references is
    deleted, however many retries left orphans behind (plan 12.8)."""

    def __init__(self, path):
        self.path = Path(path)

    def entries(self):
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            return []
        return data if isinstance(data, list) else []

    def _write(self, entries):
        atomic_json(self.path, entries)

    def begin(self, txn, refs):
        entries = [e for e in self.entries() if e.get('txn') != txn]
        entries.append({'txn': txn, 'refs': sorted(refs), 'state': 'pending'})
        self._write(entries)

    def commit(self, txn):
        entries = self.entries()
        for entry in entries:
            if entry.get('txn') == txn:
                entry['state'] = 'committed'
        self._write(entries)

    def pending_refs(self):
        return {r for e in self.entries() if e.get('state') == 'pending' for r in e.get('refs', ())}

    def reconcile(self, store, referenced, keep_pending=()):
        """Delete journalled secrets nothing references. ``referenced``: refs in the file and every retained backup.
        ``keep_pending``: transactions still in progress (their refs are kept). Returns the refs deleted."""
        deleted, remaining = [], []
        for entry in self.entries():
            if entry.get('txn') in keep_pending:
                remaining.append(entry)
                continue
            orphans = [r for r in entry.get('refs', ()) if r not in referenced]
            for ref in orphans:
                try:
                    store.delete(ref)
                    deleted.append(ref)
                except SecretError:
                    remaining.append({'txn': entry.get('txn'), 'refs': [ref], 'state': 'cleanup'})
            kept = [r for r in entry.get('refs', ()) if r in referenced]
            if kept:
                remaining.append({'txn': entry.get('txn'), 'refs': kept, 'state': 'committed'})
        self._write(remaining)
        return deleted
