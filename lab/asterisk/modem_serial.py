"""Driver-backed modem serial endpoint and explicit legacy adapters.

Windows native COM lives in modem_serial_com.py (same interface plus real
modem-control lines); this module keeps the Linux driver and the
PTY/TCP legacy adapters."""
import array
import functools
import glob
import os
import re
import select
import socket
import struct
import subprocess
import time
import sys
from collections import deque
if os.name == 'posix':
    import fcntl
    import termios
    import tty
    from modem_serial_device import OutputBreaks
else: OutputBreaks = object
from serial_port import PtySerial, TcpSerial


def default_backend():
    """What a saved modem that names no port type uses. Fixed, so its port cannot change from one start to the next."""
    return 'driver' if sys.platform.startswith('linux') else 'tcp' if sys.platform=='win32' else 'pty'


def driver_available():
    """The serialsim driver (Linux, installed separately) is loaded and this user may use it."""
    return sys.platform.startswith('linux') and os.access('/dev/ttyPipe',os.R_OK|os.W_OK)


def _secure_boot():
    for path in glob.glob('/sys/firmware/efi/efivars/SecureBoot-*'):
        try:
            with open(path,'rb') as file: return file.read()[4:5]==b'\1'
        except OSError: pass
    return False


@functools.lru_cache(maxsize=None)          # it changes only with a restart
def _key_approved(key):
    env=dict(os.environ); env.pop('LD_LIBRARY_PATH',None)           # the packaged program's libraries are not mokutil's
    try: told=subprocess.run(['mokutil','--test-key',key],capture_output=True,text=True,timeout=5,env=env).stdout
    except (OSError,subprocess.SubprocessError): return False
    return 'is already enrolled' in told


def _signing_key():
    """The certificate DKMS signed the driver with: Ubuntu's own, or the one DKMS made. With both, the driver names it."""
    keys=[k for k in ('/var/lib/shim-signed/mok/MOK.der','/var/lib/dkms/mok.pub') if os.path.exists(k)]
    if len(keys)>1:
        env=dict(os.environ,PATH=os.environ.get('PATH','')+':/usr/sbin:/sbin'); env.pop('LD_LIBRARY_PATH',None)
        try:
            signer=subprocess.run(['modinfo','-F','signer','serialsim'],capture_output=True,timeout=5,env=env).stdout.strip()
            for key in keys:
                with open(key,'rb') as file:
                    if signer and signer in file.read(): return key
        except (OSError,subprocess.SubprocessError): pass
    return keys[0] if keys else None


def _version(kernel):
    """For comparing kernel releases: 6.8.0-155 is newer than 6.8.0-60."""
    return [(1,int(i),'') if i.isdigit() else (0,0,i) for i in re.findall(r'\d+|[a-z]+',kernel)]


def driver_problem():
    """Why the Linux driver cannot be used, in a few words, and what to do about it. Only asked when it cannot."""
    if not sys.platform.startswith('linux'): return 'it is for Linux only','Choose another port type'
    try: owner=os.stat('/dev/ttyPipe').st_gid
    except OSError: owner=None
    if owner is not None:
        import grp
        import pwd
        try: group,user=grp.getgrgid(owner),pwd.getpwuid(os.getuid()).pw_name
        except KeyError: group=None
        if group is None or owner==0:
            return 'only root may use it','Install the driver package, which lets the group dialout use it'
        if user in group.gr_mem:
            return 'log out and in again first',f'You are in the group {group.gr_name} from the next login on'
        return f'you are not in the group {group.gr_name}',f'Run: sudo usermod -aG {group.gr_name} {user}, then log out and in again'
    release=os.uname().release
    packaged=bool(glob.glob('/usr/src/el-modem-serial-*'))
    def built(kernel):
        return any(glob.glob(f'/lib/modules/{kernel}/{place}/serialsim.ko*') for place in ('updates/dkms','updates','extra','weak-updates','local'))
    if not built(release):
        newest=max((os.path.basename(i) for i in glob.glob('/lib/modules/*')),key=_version,default=release)
        if _version(newest)>_version(release) and built(newest):
            return 'it is built for the newer kernel','Restart the computer, which starts that kernel'
        if not packaged: return 'it is not installed','Install the package el-modem-serial-dkms, see docs/SERIAL.md'
        if not os.path.exists(f'/lib/modules/{release}/build'):
            return 'it is not built for this kernel','Run: sudo '+(
                f'dnf install kernel-devel-{release}' if os.path.exists('/usr/bin/dnf') else f'apt install linux-headers-{release}')
        return 'it is not built for this kernel','Run: sudo dkms autoinstall, then sudo modprobe serialsim'
    key=_signing_key()
    if _secure_boot() and key is None:
        return 'Secure Boot does not know its key','Sign it with a key this computer knows, see docs/SERIAL.md'
    if _secure_boot() and not _key_approved(key):
        return 'its Secure Boot key is not approved',(f'Run: sudo mokutil --import {key}, restart, and choose Enroll MOK on the '
                                                      'blue screen, see docs/SERIAL.md')
    return 'it is not loaded','Run: sudo modprobe serialsim'


def new_backend():
    """What a new modem gets: the default, but TCP on a Linux without the driver, which most do not have."""
    backend=default_backend()
    return 'tcp' if backend=='driver' and not driver_available() else backend


# Pinned serialsim UAPI plus EL-MODEM prerequisite-driver open-count extension.
ALLOC=0x5391
SET_NULL=0x54e4
SET_REMOTE=0x54e5
GET_REMOTE=0x800454e9
GET_OPEN=0x800454ec
GET_REMOTE_TERMIOS=0x802c54e7
TELL_SIGNALS=0x54f1            # DTR drops come among the data, as BREAK does
DISCARD_REMOTE=0x54ee          # what the terminal has written and its port has not sent; NOW comes behind the rest
TAKE_BACK=0x54ef
BREAK_LINE=0x54f0              # BREAK on or off, without TIOCSBRK's wait for a terminal that holds our output back

# Among the data in DriverSerial._came. The driver marks each with ff 00 and its number; a data ff comes twice.
BREAK,DTR,DTR_END,NOW='BREAK','DTR','DTR_END','NOW'      # DTR_END: all that was written before that DTR drop has come
MARKS={0:BREAK,1:DTR,2:DTR_END,3:NOW}


class DriverSerial(OutputBreaks):
    supports_modem_control = True
    terminal_kind = "COM"
    signals_in_line = True              # service() gives DTR and BREAK their place among the data
    def __init__(self, link):
        if not sys.platform.startswith("linux"):raise ValueError("serialsim driver backend requires Linux; choose PTY/TCP")
        self.allocator=os.open('/dev/ttyPipe',os.O_RDWR|os.O_CLOEXEC)
        try:
            self.number=fcntl.ioctl(self.allocator,ALLOC,0)
            self.client=f'/dev/ttyPipeA{self.number}'
            endpoint=f'/dev/ttyPipeB{self.number}'
            deadline=time.monotonic()+3
            while not os.access(endpoint,os.R_OK|os.W_OK) or not os.access(self.client,os.R_OK|os.W_OK):
                if time.monotonic()>deadline: raise OSError('udev did not grant access to serialsim device pair')
                time.sleep(.01)
            self.fd=os.open(endpoint,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK|os.O_CLOEXEC)
            tty.setraw(self.fd)
            attrs=termios.tcgetattr(self.fd); attrs[4]=attrs[5]=termios.B115200
            attrs[2]|=termios.CLOCAL
            attrs[0]&=~(termios.IGNBRK|termios.BRKINT|termios.PARMRK|termios.INPCK)      # the driver itself puts in the MARKS
            termios.tcsetattr(self.fd,termios.TCSANOW,attrs)
            fcntl.ioctl(self.fd,SET_NULL,0)
            self.name=self.client; self.link=link
            self.pending=bytearray()
            self._shadow=bytearray()            # what the terminal has not taken yet, to put a BREAK ahead of it
            self._parmrk=0; self._breaks=0
            self._break_until=None              # one is on the terminal's line
            self._came=deque()                  # data and MARKS in the order they came
            self._ready=None                    # the next of them for service(), if already looked at
            self._sent_as_data=False; self._dtr_ends_it=True         # see hold_input()
            self._drops=self._ends=0            # DTR and DTR_END, ever
            self._old_until=None                # up to this DTR_END it is the rest of a file, not commands
            self._stale=self._passed=False      # the same, up to where the program pauses; it has not yet
            self._asked=self._answered=0        # DISCARD_REMOTE and NOW, ever
            try: fcntl.ioctl(self.fd,TELL_SIGNALS,1)
            except OSError: raise OSError('the Linux serial driver loaded is too old: install el-modem-serial-dkms, '
                                          'or build it again, see docs/SERIAL.md; if you just did, restart the computer') from None
            if link: os.symlink(self.client,link); self.name=link
            self.update_lines(False,False,True,False)
        except BaseException:
            if hasattr(self,'fd'): os.close(self.fd)
            os.close(self.allocator); raise
    def get_open_count(self):
        count=array.array('I',[0]); fcntl.ioctl(self.fd,GET_OPEN,count,True); return count[0]
    def client_present(self): return self.get_open_count()>0
    def remote(self):
        bits=array.array('I',[0]); fcntl.ioctl(self.fd,GET_REMOTE,bits,True); return bits[0]
    def signals(self):
        bits=self.remote()
        return dict(TR=bool(bits & termios.TIOCM_DTR),RTS=bool(bits & termios.TIOCM_RTS),CTS=bool(bits & termios.TIOCM_CTS))
    def update_lines(self,carrier,ring,ready,hardware,backlog=0,*,rts_flow=None,cts_flow=None,dsr=None):
        # Receiver backpressure controls peer CTS; RTS controls output flushing.
        gate_rts = bool(hardware if rts_flow is None else (hardware or rts_flow))
        gate_cts = bool(hardware if cts_flow is None else (hardware or cts_flow))
        cts=ready and (not gate_cts or backlog < 40960)
        mask=termios.TIOCM_CAR|termios.TIOCM_DSR|termios.TIOCM_CTS|termios.TIOCM_RNG
        value=(termios.TIOCM_CAR if carrier else 0)|(termios.TIOCM_DSR if (ready if dsr is None else dsr) else 0)|(termios.TIOCM_RNG if ring else 0)|(termios.TIOCM_CTS if cts else 0)
        fcntl.ioctl(self.fd,SET_REMOTE,(mask<<16)|value)
        self.hardware=gate_rts
    def output_pending(self):
        """Bytes not yet consumed by the DTE, or None if the tty cannot report them."""
        ioctl = getattr(termios, 'TIOCOUTQ', None)
        if ioctl is None:
            return None
        queued = array.array('i', [0])
        try:
            fcntl.ioctl(self.fd, ioctl, queued, True)
        except OSError:
            return None
        total = len(self.pending) + max(0, int(queued[0]))
        del self._shadow[:max(0, len(self._shadow) - total)]
        return total
    def take_break_events(self):
        count,self._breaks=self._breaks,0
        return count
    def _output(self): return self.pending
    def _on_break(self): return self._break_until is not None
    def _output_sent(self):
        queued=array.array('i',[0]); fcntl.ioctl(self.fd,termios.TIOCOUTQ,queued,True); return not queued[0]
    def _start_break(self,duration_ms):
        fcntl.ioctl(self.fd,BREAK_LINE,1); self._break_until=time.monotonic()+duration_ms/1000
    def _end_break(self):
        if self._break_until is not None and time.monotonic()>=self._break_until:
            self._break_until=None; fcntl.ioctl(self.fd,BREAK_LINE,0)
    def discard_output(self):
        try: fcntl.ioctl(self.fd,TAKE_BACK)
        except OSError: return False
        self.pending.clear(); self._shadow.clear()
        self._output_taken()
        return True
    def _take_back(self):
        """All output that is not on the line yet waits here again, behind the BREAKs."""
        self.output_pending()
        try: count=fcntl.ioctl(self.fd,TAKE_BACK)                   # exactly the last bytes written, none of them sent
        except OSError: return False
        count+=len(self.pending)
        kept=bytes(self._shadow[len(self._shadow)-count:])
        self.pending[:]=kept; self._shadow[:]=kept
        self._output_taken()
        return True
    def get_dte_baud(self):
        """The speed the terminal program has set, or None."""
        attrs=bytearray(44)                                         # struct termios2 of the other side
        try: fcntl.ioctl(self.fd,GET_REMOTE_TERMIOS,attrs,True)
        except OSError: return None
        return struct.unpack_from('=I',attrs,40)[0] or None
    def open_terminal(self):
        if self.client_present(): raise ValueError('serial port is owned by an external application')
        fd=os.open(self.client,os.O_RDWR|os.O_NONBLOCK|os.O_NOCTTY|os.O_CLOEXEC)
        tty.setraw(fd)
        attrs=termios.tcgetattr(fd); attrs[4]=attrs[5]=termios.B115200
        attrs[2]|=termios.CLOCAL|termios.CRTSCTS; termios.tcsetattr(fd,termios.TCSANOW,attrs)
        return fd
    def changes_wake(self):
        """DTR and BREAK come among the data. Nothing of it waits here, and there is no BREAK to end or to pass on."""
        return not (self._came or self._ready or self._stale or self.pending or self._on_break() or self._held_by_break())
    def fds(self): return [self.fd]
    def write_fds(self):
        if self._came or self._ready: return [self.fd]                             # more has come: the next pass follows at once
        if self._held_by_break(): return []
        return [self.fd] if self.pending and (not self.hardware or self.remote() & termios.TIOCM_RTS) else []
    def _read(self):
        """Take what is there, split at each mark. True if there was any."""
        try: raw=os.read(self.fd,4096)
        except BlockingIOError: return False
        if self._parmrk==0 and b'\xff' not in raw:
            if raw: self._came.append(raw)
            return bool(raw)
        out=bytearray()
        for value in raw:
            if self._parmrk==0:
                if value==0xff: self._parmrk=1
                else: out.append(value)
            elif self._parmrk==1:
                self._parmrk=2 if value==0 else 0
                if value: out.append(value)
            else:
                self._parmrk=0
                if value not in MARKS: continue                     # from a later driver
                if out: self._came.append(bytes(out)); out.clear()
                self._came.append(MARKS[value])
        if out: self._came.append(bytes(out))
        return bool(raw)
    def _next(self):
        """The next data, BREAK or DTR that has come, or None. The rest of a file whose call is over is dropped here."""
        while self._came:
            item=self._came.popleft()
            if item is DTR:
                self._drops+=1
                if not self._dtr_ends_it:                            # &D0: it says nothing about the data behind it
                    if self._stale: self._ask()
                elif self._stale or self._sent_as_data:              # what was written before it is of the file, no more
                    self._old_until=self._drops
                    self._stale=self._sent_as_data=False             # hold_input() says if the data goes on
                return item
            if item is DTR_END:
                self._ends+=1
                if self._ends==self._old_until: self._old_until=None
            elif item is NOW:
                self._answered+=1
                if self._stale and self._answered==self._asked:
                    if self._passed: self._ask()
                    else: self._stale=False
            elif self._stale or self._old_until is not None and item is not BREAK:
                self._passed=True                                    # a BREAK here is behind the DTR drop: it counts
            else: return item
        return None
    def _ask(self):
        """Discard what the program has written and its port has not sent, and have the driver say when the rest has come.
        If there was any, a program in the middle of a long write goes on as soon as there is room: then ask again."""
        try: self._passed=fcntl.ioctl(self.fd,DISCARD_REMOTE,self._drops&0xffffffff)>0
        except BlockingIOError: return                              # it has dropped DTR, which is on its way to us
        self._asked+=1
    def hold_input(self,hold,data_mode=True,*,dtr_ends_it=True,break_ends_it=False,call_up=False):
        """Told on every pass whether input is data. Making the terminal wait is CTS's work, see update_lines()."""
        self._dtr_ends_it=dtr_ends_it
        if data_mode: self._sent_as_data=True; self._stale=False; self._old_until=None
        else: self.data_mode_over(call_up)
    def data_mode_over(self,call_up=False):
        """The call has ended and the terminal does not know yet: what it has sent until now is no command. What it sent
        after it dropped DTR itself is one, and so is what it sent after +++ or a BREAK. A program that goes on and on
        is dealt with in later passes, until it pauses."""
        if self._sent_as_data and not call_up:
            self._sent_as_data=False; self._stale=True
            if self._ready is not DTR: self._ready=None
            self._ask()
            end=time.monotonic()+.1
            while self._stale and self._ready is None:
                self._ready=self._next()
                left=end-time.monotonic()
                if not self._stale or left<=0: break
                if select.select([self.fd],[],[],left)[0]: self._read()
        self._sent_as_data=False
    def service(self,readable,writable=()):
        self._end_break(); self._pass_breaks()
        if self.fd in writable: self._flush()
        if self.fd in readable: self._read()
        item,self._ready=self._ready or self._next(),None
        if item is DTR: return b'',True
        if item is BREAK: self._breaks+=1; item=None
        return item or b'',False
    def _flush(self):
        if self._held_by_break(): return
        if self.hardware and not self.remote() & termios.TIOCM_RTS: return
        try:
            n=os.write(self.fd,self._before_break()); del self.pending[:n]
            self._output_taken(n)
        except BlockingIOError: pass
    def write(self,data):
        if len(self.pending)+len(data)>65536: raise BufferError('serial receive queue exhausted')
        self.pending.extend(data); self._shadow.extend(data); self._flush()
        self.output_pending()
    def close(self):
        try: self.update_lines(False,False,False,False)
        finally:
            os.close(self.fd); os.close(self.allocator)
            if self.link and os.path.islink(self.link): os.unlink(self.link)

class LegacySerial:
    supports_modem_control = False
    # What a PTY and a plain TCP port do not have. The main loop asks for these on every pass, and a name that is
    # nowhere takes long to look for.
    update_lines=hold_input=data_mode_over=take_break_events=client_told=None

    def __init__(self,kind,link=None,address=None):
        self.kind=kind
        if kind=='pty': self.backend=PtySerial(link)
        else:
            host,port=address.rsplit(':',1); self.backend=TcpSerial(host,int(port),exclusive=True)
        self.name=self.backend.name
    def __getattr__(self,name): return getattr(self.backend,name)
    def client_present(self):
        if self.kind=='tcp': return bool(self.backend._conn)
        poll=select.poll();poll.register(self.backend.master,select.POLLHUP)
        return not any(flags & select.POLLHUP for _,flags in poll.poll(0))
    def signals(self): return dict(TR=self.client_present(),RTS=None,CTS=None)
    def open_terminal(self):
        if self.client_present(): raise ValueError('serial port is owned by an external application')
        if self.kind=='pty':
            fd=os.open(self.backend.name,os.O_RDWR|os.O_NONBLOCK|os.O_NOCTTY)
            try:
                tty.setraw(fd)
                fcntl.ioctl(fd,termios.TIOCEXCL)
                return fd
            except BaseException:
                os.close(fd)
                raise
        host,port=self.backend.name[6:].rsplit(':',1)
        conn=socket.create_connection(('127.0.0.1' if host=='0.0.0.0' else host,int(port))); conn.setblocking(False); return conn
    def release_terminal(self,fd):
        if self.kind=='pty': fcntl.ioctl(fd,termios.TIOCNXCL)
