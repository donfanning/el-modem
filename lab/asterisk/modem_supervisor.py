"""One process per modem, with private configuration and bounded IPC."""
import collections
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
import modem_serial
from modem_serial import default_backend
from modem_control import Channel
from modem_storage import atomic_json

def _process_alive(pid):
    """True when a process with this id exists (POSIX only; Windows never leaves a serial link)."""
    if sys.platform=='win32':return True   # os.kill(pid,0) would send CTRL_C_EVENT there
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    except PermissionError:return True
    except OSError:return False
    try:   # Linux: a reused pid that is not an El-Modem worker does not count
        with open(f'/proc/{pid}/cmdline','rb') as f:return b'--worker' in f.read()
    except OSError:return True
def clear_stale_serial_link(directory):
    """Remove a serial link left by a worker that died without cleaning up (for example when the
    dashboard's terminal was killed). Without this, start() refused with "serial path already
    exists" until the link was deleted by hand. The link is stale when its PTY is gone, or when
    the worker recorded in worker.pid no longer runs; a /dev/pts number can be reused by another
    terminal, so a live target alone does not prove the old worker is still there. A link whose
    worker still runs, or anything that is not a symlink, is left alone and still refused."""
    link=Path(directory)/'serial'
    if not link.is_symlink():
        if link.exists():raise ValueError('serial path already exists and is not a link; refusing to replace it')
        return
    pid=None
    try:pid=int((Path(directory)/'worker.pid').read_text().strip())
    except (OSError,ValueError):pass
    target_gone=not os.path.exists(link)
    if pid is not None and _process_alive(pid) and not target_gone:
        raise ValueError(f'serial link is held by a running worker (pid {pid}); stop it first')
    if pid is None and not target_gone:
        raise ValueError(f'serial path {link} already exists; if no El-Modem is running, delete it and start again')
    link.unlink()
    try:(Path(directory)/'worker.pid').unlink()
    except OSError:pass
# Port types a terminal program reaches over TCP: serial_host and serial_port say where.
NETWORK_PORTS=('tcp','rfc2217')

@dataclass
class ModemSpec:
    id: str
    name: str
    sip_host: str = '127.0.0.1'
    sip_port: int = 5062
    media_host: str = '127.0.0.1'
    media_port: int = 16000
    serial: str = field(default_factory=default_backend)
    serial_port: int = 9100
    serial_host: str = '127.0.0.1'
    serial_device: str = ''
    serial_baud: int = 115200
    enabled: bool = True

    def validate(self):
        import re
        if not re.fullmatch(r'modem-[1-9][0-9]*',self.id): raise ValueError('invalid modem ID')
        if not self.name or len(self.name)>80 or any(ord(c)<32 for c in self.name): raise ValueError('invalid modem name')
        if self.serial not in ('driver','pty','com','pipe','device')+NETWORK_PORTS: raise ValueError('unknown serial backend')
        if self.serial=='device':
            if os.name!='posix': raise ValueError('native serial-device backend requires Linux or macOS')
            from modem_serial_device import normalize_device, SUPPORTED_BAUDS
            try:self.serial_device=normalize_device(self.serial_device)
            except ValueError:raise
            custom_bell_rate = (sys.platform.startswith('linux')
                                and isinstance(self.serial_baud, int)
                                and 1170 <= self.serial_baud <= 1212)
            if (isinstance(self.serial_baud,bool)
                    or (self.serial_baud not in SUPPORTED_BAUDS and not custom_bell_rate)):
                raise ValueError('unsupported native serial-device baud rate')
        if self.serial=='com':
            from modem_serial_com import normalize_com_device, BAUD_MINIMUM, BAUD_MAXIMUM
            try: normalize_com_device(self.serial_device)
            except ValueError: raise ValueError(f'invalid COM port {self.serial_device!r} (expected COMn, e.g. COM3)')
            if isinstance(self.serial_baud,bool) or not isinstance(self.serial_baud,int) or not BAUD_MINIMUM<=self.serial_baud<=BAUD_MAXIMUM:
                raise ValueError('invalid serial baud (expected %d..%d)' % (BAUD_MINIMUM, BAUD_MAXIMUM))
        if self.serial=='pipe':
            from modem_serial_pipe import normalize_pipe_name, BAUD_MINIMUM, BAUD_MAXIMUM
            try: normalize_pipe_name(self.serial_device)
            except ValueError: raise ValueError('invalid pipe name (expected \\\\.\\pipe\\ElModemSerial)')
            if isinstance(self.serial_baud,bool) or not isinstance(self.serial_baud,int) or not BAUD_MINIMUM<=self.serial_baud<=BAUD_MAXIMUM:
                raise ValueError('invalid serial baud (expected %d..%d)' % (BAUD_MINIMUM, BAUD_MAXIMUM))
        for value in (self.sip_port,self.media_port,self.serial_port):
            if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=65535: raise ValueError('invalid port')
        for host in (self.sip_host,self.media_host,self.serial_host): socket.inet_aton(host)
        if self.serial=='rfc2217':
            from serial_port import TcpSerial
            if isinstance(self.serial_baud,bool) or self.serial_baud not in TcpSerial._DTE_BAUD_RATES:
                raise ValueError('unsupported port speed')
        return self

class Supervisor:
    """The modems, from el-modem.toml (or, with legacy=True or before migration, the old config.json)."""
    def __init__(self, path, legacy=False):
        self.path=Path(path)
        self.toml=self.path if self.path.suffix=='.toml' else self.path.with_name('el-modem.toml')
        # The old config.json is read only when asked for (migration) or while it is still the only file there.
        self.mode=('json' if legacy or (self.path.suffix=='.json' and self.path.exists() and not self.toml.exists())
                   else 'toml')
        self.root=self.path.parent/'instances'
        self.removed=set(); self._spec_base={}
        # Live reload (S2c): the file's revision, when it changed, what each worker was last told, and modems whose
        # own settings (ports, name) changed while running.
        self.revision='';self.revision_since=0.;self._watch_key=None;self._watch_next=0.
        self._told={};self.restart_needed=set();self._shown_names={}
        self.specs=[]; self.workers={}; self.states={}; self.responses={}; self.events=[]; self.sequence=0; self.started=set()
        # What the dashboard shows besides live state: an event feed across every modem (wall time, modem id, text),
        # and each modem's finished calls, newest last, also kept in instances/<id>/calls.jsonl across restarts.
        self.log=collections.deque(maxlen=self.LOG_LIMIT); self.history={}; self._recorded={}
        self.display=dict(self.DISPLAY_DEFAULTS)
        self.lock=None
        if self.mode=='toml':
            if self.toml.exists():self._load_toml()
        elif self.path.exists():
            data=json.loads(self.path.read_text())
            if data.get('schema')!=1: raise ValueError('unsupported configuration schema')
            self.specs=[ModemSpec(**s).validate() for s in data['modems']]
            self.display.update({k:v for k,v in (data.get('display') or {}).items() if k in self.DISPLAY_CHOICES
                                 and v in self.DISPLAY_CHOICES[k]})
        self.validate()
    def _toml_specs(self):
        """(ModemSpec list, removed ids, display) from el-modem.toml."""
        import config_file
        config=config_file.load(self.toml)
        specs,removed=[],set()
        for modem in config.modems:
            if modem.removed:removed.add(modem.id);continue
            specs.append(self._spec_of(modem))
        return specs,removed,config.display
    def _spec_of(self, modem):
        """One modem block as a ModemSpec; what it does not name is at ModemSpec's default."""
        import config_file
        values=config_file.modem_spec_values(modem)
        values.setdefault('name',f"Modem {modem.id.split('-')[1]}")
        try:return ModemSpec(**values).validate()
        except (TypeError,ValueError) as exc:
            raise ValueError(f'{modem.id} in {self.toml.name}: {exc}; fix it with el-modem setup') from None
    def _load_toml(self):
        import config_file
        self.revision=config_file.revision(self.toml.read_bytes())
        specs,self.removed,display=self._toml_specs()
        self.specs=specs
        self.display.update({k:v for k,v in display.items() if k in self.DISPLAY_CHOICES and v in self.DISPLAY_CHOICES[k]})
        self._spec_base={s.id:self._spec_fields(s) for s in specs}
    @staticmethod
    def _spec_fields(spec):
        import config_file
        values={name:getattr(spec,attribute) for name,attribute in config_file.SPEC_KEYS.items()}
        values['enabled']=spec.enabled
        return values
    def _save_toml(self):
        """Write what this supervisor changed (three-way, per modem): a worker's AT&W of a boot setting since this
        supervisor read the file is kept, not overwritten with a stale copy."""
        import config_file, tomlkit
        from config_nvram import TomlNvram
        written={}
        def change(doc):
            display=doc.get('display')
            if display is None:doc['display']=display=tomlkit.table()
            for name,value in self.display.items():
                if display.get(name)!=value:display[name]=value
            if 'modem' not in doc:doc['modem']=tomlkit.aot()
            blocks={b.get('id'):b for b in doc['modem']}
            in_file={m.id:m for m in config_file.parse(tomlkit.dumps(doc))[0].modems}
            for spec in self.specs:
                block=blocks.get(spec.id)
                if block is None:
                    block=tomlkit.table();block['id']=spec.id;doc['modem'].append(block)
                    blocks[spec.id]=block=doc['modem'][-1]
                theirs=self._spec_fields(self._spec_of(in_file[spec.id])) if spec.id in in_file else {}
                result,conflicts=TomlNvram.merge(self._spec_base.get(spec.id,{}),self._spec_fields(spec),theirs)
                if conflicts:raise ValueError(f'{spec.id}: {", ".join(conflicts)} changed elsewhere; reload first')
                for name in config_file.SPEC_KEYS:
                    if name in result and (name not in theirs or theirs[name]!=result[name]):
                        config_file.set_nested(block,name,result[name])
                if result.get('enabled',True):block.pop('enabled',None)
                else:block['enabled']=False
                block.pop('removed',None)
                written[spec.id]=self._spec_fields(spec)      # what we have, so the next save keeps theirs as well
            for ident,block in blocks.items():
                if ident not in {s.id for s in self.specs}:
                    block['removed']=True        # kept for recovery; the id is never reused
        config_file.update(self.toml,change)
        self._spec_base.update(written)
    LOG_LIMIT=500
    HISTORY_LIMIT=200
    # lamps: 'classic' is the owner's order, evenly spaced (HS AA CD OH RD SD TR MR DC CS EC ARQ); 'grouped'
    # orders them by function with gaps (DTE MR TR CS, DATA RD SD, LINE AA OH CD, LINK HS EC ARQ DC).
    DISPLAY_DEFAULTS={'lamps':'classic'}
    DISPLAY_CHOICES={'lamps':('classic','grouped')}
    # Event kinds: 'info' is housekeeping (the full log only), 'outcome' is a call event worth a line on the
    # dashboard, 'fail' is a failure on our side or a call that was answered but never connected.
    # Topic 'call' marks the events of a call (dial, ring, connect, end) so the handshake view can follow one call.
    def note(self, ident, text, kind='info', topic=''):
        self.log.append((time.time(), ident, text, kind, topic))
    def calls(self, ident):
        """Finished calls for one modem, oldest first: read once from calls.jsonl, then kept up to date by poll()."""
        if ident not in self.history:
            calls=collections.deque(maxlen=self.HISTORY_LIMIT)
            try:
                with open(self.root/ident/'calls.jsonl',encoding='utf-8') as f:
                    for line in f:
                        try:record=json.loads(line)
                        except ValueError:continue          # a torn or damaged line
                        if isinstance(record,dict):calls.append(record)
            except OSError:
                pass
            self.history[ident]=calls
            self._recorded.setdefault(ident,{call_key(c) for c in calls})
        return self.history[ident]
    def _record_call(self, ident, call):
        """Keep a finished call in memory and append it to calls.jsonl once. If the append fails, the call stays in
        memory for this session and the failure is in the event log; it is not retried, so a repeated status can
        never write it twice."""
        key=call_key(call)
        if key in self._recorded.setdefault(ident,set()):return
        self._recorded[ident].add(key)
        self.calls(ident).append(call)
        try:
            directory=self.root/ident; directory.mkdir(parents=True,exist_ok=True,mode=0o700)
            path=directory/'calls.jsonl'
            with open(path,'a+b') as f:
                # A torn last line (a crash mid-write) must not swallow this record: start it on a line of its own.
                f.seek(0,os.SEEK_END)
                if f.tell():
                    f.seek(-1,os.SEEK_END)
                    if f.read(1)!=b'\n':f.write(b'\n')
                f.write((json.dumps(call)+'\n').encode('utf-8'))
        except OSError as exc:
            self.note(ident,f'call log not written: {exc}')
        if call.get('connected'):
            self.note(ident,f"{call.get('result') or 'NO CARRIER'} after {_hms(call.get('duration'))}",'outcome','call')
        else:
            self.note(ident,f"{call.get('result') or 'call failed'}"+(f"  {call['number']}" if call.get('number') else ''),
                      'fail' if call_failed(call) else 'outcome','call')
    def _observe(self, ident, old, new):
        """Turn one status update into event-feed lines and call records."""
        state,before=new.get('state'),old.get('state')
        call=new.get('call') or {}
        if state!=before:
            if state=='dialing':self.note(ident,f"dialing {call.get('number') or ''}".rstrip(),'outcome','call')
            elif state=='ringing':
                caller=new.get('caller') or {}
                who='withheld' if caller.get('restricted') else (caller.get('number') or 'unknown')
                self.note(ident,f'RING  caller {who}'+(f"  {caller['name']}" if caller.get('name') else ''),'outcome','call')
            elif state=='busy':self.note(ident,'busied out: callers get busy','outcome')
            elif state=='idle' and before=='busy':self.note(ident,'back in service','outcome')
            elif state=='idle' and before in (None,'starting'):
                self.note(ident,f"ready on {new.get('port') or new.get('serial') or 'its port'}")
        # The engine reports carrier up to one status before the call record exists. The CONNECT line waits for the
        # record, so it always carries the result exactly as the terminal received it.
        known=lambda record:bool(record.get('result_text') or record.get('speed'))
        if state=='connected' and known(call) and not (before=='connected' and known(old.get('call') or {})):
            self.note(ident,call.get('result_text') or f"CONNECT {call['speed']}{call.get('suffix','')}",'outcome','call')
        registration,was=new.get('registration'),old.get('registration')
        if registration=='registered' and was!='registered':self.note(ident,'registered with the PBX')
        elif was=='registered' and registration!='registered':self.note(ident,f'registration {registration}','fail')
        for entry in new.get('engine_events') or ():
            # The engine's own lines (training, rates, retrains): detail for the handshake view and the full log.
            try:text=str(entry[1])
            except (TypeError,IndexError):continue
            self.note(ident,text,'detail','call')
        last=new.get('last_call')
        if last and last.get('wall') is not None:
            self.calls(ident)
            self._record_call(ident,last)
    BOOT = {'instance.name':'name','serial.backend':'serial','serial.tcp_port':'serial_port','serial.tcp_host':'serial_host',
            'serial.device':'serial_device','serial.baud':'serial_baud',
            'sip.bind_host':'sip_host','sip.bind_port':'sip_port','sip.media_host':'media_host','sip.media_port':'media_port'}
    def effective(self, spec):
        from dataclasses import replace
        if self.mode=='toml':
            # The file is the one copy: a worker's AT&W may have changed a boot setting since this was read.
            if not self.toml.exists():return spec.validate()
            for current in self._toml_specs()[0]:
                if current.id==spec.id:return current
            return spec.validate()
        profile=self.root/spec.id/'profiles.json'
        changes={}
        if profile.exists():
            saved=json.loads(profile.read_text()).get('profiles',{}).get('0',{}).get('extended_settings',{})
            for name,key in self.BOOT.items():
                if name in saved: changes[key]=int(saved[name]) if key.endswith(('port','baud')) else saved[name]
        return replace(spec,**changes).validate()
    def shown_name(self, spec):
        """effective(spec).name for the dashboard, which asks ten times a second: what it comes from is read again
        only when the file is another one. Reading el-modem.toml each time was a third of what the dashboard cost.
        A file that cannot be read is tried again each time."""
        source=self.toml if self.mode=='toml' else self.root/spec.id/'profiles.json'
        try:
            st=source.stat();seen=(st.st_ino,st.st_mtime_ns,st.st_ctime_ns,st.st_size,spec.name)
        except OSError:seen=(None,spec.name)
        known=self._shown_names.get(spec.id)
        if known is None or known[0]!=seen:
            try:name=self.effective(spec).name
            except (ValueError,OSError,TypeError):return spec.name
            known=self._shown_names[spec.id]=(seen,name)
        return known[1]
    def configure(self, spec, changes):
        from dataclasses import replace
        if self.mode=='toml':
            # An edit made now applies to the file as it is now (a worker's AT&W may have moved a boot setting).
            if self.toml.exists():self._load_toml()
            position=next(i for i,s in enumerate(self.specs) if s.id==spec.id)
            current=self.specs[position]
            self.specs[position]=replace(current,**changes).validate()
            try:self.save()
            except BaseException:self.specs[position]=current;raise
            return
        candidate=replace(spec,**changes).validate()
        position=self.specs.index(spec)
        profile=self.root/spec.id/'profiles.json'
        previous=json.loads(profile.read_text()) if profile.exists() else None
        if previous is not None:
            import copy
            updated=copy.deepcopy(previous)
            settings=updated.setdefault('profiles',{}).setdefault('0',{}).setdefault('extended_settings',{})
            for name,key in self.BOOT.items():
                if key in changes:settings[name]=str(changes[key])
            atomic_json(profile,updated)
        self.specs[position]=candidate
        try:self.save()
        except BaseException:
            self.specs[position]=spec
            if previous is not None:atomic_json(profile,previous)
            raise
    def validate(self):
        ids=set(); ports=set()
        for spec in self.specs:
            spec.validate()
            if self.mode=='json':           # with el-modem.toml the in-memory spec is what is about to be written
                try: spec=self.effective(spec)
                except (ValueError,TypeError,OSError): pass
            if spec.id in ids: raise ValueError('duplicate modem ID')
            ids.add(spec.id)
            for host,port in ((spec.sip_host,spec.sip_port),(spec.media_host,spec.media_port)):
                if (host,port) in ports: raise ValueError('colliding SIP/RTP ports')
                ports.add((host,port))
            if spec.serial in NETWORK_PORTS:
                key=('tcp',spec.serial_port)
                if key in ports: raise ValueError('colliding serial ports')
                ports.add(key)
            if spec.serial=='com':
                key=('com',spec.serial_device.strip().upper())
                if key in ports: raise ValueError(f'colliding serial devices: {spec.id} and another modem both use {key[1]}')
                ports.add(key)
            if spec.serial=='device':
                key=('device',os.path.realpath(spec.serial_device))
                if key in ports:raise ValueError(f'colliding serial devices: {spec.id} and another modem both use {key[1]}')
                ports.add(key)
            if spec.serial=='pipe':
                from modem_serial_pipe import normalize_pipe_name
                key=('pipe',normalize_pipe_name(spec.serial_device).casefold())
                if key in ports:
                    raise ValueError('colliding serial pipes; each modem needs a distinct driver pipe endpoint')
                ports.add(key)
    def acquire(self):
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lock=open(str(self.path)+'.lock','a+b')
        try:
            if sys.platform=='win32':
                import msvcrt
                self.lock.seek(0);self.lock.write(b'0');self.lock.flush();self.lock.seek(0)
                msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.lock.close();self.lock=None; raise ValueError('configuration is already owned by another supervisor')
    def add_like(self, source_ident, device=None):
        """Add a modem set up like an existing one: ports chosen as add() chooses them, the source's saved profiles and
        stored numbers copied, the SIP and IAX2 users moved to the next extension no other modem uses, and the
        passwords left empty (each extension has its own). Returns the new spec and what the user still has to do."""
        source=next((s for s in self.specs if s.id==source_ident),None)
        if source is None:raise ValueError('no such modem')
        # device: the port a setup transaction chose for it (modem_ports); otherwise as add() chooses.
        spec=self.add(serial=source.serial,baud=source.serial_baud,
                      device=device if device is not None else '' if source.serial=='pipe' else source.serial_device)
        notes=[]
        if self.mode=='toml':
            return spec,self._add_like_toml(source.id,spec.id)
        try:
            data=json.loads((self.root/source.id/'profiles.json').read_text())
        except (OSError,ValueError):
            return spec,['no saved profile to copy: set the account in Settings']
        users=set()
        for other in self.specs:
            if other.id==spec.id:continue
            try:theirs=json.loads((self.root/other.id/'profiles.json').read_text())
            except (OSError,ValueError):continue
            for profile in (theirs.get('profiles') or {}).values():
                for register in ('102','112',102,112):
                    value=str((profile.get('net') or {}).get(register,'') or '')
                    if value:users.add(value)
        def next_extension(value):
            value=str(value or '')
            if not value.isdigit():return value
            n=int(value)+1
            while str(n) in users:n+=1
            users.add(str(n));return str(n)
        for profile in (data.get('profiles') or {}).values():
            net=profile.get('net') or {}
            for user,secret in (('102','103'),('112','113')):
                key_user=user if user in net else int(user) if int(user) in net else None
                if key_user is not None and net.get(key_user):
                    new=next_extension(net[key_user])
                    if new!=net[key_user]:notes.append(f'extension {new}')
                    net[key_user]=new
                for key in (secret,int(secret)):
                    if net.get(key):net[key]='';notes.append('set the password in Settings')
        directory=self.root/spec.id;directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        atomic_json(directory/'profiles.json',data)
        return spec,sorted(set(notes))
    def save(self):
        self.validate()
        if self.mode=='toml':
            self._save_toml();return
        atomic_json(self.path,dict(schema=1,modems=[asdict(s) for s in self.specs],display=dict(self.display)))
    def set_display(self, name, value):
        """A dashboard preference (not a modem setting), kept in the same file as the modems."""
        if value not in self.DISPLAY_CHOICES.get(name,()):raise ValueError(f'{name} must be one of {self.DISPLAY_CHOICES.get(name)}')
        self.display[name]=value;self.save()
    def _bindable(self, port, stream, host=None):
        """True when the OS will actually let us bind this TCP/UDP port.

        Windows reserves whole ranges (Hyper-V/WSL NAT, virtual adapters,
        exclusive-address holders) and refuses those binds with WSAEACCES
        (10013) rather than address-in-use. That error is invisible to a
        collision check, so the choice has to be probed. ``host`` is where a
        serial listener will bind; free on another address is no use to it.
        """
        for addr in ((host,) if host else ('127.0.0.1','0.0.0.0')):
            probe=socket.socket(socket.AF_INET,socket.SOCK_STREAM if stream else socket.SOCK_DGRAM)
            try:
                # Probe the way the TCP serial listener binds (serial_port.py).
                # On POSIX that is SO_REUSEADDR, so a port left in TIME_WAIT by
                # a modem that just quit still counts as free; without it the
                # configured port moved (and was saved) on every quick restart.
                # On Windows SO_REUSEADDR would also share a port another
                # program is listening on, and TIME_WAIT does not block binds.
                if stream and os.name!='nt':
                    probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                probe.bind((addr,port)); return True
            except OSError:
                continue
            finally:
                probe.close()
        return False
    def _configured_ports(self, stream, skip_ident=None):
        """Return configured local ports that must not be reused.

        TCP serial listeners use a separate namespace from UDP SIP/RTP sockets;
        for UDP, reserve all configured SIP and media ports, including this
        modem's SIP port when selecting a replacement media port.
        """
        reserved=set()
        for row in self.specs:
            try: spec=self.effective(row)
            except (ValueError,TypeError,OSError): spec=row
            if stream:
                if row.id!=skip_ident and spec.serial in NETWORK_PORTS: reserved.add(spec.serial_port)
            elif row.id==skip_ident:
                reserved.add(spec.sip_port)
            else:
                reserved.update((spec.sip_port,spec.media_port))
        return reserved
    def _pick_port(self, base, step, number, stream, kind, exclude=(), host=None):
        """Walk the documented ladder from its default until the OS allows a bind.

        Keeps the published defaults wherever they are free, and only moves on
        when a port is refused. The documented ladder is tried in full before
        falling back to an ephemeral port, so a crowded low range cannot walk
        this into another modem's ports, and a host that reserves the whole
        range still gets a usable port instead of a hard failure.
        """
        ceiling=base+step*64
        excluded=set(exclude)
        for port in range(base+number*step,ceiling,step):
            if port not in excluded and self._bindable(port,stream,host): return port
        # Whole ladder refused. Let the OS hand out a free high port rather
        # than refusing to start; the chosen port is recorded in the config.
        for _ in range(128):
            probe=socket.socket(socket.AF_INET,socket.SOCK_STREAM if stream else socket.SOCK_DGRAM)
            try:
                probe.bind((host or '',0)); port=probe.getsockname()[1]
                if port not in excluded: return port
            finally:
                probe.close()
        raise OSError('could not find an available unreserved %s port' % kind)
    def add(self, name=None, serial=None, device='', baud=115200):
        serial=serial or modem_serial.new_backend()
        if serial=='com' and not str(device or '').strip():
            raise ValueError('com backend needs an explicit serial device (e.g. COM3); create the instance in the TUI or pass --serial-device')
        if serial=='pipe':
            from modem_serial_pipe import normalize_pipe_name
            if not str(device or '').strip():
                # The driver names its ports' pipes ElModemSerial, ElModemSerial2, ...: a modem added
                # without a name takes the first one no other modem uses, so N modems meet N ports.
                taken={normalize_pipe_name(s.serial_device).casefold() for s in self.specs if s.serial=='pipe'}
                number=1
                while normalize_pipe_name('' if number==1 else f'ElModemSerial{number}').casefold() in taken: number+=1
                device='' if number==1 else f'ElModemSerial{number}'
            # Validate early so a typo surfaces here rather than in the worker.
            normalize_pipe_name(device)
        taken={s.id for s in self.specs}; number=1
        while f'modem-{number}' in taken or f'modem-{number}' in self.removed or (self.root/f'modem-{number}').exists(): number+=1
        # Probe each port so a host with reserved ranges still starts. Only the
        # serial and media ports need this: SIP uses 5060+2n, which stays clear.
        media_port=self._pick_port(15996,4,number,False,'media',self._configured_ports(False))
        serial_port=self._pick_port(9099,1,number,True,'serial',self._configured_ports(True)) if serial in NETWORK_PORTS else 9099+number
        spec=ModemSpec(f'modem-{number}',name or f'Modem {number}',sip_port=5060+number*2,
                       media_port=media_port,serial_port=serial_port,serial=serial,
                       serial_device=str(device or '').strip(),serial_baud=baud).validate()
        self.specs.append(spec)
        try: self.save()
        except BaseException: self.specs.remove(spec); raise
        return spec
    def _add_like_toml(self, source_id, new_id):
        """add_like() on el-modem.toml: copy the source block's saved settings (not its own ports and name), move the
        SIP/IAX2 users to the next extension no modem uses (removed ones included), leave the passwords out."""
        import config_file
        notes=[]
        def change(doc):
            blocks={b.get('id'):b for b in doc['modem']}
            source,target=blocks[source_id],blocks[new_id]
            users=set()
            for block in doc['modem']:
                if block.get('id')==new_id:continue
                for table in (block,block.get('profile_1') or {}):
                    flat=config_file.flatten({k:v for k,v in table.items() if k not in config_file.MODEM_TABLES})
                    users.update(str(flat[k]) for k in ('sip.user','iax.user') if flat.get(k))
            def next_extension(value):
                value=str(value or '')
                if not value.isdigit():return value
                n=int(value)+1
                while str(n) in users:n+=1
                users.add(str(n));return str(n)
            own=set(config_file.SPEC_KEYS)
            for name in ('account','power_up_profile'):
                if name in source:target[name]=source[name]
            for number,source_table in ((0,source),(1,source.get('profile_1'))):
                if source_table is None:continue
                flat=config_file.flatten({k:v for k,v in source_table.items()
                                          if k not in config_file.MODEM_META+config_file.MODEM_TABLES})
                if number==1:
                    import tomlkit
                    target['profile_1']=tomlkit.table()
                    if 'account' in source_table:target['profile_1']['account']=source_table['account']
                    table=target['profile_1']
                else:table=target
                for name,value in flat.items():
                    if number==0 and name in own:continue
                    if name in ('sip.password','iax.password'):
                        notes.append('set the password in setup');continue
                    if name in ('sip.user','iax.user'):
                        new=next_extension(value)
                        if new!=str(value):notes.append(f'extension {new}')
                        value=new
                    config_file.set_nested(table,name,value)
            if 'numbers' in source:
                import tomlkit
                numbers=tomlkit.table()
                for slot,number in source['numbers'].items():numbers[slot]=number
                target['numbers']=numbers
        config_file.update(self.toml,change)
        return sorted(set(notes))
    def _refresh_ports_for_start(self, ident):
        """Re-pick transiently reserved ports and persist the effective choice."""
        self.validate()
        stored=next(s for s in self.specs if s.id==ident)
        spec=self.effective(stored)
        digits=''.join(c for c in spec.id if c.isdigit())
        if not digits: return spec
        number=int(digits); changes={}
        if spec.serial in NETWORK_PORTS:self._check_serial_host(spec)
        if spec.serial in NETWORK_PORTS and not self._bindable(spec.serial_port,True,spec.serial_host):
            changes['serial_port']=self._pick_port(9099,1,number,True,'serial',
                self._configured_ports(True,skip_ident=ident),spec.serial_host)
        if not self._bindable(spec.media_port,False):
            changes['media_port']=self._pick_port(15996,4,number,False,'media',
                self._configured_ports(False,skip_ident=ident))
        if changes:
            # configure() persists both config.json and any boot settings that
            # override it in profiles.json. Otherwise a restart would retry the
            # same unavailable port.
            self.configure(stored,changes)
            spec=self.effective(next(s for s in self.specs if s.id==ident))
        return spec
    @staticmethod
    def _check_serial_host(spec):
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
            try: probe.bind((spec.serial_host,0))
            except OSError as exc:
                raise ValueError(f'serial.tcp_host {spec.serial_host} is not an address of this machine ({exc}); '
                                 '127.0.0.1 is this computer only, 0.0.0.0 every network') from exc
    @staticmethod
    def open_port_warning(spec):
        """What to tell the user about a serial port that other computers can reach, or None."""
        from serial_port import open_port_warning
        return open_port_warning(spec.serial_host,spec.serial_port) if spec.serial in NETWORK_PORTS else None
    def start(self, ident):
        if ident in self.workers: raise ValueError('modem is already running')
        self.restart_needed.discard(ident); self._told.pop(ident,None)
        # Readiness belongs to one child lifetime, not the modem ID forever.
        self.started.discard(ident)
        spec=self._refresh_ports_for_start(ident)
        # A missing driver is checked first: it is the cause a first run needs to see,
        # and a busy SIP or media port must not hide it.
        if spec.serial=='driver' and not modem_serial.driver_available():
            why,remedy=modem_serial.driver_problem()
            raise ValueError(f'the Linux serial driver is not available here: {why}. {remedy}. Or use TCP or PTY: '
                             'choose Port type tcp or pty in `el-modem setup`, '
                             'or on a new configuration start `el-modem --serial-backend tcp`')
        directory=self.root/ident
        directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        clear_stale_serial_link(directory)
        # Check binding before spawning; worker still handles a subsequent race.
        # Name the offending field: these are local listen addresses, so putting a
        # remote peer address here fails as WinError 10049. Left unhandled, that
        # OSError escapes the dashboard and takes the whole UI down.
        for field,host,port in (('sip_host',spec.sip_host,spec.sip_port),
                                ('media_host',spec.media_host,spec.media_port)):
            probe=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            try:
                probe.bind((host,port))
            except OSError as exc:
                raise ValueError('%s %s:%d is not a local address this machine can bind (%s). '
                                 'These are local listen addresses; set the peer under '
                                 'sip.server instead.'%(field,host,port,exc)) from exc
            finally:
                probe.close()
        if spec.serial in NETWORK_PORTS:
            warning=self.open_port_warning(spec)
            if warning:self.note(ident,warning,'fail')
        if spec.serial=='com':
            if sys.platform!='win32':
                raise ValueError('COM serial backend requires Windows; choose PTY/TCP')
            from modem_serial_com import probe_device
            try: probe_device(spec.serial_device)
            except (OSError, ValueError) as exc:
                raise ValueError('COM port unavailable: %s' % exc)
        if spec.serial=='pipe':
            if sys.platform!='win32':
                raise ValueError('pipe serial backend requires Windows; choose PTY/TCP')
            from modem_serial_pipe import probe_device as probe_pipe
            try:
                # Name validation only: the driver attaches asynchronously and
                # may not be running yet, which is not a start-up failure.
                probe_pipe(spec.serial_device)
            except (OSError, ValueError) as exc:
                raise ValueError('pipe unavailable: %s' % exc)
        if spec.serial=='device':
            import stat
            try:
                st=os.stat(spec.serial_device)
                if not stat.S_ISCHR(st.st_mode):raise ValueError('not a character device')
                fd=os.open(spec.serial_device,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
                os.close(fd)
            except (OSError,ValueError) as exc:
                raise ValueError('serial device unavailable: %s' % exc)
        document=dict(spec=asdict(spec),directory=str(directory.resolve()))
        if self.mode=='toml':document['config']=str(self.toml.resolve())   # the worker's &W/&Z/&Y/ATZ go here
        argv=([sys.executable] if getattr(sys,'frozen',False) else
              [sys.executable,str(Path(__file__).with_name('el_modem.py'))])
        argv+=['--worker',str((directory/'worker.json').resolve())]
        log=open(directory/'worker.log','ab',buffering=0)
        left=right=listener=proc=None
        try:
            if sys.platform=='win32':
                import secrets
                import hmac
                listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(4);listener.settimeout(30)
                token=secrets.token_hex(32)
                document['control']=dict(port=listener.getsockname()[1],token=token)
                atomic_json(directory/'worker.json',document)
                proc=subprocess.Popen(argv,stdout=log,stderr=log)
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    listener.settimeout(max(.01,deadline-time.monotonic()))
                    connection,_=listener.accept();connection.settimeout(min(2,max(.01,deadline-time.monotonic())))
                    auth=bytearray()
                    try:
                        while len(auth)<64:
                            block=connection.recv(64-len(auth))
                            if not block:break
                            auth.extend(block)
                        if hmac.compare_digest(bytes(auth),token.encode()):left=connection;break
                    except OSError:pass
                    connection.close()
                if left is None:raise TimeoutError('worker control authentication timed out')
            else:
                left,right=socket.socketpair()
                atomic_json(directory/'worker.json',document)
                proc=subprocess.Popen(argv+['--control-fd',str(right.fileno())],
                                      pass_fds=(right.fileno(),),stdout=log,stderr=log)
        except BaseException:
            if left is not None:left.close()
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            raise
        finally:
            if right is not None:right.close()
            if listener is not None:listener.close()
            log.close()
        try:(directory/'worker.pid').write_text(str(proc.pid))
        except OSError:pass
        self.workers[ident]=(proc,Channel(left)); self.states[ident]=dict(state='starting',lights={},owner='none')
        self.note(ident,'starting')
    def request(self,ident,action,**fields):
        if ident not in self.workers: raise ValueError('modem is not running')
        if self.states.get(ident,{}).get('state')=='starting': raise ValueError('modem is warming up; wait until ready')
        self.sequence+=1; request=self.sequence
        self.workers[ident][1].send(dict(id=request,action=action,**fields)); return request
    def _exit_status(self, ident, proc):
        """Describe a worker exit without hiding crashes as normal stops."""
        returncode=proc.poll()
        ran=ident in self.started
        log=self.root/ident/'worker.log'
        if ran and returncode==0:
            return dict(state='stopped',error='',note=f'worker exited cleanly; see {log}',lights={})
        if returncode is None:
            reason='control channel closed while worker was still running'
        else:
            reason=f'worker exited with status {returncode}'
        when='after reaching ready state' if ran else 'before reaching ready state'
        return dict(state='failed',error=f'{reason} {when}; see {log}',lights={})
    CONFIG_ACK_SECONDS=5.0
    def _watch_config(self, now):
        """Once a second: has el-modem.toml changed (setup, the config command, a hand edit, any modem's AT&W)?
        Then reload the modems and tell every running worker, which adopts it by apply class (config_nvram)."""
        if self.mode!='toml' or now<self._watch_next:return
        self._watch_next=now+1.0
        try:
            st=self.toml.stat();key=(st.st_mtime_ns,st.st_size)
        except OSError:return
        if key==self._watch_key:return
        self._watch_key=key
        import config_file
        try:revision=config_file.revision(self.toml.read_bytes())
        except OSError:return
        if revision==self.revision and self._told:return
        old={s.id:s for s in self.specs}
        try:self._load_toml()
        except (ValueError,OSError) as exc:
            self.note('-',f'configuration file not reloaded: {exc}','fail');return
        self.revision_since=now
        for spec in self.specs:
            if spec.id in self.workers and spec.id in old and old[spec.id]!=spec:self.restart_needed.add(spec.id)
        for ident in list(self.workers):self._tell(ident,now)
    def _tell(self, ident, now):
        try:self.request(ident,'config',revision=self.revision)
        except (ValueError,OSError):return             # warming up: told on the next pass
        self._told[ident]=(self.revision,now)
    def config_badge(self, ident, now):
        """The dashboard's configuration badge for one modem, most urgent first."""
        state=self.states.get(ident) or {}
        cfg=state.get('config') if isinstance(state.get('config'),dict) else {}
        if ident in self.restart_needed or cfg.get('pending_restart'):return 'RESTART'
        if self.mode=='toml' and ident in self.workers and ident in self.started and self.revision \
                and cfg.get('revision')!=self.revision:
            told=self._told.get(ident)
            if told is None or told[0]!=self.revision or now-told[1]>=self.CONFIG_ACK_SECONDS:
                self._tell(ident,now)                  # not told yet, or the notice went unanswered: again
            if now-self.revision_since>=self.CONFIG_ACK_SECONDS:return 'STALE'
        if cfg.get('pending_saved'):return 'PENDING'
        if cfg.get('unsaved'):return 'UNSAVED'
        return ''
    def poll(self):
        now=time.monotonic()
        self._watch_config(now)
        try:self._poll_workers()
        finally:
            for ident in list(self.workers):
                if ident in self.states:self.states[ident]['config_badge']=self.config_badge(ident,now)
    def _poll_workers(self):
        for ident,(proc,channel) in list(self.workers.items()):
            try:
                channel.flush()
                for message in channel.receive():
                    if message.get('event')=='status':
                        self._observe(ident,self.states.get(ident,{}),message['value'])
                        self.states[ident]=message['value']
                        if message['value'].get('state') in ('idle','dialing','ringing','connected'):
                            self.started.add(ident)
                    elif message.get('event')=='terminal': self.events.append((ident,message['hex']))
                    else: self.responses[message['id']]=message
                if len(self.events)>256: raise BufferError('terminal consumer is too slow')
                if proc.poll() is not None or channel.closed:
                    self.states[ident]=self._exit_status(ident,proc)
                    error=self.states[ident].get('error')
                    self.note(ident,error or 'worker stopped','fail' if self.states[ident].get('state')=='failed' else 'info')
                    self.started.discard(ident)
                    self.stop(ident,preserve_state=True)
            except (OSError,ValueError,BufferError) as exc:
                self.states[ident]=dict(state='failed',error=str(exc),lights={}); self.note(ident,f'worker failed: {exc}','fail')
                self.stop(ident,preserve_state=True)
    def stop(self,ident,preserve_state=False):
        self.started.discard(ident)
        item=self.workers.pop(ident,None)
        if item:
            proc,channel=item
            if proc.poll() is None:
                # Windows terminate() cannot run Python cleanup handlers.
                # Ask the DCE loop to hang up/archive and exit first on every OS.
                try:
                    channel.send(dict(action='shutdown'));channel.flush()
                    proc.wait(timeout=8)
                except (OSError,BufferError,subprocess.TimeoutExpired):
                    proc.terminate()
                    try:proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
            channel.close()
            serial_link=self.root/ident/'serial'
            if serial_link.is_symlink():serial_link.unlink()
            try:(self.root/ident/'worker.pid').unlink()
            except OSError:pass
        if not preserve_state:
            if item:self.note(ident,'stopped')
            self.states[ident]=dict(state='stopped',lights={},owner='none')
    def remove(self,ident):
        self.stop(ident); self.specs=[s for s in self.specs if s.id!=ident];self.save()
        # Retain profiles and recordings for recovery; IDs cannot silently reuse them.
    def close(self):
        for ident in list(self.workers): self.stop(ident)
        if self.lock: self.lock.close(); self.lock=None


class Keeper:
    """Headless: restart a modem whose worker died instead of ending El-Modem.

    Only modems that started are kept. Restarts wait BACKOFF seconds, growing with each exit in a row; a worker
    that stays up HEALTHY seconds starts the count again. A modem that fails GIVE_UP times in a row without
    reaching ready (a bad port, an address it cannot bind) is left failed, so a broken configuration still ends a
    headless run instead of retrying for ever."""
    BACKOFF=(1,2,5,10,30,60)
    HEALTHY=600.0
    GIVE_UP=5

    def __init__(self, supervisor, report=None, clock=time.monotonic):
        self.supervisor=supervisor; self.report=report or (lambda text: None); self.clock=clock
        self.kept=set(supervisor.workers)
        self.exits={}; self.unready={}; self.ready_at={}; self.due={}

    def alive(self):
        """Is any modem running or waiting for its restart?"""
        return bool(self.supervisor.workers or self.due)

    def tick(self):
        sup=self.supervisor; now=self.clock()
        for ident in sorted(self.kept):
            if ident in sup.workers:
                if ident in sup.started and ident not in self.ready_at:
                    self.ready_at[ident]=now; self.unready[ident]=0
                    if ident in self.exits and self.exits[ident]:
                        self.report(f'{ident}: running again')
                continue
            if ident in self.due:
                if now>=self.due[ident]:self._restart(ident,now)
                continue
            self._died(ident,now)

    def _died(self, ident, now):
        state=self.supervisor.states.get(ident) or {}
        ready=self.ready_at.pop(ident,None)
        if ready is not None and now-ready>=self.HEALTHY:self.exits[ident]=0
        if ready is None:self.unready[ident]=self.unready.get(ident,0)+1
        reason=state.get('error') or state.get('note') or 'worker stopped'
        if self.unready.get(ident,0)>=self.GIVE_UP:
            self.kept.discard(ident)
            self.report(f'{ident}: {reason}; failed {self.GIVE_UP} times before ready, not restarting')
            self._note(ident,f'not restarted after {self.GIVE_UP} failed starts','fail')
            return
        count=self.exits.get(ident,0)
        wait=self.BACKOFF[min(count,len(self.BACKOFF)-1)]
        self.exits[ident]=count+1
        self.due[ident]=now+wait
        self.report(f'{ident}: {reason}; restarting in {wait} s')

    def _restart(self, ident, now):
        del self.due[ident]
        try:
            self.supervisor.start(ident)
        except (OSError,ValueError) as exc:
            self.supervisor.states[ident]=dict(state='failed',error=str(exc),lights={})
            self._note(ident,f'restart failed: {exc}','fail')
            self._died(ident,now)
            return
        self._note(ident,'restarted after the worker stopped')

    def _note(self, ident, text, kind='info'):
        note=getattr(self.supervisor,'note',None)          # the dashboard's event feed, where there is one
        if note:note(ident,text,kind)

def _hms(seconds):
    try:seconds=int(seconds or 0)
    except (TypeError,ValueError):seconds=0
    return f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}'


def call_key(call):
    """A finished call's identity: the worker's id when it sent one, else (older history) its timestamp."""
    return call.get('id') or ('wall',call.get('wall'))


# Results that are a normal answer from the far end, not a fault: nobody answered, the line was busy.
ORDINARY_RESULTS={'BUSY','NO ANSWER','NO DIALTONE','NO DIAL TONE','DELAYED','BLACKLISTED'}


def call_failed(call):
    """A call that never connected although it should have: answered, then no CONNECT (for example a training
    failure). BUSY and NO ANSWER are ordinary outcomes and are not failures."""
    if call.get('connected'):return False
    return str(call.get('result') or '').upper() not in ORDINARY_RESULTS
