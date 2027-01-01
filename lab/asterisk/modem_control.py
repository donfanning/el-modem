"""Bounded local IPC. Worker commands are executed only in the DCE loop."""
import json
import os
import socket
import time

from handshake_words import words

_encode = json.JSONEncoder(separators=(',',':')).encode           # json.dumps makes a new one for every message

class Channel:
    LIMIT = 262144
    def __init__(self, sock):
        self.sock=sock; sock.setblocking(False)
        self.input=bytearray(); self.output=bytearray(); self.closed=False
    def send(self, message):
        data=_encode(message).encode()+b'\n'
        if len(self.output)+len(data)>self.LIMIT: raise BufferError('control consumer is too slow')
        self.output.extend(data)
    def flush(self):
        if not self.output: return
        try:
            sent=self.sock.send(self.output); del self.output[:sent]
        except BlockingIOError: pass
    def receive(self):
        try:
            data=self.sock.recv(65536)
            if not data: self.closed=True; return []
            self.input.extend(data)
        except BlockingIOError: pass
        if len(self.input)>self.LIMIT: raise ValueError('control message exceeds limit')
        result=[]
        for _ in range(16):
            position=self.input.find(b'\n')
            if position<0: break
            result.append(json.loads(self.input[:position])); del self.input[:position+1]
        return result
    def close(self): self.sock.close(); self.closed=True

class WorkerControl:
    LIGHTS='rd_until','sd_until','arq_flash_until'
    def __init__(self, fd):
        self.channel=Channel(fd if isinstance(fd,socket.socket) else socket.socket(fileno=fd))
        self.next_status=0.; self.status_due=0.; self.told=None; self.terminal=None; self.terminal_backend=None; self.pending=bytearray()
        self.rd_until=0.; self.sd_until=0.; self.counts=(0,0); self.told_counts=None; self.moving=False
        self.resent_seen=None; self.arq_flash_until=0.     # ARQ flashes for a moment on each LAPM retransmission
        self.event_session=None; self.event_seen=set()
        # Each finished call gets an identity that is unique across worker restarts and does not depend on its
        # timestamp alone: this worker's start plus a sequence number.
        self.call_nonce=f'{os.getpid()}-{time.time_ns()}'; self.call_seq=0; self.call_last=None; self.call_id=None
        self.event_marks={}                 # id(engine) -> how many of its events were already sent
    def poll(self, dce, ser, registration, session, iax_registered=False,
             iax_configured=False, releasing=False, commands=True):
        """``commands`` False: the caller has looked at the channel, and nothing has come.

        ``releasing``: ATH/DTR already returned the DTE to command mode (OK, CD dropped) and the session only
        lives on while LAPM's DISC/UA release drains. The panel follows the DTE: no carrier, no call; OH stays lit
        until the line is released."""
        now=time.monotonic()
        discarded=getattr(self.terminal_backend,'take_terminal_discard',None)
        if discarded is not None and discarded():self.pending.clear()      # sent as data to a call that has ended
        try:messages=self.channel.receive() if commands or self.channel.input else ()
        except ConnectionError:raise KeyboardInterrupt() from None         # gone without reading all we sent
        for message in messages:
            from modem_settings import snapshot, set_value
            try:
                action=message['action']
                if action=='shutdown':raise KeyboardInterrupt()
                elif action=='settings': value=snapshot(dce)
                elif action=='set': value=set_value(dce,message['name'],message['value'])
                elif action=='save':
                    dce._store_profile(0); value='saved'
                elif action=='config':
                    # el-modem.toml changed (supervisor notice): adopt it by apply class
                    nvram=getattr(dce,'nvram',None)
                    value=nvram.reload_live(dce) if nvram is not None else 'no configuration file'
                elif action=='hangup':
                    dce.hang_up_for_terminal(); value='hung up'
                elif action=='answer':
                    if dce._answer_incoming() is False: raise ValueError('no call is ringing')
                    value='answering'
                elif action=='dial':
                    # A test or quick call from the dashboard: only while no terminal program holds the port and the
                    # line is idle, so it never fights a terminal for the modem.
                    number=str(message.get('number','')).strip()
                    if not number or any(c not in '0123456789*#+,PTW@!' for c in number.upper()):
                        raise ValueError('enter a number to dial')
                    holder=getattr(ser,'terminal_present',ser.client_present)()
                    if holder or self.terminal is not None:
                        raise ValueError('a terminal program holds the port; dial from there')
                    if dce.online or dce.outgoing_pending or dce.incoming_ringing or dce.busy_out:
                        raise ValueError('the line is not idle')
                    dce._execute('ATDT'+number); value='dialing'
                elif action=='busy':
                    # Busy-out (ATH1): off hook while idle, so callers get busy. Toggles; never drops a call.
                    if dce.online or dce.outgoing_pending or dce.incoming_ringing:
                        raise ValueError('a call is in progress')
                    dce.busy_out=not dce.busy_out; value='busy' if dce.busy_out else 'released'
                elif action=='terminal.open':
                    if self.terminal is not None: raise ValueError('terminal already open')
                    self.terminal=ser.open_terminal(); self.terminal_backend=ser; value='acquired'
                elif action=='terminal.close':
                    self.close_terminal(); value='released'
                elif action=='terminal.write':
                    if self.terminal is None: raise ValueError('terminal does not own modem')
                    data=bytes.fromhex(message['hex'])
                    if len(data)>4096 or len(self.pending)+len(data)>65536: raise ValueError('terminal input queue full')
                    self.pending.extend(data); value=len(data)
                else: raise ValueError('unknown action')
                self.channel.send(dict(id=message.get('id'),ok=True,value=value))
            except (ValueError,KeyError,TypeError,OSError) as exc:
                self.channel.send(dict(id=message.get('id'),ok=False,error=str(exc)))
        if self.channel.closed: raise KeyboardInterrupt()
        if self.terminal is not None:
            if getattr(self.terminal_backend,'terminal_is_internal',False):
                if self.pending:
                    try:
                        self.terminal_backend.terminal_write(self.pending)
                        self.pending.clear()
                    except BufferError: pass        # the modem is still busy with the last of it; a full queue is refused above
                data=self.terminal_backend.terminal_read()
                if data:self.channel.send(dict(event='terminal',hex=data.hex()))
            elif self.pending:
                try:
                    n=self.terminal.send(self.pending) if isinstance(self.terminal,socket.socket) else os.write(self.terminal,self.pending); del self.pending[:n]
                except BlockingIOError: pass
            if not getattr(self.terminal_backend,'terminal_is_internal',False):
                try:
                    data=self.terminal.recv(4096) if isinstance(self.terminal,socket.socket) else os.read(self.terminal,4096)
                    if data: self.channel.send(dict(event='terminal',hex=data.hex()))
                except BlockingIOError: pass
        if now>=self.next_status and not self.channel.output and self.status_wanted(dce,session,releasing,now):
            call=dce._call or {}
            counts=(call.get('chars_received',0),call.get('chars_sent',0))
            if counts[0]!=self.counts[0]: self.rd_until=now+.15
            if counts[1]!=self.counts[1]: self.sd_until=now+.15
            self.counts=counts
            carrier=not releasing and bool(dce.online or (session and session.negotiation_complete))
            signals=ser.signals()
            # MR means registered to Asterisk, on either transport. It was a
            # hardcoded True, so it showed lit whether or not anything had
            # registered, and could never distinguish SIP from IAX.
            registered=bool(registration and registration.registered) or bool(iax_registered)
            # With no registrar configured (direct SIP, a loopback pair) there is
            # nothing to register with, so MR is the power lamp: the worker is up
            # and answers AT. Dark MR there read as a dead modem (demo finding 9).
            registration_disabled=not registered and not (registration or iax_configured)
            # HS/DC/EC were left unwired in the dashboard mapping. Semantics follow the
            # owner's chosen panel: replace RS/SYN with DC/EC, retain ARQ.
            #   HS  high speed: the requested threshold is >= 9600 bps.
            #   DC  data compression: V.42bis in use, not merely supported.
            #   EC  error correction: V.42 or MNP 4 in use. The V.92 calls
            #       this EC; ARQ was the older name for the same thing.
            # The engine is reached the way modulation_name and link_stats
            # reach it - through _auto when the autodetect line is in play,
            # because AutoCallerLine surfaces bit_rate itself and its state
            # is a plain string, not an engine. Before it picks a standard
            # there is no line, and its bit_rate would dereference a None
            # engine.
            auto=getattr(session,'_auto',None)
            if auto is not None:
                # AutoCallerLine exposes bit_rate and connected itself. Its
                # state is a plain string ("listen"|"v22"|"bell103") rather
                # than an engine, and before it picks a standard there is no
                # line at all. It holds no v42_mode of its own, so the error
                # control state comes from the V.22 engine inside it.
                eng=None if getattr(auto,'state','')=='listen' else auto
                error_engine=getattr(auto,'_v22',None) if getattr(auto,'state','')=='v22' else None
            else:
                eng=getattr(session,'_v22',None)
                eng=getattr(eng,'engine',None) or eng      # V8Chain handover
                error_engine=eng
            v42=getattr(error_engine,'v42_mode','off')
            try: rate=int(getattr(eng,'bit_rate',0) or 0)
            except Exception: rate=0
            compress=v42=='lapm' and bool(getattr(error_engine,'v42_compression',False))
            link=getattr(error_engine,'_v42',None)
            resent=(getattr(link,'stats',None) or {}).get('i_resent') if link is not None else None
            if isinstance(resent,int):
                if self.resent_seen is not None and resent>self.resent_seen:self.arq_flash_until=now+.25
                self.resent_seen=resent
            else:
                self.resent_seen=None
            terminal_present=getattr(ser, 'terminal_present', ser.client_present)()
            if self.terminal is not None:
                owner='dashboard'
            elif terminal_present is None:
                owner='unknown'
            else:
                owner='external' if terminal_present else 'none'
            signals.update(AA=bool(dce.registers[0]),CD=carrier if dce.carrier_detect else True,
                           OH=bool(carrier or releasing or dce.outgoing_pending or dce._answering
                                   or getattr(dce,'busy_out',False)),
                           RD=now<self.rd_until,SD=now<self.sd_until,MR=registered or registration_disabled,
                           HS=not releasing and rate>=9600,DC=not releasing and compress,
                           EC=not releasing and v42=='lapm',ARQ=not releasing and v42=='lapm',
                           ARQ_FLASH=not releasing and now<self.arq_flash_until,
                           RI=bool(dce.incoming_ringing))
            value=dict(state='connected' if carrier else 'dialing' if dce.outgoing_pending else 'ringing' if dce.incoming_ringing
                       else 'busy' if getattr(dce,'busy_out',False) else 'idle',
                       lights=signals,serial=ser.name,port=getattr(ser,'presented_port',lambda:None)() or ser.name,owner=owner,
                       registration=('registered' if registered else
                                     'pending' if registration or iax_configured else 'disabled'),
                       error_control=dce.error_control,compression=dce.compression,profile=dict(dce.ms),
                       call=self.call_view(dce,call,now),
                       caller=self.caller_view(dce),
                       last_call=self.identified(self.last_call_view(getattr(dce,'last_call',None)),
                                                 getattr(dce,'last_call',None)),
                       auto_answer=int(dce.registers[0]),
                       engine_events=self.new_engine_events(session),
                       line=self.line_view(session,eng) if carrier else None,
                       recording=os.environ.get('MODEM_CAPTURE',''),
                       config=self.config_view(dce,now),
                       health=self.health(session))
            self.channel.send(dict(event='status',value=value))
        try:self.channel.flush()
        except ConnectionError:raise KeyboardInterrupt() from None         # gone since the caller looked at the channel
    def status_wanted(self, dce, session, releasing, now):
        """Ten times a second while anything goes on, twice in a call in which nothing does, or nothing but that characters
        keep coming: a status takes as long as the modem's own work on three packets of V.22bis."""
        self.next_status=now+.1
        call=dce._call or {}
        v42=getattr(getattr(session,'_v22',None),'_v42',None)
        told=((getattr(v42,'stats',None) or {}).get('i_resent'),
              dce.online,dce.outgoing_pending,bool(dce.incoming_ringing),getattr(dce,'connect_speed',None),releasing,id(session),
              len(getattr(getattr(session,'_v22',None),'events',None) or ()),
              now<self.rd_until,now<self.sd_until,now<self.arq_flash_until)
        counts=call.get('chars_received'),call.get('chars_sent')
        moved=counts!=self.told_counts
        if dce.online and told==self.told and now<self.status_due and (self.moving or not moved):return False
        self.told=told; self.status_due=now+.5; self.told_counts=counts; self.moving=moved
        return True
    @staticmethod
    def config_view(dce, now):
        """Which revision of el-modem.toml this modem runs, and what is waiting (restart, idle, behind AT changes)."""
        nvram=getattr(dce,'nvram',None)
        if nvram is None:return None
        try:
            nvram.apply_idle(dce)                     # network changes held for idle go in as soon as it is
            return nvram.status(dce,now)
        except Exception as exc:                      # noqa: BLE001 -- status must keep flowing
            return dict(error=str(exc))
    @staticmethod
    def call_view(dce, call, now):
        """The current call for the front panel: what was negotiated, who, which way and for how long.
        Before CONNECT there is no call record yet, but an outgoing dial already has its number."""
        view={key:call[key] for key in ('speed','suffix','modulation','chars_sent','chars_received') if key in call}
        if call:
            view.update(direction=call.get('direction',''),number=call.get('number',''),
                        elapsed=round(max(0.,now-call.get('start',now)),1))
            # The result code exactly as the terminal received it (ATX0 sends a bare CONNECT).
            text=getattr(dce,'connect_result_text',None)
            if callable(text):
                try:view['result_text']=str(text())
                except Exception:pass      # noqa: BLE001 - the dashboard falls back to speed and suffix
        elif dce.outgoing_pending:
            view.update(direction='originate',number=getattr(dce,'_number',''))
        return view

    def identified(self, view, last):
        """Attach the call's identity; a new last_call object is a new call even with the same timestamp."""
        if view is None:return None
        if last is not self.call_last:
            self.call_last=last;self.call_seq+=1;self.call_id=f'{self.call_nonce}-{self.call_seq}'
        view['id']=self.call_id
        return view

    @staticmethod
    def line_view(session, eng):
        """Live line figures that are cheap to read every tenth of a second: the rates in each direction, the
        retrains so far, and the round trip and jitter the call has measured. A figure nobody measured is None."""
        def number(value, scale=1.0, digits=1):
            return round(value*scale,digits) if isinstance(value,(int,float)) and not isinstance(value,bool) else None
        view=dict(tx_rate=None,rx_rate=None,retrains=None,rtt_ms=None,jitter_ms=None)
        try:
            view['tx_rate']=number(getattr(eng,'bit_rate',None),digits=0)
            view['rx_rate']=number(getattr(eng,'rx_bit_rate',None) or getattr(eng,'bit_rate',None),digits=0)
            stats=getattr(eng,'retrain_stats',None)
            if isinstance(stats,dict) and isinstance(stats.get('events'),list):view['retrains']=len(stats['events'])
            elif isinstance(getattr(eng,'retrain_count',None),int):view['retrains']=eng.retrain_count
            measured=getattr(session,'call_measurements',None)
            if measured is not None:
                view['rtt_ms']=number(measured.rtt(),1000.0,0)
                view['jitter_ms']=number(measured.path_jitter(),1000.0,1)
        except Exception:                       # noqa: BLE001 - a figure that cannot be read stays None
            pass
        return view

    EVENT_BATCH=40
    def new_engine_events(self, session):
        """Engine events (V.8, training, rate, retrain lines, each with the engine's own seconds) added since the
        last status, from the call's engine and from a V.8 chain in front of it. Bounded per status so a burst
        cannot flood the channel; a new engine starts its own count."""
        if session is None:
            self.event_marks.clear();self.event_session=None
            getattr(self,'event_seen',set()).clear();return []
        if session is not getattr(self,'event_session',None):
            self.event_session=session
            self.event_marks.clear()
            self.event_seen=set()
            self.event_last=None
        sources=[]
        chain=getattr(session,'_v22',None)
        if chain is not None and isinstance(getattr(chain,'events',None),list):
            # V8Chain._sync_engine_events() copies the selected engine's
            # events into its own list. Reading both lists duplicated every
            # V.34/V.32 handshake event in the dashboard.
            sources.append(chain)
        else:
            engine=getattr(chain,'engine',None)
            if engine is not None and isinstance(getattr(engine,'events',None),list):
                sources.append(engine)
        live={id(obj) for obj in sources}
        for key in [k for k in self.event_marks if k not in live]:
            del self.event_marks[key]
        out=[]
        seen=self.event_seen
        for obj in sources:
            events=obj.events
            start=self.event_marks.get(id(obj),0)
            if start>len(events):start=0                     # the list was replaced
            take=events[start:start+self.EVENT_BATCH-len(out)]
            self.event_marks[id(obj)]=start+len(take)
            for entry in take:
                event=self._display_engine_event(entry)
                if event is None:
                    continue
                t,text=event
                # A frame sent several times (J, MP) is logged each time it is decoded; the panel needs it once.
                last=getattr(self,'event_last',None)
                if t is not None and last and last[1]==text and 0<=t-last[0]<1.0:
                    continue
                if t is not None:self.event_last=event
                key=(t,text)
                if key in seen and t is not None:
                    continue
                if t is not None:
                    seen.add(key)
                    if len(seen)>2048:
                        seen.clear()
                out.append([t,text[:160]])
            if len(out)>=self.EVENT_BATCH:break
        return out

    @staticmethod
    def _display_engine_event(entry):
        """Return only concise, human-readable engine events for the front panel.

        DSP engines also keep machine-oriented events (raw numbers, parser
        dictionaries, and per-frame quality traces). Those remain in the call
        diagnostics but are not useful as dashboard prose.
        """
        try:
            first, detail=entry[0],entry[1]
        except (TypeError,IndexError):
            return None
        if isinstance(first,(int,float)) and not isinstance(first,bool):
            if not isinstance(detail,str):
                return None
            text=detail.strip()
            stamp=round(float(first),3)
        elif isinstance(first,str):
            # Structured V.92 events are deliberately summarized rather than
            # stringifying their internal dictionaries into the event log.
            if first in ('v92-data','v92-rate-renegotiated','v92-fpe-complete'):
                details=detail if isinstance(detail,dict) else {}
                downstream=details.get('downstream_rate')
                upstream=details.get('upstream_rate')
                if first=='v92-data':
                    prefix='V.92 data mode established'
                elif first=='v92-fpe-complete':
                    prefix='V.92 fast parameter exchange complete'
                else:
                    prefix='V.92 line rate changed'
                rates=[]
                if isinstance(downstream,(int,float)) and downstream>0:
                    rates.append(f'TX {downstream:,.0f}')
                if isinstance(upstream,(int,float)) and upstream>0:
                    rates.append(f'RX {upstream:,.0f}')
                if not rates:
                    for key,label in (('drn_down','DRN down'),('drn_up','DRN up'),
                                      ('peer_rate','peer')):
                        value=details.get(key)
                        if isinstance(value,(int,float)) and value>0:
                            rates.append(f'{label} {value:,.0f}')
                text=prefix+(' ('+', '.join(rates)+' bit/s)' if rates else '')
            elif (first.endswith(('-failed','-timeout'))
                  and first.startswith(('phase','v92'))):
                reason=(detail.get('reason') if isinstance(detail,dict)
                        else detail if isinstance(detail,str) else None)
                if not reason:
                    return None
                phase=first.removesuffix('-failed').removesuffix('-timeout')
                label=phase.replace('phase','Phase ').replace('v92','V.92')
                text=f'{label} {"timed out" if first.endswith("-timeout") else "failed"}: {reason}'
            else:
                return None
            stamp=None
        else:
            return None
        if (not text or text.casefold() in ('none','null')
                or text.startswith('{') or text.startswith('[')
                or text.lower().startswith('data rx:')
                or text.lstrip().lstrip('-').isdigit()):
            return None
        text=words(text)
        return (stamp,text) if text else None

    @staticmethod
    def caller_view(dce):
        """Caller ID of the line that is ringing now, or None."""
        if not dce.incoming_ringing:return None
        caller=dce.caller_id or {}
        return dict(number=str(caller.get('number','')),name=str(caller.get('name','')),
                    restricted=caller.get('presentation')=='restricted',rings=int(getattr(dce,'ring_count',0)))

    @staticmethod
    def last_call_view(last):
        """A small, JSON-safe summary of the call that ended last; ``wall`` identifies it. The full statistics stay
        in the call report: the status message goes out ten times a second."""
        if not last:return None
        stats=last.get('stats') or {}
        measured=stats.get('call_measurements') or {}
        path=measured.get('path') or {}
        end=stats.get('call_end') or {}
        def number(value):
            return value if isinstance(value,(int,float)) and not isinstance(value,bool) else None
        return dict(wall=number(last.get('wall')),direction=str(last.get('direction','')),
                    number=str(last.get('number','')),connected=bool(last.get('connected')),
                    result=str(last.get('result','')),duration=number(last.get('duration')),
                    speed=last.get('speed'),suffix=str(last.get('suffix') or ''),
                    modulation=str(last.get('modulation') or ''),
                    chars_sent=number(last.get('chars_sent')) or 0,chars_received=number(last.get('chars_received')) or 0,
                    end_reason=str(end.get('reason') or ''),end_cause=str(end.get('cause') or ''),
                    tx_rate=number(stats.get('tx_rate')),rx_rate=number(stats.get('rx_rate')),
                    rtt_ms=number(measured.get('rtt_ms')),jitter_ms=number(path.get('jitter_ms')),
                    lost_samples=number(path.get('lost_samples')),packets=number(path.get('packets')))

    @staticmethod
    def health(session):
        if session is None: return dict(mean_dsp_ms=0, maximum_sender_lateness_ms=0)
        # RealtimeStats keeps one bounded sample ring per measurement (count, total, maximum).
        samples=session.realtime.values
        mean=sum(s.total/max(1,s.count) for s in (samples.get('data_tx_seconds'),samples.get('data_rx_seconds'))
                 if s is not None)
        late=samples.get('data_sender_lateness_seconds')
        return dict(mean_dsp_ms=round(mean*1000,3),
                    maximum_sender_lateness_ms=round((late.maximum if late is not None else 0)*1000,3))
    def close_terminal(self):
        if self.terminal is not None:
            try:
                release=getattr(self.terminal_backend,'release_terminal',None)
                if release is not None: release(self.terminal)
            finally:
                if not getattr(self.terminal_backend,'terminal_is_internal',False):
                    self.terminal.close() if isinstance(self.terminal,socket.socket) else os.close(self.terminal)
        self.terminal=None; self.terminal_backend=None; self.pending.clear()
    def close(self): self.close_terminal(); self.channel.close()
