"""V.32bis section 8: another speed in the middle of the data, without training again.

What the far end asks for is always answered: RateWatch looks for the beginning of its request in the data, compiled or
here, and a RateSession then reads symbol by symbol until the new speed is in use or there was no request. Asking for
another speed ourselves is only done by command, with ``V32_CONNECTED_RATE=1``, and its session stays.

Frontend clocks/taps and application link survive; control recognition never uses an expected payload or recorded
reference.
"""
from collections import deque
import numpy as np
from v32_caller import BAUD,POINTS,RATE_BITS,rate_word,Scrambler,TCM_BITS,ZTAB4,V32_TCM
from v32_rx import TLEN,ViterbiStream
from v32_rate_change import (RateChangeTx,RateControlReader,RateDataReader,
                            RatePreambleDetector,parse_offer)


def decoder_seed(trellis):
    """What the decoder would go on with: its distances, and the dibit it took last. None without one."""
    if trellis is None:return None
    path=trellis.paths[min(range(8),key=lambda i:trellis.sv[i])]
    if not path:return None
    k=path[-1]>>8
    return tuple(trellis.sv),((k&1)<<1)|(k>>1)


def last_bits(rate,tap,symbols,count):
    """The bits of the last ``count`` of these symbols, the last before something else begins. The decoder that reads on
    chooses between them by what follows, which belongs to no code: at 7200 it was often wrong in the last few. The
    first sixteen or so only bring this one into step."""
    trellis=ViterbiStream(rate);trellis.sv=[0.]*8
    groups=[group for y in symbols if (group:=trellis.push(y)) is not None]
    groups+=[trellis.undo(step) for step in trellis.paths[min(range(8),key=lambda i:trellis.sv[i])][1:]]
    descrambler=Scrambler(tap)
    return [[descrambler.rev((group>>s)&1) for s in range(rate//2400-1,-1,-1)] for group in groups][-count:]


def tone_start(symbols,alternating,size):
    """Where in these symbols the far end's request to train again begins, or None: one point over and over, or it and its
    opposite in turn. ``size``: the power of A. Which point it is says nothing, as its clock and carrier start anew."""
    y=np.asarray(symbols,dtype=complex)
    if alternating:y=y*(1-2*(np.arange(len(y))%2))
    total,energy=np.r_[0,np.cumsum(y)],np.r_[0,np.cumsum(abs(y)**2)]
    for start in range(len(y)-7):
        n=min(24,len(y)-start)
        rest=energy[start+n]-energy[start]-abs(total[start+n]-total[start])**2/n
        if rest<=.15*size*n:return start
    return None


class RateWatch:
    """The Python of v32.rs's: whether the last sixteen symbols of data can be the beginning of a request for another
    speed, 56 symbols of A and C in turn from an answering modem, of A alone from a calling one."""
    KEPT,FITS=160,16                # three packets and what the decoder needs before them; a request begins so

    def __init__(self,a,alternating):
        self.a,self.alternating=a,alternating
        self.kept=deque(maxlen=self.KEPT)

    def feed(self,symbol,decoder=None):
        self.kept.append((symbol,decoder))
        if len(self.kept)<self.FITS:return False
        total,energy,sign=0j,0.,1
        for i in range(-1,-self.FITS-1,-1):
            y=self.kept[i][0]
            total+=sign*y;energy+=y.real*y.real+y.imag*y.imag
            if self.alternating:sign=-sign
        power=total.real**2+total.imag**2
        size=(power/(self.a.real**2+self.a.imag**2))**.5/self.FITS
        turned=total*self.a.conjugate()                     # C is -A: which of the two came first is not asked
        return .5<=size<=1.5 and abs(turned.imag)<=abs(turned.real) and energy-power/self.FITS<=.1*energy

    def symbols(self):return [symbol for symbol,_ in self.kept]

    def take(self):
        kept=list(self.kept);self.kept.clear();return kept


class RateSession:
    # Symbols without one that fits before the far end's signal was no request: the detector reports one within eight.
    OVER=24
    LAST,RUN_IN=12,20               # symbols before a request that are decoded again, and those that leads in with
    OFFER=BAUD                      # and how long its rate word may take to be read after the preamble: a second

    def __init__(self,engine,seen=None):
        self.engine=engine;self.gain=1+0j;self.mode='data';self.active=False
        self.detector=RatePreambleDetector(self.role)
        self.history=deque(maxlen=RateWatch.KEPT);self.hold=deque();self.current_index=0
        self.seed_history=deque(maxlen=RateWatch.KEPT);self.prior_seed=None
        self.control=None;self.data=None;self.tx=None
        self.events=engine._rate_change_history;self.started=None
        self.rx_ready=False
        self.asked=seen is not None                         # only for as long as this may be, or is, a request
        self.trouble=None
        self.offer=self.rates_to_offer();self.preamble_end=0
        if self.asked:
            self.watch=RateWatch(POINTS[0],self.role=='call')
            self.detector=RatePreambleDetector(self.role,maximum_residual=.1)
            last=engine._k-1
            self.fits_at=last;self.began=last-RateWatch.FITS+1
            for index,(yr,seed) in enumerate(seen,last-len(seen)+1):
                self.watch.feed(yr,seed)
                self.history.append((index,yr))
                if index>last-48:self.detector.feed(yr,index)
                if seed is not None:self.seed_history.append((index,seed))
            self.current_index=last

    @property
    def role(self):return 'call' if self.engine.tx.role=='caller' else 'answer'

    def request(self,desired):
        m=self.engine
        if self.active or m.state!='data' or not m.connected or m._retraining or m.v42_mode!='lapm':return False
        if desired not in m._configured_rates:return False
        peer=m._r1 if self.role=='call' else m._r2
        try:parse_offer(peer)
        except (ValueError,TypeError):return False
        self.tx=RateChangeTx(self.role,m._configured_rates,desired)
        m.tx.start_rate_change(self.tx)
        self.active=True;self.started=m._t;self.rx_ready=False
        self.events.append(dict(origin='local',requested_rate=desired,previous_rate=m.bit_rate,
                                start_sample=m._t,status='pending'))
        return True

    def emit(self,bits):
        if not bits:return
        latency=(TLEN-1 if self.engine._trellis is not None else
                 RateWatch.FITS if self.data is None else 0)                # V32Modem._late
        self.hold.append((self.current_index-latency,list(bits)))
        # What can be a request is held until that is known, also one to train again, which begins alike and goes on; and
        # so are the last symbols before it, which the decoder can have read wrong because of it.
        if not (self.asked and self.mode=='data' and self.data is None):self.flush(self.current_index-80)
        elif not self.engine._holds_rx():self.flush(self.began-self.LAST)

    def deliver(self,bits):
        self.engine._release_rx_hold()                      # older
        self.engine._out+=self.engine.v42_rx_bits(bits)

    def flush(self,before):
        while self.hold and self.hold[0][0]<before:self.deliver(self.hold.popleft()[1])

    def symbol(self,yr,index,metrics=None):
        self.current_index=index
        if self.trouble:return
        if self.mode=='control':self.control_symbol(yr);self.poll();return
        if self.mode=='cleardown':
            terminal=getattr(self.engine.tx,'rate_change_terminal_symbol',None)
            if (self.tx.cleared and terminal is not None and
                    self.engine.tx._n*self.engine.tx._g_sample>=terminal*self.engine.tx._g_symbol):
                self.events[-1].update(status='cleared');self.active=False
                self.engine._fail('V32 rate exchange cleared')
            else:self.poll()
            return
        if self.mode=='newdata':
            self.emit(self.data.feed(yr))
            if self.asked:self.watch.feed(yr,decoder_seed(self.data.trellis))
            self.rx_ready=self.data.physical_ready
            self.poll();return
        self.history.append((index,yr))
        event=self.detector.feed(yr,index)
        if event is not None:
            self.read_again(event['start_symbol'])
            self.flush(event['start_symbol'])
            self.hold.clear();self.engine._late.clear()
            self.prior_seed=next((seed for k,seed in self.seed_history
                                  if k==event['start_symbol']-1),None)
            self.offer=self.rates_to_offer()
            local=self.tx.word if self.active else rate_word(*self.offer)
            self.control=RateControlReader(self.role,local)
            self.mode='control';self.preamble_end=event['end_symbol']
            if not self.active:
                self.active=True;self.started=self.engine._t;self.rx_ready=False
                self.events.append(dict(origin='peer',previous_rate=self.engine.bit_rate,
                                        start_sample=self.engine._t,status='pending'))
            relative=event['gain'];self.gain*=relative
            self.events[-1]['preamble']=dict(start_symbol=event['start_symbol'],end_symbol=event['end_symbol'],
                                             residual=event['residual'])
            for k,y in self.history:
                if k>=event['end_symbol']:self.control_symbol(y/relative)
            return
        if self.data is None:self.engine._symbol(yr,metrics)
        else:self.emit(self.data.feed(yr))
        self.remember_seed(index)
        self.poll()
        if self.asked and not self.active:
            if self.watch.feed(yr,decoder_seed(self.engine._trellis)):self.fits_at=index
            if (self.data.remaining_idle_groups==0 if self.data is not None
                    else index-self.fits_at>self.OVER and self.detector.candidate is None):self.retire()

    def let_go(self):
        """We train again: what was data goes to the terminal first."""
        if self.mode=='data':self.flush(self.began if self.asked and self.data is None else float('inf'))

    def read_again(self,start):
        """The last symbols before ``start``, as far as their bits are still here."""
        trellis=self.engine._trellis
        before=[y for k,y in self.history if start-self.RUN_IN-self.LAST<=k<start]
        if trellis is None or len(before)<self.RUN_IN+self.LAST:return
        bits=last_bits(trellis.rate,self.engine._desc.tap,before,self.LAST)
        self.hold=deque((k,bits[k-start] if start-self.LAST<=k<start else old) for k,old in self.hold)

    def rates_to_offer(self):
        """What we can take: not what this call showed to be too fast, unless the far end offers nothing else."""
        m=self.engine;cap=getattr(m,'_rate_cap',None)
        return tuple(r for r in m._configured_rates if cap is None or r<=cap) or tuple(m._configured_rates)

    def retire(self):
        """Back to reading in runs, with what this one knows. The next request can have begun already."""
        m=self.engine
        self.flush(float('inf'))
        if self.gain!=1:m.eq.w=[complex(w/self.gain) for w in m.eq.w]
        if self.data is not None and self.data.trellis is None:m._prev_quad=self.data.previous
        m._rrp=None
        again=False
        for symbol in self.watch.take():again=m._speed_watch().feed(*symbol)
        if again:m._speed_asked()

    def give_up(self,why):
        """An exchange failed: ours ends the call, the far end's has both train again."""
        self.events[-1].update(status='failed',reason=why)
        self.active=False
        if self.asked and self.events[-1]['origin']=='peer':self.trouble=self.engine._speed_trouble=why
        else:self.engine._fail(why)

    def remember_seed(self,index):
        trellis=self.engine._trellis
        if trellis is None or trellis.rate not in TCM_BITS:return
        seed=decoder_seed(trellis)
        if seed is not None:self.seed_history.append((index,seed))

    def patience(self):
        """How long an exchange may take, in samples: the far end's E comes a round trip after our offer has begun, and a
        few words later; lost audio can cost as much again."""
        m=self.engine
        if not self.asked:return 10*m.fs
        return 2*(m._round_trip_samples() or m.fs)+2*m.fs

    def control_symbol(self,yr):
        try:
            events=self.control.feed(yr)
        except ValueError as exc:
            self.give_up('V32 invalid rate control: '+str(exc))
            return
        for event in events:
            if event['type']=='offer':
                if self.tx is None:
                    m=self.engine
                    if not event['rate']:               # a call at a speed that may fail, rather than none
                        self.offer=tuple(m._configured_rates)
                        self.control.local_word=rate_word(*self.offer);self.control.choose()
                    self.tx=RateChangeTx(self.role,self.offer,max(self.offer),
                                         initiator=False,peer_word=event['word'])
                    m.tx.start_rate_change(self.tx)
                else:self.tx.accept_peer_offer(event['word'])
            elif event['type']=='e':
                if not event['rate']:
                    self.mode='cleardown';return
                self.data=RateDataReader(self.control,prior_seed=self.prior_seed)
                m=self.engine;m._trellis=self.data.trellis;m._desc=self.data.descrambler
                m._rate=event['rate'];m._prev_quad=self.data.previous
                m._dd_points=(POINTS if event['rate']==4800 else ZTAB4 if event['rate']==7200
                              else list(V32_TCM[event['rate']].values()))
                self.mode='newdata'

    def poll(self):
        if not self.active:return
        m=self.engine
        if m._t-self.started>self.patience():
            self.give_up('V32 rate-change timeout');return
        if (self.asked and self.mode=='control' and self.control.peer_word is None
                and self.current_index-self.preamble_end>self.OFFER):
            self.give_up('V32 rate-change offer not readable');return
        data_symbol=getattr(m.tx,'rate_change_data_symbol',None)
        if (self.rx_ready and self.tx is not None and self.tx.tx_completed and data_symbol is not None
                and m.tx._n*m.tx._g_sample>=data_symbol*m.tx._g_symbol):
            m.bit_rate=self.data.rate;m.set_v42_rate(m.bit_rate)
            self.events[-1].update(status='complete',rate=m.bit_rate,completed_sample=m._t)
            self.events[-1].update(rx_convention=self.data.convention,
                                   rx_convention_scores=self.data.convention_scores)
            self.active=False;self.mode='data';self.tx=None
            self.detector=RatePreambleDetector(self.role);self.history.clear()
            self.seed_history.clear()
