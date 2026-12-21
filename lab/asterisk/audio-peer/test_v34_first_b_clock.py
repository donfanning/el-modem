"""First B uses the media clock, including distinct origins and real interleavings."""
import json
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import v34_call as call

# Generated states: how far into a 160-sample receive chunk the far end's reversal falls, and where our
# next transmit chunk starts on the media clock (ms after that reversal). The last start leaves a full
# chunk already sent when the reversal is found, so the 40 ms instant has passed for that order only.
CASES = tuple((8000 + phase, 8160, 8640 + 160 * k, start_ms)
              for k, start_ms in enumerate((-2.0, 4.0, 10.0, 16.0))
              for phase in (5, 45, 85, 125)) + ((8085, 8160, 9280, 24.0),)


def caller_at(tx=10000,rx=8000):
    c=call.V34Caller();c.t=tx;c.rx_t=rx;c.stage='info0_ack';c.info0a={}
    c._actions=[];c._src=call.ToneSrc(1200,c.amp)
    c.records=[];c._v34_event_sink=c.records.append
    return c


class FirstBClockTests(unittest.TestCase):
    def test_distinct_origins_and_actual_emission_drive_rtd(self):
        c=caller_at();c.set_rx_media_deadline(10.0);c.set_tx_media_deadline(10.01)
        c._schedule_first_b(7900)
        self.assertEqual(c.b_reversal_t,10140)
        c.tx(221)
        self.assertAlmostEqual(c._first_b_emitted_media,10.0275)
        self.assertEqual(c._b_reversal_rx,8220)
        # A newer RX anchor changes sample mapping but not elapsed media time.
        c.rx_t=10000;c.set_rx_media_deadline(10.15)
        c.a_reversals=[7900,9900]
        with patch.object(c,'_probing'):
            c._step()
        self.assertEqual(c.rtd_samples,560)
        emitted=[r['details'] for r in c.records if r['event']=='first-b-turnaround' and r['details']['status']=='emitted'][0]
        self.assertAlmostEqual(emitted['turnaround_ms'],40)

    def test_late_clamp_is_explicit_and_preserves_80_sample_tail(self):
        c=caller_at();c.set_rx_media_deadline(10);c.set_tx_media_deadline(10.1)
        c._schedule_first_b(7900)
        self.assertEqual(c.b_reversal_t,10000)
        wave=c.tx(120)
        self.assertTrue(np.any(wave[:80]))
        np.testing.assert_array_equal(wave[80:],0)
        emitted=[r['details'] for r in c.records if r['event']=='first-b-turnaround' and r['details']['status']=='emitted'][0]
        self.assertEqual(emitted['desired_tx_sample'],9420)
        self.assertEqual(emitted['emitted_tx_sample'],10000)
        self.assertEqual(emitted['shortfall_samples'],580)
        self.assertAlmostEqual(emitted['turnaround_ms'],112.5)

    def test_missing_anchors_are_reported_not_assumed_equal(self):
        for rx_anchor,tx_anchor in ((False,False),(True,False),(False,True)):
            c=caller_at(2000,1000)
            if rx_anchor:c.set_rx_media_deadline(10)
            if tx_anchor:c.set_tx_media_deadline(10)
            c._schedule_first_b(980)
            self.assertEqual(c.b_reversal_t,2300)
            self.assertTrue(any('timing fallback' in s for _,s in c.events))
            c.tx(400)
            e=[r['details'] for r in c.records if r['event']=='first-b-turnaround'][-1]
            self.assertEqual(e['mode'],'sample-fallback')
            self.assertIsNone(e['emitted_media_time'])

    def test_generated_states_in_deterministic_duplex_both_thread_orders(self):
        exact=late=0
        for a,rx,t,start_ms in CASES:
            for tx_first in (False,True):
                with self.subTest(a=a,tx_first=tx_first):
                    c=caller_at(t,rx-160)
                    # Received A is media time zero; the TX origin is independent of it.
                    tx_time=start_ms/1000
                    c.set_rx_media_deadline((rx-160-a)/8000)
                    c.set_tx_media_deadline(tx_time)
                    ready=threading.Event();release=threading.Event()
                    def receive_step():
                        ready.set();release.wait();c._schedule_first_b(a)
                    c._step=receive_step
                    thread=threading.Thread(target=lambda:c.rx(np.zeros(160)))
                    thread.start();self.assertTrue(ready.wait(2))
                    before=[]
                    if tx_first:before.extend(c.tx(160))
                    release.set();thread.join(2);self.assertFalse(thread.is_alive())
                    before.extend(c.tx(max(0,c.b_reversal_t-c.t)+160))
                    wave=np.asarray(before)
                    # Measure the waveform's sustained-silence edge,
                    # independent of event labels.
                    zero=wave==0;edges=np.diff(np.r_[False,zero,False].astype(int))
                    ends=[int(s) for s,e in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if e-s>=32]
                    self.assertEqual(len(ends),1)
                    emitted=tx_time+(ends[0]-80)/8000
                    event=[r['details'] for r in c.records if r['event']=='first-b-turnaround'][-1]
                    if event['shortfall_samples']:
                        late+=1
                        self.assertLessEqual(abs(emitted-.04),.020+1/8000)
                    else:
                        exact+=1
                        self.assertLessEqual(abs(emitted-.04),1/8000+1e-9)
        self.assertEqual((exact,late),(2*len(CASES)-1,1))

    def test_wrapper_forwards_first_b_without_enabling_later_optional_timing(self):
        from v34_modem import V34Modem
        with patch.dict('os.environ',{'V34_RTP_MEDIA_TIMING':'0'}):
            m=V34Modem(with_v8=False)
            m.set_tx_media_deadline(10);m.tx_samples(160)
            self.assertIsNotNone(m.caller._tx_media_anchor)
            self.assertTrue(m.caller._first_b_only_media_timing)

    def test_chain_discards_v8_rx_anchor_and_forwards_current_chunk(self):
        from autochain import V8Chain
        c=V8Chain(True)
        with patch.object(c,'_feed_pcm_negotiating',return_value=b''):
            c.set_rx_media_deadline(10);c.feed_pcm(bytes(320))
        engine=SimpleNamespace(feed_pcm=lambda p:b'',rx=[],set_rx_media_deadline=lambda d:engine.rx.append(d),
                               tx_samples=lambda n:[0]*n,tx=[],set_tx_media_deadline=lambda d:engine.tx.append(d),events=[])
        c.engine=engine;c.kind='v34'
        c.feed_pcm(bytes(320));self.assertEqual(engine.rx,[])
        c.set_rx_media_deadline(20);c.feed_pcm(bytes(320));self.assertEqual(engine.rx,[20])
        c.set_tx_media_deadline(30);c.tx_samples(160);self.assertEqual(engine.tx,[30])
