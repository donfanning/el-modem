"""Notch equivalence and a Phase-2 startup work budget."""
import math
import time
import unittest
import numpy as np
import v34_echo as e


def recurrence(x):
    y=np.asarray(x,dtype=float)
    for f in e.TONES_HZ:
        w=2*math.pi*f/e.FS;r=.985
        b=-2*math.cos(w);a=-2*r*math.cos(w);a2=r*r
        g=(1+a+a2)/(2+b);out=[];x1=x2=y1=y2=0.
        for v in y:
            o=g*(v+b*x1+x2)-a*y1-a2*y2
            x2,x1,y2,y1=x1,v,y1,o;out.append(o)
        y=np.asarray(out)
    return y[e.NOTCH_WARM:]


class EchoLatencyTests(unittest.TestCase):
    def test_fft_notch_preserves_zero_state_and_boundary_transients(self):
        rng=np.random.default_rng(74)
        for n in (0,50,400,401,1600,24000):
            x=rng.normal(0,3000,n)
            if n:x[0]=30000;x[-1]=-30000
            np.testing.assert_allclose(e._notch(x),recurrence(x),atol=2e-8,rtol=1e-11)

    def test_filter_work_uses_small_fraction_of_shortest_info_reply_window(self):
        # V.34 11.2.2.1.6: minimum INFO1a wait is 700ms (plus RTT).
        # Reserve at most a tenth of that for filtering a 3-second history.
        x=np.random.default_rng(8).normal(0,3000,24000)
        start=time.perf_counter();e._notch(x)
        self.assertLess(time.perf_counter()-start,.700/10)

    def test_cooperative_fit_matches_sync_and_yields_per_delay_candidate(self):
        from test_v34_echo import scenario
        tx,rx,_,_,l1,step,end,off=scenario(701,14)
        models=[];steps=[]
        for cooperative in (False,True):
            model=e.FarEchoCanceller();model.push_tx(tx);model.process(rx,off)
            hint=701+off+120
            args=(step+hint-2080,end+701+off,hint-800,hint+800)
            kw=dict(tx_span=(l1,end),event_tx=step)
            if cooperative:
                work=model.train_steps(*args,**kw)
                while True:
                    try:steps.append(next(work))
                    except StopIteration as done:
                        info=done.value;break
            else:info=model.train(*args,**kw)
            models.append((info,model.w.copy()))
        self.assertEqual(models[0][0],models[1][0])
        np.testing.assert_array_equal(models[0][1],models[1][1])
        self.assertEqual(sum(s['step']=='coarse-delay' for s in steps),101)      # -800..800 by 16
        self.assertGreater(sum(s['step']=='fine-delay' for s in steps),0)
        self.assertIn('receive-notch',[s['step'] for s in steps])

    def stopped_after(self,count):
        from test_v34_echo import scenario
        tx,rx,_,_,l1,step,end,off=scenario(701,14)
        model=e.FarEchoCanceller();model.push_tx(tx);model.process(rx,off)
        hint=701+off+120
        progress=[]
        work=model.train_steps(step+hint-2080,end+701+off,hint-800,hint+800,tx_span=(l1,end),event_tx=step,
            should_stop=lambda:sum(p['step']=='coarse-delay' for p in progress)>=count)
        while True:
            try:progress.append(next(work))
            except StopIteration as done:return model,progress,done.value

    def test_a_search_stopped_before_the_echo_leaves_the_canceller_off(self):
        model,progress,result=self.stopped_after(1)
        self.assertEqual(sum(p['step']=='coarse-delay' for p in progress),1)
        self.assertFalse(any(p['step']=='fine-delay' for p in progress))
        self.assertIn('erle_db',result)
        self.assertFalse(model.enabled,result)          # one delay tried: it fits the tones, not the step
        self.assertIn('why',result)
        self.assertEqual(result['stopped'],'out of time')

    def test_a_search_stopped_short_of_the_echo_never_enables_wherever_it_stops(self):
        for count in (2,10,25,40):
            with self.subTest(count=count):
                model,_,result=self.stopped_after(count)
                self.assertFalse(model.enabled,result)

    def test_a_search_stopped_past_the_echo_keeps_the_delay_it_found(self):
        model,progress,result=self.stopped_after(60)   # the echo is the 43rd
        self.assertEqual(sum(p['step']=='coarse-delay' for p in progress),60)
        self.assertTrue(model.enabled,result)
        self.assertLessEqual(abs(result['delay']-(701+37)),16,result)
