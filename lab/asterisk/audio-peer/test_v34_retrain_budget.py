"""Successive unstable retrains remain bounded; proven delivery renews them."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from v34_retrain_budget import RetrainBudget, observe
from v34_modem import V34Modem
from v34_answer_modem import V34AnswerModem


class BudgetTests(unittest.TestCase):
    class RetrainCore:
        def __init__(self):
            self.info0c = {}
            self.started = 0

        def begin_retrain(self, *_args):
            self.started += 1

        def respond_to_retrain(self, *_args):
            self.started += 1

    def test_v34_retrain_lifecycle_counts_accepted_local_and_peer_starts(self):
        caller = V34Modem.__new__(V34Modem)
        caller._retrains = 0
        caller._retrain_counts = dict(local_started=0, peer_started=0,
                                      automatic_started=0, completed=0, failed=0)
        caller._retrain_budget = RetrainBudget()
        caller._retraining = False
        caller._t = 0
        caller.fs = 8000
        caller.state = 'data'
        caller.events = []
        caller._ev = lambda _text: None
        core = self.RetrainCore()
        caller._new_caller = lambda: core
        caller.request_retrain()
        self.assertEqual(caller.retrain_stats['local_started'], 1)
        self.assertEqual(caller.retrain_stats['attempts'], 1)

        caller._retraining = False
        caller._answerer_retrain()
        self.assertEqual(caller.retrain_stats['peer_started'], 1)
        self.assertEqual(caller.retrain_stats['attempts'], 2)

        automatic = V34Modem.__new__(V34Modem)
        automatic._retrains = 0
        automatic._retrain_counts = dict(local_started=0, peer_started=0,
                                         automatic_started=0, completed=0, failed=0)
        automatic._retrain_budget = RetrainBudget()
        automatic._retraining = False
        automatic._t = 0
        automatic.fs = 8000
        automatic.state = 'data'
        automatic.events = []
        automatic._ev = lambda _text: None
        auto_core = self.RetrainCore()
        automatic._new_caller = lambda: auto_core
        with patch.dict('os.environ', {'V34_FREEZE_RETRAIN': '1'}):
            automatic._carrier_stream_lost()
        self.assertEqual(automatic.retrain_stats['automatic_started'], 1)

        answerer = V34AnswerModem.__new__(V34AnswerModem)
        answerer._retrains = 0
        answerer._retrain_counts = dict(local_started=0, peer_started=0,
                                       automatic_started=0, completed=0, failed=0)
        answerer._retrain_budget = RetrainBudget()
        answerer._retraining = False
        answerer._t = 0
        answerer.fs = 8000
        answerer.state = 'data'
        answerer.events = []
        answerer._ev = lambda _text: None
        answerer.answerer = self.RetrainCore()
        answerer._new_answerer = lambda: self.RetrainCore()
        answerer.request_retrain()
        self.assertEqual(answerer.retrain_stats['local_started'], 1)

    def tick(self, b, core, **kw):
        args=dict(core=core,samples=8000,fs=8000,healthy=True,delivered=128,bad_frames=0)
        args.update(kw)
        return b.observe(**args)

    def test_third_attempt_without_recovery_rejected(self):
        b=RetrainBudget()
        self.assertTrue(b.take());self.assertTrue(b.take());self.assertFalse(b.take())
        self.assertEqual(b.report()['total'],2)

    def _spent_caller(self, since_done_seconds):
        caller = V34Modem.__new__(V34Modem)
        caller._retrains = 2
        caller._retrain_counts = dict(local_started=0, peer_started=2, automatic_started=0, completed=2, failed=0)
        caller._retrain_budget = RetrainBudget()
        caller._retrain_budget.take(); caller._retrain_budget.take()
        caller._retraining = False
        caller.fs = 8000
        caller._t = 100 * 8000
        caller._retrain_done_t = caller._t - int(since_done_seconds * 8000)
        caller.state = 'data'
        caller.events = []
        caller._ev = lambda text: caller.events.append(text)
        failed = []
        caller._fail = lambda why, kind=None: failed.append(why)
        core = self.RetrainCore()
        caller._new_caller = lambda: core
        return caller, core, failed

    def test_a_peer_retrain_after_stable_data_is_answered_with_the_budget_spent(self):
        # live Astound: three retrains it started, each completing, and we ended the call on the third
        caller, core, failed = self._spent_caller(23.0)
        caller._answerer_retrain()
        self.assertEqual(failed, [])
        self.assertEqual(core.started, 1)
        self.assertTrue(caller._retraining)

    def test_a_peer_retrain_loop_without_stable_data_still_ends_the_call(self):
        caller, core, failed = self._spent_caller(4.0)
        caller._answerer_retrain()
        self.assertEqual(len(failed), 1)
        self.assertEqual(core.started, 0)

    def test_the_answer_side_applies_the_same_rule(self):
        answer = V34AnswerModem.__new__(V34AnswerModem)
        answer._retrain_budget = RetrainBudget(); answer._retrain_budget.take(); answer._retrain_budget.take()
        answer.fs, answer._t, answer._retraining = 8000, 100 * 8000, False
        answer._retrain_done_t = answer._t - 23 * 8000
        self.assertTrue(answer._peer_retrain_after_stable_data())
        answer._retrain_done_t = answer._t - 4 * 8000
        self.assertFalse(answer._peer_retrain_after_stable_data())

    def test_only_sustained_validated_delivery_renews(self):
        b=RetrainBudget();core=object();b.take();b.take()
        for _ in range(9):self.assertFalse(self.tick(b,core))
        self.assertFalse(b.take())
        self.assertTrue(self.tick(b,core))
        self.assertTrue(b.take())
        self.assertEqual((b.used,b.total,b.rearms),(1,3,1))

    def test_idle_or_brief_payload_alone_does_not_renew(self):
        for delivered,samples in ((0,8000),(1024,160)):
            b=RetrainBudget();b.take();b.take();core=object()
            for _ in range(11):self.assertFalse(self.tick(b,core,delivered=delivered,samples=samples))
            self.assertFalse(b.take())

    def test_early_payload_then_silent_loss_cannot_replenish_budget(self):
        b=RetrainBudget();b.take();b.take();core=object()
        self.assertFalse(self.tick(b,core,delivered=1024))
        for _ in range(9):self.assertFalse(self.tick(b,core,delivered=0))
        self.assertFalse(b.take())
        for _ in range(9):self.assertFalse(self.tick(b,core))
        self.assertTrue(self.tick(b,core))
        self.assertTrue(b.take())

    def test_bad_frame_hold_and_new_receive_epoch_break_stability(self):
        for defect in ('bad','held','epoch'):
            b=RetrainBudget();b.take();b.take();core=object()
            for _ in range(9):self.tick(b,core)
            if defect=='bad':self.assertFalse(self.tick(b,core,bad_frames=1))
            if defect=='held':self.assertFalse(self.tick(b,core,healthy=False))
            if defect=='epoch':self.assertFalse(self.tick(b,object()))
            self.assertFalse(b.take())

    def modem(self):
        core=NS(stage='data',_rx_state={},rx_qualification=dict(standard_qualification=True,bit_errors=0))
        m=NS(connected=True,_retraining=False,fs=8000,v42_mode='lapm',
             _v42=NS(state='lapm',stats=dict(hdlc_bad=0)),_retrain_budget=RetrainBudget(),_ev=lambda text:None)
        m._retrain_budget.enter_data()               # past start-up: these are about the data allowance
        m._retrain_budget.take();m._retrain_budget.take()
        return m,core

    def test_engine_evidence_rejects_raw_bad_b1_pending_exchange_and_concealment(self):
        for defect in ('raw','b1','exchange','concealed','held','retraining','lost','unlocked'):
            m,c=self.modem()
            if defect=='raw':m.v42_mode='off'
            elif defect=='b1':c.rx_qualification['bit_errors']=1
            elif defect=='exchange':c._connected_rate=NS(exchange=object())
            elif defect=='held':c._p4rcv=NS(eq=NS(_input_guard=NS(holding=True)))
            elif defect=='retraining':m._retraining=True
            elif defect=='lost':c.lost_too_long=True
            elif defect=='unlocked':c._rx_state=None
            for _ in range(11):observe(m,c,8000,b'x'*128,concealed=defect=='concealed')
            self.assertFalse(m._retrain_budget.take(),defect)

    def test_engine_valid_delivery_renews_and_replacement_clears_progress(self):
        m,c=self.modem()
        for _ in range(9):observe(m,c,8000,b'x'*128)
        c._rx_state={}
        observe(m,c,8000,b'x'*128)
        self.assertFalse(m._retrain_budget.take())
        for _ in range(9):observe(m,c,8000,b'x'*128)
        self.assertTrue(m._retrain_budget.take())

    def line(self, startup=0, data=0):
        """A connected modem whose LAPM receiver is a real HDLC decoder, with retrains already taken."""
        from v42_lapm import _Hdlc
        m,c=self.modem()
        m._retrain_budget=RetrainBudget()
        for _ in range(startup):m._retrain_budget.take()
        if data:
            m._retrain_budget.enter_data()
            for _ in range(data):m._retrain_budget.take()
        m._v42=NS(state='lapm',stats=dict(hdlc_bad=0,hdlc_good=0),_hdlc=_Hdlc())
        return m,c

    FLAGS = [0,1,1,1,1,1,1,0]*30             # 20 ms of an idle 12000 bit/s peer

    def hear(self, m, c, seconds, bits=None, every=None, delivered=b''):
        for k in range(int(seconds*50)):
            for bit in (self.FLAGS if bits is None else bits(k)):m._v42._hdlc.push(int(bit))
            if every:every(k)
            observe(m,c,160,delivered)

    def test_data_mode_starts_with_its_own_allowance_once(self):
        m,c=self.line(startup=2)
        self.assertFalse(m._retrain_budget.take())
        self.hear(m,c,.02)
        self.assertEqual(m._retrain_budget.report()['startup_used'],2)
        self.assertTrue(m._retrain_budget.take());self.assertTrue(m._retrain_budget.take())
        for _ in range(5):                                        # five reconnects, none of them stable
            c._rx_state={}
            self.hear(m,c,4.)
            self.assertFalse(m._retrain_budget.take())
        self.assertEqual(m._retrain_budget.report()['total'],4)

    def test_start_up_without_a_qualified_lapm_link_stays_start_up(self):
        for defect in ('raw','b1','retraining'):
            m,c=self.line(startup=2)
            if defect=='raw':m.v42_mode='off'
            elif defect=='b1':c.rx_qualification['bit_errors']=1
            else:m._retraining=True
            self.hear(m,c,12.,delivered=b'x'*128)
            self.assertIsNone(m._retrain_budget.report()['startup_used'],defect)
            self.assertFalse(m._retrain_budget.take(),defect)

    def test_an_engine_that_never_enters_data_keeps_one_allowance(self):
        b=RetrainBudget();b.take();b.take();core=object()
        for _ in range(9):self.tick(b,core)
        self.assertFalse(b.take())

    def test_an_idle_peer_in_clean_flags_renews(self):
        m,c=self.line(data=2)
        self.hear(m,c,9.9)
        self.assertFalse(m._retrain_budget.take())
        self.hear(m,c,.2)
        self.assertTrue(m._retrain_budget.take())

    def test_silence_noise_marks_and_time_do_not_renew(self):
        import random
        rng=random.Random(5)
        for name,bits in (('silence',lambda k:()),('marks',lambda k:[1]*240),('zeros',lambda k:[0]*240),
                          ('noise',lambda k:[rng.getrandbits(1) for _ in range(240)]),
                          ('flags that stop',lambda k:self.FLAGS if k<100 else [1]*240)):
            m,c=self.line(data=2)
            self.hear(m,c,15.,bits)
            self.assertFalse(m._retrain_budget.take(),name)

    def test_damaged_polls_between_clean_flags_do_not_renew(self):
        m,c=self.line(data=2)
        def poll(k):
            if k%200==199:m._v42.stats['hdlc_bad']+=1             # one every 4 s
        self.hear(m,c,40.,every=poll)
        self.assertFalse(m._retrain_budget.take())
        self.hear(m,c,10.1)
        self.assertTrue(m._retrain_budget.take())

    def test_an_echo_hold_or_exchange_in_idle_flags_does_not_count(self):
        for defect in ('exchange','held'):
            m,c=self.line(data=2)
            def trouble(k):
                on=k%400==399
                c._connected_rate=NS(exchange=object() if on and defect=='exchange' else None)
                c._freeze_held=on and defect=='held'
            self.hear(m,c,30.,every=trouble)
            self.assertFalse(m._retrain_budget.take(),defect)

    def test_either_start_convention_live_calls_accept_enters_and_renews(self):
        import test_v34_b1_conventions as conventions
        for rotation in range(4):
            ready,engine,_,_=conventions.run(rotation,conventions.rx.SearchPolicy.dual_convention())
            self.assertTrue(ready)
            q=engine.rx_qualification
            self.assertEqual(q['standard_qualification'],rotation%2==0)          # the report itself is unchanged
            m,c=self.line(startup=2);c.rx_qualification=q
            self.hear(m,c,.02)
            self.assertEqual(m._retrain_budget.report()['startup_used'],2,rotation)
            for delivered in (b'',b'TEST'):
                m,c=self.line(data=2);c.rx_qualification=q
                self.hear(m,c,10.1,delivered=delivered)
                self.assertEqual(m._retrain_budget.report()['rearms'],1,rotation)
            # a click on the B1 of an exchange: data started all the same, and clean data proves the receiver
            m,c=self.line(data=2)
            c.rx_qualification=dict(q,bit_errors=7,qualified=False,standard_qualification=False,started_with_errors=True)
            self.hear(m,c,10.1,delivered=b'TEST')
            self.assertEqual(m._retrain_budget.report()['rearms'],1,rotation)
            for defect in (dict(bit_errors=1),dict(qualified=False),dict(convention_policy='standard-diagnostic'),
                           dict(boundary_offset=3),dict(normative_rate=31200),dict(normative_rate=None),
                           dict(differential_convention=None)):
                bad=dict(q,standard_qualification=False,**defect) if 'bit_errors' not in defect else dict(q,**defect)
                m,c=self.line(startup=2);c.rx_qualification=bad
                self.hear(m,c,12.,delivered=b'TEST')
                self.assertIsNone(m._retrain_budget.report()['startup_used'],(rotation,defect))
                self.assertFalse(m._retrain_budget.take())

    def gap(self, m, c, blocks=5):
        """Audio the network lost: the DCE's concealment, which the HDLC receiver hears as no flags."""
        for _ in range(blocks):
            for bit in [1]*240:m._v42._hdlc.push(bit)
            observe(m,c,160,b'',concealed=True)

    def test_lost_audio_pauses_the_count_and_the_frame_it_damaged_is_forgiven(self):
        # Level 29 from nibbler (2026-12-16): concealed gaps every few seconds, each restarting the count, so two
        # minutes of clean data never renewed. The receiver rode through every gap without a retrain.
        m,c=self.line(data=2);m.rx_bit_rate=12000
        def damaged(k):
            if k==0:m._v42.stats['hdlc_bad']+=1                     # the frame the gap cut closes as the flags resume
        self.hear(m,c,6.)
        self.gap(m,c)
        self.hear(m,c,3.9,every=damaged)
        self.assertFalse(m._retrain_budget.take())
        self.hear(m,c,.3)
        self.assertTrue(m._retrain_budget.take())
        report=m._retrain_budget.report()
        self.assertEqual(report['paused_samples'],800)
        self.assertNotIn('bad frame',report['clean_restarts'])

    def test_a_gap_every_three_seconds_no_longer_keeps_the_allowance_spent(self):
        m,c=self.line(data=2);m.rx_bit_rate=12000
        for _ in range(4):
            self.hear(m,c,3.)
            self.gap(m,c,3)
        self.assertTrue(m._retrain_budget.take())

    def test_a_damaged_frame_away_from_any_gap_still_restarts(self):
        m,c=self.line(data=2);m.rx_bit_rate=12000
        def damaged(k):
            if k==50:m._v42.stats['hdlc_bad']+=1                    # a second of clean flags later: the line's
        self.hear(m,c,6.)
        self.gap(m,c)
        self.hear(m,c,4.5,every=damaged)
        self.assertFalse(m._retrain_budget.take())
        self.assertEqual(m._retrain_budget.report()['clean_restarts'].get('bad frame'),1)

    def test_frames_damaged_until_the_receiver_recovers_are_the_gap_s(self):
        # The cut frame closes after the receiver's own decoding delay, later than the gap: until a valid frame or a
        # flag run shows the receiver back, a bad frame is the gap's; a receiver that never recovers earns nothing.
        m,c=self.line(data=2);m.rx_bit_rate=12000
        self.hear(m,c,6.)
        self.gap(m,c)
        for _ in range(3):
            for bit in [1]*240:m._v42._hdlc.push(bit)
            m._v42.stats['hdlc_bad']+=1
            observe(m,c,160,b'')
        self.hear(m,c,4.)
        self.assertTrue(m._retrain_budget.take())
        m,c=self.line(data=2);m.rx_bit_rate=12000
        self.hear(m,c,6.)
        self.gap(m,c)
        self.hear(m,c,10.,bits=lambda k:[1]*240)
        self.assertFalse(m._retrain_budget.take())

    def test_lost_audio_with_another_fault_still_restarts(self):
        m,c=self.line(data=2);m.rx_bit_rate=12000
        self.hear(m,c,6.)
        c._freeze_held=True
        self.gap(m,c)
        c._freeze_held=False
        self.hear(m,c,4.5)
        self.assertFalse(m._retrain_budget.take())
        self.assertEqual(m._retrain_budget.report()['clean_restarts'].get('concealed audio'),1)

    def test_a_guard_hold_after_a_gap_still_restarts(self):
        m,c=self.line(data=2);m.rx_bit_rate=12000
        self.hear(m,c,6.)
        self.gap(m,c)
        c._p4rcv=NS(eq=NS(_input_guard=NS(holding=True)))
        self.hear(m,c,.06)
        c._p4rcv=NS(eq=NS(_input_guard=NS(holding=False)))
        self.hear(m,c,4.)
        self.assertFalse(m._retrain_budget.take())
        self.assertEqual(m._retrain_budget.report()['clean_restarts'].get('input power hold'),1)

    def test_no_renewal_across_a_gap_before_the_receiver_recovers(self):
        # Review 12-18: 9.98 s clean, a gap, then a block with no evidence renewed with the gap still unexplained.
        m,c=self.line(data=2);m.rx_bit_rate=12000
        self.hear(m,c,9.98)
        self.gap(m,c,blocks=1)
        observe(m,c,160,b'')
        b=m._retrain_budget
        self.assertEqual((b.rearms,b.used),(0,2))
        self.hear(m,c,.04)
        self.assertEqual(b.rearms,1)

    def test_a_receiver_silent_after_a_gap_restarts_after_a_second(self):
        m,c=self.line(data=2);m.rx_bit_rate=12000
        self.hear(m,c,6.)
        self.gap(m,c)
        self.hear(m,c,1.1,bits=lambda k:[1]*240)
        self.assertEqual(m._retrain_budget.report()['clean_restarts'].get('no recovery after lost audio'),1)
        self.hear(m,c,4.)
        self.assertFalse(m._retrain_budget.take())

    def test_recovery_needs_proof_from_a_block_after_decisions_pass_the_gap(self):
        b=RetrainBudget();b.enter_data();b.take();b.take();core=object()
        tick=lambda **kw:b.observe(core=core,samples=160,fs=8000,healthy=True,delivered=0,bad_frames=0,**kw)
        for _ in range(500):tick(proven=50)
        tick(gap=True,gap_end=81000)
        tick(proven=50,decided=80600)                            # flags heard before the gap, still coming out
        self.assertTrue(b._after_gap)
        tick(proven=50,decided=81010)                            # this block reaches the gap's end
        self.assertTrue(b._after_gap)
        tick(proven=50,decided=81170)                            # proof from after it
        self.assertFalse(b._after_gap)
        tick(gap=True,gap_end=81500)
        self.assertFalse(b._past_gap)
        b.take()
        self.assertEqual((b._after_gap,b._gap_end),(False,None))
