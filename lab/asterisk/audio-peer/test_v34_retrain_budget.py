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
        caller._fail = lambda why: failed.append(why)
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
