"""Clause-level checks with scripted peers, not our other modem as oracle."""
import itertools
import unittest
from unittest.mock import patch
import numpy as np
import v34_ans
import v34_call
import v34_data as vd
import v34_mp
import v34_negotiation as vn
import v34_rate_select
from v34_preemphasis import PreEmphasis
from v34_preemphasis_coefficients import COEFFICIENTS
from v34_tx import SYMBOL_RATES, CARRIERS

class DuplexTests(unittest.TestCase):
    def test_answerer_initiates_then_answers_b_after_40ms(self):
        a=v34_ans.V34Answerer(); a.info0c={}; a.stage='toneA'
        a._src=v34_ans.ToneASrc(a.amp)
        a.t,a.rx_t=900,1900
        a._t_a=a.t-a._first_a_reversal_samples()      # 11.2.1.2.3 minimum is 50 ms; we hold two INFO0 frames
        with patch.object(a.tone_b,'steady_for',return_value=True): a._step()
        self.assertEqual(a.stage,'wait_first_b')
        a.t,a.rx_t=1300,2300; a.tone_b.reversals=[2280]; a._step()
        self.assertEqual(a.rtd_samples,60)
        self.assertEqual(a._actions[0][0],1600)
        a.tx(301); self.assertEqual(a._actions[0][0],1680)

    def test_cessation_is_not_a_phase_reversal(self):
        tr=v34_ans.ToneTracker(1200); t=np.arange(800)/8000
        tr.feed(np.concatenate((1000*np.cos(2*np.pi*1200*t),np.zeros(160))))
        self.assertEqual(tr.reversals,[])

    def test_caller_requires_second_a_for_ranging(self):
        c=v34_call.V34Caller(); c.stage='b_done'; c.t=c.rx_t=1000
        c._b_reversal_rx=900; c.a_reversals=[500]; c._step()
        self.assertEqual(c.stage,'b_done')
        c.a_reversals.append(1300)
        with patch.object(c,'_probing'): c._step()
        self.assertEqual(c.rtd_samples,80)

class NegotiationTests(unittest.TestCase):
    def test_configured_minimum_excludes_lower_mp_rates(self):
        local = vn.offer(33600, minimum=9600)
        negotiated = vn.resolve(local, vn.offer(33600), 'call', SYMBOL_RATES[5], SYMBOL_RATES[5])
        self.assertGreaterEqual(negotiated.tx.rate, 9600)
        self.assertGreaterEqual(negotiated.rx.rate, 9600)
        with self.assertRaisesRegex(ValueError, 'no common V.34 rate'):
            vn.resolve(local, vn.offer(7200), 'call', SYMBOL_RATES[5], SYMBOL_RATES[5])

    def test_every_min_max_pair_reaches_both_production_mp_offers(self):
        for minimum_index in range(1, 15):
            for maximum_index in range(minimum_index, 15):
                expected_mask = ((1 << maximum_index) - 1) ^ ((1 << (minimum_index - 1)) - 1)
                for cls in (v34_call.V34Caller, v34_ans.V34Answerer):
                    modem = cls(data_rate=maximum_index * 2400,
                                min_data_rate=minimum_index * 2400)
                    mp = v34_mp.parse_mp(v34_mp.build_mp(1, **modem._local_mp))
                    self.assertEqual(mp['max_c2a'], maximum_index)
                    self.assertEqual(mp['max_a2c'], maximum_index)
                    self.assertEqual(mp['mask'], expected_mask)

    def test_no_offer_is_higher_than_its_symbol_rate_carries(self):
        # Table 8, written out. ENiAC and Neo-Vintage hung up on 33600 at 3200 baud and on 26400 at 2400.
        table = (21600, 26400, 26400, 28800, 31200, 33600)
        for index, top in enumerate(table):
            baud = SYMBOL_RATES[index]
            self.assertEqual([r for r in range(2400, 33601, 2400) if vn.supported(r, baud) and r > top], [])
            self.assertTrue(vn.supported(top, baud))
            sent = vn.at_symbol_rates(vn.offer(33600), baud, SYMBOL_RATES[5])
            self.assertEqual((sent['max_c2a'], sent['max_a2c'], sent['mask']), (top // 2400, 14, 0x3fff))
            sent = vn.at_symbol_rates(vn.offer(33600), baud, baud)
            self.assertEqual((sent['max_c2a'], sent['max_a2c'], sent['mask']),
                             (top // 2400, top // 2400, (1 << top // 2400) - 1))
        low = vn.offer(9600)
        self.assertEqual(vn.at_symbol_rates(low, SYMBOL_RATES[4], SYMBOL_RATES[4]), low)
        # 2400 bit/s exists at 2400 baud only: an offer of nothing else is none at the other symbol rates
        self.assertEqual(vn.at_symbol_rates(vn.offer(2400), SYMBOL_RATES[0], SYMBOL_RATES[0])['max_a2c'], 1)
        for index in range(1, 6):
            with self.assertRaises(ValueError):
                vn.at_symbol_rates(vn.offer(2400), SYMBOL_RATES[index], SYMBOL_RATES[index])

    def test_limits_leave_only_the_symbol_rates_that_have_them(self):
        for minimum, maximum, expected in ((2400, 33600, None), (33600, 33600, [3429]), (31200, 33600, [3200, 3429]),
                                           (2400, 2400, [2400]), (24000, 26400, [2743, 2800, 3000, 3200, 3429])):
            for cls in (v34_call.V34Caller, v34_ans.V34Answerer):
                self.assertEqual(cls(data_rate=maximum, min_data_rate=minimum).symbol_rates, expected)

    def test_what_goes_out_is_what_we_negotiate_with(self):
        # A line that measures less than the slowest rate there is, or that we are limited to: tried at that one. Both
        # ends then agree on a rate; one that went by its own reading would retrain while the other went on.
        for least, minimum, measured, expected in ((3200, 2400, 1, 2), (2400, 2400, 1, 1), (3429, 28800, 8, 12), (3200, 2400, 7, 7)):
            nominal = (2400, 2743, 2800, 3000, 3200, 3429).index(least)
            baud = SYMBOL_RATES[nominal]
            for role, key, cls, heard in (('call', 'max_a2c', v34_call.V34Caller, 'mp_ans'), ('answer', 'max_c2a', v34_ans.V34Answerer, 'mp_call')):
                with self.subTest(baud=least, minimum=minimum, measured=measured, role=role):
                    core = cls(data_rate=33600, min_data_rate=minimum)
                    core.call_baud = core.ans_baud = baud
                    core._local_mp = v34_rate_select.cap_mp(core._local_mp, role, measured)
                    sent = vn.at_symbol_rates(vn.current_offer(core), baud, baud)
                    self.assertEqual(sent[key], expected)
                    peer = vn.at_symbol_rates(vn.offer(33600), baud, baud)
                    far = vn.resolve(peer, sent, 'answer' if role == 'call' else 'call', baud, baud)
                    setattr(core, heard, peer)
                    core._prepare_data_mode()
                    self.assertEqual((core.rx_rate, core.data_rate), (far.tx.rate, far.rx.rate))
                    self.assertEqual(core.rx_rate, expected * 2400)

    def test_no_projection_is_higher_than_its_symbol_rate_carries(self):
        for probe in ({'snr_db': 60.0}, {'tone_snr_db': {f: 60.0 for f in range(150, 3751, 150)}}):
            self.assertEqual([b['max_rate'] for b in v34_rate_select.project(probe)], [9, 11, 11, 12, 13, 14])
        # nor lower than the slowest rate there is: 2400 bit/s at 2400 baud only
        for probe in ({'snr_db': 9.0}, {'tone_snr_db': {f: 6.0 for f in range(150, 3751, 150)}}):
            self.assertEqual([b['max_rate'] for b in v34_rate_select.project(probe)], [1, 0, 0, 0, 0, 0])
        self.assertEqual(v34_rate_select.receive_cap(probe, 4), 1)        # a baud the far end takes all the same

    def test_answerer_never_takes_a_symbol_rate_the_caller_ruled_out(self):
        caller = v34_call.V34Caller(data_rate=33600, min_data_rate=33600)
        answerer = v34_ans.V34Answerer(data_rate=2400)
        answerer.probe_result = caller.probe_result = {'snr_db': 40.0}
        answerer.info1c = {'blocks': v34_rate_select.project(caller.probe_result, caller.symbol_rates)}
        answerer._send_info1a()
        self.assertEqual((answerer.stage, answerer.failure_kind), ('failed', 'unsupported-symbol-rate'))

    def test_nothing_above_28800_for_a_peer_without_1664_points(self):
        for info0, minimum, expected in (({'pts1664': 0}, 2400, 12), ({'pts1664': 0}, 31200, None), ({'pts1664': 1}, 31200, 13), ({}, 2400, 13)):
            with self.subTest(info0=info0, minimum=minimum):
                answerer = v34_ans.V34Answerer(data_rate=33600, min_data_rate=minimum)
                answerer.info0c, answerer.probe_result = info0, {'snr_db': 60.0}
                answerer.info1c = {'blocks': [dict(hi_carrier=0, preemph=0, max_rate=n) for n in (0, 0, 0, 0, 12, 0)]}
                caller = v34_call.V34Caller(data_rate=33600, min_data_rate=minimum)
                caller._peer_info0, caller.probe_result = info0, {'snr_db': 60.0}
                caller._publish_info1c(v34_rate_select.project(caller.probe_result, caller.symbol_rates))
                self.assertEqual(max(b['max_rate'] for b in caller._info1c_blocks), 14 if info0.get('pts1664', 1) else 12)
                caller.info1a = dict(sym_call=4, sym_ans=4, max_rate=12, hi_carrier=0)
                with patch.object(v34_ans.vi, 'build_info1a', wraps=v34_ans.vi.build_info1a) as sent:
                    answerer._send_info1a()
                started = caller._setup_phase3()
                if expected is None:
                    sent.assert_not_called()
                    self.assertEqual((answerer.failure_kind, started, caller.failure_kind),
                                     ('unsupported-symbol-rate', False, 'unsupported-symbol-rate'))
                    continue
                self.assertTrue(started)
                self.assertEqual(sent.call_args.kwargs['max_rate'], expected)
                for core in (caller, answerer):
                    mp = vn.at_symbol_rates(vn.current_offer(core), SYMBOL_RATES[4], SYMBOL_RATES[4])
                    self.assertEqual((mp['max_c2a'], mp['max_a2c'], mp['mask'].bit_length()), (expected,) * 3)

    def test_a_retrain_after_the_v90_fallback_remembers_the_peers_constellations(self):
        from v34_modem import V34Modem
        from v34_answer_modem import V34AnswerModem
        blocks = [dict(hi_carrier=1, preemph=0, max_rate=12)] * 6
        for info0, top in (({'pts1664': 0}, 12), ({'pts1664': 1}, 14), (None, 14)):
            with self.subTest(info0=info0):
                caller = V34Modem(data_rate=33600, with_v8=False)
                caller.begin_v90_v34_fallback(dict(sym_call=5, sym_ans=5, max_rate=12, hi_carrier=1), info0)
                for _ in range(2):                           # a second retrain replaces a core that never had an INFO0a
                    caller.caller = caller._new_caller()
                caller.caller._publish_info1c(v34_rate_select.project({'snr_db': 60.0}))
                self.assertEqual(max(b['max_rate'] for b in caller.caller._info1c_blocks), top)
                answer = V34AnswerModem(data_rate=33600, with_v8=False)
                answer.begin_v90_v34_fallback(dict(blocks=blocks), 5, peer_info0=info0)
                retained = answer.answerer.info0c
                core = answer._new_answerer()
                core.respond_to_retrain(retained)
                core.info1c, core.probe_result = dict(blocks=blocks), {'snr_db': 60.0}
                with patch.object(v34_ans.vi, 'build_info1a', wraps=v34_ans.vi.build_info1a) as sent:
                    core._send_info1a()
                self.assertEqual(sent.call_args.kwargs['max_rate'], top)

    def test_retrain_at_the_slowest_rate_keeps_a_symbol_rate_that_has_it(self):
        from v34_modem import V34Modem
        from v34_answer_modem import V34AnswerModem
        for cls, new in ((V34Modem, '_new_caller'), (V34AnswerModem, '_new_answerer')):
            modem = cls(data_rate=33600, with_v8=False)
            modem._rate_fallback_rates = (2400, 2400)
            self.assertEqual(getattr(modem, new)().symbol_rates, [2400])
            modem._rate_fallback_rates = (4800, 2400)
            self.assertIsNone(getattr(modem, new)().symbol_rates)

    def test_no_call_sends_a_rate_that_does_not_exist(self):
        # each end's limits, and what is agreed; the last two leave nothing: no MP then, and no call
        from unittest import mock
        import v34_evidence
        full = (2400, 33600)
        for caller_limits, answerer_limits, rates, agreed in (
                (full, (33600, 33600), None, 33600), (full, (2400, 2400), None, 2400), ((33600, 33600), full, None, 33600),
                (full, (33600, 33600), (3200,), None), ((33600, 33600), full, (3200,), None)):
            with self.subTest(caller=caller_limits, answerer=answerer_limits, rates=rates):
                sent = []
                caller = v34_call.V34Caller(data_rate=caller_limits[1], min_data_rate=caller_limits[0], symbol_rates=rates)
                answerer = v34_ans.V34Answerer(data_rate=answerer_limits[1], min_data_rate=answerer_limits[0], symbol_rates=rates)
                with mock.patch.object(v34_evidence, 'mp', lambda owner, bits, direction, **kw: sent.append(
                        (owner, v34_mp.parse_mp(bits))) if direction == 'tx' else None):
                    for _ in range(700):
                        c, a = caller.tx(160), answerer.tx(160)
                        caller.rx(a); answerer.rx(c)
                        if 'failed' in (caller.stage, answerer.stage) or caller.stage == answerer.stage == 'data':
                            break
                for owner, mp in sent:
                    for key, baud in (('max_c2a', owner.call_baud), ('max_a2c', owner.ans_baud)):
                        self.assertIn(mp[key], vn.rates_at(baud))
                        self.assertTrue(set(vn.rates_at(baud, mp['mask'])))
                if agreed is None:
                    self.assertEqual(sent, [])
                    self.assertIn('unsupported-symbol-rate', (getattr(caller, 'failure_kind', None), getattr(answerer, 'failure_kind', None)))
                else:
                    self.assertTrue(sent)
                    self.assertEqual((caller.data_rate, caller.rx_rate), (agreed, agreed), caller.failed_reason)

    def test_both_ends_send_what_the_symbol_rate_carries(self):
        for nominal, top in ((3200, 13), (2400, 9)):
            with self.subTest(nominal=nominal):
                caller = v34_call.V34Caller(data_rate=33600, symbol_rates=(nominal,))
                answerer = v34_ans.V34Answerer(data_rate=33600, symbol_rates=(nominal,))
                for _ in range(1000):
                    c, a = caller.tx(160), answerer.tx(160)
                    caller.rx(a); answerer.rx(c)
                    if caller.stage == answerer.stage == 'data':
                        break
                self.assertEqual(caller.stage, 'data', caller.failed_reason)
                self.assertLessEqual(caller.info1a['max_rate'], top)
                for heard in (caller.mp_ans, answerer.mp_call):
                    self.assertEqual((heard['max_c2a'], heard['max_a2c'], heard['mask']), (top, top, (1 << top) - 1))
                self.assertEqual((caller.data_rate, caller.rx_rate), (top * 2400, top * 2400))
                self.assertEqual((caller._local_mp['max_c2a'], answerer._local_mp['max_a2c']), (14, 14))  # at any of them

    def test_asymmetric_waveforms_decode_the_remote_rate(self):
        outgoing = bytes((i * 73 + 19) & 0xff for i in range(4096))
        incoming = bytes((i * 151 + 7) & 0xff for i in range(4096))
        cases = (
            ('caller-to-answerer limited', 'answer', 'max_c2a', 3, (7200, 33600), (33600, 7200)),
            ('answerer-to-caller limited', 'call', 'max_a2c', 5, (33600, 12000), (12000, 33600)),
        )
        for name, limiter, field, cap, caller_rates, answerer_rates in cases:
            with self.subTest(name=name):
                caller = v34_call.V34Caller(data_rate=33600)
                answerer = v34_ans.V34Answerer(data_rate=33600)
                owner = answerer if limiter == 'answer' else caller
                owner._local_mp[field] = cap
                sent = False
                for _ in range(1000):
                    c, a = caller.tx(160), answerer.tx(160)
                    caller.rx(a); answerer.rx(c)
                    if caller.stage == answerer.stage == 'data' and not sent:
                        caller.feed_bytes(outgoing); answerer.feed_bytes(incoming); sent = True
                    if sent and bytes(caller.rx_bytes) == incoming and bytes(answerer.rx_bytes) == outgoing:
                        break
                self.assertEqual((caller.data_rate, caller.rx_rate), caller_rates)
                self.assertEqual((answerer.data_rate, answerer.rx_rate), answerer_rates)
                self.assertTrue(sent)
                self.assertEqual(bytes(caller.rx_bytes), incoming)
                self.assertEqual(bytes(answerer.rx_bytes), outgoing)

    def resolve(self,role='call',**updates):
        return vn.resolve(vn.offer(33600),{**vn.offer(33600),**updates},role,
                          SYMBOL_RATES[5],SYMBOL_RATES[5])
    def test_asymmetric_both_roles(self):
        for role,rates in [('call',(7200,33600)),('answer',(33600,7200))]:
            n=self.resolve(role,max_c2a=3)
            self.assertEqual((n.tx.rate,n.rx.rate),rates)
    def test_symmetric_if_either_declines(self):
        n=self.resolve(asym=0,max_c2a=3)
        self.assertEqual((n.tx.rate,n.rx.rate),(7200,7200))
        local=vn.offer(33600); local['asym']=0
        self.assertFalse(vn.resolve(local,vn.offer(9600),'call',2400,2400).asymmetric)
    def test_mask_holes_and_invalid_selections(self):
        self.assertEqual(self.resolve(mask=(1<<11)|(1<<1)).tx.rate,28800)
        for fields in [dict(mask=0),dict(max_c2a=0),dict(max_a2c=15),dict(trellis=3)]:
            with self.subTest(fields=fields),self.assertRaises(ValueError): self.resolve(**fields)
    def test_all_symbol_rates_have_representable_rates(self):
        for baud in SYMBOL_RATES.values():
            self.assertTrue(any(vn.supported(n*2400,baud) for n in range(1,15)))
        self.assertFalse(vn.supported(33600,2400))

    def test_each_mp_rate_bit_resolves_at_each_symbol_rate_and_role(self):
        # The current mapper supports a contiguous rate range at each baud.
        # These explicit ceilings make mask-to-rate selection observable rather
        # than deriving the expected answer through vn.supported().
        ceilings = (9, 11, 11, 12, 13, 14)               # Table 8: 21600 ends at 2400 baud
        minimums = (1, 2, 2, 2, 2, 2)
        for symbol_index, (baud, ceiling, minimum) in enumerate(
                zip(SYMBOL_RATES.values(), ceilings, minimums)):
            for rate_index in range(1, 15):
                for role in ('call', 'answer'):
                    local = vn.offer(ceiling * 2400, minimum=minimum * 2400)
                    peer = vn.offer(ceiling * 2400, minimum=minimum * 2400)
                    local['mask'] = peer['mask'] = 1 << (rate_index - 1)
                    if minimum <= rate_index <= ceiling:
                        result = vn.resolve(local, peer, role, baud, baud)
                        self.assertEqual((result.tx.rate, result.rx.rate),
                                         (rate_index * 2400, rate_index * 2400),
                                         (symbol_index, rate_index, role))
                    else:
                        with self.subTest(symbol_index=symbol_index,
                                          rate_index=rate_index, role=role), \
                                self.assertRaises(ValueError):
                            vn.resolve(local, peer, role, baud, baud)

    def test_directional_maxima_map_to_tx_rx_for_both_roles(self):
        local, peer = vn.offer(33600), vn.offer(33600)
        local.update(asym=1, max_c2a=3, max_a2c=5)
        peer.update(asym=1, max_c2a=4, max_a2c=6)
        for role, expected in (('call', (7200, 12000)),
                               ('answer', (12000, 7200))):
            result = vn.resolve(local, peer, role, SYMBOL_RATES[5], SYMBOL_RATES[5])
            self.assertEqual((result.tx.rate, result.rx.rate), expected)
    def test_peer_fields_command_our_transmitter(self):
        n=self.resolve(trellis=2,shaping=1,nonlinear=1,precoder=[1,2,3,4,5,6])
        self.assertEqual(n.tx.trellis,2); self.assertEqual(n.rx.trellis,0)
        self.assertTrue(n.tx.shaping); self.assertFalse(n.rx.shaping)

    def test_profile_fields_are_directional_for_every_supported_selection(self):
        own_precoder = [123, -45, 67, -89, 101, -112]
        peer_precoder = [-321, 54, -76, 98, -109, 210]
        for role in ('call', 'answer'):
            for own_shaping, own_nonlinear, peer_trellis, peer_shaping, peer_nonlinear in itertools.product(
                    (0, 1), (0, 1), (0, 1, 2), (0, 1), (0, 1)):
                local = vn.offer(33600, receive={
                    'trellis': 0, 'shaping': own_shaping, 'nonlinear': own_nonlinear,
                    'precoder': own_precoder})
                peer = vn.offer(33600)
                peer.update(trellis=peer_trellis, shaping=peer_shaping,
                            nonlinear=peer_nonlinear, precoder=peer_precoder)
                n = vn.resolve(local, peer, role, SYMBOL_RATES[5], SYMBOL_RATES[5])
                self.assertEqual((n.tx.trellis, n.tx.shaping, n.tx.nonlinear,
                                  n.tx.precoder),
                                 (peer_trellis, bool(peer_shaping), bool(peer_nonlinear),
                                  tuple(peer_precoder)), role)
                self.assertEqual((n.rx.trellis, n.rx.shaping, n.rx.nonlinear,
                                  n.rx.precoder),
                                 (0, bool(own_shaping), bool(own_nonlinear),
                                  tuple(own_precoder)), role)

    def test_mp_encoder_leaves_reserved_rate_mask_bit_zero(self):
        for mp_type in (0, 1):
            bits = v34_mp.build_mp(mp_type, max_c2a=14, max_a2c=14, mask=0x3fff)
            self.assertEqual(len(bits), 88 if mp_type == 0 else 188)
            self.assertEqual(bits[49], 0)  # Table 20/21: reserved bit 49.
            decoded = v34_mp.parse_mp(bits)
            self.assertEqual(decoded['mask'], 0x3fff)
        for rate_index in range(14):
            bits = v34_mp.build_mp(mask=1 << rate_index)
            self.assertEqual(bits[35 + rate_index], 1)
            self.assertEqual(sum(bits[35:49]), 1)

    def test_mp_encoder_rejects_invalid_or_reserved_selections(self):
        cases = (
            {'mp_type': 2}, {'max_c2a': 0}, {'max_a2c': 15},
            {'trellis': 3}, {'aux': 2}, {'nonlinear': 2},
            {'shaping': 2}, {'ack': 2}, {'asym': 2},
            {'mask': 1 << 14}, {'mask': -1},
            {'mp_type': 1, 'precoder': [0] * 5},
            {'mp_type': 1, 'precoder': [0] * 5 + [32768]},
        )
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                v34_mp.build_mp(**fields)
    def test_capabilities_stay_stable(self):
        for cls,attr,rxrate in [(v34_call.V34Caller,'mp_ans',33600),(v34_ans.V34Answerer,'mp_call',7200)]:
            m=cls(data_rate=33600); m.call_baud=m.ans_baud=SYMBOL_RATES[5]
            setattr(m,attr,{**vn.offer(33600),'max_c2a':3}); m._prepare_data_mode()
            self.assertEqual(m.rx_rate,rxrate); self.assertEqual(m._local_mp['max_c2a'],14)

class EncoderTests(unittest.TestCase):
    def test_all_delay_states_against_diagram_nodes(self):
        # Independent node-by-node Figure 11/12 transcription. Enumerate both AND gates.
        for selection,size in [(1,5),(2,6)]:
            for state in itertools.product((0,1),repeat=size):
                for value in range(16):
                    y1,y2,y3,y4=[(value>>k)&1 for k in range(4)]
                    if size==5:
                        expect=[state[4],state[0]^y2,state[1]^y1,state[2]^y4,state[3]^y2]
                    else:
                        left=state[0]^state[1]; middle=state[1]^y1
                        expect=[left^(middle&state[2])^y4,left^y3^(y2&state[2])^state[3],
                                middle^state[2],state[2],state[5],state[4]^y2^state[2]]
                    e=vd.convolutional_encoder(selection); e.d=list(state)
                    self.assertEqual(e.y0,state[-1]); e.step(value); self.assertEqual(e.d,expect)
        with self.assertRaises(ValueError): vd.convolutional_encoder(-1)

class PreEmphasisTests(unittest.TestCase):
    def test_all_responses_match_itu_relative_template(self):
        f=np.linspace(0,4000,2049)
        for nominal,high,index in COEFFICIENTS:
            baud=next(v for v in SYMBOL_RATES.values() if round(v)==nominal)
            fc=CARRIERS[nominal][high]; taps=np.array(COEFFICIENTS[(nominal,high,index)])
            band=(f>=fc-.45*baud)&(f<=fc+.45*baud); x=f[band]/baud
            h=np.exp(-2j*np.pi*f[band,None]/8000*np.arange(len(taps)))@taps
            target=2*index*x if index<=5 else np.interp(x,[0,.4,.8,1.2],[0,0,(index-5)*.5,(index-5)*1.5])
            err=20*np.log10(np.abs(h))-target; err-=np.mean(err)
            self.assertLess(np.max(np.abs(err)),1.,(nominal,high,index))
    def test_block_continuity_and_flat_bypass(self):
        x=np.random.default_rng(5).normal(size=1000)
        a=PreEmphasis(3200,CARRIERS[3200][0],5); b=PreEmphasis(3200,CARRIERS[3200][0],5)
        np.testing.assert_allclose(a.process(x),np.concatenate([b.process(x[:23]),b.process(x[23:])]))
        np.testing.assert_array_equal(PreEmphasis(2400,1600,0).process(x),x)
        self.assertEqual(a.delay_samples,64)

if __name__=='__main__': unittest.main()
