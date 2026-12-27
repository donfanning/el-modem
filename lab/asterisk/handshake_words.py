"""Engine event lines in words for the dashboard's HANDSHAKE pane and event log.

The engines log for diagnosis: parsed INFO/MP frames as Python dictionaries, sample counters, NMSE figures and a
progress line every few symbols. The call report keeps all of it. The panel shows about 27 characters a line to
someone watching a call, so ``words`` gives each step a short phrase with the figure that matters, returns None for
measurement and progress traces, and never lets a printed data structure through, known line or not.
"""
import ast
import re

BAUDS = (2400, 2743, 2800, 3000, 3200, 3429)        # V.34 Table 1, by the 3-bit index INFO1a carries
V8_MODES = ((12, 'V.90'), (11, 'V.34'), (9, 'V.32'), (4, 'V.23'), (2, 'V.22'), (1, 'V.21'))       # bits of v8.V8_MOD_*

V32_RATES = ((14400, 3), (12000, 5), (9600, 9), (7200, 6), (4800, 10))

# Traces: useful in a report, noise on the panel.
QUIET = re.compile(r"""
    data\ rx: | .*\bTRN\ tracked\ \( | INFO1c\ preparation\ (progress|started|complete) | INFO1c\ projection
  | phase-4\ TRN\ NMSE | TRN\ NMSE | TRN\ clock\ fit | packet\ polling | scheduled\ (second\ )?B\ reversal
  | echo\ of\ our\ probe | no\ echo\ window | connected\ rate\ (S-bar|local\ MP)
  | round\ trip\ .*\ disagrees\ with | receive\ capability\ from\ TRN:\ no\ estimate
  | first\ qualified\ LAPM\ data | (V32\ )?retrain\ budget\ renewed
  | training\ \d+:\ mse | wait_resume: | phase\ err\ mean | dd:\ \d+\ symbols | V32\ data\ distance\ backend
  | TRN\ ended\ after | training\ error\ jumped | second\ TRN:\ reused\ taps | V\.8\ joint\ menu
""", re.X)


def _payload(text):
    """The dictionary or list printed at the end of a line, or None."""
    at = min((i for i in (text.find('{'), text.find('[')) if i >= 0), default=-1)
    try:
        return ast.literal_eval(text[at:]) if at >= 0 else None
    except (ValueError, SyntaxError):
        return None


def _v8(m, data):
    if not isinstance(data, dict):
        return 'V.8 complete'
    if data.get('status') == 3:
        return 'far end does not use V.8'
    if data.get('status') == 4:
        return 'V.8 failed'
    modes = [name for bit, name in V8_MODES if int(data.get('modulations') or 0) >> bit & 1]
    return 'V.8 complete: ' + ', '.join(modes) if modes else 'V.8 complete'


def _info1a(m, data):
    try:
        ans, call = BAUDS[data['sym_ans']], BAUDS[data['sym_call']]
    except (TypeError, KeyError, IndexError):
        return 'INFO1a received'
    return f'INFO1a: {ans} baud' if ans == call else f'INFO1a: {call}/{ans} baud'


def _mp(m, data):
    """The far end's rate ceilings, from our side: the caller transmits call-to-answer."""
    try:
        up, down = 2400 * data['max_c2a'], 2400 * data['max_a2c']
    except (TypeError, KeyError):
        return 'MP received'
    tx, rx = (up, down) if m.string.startswith('answerer') else (down, up)
    return f'MP: max tx {tx} rx {rx}'


def _echo(m, data):
    if not isinstance(data, dict) or not data.get('enabled'):
        return 'no far echo to cancel'
    gain = data.get('erle_db')
    return f'far echo cancelled {gain:.0f} dB' if isinstance(gain, (int, float)) else 'far echo cancelled'


def _probe(m, data):
    snr = data.get('snr_db') if isinstance(data, dict) else None
    return f'line probed: SNR {snr:.0f} dB' if isinstance(snr, (int, float)) else 'line probed'


def _phase3(m, data):
    ans, call = (f'{float(m[i]):.0f}' for i in (1, 2))
    return f'phase 3 at {ans} baud' if ans == call else f'phase 3 at {call}/{ans} baud'


def _rate_word(m, data):
    """V.32bis rate signal R1/R2/R3: the highest rate it offers (Table 5 bits, as v32_caller.RATE_BITS)."""
    word = int(m[2], 16)
    rates = [rate for rate, bit in V32_RATES if word >> bit & 1]
    return f'{m[1]}: up to {rates[0]} bit/s' if len(rates) > 1 else f'{m[1]}: {rates[0]} bit/s' if rates else f'{m[1]} received'


NUMBER = r'(\d+(?:\.\d+)?)'
RULES = tuple((re.compile(pattern), say) for pattern, say in (
    (r'V\.8 complete: \{', _v8),
    (r'INFO1a received: \{', _info1a),
    (r"(?:answerer|caller's) .*MP received: \{", _mp),
    (r'connected rate peer MP: ', 'rate change: MP received'),
    (r'far-echo canceller: \{', _echo),
    (r'far-echo canceller: (?:data )?echo moved', 'far echo moved; following'),
    (r'far-echo canceller: echo found again', 'far echo found again'),
    (r'far-echo canceller: estimate matches nothing', 'far echo lost; bypassed'),
    (r'probe analysis: \{', _probe),
    (r'INFO1c preparation DEADLINE', 'INFO1c prepared late'),
    (rf'round trip delay estimate {NUMBER} ms', lambda m, d: f'round trip {float(m[1]):.0f} ms'),
    (r'L1 confirmed ranging reversal.*corrected from \d+ to (\d+) samples',
     lambda m, d: f'round trip now {int(m[1]) / 8:.0f} ms'),                          # 8000 samples a second
    (rf'phase 3: answerer {NUMBER} baud.*caller {NUMBER} baud', _phase3),
    (r'L1 then L2 started', 'L1, then L2 sent'),
    (r'S/PP found', 'S, PP found'),
    (r'equalizer trained', 'equalizer trained'),
    (r'phase 4: answerer .*TRN', 'phase 4: TRN found'),
    (r"(?:caller's )?TRN length \d+, J_(\d+)PT", lambda m, d: f'J received: {m[1]}-point TRN'),
    (r'B1: errors=(\d+)', lambda m, d: f'B1 received, {m[1]} errors'),
    (r'receive capability from the probe: (\d+)', lambda m, d: f'probe allows {m[1]} bit/s'),
    (r'receive capability from TRN: .*offering (\d+)', lambda m, d: f'offering rx {m[1]} bit/s'),
    (r'symbol rate choice: .*-> (\d+) baud', lambda m, d: f'symbol rate {m[1]} baud'),
    (r'negotiated: tx=(\d+) rx=(\d+)', lambda m, d: f'rates: tx {m[1]} rx {m[2]}'),
    (r'E sent, B1 sent; data mode at (\d+)', lambda m, d: f'E, B1 sent; data at {m[1]}'),
    (r'connected rate offer: receive (\d+)', lambda m, d: f'rate change: offer rx {m[1]}'),
    (r'connected rate exchange started', 'rate change started'),
    (r'connected rate exchange complete', 'rate change complete'),
    (r'connected rate changed: tx=(\d+) rx=(\d+)', lambda m, d: f'rate now tx {m[1]} rx {m[2]}'),
    # V.34 lines whose point falls past the pane's edge
    (r'answerer S detected', 'S found; sending TRN'),
    (r"J' queued", "sending J', TRN, MP"),
    (r'transmitting S, S-bar', 'sending S, PP, TRN, J'),
    (r'trained on answerer TRN', 'TRN trained; sending MP'),
    (r'answerer MP-ACK1 received', 'MP acknowledged; sending E'),
    (r'answerer E seen', 'answerer E found'),
    (r'phase-3 trainer widened', 'longer equalizer in use'),
    (r'tone A heard; ending L2', 'tone A heard; INFO1c next'),
    (r'tone B phase reversal sent', 'tone B reversal sent'),
    (r'tone A phase reversal #(\d+)', lambda m, d: f'tone A reversal {m[1]}'),
    # V.32/V.32bis
    (r'(R[123]) = 0x([0-9A-Fa-f]{4})', _rate_word),
    (r'line mode: v(\d+)', lambda m, d: f'line mode V.{m[1]}'),
    (r'heard AC -> sending AA', 'AC heard; sending AA'),
    (r'AC->CA reversal', 'AC/CA reversal; sending CC'),
    (r'CA->AC reversal', 'CA/AC reversal'),
    (rf'round-trip estimate NT = .*\({NUMBER} ms\)', lambda m, d: f'round trip {float(m[1]):.0f} ms'),
    (r'(answerer|second) TRN located', lambda m, d: f'{m[1]} TRN found'),
    (r'equaliser trained', 'equalizer trained'),
    (r'tx: starting our training', 'sending S, TRN, R2'),
    (r"answerer's second transmission started", 'answerer sends again'),
    (r'sending E for (\d+) bps', lambda m, d: f'sending E for {m[1]} bit/s'),
    (r'E received: connected at (\d+) bps', lambda m, d: f'E received: {m[1]} bit/s'),
    (r'retrain offers (\d+) bit/s receive', lambda m, d: f'retrain offers rx {m[1]}'),
    # Retrains. The call report keeps the reasons and the totals.
    (r'(?:V32 full )?retrain complete(?::.*)? at (\d+)', lambda m, d: f'retrained: {m[1]} bit/s'),
    (r'V32 full retrain:', 'retraining'),
    (r'(?:answerer|caller) initiated a retrain: .*retrain (\d+/\d+)', lambda m, d: f'far end retrains ({m[1]})'),
    (r'answerer retrained again', 'far end retrains again'),
    (r'answerer (?:sent tone A .* retrain|returned to tone A)', 'far end asks to retrain'),
    (r'retrain: 70 ms silence sent', 'retrain: sending tone A'),
    (r'initiating a retrain', 'retrain: sending tone B'),
    (r'no INFO1c within', 'no INFO1c; retraining'),
    (r'.*: no connected rate exchange', 'no rate change; retraining'),
    (r'carrier stream lost: retrain (\d+/\d+)', lambda m, d: f'carrier lost; retrain {m[1]}'),
    (r'.*: retrain (\d+/\d+) \(total', lambda m, d: f'retraining ({m[1]})'),
))


def words(text):
    """One engine line as the panel shows it, or None when it is not for the panel."""
    text = text.strip()
    if not text or QUIET.match(text):
        return None
    for pattern, say in RULES:
        m = pattern.match(text)
        if m:
            return say if isinstance(say, str) else say(m, _payload(text))
    # Any other line keeps its prose. A printed structure goes, with whatever follows it, and so do sample counters.
    text = re.split(r'[:=]?\s*[({]*[{\[]', text, maxsplit=1)[0].rstrip(' :=(,;')
    text = re.sub(r' at (?:rx |tx )?(?:sample|symbol) \d+', '', text)
    text = re.sub(r'-?\d+\.\d{4,}(?:e[-+]?\d+)?', lambda m: f'{float(m[0]):.3g}', text)
    if not re.search(r'[A-Za-z]', text) or re.search(r'\b(?:None|True|False|null|nan)\b', text, re.I):
        return None
    return text
