"""Duplex MP resolution, V.34 (02/98) 11.4.1.1.3 / 11.4.1.2.3.

An MP's trellis/nonlinear/shaping/precoder fields describe what its sender's
RECEIVER requests from the remote transmitter, not its own transmitted format.
"""
from dataclasses import dataclass
from functools import lru_cache
import copy
import os

from v34_data import frame_params, mapping_params


@dataclass(frozen=True)
class DirectionParameters:
    rate: int
    baud: float
    carrier: float
    trellis: int = 0
    shaping: bool = False
    nonlinear: bool = False
    precoder: tuple[int, ...] = (0, 0, 0, 0, 0, 0)


@dataclass(frozen=True)
class NegotiatedParameters:
    tx: DirectionParameters
    rx: DirectionParameters
    asymmetric: bool


@lru_cache(maxsize=None)
def supported(rate, baud, shaping=False):
    try:
        fp = frame_params(rate, baud)
        mp = mapping_params(fp['b'], shaping)
        return 8 <= fp['b'] <= 79 and mp['L'] <= 1664          # Table 8 (24000 at 2400 baud would be b = 80)
    except (KeyError, ValueError):
        return False


def rates_at(baud, mask=0x3fff):
    """The rates of a capability mask that exist at a symbol rate, in units of 2400 bit/s (Table 8: 21600 bit/s at most
    at 2400 baud ... 31200 at 3200, 33600 at 3429 only; 2400 bit/s at 2400 baud only)."""
    return [n for n in range(1, 15) if mask >> (n - 1) & 1 and supported(n * 2400, baud)]


def symbol_rates_for(mask, wanted=None):
    """The nominal symbol rates (of ``wanted``) that carry any rate of a mask; None for all of them. A modem limited to
    33600 has only 3429 baud, one limited to 2400 only 2400 baud."""
    from v34_tx import SYMBOL_RATES
    nominal = (2400, 2743, 2800, 3000, 3200, 3429)
    able = [nom for i, nom in enumerate(nominal) if rates_at(SYMBOL_RATES[i], mask)]
    if wanted is None:
        return None if len(able) == len(nominal) else able
    return [nom for nom in wanted if nom in able] or list(wanted)


def at_symbol_rates(mp, call_baud, answer_baud):
    """The offer ``mp`` at the symbol rates in use: what goes out, and what the far end's is matched with. What stays with
    the modem says what it can do at any of them.

    Each direction names a rate that exists there and that the mask allows: the fastest within the offer's own maximum,
    or the slowest there is if a measured maximum lies below that. (4800 bit/s is the least at 3200 baud: a line that
    reads worse is tried at that, and B1 and the retrains decide.)

    ENiAC and Neo-Vintage stopped sending where they had to go on with an offer of 33600 at 3200 baud or 26400 at 2400,
    and hung up: 10 of 10 calls. With 31200 or less at 3200 baud they agreed on rates, 7 of 7 (2026-12-08 to 27).

    The mask loses its top only. Its 2400 bit/s, which most symbol rates do not have, is what every modem sends."""
    out, tops = dict(mp), []
    for key, baud in (('max_c2a', call_baud), ('max_a2c', answer_baud)):
        rates = rates_at(baud, mp['mask'])
        if not rates:                                    # the start-up chooses no such symbol rate
            raise ValueError(f'none of the V.34 rates we are limited to exists at {baud:.0f} baud')
        out[key] = max((n for n in rates if n <= mp[key]), default=rates[0])
        tops.append(rates_at(baud)[-1])
    out['mask'] = mp['mask'] & ((1 << max(tops)) - 1)
    return out


def current_offer(core):
    """What a V.34 core offers in the training under way: a retrain's lowered offer, else its own."""
    return getattr(core, '_retrain_local_mp', None) or core._local_mp


# What our INFO0 says this modem can do (Table 14), in either role.
INFO0 = dict(rate2743=1, rate2800=1, rate3429=1, lo3000=1, hi3000=1, lo3200=1, hi3200=1, allow3429=1, power_reduction=1,
             pts1664=1)


def peer_top(info0):
    """The fastest rate, in units of 2400 bit/s, that may be named to a peer whose INFO0 is ``info0``: above 28800 only if
    it supports 1664-point constellations (the notes to the INFO1c, INFO1a and MP tables). Unknown: no limit."""
    return 12 if (info0 or {}).get('pts1664') == 0 else 14


def limit_to_peer(core, info0):
    """Take from a core's offers what its peer cannot take part in. A mask left empty has no symbol rate: no call."""
    top = peer_top(info0)
    for name in ('_local_mp', '_retrain_local_mp'):
        mp = getattr(core, name, None)
        if mp is not None and mp['mask'] >> top:
            setattr(core, name, dict(mp, max_c2a=min(top, mp['max_c2a']), max_a2c=min(top, mp['max_a2c']),
                                     mask=mp['mask'] & ((1 << top) - 1)))


def directional_offer(original, role, rates):
    """Temporary directional limits; never enlarge or mutate the initial MP."""
    if role not in ('call','answer'):raise ValueError('unknown V.34 role')
    tx_rate,rx_rate=rates
    c2a,a2c=((tx_rate,rx_rate) if role=='call' else (rx_rate,tx_rate))
    local=copy.deepcopy(original)
    for key,rate in (('max_c2a',c2a),('max_a2c',a2c)):
        if (not isinstance(rate,int) or rate%2400 or not 2400<=rate<=original[key]*2400
                or not original['mask'] & (1 << (rate//2400-1))):
            raise ValueError('directional rate outside original offer')
        local[key]=rate//2400
    local['mask'] &= (1 << (max(rates)//2400))-1
    return local


def offer(cap, receive=None, minimum=2400):
    if cap % 2400 or not 2400 <= cap <= 33600:
        raise ValueError('V.34 cap must be 2400..33600 in steps of 2400')
    if minimum % 2400 or not 2400 <= minimum <= cap:
        raise ValueError('V.34 minimum must be 2400..cap in steps of 2400')
    if receive is None:
        import os
        receive = dict(nonlinear=int(os.environ.get('V34_RX_NONLINEAR','0')),
                       shaping=int(os.environ.get('V34_RX_SHAPING','0')),
                       precoder=[int(x) for x in os.environ.get('V34_RX_PRECODER','0,0,0,0,0,0').split(',')])
    if receive.get('trellis',0) != 0:
        raise ValueError('only 16-state receive trellis is supported')
    if any(receive.get(k,0) not in (0,1,False,True) for k in ('nonlinear','shaping')):
        raise ValueError('receive nonlinear/shaping flags must be boolean')
    coeff = receive.get('precoder',[0]*6)
    if len(coeff)!=6 or any(not isinstance(x,int) or not -32768<=x<=32767 for x in coeff):
        raise ValueError('receive precoder requires six signed 16-bit coefficients')
    n = cap // 2400
    low = minimum // 2400
    mask = ((1 << n) - 1) ^ ((1 << (low - 1)) - 1)
    return dict(max_c2a=n, max_a2c=n, mask=mask, asym=1,
                trellis=0, nonlinear=int(receive.get("nonlinear",0)), shaping=int(receive.get("shaping",0)), precoder=list(coeff))


class NoCommonRate(ValueError):
    """The two MPs are valid and leave no data rate both ends permit. ``offers``: what each permitted."""

    def __init__(self, local, peer, why='no common V.34 rate for selected symbol rates'):
        self.offers = tuple(tuple(int(mp.get(k) or 0) for k in ('max_c2a', 'max_a2c', 'mask', 'asym')) for mp in (local, peer))
        said = '; '.join(f'{who} at most {c2a * 2400} to the answerer, {a2c * 2400} to the caller, '
                         f'of {[n * 2400 for n in range(1, 15) if mask >> (n - 1) & 1]}'
                         for who, (c2a, a2c, mask, _) in zip(('we allow', 'the far end'), self.offers))
        super().__init__(f'{why} ({said})')


def resolve(local, peer, role, tx_baud, rx_baud, tx_carrier=0.0, rx_carrier=0.0):
    if role not in ('call', 'answer'):
        raise ValueError('V.34 role must be call or answer')
    for mp in (local, peer):
        if any(not 1 <= mp[k] <= 14 for k in ('max_c2a', 'max_a2c')):
            raise ValueError('reserved or zero MP directional rate')
        if mp.get('trellis', 0) not in (0, 1, 2):
            raise ValueError('reserved MP trellis selection')
        if len((mp.get('precoder') or [0] * 6)) != 6:
            raise ValueError('MP precoder must contain six coefficients')
    mask = local['mask'] & peer.get('mask', local['mask']) & 0x3fff
    asym = bool(local.get('asym') and peer.get('asym'))
    c2a = min(local['max_c2a'], peer['max_c2a'])
    a2c = min(local['max_a2c'], peer['max_a2c'])
    tx_cap, rx_cap = (c2a, a2c) if role == 'call' else (a2c, c2a)
    def params(rate, baud, carrier, request):
        return DirectionParameters(rate, baud, carrier, request.get('trellis', 0),
                                   bool(request.get('shaping')), bool(request.get('nonlinear')),
                                   tuple((request.get('precoder') or [0] * 6)))
    def enabled(n, baud, request):
        return bool(mask & (1 << (n - 1))) and supported(n * 2400, baud, request.get('shaping', 0))
    tx_rates = [n for n in range(1, tx_cap + 1) if enabled(n, tx_baud, peer)]
    rx_rates = [n for n in range(1, rx_cap + 1) if enabled(n, rx_baud, local)]
    if not asym:
        common = set(tx_rates) & set(rx_rates)
        if not common:
            raise NoCommonRate(local, peer, 'no common symmetric V.34 rate')
        tx_rates = rx_rates = [max(common)]
    if not tx_rates or not rx_rates:
        raise NoCommonRate(local, peer)
    return NegotiatedParameters(params(max(tx_rates)*2400, tx_baud, tx_carrier, peer),
                                params(max(rx_rates)*2400, rx_baud, rx_carrier, local), asym)


PEER_CLEARDOWN = 'far end ended the call: its MP asks for zero in both directions (V.34 11.7)'


def is_cleardown(mp) -> bool:
    """An MP that asks for zero in both directions ends the call (V.34 11.7); it offers no rate."""
    return mp is not None and mp.get('max_c2a') == 0 and mp.get('max_a2c') == 0


def final_mp(frames):
    """Select the last CRC-valid acknowledged MP, or last offer before acknowledgement. A cleardown comes before
    every offer: it withdraws them, acknowledged or not."""
    messages = [f for f in frames if isinstance(f,dict)]
    goodbye = [f for f in messages if is_cleardown(f)]
    if goodbye:
        return goodbye[-1]
    acknowledged = [f for f in messages if f.get('ack')]
    return (acknowledged or messages)[-1] if messages else None


MP_ACK_MIN_FRAMES = 2
"""MP' frames sent before E. 11.4 lets the frame in progress finish and then E, which can be a single MP' when the
peer's MP' follows its MP closely; peers want more: Astound over our SIP trunk (2026-11-24) kept repeating MP' for 3 s after
our one MP' and E, never sending its own E, and our caller missed our answerer's single MP' the same way."""


def tolerate_post_e_mp_update() -> bool:
    """Retain the negotiated profile after a post-E MP update that changes only the precoder.

    V.34 10.1.3.9 says MP/MP' sequences sent as a group should contain
    identical modulation parameters. Real peers do not always: a recorded interop
    peer, and Astound over our SIP trunk (2026-11-24, its h1 and h3 swapped in the MP'
    frames after our E), changed only the precoder coefficients after E. Ending
    the call over that loses a link whose B1 would tell us if it mattered, so the
    profile agreed before E is kept; any other change after E still fails.
    V34_TOLERATE_POST_E_MP_UPDATE=0 restores strict rejection.
    """
    return os.environ.get("V34_TOLERATE_POST_E_MP_UPDATE", "1") != "0"


def is_precoder_only_mp_update(current: dict, selected: dict) -> bool:
    """Return true only when the precoder is the sole changed MP field."""
    keys = (set(current) | set(selected)) - {"ack", "precoder"}
    if any(current.get(key) != selected.get(key) for key in keys):
        return False
    return current.get("precoder") != selected.get("precoder")
