"""V.32/V.32bis training and steady state in Rust (native/equalizer, v32.rs), where it is installed and V32_NATIVE is 1.

The modem and its state stay in Python: each function here takes the state from the modem's objects, lets the compiled
code work through a run of samples or symbols, and puts the state back. A run ends before anything that is not plain
arithmetic (a look at the timing, at the echo's place, a state to go back to), which the Python code then does, for
that one sample or symbol. Both paths give the same numbers to the last bit, in Python 3.11: from 3.12 on ``sum`` of
floats rounds differently, in the Python path.
"""
from __future__ import annotations

import math
from functools import lru_cache

import dsp_native
from v32_caller import TCM_BITS, TE_DIFF, TFSM, V32_TCM, ZTAB4


def _module():
    return dsp_native.load("v32_train")


def module():
    """The compiled module, or None where the Python path is to be used."""
    return dsp_native.module("V32_NATIVE", "v32_train")


@lru_cache(maxsize=None)
def trellis(rate: int):
    """The constellation, encoder and decoder of a trellis-coded rate."""
    if rate == 7200:
        points, labels, bits = ZTAB4, range(16), 3
    else:
        points, bits = V32_TCM[rate].values(), TCM_BITS[rate]
        labels = [int("".join(map(str, key)), 2) for key in V32_TCM[rate]]
    return _module().Trellis(list(points), list(labels), bits, TFSM, TE_DIFF)


def receive(modem, positions, values) -> int:
    """V32Modem._on_baseband for as many of these samples as need nothing but arithmetic; how many those were."""
    ec, m = modem.ec, modem.ubase + len(modem.u)
    if ec.enabled and ec._native_frozen:                        # V32_ECHO_SAFE: its sums are NumPy's
        return 0
    count = len(values)
    if ec.enabled:
        count = min(count, -m % 256)
        if modem._echo_state == "done":
            count = min(count, -m % (ec.FOLLOW_WINDOW // 2))
        if not count:
            return 0
    values, taps, learn, sent, missing = values[:count], None, None, [], 0
    if ec.enabled:
        first = m - ec.delay - ec.L + 1 - ec.base              # the oldest tap input of the first sample
        taps, missing, limit = ec.c, min(max(0, -first), count), modem._echo_learns()
        if limit is not None:
            learn = modem.ECHO_STEP, 1e-6 + ec.REGULARISE * ec.L * ec._tx_peak, limit
        sent = ec.tx[max(0, first):max(0, first + count - 1 + ec.L)]
        ec._raw.extend(values)
    meters = ec.p_in, ec.p_out, ec.x_pow, ec.ux, ec.ex, ec.y_pow, ec._pk, ec._pk_age
    clean, taps, meters, modem._heard_left, modem._phi, silent, modem._rx_power = _module().v32_receive(
        values, taps, learn, sent, missing, meters, modem._heard_left, modem._phi, modem._fcorr_step, modem.SILENCE,
        modem._rx_power)
    ec.p_in, ec.p_out, ec.x_pow, ec.ux, ec.ex, ec.y_pow, ec._pk, ec._pk_age = meters
    if learn is not None:
        ec.c = taps
    if silent >= 0:
        modem._silent_at = m + silent
    if modem._echo_search is not None:
        modem._echo_searched(values, clean)
    modem.u += clean
    modem.upos += positions[:count]
    return count


def train(modem, trn) -> int:
    """V32Modem._train_known for the symbols up to the next event; how many those were. ``trn``: the known symbols."""
    import v32_stream as v32

    eq, k = modem.eq, modem._k - modem._s0
    at = modem._uidx(modem._ph + eq.n // 2 + modem._cofs + 2 * modem._k)        # the newest input of the next symbol
    if k == 0 or modem._trn_jump is not None or at < eq.n - 1:
        return 0
    # A symbol after which a look at the taps or at the far end's clock is due goes alone: there is none if it was lost.
    look = modem._look_due(k + 1)
    count = min((len(modem.u) - 1 - at) // 2 + 1, len(trn) - k, 1 if look else 1499 - k if k < 1499 else len(trn),
                *(() if look else (n - 1 - k % n for n in (100, 256, modem._track_every))))
    if count <= 0:
        return 0
    done, lost, left, loops, errors = _module().v32_train(
        modem.u[at - eq.n + 1:at + 2 * count - 1], trn[k:k + count],
        (eq.w, eq._norm_avg, modem._trn_ph, modem._trn_freq, modem._tmse, modem._tmse_hot),
        (modem._trn_pll_kp, modem._trn_pll_ki, modem._mu_tr, v32.LOST_AUDIO),
        list(modem._tmse_hist), v32.TRN_FLOOR_SPAN, max(0, v32.TRN_SETTLE - k))
    eq.w, eq._norm_avg, modem._trn_ph, modem._trn_freq, modem._tmse, modem._tmse_hot = loops
    modem._k += done
    modem._trn_lost += lost
    if errors:
        modem._tmse_hist.extend(errors)
        modem._tmse_min = min(modem._tmse_hist)
    if left:
        modem._watch_trn_end(k + done)
    if look and not lost:
        modem._look_at_training(k + done)
    return done


def symbols(modem, end: int) -> int:
    """V32Modem._symbol_at for data symbols up to the next event; how many those were. ``end`` is the index in
    ``modem.u`` of the newest input of the next symbol."""
    good, eq, decoder, at = modem._good, modem.eq, modem._trellis, modem._sym_count
    if (modem.state != "data" or modem._rrp or decoder is None or modem._no_pll
            or good.points is not modem._dd_points or end < eq.n - 1):
        return 0
    count = min((len(modem.u) - 1 - end) // 2 + 1, good.next - at, modem._track_every - at % modem._track_every)
    if modem.debug:
        count = min(count, 600 - at % 600)
    if count <= 0:
        return 0
    descrambler = modem._desc
    bits, loops, survivors, seen, count, request = trellis(decoder.rate).receive(
        modem.u[end - eq.n + 1:end + 2 * count - 1], count,
        (eq.w, eq._norm_avg, modem._ph_acc, modem._freq, modem._mse, descrambler.wd),
        (decoder.sv, decoder.paths, decoder.prev),
        (modem._pll_kp, modem._pll_ki, modem._decision_gate(modem._dd_points), modem._mu_dd, modem._leak,
         descrambler.tap), modem.debug, modem._speed_watch())
    eq.w, eq._norm_avg, modem._ph_acc, modem._freq, modem._mse, descrambler.wd = loops
    decoder.sv, decoder.paths, decoder.prev = survivors
    modem._k += count
    modem._sym_count += count
    modem._four_points = None
    if modem.debug:
        modem._dbg += seen
    modem._emit_run(list(bits), TCM_BITS.get(decoder.rate, 3))
    if request:
        modem._speed_asked()
    return count


def rate_watch(alternating: bool):
    """Looks for the far end's request for another speed in the data, compiled or not."""
    from v32_caller import A
    native = dsp_native.module("V32_NATIVE", "RateWatch")
    if native is not None:
        return native.RateWatch(A, alternating)
    from v32_rate_session import RateWatch
    return RateWatch(A, alternating)


def shaper(tx):
    """The pulse shaping of a V32CallerTx."""
    return _module().Shaper(tx._pulse_phases, tx._g_sample, 2.0 * math.pi * tx.carrier, float(tx.fs))
