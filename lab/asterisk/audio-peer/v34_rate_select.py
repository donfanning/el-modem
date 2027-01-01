"""V.34 symbol rate and carrier from the line probe (Phase 2), per symbol rate.

A probe analysis gives each of the 21 L1/L2 tones its own SNR (tone power against the noise measured at the
omitted tones). A symbol rate S on carrier fc occupies roughly fc +/- S/2. Our receiver flattens that band with a
linear equaliser (no precoding), which lifts the noise wherever it lifts a weak tone, so the band's usable SNR is
the linear-MMSE figure  SNR_LE = 1 / mean(1 / (1 + SNR_i)) - 1  over the tones inside it, and it carries
log2(1 + SNR_LE / gap) bits per symbol. So a line whose top end is gone (a codec cut-off, a long loop) projects a lower rate
at 3429 baud than at 3200 or 3000, and the modem picks the symbol rate the line can actually carry instead of
the widest one (V.34 10.1.2.x: INFO1c reports, for every symbol rate, the carrier and the maximum data rate the
caller can receive; the answerer chooses with that and its own analysis of the caller's probe).
"""
from __future__ import annotations

import math

import v34_tx
from v34_negotiation import rates_at

NOMINAL = (2400, 2743, 2800, 3000, 3200, 3429)
# Gap between the probe SNR and what V.34 (16-state trellis) actually carries. Calibrated on a live call: a
# 35 dB probe carried 33600 bit/s at 3429 baud with zero B1 errors (9.8 bit/symbol), so the gap is <= ~5.5 dB;
# 4.5 dB sits in the trellis-coded range. The broadband fallback keeps the original uncoded figure.
GAP_DB = 4.5
LEGACY_GAP_DB = 7.8
MIN_TONES = 3                     # fewer probe tones than this inside a band: no estimate for it


def _bits(snr_db: float, gap: float = GAP_DB) -> float:
    return math.log2(1 + 10 ** ((snr_db - gap) / 10))


def project(probe: dict | None, allowed=None, equalizer: bool = True) -> list[dict]:
    """What the line carries at each symbol rate (_measured), as INFO1c says it: 0, unusable, where that is less than the
    slowest rate there is (4800 bit/s at all but 2400 baud)."""
    return [dict(b, max_rate=b["max_rate"] if b["max_rate"] >= rates_at(s)[0] else 0)
            for b, s in zip(_measured(probe, allowed, equalizer), (v34_tx.SYMBOL_RATES[i] for i in range(len(NOMINAL))))]


def _measured(probe: dict | None, allowed=None, equalizer: bool = True) -> list[dict]:
    """INFO1c-style blocks for the six symbol rates: {"hi_carrier", "preemph", "max_rate"} (max_rate in units of
    2400 bit/s, 0 = unusable). ``allowed``: nominal symbol rates this modem may use (None = all).

    The tone figure SNR_LE assumes an ideal (infinitely long) linear equalizer. Where the probe also carries the
    line's complex response, each candidate is further capped by what our own phase-3 trainer reaches on that line
    (equalized_cap): on a dispersive line (V.56bis 7a/8a: AD-9 + EDD-3) the band edges 3429 baud needs leave a
    finite equalizer at mse 0.05-0.06 while 2800 baud reads 0.013, which the tone figure ranks about equal.
    ``equalizer`` False leaves that out: the tones alone, at once. "ready" caps where the prediction is there already
    and starts none."""
    tones = (probe or {}).get("tone_snr_db")
    eq_cap = (ready_cap(probe) if equalizer == "ready" else equalized_cap(probe) if equalizer
              else lambda baud, fc: (0, 0.0))
    blocks = []
    for i, nom in enumerate(NOMINAL):
        s = v34_tx.SYMBOL_RATES[i]
        most = rates_at(s)[-1]                  # Table 8: 33600 exists at 3429 baud only, 21600 is the most at 2400
        if allowed is not None and nom not in allowed:
            blocks.append({"hi_carrier": 1 if nom == 3429 else 0, "preemph": 0, "max_rate": 0})
            continue
        if not tones:                     # no per-tone analysis: the broadband SNR for every band, as before
            snr = (probe or {}).get("snr_db", 30.0)
            rate = max(0, min(most, int(math.floor(_bits(snr, LEGACY_GAP_DB)) * nom / 2400)))
            blocks.append({"hi_carrier": 1 if nom == 3429 else 0, "preemph": 0, "max_rate": rate})
            continue
        best = None
        for hi in (0, 1):
            fc = v34_tx.CARRIERS[nom][hi]
            inside = [snr for f, snr in tones.items() if fc - s / 2 <= float(f) <= fc + s / 2]
            if len(inside) < MIN_TONES:
                continue
            lin = [10 ** (v / 10) for v in inside]
            snr_le = 1.0 / (sum(1.0 / (1.0 + x) for x in lin) / len(lin)) - 1.0
            bits = _bits(10 * math.log10(max(snr_le, 1e-6)))
            rate = max(0, min(most, int(bits * s / 2400)))
            cap, mse = eq_cap(s, fc)
            if cap:
                rate = min(rate, cap)
            key = (rate, -mse)
            if best is None or key > best[2]:
                best = (hi, rate, key)
        hi, rate = best[:2] if best is not None else (0, 0)
        blocks.append({"hi_carrier": hi, "preemph": 0, "max_rate": rate})
    return blocks


_EQ_CAP_CACHE: dict = {}


def equalized_cap(probe: dict | None):
    """A function (baud, fc) -> (rate cap in units of 2400 bit/s or 0 for none, predicted mse): the rate the phase-3
    equalizer our receiver trains would support on the probed line (v34_call.predicted_equalizer_mse, through the
    TRN rate model rate_from_trn). The widest band is predicted first; when even it equalizes to the receiver's own
    floor the line is not dispersive and nothing is capped, so a clean line costs one prediction (~15 ms). The prediction is for the data-mode equalizer span."""
    if not (probe or {}).get("tone_response") or not (probe or {}).get("tone_snr_db"):
        return lambda baud, fc: (0, 0.0)
    key0 = (id(probe["tone_response"]), id(probe["tone_snr_db"]))
    cache = _EQ_CAP_CACHE.get(key0)
    if cache is None:
        if len(_EQ_CAP_CACHE) > 8:
            _EQ_CAP_CACHE.clear()
        cache = _EQ_CAP_CACHE[key0] = {"probe": probe}
    from v34_call import predicted_equalizer_mse
    import v34_rx

    def mse_at(baud, fc):
        k = (round(baud, 3), round(fc, 3))
        if k not in cache:
            # data mode runs the qualified phase-4 span (24), not phase 3's 12: on dialup.world (a 150 Hz tone 26 dB
            # down) span 12 left 3429 baud at mse 0.0016 and capped it at 28800, though the line carried 33600
            got = predicted_equalizer_mse(probe, baud, fc, "call", span=v34_rx.phase4_equalizer_span())
            cache[k] = None if got is None else got[0]
        return cache[k]

    widest = v34_tx.SYMBOL_RATES[len(NOMINAL) - 1]
    m = mse_at(widest, v34_tx.CARRIERS[NOMINAL[-1]][1])
    if m is None or m <= TRN_FLOOR_NMSE:
        return lambda baud, fc: (0, 0.0)

    def cap(baud, fc):
        mse = mse_at(baud, fc)
        if mse is None:
            return 0, 0.0
        return rate_from_trn(mse, baud), mse
    return cap


def ready_cap(probe: dict | None):
    """``equalized_cap`` from the predictions made so far, without making one: no cap where there is none yet, and
    none at all while the widest band's is missing or says the line is not dispersive."""
    cache = _EQ_CAP_CACHE.get((id((probe or {}).get("tone_response")), id((probe or {}).get("tone_snr_db"))), {})
    widest = cache.get((round(v34_tx.SYMBOL_RATES[len(NOMINAL) - 1], 3), round(v34_tx.CARRIERS[NOMINAL[-1]][1], 3)))
    if widest is None or widest <= TRN_FLOOR_NMSE:
        return lambda baud, fc: (0, 0.0)

    def cap(baud, fc):
        mse = cache.get((round(baud, 3), round(fc, 3)))
        return (0, 0.0) if mse is None else (rate_from_trn(mse, baud), mse)
    return cap


def choose(caller_blocks: list[dict], own_blocks: list[dict], allowed=None) -> int | None:
    """Answerer's choice of one symbol rate for both directions: the highest rate both directions can carry
    (caller_blocks from INFO1c: what the caller can receive; own_blocks: what we can receive), ties to the
    higher symbol rate. None when no symbol rate works both ways."""
    best, key = None, None
    for i, nom in enumerate(NOMINAL):
        if allowed is not None and nom not in allowed:
            continue
        both = min(caller_blocks[i]["max_rate"], own_blocks[i]["max_rate"])
        if both <= 0:
            continue
        k = (both, i)
        if key is None or k > key:
            best, key = i, k
    return best


def receive_cap(probe: dict | None, symbol_rate_index: int, allowed=None) -> int:
    """What this modem can receive at the chosen symbol rate, in units of 2400 bit/s (0 = no estimate)."""
    if not (probe or {}).get("tone_snr_db"):
        return 0
    return _measured(probe, allowed)[symbol_rate_index]["max_rate"]


def cap_mp(local_mp: dict, role: str, units: int) -> dict:
    """A copy of an MP offer whose *receive* direction (answer->call for the caller, call->answer for the
    answerer) is limited to ``units`` x 2400 bit/s: each modem's MP states the fastest it can receive."""
    import copy
    key = "max_a2c" if role == "call" else "max_c2a"
    out = copy.deepcopy(local_mp)
    if units >= 1:
        out[key] = max(1, min(out[key], int(units)))
    return out


def with_echo(probe: dict | None, echo: dict | None) -> dict | None:
    """The far end's probe with our own echo counted as noise, tone by tone: effective SNR = 1/(1/SNR + 1/SIR),
    SIR = (far tone power) / (power of our probe tone coming back). Our probe and the far end's go out at the same
    nominal level, so that is the ratio data mode will see. Unchanged when either side is missing."""
    if not probe or not echo or not probe.get("tone_snr_db") or not probe.get("tone_amp") or not echo.get("tone_amp"):
        return probe
    out = dict(probe)
    eff, worst = {}, None
    # The echo of our probe is broadband and varies smoothly with frequency; a stray single tone from the far
    # end (tone B's reversal, a gated tone A) lands on one or two probe bins. Cap each tone at 4x the median.
    powers = sorted(echo["tone_amp"].get(f, 0.0) ** 2 for f in probe["tone_snr_db"])
    cap = 4.0 * powers[len(powers) // 2] if powers else 0.0
    for f, snr_db in probe["tone_snr_db"].items():
        far = probe["tone_amp"].get(f, 0.0) ** 2
        ech = min(echo["tone_amp"].get(f, 0.0) ** 2, cap)
        snr = 10 ** (snr_db / 10)
        if ech <= 0 or far <= 0:
            eff[f] = snr_db
            continue
        sir = far / ech
        e = 1.0 / (1.0 / snr + 1.0 / sir)
        eff[f] = 10 * math.log10(e)
        worst = min(worst, 10 * math.log10(sir)) if worst is not None else 10 * math.log10(sir)
    if worst is None or worst > 60.0:
        return probe                       # no echo worth counting: the probe stands as measured
    out["tone_snr_db"] = eff
    out["echo_note"] = f"worst tone signal-to-echo {worst:.1f} dB"
    return out


# B1 qualification measures the equaliser's error on real data symbols (held-out NMSE): the data-mode SNR with
# everything the half-duplex probe could not see (echo, dispersion beyond the equaliser span, quantisation).
# Calibrated on live and simulated calls: NMSE 0.0006 (32 dB) carried 33600 at 3429 baud; NMSE 0.015 (18 dB)
# failed 31200 with 421 errors and carried 19200 with none -> the bare gap is about 1.5 dB; 3 dB keeps the
# retrain rate clearly inside what the line carries rather than on its edge (31 dB failed 31200 narrowly).
B1_GAP_DB = 3.0
B1_STEPDOWNS = 4                  # retrains that lower the rate, beyond the shared retrain budget
# With more than this in hand, noise damages no frame. On the calls recorded in December 2026 (fifteen minutes of data
# mode, all far ends) frames were damaged 15 times a second at 3.2 dB, 3.5 at 4.2, 0.9 at 5.2, 0.3 at 6.2, and never
# in 500 s at 6.5 to 8 dB. Losses on a line that reads better have another cause, and a lower rate has them too. On one
# that reads worse, clicks and lost audio may still add theirs: the reading does not tell them apart.
LOSS_FREE_GAP_DB = 6.5


# The receiver's own floor in the TRN error: an ideal line (no noise, no impairments) reads 0.0009-0.0010 over the
# TRN windows the MP decision uses (linesim 2026-11-24), from equalizer misadjustment while it still adapts. It is
# subtracted before the SNR is computed, so a clean line is not capped by our own adaptation noise. That is the
# caller's receiver, cold-started on S-bar + TRN.
TRN_FLOOR_NMSE = 0.0008
# The answerer continues its phase-3 equalizer into the caller's TRN. Once it steps the taps across the 4- to
# 16-point gain change (Phase4Receiver) instead of learning it from its own decisions, an ideal pair reads 0.00047
# there; 0.0008 then credited V.56bis 1c with 33600 it did not carry (B1 0.0007, data stalled at 512 bytes).
TRN_FLOOR_NMSE_CONTINUED = 0.0005
# trn_fitted_nmse() reads the line instead of our running equalizer: taps varying linearly through the TRN, least
# squares, error held out. An ideal pair reads 1.7e-05 there (0.00086 running), so nothing is subtracted. Its gap is
# from linesim V.56bis and dialup.world (2026-11-26), fitted NMSE -> the rate the line then held: ideal -> 33600;
# 1a 0.00081 -> 28800 and 0.00098 -> 26400 (B1 0.0029 there); 1c 0.00055 -> 31200 and 0.00067 -> 28800 (28 errors at
# 28800 once); 11a 0.0051-0.0058 -> 16800 (the running error had held 19200); 9a 0.014 -> 14400 and 0.0105 -> 16800
# failed once, then 14400; dialup.world 0.00033-0.00044 (B1 0.0003-0.0005) where the running error 0.0043-0.0046 had
# capped receive at 21600. 4.5 dB would offer 1a's 0.00098 28800 on a B1 of 0.0029.
TRN_FITTED_FLOOR_NMSE = 0.0
TRN_FITTED_GAP_DB = 5.0
TRN_MAX_NMSE = 0.2                # beyond this the TRN was not tracked: no estimate
# TRN reads the line about 1.5 dB better than data mode does: B1's held-out NMSE ran 1.0-1.5x the TRN NMSE across
# linesim V.56bis 1a/1c/9a/11a (2026-11-24/25), where dense constellations meet the codec and timing. With B1's own
# gap the TRN cap offered one step more than those lines carried (11a: 19200 failed, 16800 held; 9a: 16800 failed
# once, 14400 held), so the TRN cap carries that difference on top.
TRN_GAP_DB = B1_GAP_DB + 1.5


def rate_from_trn(nmse: float | None, baud: float | None, floor: float = TRN_FLOOR_NMSE,
                  gap_db: float | None = None) -> int:
    """What this modem can receive, in units of 2400 bit/s, from the phase-4 TRN error measured before MP (0 = no
    estimate, or nothing to cap). B1's calibration plus the TRN-to-data-mode difference (TRN_GAP_DB)."""
    if nmse is None or not baud or not (0 < nmse < TRN_MAX_NMSE):
        return 0
    line = nmse - floor
    if line <= 0:
        return 0
    snr_db = -10 * math.log10(line)
    bits = math.log2(1 + 10 ** ((snr_db - (TRN_GAP_DB if gap_db is None else gap_db)) / 10))
    return max(1, min(14, int(bits * baud / 2400)))


def units_supported_by_b1(nmse: float | None, baud: float | None) -> int:
    """Receive rate, in units of 2400 bit/s, that a data-mode B1 held-out NMSE supports (B1_GAP_DB margin, the same
    model the retrain step-down uses); 0 when unknown."""
    if nmse is None or not baud or not (nmse > 0) or not math.isfinite(nmse):
        return 0
    bits = math.log2(1 + 10 ** ((-10 * math.log10(nmse) - B1_GAP_DB) / 10))
    return max(0, min(14, int(bits * baud / 2400)))


def noise_damages_frames(nmse: float, rate: int, baud: float) -> bool:
    """Whether a line that reads ``nmse`` in data mode (inf: beyond measuring) is noisy enough to damage frames at
    ``rate``."""
    if nmse <= 0:
        return False
    return -10 * math.log10(nmse) - 10 * math.log10(2 ** (rate / baud) - 1) < LOSS_FREE_GAP_DB


def min_rate(baud: float | None) -> int:
    """Lowest V.34 data rate at a symbol rate: 2400 bit/s only at 2400 baud, 4800 bit/s at every other."""
    return 2400 if baud and baud < 2500 else 4800


def trn_estimate(rcv, role: str) -> tuple[float, float, float, str] | None:
    """The phase-4 TRN error a receiver measured before its MP, as (nmse, floor, gap_db, kind) for rate_from_trn: the
    fixed-tap measure when there were enough TRN rows for it, else the running equalizer's error with that
    receiver's adaptation floor. None when the TRN was too short for either."""
    window = rcv.trn_rate_window() if rcv is not None and hasattr(rcv, "trn_rate_window") else None
    if window is None:
        return None
    fitted = rcv.trn_fitted_nmse(*window) if hasattr(rcv, "trn_fitted_nmse") else None
    if fitted is not None:
        return fitted, TRN_FITTED_FLOOR_NMSE, TRN_FITTED_GAP_DB, "fitted"
    nmse = rcv.trn_nmse(*window)
    if nmse is None:
        return None
    return nmse, (TRN_FLOOR_NMSE_CONTINUED if role == "answer" else TRN_FLOOR_NMSE), TRN_GAP_DB, "running"


def trn_estimate_of(engine, role: str) -> tuple[float, float, float, str] | None:
    """trn_estimate() for an engine's phase-4 receiver."""
    return trn_estimate(getattr(engine, "_p4rcv", None), role)


def trn_args(engine, role: str) -> dict:
    """rate_after_b1 keyword arguments for an engine's TRN estimate (empty when it has none)."""
    est = trn_estimate_of(engine, role)
    return {"trn_nmse": est[0], "trn_floor": est[1], "trn_gap_db": est[2]} if est else {}


def trn_nmse_of(engine, role: str = "call") -> float | None:
    """The phase-4 TRN error an engine's receiver measured before its MP (None when it has none)."""
    est = trn_estimate_of(engine, role)
    return est[0] if est else None


def rate_after_b1(nmse: float | None, baud: float | None, failed_rate: int,
                  trn_nmse: float | None = None, trn_floor: float = TRN_FLOOR_NMSE,
                  trn_gap_db: float | None = None) -> int | None:
    """Receive rate (bit/s) to offer after B1 failed at ``failed_rate``: always at least one step below the rate that
    failed, and no lower than the line measures. Two measures: B1's held-out NMSE (data mode itself) and the TRN NMSE
    from just before it (rate_from_trn). The better one is believed -- a noise burst or lost packets over the short
    B1 make its NMSE an outlier (offline: a spoiled B1 asked for 2400 bit/s where the TRN measured 28800, and the
    retrain then had no valid rate), while a line that is really worse in data mode makes both agree. None when no
    valid lower rate exists at this symbol rate."""
    if not failed_rate:
        return None
    best = failed_rate - 2400
    measured = []
    if nmse is not None and baud and nmse > 0:
        snr_db = -10 * math.log10(nmse)
        bits = math.log2(1 + 10 ** ((snr_db - B1_GAP_DB) / 10))
        measured.append(int(bits * baud / 2400) * 2400)
    trn_units = rate_from_trn(trn_nmse, baud, trn_floor, trn_gap_db)
    if trn_units:
        measured.append(trn_units * 2400)
    if measured:
        best = min(best, max(measured))
    best = max(best, min_rate(baud))
    return best if best < failed_rate else None


def project_steps(probe: dict | None, allowed=None):
    """Cooperatively prepare the same projection, yielding measured checkpoints.

    A checkpoint's blocks advertise only symbol rates whose carrier predictions
    have completed. Missing slots are zero, not guessed from a policy default.
    Before the first symbol rate of the plan is complete, for a computer too slow
    for that, they have what the probe's tones say of every rate, capped where a
    prediction is ready: more than nothing, which ends the call. The widest
    band's prediction, the first one, completes 3429 baud, but that rate does
    not go out alone: not every modem has it, and 2400 baud, which every modem
    has, is the plan's first.
    The synchronous project() remains unchanged for existing callers.
    """
    if not (probe or {}).get('tone_response') or not (probe or {}).get('tone_snr_db'):
        return project(probe, allowed)
    from v34_call import predicted_equalizer_mse_steps
    import v34_rx
    # Finite per-preparation scope, shared only by synthetic hypotheses.
    # No received-data or line-specific result is retained across calls.
    reference_cache = {}
    key = (id(probe['tone_response']), id(probe['tone_snr_db']))
    cache = _EQ_CAP_CACHE.get(key)
    if cache is None:
        if len(_EQ_CAP_CACHE) > 8:
            _EQ_CAP_CACHE.clear()
        cache = _EQ_CAP_CACHE[key] = {'probe': probe}

    tones = probe['tone_snr_db']
    # Structural upper bound: unique, uncached carrier predictions that this
    # algorithm can request, including the widest-channel floor check. It is
    # not a step count fitted to a recording; early exits can shorten the plan.
    widest = v34_tx.SYMBOL_RATES[len(NOMINAL) - 1]
    pairs = {(round(widest,3),round(v34_tx.CARRIERS[NOMINAL[-1]][1],3))}
    for i,nominal in enumerate(NOMINAL):
        if allowed is None or nominal in allowed:
            baud = v34_tx.SYMBOL_RATES[i]
            for fc in v34_tx.CARRIERS[nominal]:
                if sum(fc-baud/2 <= float(f) <= fc+baud/2 for f in tones) >= MIN_TONES:
                    pairs.add((round(baud,3),round(fc,3)))
    yield dict(step='projection-plan',prediction_count=sum(pair not in cache for pair in pairs),
               blocks=project(probe,allowed,equalizer=False))

    def prediction(baud, fc, known=None):
        """``known``: what a new prediction's last step says besides, worked out with the result in the cache. A
        checkpoint that is a step of its own comes a packet later on a slow computer, or after the deadline."""
        pair = (round(baud, 3), round(fc, 3))
        if pair not in cache:
            yield dict(step='prediction-start',prediction_started=True)
            got = yield from predicted_equalizer_mse_steps(
                probe, baud, fc, 'call', span=v34_rx.phase4_equalizer_span(),
                reference_cache=reference_cache)
            cache[pair] = None if got is None else got[0]
            event = dict(step='prediction-finished',prediction_finished=True)
            event.update(known() if known else {})
            yield event
        return cache[pair]

    def carriers(i):
        baud = v34_tx.SYMBOL_RATES[i]
        return [fc for fc in v34_tx.CARRIERS[NOMINAL[i]] if sum(fc-baud/2 <= float(f) <= fc+baud/2 for f in tones) >= MIN_TONES]

    def tried():
        """The allowed symbol rates all of whose carriers have been predicted."""
        return [nominal for i, nominal in enumerate(NOMINAL) if (allowed is None or nominal in allowed) and all(
            (round(v34_tx.SYMBOL_RATES[i], 3), round(fc, 3)) in cache for fc in carriers(i))]

    def widest_known():
        # A dispersive line: the tones promise more than our equalizer reaches, and of that the widest band is known.
        mse = cache[(round(widest, 3), round(v34_tx.CARRIERS[NOMINAL[-1]][1], 3))]
        return {} if mse is None or mse <= TRN_FLOOR_NMSE else dict(
            step='projection-widest', blocks=project(probe, allowed, equalizer='ready'))

    floor = yield from prediction(widest, v34_tx.CARRIERS[NOMINAL[-1]][1], widest_known)
    if floor is None or floor <= TRN_FLOOR_NMSE:
        return project(probe, allowed)
    for i, nominal in enumerate(NOMINAL):
        if allowed is not None and nominal not in allowed:
            continue
        for fc in carriers(i):
            # Widest and every slot of a tried rate are cached: project
            # cannot start an unfinished prediction while making a checkpoint.
            yield from prediction(v34_tx.SYMBOL_RATES[i], fc,
                                  lambda: dict(blocks=project(probe, tried())) if nominal in tried() else {})
        yield dict(step='projection-complete-rate', nominal=nominal, blocks=project(probe, tried()))
    return project(probe, allowed)
