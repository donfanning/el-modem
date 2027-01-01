"""Our V32Modem (caller) <-> our V32Answerer, block by block over a simulated line.

    python3 v32_loop.py [rate] [delay_ms] [seconds] [echo_db]
"""
import struct, sys, time
from collections import deque

from v32_answer import V32Answerer
from v32_stream import V32Modem


def run(rate=9600, delay_ms=40, seconds=60, echo_db=None, caller_text=b"caller says hello\r\n",
        answerer_text=b"answerer says hello\r\n", fs=8000, v42=False, use_v8=True, verbose=False,
        ans_trn=None, drops_to_caller=(), echo_jump=None, caller_echo_ms=None, drops_to_answerer=(), report_drops=False):
    """``drops_to_caller``: (start seconds, milliseconds) stretches of what the caller hears replaced by silence, its own echo
    as well, as a lost packet arrives after concealment, and ``drops_to_answerer`` the same for the other end. ``report_drops``: each
    end is told, as the media layer does for packets it knows to be missing. ``echo_jump``: (seconds, milliseconds)
    from which the caller's echo of its own signal arrives that much later, as a packet path's jitter buffer grows.
    ``caller_echo_ms``: its echo comes from
    close by, after that time, not from the far end after a round trip."""
    blk = fs // 50
    d = int(delay_ms * fs / 1000)
    caller = V32Modem(fs=fs, my_rates=(rate,) if rate else (14400, 12000, 9600, 7200, 4800), use_v8=use_v8, debug=verbose)
    ans_kw = {"trn_length": ans_trn} if ans_trn else {}
    ans = V32Answerer(fs=fs, my_rates=(rate,) if rate else (14400, 12000, 9600, 7200, 4800), use_v8=use_v8, debug=verbose, **ans_kw)
    to_ans, to_caller = deque([0] * d), deque([0] * d)
    g = 10 ** (echo_db / 20) if echo_db is not None else 0.0
    extra = int(echo_jump[1] * fs / 1000) if echo_jump else 0
    if extra < 0:
        raise ValueError("echo_jump models a growing delay: its milliseconds must not be negative")
    # Each side's own signal, kept long enough to read a block's worth of it a round trip (plus any jump) back.
    # These used to hold only 2d + 1 samples, shorter than the 2d + blk the echo is read from, so no echo was ever
    # added whatever echo_db said.
    c_hist = deque([0] * (2 * d + blk + extra), maxlen=2 * d + blk + extra)
    a_hist = deque([0] * (2 * d + blk), maxlen=2 * d + blk)
    c_echo = 2 * d if caller_echo_ms is None else int(caller_echo_ms * fs / 1000)
    if not 0 <= c_echo <= 2 * d:
        raise ValueError("caller_echo_ms is an echo from closer than the far end: 0 to the round trip")
    got_c, got_a = b"", b""
    sent_c = sent_a = False
    t0 = time.time()
    for b in range(int(50 * seconds)):
        c_out = caller.tx_samples(blk)
        a_out = ans.tx_samples(blk)
        to_ans.extend(c_out)
        to_caller.extend(a_out)
        rx_a = [to_ans.popleft() for _ in range(blk)]
        rx_c = [to_caller.popleft() for _ in range(blk)]
        if g:                                           # each side hears a delayed copy of its own signal
            c_hist.extend(c_out)
            a_hist.extend(a_out)
            hc, ha = list(c_hist), list(a_hist)
            dc = c_echo + (extra if echo_jump and b * blk >= echo_jump[0] * fs else 0)
            rx_c = [int(v + g * hc[len(hc) - dc - blk + i]) if len(hc) >= dc + blk else v for i, v in enumerate(rx_c)]
            rx_a = [int(v + g * ha[len(ha) - 2 * d - blk + i]) if len(ha) >= 2 * d + blk else v for i, v in enumerate(rx_a)]
        for modem, heard, drops in ((caller, rx_c, drops_to_caller), (ans, rx_a, drops_to_answerer)):
            for t_s, ms in drops:
                a0, a1 = int(t_s * fs), int(t_s * fs) + int(ms * fs / 1000)
                lost = range(max(a0, b * blk), min(a1, (b + 1) * blk))
                for i in lost:
                    heard[i - b * blk] = 0
                if report_drops and lost:
                    modem.note_concealed_rx(len(lost))
        got_c += caller.feed_pcm(struct.pack(f"<{blk}h", *[max(-32768, min(32767, v)) for v in rx_c]))
        got_a += ans.feed_pcm(struct.pack(f"<{blk}h", *[max(-32768, min(32767, v)) for v in rx_a]))
        if caller.connected and ans.connected:
            if v42 and caller.v42_mode == "off":
                caller.start_v42(calling_party=True)
                ans.start_v42(calling_party=False)
            ready = (not v42) or (caller.v42_resolved and ans.v42_resolved)
            if ready and not sent_c:
                caller.feed_bytes(caller_text); sent_c = True
            if ready and not sent_a:
                ans.feed_bytes(answerer_text); sent_a = True
            if sent_c and sent_a and got_a.endswith(caller_text) and got_c.endswith(answerer_text):
                break
        if caller.state == "failed" or ans.state == "failed":
            break
    if verbose:
        for who, m in (("caller", caller), ("answerer", ans)):
            for t, e in m.events:
                print(f"  [{who:8s}] t={t:7.3f}s {e}")
    return caller, ans, got_c, got_a, time.time() - t0


if __name__ == "__main__":
    rate = int(sys.argv[1]) if len(sys.argv) > 1 else 9600
    delay = float(sys.argv[2]) if len(sys.argv) > 2 else 40
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 60
    echo = float(sys.argv[4]) if len(sys.argv) > 4 else None
    c, a, gc, ga, wall = run(rate, delay, secs, echo, verbose=True)
    print("caller:", c.state, c.connected, c.bit_rate, "| answerer:", a.state, a.connected, a.bit_rate)
    print("caller received:", gc); print("answerer received:", ga); print(f"wall {wall:.1f}s")
