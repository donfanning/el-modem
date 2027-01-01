# Compiled signal processing (`el_modem_dsp`)

The heavy arithmetic of the modem in Rust, through PyO3. Python keeps the modem, its state and its decisions, and has the
same arithmetic itself: it runs without this module, and every switch below is off unless it is set to 1.

`src/v32.rs` is the V.32/V.32bis training and steady state: baseband filter, echo canceller, equalizer, carrier loop,
trellis decoder and encoder, scramblers and pulse shaping, for a run of samples or symbols per call. Python
(`v32_native.py`) keeps the modem and all its state and does everything that is not plain arithmetic, so it can take
over at any sample. Used with `V32_NATIVE=1`, where this module is installed; otherwise the Python path. Both give
the same numbers to the last bit in Python 3.11 (`test_v32_native.py`).

`src/fsk.rs` decides mark or space for each sample of a Bell 103, V.21 or V.23 signal, with `FSK_NATIVE=1`
(`test_fsk_native.py`).

`src/g711.rs` turns packets of G.711 into samples and back, with `G711_NATIVE=1` (`test_g711_blocks.py`).

`src/v22.rs` is V.22/V.22bis with `V22_NATIVE=1`: receive filter, symbol timing, runs of data symbols, scrambler,
mapping and pulse shaping. It sends the same samples and gives the same bytes and events as the Python path; the
received symbols agree to about ten digits, because NumPy adds up in its own order (`test_v22_native.py`).

`src/hdlc.rs` is V.42 framing with `V42_NATIVE=1`, for every mode that uses V.42: received bits up to the next complete
frame, and frames as bits for the line. Both paths give the same bits, frames and counters (`test_v42_native.py`).
`src/v42bis.rs` is the data compression on top of it, both directions, with the same octets and the same errors as
`v42bis.py` (`test_v42bis.py`).

`src/v34.rs` and `src/v34rx.rs` are V.34 data mode with `V34_NATIVE=1` (`test_v34_native.py`): mapping frames both ways,
with the expansion of 9.7, scramblers, trellis detector (all the same to the last bit), and the receiver from audio to
symbols: baseband, interpolation, equalizer, carrier and clock loops and slicer, as runs of ordinary symbols
(`v34_native.py`). Python takes every symbol that is not ordinary: lost audio, too little power, clock far off,
training. In the receiver both paths add up in another order, so their numbers part in the last digits. On recorded
calls they decide the same bits. The receiver itself enlarges such a difference now and then: a change of 1e-12 to the
Python path alone grows as much. It covers linear data with a 16-state trellis, which is all our receiver asks for.

`src/v34start.rs`, the same switch: the slowest single pieces of the start-up, which are the windows of the clock fit, the
pulses of the line prediction and the fit of the far echo.

`src/v34watch.rs`, the same switch: what watches the line in data mode (`test_v34_watch_native.py`), which is the search
for S and for a network delay step. The medians and the framing are the same to the last bit, the decision error at a
displacement to about six digits.

`src/v34echo.rs`, the same switch: the search for our own echo in data mode, for one that moved and for what the
start-up did not show (`test_v34_echo_native.py`). It finds the same places and paths as the Python path; the
correlations agree to about ten digits. `src/fft.rs` is the Fourier transform it uses, for lengths that are a power of two.

`src/v92.rs` is the trellis decoder of the V.92 PCM upstream with `V92_NATIVE=1`, which the answering side needs. It
decides the same points as the Python path, to the last one (`test_v92_native.py`).

`src/v90.rs`, the same switch: the frames of V.90 downstream data both ways, and the sender of the V.92 PCM upstream. The
codewords, bits and samples are those of the Python path (`test_v90_native.py`).

`src/lib.rs` is the first piece, from before the rest: interpolation, feedback and centroid of the V.34 equalizer, used with
`V34_EQUALIZER_BACKEND=rust`.

Build it into the active Python environment (3.11 to 3.14) from the main folder:

```sh
maturin develop --release --locked --manifest-path native/equalizer/Cargo.toml
```

The tests named above compare it with the Python code; they need `lab/asterisk`, `lab/asterisk/audio-peer` and
`packaging` in `PYTHONPATH`. `Cargo.lock` pins the crates; `packaging/inventory_rust.py` collects their licenses.
The code is original and AGPL-3.0-or-later.
