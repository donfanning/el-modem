//! V.42 framing (HDLC): received bits up to the next complete frame, and a frame as bits for the line.
//!
//! Python (v42_lapm.py, `_Hdlc`) owns the state and does everything a frame causes. All integers: both give the same.
use pyo3::{prelude::*, types::PyBytes};

/// FCS-16 of V.42 8.1.1.6.1: reflected 0x1021, initial 0xFFFF, complemented.
fn fcs(data: &[u8]) -> u16 {
    !data.iter().fold(0xFFFF, |crc, byte| {
        (0..8).fold(crc ^ u16::from(*byte), |crc, _| {
            (crc >> 1) ^ if crc & 1 == 1 { 0x8408 } else { 0 }
        })
    })
}

/// The bits of one or more octets, lowest first.
fn octets(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8)
        .map(|octet| octet.iter().rev().fold(0, |value, bit| value << 1 | bit))
        .collect()
}

/// What `_Hdlc.push` gives at a closing flag: None where that is nothing, else the frame (None: no whole octets) and
/// whether its FCS is right.
#[allow(clippy::type_complexity)]
fn closed(held: &[u8]) -> Option<(Option<Vec<u8>>, bool)> {
    if held.len() < 7 + 24 {
        return None;
    }
    let data = &held[..held.len() - 7]; // without the flag's leading zero and six ones
    if data.len() % 8 != 0 {
        return Some((None, false));
    }
    let raw = octets(data);
    if raw.len() < 4 {
        return None;
    }
    let (frame, sum) = raw.split_at(raw.len() - 2);
    let sequenced = frame[1] & 1 == 0 || frame[1] & 3 == 1;
    if raw.len() < if sequenced { 5 } else { 4 } {
        return None;
    }
    Some((
        Some(frame.to_vec()),
        fcs(frame) == u16::from_le_bytes([sum[0], sum[1]]),
    ))
}

/// `_Hdlc.push` for the bits from `start` on, up to and including the one that completes a frame.
/// `state`: ones, active, flag gap, flags, continuous flags, most continuous flags, overlong. `held`: the frame's bits
/// so far. Returns (next bit, state, held, frame): frame is None where the bits ran out first.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn hdlc_run<'py>(
    py: Python<'py>,
    bits: &[u8],
    start: usize,
    state: (u64, bool, u64, u64, u64, u64, u64),
    held: &[u8],
    most: usize,
) -> (
    usize,
    (u64, bool, u64, u64, u64, u64, u64),
    Bound<'py, PyBytes>,
    Option<(Option<Bound<'py, PyBytes>>, bool)>,
) {
    let (mut ones, mut active, mut gap, mut flags, mut run, mut longest, mut overlong) = state;
    let mut held: Vec<u8> = held.iter().map(|bit| u8::from(*bit != 0)).collect();
    let mut next = bits.len();
    let mut frame = None;
    for (index, bit) in bits.iter().enumerate().skip(start) {
        if gap < 9 {
            gap += 1;
        }
        let mut kept = None;
        if *bit != 0 {
            ones += 1;
            if ones <= 6 {
                kept = Some(1);
            } else {
                active = false; // abort, or idle marks
                held.clear();
            }
        } else {
            match std::mem::take(&mut ones) {
                5 => {} // a stuffed zero
                6 => {
                    flags += 1;
                    run = if gap == 7 || gap == 8 { run + 1 } else { 1 };
                    longest = longest.max(run);
                    gap = 0;
                    if active {
                        frame = closed(&held);
                    }
                    active = true;
                    held.clear();
                }
                _ => kept = Some(0),
            }
        }
        if let (true, Some(bit)) = (active, kept) {
            held.push(bit);
            if held.len() > most {
                held.clear();
                active = false;
                overlong += 1;
            }
        }
        if frame.is_some() {
            next = index + 1;
            break;
        }
    }
    (
        next,
        (ones, active, gap, flags, run, longest, overlong),
        PyBytes::new(py, &held),
        frame.map(|(frame, ok)| (frame.map(|frame| PyBytes::new(py, &frame)), ok)),
    )
}

/// A flag and `_stuffed(frame)`: the frame with its FCS and a zero after every five ones, one byte per bit.
#[pyfunction]
fn hdlc_frame<'py>(py: Python<'py>, frame: &[u8]) -> Bound<'py, PyBytes> {
    let mut bits = vec![0, 1, 1, 1, 1, 1, 1, 0];
    let mut ones = 0;
    for byte in frame.iter().copied().chain(fcs(frame).to_le_bytes()) {
        for shift in 0..8 {
            let bit = byte >> shift & 1;
            bits.push(bit);
            ones = if bit == 1 { ones + 1 } else { 0 };
            if ones == 5 {
                bits.push(0);
                ones = 0;
            }
        }
    }
    PyBytes::new(py, &bits)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(hdlc_run, module)?)?;
    module.add_function(wrap_pyfunction!(hdlc_frame, module)?)
}
