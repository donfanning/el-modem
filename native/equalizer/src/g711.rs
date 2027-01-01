//! G.711 for whole packets: codewords to levels and their power, levels to codewords.
use numpy::PyReadonlyArray1;
use pyo3::{prelude::*, types::PyBytes, types::PyList};

fn ulaw_level(code: u8) -> i16 {
    let value = !code;
    let size = (((value & 0x0f) as i16) << 3) + 0x84;
    let size = (size << ((value & 0x70) >> 4)) - 0x84;
    if value & 0x80 != 0 {
        -size
    } else {
        size
    }
}

fn alaw_level(code: u8) -> i16 {
    let value = code ^ 0x55;
    let segment = (value & 0x70) >> 4;
    let step = ((value & 0x0f) as i16) << 4;
    let size = match segment {
        0 => step + 8,
        _ => (step + 0x108) << (segment - 1),
    };
    if code & 0x80 != 0 {
        size
    } else {
        -size
    }
}

fn ulaw_code(level: i64) -> u8 {
    let sign = if level < 0 { 0x80 } else { 0 };
    let size = level.unsigned_abs().min(32635) as u32 + 0x84;
    let exponent = 24 - size.leading_zeros(); // of its highest bit, from 128 on
    let mantissa = (size >> (exponent + 3)) & 0x0f;
    !(sign | (exponent << 4) | mantissa) as u8
}

fn alaw_code(level: i64) -> u8 {
    let level = level.clamp(-32768, 32767) as i32;
    let (mask, size) = if level >= 0 {
        (0xd5, level as u32)
    } else {
        (0x55, (-level - 1) as u32)
    };
    let segment = 24 - (size | 0xff).leading_zeros(); // 0 up to 255, one more for every bit above
    let step = size >> if segment < 2 { 4 } else { segment + 3 };
    (((segment << 4) | (step & 0x0f)) ^ mask) as u8
}

/// The levels of the codewords in `payload`, as 16-bit little-endian PCM, and the sum of their squares.
#[pyfunction]
fn g711_decode<'py>(py: Python<'py>, payload: &[u8], alaw: bool) -> (Bound<'py, PyBytes>, u64) {
    let level = if alaw { alaw_level } else { ulaw_level };
    let (mut pcm, mut power) = (Vec::with_capacity(2 * payload.len()), 0);
    for &code in payload {
        let level = level(code);
        pcm.extend_from_slice(&level.to_le_bytes());
        power += (level as i64 * level as i64) as u64;
    }
    (PyBytes::new(py, &pcm), power)
}

/// The codewords of `levels`.
pub fn encoded(
    py: Python<'_>,
    levels: impl IntoIterator<Item = i64>,
    alaw: bool,
) -> Bound<'_, PyBytes> {
    let code = if alaw { alaw_code } else { ulaw_code };
    PyBytes::new(py, &levels.into_iter().map(code).collect::<Vec<u8>>())
}

/// The codewords of `samples`, a list of whole numbers; None if there is anything else in it.
#[pyfunction]
fn g711_encode<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyList>,
    alaw: bool,
) -> Option<Bound<'py, PyBytes>> {
    let code = if alaw { alaw_code } else { ulaw_code };
    let codes: Option<Vec<u8>> = samples
        .iter()
        .map(|sample| sample.extract::<i64>().ok().map(code))
        .collect();
    Some(PyBytes::new(py, &codes?))
}

/// The codewords of a signal: each of its `samples` rounded, half to even, and held to 16 bits.
#[pyfunction]
fn g711_encode_signal<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'py, f64>,
    alaw: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let levels = samples.as_slice()?.iter();
    let whole = levels.map(|level| level.round_ties_even().clamp(-32768., 32767.) as i64);
    Ok(encoded(py, whole, alaw))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(g711_decode, module)?)?;
    module.add_function(wrap_pyfunction!(g711_encode, module)?)?;
    module.add_function(wrap_pyfunction!(g711_encode_signal, module)?)
}
