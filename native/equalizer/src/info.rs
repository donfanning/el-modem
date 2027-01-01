//! INFO sequences (V.34 10.1.2.3), looked for in every packet of audio while a call starts: the carrier taken off, and
//! the bits at each place a symbol can begin searched for fill and sync. What a sequence says is for Python.
use numpy::{Complex64 as C, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Samples between two places where the carrier's phase is worked out anew.
const ANCHOR: usize = 64;

wide! {
    /// Adds what the taps give at `sum.len()` places to `sum`. The taps are `middle` and as many on one side of it as on
    /// the other, the same ones; `x` begins as many samples before the first place.
    fn low_pass(x: &[f64], middle: f64, side: &[f64], sum: &mut [f64]) {
        let (half, n) = (side.len(), sum.len());
        for (sum, x) in sum.iter_mut().zip(&x[half..half + n]) {
            *sum += middle * x;
        }
        for (k, tap) in side.iter().enumerate() {
            let (before, after) = (&x[half - 1 - k..half - 1 - k + n], &x[half + 1 + k..half + 1 + k + n]);
            for ((sum, a), b) in sum.iter_mut().zip(before).zip(after) {
                *sum += tap * (a + b);
            }
        }
    }
}

/// InfoDemodulator._baseband: `x` without its carrier (`turn` radians a sample), through a filter of an odd number of
/// `taps`, the same on both sides of the middle one.
#[pyfunction]
fn info_baseband<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    turn: f64,
    taps: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let (x, taps) = (x.as_slice()?, taps.as_slice()?);
    if taps.len() % 2 == 0 || !turn.is_finite() {
        return Err(PyValueError::new_err(
            "a filter without a middle, or no carrier",
        ));
    }
    let half = taps.len() / 2;
    let side = &taps[half + 1..];
    let (mut re, mut im) = (vec![0.; x.len() + 2 * half], vec![0.; x.len() + 2 * half]);
    let step = C::new(turn.cos(), -turn.sin());
    for (block, part) in x.chunks(ANCHOR).enumerate() {
        let (at, angle) = (block * ANCHOR, turn * (block * ANCHOR) as f64);
        let mut carrier = C::new(angle.cos(), -angle.sin());
        for (i, v) in part.iter().enumerate() {
            re[half + at + i] = v * carrier.re;
            im[half + at + i] = v * carrier.im;
            carrier *= step;
        }
    }
    let (mut out_re, mut out_im) = (vec![0.; x.len()], vec![0.; x.len()]);
    low_pass(&re, taps[half], side, &mut out_re);
    low_pass(&im, taps[half], side, &mut out_im);
    Ok(PyArray1::from_iter(
        py,
        out_re
            .into_iter()
            .zip(out_im)
            .map(|(re, im)| C::new(re, im)),
    ))
}

/// InfoDemodulator.decode_baseband up to the bits: where `pattern` stands in the bits read at each of `phases` places in
/// a symbol of `symbol` samples, followed by enough bits for the shortest sequence, `least` with the pattern. Returns
/// the phase, the bit it begins with, and up to `most` bits from there.
#[pyfunction]
fn info_scan(
    z: PyReadonlyArray1<'_, C>,
    symbol: f64,
    phases: usize,
    pattern: Vec<u8>,
    least: usize,
    most: usize,
) -> PyResult<Vec<(usize, usize, Vec<u8>)>> {
    let z = z.as_slice()?;
    if pattern.is_empty()
        || pattern.len() > 32
        || least < pattern.len()
        || most < least
        || !(symbol >= 1. && symbol.is_finite())
    {
        return Err(PyValueError::new_err("nothing to look for"));
    }
    let mut found = Vec::new();
    let count = ((z.len() as f64 - 1.) / symbol) as i64 - 1;
    if count < 2 || z.len() < 2 {
        return Ok(found);
    }
    let count = count as usize;
    let mask = u32::MAX >> (32 - pattern.len());
    let wanted = pattern
        .iter()
        .fold(0u32, |all, &bit| all << 1 | u32::from(bit != 0));
    let mut bits = vec![0u8; count - 1];
    for phase in 0..phases {
        let first = phase as f64 * symbol / phases as f64;
        let value = |k: usize| {
            let at = first + k as f64 * symbol;
            let i = (at as usize).min(z.len() - 2);
            let part = at - i as f64;
            z[i] * (1. - part) + z[i + 1] * part
        };
        let (mut before, mut last) = (value(0), 0u32);
        let from = found.len();
        for (k, bit) in bits.iter_mut().enumerate() {
            let now = value(k + 1);
            *bit = u8::from(now.re * before.re + now.im * before.im < 0.);
            before = now;
            last = last << 1 | u32::from(*bit);
            if k + 1 >= pattern.len() && last & mask == wanted {
                found.push((phase, k + 1 - pattern.len(), Vec::new()));
            }
        }
        while found.len() > from && found[found.len() - 1].1.saturating_add(least) > bits.len() {
            found.pop();
        }
        for (_, at, whole) in &mut found[from..] {
            *whole = bits[*at..bits.len().min(at.saturating_add(most))].to_vec();
        }
    }
    Ok(found)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(info_baseband, module)?)?;
    module.add_function(wrap_pyfunction!(info_scan, module)?)
}
