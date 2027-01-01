//! Experimental arithmetic boundary. No protocol, transport or live default.
use numpy::{Complex64, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Arithmetic over long rows, for the processor at hand: one that does four sums at once has a copy of its own.
macro_rules! wide {
    ($(#[$note:meta])* fn $name:ident($($arg:ident: $type:ty),* $(,)?) $(-> $out:ty)? $body:block) => {
        $(#[$note])*
        fn $name($($arg: $type),*) $(-> $out)? {
            #[inline(always)]
            fn plain($($arg: $type),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            fn wide($($arg: $type),*) $(-> $out)? {
                plain($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has it.
                return unsafe { wide($($arg),*) };
            }
            plain($($arg),*)
        }
    };
}

mod fft;
mod fsk;
mod g711;
mod hdlc;
mod info;
mod v22;
mod v32;
mod v34;
mod v34echo;
mod v34rx;
mod v34start;
mod v34training;
mod v34watch;
mod v42bis;
mod v90;
mod v92;

// Cache integer phases only. Fractional coordinates are never quantized.
static PHASES: OnceLock<[([f64; 17], [f64; 17]); 9]> = OnceLock::new();
fn phases() -> &'static [([f64; 17], [f64; 17]); 9] {
    PHASES.get_or_init(|| {
        let mut table = [([0.; 17], [0.; 17]); 9];
        for half in [2usize, 6, 8] {
            for n in -(half as i64)..=half as i64 {
                let angle = PI * n as f64 / half as f64;
                let index = (n + half as i64) as usize;
                table[half].0[index] = angle.cos();
                table[half].1[index] = angle.sin();
            }
        }
        table
    })
}

#[pyfunction]
#[pyo3(signature = (source, positions, half=6))]
fn interpolate<'py>(
    py: Python<'py>,
    source: PyReadonlyArray1<'py, Complex64>,
    positions: PyReadonlyArray1<'py, f64>,
    half: usize,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let z = source.as_slice()?;
    let p = positions.as_slice()?;
    if z.is_empty() || half == 0 || half > 64 || p.iter().any(|v| !v.is_finite() || v.abs() > 1e12)
    {
        return Err(PyValueError::new_err(
            "nonempty source, finite positions and support 1..64 required",
        ));
    }
    let table = phases();
    let mut result = Vec::with_capacity(p.len());
    for &position in p {
        let whole = position.floor() as i64;
        let fraction = position - position.floor();
        let direct = ![2, 6, 8].contains(&half) || fraction < 1e-7 || 1. - fraction < 1e-7;
        let nearest = i64::from(fraction > 0.5);
        let fractional_phase = fraction - nearest as f64;
        let sine = (PI * fractional_phase).sin();
        let cosine_window = (PI * fractional_phase / half as f64).cos();
        let sine_window = (PI * fractional_phase / half as f64).sin();
        let mut value = Complex64::new(0., 0.);
        for m in -(half as i64) + 1..=half as i64 {
            let distance = m as f64 - fraction;
            let angle = PI * distance;
            let weight = if direct {
                let sinc = if distance == 0. {
                    1.
                } else {
                    angle.sin() / angle
                };
                sinc * (0.5 + 0.5 * (angle / half as f64).cos())
            } else {
                let n = m - nearest;
                let sinc = if n % 2 != 0 {
                    sine / angle
                } else {
                    -sine / angle
                };
                let index = (n + half as i64) as usize;
                let window =
                    table[half].0[index] * cosine_window + table[half].1[index] * sine_window;
                sinc * (0.5 + 0.5 * window)
            };
            let index = (whole + m).clamp(0, z.len() as i64 - 1) as usize;
            value += z[index] * weight;
        }
        result.push(value);
    }
    Ok(PyArray1::from_vec(py, result))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)] // Match the existing reference kernel boundary.
fn feedback(
    mut taps: PyReadwriteArray1<'_, Complex64>,
    window: PyReadonlyArray1<'_, Complex64>,
    observed: Complex64,
    desired: Complex64,
    mu: f64,
    kp: f64,
    ki: f64,
    phase: f64,
    freq: f64,
) -> PyResult<(f64, f64)> {
    let h = taps.as_slice_mut()?;
    let w = window.as_slice()?;
    if h.is_empty() || h.len() != w.len() {
        return Err(PyValueError::new_err(
            "equal nonempty taps/window lengths required",
        ));
    }
    let energy: f64 = w.iter().map(|v| v.norm_sqr()).sum();
    let rotation = Complex64::new(phase.cos(), phase.sin());
    let correction = (desired - observed) * rotation;
    for (tap, sample) in h.iter_mut().zip(w) {
        *tap += (mu * sample.conj()) * correction / (energy + 1e-9);
    }
    if desired.norm() > 0. {
        let cross = observed * desired.conj();
        let error = cross.im.atan2(cross.re);
        let new_freq = freq + ki * error;
        Ok((phase + kp * error + new_freq, new_freq))
    } else {
        Ok((phase, freq))
    }
}

#[pyfunction]
fn centroid(taps: PyReadonlyArray1<'_, Complex64>, span: usize) -> PyResult<f64> {
    let h = taps.as_slice()?;
    if h.is_empty() || Some(h.len()) != span.checked_mul(2) {
        return Err(PyValueError::new_err("taps length must equal 2*span"));
    }
    let mut energy = 0.;
    let mut moment = 0.;
    for (index, tap) in h.iter().enumerate() {
        let e = tap.norm_sqr();
        energy += e;
        moment += index as f64 * e;
    }
    Ok(moment / (energy + 1e-12) - span as f64)
}

#[pymodule]
fn el_modem_dsp(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(interpolate, module)?)?;
    module.add_function(wrap_pyfunction!(feedback, module)?)?;
    module.add_function(wrap_pyfunction!(centroid, module)?)?;
    fsk::register(module)?;
    g711::register(module)?;
    hdlc::register(module)?;
    info::register(module)?;
    v22::register(module)?;
    v32::register(module)?;
    v34::register(module)?;
    v34echo::register(module)?;
    v34rx::register(module)?;
    v34start::register(module)?;
    v34training::register(module)?;
    v34watch::register(module)?;
    v42bis::register(module)?;
    v90::register(module)?;
    v92::register(module)?;
    module.add("EXPERIMENTAL", true)?;
    // As in dsp_native.py: raise both when a function changes how it is called.
    module.add("REVISION", 6)?;
    Ok(())
}
