//! Bell 103, V.21 and V.23: which of the two tones each sample's window holds, and the sender.
use crate::g711::encoded;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::f64::consts::PI;

/// Bell103Receiver._classify for every full window in `samples`, a byte for each: 1 the mark tone, 0 the space tone,
/// 2 neither. `tables`: mark cosine and sine, space cosine and sine. The sums are taken in the order of the
/// Python code, so both find the same to the last bit.
#[pyfunction]
fn fsk_tones<'py>(
    py: Python<'py>,
    samples: Vec<f64>,
    tables: [Vec<f64>; 4],
    least: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let window = tables[0].len();
    if window == 0 || tables.iter().any(|t| t.len() != window) {
        return Err(PyValueError::new_err("four tables of one length required"));
    }
    let waves: Vec<[f64; 4]> = (0..window)
        .map(|i| [tables[0][i], tables[1][i], tables[2][i], tables[3][i]])
        .collect();
    let tones: Vec<u8> = samples
        .windows(window)
        .map(|heard| {
            let mut sums = [0.; 4];
            for (sample, wave) in heard.iter().zip(&waves) {
                for (sum, value) in sums.iter_mut().zip(wave) {
                    *sum += sample * value;
                }
            }
            let mark = sums[0] * sums[0] + sums[1] * sums[1];
            let space = sums[2] * sums[2] + sums[3] * sums[3];
            if mark + space >= least {
                (mark >= space) as u8
            } else {
                2
            }
        })
        .collect();
    Ok(PyBytes::new(py, &tones))
}

/// Bell103StreamTransmitter.samples while it sends bits, as G.711 codewords or (`alaw` None) as levels: `count` of them.
/// `hz`: mark, space and guard tone; `levels`: of the signal and of the guard tone; `phases`: of both; `bit`: what is
/// being sent, `into` samples of its `long`; `waiting`: the bits after it. Returns also the phases, the bit, how far
/// into it, and how many of those waiting have been taken.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn fsk_send<'py>(
    py: Python<'py>,
    count: usize,
    hz: (f64, f64, f64),
    levels: (f64, f64),
    mut phases: (f64, f64),
    mut bit: bool,
    mut into: f64,
    long: f64,
    waiting: Vec<bool>,
    alaw: Option<bool>,
) -> PyResult<(Py<PyAny>, (f64, f64), bool, f64, usize)> {
    const TURN: f64 = 2. * PI;
    let (mut sent, mut taken) = (Vec::with_capacity(count), 0);
    for _ in 0..count {
        let mut value = levels.0 * phases.0.sin();
        if levels.1 != 0. {
            value += levels.1 * phases.1.sin();
            phases.1 = (phases.1 + TURN * hz.2 / 8000.) % TURN;
        }
        sent.push(value.round_ties_even() as i64);
        phases.0 = (phases.0 + TURN * if bit { hz.0 } else { hz.1 } / 8000.) % TURN;
        into += 1.;
        if into >= long {
            into -= long;
            bit = waiting.get(taken).copied().unwrap_or(true);
            taken += 1;
        }
    }
    let sent = match alaw {
        Some(alaw) => encoded(py, sent, alaw).into_any().unbind(),
        None => sent.into_pyobject(py)?.into_any().unbind(),
    };
    Ok((sent, phases, bit, into, taken.min(waiting.len())))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fsk_tones, module)?)?;
    module.add_function(wrap_pyfunction!(fsk_send, module)?)
}
