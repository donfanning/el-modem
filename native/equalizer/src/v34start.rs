//! V.34 start-up: the few pieces of arithmetic that took longest in one block of audio. All of them give what the
//! Python code gives but for the order of additions; what to do with the results is decided there.
use crate::v34watch::weighed;
use numpy::{Complex64 as C, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::PI;

const ZERO: C = C { re: 0., im: 0. };

/// The Taylor series of sin(x) / x in x squared, last term first.
const SINE: [f64; 11] = {
    let mut terms = [1.; 11];
    let mut at = 10;
    while at > 0 {
        let n = 2 * (11 - at) as u32;
        terms[at - 1] = -terms[at] / (n * (n + 1)) as f64;
        at -= 1;
    }
    terms
};

/// sin(pi x) for |x| <= 1/2, to the last bit but one.
#[inline(always)]
fn sin_pi(x: f64) -> f64 {
    let angle = PI * x;
    let square = angle * angle;
    angle * SINE.iter().fold(0., |sum, term| sum * square + term)
}

/// cos(pi x) for |x| <= 1/2.
#[inline(always)]
fn cos_pi(x: f64) -> f64 {
    sin_pi(0.5 - x.abs())
}

/// The twelve taps of the windowed sinc for a place `fraction` (0..1) after a sample, first tap five samples before it.
pub struct Sinc {
    /// cos and sin of pi n / 6, and the sign of the sine there, for n = -6..=6.
    table: [[f64; 13]; 3],
}

impl Sinc {
    pub fn new() -> Self {
        let angle = |i: usize| PI * (i as f64 - 6.) / 6.;
        Self {
            table: [
                std::array::from_fn(|i| angle(i).cos()),
                std::array::from_fn(|i| angle(i).sin()),
                std::array::from_fn(|i| if i % 2 == 0 { -1. } else { 1. }),
            ],
        }
    }

    #[inline(always)]
    pub fn taps(&self, fraction: f64) -> [f64; 12] {
        let late = usize::from(fraction > 0.5);
        let phase = fraction - late as f64;
        // Tap i lies at n = i - 5 - late, counted from the nearest sample.
        let first = 1 - late;
        let [cosine, sine, sign] = &self.table;
        let (wave, near, far) = (sin_pi(phase), cos_pi(phase / 6.), sin_pi(phase / 6.));
        let mut taps = [0.; 12];
        for (i, tap) in taps.iter_mut().enumerate() {
            let distance = i as f64 - 5. - fraction;
            let window = 0.5 + 0.5 * (cosine[first + i] * near + sine[first + i] * far);
            *tap = sign[first + i] * wave / (PI * distance) * window;
        }
        if phase.abs() < 1e-7 {
            // Next to a sample the quotient loses its digits. sin(x)/x is 1 there.
            taps[5 + late] = 1.;
        }
        taps
    }
}

wide! {
    /// `line` read at its `places` plus `shift`, on the end of `out`; false when one of them is too near an end of it.
    /// `known` has the taps for the fractions of a sample met last, which come back every so many places.
    fn read_row(
        line: &[C],
        places: &[f64],
        shift: f64,
        sinc: &Sinc,
        known: &mut [(f64, [f64; 12])],
        out: &mut Vec<C>,
    ) -> bool {
        let period = known.len();
        for (column, place) in places.iter().enumerate() {
            let place = place + shift;
            let whole = place.floor();
            let first = whole - 5.;
            let near = if first >= 0. {
                line.get(first as usize..).and_then(|line| line.first_chunk())
            } else {
                None
            };
            let Some(near) = near else { return false };
            let fraction = place - whole;
            let known = &mut known[column % period];
            let same = (known.0 - fraction).abs() < 1e-13;
            if !same {
                *known = (fraction, sinc.taps(fraction));
            }
            out.push(weighed(near, &known.1));
        }
        true
    }
}

/// `v34_trn_clock.windows`: each row of `source` read at its `positions` plus `shift`, and turned by `rotation`.
/// The result is flat, row after row.
#[pyfunction]
fn v34_windows<'py>(
    py: Python<'py>,
    source: PyReadonlyArray2<'py, C>,
    positions: PyReadonlyArray2<'py, f64>,
    rotation: PyReadonlyArray1<'py, C>,
    shift: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let (source, positions) = (source.as_array(), positions.as_array());
    let (rotation, shift) = (rotation.as_slice()?, shift.as_slice()?);
    let rows = positions.nrows();
    if source.nrows() != rows || rotation.len() != rows || shift.len() != rows {
        return Err(PyValueError::new_err("one row for each symbol"));
    }
    let sinc = Sinc::new();
    let mut out = Vec::with_capacity(positions.len());
    // Half a symbol is a few samples and a simple fraction of one: every few places the fraction comes back.
    let step = if rows > 0 && positions.ncols() > 1 {
        positions[(0, 1)] - positions[(0, 0)]
    } else {
        0.
    };
    let period = (1..=64).find(|n| {
        let samples = *n as f64 * step;
        (samples - samples.round()).abs() < 1e-11
    });
    let mut known = vec![(f64::NAN, [0.; 12]); period.unwrap_or(1)];
    let contiguous = || PyValueError::new_err("contiguous rows");
    for row in 0..rows {
        let line = source.row(row).to_slice().ok_or_else(contiguous)?;
        let places = positions.row(row).to_slice().ok_or_else(contiguous)?;
        if !read_row(line, places, shift[row], &sinc, &mut known, &mut out) {
            return Err(PyValueError::new_err(
                "timing intervention exceeds retained interpolation support",
            ));
        }
        let read = out.len() - places.len();
        out[read..].iter_mut().for_each(|z| *z *= rotation[row]);
    }
    Ok(PyArray1::from_vec(py, out))
}

/// `v34_tx.rrc`, `x` in symbols.
fn rrc(x: f64, beta: f64) -> f64 {
    if x.abs() < 1e-9 {
        return 1. - beta + 4. * beta / PI;
    }
    if (x.abs() - 1. / (4. * beta)).abs() < 1e-9 {
        let angle = PI / (4. * beta);
        return beta / 2f64.sqrt() * ((1. + 2. / PI) * angle.sin() + (1. - 2. / PI) * angle.cos());
    }
    let steep = 4. * beta * x;
    ((PI * x * (1. - beta)).sin() + steep * (PI * x * (1. + beta)).cos())
        / (PI * x * (1. - steep * steep))
}

/// `v34_tx.qam_modulate_steps`: the pulses of `symbols` at the samples `start..stop`, not scaled and not on a carrier.
/// Symbol rates and 8000 samples a second have small common periods (7 samples for 3429 baud), so the same few pulse
/// phases come back: each is worked out once.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn v34_pulses<'py>(
    py: Python<'py>,
    symbols: PyReadonlyArray1<'py, C>,
    baud: f64,
    rate: f64,
    beta: f64,
    span: i64,
    delay: f64,
    start: i64,
    stop: i64,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let symbols = symbols.as_slice()?;
    if !(baud > 0. && rate > 0. && beta > 0. && delay.is_finite() && (1..=64).contains(&span)) {
        return Err(PyValueError::new_err("symbol rate, pulse or delay"));
    }
    let period = (1..=64)
        .find(|n| {
            let symbols = f64::from(*n) * baud / rate;
            (symbols - symbols.round()).abs() < 1e-9
        })
        .unwrap_or(1) as i64;
    let length = 1. / baud;
    let place_of = |sample: i64| {
        let time = sample as f64 / rate - span as f64 * length;
        let first = (time * baud - delay).floor();
        (first, (time - (first + delay) * length) / length)
    };
    let taps_at = |place: f64| -> Vec<f64> {
        (-span..=span)
            .map(|off| rrc(place - off as f64, beta))
            .collect()
    };
    // Worked out at the first samples of all, so that a waveform is the same however it is cut into blocks.
    let phases: Vec<_> = (0..period)
        .map(|sample| {
            let (_, place) = place_of(sample);
            (place, taps_at(place))
        })
        .collect();
    let mut out = Vec::with_capacity((stop - start).max(0) as usize);
    for sample in start..stop {
        let (first, place) = place_of(sample);
        let phase = &phases[sample.rem_euclid(period) as usize];
        let own;
        let taps = if (phase.0 - place).abs() < 1e-10 {
            &phase.1
        } else {
            own = taps_at(place);
            &own
        };
        let mut sum = ZERO;
        for (off, tap) in (-span..=span).zip(taps) {
            let symbol = usize::try_from(first as i64 + off).ok();
            if let Some(symbol) = symbol.and_then(|k| symbols.get(k)) {
                sum += symbol * tap;
            }
        }
        out.push(sum);
    }
    Ok(PyArray1::from_vec(py, out))
}

/// How well the best path of `count` taps from `sent` explains `heard`, for each of `places`: (the oldest sample of
/// `sent` the first row needs, the first of `heard`, how many rows are fitted, and from which to which of them it
/// counts). Row j is sent[j + count - 1], sent[j + count - 2], ... `ridge` is relative to the mean power of a column.
/// For each place the power heard in the rows that count and the power the path leaves of it.
#[pyfunction]
fn v34_echo_scores(
    sent: PyReadonlyArray1<'_, f64>,
    heard: PyReadonlyArray1<'_, f64>,
    count: usize,
    ridge: f64,
    places: Vec<(usize, usize, usize, usize, usize)>,
) -> PyResult<Vec<(f64, f64)>> {
    let (sent, heard) = (sent.as_slice()?, heard.as_slice()?);
    let mut out = Vec::with_capacity(places.len());
    // The rows around the probe's step need the same samples sent wherever the echo is looked for: one factor for all.
    let mut last = None;
    for (oldest, first, rows, from, to) in places {
        let span = oldest..oldest.saturating_add(rows).saturating_add(count) - 1;
        let sent = sent.get(span).filter(|_| count > 0 && rows > 0);
        let heard = heard.get(first..first.saturating_add(rows));
        let (Some(sent), Some(heard), true) = (sent, heard, from < to && to <= rows) else {
            return Err(PyValueError::new_err("samples sent for each heard"));
        };
        if !matches!(last, Some((key, _)) if key == (oldest, rows)) {
            let factor = factor(sent, rows, count, ridge)
                .ok_or_else(|| PyValueError::new_err("no echo path fits"))?;
            last = Some(((oldest, rows), factor));
        }
        if let Some((_, factor)) = &last {
            out.push(left_over(sent, heard, count, factor, from, to));
        }
    }
    Ok(out)
}

#[inline(always)]
fn product(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.; 8];
    let (long_a, long_b) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest = long_a.remainder().iter().zip(long_b.remainder());
    let rest: f64 = rest.map(|(x, y)| x * y).sum();
    for (x, y) in long_a.zip(long_b) {
        sums = std::array::from_fn(|i| sums[i] + x[i] * y[i]);
    }
    sums.iter().sum::<f64>() + rest
}

wide! {
    /// The Cholesky factor (lower triangle) of the normal equations of these rows; None where there is none.
    fn factor(sent: &[f64], rows: usize, count: usize, ridge: f64) -> Option<Vec<f64>> {
        // Columns are the same samples one later, so each product follows from the one up and left of it: one sample
        // more at the front, one less at the end.
        let column = |i: usize| &sent[count - 1 - i..count - 1 - i + rows];
        let mut normal = vec![0.; count * count];
        for i in 0..count {
            normal[i * count] = product(column(0), column(i));
        }
        for i in 1..count {
            for j in 1..=i {
                let (a, b) = (count - 1 - i, count - 1 - j);
                normal[i * count + j] = normal[(i - 1) * count + j - 1] + sent[a] * sent[b]
                    - sent[a + rows] * sent[b + rows];
            }
        }
        let trace: f64 = (0..count).map(|i| normal[i * count + i]).sum();
        for i in 0..count {
            normal[i * count + i] += ridge * trace / count as f64;
        }
        for i in 0..count {
            for j in 0..=i {
                let (row_i, row_j) = (i * count, j * count);
                let sum = normal[row_i + j] - product(&normal[row_i..row_i + j], &normal[row_j..row_j + j]);
                normal[row_i + j] = if i > j {
                    sum / normal[row_j + j]
                } else if sum > 0. && sum.is_finite() {
                    sum.sqrt()
                } else {
                    return None;
                };
            }
        }
        Some(normal)
    }
}

wide! {
    /// The mean power of `heard[from..to]`, and of what is left of it by the best path.
    fn left_over(sent: &[f64], heard: &[f64], count: usize, factor: &[f64], from: usize, to: usize) -> (f64, f64) {
        let column = |i: usize| &sent[count - 1 - i..count - 1 - i + heard.len()];
        let mut taps: Vec<f64> = (0..count).map(|i| product(column(i), heard)).collect();
        for i in 0..count {
            let sum = product(&factor[i * count..i * count + i], &taps[..i]);
            taps[i] = (taps[i] - sum) / factor[i * count + i];
        }
        for i in (0..count).rev() {
            taps[i] /= factor[i * count + i];
            let (tap, row) = (taps[i], &factor[i * count..i * count + i]);
            for (value, weight) in taps[..i].iter_mut().zip(row) {
                *value -= tap * weight;
            }
        }
        let heard = &heard[from..to];
        let mut left = heard.to_vec();
        for (i, tap) in taps.iter().enumerate() {
            for (value, sample) in left.iter_mut().zip(&column(i)[from..to]) {
                *value -= tap * sample;
            }
        }
        let size = heard.len() as f64;
        (product(heard, heard) / size, product(&left, &left) / size)
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(v34_windows, module)?)?;
    module.add_function(wrap_pyfunction!(v34_pulses, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_scores, module)?)
}
