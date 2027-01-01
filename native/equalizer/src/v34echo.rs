//! V.34 data mode, the search for our own echo: whether it moved, and what of it the probe did not show (v34_echo.py).
//! Only the arithmetic; what it means is decided there.
use crate::fft::{backward, forward, Parts};
use crate::v34watch::{median, slide};
use numpy::{
    Complex64 as C, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray1,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::PI;

const ZERO: C = C { re: 0., im: 0. };
/// From the median distance to the standard deviation of noise.
const SIGMA: f64 = 1.4826;

fn refused<T>(why: &'static str) -> PyResult<T> {
    Err(PyValueError::new_err(why))
}

/// Whether the power of `sent` times `window` is spread over more than `least` of the frequencies of its transform: the
/// square of the sum of the power spectrum against the sum of its square.
#[pyfunction]
fn v34_broadband(
    sent: PyReadonlyArray1<'_, f64>,
    window: PyReadonlyArray1<'_, f64>,
    least: f64,
) -> PyResult<bool> {
    let (sent, window) = (sent.as_slice()?, window.as_slice()?);
    let n = sent.len();
    if n == 0 || window.len() != n || n > 1 << 18 {
        return refused("a window as long as the signal");
    }
    let shaped: Vec<f64> = sent.iter().zip(window).map(|(a, b)| a * b).collect();
    let (mut z, mut spare) = (Parts::default(), Parts::default());
    let (total, squares) = powers_at_length(&shaped, &mut z, &mut spare);
    Ok(total > 0. && total * total > least * (n / 2 + 1) as f64 * squares)
}

/// The sum of the power spectrum of a signal and of its square, for the transform of its own length, whatever that is
/// (v34_echo._power_sums). They come from its correlation with itself, and that from a longer spectrum of a length that
/// is quick: the second sum is the square of the correlation, with what comes round from the other end.
fn powers_at_length(signal: &[f64], z: &mut Parts, spare: &mut Parts) -> (f64, f64) {
    let (n, length) = (signal.len(), signal.len() as f64);
    // The frequencies without a mirror image: 0 and half the sampling rate.
    let (even, odd) = signal.chunks(2).fold((0., 0.), |(a, b), pair| {
        (a + pair[0], b + pair.get(1).copied().unwrap_or(0.))
    });
    let last = if n % 2 == 0 { even - odd } else { 0. };
    let ends = [(even + odd).powi(2), last.powi(2)];
    let energy = dot(signal, signal);
    let size = (3 * n).next_power_of_two().max(32);
    forward(signal, size, z, spare);
    let turn = C::from_polar(1., 2. * PI * n as f64 / size as f64);
    let round = squares(&z.re, &z.im, turn, size) / size as f64;
    (
        (length * energy + ends[0] + ends[1]) / 2.,
        (length * round + ends[0].powi(2) + ends[1].powi(2)) / 2.,
    )
}

wide! {
    /// The sum over all frequencies k of power(k)^2 (1 + 2 cos(k angle of `turn`)), from the half of them there is.
    fn squares(re: &[f64], im: &[f64], turn: C, size: usize) -> f64 {
        const WIDE: usize = 16;
        let power = |k: usize| re[k] * re[k] + im[k] * im[k];
        let last = turn.powu(size as u32 / 2).re;
        let ends = power(0).powi(2) * 3. + power(size / 2).powi(2) * (1. + 2. * last);
        let mut sums = [0.; WIDE];
        let mut left = 0.;
        let steps: [C; WIDE] = std::array::from_fn(|i| turn.powu(i as u32));
        let (cos, sin) = (steps.map(|z| z.re), steps.map(|z| z.im));
        let rows = re[1..size / 2].chunks(WIDE).zip(im[1..size / 2].chunks(WIDE));
        for (block, (re, im)) in rows.enumerate() {
            let begin = C::from_polar(1., turn.arg() * (1 + block * WIDE) as f64);
            if let (Ok(re), Ok(im)) = (<&[f64; WIDE]>::try_from(re), <&[f64; WIDE]>::try_from(im)) {
                sums = std::array::from_fn(|i| {
                    let power = re[i] * re[i] + im[i] * im[i];
                    sums[i] + power * power * (1. + 2. * (begin.re * cos[i] - begin.im * sin[i]))
                });
            } else {
                for (i, (re, im)) in re.iter().zip(im).enumerate() {
                    let power = re * re + im * im;
                    left += power * power * (1. + 2. * (begin.re * cos[i] - begin.im * sin[i]));
                }
            }
        }
        ends + 2. * (sums.iter().sum::<f64>() + left)
    }
}

/// What the echo `modelled` for some stretch of our transmit has in common with what arrived, at every offset, and the
/// energy of that echo.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v34_echo_lags<'py>(
    py: Python<'py>,
    modelled: PyReadonlyArray1<'py, f64>,
    heard: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (echo, heard) = (modelled.as_slice()?, heard.as_slice()?);
    if heard.is_empty() || echo.len() < heard.len() {
        return refused("an echo for every offset");
    }
    let count = echo.len() + 1 - heard.len();
    let common = if heard.len() < 256 {
        let mut common = vec![0.; count];
        slide(echo, heard, &mut common);
        common
    } else {
        correlation(echo, heard, count) // the same for less
    };
    let mut sums = Vec::with_capacity(echo.len() + 1);
    let mut sum = 0.;
    sums.push(sum);
    for value in echo {
        sum += value * value;
        sums.push(sum);
    }
    let energy = sums[heard.len()..].iter().zip(&sums).map(|(b, a)| b - a);
    let energy = PyArray1::from_vec(py, energy.collect());
    Ok((PyArray1::from_vec(py, common), energy))
}

/// The first `count` of the sums of echo[k + i] * heard[i], by way of the spectra.
fn correlation(echo: &[f64], heard: &[f64], count: usize) -> Vec<f64> {
    let size = echo.len().next_power_of_two();
    let (mut a, mut b, mut spare) = (Parts::default(), Parts::default(), Parts::default());
    forward(echo, size, &mut a, &mut spare);
    forward(heard, size, &mut b, &mut spare);
    let (left, right) = (a.re.iter_mut().zip(&mut a.im), b.re.iter().zip(&b.im));
    for ((re, im), (c, s)) in left.zip(right) {
        (*re, *im) = (*re * c + *im * s, *im * c - *re * s);
    }
    let mut out = vec![];
    backward(&mut a, size, &mut out, &mut spare);
    out.truncate(count);
    out
}

wide! {
    fn add(sums: &mut [f64], more: &[f64]) {
        for (sum, more) in sums.iter_mut().zip(more) {
            *sum += more;
        }
    }
}

wide! {
    /// The first of the largest values; None with one that is no number.
    fn largest(values: &[f64]) -> Option<usize> {
        const WIDE: usize = 8;
        let mut tops = [f64::NEG_INFINITY; WIDE];
        let mut sound = [0.; WIDE];                              // stays 0 for finite values only
        let rows = values.chunks_exact(WIDE);
        let mut top = f64::NEG_INFINITY;
        for value in rows.remainder() {
            top = if *value > top { *value } else { top };
            sound[0] += 0. * value;
        }
        for row in rows {
            let row: &[f64; WIDE] = row.try_into().unwrap();
            tops = std::array::from_fn(|i| if row[i] > tops[i] { row[i] } else { tops[i] });
            sound = std::array::from_fn(|i| sound[i] + 0. * row[i]);
        }
        if sound.iter().any(|v| *v != 0.) {
            return None;
        }
        let top = tops.into_iter().fold(top, f64::max);
        values.iter().position(|v| *v == top)
    }
}

wide! {
    /// How many of the values are `least` or more.
    fn at_least(values: &[f64], least: f64) -> usize {
        values.iter().filter(|v| **v >= least).count()
    }
}

wide! {
    /// How many of the values are within `reach` of `middle`.
    fn within(values: &[f64], middle: f64, reach: f64) -> usize {
        values.iter().filter(|v| (**v - middle).abs() <= reach).count()
    }
}

/// The median of the values and the noise's standard deviation about it, where that is no more than `most(median)`;
/// else None. Counting tells most cases apart for less than finding the second median. Changes the order.
fn quiet(values: &mut [f64], most: impl Fn(f64) -> f64) -> Option<(f64, f64)> {
    let middle = median(values);
    let most = most(middle);
    let near = most / SIGMA * (1. + 1e-9);
    if most.is_nan() || most <= 0. || 2 * within(values, middle, near) < values.len() {
        return None;
    }
    for value in values.iter_mut() {
        *value = (*value - middle).abs();
    }
    let sigma = SIGMA * median(values);
    (sigma > 0. && sigma <= most).then_some((middle, sigma))
}

wide! {
    fn scores(common: &[f64], energy: &[f64], out: &mut [f64]) {
        for ((out, common), energy) in out.iter_mut().zip(common).zip(energy) {
            *out = common / energy.sqrt();
        }
    }
}

wide! {
    fn gains(common: &[f64], energy: &[f64], out: &mut [f64]) {
        for ((out, common), energy) in out.iter_mut().zip(common).zip(energy) {
            *out = 2. * common - energy;
        }
    }
}

/// The offset in `places` where an echo of the known size explains most of what arrived, if that is not the one in use
/// (`here`, or two samples from it) and stands out: by `bars` times the noise above the median and above `here`, in
/// correlation per root energy. The noise of a correlation grows with the transmit behind it; offsets with next to none
/// say nothing at all.
fn place(
    common: &[f64],
    energy: &[f64],
    places: std::ops::Range<usize>,
    here: usize,
    size: (f64, f64),
    bars: (f64, f64),
    work: &mut Vec<f64>,
) -> Option<usize> {
    let first = places.start;
    let (common, energy, here) = (&common[places.clone()], &energy[places], here - first);
    work.resize(common.len(), 0.);
    gains(common, energy, work);
    let best = largest(work)?;
    if best.abs_diff(here) <= 2 || work[best] <= work[here].max(0.) {
        return None;
    }
    let floor = 1e-3 * energy[largest(energy)?];
    let known = size.0 * energy[best] <= common[best] && common[best] <= size.1 * energy[best];
    if !(known && energy[best] > floor && energy[here] > floor) {
        return None;
    }
    scores(common, energy, work);
    let (there, now) = (work[best], work[here]);
    if at_least(energy, floor) < energy.len() || energy.contains(&floor) {
        let mut heard = energy.iter().map(|e| *e > floor);
        work.retain(|_| heard.next().unwrap());
    }
    quiet(work, |middle| {
        ((there - middle) / bars.0).min((there - now) / bars.1)
    })?;
    Some(first + best)
}

type Arrays<'py> = Vec<PyReadonlyArray1<'py, f64>>;

/// `FarEchoCanceller._supported`: the first place for the echo that the latest 1, 2, 4... packets speak for, after the
/// latest `after` were looked at. For each packet, the newest first: `v34_echo_lags`, and the first offset with
/// transmit behind it; `right` is one past the last. `here`: the offset in use. `size`: the smallest and largest share
/// of the known echo that is taken for it. `bars`: how far the place has to stand above the noise, and above `here`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn v34_echo_moved(
    common: Arrays<'_>,
    energy: Arrays<'_>,
    lefts: Vec<usize>,
    right: usize,
    here: usize,
    size: (f64, f64),
    bars: (f64, f64),
    after: usize,
) -> PyResult<Option<(usize, usize)>> {
    let length = common.first().map_or(0, |first| first.len().unwrap_or(0));
    if energy.len() != common.len() || lefts.len() != common.len() || right > length {
        return refused("the same offsets for every packet");
    }
    let (mut c, mut e) = (vec![0.; length], vec![0.; length]);
    let mut gain = vec![0.; length];
    for (count, ((common, energy), left)) in common
        .iter()
        .zip(&energy)
        .zip(&lefts)
        .enumerate()
        .map(|(i, v)| (i + 1, v))
    {
        let (common, energy) = (common.as_slice()?, energy.as_slice()?);
        if common.len() != length || energy.len() != length {
            return refused("the same offsets for every packet");
        }
        add(&mut c, common);
        add(&mut e, energy);
        if count.is_power_of_two() && count > after && *left <= here && here < right {
            if let Some(best) = place(&c, &e, *left..right, here, size, bars, &mut gain) {
                return Ok(Some((count, best)));
            }
        }
        if (count + 1).next_power_of_two() > lefts.len() {
            break; // nothing more is looked at
        }
    }
    Ok(None)
}

/// `FarEchoCanceller._missed`: the first place for the echo that the correlation with the decision error over the latest
/// 1, 2, 4... batches speaks for, after the latest `after` were looked at. For each batch, the newest first: the
/// correlation by offset, and the offsets with transmit behind it. At the place in use (`here`) it has to be as far below
/// the median as it is above at the new one (at least half of that); a place less than `apart` away does not count.
/// Returns how many batches, the place, how much more it has than `here`, and by how many times the noise it stands out.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v34_echo_missed(
    common: Arrays<'_>,
    places: Vec<(usize, usize)>,
    here: usize,
    apart: usize,
    bars: (f64, f64),
    after: usize,
) -> PyResult<Option<(usize, usize, f64, f64)>> {
    let length = common.first().map_or(0, |first| first.len().unwrap_or(0));
    if places.len() != common.len() {
        return refused("the offsets for every batch");
    }
    let batches = common.len();
    let mut sums = vec![0.; length];
    let (mut left, mut right) = (0, length);
    let mut work = vec![];
    for (i, (common, places)) in common.iter().zip(&places).enumerate() {
        let (count, common) = (i + 1, common.as_slice()?);
        if common.len() != length {
            return refused("the same offsets for every batch");
        }
        add(&mut sums, common);
        (left, right) = (left.max(places.0), right.min(places.1));
        if count.is_power_of_two() {
            if !(left <= here && here < right) {
                break;
            }
            let valid = &sums[left..right];
            let (Some(best), now) = (largest(valid), sums[here]) else {
                continue;
            };
            let (place, there) = (left + best, valid[best]);
            // The median lies at a third of their sum or higher: then half of the values do.
            let third = (there + 2. * now) / 3. - 1e-9 * (there.abs() + now.abs());
            if count > after
                && place.abs_diff(here) >= apart
                && 2 * at_least(valid, third) >= valid.len()
            {
                work.clear();
                work.extend_from_slice(valid);
                let found = quiet(&mut work, |middle| {
                    ((there - middle) / bars.0).min((there - now) / bars.1)
                });
                if let Some((middle, sigma)) = found {
                    if there - middle <= -2. * (now - middle) {
                        let height = (there - middle) / sigma;
                        return Ok(Some((count, place, there - now, height)));
                    }
                }
            }
        }
        if (count + 1).next_power_of_two() > batches {
            break;
        }
    }
    Ok(None)
}

wide! {
    fn shares(common: &[f64], energy: &[f64], out: &mut [f64]) {
        for ((out, common), energy) in out.iter_mut().zip(common).zip(energy) {
            *out = common / if *energy > 1e-9 { *energy } else { 1e-9 };
        }
    }
}

/// How much of the known echo there is at each offset over the latest `spans[i]` packets, a row for each; `common` and
/// `energy` (`v34_echo_lags`) with the newest first.
#[pyfunction]
fn v34_echo_shares<'py>(
    py: Python<'py>,
    common: Arrays<'py>,
    energy: Arrays<'py>,
    spans: Vec<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let length = common.first().map_or(0, |first| first.len().unwrap_or(0));
    if energy.len() != common.len() || spans.iter().any(|n| *n == 0 || *n > common.len()) {
        return refused("as many packets as the longest span");
    }
    let (mut c, mut e) = (vec![0.; length], vec![0.; length]);
    let out = PyArray2::zeros(py, [spans.len(), length], false);
    let mut rows = out.readwrite();
    let rows = rows.as_slice_mut()?;
    let last = spans.iter().max().copied().unwrap_or(0);
    for (i, (common, energy)) in common.iter().zip(&energy).take(last).enumerate() {
        let (common, energy) = (common.as_slice()?, energy.as_slice()?);
        if common.len() != length || energy.len() != length {
            return refused("the same offsets for every packet");
        }
        add(&mut c, common);
        add(&mut e, energy);
        for (span, row) in spans.iter().zip(rows.chunks_exact_mut(length.max(1))) {
            if *span == i + 1 {
                shares(&c, &e, row);
            }
        }
    }
    Ok(out)
}

/// The smallest and the largest value; None with one that is not finite.
fn extent(mut values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    values.try_fold((f64::INFINITY, f64::NEG_INFINITY), |(least, most), v| {
        v.is_finite().then(|| (least.min(v), most.max(v)))
    })
}

/// `KnownSignalEcho._correlate`: decision errors (centre, carrier phase, error of each symbol) put where the taps read
/// them, shared between the two samples around, and moved back up to the line. `carrier`: radians per sample.
/// Returns the first sample, the wave, and the power of the errors summed.
#[pyfunction]
fn v34_error_wave<'py>(
    py: Python<'py>,
    symbols: PyReadonlyArray2<'py, f64>,
    offsets: PyReadonlyArray1<'py, f64>,
    taps: PyReadonlyArray1<'py, C>,
    carrier: f64,
) -> PyResult<(i64, Bound<'py, PyArray1<f64>>, f64)> {
    let (offsets, taps) = (offsets.as_slice()?, taps.as_slice()?);
    if symbols.as_array().ncols() != 4 {
        return refused("centre, carrier phase and error of each symbol");
    }
    let symbols: Vec<(f64, f64, C)> = symbols
        .as_slice()?
        .chunks_exact(4)
        .map(|row| (row[0], row[1], C::new(row[2], row[3])))
        .collect();
    if symbols.is_empty() || taps.is_empty() || offsets.len() != taps.len() {
        return refused("symbols, and an offset for each tap");
    }
    let centres = extent(symbols.iter().map(|symbol| symbol.0));
    let (Some(centres), Some(reach)) = (centres, extent(offsets.iter().copied())) else {
        return refused("finite places");
    };
    let (least, most) = (centres.0 + reach.0, centres.1 + reach.1);
    if !matches!(most - least, 0.0..=1e6) {
        return refused("symbols of one stretch");
    }
    let first = least.floor();
    let mut total = vec![ZERO; (most.floor() - first) as usize + 2];
    let turned: Vec<_> = symbols
        .iter()
        .map(|(centre, phase, error)| (*centre, error.conj() * C::new(phase.cos(), -phase.sin())))
        .collect();
    spread_out(&turned, first, offsets, taps, &mut total);
    let step = C::from_polar(1., carrier);
    let mut wave = Vec::with_capacity(total.len());
    for (part, block) in total.chunks(32).enumerate() {
        let mut turn = C::from_polar(1., carrier * (first + 32. * part as f64));
        for sum in block {
            wave.push(sum.re * turn.re + sum.im * turn.im);
            turn *= step;
        }
    }
    let power = symbols.iter().map(|symbol| symbol.2.norm_sqr()).sum();
    Ok((first as i64, PyArray1::from_vec(py, wave), power))
}

wide! {
    /// Adds each symbol's error times each tap at its centre + offset, shared between the samples on both sides.
    /// `total` begins at the sample `first` and has room for every place, less than 2^31 of them.
    fn spread_out(symbols: &[(f64, C)], first: f64, offsets: &[f64], taps: &[C], total: &mut [C]) {
        const WIDE: usize = 8;
        let row = |of: &dyn Fn(usize) -> f64, at: usize| std::array::from_fn(|i| if at + i < taps.len() { of(at + i) } else { 0. });
        let rows: Vec<[[f64; WIDE]; 3]> = (0..taps.len())
            .step_by(WIDE)
            .map(|at| [row(&|i| offsets[i], at), row(&|i| taps[i].re, at), row(&|i| taps[i].im, at)])
            .collect();
        let mut after = vec![ZERO; total.len()];                 // for the sample after each: added at the end
        for (centre, error) in symbols {
            let mut left = taps.len();
            for [offsets, tap_re, tap_im] in &rows {
                let place: [f64; WIDE] = std::array::from_fn(|i| centre + offsets[i]);
                let whole = place.map(f64::floor);
                let part: [f64; WIDE] = std::array::from_fn(|i| place[i] - whole[i]);
                let re: [f64; WIDE] = std::array::from_fn(|i| error.re * tap_re[i] - error.im * tap_im[i]);
                let im: [f64; WIDE] = std::array::from_fn(|i| error.re * tap_im[i] + error.im * tap_re[i]);
                // SAFETY: a whole number from 0 to 2^31.
                let at: [i32; WIDE] = std::array::from_fn(|i| unsafe { (whole[i] - first).clamp(0., 2e9).to_int_unchecked() });
                let (next_re, next_im): ([f64; WIDE], [f64; WIDE]) =
                    (std::array::from_fn(|i| re[i] * part[i]), std::array::from_fn(|i| im[i] * part[i]));
                let (near_re, near_im): ([f64; WIDE], [f64; WIDE]) =
                    (std::array::from_fn(|i| re[i] * (1. - part[i])), std::array::from_fn(|i| im[i] * (1. - part[i])));
                for i in 0..left.min(WIDE) {
                    let at = at[i] as usize;
                    total[at] += C::new(near_re[i], near_im[i]);
                    after[at] += C::new(next_re[i], next_im[i]);
                }
                left = left.saturating_sub(WIDE);
            }
        }
        for (total, after) in total[1..].iter_mut().zip(&after) {
            *total += after;
        }
    }
}

/// `PathLearner.add`: takes one batch into `common` (the correlation of the error with our transmit, as half a spectrum)
/// and `power` (of our transmit). `path`: where in `sent` the transmit for its last tap begins, the taps, and the power
/// with which the equalizer hears it. Returns what taking that echo away as well would have done for this batch: twice
/// what it has in common with the error, and the mean power it brings.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v34_echo_batch(
    wave: PyReadonlyArray1<'_, f64>,
    sent: PyReadonlyArray1<'_, f64>,
    mut common: PyReadwriteArray1<'_, C>,
    mut power: PyReadwriteArray1<'_, f64>,
    path: Option<(usize, PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>)>,
) -> PyResult<Option<(f64, f64)>> {
    let (wave, sent) = (wave.as_slice()?, sent.as_slice()?);
    let (common, power) = (common.as_slice_mut()?, power.as_slice_mut()?);
    let size = 2 * power.len().saturating_sub(1);
    if !size.is_power_of_two() || size < 32 || common.len() != power.len() {
        return refused("half a spectrum");
    }
    if sent.is_empty() || sent.len() > size || wave.len() > size {
        return refused("no more than a transform takes");
    }
    let (mut own, mut error, mut spare) = (Parts::default(), Parts::default(), Parts::default());
    forward(sent, size, &mut own, &mut spare);
    forward(wave, size, &mut error, &mut spare);
    let mut fresh = vec![0.; power.len()];
    let parts = own.re.iter().zip(&own.im);
    for (fresh, (re, im)) in fresh.iter_mut().zip(parts) {
        *fresh = (re * re + im * im) / sent.len() as f64;
    }
    let gain = match &path {
        None => None,
        Some((skip, taps, heard)) => {
            let (taps, heard) = (taps.as_slice()?, heard.as_slice()?);
            let path: Vec<f64> = taps.iter().rev().copied().collect();
            let long = skip.checked_add((wave.len() + path.len()).saturating_sub(1));
            let Some(near) = long.and_then(|end| sent.get(*skip..end)) else {
                return refused("transmit for the whole path");
            };
            if path.is_empty() || heard.len() != power.len() {
                return refused("a path, and what is heard of it");
            }
            let mut echo = vec![0.; wave.len()];
            slide(near, &path, &mut echo);
            // Every frequency but the first and the last stands for its mirror image too.
            let half = size / 2;
            let brought = 2. * dot(&fresh, heard) - fresh[0] * heard[0] - fresh[half] * heard[half];
            Some((2. * dot(wave, &echo), brought / size as f64))
        }
    };
    add(power, &fresh);
    add_products(common, &error, &own);
    Ok(gain)
}

wide! {
    /// a += b * conj(c)
    fn add_products(a: &mut [C], b: &Parts, c: &Parts) {
        let (left, right) = (b.re.iter().zip(&b.im), c.re.iter().zip(&c.im));
        for (a, ((re, im), (c, s))) in a.iter_mut().zip(left.zip(right)) {
            *a = C::new(a.re + (re * c + im * s), a.im + (im * c - re * s));
        }
    }
}

/// `KnownSignalEcho._response`: the power with which taps `spacing` samples apart pass each frequency k / `size` of the
/// line on, k up to size / 2; `carrier`: cycles per sample.
#[pyfunction]
fn v34_passed<'py>(
    py: Python<'py>,
    taps: PyReadonlyArray1<'py, C>,
    spacing: f64,
    carrier: f64,
    size: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if size > 1 << 20 {
        return refused("a smaller size");
    }
    let angle = |k: usize| 2. * PI * spacing * (k as f64 / size as f64 - carrier);
    let turns: Vec<C> = (0..=size / 2)
        .map(|k| C::from_polar(1., angle(k)))
        .collect();
    let mut out = vec![0.; turns.len()];
    passed(taps.as_slice()?, &turns, &mut out);
    Ok(PyArray1::from_vec(py, out))
}

wide! {
    /// The power of the sum of each tap times the turn to its number.
    fn passed(taps: &[C], turns: &[C], out: &mut [f64]) {
        const WIDE: usize = 16;
        for (turns, out) in turns.chunks(WIDE).zip(out.chunks_mut(WIDE)) {
            let turn = |i: usize| turns.get(i).copied().unwrap_or(ZERO);
            let (cos, sin): ([f64; WIDE], [f64; WIDE]) =
                (std::array::from_fn(|i| turn(i).re), std::array::from_fn(|i| turn(i).im));
            let (mut re, mut im) = ([0.; WIDE], [0.; WIDE]);
            for tap in taps.iter().rev() {
                let next: [f64; WIDE] = std::array::from_fn(|i| re[i] * cos[i] - im[i] * sin[i] + tap.re);
                im = std::array::from_fn(|i| re[i] * sin[i] + im[i] * cos[i] + tap.im);
                re = next;
            }
            for (i, out) in out.iter_mut().enumerate() {
                *out = re[i] * re[i] + im[i] * im[i];
            }
        }
    }
}

wide! {
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        const WIDE: usize = 16;
        let mut sums = [0.; WIDE];
        let (a, b) = (a.chunks_exact(WIDE), b.chunks_exact(WIDE));
        let left: f64 = a.remainder().iter().zip(b.remainder()).map(|(a, b)| a * b).sum();
        for (a, b) in a.zip(b) {
            let (a, b): (&[f64; WIDE], &[f64; WIDE]) = (a.try_into().unwrap(), b.try_into().unwrap());
            sums = std::array::from_fn(|i| sums[i] + a[i] * b[i]);
        }
        sums.iter().sum::<f64>() + left
    }
}

wide! {
    /// a = x a + y b
    fn mix(a: &mut [f64], x: f64, y: f64, b: &[f64]) {
        for (a, b) in a.iter_mut().zip(b) {
            *a = x * *a + y * b;
        }
    }
}

wide! {
    fn scale(z: &mut [f64], by: &[f64]) {
        for (z, by) in z.iter_mut().zip(by) {
            *z *= by;
        }
    }
}

/// `PathLearner._solve`: the echo path over `delays` delays from what `v34_echo_batch` gathered. `curve`: the spectrum
/// of the equations' matrix; `noise`: the power of an error's real part; `rounds`: of conjugate gradients at most.
/// Returns its first delay, its taps and the power of their spectrum; None where nothing stands out.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v34_echo_path<'py>(
    py: Python<'py>,
    common: PyReadonlyArray1<'py, C>,
    curve: PyReadonlyArray1<'py, f64>,
    delays: usize,
    noise: f64,
    rounds: usize,
) -> PyResult<Option<(usize, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)>> {
    let (common, curve) = (common.as_slice()?, curve.as_slice()?);
    let size = 2 * curve.len().saturating_sub(1);
    if !size.is_power_of_two() || size < 32 || common.len() != curve.len() {
        return refused("half a spectrum");
    }
    if delays == 0 || delays > size {
        return refused("no more delays than a transform has");
    }
    let (mut z, mut spare, mut wave) = (Parts::default(), Parts::default(), vec![]);
    let split = |values: &[C], z: &mut Parts| {
        z.re = values.iter().map(|v| v.re).collect();
        z.im = values.iter().map(|v| v.im).collect();
    };
    split(common, &mut z);
    backward(&mut z, size, &mut wave, &mut spare);
    // The correlation by delay: the first, the one after it, ...
    let heard: Vec<f64> = (0..delays)
        .map(|i| wave[(i + size + 1 - delays) % size])
        .collect();
    // 15 dB down is where the equalizer hears nothing of the echo any more: only noise would grow there.
    let most = curve.iter().copied().fold(f64::MIN, f64::max);
    forward(&heard, size, &mut z, &mut spare);
    let rough: Vec<f64> = curve.iter().map(|v| 1. / (v + 3e-2 * most)).collect();
    scale(&mut z.re, &rough);
    scale(&mut z.im, &rough);
    backward(&mut z, size, &mut wave, &mut spare);
    let mut worth: Vec<f64> = wave[..delays].iter().map(|v| v * v).collect();
    // What a tap has to hold: twice its noise.
    let floor = 2. * median(&mut worth.clone()) / 0.455;
    worth.iter_mut().for_each(|v| *v -= floor);
    // The stretch that holds the most.
    let (mut sum, mut low, mut from) = (0., 0., 0);
    let mut held = (f64::NEG_INFINITY, 0, 0);
    for (at, value) in worth.iter().enumerate() {
        if sum < low {
            (low, from) = (sum, at);
        }
        sum += value;
        if sum - low > held.0 {
            held = (sum - low, from, at);
        }
    }
    let (most, start, end) = held;
    if most.is_nan() || most <= 0. {
        return Ok(None);
    }
    let right = &heard[start..=end];
    let n = right.len();
    let level = noise / (worth[start..=end].iter().sum::<f64>() / n as f64).max(1e-300);
    let curve: Vec<f64> = curve.iter().map(|v| v + level).collect();
    // Conjugate gradients on the Toeplitz matrix.
    let (mut x, mut r, mut d) = (vec![0.; n], right.to_vec(), right.to_vec());
    let mut left = dot(&r, &r);
    let goal = 1e-6 * left;
    for _ in 0..rounds {
        forward(&d, size, &mut z, &mut spare);
        scale(&mut z.re, &curve);
        scale(&mut z.im, &curve);
        backward(&mut z, size, &mut wave, &mut spare);
        let q = &wave[..n];
        let a = left / dot(&d, q);
        mix(&mut x, 1., a, &d);
        mix(&mut r, 1., -a, q);
        let before = left;
        left = dot(&r, &r);
        if left <= goal {
            break;
        }
        mix(&mut d, left / before, 1., &r);
    }
    forward(&x, size, &mut z, &mut spare);
    let power = z.re.iter().zip(&z.im).map(|(a, b)| a * a + b * b);
    let power = PyArray1::from_vec(py, power.collect());
    Ok(Some((start, PyArray1::from_vec(py, x), power)))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(v34_broadband, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_lags, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_moved, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_missed, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_shares, module)?)?;
    module.add_function(wrap_pyfunction!(v34_error_wave, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_batch, module)?)?;
    module.add_function(wrap_pyfunction!(v34_passed, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo_path, module)?)
}
