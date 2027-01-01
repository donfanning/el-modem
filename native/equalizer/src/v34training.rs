//! V.34 receive, training: the symbols of TRN (Phases 3 and 4) many at a time.
//!
//! `SymbolEq.step` as it is before data: decisions on the training constellation, the taps, the carrier loop and the
//! timing loop on the centroid of the taps. The state before every symbol is given back too, so that the caller can
//! return to any of them.
use numpy::{Complex64 as C, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{v34rx::training_point, v34start::Sinc};

/// Carrier phase and frequency, timing offset and velocity, filtered centroid, its reference (NaN: not taken yet) and
/// the mean power the slicer goes by (NaN: none yet).
type Loops = (f64, f64, f64, f64, f64, f64, f64);
/// Of the taps and the carrier: mu, kp, ki. Of the timing: proportional, integral, centroid filter, dead band.
type Gains = (f64, f64, f64, f64, f64, f64, f64);

/// The first of the nearest, as `v34_rx._nearest16_index`.
fn nearest(points: &[C], y: C) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, p) in points.iter().enumerate() {
        let away = (p - y).norm();
        if away < best.1 {
            best = (i, away);
        }
    }
    best.0
}

/// Reads windows of two places a symbol out of the baseband.
struct Reader<'a> {
    z: &'a [C],
    sinc: Sinc,
    half: f64,
    /// Half a symbol is a simple fraction of a sample: after this many places the fraction comes back.
    period: usize,
}

impl Reader<'_> {
    /// The window centred on `centre`; false where the baseband does not reach.
    fn read(&self, centre: f64, window: &mut [C]) -> bool {
        let span = (window.len() / 2) as f64;
        let mut known = [[0.; 12]; 64];
        for (i, w) in window.iter_mut().enumerate() {
            let place = centre + (i as f64 - span) * self.half;
            let whole = place.floor();
            if !whole.is_finite() || whole < 5. {
                return false;
            }
            let Some(near) = self.z.get(whole as usize - 5..).and_then(|z| z.get(..12)) else {
                return false;
            };
            let taps = &mut known[i % self.period];
            // A place on a sample can fall to either side of it by rounding: its fraction is then not the known one.
            let fraction = place - whole;
            let fresh;
            let taps = if i < self.period {
                *taps = self.sinc.taps(fraction);
                &*taps
            } else if !(1e-9..=1. - 1e-9).contains(&fraction) {
                fresh = self.sinc.taps(fraction);
                &fresh
            } else {
                &*taps
            };
            *w = near
                .iter()
                .zip(taps)
                .map(|(sample, tap)| sample * tap)
                .sum();
        }
        true
    }
}

/// `z`: the baseband, the first symbol at `place` in it without the timing offset, `spacing` samples a symbol. `taken`:
/// the symbols the timing loop has counted. `sliced16`: the 16 points, their mean power and the weight of a new symbol;
/// without it the points are those of `decide4`. `room`: the samples heard before the last window's place, and the
/// symbols before the first one. Stops before a window with less energy than `least` or beyond what was heard, and
/// after the taps slip by half a symbol (the last value: -1, 0 or 1).
/// `h` is changed in place. Returns (outputs, the same as sliced, which point, states, windows, taps, energies, slip);
/// windows and taps are flat, and there is one more of the states and taps than there are symbols.
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
#[pyo3(signature = (h, z, place, spacing, loops, gains, taken, sliced16, least, room, count))]
fn v34_training<'py>(
    py: Python<'py>,
    mut h: PyReadwriteArray1<'_, C>,
    z: PyReadonlyArray1<'_, C>,
    place: f64,
    spacing: f64,
    loops: Loops,
    gains: Gains,
    taken: i64,
    sliced16: Option<(Vec<C>, f64, f64)>,
    least: f64,
    room: (f64, f64),
    count: usize,
) -> PyResult<(
    Vec<C>,
    Vec<C>,
    Vec<usize>,
    Vec<Loops>,
    Bound<'py, PyArray1<C>>,
    Bound<'py, PyArray1<C>>,
    Vec<f64>,
    i64,
)> {
    let h = h.as_slice_mut()?;
    let length = h.len();
    if length == 0 || length % 2 == 1 || !(spacing > 0.) || count > 1 << 16 {
        return Err(PyValueError::new_err("taps, symbol spacing or count"));
    }
    if sliced16
        .as_ref()
        .is_some_and(|(points, ..)| points.is_empty())
    {
        return Err(PyValueError::new_err("constellation"));
    }
    let half = spacing / 2.;
    let period = (1..=64).find(|n| {
        let samples = *n as f64 * half;
        (samples - samples.round()).abs() < 1e-11
    });
    let reader = Reader {
        z: z.as_slice()?,
        sinc: Sinc::new(),
        half,
        period: period.unwrap_or(length).clamp(1, 64),
    };
    if period.is_none() && length > 64 {
        return Err(PyValueError::new_err("symbol spacing"));
    }
    let span = (length / 2) as f64;
    let (mu, kp, ki, proportional, integral, alpha, dead) = gains;
    let (mut phase, mut freq, mut dt, mut velocity, mut filtered, mut reference, mut mean) = loops;
    let (mut outputs, mut sliced, mut which) = (vec![], vec![], vec![]);
    let (mut states, mut windows, mut taps, mut energies) = (vec![], vec![], vec![], vec![]);
    let mut window = vec![C::new(0., 0.); length];
    let mut slip = 0;
    while outputs.len() < count && slip == 0 {
        let n = outputs.len();
        // the timing moves the end of what has been heard (SymbolEq.available)
        if ((room.0 - dt) / spacing - room.1).trunc() <= n as f64 {
            break;
        }
        if !reader.read(place + n as f64 * spacing + dt, &mut window) {
            break;
        }
        let energy: f64 = window.iter().map(|w| w.norm_sqr()).sum();
        if !energy.is_finite() || energy < least {
            break;
        }
        states.push((phase, freq, dt, velocity, filtered, reference, mean));
        taps.extend_from_slice(h);
        windows.extend_from_slice(&window);
        energies.push(energy);
        let sum: C = window.iter().zip(h.iter()).map(|(w, tap)| w * tap).sum();
        let y = sum * C::new((-phase).cos(), (-phase).sin());
        let (scaled, index, d) = if let Some((points, power, weight)) = &sliced16 {
            let p = y.norm_sqr();
            mean = if mean.is_nan() {
                p
            } else {
                (1. - weight) * mean + weight * p
            };
            let scaled = if mean <= 1e-9 {
                y
            } else {
                y * (power / mean).sqrt()
            };
            let index = nearest(points, scaled);
            (scaled, index, points[index])
        } else {
            let d = training_point(y);
            // turned clockwise by so many quarters
            let index = match (d.re > 0., d.im > 0.) {
                (true, true) => 0,
                (true, false) => 1,
                (false, false) => 2,
                (false, true) => 3,
            };
            (y, index, d)
        };
        let step = mu * (d - y) * C::new(phase.cos(), phase.sin()) / (energy + 1e-9);
        for (tap, w) in h.iter_mut().zip(&window) {
            *tap += w.conj() * step;
        }
        if d.norm_sqr() > 0. {
            let cross = y * d.conj();
            let error = cross.im.atan2(cross.re);
            freq += ki * error;
            phase += kp * error + freq;
        }
        if (taken + n as i64 + 1) % 4 == 0 {
            let (mut first, mut total) = (0., 0.);
            for (i, tap) in h.iter().enumerate() {
                let e = tap.norm_sqr();
                first += i as f64 * e;
                total += e;
            }
            let centroid = first / (total + 1e-12) - span;
            if reference.is_nan() {
                reference = centroid;
            }
            filtered += alpha * (centroid - reference - filtered);
            let c = if filtered.abs() <= dead {
                0.
            } else {
                filtered - dead.copysign(filtered)
            };
            velocity -= integral * c * half;
            dt -= proportional * c * half * 4.;
            if c > 1.5 {
                h.copy_within(1.., 0);
                h[length - 1] = C::new(0., 0.);
                slip = 1;
            } else if c < -1.5 {
                h.copy_within(..length - 1, 1);
                h[0] = C::new(0., 0.);
                slip = -1;
            }
            dt += slip as f64 * half;
        }
        dt += velocity;
        outputs.push(y);
        sliced.push(scaled);
        which.push(index);
    }
    states.push((phase, freq, dt, velocity, filtered, reference, mean));
    taps.extend_from_slice(h);
    Ok((
        outputs,
        sliced,
        which,
        states,
        PyArray1::from_vec(py, windows),
        PyArray1::from_vec(py, taps),
        energies,
        slip,
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(v34_training, module)?)
}
