//! V.34 data mode, what watches the line beside the receiver: the echo canceller (v34_echo.py; its search is in
//! v34echo.rs) and the search for a network delay step (pcm_slip.py). Only the arithmetic; what it means is decided
//! there.
use crate::v34start::Sinc;
use numpy::{Complex64 as C, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

const ZERO: C = C { re: 0., im: 0. };

/// `numpy.median`, to the last bit. Changes the order of the values.
pub fn median(values: &mut [f64]) -> f64 {
    let half = values.len() / 2;
    if values.is_empty() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let even = values.len() % 2 == 0;
    let (below, middle, _) = values.select_nth_unstable_by(half, f64::total_cmp);
    if even {
        let below = below.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        return (below + *middle) / 2.;
    }
    *middle
}

/// The median of the values, and the median distance from it.
#[pyfunction]
fn v34_spread(values: PyReadonlyArray1<'_, f64>) -> PyResult<(f64, f64)> {
    let mut values = values.as_slice()?.to_vec();
    let middle = median(&mut values);
    for value in &mut values {
        *value = (*value - middle).abs();
    }
    Ok((middle, median(&mut values)))
}

/// out[k] = the sum of long[k + i] * short[i]. Many places side by side, so that a processor that does four sums at once
/// can; the sums are the same on every processor.
pub fn slide(long: &[f64], short: &[f64], out: &mut [f64]) {
    debug_assert!(long.len() + 1 >= short.len() + out.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has it.
        return unsafe { slide_wide(long, short, out) };
    }
    slide_plain::<16>(long, short, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn slide_wide(long: &[f64], short: &[f64], out: &mut [f64]) {
    slide_plain::<32>(long, short, out);
}

#[inline(always)]
fn slide_plain<const WIDE: usize>(long: &[f64], short: &[f64], out: &mut [f64]) {
    let mut blocks = out.chunks_exact_mut(WIDE);
    let mut from = 0;
    for out in &mut blocks {
        // A new array each time: written into in place, the sums go through memory at every step.
        let mut sums = [0.; WIDE];
        for (near, tap) in long[from..].windows(WIDE).zip(short) {
            let near: &[f64; WIDE] = near.try_into().unwrap();
            sums = std::array::from_fn(|i| sums[i] + tap * near[i]);
        }
        out.copy_from_slice(&sums);
        from += WIDE;
    }
    for (at, out) in blocks.into_remainder().iter_mut().enumerate() {
        let near = &long[from + at..];
        *out = near
            .iter()
            .zip(short)
            .fold(0., |sum, (a, tap)| sum + tap * a);
    }
}

/// `sent` through the echo path `taps` (newest sample first), where all of the path has transmit.
#[pyfunction]
fn v34_echo<'py>(
    py: Python<'py>,
    sent: PyReadonlyArray1<'py, f64>,
    taps: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sent = sent.as_slice()?;
    let path: Vec<f64> = taps.as_slice()?.iter().rev().copied().collect();
    if path.is_empty() || sent.len() < path.len() {
        return Err(PyValueError::new_err("transmit for the whole path"));
    }
    let mut echo = vec![0.; sent.len() + 1 - path.len()];
    slide(sent, &path, &mut echo);
    Ok(PyArray1::from_vec(py, echo))
}

/// Real and imaginary parts in turn.
fn parts(z: &[C]) -> &[f64] {
    // SAFETY: a complex number is its two parts side by side (repr(C)), so this is the same memory.
    unsafe { std::slice::from_raw_parts(z.as_ptr().cast(), 2 * z.len()) }
}

/// The sum of twelve samples, each times its weight.
#[inline(always)]
pub fn weighed(near: &[C; 12], weights: &[f64; 12]) -> C {
    let mut sums = [0.; 8];
    for (near, w) in parts(near).chunks_exact(8).zip(weights.chunks_exact(4)) {
        let w = [w[0], w[0], w[1], w[1], w[2], w[2], w[3], w[3]];
        sums = std::array::from_fn(|i| sums[i] + near[i] * w[i]);
    }
    C::new(
        (sums[0] + sums[2]) + (sums[4] + sums[6]),
        (sums[1] + sums[3]) + (sums[5] + sums[7]),
    )
}

/// The twelve samples of `z` that a place between number `first + 5` and the next is read from; past either end the last
/// one there is.
#[inline(always)]
pub fn around(z: &[C], first: i64) -> [C; 12] {
    let inside = usize::try_from(first)
        .ok()
        .and_then(|first| z.get(first..first.checked_add(12)?));
    match inside {
        Some(near) => near.try_into().unwrap(),
        None => std::array::from_fn(|i| {
            z[first.saturating_add(i as i64).clamp(0, z.len() as i64 - 1) as usize]
        }),
    }
}

/// The equalizer's taps as one filter over the samples, for places that lie a given part of a sample behind one.
///
/// A tap reads between the samples with twelve weights, and what all of them give a sample together depends only on that
/// part. The symbols come back to the same few parts (at 3429 baud every third), but for the drift of the clock; the
/// filter is worked out at four parts around the first, and any near those follows from them to one in 10^7.
struct Reader {
    /// The part it was worked out for, and where its first weight lies from the sample before the place.
    part: f64,
    first: i64,
    /// Real and imaginary weights at each of the four.
    weights: [[Vec<f64>; 2]; 4],
}

impl Reader {
    const STEP: f64 = 0.01;

    fn new(sinc: &Sinc, part: f64, offsets: &[f64], taps: &[C]) -> Self {
        let node = |i: usize| part + (i as f64 - 1.5) * Self::STEP;
        let first = (node(0) + offsets[0]).floor() as i64 - 5;
        let last = (node(3) + offsets[offsets.len() - 1]).floor() as i64 + 6;
        let length = ((last - first + 1) as usize).next_multiple_of(4);
        let weights = std::array::from_fn(|i| {
            let mut sum = [vec![0.; length], vec![0.; length]];
            // Half a symbol is a few samples and a simple part of one: the same twelve weights come back.
            let mut known: Vec<(f64, [f64; 12])> = vec![];
            for (offset, tap) in offsets.iter().zip(taps) {
                let place = node(i) + offset;
                let part = place - place.floor();
                let at = known.iter().position(|v| (v.0 - part).abs() < 1e-13);
                let at = at.unwrap_or_else(|| {
                    known.push((part, sinc.taps(part)));
                    known.len() - 1
                });
                let from = (place.floor() as i64 - 5 - first) as usize;
                for (k, weight) in known[at].1.iter().enumerate() {
                    sum[0][from + k] += tap.re * weight;
                    sum[1][from + k] += tap.im * weight;
                }
            }
            sum
        });
        Self {
            part,
            first,
            weights,
        }
    }

    /// How far `part` lies from the four, in steps, and by how many samples it does so less; None: too far.
    fn reach(&self, part: f64) -> Option<(f64, i64)> {
        [0, 1, -1].into_iter().find_map(|turn| {
            let steps = (part - turn as f64 - self.part) / Self::STEP;
            (steps.abs() <= 1.5).then_some((steps, turn))
        })
    }

    /// The equalizer's output `steps` from the part this was worked out for. `re` and `im`: the samples from the one
    /// for the first weight on.
    #[inline(always)]
    fn read(&self, steps: f64, re: &[f64], im: &[f64]) -> C {
        let x = steps;
        let share = [
            -(x + 0.5) * (x - 0.5) * (x - 1.5) / 6.,
            (x + 1.5) * (x - 0.5) * (x - 1.5) / 2.,
            -(x + 1.5) * (x + 0.5) * (x - 1.5) / 2.,
            (x + 1.5) * (x + 0.5) * (x - 0.5) / 6.,
        ];
        let rows = |k: usize| self.weights.each_ref().map(|w| w[k].as_slice());
        let (a, b) = (rows(0), rows(1));
        let mut sums = [[0.; 4]; 2];
        for (row, (re, im)) in re.chunks_exact(4).zip(im.chunks_exact(4)).enumerate() {
            let at = 4 * row;
            if at >= a[0].len() {
                break;
            }
            let weight = |rows: [&[f64]; 4]| -> [f64; 4] {
                let rows: [&[f64; 4]; 4] = rows.map(|v| v[at..at + 4].try_into().unwrap());
                std::array::from_fn(|i| {
                    (rows[0][i] * share[0] + rows[1][i] * share[1])
                        + (rows[2][i] * share[2] + rows[3][i] * share[3])
                })
            };
            let (c, s) = (weight(a), weight(b));
            sums = [
                std::array::from_fn(|i| sums[0][i] + (c[i] * re[i] - s[i] * im[i])),
                std::array::from_fn(|i| sums[1][i] + (c[i] * im[i] + s[i] * re[i])),
            ];
        }
        C::new(sums[0].iter().sum(), sums[1].iter().sum())
    }
}

/// `UpstreamSlip._nmse`: the decision error of the newest audio in `z` if the stream is displaced by each of `shifts`
/// samples, over the last `symbols` before `newest`. `grid`: where symbol 0 is, and the samples a symbol takes. `state`:
/// a good state's symbol, timing and carrier phase; `rates`: of the timing and the carrier, per symbol. `turns`: what
/// each shift turns the carrier by. `fixes`: for each shift the first sample it is for, and what moving our echo
/// changes in the audio from there on; none where that cannot be told.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn v34_displaced<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'py, C>,
    offsets: PyReadonlyArray1<'py, f64>,
    taps: PyReadonlyArray1<'py, C>,
    grid: (f64, f64),
    state: (f64, f64, f64),
    rates: (f64, f64),
    newest: f64,
    shifts: Vec<f64>,
    turns: Vec<f64>,
    symbols: usize,
    fixes: Option<Vec<Option<(i64, PyReadonlyArray1<'py, C>)>>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (z, offsets, taps) = (z.as_slice()?, offsets.as_slice()?, taps.as_slice()?);
    let ((base, step), (from, timing, phase), (drift, turn)) = (grid, state, rates);
    let (Some(least), Some(most)) = (offsets.first(), offsets.last()) else {
        return Err(PyValueError::new_err("an offset for each tap"));
    };
    if z.is_empty() || offsets.len() != taps.len() {
        return Err(PyValueError::new_err("samples, and an offset for each tap"));
    }
    if !offsets.windows(2).all(|pair| pair[0] <= pair[1]) {
        return Err(PyValueError::new_err("offsets in order"));
    }
    let sound = [
        base, step, from, timing, phase, drift, turn, newest, *least, *most,
    ];
    if turns.len() != shifts.len() || fixes.as_ref().is_some_and(|v| v.len() != shifts.len()) {
        return Err(PyValueError::new_err("a turn and a fix for each shift"));
    }
    if !sound.iter().chain(&shifts).all(|v| v.abs() < 1e12)
        || !(1. ..1e3).contains(&(step + drift))
        || symbols > 1 << 16
    {
        return Ok(PyArray1::from_vec(py, vec![f64::INFINITY; shifts.len()])); // it fits nowhere
    }
    // How many symbols it takes for one to lie on the same part of a sample again.
    let period = (1..=64)
        .find(|n| {
            let samples = *n as f64 * step;
            (samples - samples.round()).abs() < 1e-9
        })
        .unwrap_or(1);
    let (sinc, mut readers) = (Sinc::new(), Vec::new());
    readers.resize_with(period, || None);
    let mut out = Vec::with_capacity(shifts.len());
    for (i, (shift, own)) in shifts.iter().zip(&turns).enumerate() {
        let last = ((newest - base - timing - shift + drift * from) / (step + drift)).floor();
        let place = |k: f64| base + k * step + timing + drift * (k - from) + shift;
        let fix = match fixes.as_ref().map(|fixes| &fixes[i]) {
            Some(None) => {
                out.push(f64::INFINITY);
                continue;
            }
            Some(Some((first, fix))) => Some((*first, fix.as_slice()?)),
            None => None,
        };
        // The samples around: past the ends of the audio the last there is, or nothing where it is mended.
        let begin = (place(last - symbols as f64 + 1.) + least).floor() as i64 - 8;
        let end = (place(last) + most).ceil() as i64 + 12;
        let sample = |n: i64| match fix {
            None => z[n.clamp(0, z.len() as i64 - 1) as usize],
            Some((first, fix)) => {
                let at = |v: &[C], n: i64| usize::try_from(n).ok().and_then(|n| v.get(n).copied());
                at(z, n).unwrap_or(ZERO) + at(fix, n - first).unwrap_or(ZERO)
            }
        };
        let (re, im): (Vec<f64>, Vec<f64>) = (begin..end).map(sample).map(|v| (v.re, v.im)).unzip();
        let mut sums = (0., 0.);
        for k in (0..symbols).map(|i| last - i as f64) {
            let place = place(k);
            let (whole, part) = (place.floor(), place - place.floor());
            let reader = &mut readers[k.rem_euclid(period as f64) as usize];
            let near = reader.as_ref().and_then(|r: &Reader| r.reach(part));
            let (steps, less) = near.unwrap_or_else(|| {
                *reader = Some(Reader::new(&sinc, part, offsets, taps));
                (0., 0)
            });
            let reader = reader.as_ref().unwrap();
            let at = (whole as i64 + less + reader.first - begin) as usize;
            let y = read(reader, steps, &re[at..], &im[at..])
                * C::from_polar(1., -(phase + turn * (k - from) - own));
            let nearest = |v: f64| 2. * (v / 2.).floor() + 1.; // the points: odd, odd
            let point = C::new(nearest(y.re), nearest(y.im));
            sums = (sums.0 + (y - point).norm_sqr(), sums.1 + point.norm_sqr());
        }
        let nmse = sums.0 / f64::max(sums.1, 1e-30);
        out.push(if nmse.is_finite() {
            nmse
        } else {
            f64::INFINITY
        });
    }
    Ok(PyArray1::from_vec(py, out))
}

fn read(reader: &Reader, steps: f64, re: &[f64], im: &[f64]) -> C {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn wide(reader: &Reader, steps: f64, re: &[f64], im: &[f64]) -> C {
            reader.read(steps, re, im)
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has it.
            return unsafe { wide(reader, steps, re, im) };
        }
    }
    reader.read(steps, re, im)
}

/// `FrameSync._parity`: the parity checks of consecutive intervals (number, two symbols); the first four only look
/// back. None where a symbol is no point of any constellation.
#[pyfunction]
fn v34_parity<'py>(
    py: Python<'py>,
    intervals: Vec<(i64, C, C)>,
) -> Option<Bound<'py, PyArray1<i8>>> {
    let near = |y: &C| y.re.abs() < 1e9 && y.im.abs() < 1e9;
    if !intervals.iter().all(|(_, a, b)| near(a) && near(b)) {
        return None;
    }
    let half = |v: f64| (v / 2.).floor() as i64; // the point is 2a + 1, 2b + 1
    let intervals: Vec<_> = intervals
        .iter()
        .map(|(_, a, b)| {
            let label = |y: C| {
                let (a, b) = (half(y.re), half(y.im));
                let odd = (a + b) & 1; // odd quarter turns
                let turn = |t: i64| ((t + 1) >> 1) & 1;
                (
                    (((turn(a) ^ turn(b)) << 2) | ((a & 1) << 1) | odd) as usize,
                    odd as i8,
                )
            };
            let ((first, one), (second, other)) = (label(*a), label(*b));
            let nibble = crate::v34::TABLE13[first][second] as i8;
            (nibble & 1, (nibble >> 1) & 1, one ^ other)
        })
        .collect();
    let checks = intervals
        .windows(5)
        .map(|w| w[4].2 ^ w[1].2 ^ w[0].2 ^ w[3].0 ^ w[2].1 ^ w[1].1);
    Some(PyArray1::from_vec(py, checks.collect()))
}

/// `FrameSync._clear`: which row of `expected` (one period of the pattern, for one place each) the newest `checks` speak
/// for, looking at `half` of them, 2 * half, ... : the first time that the fewest wrong ones lie so far below the next
/// fewest that their number times the log odds of a check being right is `least`. Returns the row, and how many checks.
/// `newest`: where in the period the last check is.
#[pyfunction]
fn v34_framing(
    expected: PyReadonlyArray2<'_, i8>,
    checks: PyReadonlyArray1<'_, i8>,
    newest: usize,
    half: usize,
    least: f64,
) -> PyResult<Option<(usize, usize)>> {
    let (rows, period) = expected.as_array().dim();
    let (expected, checks) = (expected.as_slice()?, checks.as_slice()?);
    if rows < 2 || half == 0 || period % half != 0 || newest >= period {
        return Err(PyValueError::new_err(
            "two places or more, and whole halves",
        ));
    }
    let spans = checks.len() / half;
    let mut fewest = vec![(i64::MAX, i64::MAX, 0); spans]; // wrong, the next fewest, the row
    for (at, row) in expected.chunks_exact(period).enumerate() {
        let (mut wrong, mut end) = (0, newest + 1); // `end`: one past the newest check of the span, in the period
        for (span, best) in checks.rchunks_exact(half).zip(&mut fewest) {
            // The part of the span in this period, and what it has of the one before.
            let here = end.min(half);
            let (before, now) = span.split_at(half - here);
            let differ = |a: &[i8], b: &[i8]| -> i64 {
                let parts = a.chunks(255).zip(b.chunks(255)); // no more than fit in one byte
                let counts =
                    parts.map(|(a, b)| a.iter().zip(b).map(|(a, b)| u8::from(a != b)).sum::<u8>());
                counts.map(i64::from).sum()
            };
            wrong += differ(now, &row[end - here..end]);
            wrong += differ(before, &row[period - before.len()..]);
            end = if here < half || end == half {
                period - before.len()
            } else {
                end - half
            };
            if wrong < best.0 {
                *best = (wrong, best.0, at);
            } else if wrong < best.1 {
                best.1 = wrong;
            }
        }
    }
    let clear = fewest.iter().enumerate().find(|(i, (first, second, _))| {
        let noise = (first + 1) as f64 / ((i + 1) * half + 2) as f64;
        (second - first) as f64 * (1. / noise - 1.).max(1.).ln() >= least
    });
    Ok(clear.map(|(i, best)| (best.2, (i + 1) * half)))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(v34_spread, module)?)?;
    module.add_function(wrap_pyfunction!(v34_echo, module)?)?;
    module.add_function(wrap_pyfunction!(v34_displaced, module)?)?;
    module.add_function(wrap_pyfunction!(v34_parity, module)?)?;
    module.add_function(wrap_pyfunction!(v34_framing, module)?)
}
