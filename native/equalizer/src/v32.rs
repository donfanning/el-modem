//! V.32/V.32bis steady state: runs of samples and symbols between two events.
//!
//! Python owns the modem and its state. Each call takes the state, works through a run, and hands the state back, so
//! that the Python path can take over at any sample or symbol. The order of every operation is that of the Python code
//! (v32_stream, v32_rx, v32_caller): both give the same numbers to the last bit.
use numpy::Complex64 as C;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{collections::VecDeque, hint::black_box};

const TLEN: usize = 20;
const INF: f64 = 1e30;

/// Python's `abs(z) ** 2`: the library's hypot and pow, not re*re + im*im, which can differ in the last bit.
fn abs2(z: C) -> f64 {
    z.re.hypot(z.im).powf(black_box(2.0))
}

/// Python's `z.real ** 2 + z.imag ** 2`.
fn squares(z: C) -> f64 {
    z.re.powf(black_box(2.0)) + z.im.powf(black_box(2.0))
}

fn power(z: C) -> f64 {
    z.re * z.re + z.im * z.im
}

fn mul(a: C, b: C) -> C {
    C::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// Python's division of complex numbers.
fn quotient(a: C, b: C) -> C {
    if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let by = b.re + b.im * ratio;
        C::new((a.re + a.im * ratio) / by, (a.im - a.re * ratio) / by)
    } else {
        let ratio = b.re / b.im;
        let by = b.re * ratio + b.im;
        C::new((a.re * ratio + a.im) / by, (a.im * ratio - a.re) / by)
    }
}

/// Equalizer.adapt. `x` is oldest first, the taps newest first.
fn adapt(w: &mut [C], x: &[C], norm_avg: &mut Option<f64>, err: C, mu: f64, leak: f64) {
    let norm = x.iter().rev().fold(0., |sum, v| sum + power(*v)) + 1e-9;
    let avg = norm_avg.map_or(norm, |old| old + 0.01 * (norm - old));
    *norm_avg = Some(avg);
    let by = norm.max(0.1 * avg);
    let g = C::new(mu * err.re / by, mu * err.im / by);
    let keep = 1.0 - leak;
    for (wi, xi) in w.iter_mut().zip(x.iter().rev()) {
        let p = mul(g, xi.conj());
        *wi = C::new(keep * wi.re + p.re, keep * wi.im + p.im);
    }
}

/// The taps' output; `x` is oldest first, the taps newest first.
fn filter(taps: &[C], x: &[C]) -> C {
    let mut y = C::new(0., 0.);
    for (ci, xi) in taps.iter().zip(x.iter().rev()) {
        let p = mul(*ci, *xi);
        y.re += p.re;
        y.im += p.im;
    }
    y
}

/// Mixes real samples down and evaluates the low-pass at the T/2 instants (Baseband).
#[pyclass]
pub struct Fir {
    table: Vec<f64>,
    width: usize,
    phases: f64,
    turn: C,
    rot: C,
    buf: Vec<C>,
    #[pyo3(get)]
    base: i64,
    #[pyo3(get)]
    n: i64,
    #[pyo3(get)]
    pos: f64,
    #[pyo3(get)]
    step: f64,
}

/// Input samples from one output to the next.
fn usable_step(step: f64) -> PyResult<f64> {
    if (0.1..=1000.).contains(&step) {
        return Ok(step);
    }
    Err(PyValueError::new_err(
        "a step of 0.1 to 1000 samples required",
    ))
}

#[pymethods]
impl Fir {
    #[new]
    fn new(table: Vec<Vec<f64>>, turn: C, step: f64) -> PyResult<Self> {
        let width = table.first().map_or(0, Vec::len);
        if width < 2 || width % 2 != 0 || table.iter().any(|row| row.len() != width) {
            return Err(PyValueError::new_err("equal rows of even length required"));
        }
        Ok(Fir {
            phases: table.len() as f64,
            table: table.concat(),
            width,
            turn,
            rot: C::new(1., 0.),
            buf: Vec::new(),
            base: 0,
            n: 0,
            pos: (width / 2) as f64,
            step: usable_step(step)?,
        })
    }

    /// The positions and the values of the outputs these samples complete.
    fn run(&mut self, samples: Vec<f64>) -> (Vec<f64>, Vec<C>) {
        for v in &samples {
            self.buf.push(C::new(v * self.rot.re, v * self.rot.im));
            self.rot = mul(self.rot, self.turn);
        }
        let size = self.rot.re.hypot(self.rot.im);
        self.rot = C::new(self.rot.re / size, self.rot.im / size);
        self.n += samples.len() as i64;
        let half = (self.width / 2) as i64;
        let (mut positions, mut values) = (Vec::new(), Vec::new());
        while self.pos + (half as f64) < self.n as f64 {
            let whole = self.pos as i64;
            let row = ((self.pos - whole as f64) * self.phases) as usize * self.width;
            let first = (whole - half + 1 - self.base) as usize;
            let mut acc = C::new(0., 0.);
            for (a, b) in self.table[row..row + self.width]
                .iter()
                .zip(&self.buf[first..])
            {
                acc.re += a * b.re;
                acc.im += a * b.im;
            }
            positions.push(self.pos);
            values.push(acc);
            self.pos += self.step;
        }
        let drop = (self.pos as i64 - half - 8 - self.base).min(self.buf.len() as i64);
        if drop > 2048 {
            self.buf.drain(..drop as usize);
            self.base += drop;
        }
        (positions, values)
    }

    fn feed(&mut self, samples: Vec<f64>) -> Vec<(f64, C)> {
        let (positions, values) = self.run(samples);
        positions.into_iter().zip(values).collect()
    }

    fn shift(&mut self, delta: f64) -> PyResult<()> {
        self.set_pos(self.pos + delta)
    }

    #[setter]
    fn set_pos(&mut self, pos: f64) -> PyResult<()> {
        let oldest = (self.base + (self.width / 2) as i64 - 1).max(0) as f64;
        if !(oldest..=self.n as f64 + 1e6).contains(&pos) {
            return Err(PyValueError::new_err(
                "a position whose samples are still there required",
            ));
        }
        self.pos = pos;
        Ok(())
    }

    #[setter]
    fn set_step(&mut self, step: f64) -> PyResult<()> {
        self.step = usable_step(step)?;
        Ok(())
    }
}

/// The echo canceller's state (EchoCanceller.process), as Python keeps it.
#[derive(FromPyObject, IntoPyObject, Clone)]
struct Meters(f64, f64, f64, C, C, f64, usize, u32); // p_in, p_out, x_pow, ux, ex, y_pow, _pk, _pk_age

/// What follows the baseband filter, for a run of samples: cancel our echo, take the carrier offset out, meter.
/// `learn`, where the canceller may adapt: its step, the least energy to divide by, and what part of the power it may
/// leave to go on (V32Modem._on_baseband: no limit while only our echo can arrive). `sent` begins with the oldest tap input of the first sample,
/// and `missing` such inputs before it are not there (any more). Returns the clean samples, the taps, the echo meters,
/// the power before and after, the offset's phase, the index of the last silent sample (or -1) and the power.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (values, taps, learn, sent, missing, meters, heard, phase, turn, silence, rx_power))]
fn v32_receive(
    values: Vec<C>,
    mut taps: Option<Vec<C>>,
    learn: Option<(f64, f64, f64)>,
    sent: Vec<C>,
    missing: usize,
    meters: Meters,
    heard: (f64, f64),
    mut phase: f64,
    turn: f64,
    silence: f64,
    mut rx_power: f64,
) -> PyResult<(Vec<C>, Option<Vec<C>>, Meters, (f64, f64), f64, i64, f64)> {
    let Meters(mut p_in, mut p_out, mut x_pow, mut ux, mut ex, mut y_pow, mut pk, mut age) = meters;
    if taps.as_ref().is_some_and(|c| pk >= c.len()) {
        return Err(PyValueError::new_err(
            "taps, and the strongest among them, required",
        ));
    }
    let (mut before, mut after) = heard;
    let mut silent = -1;
    let mut out = Vec::with_capacity(values.len());
    let mean = |old: C, new: C| {
        C::new(
            0.999 * old.re + 0.001 * new.re,
            0.999 * old.im + 0.001 * new.im,
        )
    };
    for (i, &v) in values.iter().enumerate() {
        let mut clean = v;
        let silence_only = v.re.hypot(v.im) < silence;
        if let Some(c) = &mut taps {
            if i >= missing && i - missing + c.len() <= sent.len() {
                let x = &sent[i - missing..i - missing + c.len()]; // oldest first
                let y = filter(c, x);
                clean = C::new(v.re - y.re, v.im - y.im);
                p_in = 0.999 * p_in + 0.001 * squares(v);
                p_out = 0.999 * p_out + 0.001 * squares(clean);
                let strongest = x[c.len() - 1 - pk];
                let back = strongest.conj();
                x_pow = 0.999 * x_pow + 0.001 * power(strongest);
                ux = mean(ux, mul(v, back));
                ex = mean(ex, mul(clean, back));
                y_pow = 0.999 * y_pow + 0.001 * power(y);
                age += 1;
                if age >= 256 {
                    age = 0;
                    let (mut best, mut size) = (0, c[0].re.hypot(c[0].im));
                    for (k, tap) in c.iter().enumerate().skip(1) {
                        let s = tap.re.hypot(tap.im);
                        if s > size {
                            (best, size) = (k, s);
                        }
                    }
                    if size > 0. {
                        pk = best;
                    }
                }
                if let Some((step, least, limit)) = learn {
                    if !silence_only && (limit == f64::INFINITY || after <= limit * before) {
                        let energy = x.iter().rev().fold(least, |sum, v| sum + power(*v));
                        let g = C::new(step * clean.re / energy, step * clean.im / energy);
                        for (ci, xi) in c.iter_mut().zip(x.iter().rev()) {
                            let p = mul(g, xi.conj());
                            *ci = C::new(ci.re + p.re, ci.im + p.im);
                        }
                    }
                }
            }
        }
        before = 0.95 * before + 0.05 * abs2(v);
        after = 0.95 * after + 0.05 * abs2(clean);
        if turn != 0. {
            clean = mul(clean, C::new((-phase).cos(), (-phase).sin()));
            phase += turn;
        }
        if silence_only {
            clean = C::new(0., 0.);
            silent = i as i64;
        }
        out.push(clean);
        rx_power = 0.995 * rx_power + 0.005 * squares(clean);
    }
    Ok((
        out,
        taps,
        Meters(p_in, p_out, x_pow, ux, ex, y_pow, pk, age),
        (before, after),
        phase,
        silent,
        rx_power,
    ))
}

/// The loops on the known training symbols, as Python keeps them.
#[derive(FromPyObject, IntoPyObject)]
struct Training(Vec<C>, Option<f64>, f64, f64, f64, u32); // taps, _norm_avg, _trn_ph, _trn_freq, _tmse, _tmse_hot
#[derive(FromPyObject)]
struct TrainingConstants(f64, f64, f64, f64); // kp, ki, mu, LOST_AUDIO

/// Known training symbols (V32Modem._train_known), up to `known.len()` of them, or to the second in a row whose error
/// has left the floor when the equalizer is `settled` symbols on. `u` begins with the oldest input of the first
/// window, `errors` holds the last `span` averages of the error. Returns how many symbols that were, how many of them
/// were lost, whether the error left the floor, the loops, and the average after each that was not lost.
#[pyfunction]
fn v32_train(
    u: Vec<C>,
    known: Vec<C>,
    loops: Training,
    constants: TrainingConstants,
    mut errors: Vec<f64>,
    span: usize,
    settled: usize,
) -> PyResult<(usize, usize, bool, Training, Vec<f64>)> {
    let Training(mut w, mut norm_avg, mut phase, mut freq, mut mean, mut hot) = loops;
    let TrainingConstants(kp, ki, mu, lost_audio) = constants;
    let (n, before) = (w.len(), errors.len());
    if n < 4 || span == 0 || known.is_empty() || u.len() < n || (u.len() - n) / 2 < known.len() - 1
    {
        return Err(PyValueError::new_err("training state of the wrong size"));
    }
    let (mut done, mut lost, mut left) = (0, 0, false);
    for (symbol, &want) in known.iter().enumerate() {
        let x = &u[2 * symbol..2 * symbol + n]; // oldest first; taps are newest first
        done += 1;
        if let Some(level) = norm_avg {
            let newest = x[n - n / 4..]
                .iter()
                .rev()
                .fold(0., |sum, v| sum + abs2(*v));
            let oldest = x[..n / 4].iter().rev().fold(0., |sum, v| sum + abs2(*v));
            let least = if oldest < newest { oldest } else { newest };
            if !(least >= lost_audio * level / 4.) {
                phase += freq;
                lost += 1;
                continue;
            }
        }
        let rot = C::new((-phase).cos(), (-phase).sin());
        let turned = mul(filter(&w, x), rot);
        let err = quotient(C::new(want.re - turned.re, want.im - turned.im), rot);
        adapt(&mut w, x, &mut norm_avg, err, mu, 0.);
        let off = mul(turned, want.conj()).im / (abs2(want) + 1e-9);
        freq += ki * off;
        phase += kp * off + freq;
        mean = 0.98 * mean + 0.02 * abs2(err);
        errors.push(mean);
        let floor = errors[errors.len().saturating_sub(span)..]
            .iter()
            .fold(f64::INFINITY, |least, &v| if v < least { v } else { least });
        hot = if mean > 5.0 * floor + 1.0 { hot + 1 } else { 0 };
        if hot >= 2 && symbol + 1 > settled {
            left = true;
            break;
        }
    }
    Ok((
        done,
        lost,
        left,
        Training(w, norm_avg, phase, freq, mean, hot),
        errors.split_off(before),
    ))
}

/// Equalizer.output for one symbol; `x` is newest first, as the taps are.
#[pyfunction]
fn v32_output(taps: Vec<C>, mut x: Vec<C>) -> C {
    x.reverse();
    filter(&taps, &x)
}

/// Equalizer.adapt for one symbol: the taps and the average of the power. `x` is newest first, as the taps are.
#[pyfunction]
fn v32_adapt(
    mut taps: Vec<C>,
    mut x: Vec<C>,
    norm_avg: Option<f64>,
    err: C,
    mu: f64,
    leak: f64,
) -> (Vec<C>, Option<f64>) {
    let mut norm_avg = norm_avg;
    x.reverse();
    adapt(&mut taps, &x, &mut norm_avg, err, mu, leak);
    (taps, norm_avg)
}

/// One trellis constellation: its points in the order of the Python tables, for the ties, and their labels
/// Y0 Y1 Y2 Q3.., first bit on top.
#[pyclass(frozen)]
pub struct Trellis {
    points: Vec<C>,
    size2: Vec<f64>,            // abs(point) ** 2 + 1e-9
    cosets: [Vec<(C, u16)>; 8], // by Y0 << 2 | Y1Y2: the point and its uncoded bits
    by_label: Vec<C>,
    bits: usize,
    coded_7200: bool,
    next: [[usize; 4]; 8],
    diff: [usize; 16],   // 7200, V.32bis Table 1: prev << 2 | dibit -> new
    undiff: [usize; 16], // and back
}

/// A symbol as RateWatch keeps it: what the equalizer gave, the decoder's distances after it and its last dibit.
type Kept = (C, Option<([f64; 8], usize)>);

/// Looks in the data for the beginning of a far end's request for another speed (V.32bis section 8): 56 symbols of A and
/// C in turn from an answering modem, of A alone from a calling one. Sixteen that fit are enough to have the data read
/// one symbol at a time (v32_rate_session.RateSession): the decoder has let none of them out as bits by then.
#[pyclass]
pub struct RateWatch {
    a: C,
    alternating: bool,
    kept: VecDeque<Kept>, // oldest first
}

impl RateWatch {
    const KEPT: usize = 160; // three packets and what the decoder needs before them
    const FITS: usize = 16;

    fn keep(&mut self, symbol: C, decoder: Option<([f64; 8], usize)>) -> bool {
        if self.kept.len() == Self::KEPT {
            self.kept.pop_front();
        }
        self.kept.push_back((symbol, decoder));
        if self.kept.len() < Self::FITS {
            return false;
        }
        let (mut sum, mut energy, mut sign) = (C::new(0., 0.), 0., 1.);
        for (y, _) in self.kept.iter().rev().take(Self::FITS) {
            sum.re += sign * y.re;
            sum.im += sign * y.im;
            energy += power(*y);
            if self.alternating {
                sign = -sign;
            }
        }
        let n = Self::FITS as f64;
        let (size, rest) = (
            (power(sum) / power(self.a)).sqrt() / n,
            energy - power(sum) / n,
        );
        let turned = mul(sum, self.a.conj()); // C is -A: which of the two came first is not asked
        (0.5..=1.5).contains(&size) && turned.im.abs() <= turned.re.abs() && rest <= 0.1 * energy
    }
}

#[pymethods]
impl RateWatch {
    #[new]
    fn new(a: C, alternating: bool) -> PyResult<Self> {
        if !(power(a) > 0. && power(a).is_finite()) {
            return Err(PyValueError::new_err("the point A required"));
        }
        Ok(RateWatch {
            a,
            alternating,
            kept: VecDeque::with_capacity(Self::KEPT),
        })
    }

    /// One symbol, with the decoder's distances and last dibit if the rate has one: whether the last sixteen are the
    /// beginning of a request.
    #[pyo3(signature = (symbol, decoder=None))]
    fn feed(&mut self, symbol: C, decoder: Option<([f64; 8], usize)>) -> bool {
        self.keep(symbol, decoder)
    }

    /// The last symbols, oldest first.
    fn symbols(&self) -> Vec<C> {
        self.kept.iter().map(|(symbol, _)| *symbol).collect()
    }

    /// The last symbols with the decoder's state, oldest first, and forgets them.
    fn take(&mut self) -> Vec<Kept> {
        self.kept.drain(..).collect()
    }
}

/// The decoder and the loops around it, as Python keeps them.
#[derive(FromPyObject, IntoPyObject)]
struct Loops(Vec<C>, Option<f64>, f64, f64, f64, u32); // taps, _norm_avg, _ph_acc, _freq, _mse, descrambler
#[derive(FromPyObject, IntoPyObject)]
struct Survivors(Vec<f64>, Vec<Vec<u16>>, usize); // sv, paths, prev
#[derive(FromPyObject)]
struct Constants(f64, f64, f64, f64, f64, u32); // kp, ki, gate, mu, leak, scrambler tap

#[derive(Clone, Copy)]
struct Path([u16; TLEN], usize);

impl Path {
    fn then(mut self, step: u16) -> Path {
        if self.1 == TLEN {
            self.0.copy_within(1.., 0);
            self.0[TLEN - 1] = step;
        } else {
            self.0[self.1] = step;
            self.1 += 1;
        }
        self
    }
}

impl Trellis {
    /// The nearest point as Python finds it (the first of those with the smallest hypot), and for each coset the
    /// smallest squared distance with its uncoded bits.
    fn measure(&self, z: C) -> (usize, [(f64, u16); 8]) {
        let mut metrics = [(0., 0); 8];
        let mut least = f64::INFINITY;
        for (metric, coset) in metrics.iter_mut().zip(&self.cosets) {
            let mut best = (f64::INFINITY, 0);
            for &(p, low) in coset {
                let d = power(C::new(z.re - p.re, z.im - p.im));
                if d < best.0 {
                    best = (d, low);
                }
            }
            least = least.min(best.0);
            if self.coded_7200 {
                let d = |i: usize| abs2(C::new(z.re - coset[i].0.re, z.im - coset[i].0.im));
                let (first, second) = (d(0), d(1));
                best = if first < second {
                    (first, coset[0].1)
                } else {
                    (second, coset[1].1)
                };
            }
            *metric = best;
        }
        // hypot rounds: only among the points this near can its order differ from that of the squares
        let limit = least + 1e-12 * least.max(1.);
        let (mut nearest, mut size) = (0, f64::INFINITY);
        for (i, p) in self.points.iter().enumerate() {
            let d = C::new(z.re - p.re, z.im - p.im);
            if power(d) <= limit {
                let s = d.re.hypot(d.im);
                if s < size {
                    (nearest, size) = (i, s);
                }
            }
        }
        (nearest, metrics)
    }

    fn undo(&self, prev: &mut usize, step: u16) -> u32 {
        let (k, low) = ((step >> 8) as usize, (step & 0xff) as u32);
        if self.coded_7200 {
            let dibit = self.undiff[((*prev << 2) | k) & 15] as u32;
            *prev = k;
            return (dibit << 1) | (low & 1);
        }
        let y = ((k & 1) << 1) | (k >> 1);
        let dq = (y + 4 - *prev) & 3;
        *prev = y;
        (((dq & 1) << (self.bits - 1)) | ((dq >> 1) << (self.bits - 2))) as u32 | low
    }
}

fn feedback(wd: u32, tap: u32) -> u32 {
    ((wd >> (23 - tap)) ^ wd) & 1
}

#[pymethods]
impl Trellis {
    #[new]
    fn new(
        points: Vec<C>,
        labels: Vec<usize>,
        bits: usize,
        next: [[usize; 4]; 8],
        diff: [usize; 16],
    ) -> PyResult<Self> {
        if !(3..=6).contains(&bits) {
            return Err(PyValueError::new_err("3 to 6 bits a symbol required"));
        }
        let count = 1usize << (bits + 1);
        let mut seen = vec![false; count];
        if points.len() != count
            || labels.len() != count
            || labels
                .iter()
                .any(|&l| l >= count || std::mem::replace(&mut seen[l], true))
            || next.iter().flatten().any(|&s| s > 7)
            || diff.iter().any(|&d| d > 3)
        {
            return Err(PyValueError::new_err("one point for every label required"));
        }
        let mut cosets: [Vec<(C, u16)>; 8] = Default::default();
        let mut by_label = vec![C::new(0., 0.); count];
        for (&p, &label) in points.iter().zip(&labels) {
            cosets[label >> (bits - 2)].push((p, (label & ((1 << (bits - 2)) - 1)) as u16));
            by_label[label] = p;
        }
        let mut undiff = [0; 16];
        for (i, &new) in diff.iter().enumerate() {
            undiff[(i & 12) | new] = i & 3;
        }
        Ok(Trellis {
            size2: points.iter().map(|&p| abs2(p) + 1e-9).collect(),
            points,
            cosets,
            by_label,
            bits,
            coded_7200: bits == 3,
            next,
            diff,
            undiff,
        })
    }

    /// `count` data symbols (V32Modem._dd). `u` begins with the oldest input of the first equalizer window. With
    /// `watch` also each symbol's phase error and radius, for the debug report. Ends early, with the number of symbols
    /// done, where the last sixteen look like a request for another speed (`rates`).
    #[pyo3(signature = (u, count, loops, survivors, constants, watch, rates=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn receive(
        &self,
        u: Vec<C>,
        count: usize,
        loops: Loops,
        survivors: Survivors,
        constants: Constants,
        watch: bool,
        mut rates: Option<PyRefMut<'_, RateWatch>>,
    ) -> PyResult<(Vec<u8>, Loops, Survivors, Vec<(f64, f64)>, usize, bool)> {
        let Loops(mut w, mut norm_avg, mut phase, mut freq, mut mse, mut wd) = loops;
        let Survivors(sv, paths, mut prev) = survivors;
        let Constants(kp, ki, gate, mu, leak, tap) = constants;
        let n = w.len();
        if n == 0
            || count == 0
            || u.len() < n
            || (u.len() - n) / 2 < count - 1
            || sv.len() != 8
            || paths.len() != 8
            || paths.iter().any(|p| p.len() > TLEN)
            || prev > 3
            || !(1..=22).contains(&tap)
        {
            return Err(PyValueError::new_err("receiver state of the wrong size"));
        }
        let mut sv: [f64; 8] = sv.try_into().unwrap();
        let mut held = [Path([0; TLEN], 0); 8];
        for (to, from) in held.iter_mut().zip(&paths) {
            to.0[..from.len()].copy_from_slice(from);
            to.1 = from.len();
        }
        let mut out = Vec::with_capacity(count * self.bits);
        let (mut seen, mut done, mut request) = (Vec::new(), 0, false);
        for symbol in 0..count {
            if request {
                break;
            }
            done += 1;
            let x = &u[2 * symbol..2 * symbol + n]; // oldest first; taps are newest first
            let yr = mul(filter(&w, x), C::new((-phase).cos(), (-phase).sin()));
            let (nearest, metrics) = self.measure(yr);
            let d = self.points[nearest];
            let error = C::new(d.re - yr.re, d.im - yr.im);
            let error2 = abs2(error);
            let perr = mul(yr, d.conj()).im / self.size2[nearest];
            freq += ki * perr;
            phase += kp * perr + freq;
            mse = 0.99 * mse + 0.01 * error2;
            if watch {
                let (turned, size) = (mul(yr, d.conj()), d.re.hypot(d.im));
                let angle = if size > 0. {
                    turned.im.atan2(turned.re)
                } else {
                    0.
                };
                seen.push((angle, yr.re.hypot(yr.im) / (size + 1e-9)));
            }
            if error2 < gate {
                let err = mul(error, C::new(phase.cos(), phase.sin()));
                adapt(&mut w, x, &mut norm_avg, err, mu, leak);
            }
            // the decoder: which way into each state is the shortest
            let (mut length, mut from) = ([INF; 8], [None; 8]);
            for j in 0..8 {
                if sv[j] >= INF {
                    continue;
                }
                for k in 0..4 {
                    let (metric, low) = metrics[(j & 1) * 4 + k];
                    let to = self.next[j][k];
                    let total = sv[j] * 0.99 + metric;
                    if total < length[to] {
                        length[to] = total;
                        from[to] = Some((j, ((k as u16) << 8) | low));
                    }
                }
            }
            let mut survivors = [Path([0; TLEN], 0); 8];
            for (path, way) in survivors.iter_mut().zip(from) {
                if let Some((j, step)) = way {
                    *path = held[j].then(step);
                }
            }
            (sv, held) = (length, survivors);
            let mut best = 0;
            for j in 1..8 {
                if sv[j] < sv[best] {
                    best = j;
                }
            }
            if let Some(rates) = rates.as_deref_mut() {
                let last = match held[best] {
                    Path(_, 0) => None,
                    Path(steps, length) => {
                        let k = (steps[length - 1] >> 8) as usize;
                        Some((sv, ((k & 1) << 1) | (k >> 1)))
                    }
                };
                request = rates.keep(yr, last);
            }
            if held[best].1 < TLEN {
                continue;
            }
            let group = self.undo(&mut prev, held[best].0[0]);
            for shift in (0..self.bits).rev() {
                let bit = (group >> shift) & 1;
                out.push((bit ^ feedback(wd, tap)) as u8);
                wd = (wd >> 1) | (bit << 22);
            }
        }
        let paths = held.iter().map(|p| p.0[..p.1].to_vec()).collect();
        Ok((
            out,
            Loops(w, norm_avg, phase, freq, mse, wd),
            Survivors(sv.to_vec(), paths, prev),
            seen,
            done,
            request,
        ))
    }

    /// Data bits to symbols: the scrambler and the encoder (state, previous differential value).
    fn encode(
        &self,
        bits: Vec<u8>,
        mut wd: u32,
        tap: u32,
        mut state: usize,
        mut prev: usize,
    ) -> PyResult<(Vec<C>, u32, usize, usize)> {
        if bits.len() % self.bits != 0 || state > 7 || prev > 3 || !(1..=22).contains(&tap) {
            return Err(PyValueError::new_err(
                "whole symbols and a valid encoder state required",
            ));
        }
        let mut out = Vec::with_capacity(bits.len() / self.bits);
        for group in bits.chunks_exact(self.bits) {
            let mut b = 0;
            for &bit in group {
                let line = (bit as u32 & 1) ^ feedback(wd, tap);
                wd = (wd >> 1) | (line << 22);
                b = (b << 1) | line as usize;
            }
            let (top, low) = (b >> (self.bits - 2), b & ((1 << (self.bits - 2)) - 1));
            let k;
            if self.coded_7200 {
                k = self.diff[(prev << 2) | top];
                prev = k;
            } else {
                prev = (prev + (((top & 1) << 1) | (top >> 1))) & 3; // Y2Y1 = previous + Q2Q1
                k = ((prev & 1) << 1) | (prev >> 1);
            }
            out.push(self.by_label[(((state & 1) << 2 | k) << (self.bits - 2)) | low]);
            state = self.next[state][k];
        }
        Ok((out, wd, state, prev))
    }
}

/// The transmitter's pulse shaping and modulation (V32CallerTx.tx_samples).
#[pyclass(frozen)]
pub struct Shaper {
    phases: Vec<Vec<(i64, f64)>>,
    per_sample: i64,
    carrier: f64, // 2 pi times the carrier
    fs: f64,
}

#[pymethods]
impl Shaper {
    #[new]
    fn new(phases: Vec<Vec<(i64, f64)>>, per_sample: i64, carrier: f64, fs: f64) -> PyResult<Self> {
        if phases.is_empty() || per_sample < 1 || !(fs > 0.) {
            return Err(PyValueError::new_err(
                "pulse phases, grid step and rate required",
            ));
        }
        Ok(Shaper {
            phases,
            per_sample,
            carrier,
            fs,
        })
    }

    /// `count` samples from sample `n` on; `symbols[0]` is symbol number `first`, and those outside are silence.
    fn run(&self, symbols: Vec<C>, first: i64, n: i64, count: i64) -> Vec<i64> {
        (n..n + count)
            .map(|n| {
                let at = self.per_sample * n;
                let per_symbol = self.phases.len() as i64;
                let (origin, phase) = (at.div_euclid(per_symbol), at.rem_euclid(per_symbol));
                let mut acc = C::new(0., 0.);
                for &(offset, coefficient) in &self.phases[phase as usize] {
                    let index = origin + offset - first;
                    if index >= 0 && (index as usize) < symbols.len() {
                        let v = symbols[index as usize];
                        acc.re += v.re * coefficient;
                        acc.im += v.im * coefficient;
                    }
                }
                let theta = self.carrier * n as f64 / self.fs;
                (acc.re * theta.cos() - acc.im * theta.sin()).round_ties_even() as i64
            })
            .collect()
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Fir>()?;
    module.add_class::<Trellis>()?;
    module.add_class::<RateWatch>()?;
    module.add_class::<Shaper>()?;
    module.add_function(wrap_pyfunction!(v32_receive, module)?)?;
    module.add_function(wrap_pyfunction!(v32_output, module)?)?;
    module.add_function(wrap_pyfunction!(v32_adapt, module)?)?;
    module.add_function(wrap_pyfunction!(v32_train, module)?)
}
