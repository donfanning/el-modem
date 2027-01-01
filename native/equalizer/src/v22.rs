//! V.22/V.22bis: the receive filter and symbol timing, runs of data symbols between two events, and the transmitter.
//!
//! Python (v22.py) owns the modem and its state, as with V.32 (v32.rs). NumPy adds up in its own order, so the received
//! symbols are those of the Python path to about ten digits rather than to the last bit; from the symbols on, and in
//! the transmitter up to the carrier, every operation is in the order of the Python code. The carriers repeat after at
//! most 40 samples and come from a table: the samples sent are those of the Python path once rounded.
//! A steady tone has no symbol timing: the first guess at one is rounding there, and may differ between the paths.
use crate::g711::encoded;
use numpy::Complex64 as C;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{collections::VecDeque, f64::consts::PI};

const FS: f64 = 8000.;
const BAUD: f64 = 600.;
const T: f64 = FS / BAUD;
const KEPT: usize = 4800; // samples the timing and the interpolation may look back on: 0.6 s

fn mul(a: C, b: C) -> C {
    C::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn size(z: C) -> f64 {
    z.re.hypot(z.im)
}

/// One turn of a carrier, cosine and sine, and then over again from any sample number.
struct Carrier {
    hz: f64,
    turn: Vec<(f64, f64)>, // empty: it does not repeat within a second
}

impl Carrier {
    fn new(hz: f64) -> Self {
        let repeats = (1..=FS as usize).find(|&n| (hz * n as f64 / FS).fract() == 0.);
        let turn = (0..repeats.unwrap_or(0))
            .map(|n| Self::angle(hz, n as i64).sin_cos())
            .map(|(sin, cos)| (cos, sin))
            .collect();
        Carrier { hz, turn }
    }

    fn angle(hz: f64, n: i64) -> f64 {
        2. * PI * hz * n as f64 / FS
    }

    /// The carrier from sample `first` on.
    fn from(&self, first: i64) -> impl Iterator<Item = (f64, f64)> + '_ {
        let mut at = match self.turn.len() {
            0 => 0,
            n => first.rem_euclid(n as i64) as usize,
        };
        (first..).map(move |n| {
            if self.turn.is_empty() {
                let (sin, cos) = Self::angle(self.hz, n).sin_cos();
                return (cos, sin);
            }
            let now = self.turn[at];
            at = if at + 1 == self.turn.len() { 0 } else { at + 1 };
            now
        })
    }
}

/// The dot product of the taps with every stretch of `x` they cover, added to `out`, for both parts of a complex signal
/// at once: sixteen sums side by side each, as one that waits for the last addition is no faster on a processor that
/// could do several. `FUSED`: the processor multiplies and adds in one instruction.
#[inline(always)]
fn filtered_with<const FUSED: bool>(x: [&[f64]; 2], taps: &[f64], out: &mut [Vec<f64>; 2]) {
    let add = |sum: f64, a: f64, b: f64| {
        if FUSED {
            a.mul_add(b, sum)
        } else {
            sum + a * b
        }
    };
    let spans = x[0].windows(taps.len()).zip(x[1].windows(taps.len()));
    for span in spans.map(|(re, im)| [re, im]) {
        let mut sums = [[0.; 16]; 2];
        let hs = taps.chunks_exact(16);
        let (parts, last) = (span.map(|x| x.chunks_exact(16)), hs.remainder());
        let rest = parts.clone().map(|x| {
            let pairs = x.remainder().iter().zip(last);
            pairs.fold(0., |sum, (a, b)| add(sum, *a, *b))
        });
        let [res, ims] = parts;
        for (h, (re, im)) in hs.zip(res.zip(ims)) {
            for i in 0..16 {
                sums[0][i] = add(sums[0][i], h[i], re[i]);
                sums[1][i] = add(sums[1][i], h[i], im[i]);
            }
        }
        for ((out, s), rest) in out.iter_mut().zip(&sums).zip(rest) {
            let mut four = [0.; 4];
            for i in 0..4 {
                four[i] = (s[i] + s[i + 4]) + (s[i + 8] + s[i + 12]);
            }
            out.push((four[0] + four[1]) + (four[2] + four[3]) + rest);
        }
    }
}

fn filtered(x: [&[f64]; 2], taps: &[f64], out: &mut [Vec<f64>; 2]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn fused(x: [&[f64]; 2], taps: &[f64], out: &mut [Vec<f64>; 2]) {
            filtered_with::<true>(x, taps, out)
        }
        #[target_feature(enable = "avx2")]
        fn wide(x: [&[f64]; 2], taps: &[f64], out: &mut [Vec<f64>; 2]) {
            filtered_with::<false>(x, taps, out)
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has them.
            return unsafe {
                if std::arch::is_x86_feature_detected!("fma") {
                    fused(x, taps, out)
                } else {
                    wide(x, taps, out)
                }
            };
        }
    }
    filtered_with::<{ cfg!(target_arch = "aarch64") }>(x, taps, out)
}

wide! {
    /// What lies in each of the 40 samples after which a symbol begins at the same place again. `first`: the number of
    /// the first sample.
    fn folded(energy: &[f64], first: usize) -> [f64; 40] {
        let mut sums = [0.; 40];
        let (before, whole) = energy.split_at(((40 - first % 40) % 40).min(energy.len()));
        for (i, e) in before.iter().enumerate() {
            sums[first % 40 + i] += e;
        }
        for row in whole.chunks(40) {
            for (sum, e) in sums.iter_mut().zip(row) {
                *sum += e;
            }
        }
        sums
    }
}

wide! {
    fn add_scaled(to: &mut [f64], pulse: &[f64], by: f64) {
        for (sum, w) in to.iter_mut().zip(pulse) {
            *sum += by * w;
        }
    }
}

/// The matched filter's output, and the symbols read from it (_Rx). `end` counts the samples filtered so far.
#[pyclass]
pub struct V22Front {
    carrier: Carrier,
    taps: Vec<f64>, // the last one first
    tail: [Vec<f64>; 2],
    out: [Vec<f64>; 2],
    energy: Vec<f64>, // of each of `out`
    end: i64,
    oldest: i64, // the first output that may be used: as after every block of the Python path, 0.6 s are kept
    line: Vec<C>, // exp(-2j pi BAUD n / FS), which repeats
    window: Vec<(f64, f64)>, // cosine and sine of pi m / 6, for the twelve samples a symbol is read from
}

#[pymethods]
impl V22Front {
    #[new]
    fn new(carrier: f64, mut taps: Vec<f64>) -> PyResult<Self> {
        if taps.is_empty() || !carrier.is_finite() {
            return Err(PyValueError::new_err("filter taps required"));
        }
        taps.reverse();
        let silence = vec![0.; taps.len() - 1];
        Ok(V22Front {
            carrier: Carrier::new(carrier),
            taps,
            tail: [silence.clone(), silence],
            out: [Vec::new(), Vec::new()],
            energy: Vec::new(),
            end: 0,
            oldest: 0,
            line: (0..40)
                .map(|n| -2. * PI * BAUD * n as f64 / FS)
                .map(|angle| C::new(angle.cos(), angle.sin()))
                .collect(),
            window: (-5..7)
                .map(|m| PI * m as f64 / 6.)
                .map(|angle| (angle.cos(), angle.sin()))
                .collect(),
        })
    }

    /// Mix down and filter. Returns the mean power of the input and of the output and, if `want`ed, the output.
    fn filter(&mut self, x: Vec<f64>, want: bool) -> (f64, f64, Vec<C>) {
        for (v, (cos, sin)) in x.iter().zip(self.carrier.from(self.end)) {
            self.tail[0].push(v * cos);
            self.tail[1].push(-v * sin);
        }
        let (mut power, before) = (0., self.energy.len());
        filtered([&self.tail[0], &self.tail[1]], &self.taps, &mut self.out);
        for part in &mut self.tail {
            part.drain(..x.len());
        }
        for (re, im) in self.out[0][before..].iter().zip(&self.out[1][before..]) {
            let e = re * re + im * im;
            power += e;
            self.energy.push(e);
        }
        self.end += x.len() as i64;
        let count = x.len() as f64;
        let new = if want {
            let parts = self.out[0][before..].iter().zip(&self.out[1][before..]);
            parts.map(|(&re, &im)| C::new(re, im)).collect()
        } else {
            Vec::new()
        };
        let heard = x.iter().map(|v| v * v).sum::<f64>() / count;
        (heard, power / count, new)
    }

    /// A block of 16-bit samples while there is a carrier: `filter`, `symbols` and `forget` in one.
    #[allow(clippy::type_complexity)]
    fn hear(
        &mut self,
        pcm: &[u8],
        since: i64,
        next: Option<f64>,
        held: f64,
    ) -> PyResult<(f64, f64, Vec<C>, Option<f64>, f64)> {
        let x = pcm.chunks_exact(2);
        let x = x.map(|v| i16::from_le_bytes([v[0], v[1]]) as f64).collect();
        let (heard, level, _) = self.filter(x, false);
        let (found, next, held) = self.symbols(since, next, held)?;
        self.forget();
        Ok((heard, level, found, next, held))
    }

    /// _Rx._symbols: the symbols whose time has come, the time of the next, and how well the timing is held.
    /// `since`: the first output that belongs to the signal.
    fn symbols(
        &mut self,
        since: i64,
        mut next: Option<f64>,
        mut held: f64,
    ) -> PyResult<(Vec<C>, Option<f64>, f64)> {
        let mut found = Vec::new();
        let base = self.end - self.energy.len() as i64;
        let first = since.max(self.oldest).max(self.end - (0.25 * FS) as i64);
        if self.end - first < 240 {
            return Ok((found, next, held));
        }
        let (mut line, mut power) = (C::new(0., 0.), 0.);
        let sums = folded(&self.energy[(first - base) as usize..], first as usize);
        for (e, turn) in sums.into_iter().zip(&self.line) {
            line.re += e * turn.re;
            line.im += e * turn.im;
            power += e;
        }
        let tau = (-line.im.atan2(line.re) / (2. * PI * BAUD) * FS).rem_euclid(T);
        let strength = (size(line) / f64::max(power, 1e-12)).powi(2);
        let mut at = match next {
            None => {
                held = strength / 0.15;
                tau + ((since as f64 - tau) / T).ceil() * T
            }
            Some(at) => {
                let off = (at - tau + T / 2.).rem_euclid(T) - T / 2.;
                held = 0.85 * held + strength;
                at - off * strength / f64::max(held, 1e-12)
            }
        };
        if !(at > -1e6 && at.is_finite()) {
            return Err(PyValueError::new_err("a symbol time required"));
        }
        while at + 8. < self.end as f64 {
            let whole = at.floor();
            let (i, part) = (whole as i64, at - whole);
            if i - 5 >= self.oldest {
                let from = (i - 5 - base) as usize;
                let (re, im) = (&self.out[0][from..from + 12], &self.out[1][from..from + 12]);
                // sin(pi d) / (pi d) * (0.5 + 0.5 cos(pi d / 6)) for d = m - part: the sines of m and of part are enough
                let (sin, (s, c)) = ((PI * part).sin(), (PI * part / 6.).sin_cos());
                let mut y = C::new(0., 0.);
                for (i, (cos_m, sin_m)) in self.window.iter().enumerate() {
                    let d = i as f64 - 5. - part;
                    let sinc = match (d == 0., i % 2) {
                        (true, _) => 1.,
                        (_, 0) => sin / (PI * d), // an odd m
                        _ => -sin / (PI * d),
                    };
                    let w = sinc * (0.5 + 0.5 * (cos_m * c + sin_m * s));
                    y.re += re[i] * w;
                    y.im += im[i] * w;
                }
                found.push(y);
            }
            at += T;
        }
        next = Some(at);
        Ok((found, next, held))
    }

    /// Give up output nobody can ask for any more, after a block without a signal or with the symbols of one.
    fn forget(&mut self) {
        self.oldest = self.oldest.max(self.end - KEPT as i64);
        if self.energy.len() > 2 * KEPT {
            let old = (self.oldest - (self.end - self.energy.len() as i64)) as usize;
            for part in self.out.iter_mut().chain([&mut self.energy]) {
                part.drain(..old);
            }
        }
    }
}

/// The 16 points of V.22bis, Figure 2: the quadrant, the last two bits and where (v22.py: POINTS).
const POINTS: [(i64, u8, f64, f64); 16] = [
    (1, 0, 1., 1.),
    (1, 1, 3., 1.),
    (1, 2, 1., 3.),
    (1, 3, 3., 3.),
    (2, 0, -1., 1.),
    (2, 2, -3., 1.),
    (2, 1, -1., 3.),
    (2, 3, -3., 3.),
    (3, 0, -1., -1.),
    (3, 1, -3., -1.),
    (3, 2, -1., -3.),
    (3, 3, -3., -3.),
    (4, 0, 1., -1.),
    (4, 2, 3., -1.),
    (4, 1, 1., -3.),
    (4, 3, 3., -3.),
];

/// The nearest point, and the square of how far it is.
fn nearest(y: C) -> (usize, f64) {
    let mut best = (0, f64::INFINITY);
    for (i, point) in POINTS.iter().enumerate() {
        let off = (point.2 - y.re) * (point.2 - y.re) + (point.3 - y.im) * (point.3 - y.im);
        if off < best.1 {
            best = (i, off);
        }
    }
    best
}

/// The receiver between two symbols, as Python keeps it: _ph, _freq, _agc, _rx_quadrant; _n11, _alt, _prev_dibit;
/// _ones, _zeros, _qam_ones; the descrambler's register, newest bit first; _qmon_n, _qmon_pow, _qmon_err.
#[derive(FromPyObject, IntoPyObject)]
struct Loops(f64, f64, f64, i64);
#[derive(FromPyObject, IntoPyObject)]
struct Dibits(u64, u64, u8);
#[derive(FromPyObject, IntoPyObject)]
struct Runs(u64, u64, u64);
#[derive(FromPyObject, IntoPyObject, Clone, Copy)]
struct Quality(u64, f64, f64);

fn is_register(bits: &[u8]) -> bool {
    bits.len() == 17 && bits.iter().all(|&bit| bit < 2)
}

fn turn(quadrant: i64, last: i64) -> u8 {
    [1, 0, 2, 3][(quadrant - last).rem_euclid(4) as usize] // _CHANGE_INV
}

/// V22Modem._on_symbol for data symbols up to the next event: a symbol that completes S1, or one after which the
/// measured error (if `measure`d: symbols in a frame, in the window, and the limit) asks for a look at the rate. `qam`:
/// 16 points, at 2400. Returns the turned symbols, the descrambled bits and the state.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v22_symbols(
    symbols: Vec<C>,
    qam: bool,
    loops: Loops,
    dibits: Dibits,
    runs: Runs,
    register: &[u8],
    mut quality: Quality,
    measure: Option<(u64, u64, f64)>,
) -> PyResult<(Vec<C>, Vec<u8>, Loops, Dibits, Runs, Vec<u8>, Quality)> {
    let Loops(mut phase, mut freq, mut agc, mut quadrant) = loops;
    let Dibits(mut marks, mut alternating, mut before) = dibits;
    let Runs(mut ones, mut zeros, mut qam_ones) = runs;
    if !is_register(register) || measure.is_some_and(|m| m.1 == 0) {
        return Err(PyValueError::new_err("17 bits of descrambler required"));
    }
    let mut register: VecDeque<u8> = register.iter().copied().collect();
    let (mut turned, mut bits) = (Vec::new(), Vec::new());
    let first_angle = f64::atan2(1., 3.);
    for z in symbols {
        let y = mul(z, C::new((-phase).cos(), (-phase).sin()));
        // as Python divides by a complex(agc, 0): in digital silence the sign of a zero decides the quadrant
        let y = C::new((y.re + y.im * 0.) / agc, (y.im - y.re * 0.) / agc);
        let (q, last, error, gain);
        let mut measured = quality;
        if !qam {
            let angle = y.im.atan2(y.re);
            let k = ((angle - first_angle) / (PI / 2.)).round_ties_even() as i64;
            q = k.rem_euclid(4) + 1;
            last = 0;
            let meant = first_angle + (q - 1) as f64 * PI / 2.;
            error = (angle - meant + PI).rem_euclid(2. * PI) - PI;
            gain = 0.05 * (size(z) / 10f64.sqrt() - agc);
        } else {
            let (quadrant, bits, re, im) = POINTS[nearest(y).0];
            let point = C::new(re, im);
            (q, last) = (quadrant, bits);
            if let Some((frame, window, limit)) = measure {
                let Quality(mut n, mut power, mut mean) = quality;
                n += 1;
                let a = 1. / n.min(window) as f64;
                power += a * (y.norm_sqr() - power);
                let scale = if power > 0. { (10. / power).sqrt() } else { 1. };
                mean += a * (nearest(C::new(y.re * scale, y.im * scale)).1 - mean);
                if n >= frame && !(mean < limit) {
                    break;
                }
                measured = Quality(n, power, mean);
            }
            let e = mul(y, point.conj());
            error = e.im.atan2(e.re);
            gain = 0.002 * (size(z) / size(point) - agc);
        }
        let dibit = turn(q, quadrant);
        let now = if dibit != before && dibit + before == 3 && dibit % 3 == 0 {
            alternating + 1
        } else {
            0
        };
        if now >= 12 {
            break;
        }
        (alternating, before, quadrant, quality) = (now, dibit, q, measured);
        marks = if dibit == 3 && !qam { marks + 1 } else { 0 };
        freq += 0.002 * error;
        phase += 0.15 * error + freq;
        agc += gain;
        turned.push(y);
        let count = if qam { 4 } else { 2 };
        for bit in [dibit >> 1, dibit & 1, last >> 1, last & 1]
            .into_iter()
            .take(count)
        {
            let data = bit ^ register[13] ^ register[16];
            register.pop_back();
            register.push_front(bit);
            (ones, zeros) = if data == 1 {
                (ones + 1, 0)
            } else {
                (0, zeros + 1)
            };
            qam_ones = if data == 1 && count == 4 {
                qam_ones + 1
            } else {
                0
            };
            bits.push(data);
        }
    }
    Ok((
        turned,
        bits,
        Loops(phase, freq, agc, quadrant),
        Dibits(marks, alternating, before),
        Runs(ones, zeros, qam_ones),
        register.into(),
        quality,
    ))
}

/// V22Modem._next_symbol for data bits, or scrambled ones: the scrambler (register, ones, guard) and the mapping.
/// At 1200, two bits a symbol, the point of 01 is sent.
#[pyfunction]
fn v22_encode(
    bits: &[u8],
    register: &[u8],
    mut ones: u64,
    guard: bool,
    mut quadrant: usize,
    per_symbol: usize,
) -> PyResult<(Vec<C>, Vec<u8>, u64, usize)> {
    if !is_register(register)
        || !matches!(per_symbol, 2 | 4)
        || bits.len() % per_symbol != 0
        || !(1..=4).contains(&quadrant)
    {
        return Err(PyValueError::new_err(
            "whole symbols and a valid scrambler state required",
        ));
    }
    let mut register: VecDeque<u8> = register.iter().copied().collect();
    let mut out = Vec::with_capacity(bits.len() / per_symbol);
    for group in bits.chunks_exact(per_symbol) {
        let mut line = [0; 4];
        for (to, &bit) in line.iter_mut().zip(group) {
            let mut bit = bit & 1;
            if guard && ones >= 64 {
                bit ^= 1;
                ones = 0;
            }
            bit ^= register[13] ^ register[16];
            register.pop_back();
            register.push_front(bit);
            ones = if bit == 1 { ones + 1 } else { 0 };
            *to = bit as usize;
        }
        quadrant = (quadrant - 1 + [1, 0, 2, 3][line[0] << 1 | line[1]]) % 4 + 1;
        let last = if per_symbol == 4 {
            (line[2] << 1 | line[3]) as u8
        } else {
            1
        };
        let row = &POINTS[4 * (quadrant - 1)..4 * quadrant];
        out.extend(row.iter().filter(|p| p.1 == last).map(|p| C::new(p.2, p.3)));
    }
    Ok((out, register.into(), ones, quadrant))
}

/// The transmitter's pulse shaping (_Shaper) and modulation.
#[pyclass]
pub struct V22Shaper {
    tables: Vec<(i64, Vec<f64>)>, // where the pulse of each symbol phase begins, and the pulse
    #[pyo3(get)]
    span: usize,
    sum: [Vec<f64>; 2], // what the symbols so far add up to, from the sample `sent` on
    sent: i64,
    #[pyo3(get)]
    k: i64,
    carrier: Carrier,
}

#[pymethods]
impl V22Shaper {
    #[new]
    fn new(tables: Vec<(i64, Vec<f64>)>, span: usize) -> PyResult<Self> {
        if tables.len() != 3
            || tables
                .iter()
                .any(|(offset, pulse)| offset.unsigned_abs() > 8000 || pulse.len() > 8000)
        {
            return Err(PyValueError::new_err(
                "the pulse of three symbol phases, of a second at most, required",
            ));
        }
        Ok(V22Shaper {
            tables,
            span,
            sum: [Vec::new(), Vec::new()],
            sent: 0,
            k: 0,
            carrier: Carrier::new(0.),
        })
    }

    /// Add these symbols and send `count` samples at this carrier and level.
    fn passband(&mut self, symbols: Vec<C>, count: usize, carrier: f64, level: f64) -> Vec<f64> {
        for a in symbols {
            let (offset, pulse) = &self.tables[(self.k % 3) as usize];
            let start = self.k / 3 * 40 + offset - self.sent;
            let gone = usize::try_from(-start).unwrap_or(0).min(pulse.len()); // sent without it
            let at = usize::try_from(start).unwrap_or(0);
            for (sum, part) in self.sum.iter_mut().zip([a.re, a.im]) {
                sum.resize(sum.len().max(at + pulse.len() - gone), 0.);
                add_scaled(&mut sum[at..], &pulse[gone..], part);
            }
            self.k += 1;
        }
        if carrier != self.carrier.hz {
            self.carrier = Carrier::new(carrier);
        }
        let first = self.sent;
        self.sent += count as i64;
        let [re, im] = &mut self.sum;
        for part in [&mut *re, &mut *im] {
            part.resize(part.len().max(count), 0.);
        }
        re.drain(..count)
            .zip(im.drain(..count))
            .zip(self.carrier.from(first))
            .map(|((re, im), (cos, sin))| (re * cos - im * sin) * level)
            .collect()
    }

    /// The same as 16-bit samples.
    fn samples(&mut self, symbols: Vec<C>, count: usize, carrier: f64, level: f64) -> Vec<i64> {
        self.passband(symbols, count, carrier, level)
            .into_iter()
            .map(|v| v.round_ties_even().clamp(-32768., 32767.) as i64)
            .collect()
    }

    /// The same as G.711 codewords.
    #[pyo3(signature = (symbols, count, carrier, level, alaw))]
    fn coded<'py>(
        &mut self,
        py: Python<'py>,
        symbols: Vec<C>,
        count: usize,
        carrier: f64,
        level: f64,
        alaw: bool,
    ) -> Bound<'py, PyBytes> {
        encoded(py, self.samples(symbols, count, carrier, level), alaw)
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<V22Front>()?;
    module.add_class::<V22Shaper>()?;
    module.add_function(wrap_pyfunction!(v22_symbols, module)?)?;
    module.add_function(wrap_pyfunction!(v22_encode, module)?)
}
