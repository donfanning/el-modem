//! V.90 downstream frames both ways (`v90_digital_phase4`, `v90_digital_phase4_rx`, without spectral shaping), and the
//! V.92 PCM upstream's sender (`v92_pcm_upstream.PcmUpstreamTransmitter`).
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

const FRAME: usize = 6;
const NOT_A_POINT: u16 = u16::MAX;

/// A mapper profile: the points of each interval and how many bits choose them.
#[pyclass]
struct V90Frames {
    /// Per interval the codewords of its points with a positive sign.
    codewords: [Vec<u8>; FRAME],
    /// Per interval and codeword the point's number, and 256 with a positive sign.
    points: [[u16; 256]; FRAME],
    k: usize,
}

#[pymethods]
impl V90Frames {
    #[new]
    fn new(codewords: [Vec<u8>; FRAME], k: usize) -> PyResult<Self> {
        if !(1..=39).contains(&k) || codewords.iter().any(|c| c.is_empty() || c.len() > 128) {
            return Err(PyValueError::new_err("V.90 mapper profile"));
        }
        let mut points = [[NOT_A_POINT; 256]; FRAME];
        for (points, codewords) in points.iter_mut().zip(&codewords) {
            for (number, codeword) in codewords.iter().enumerate() {
                points[*codeword as usize] = number as u16 | 256;
                points[(*codeword ^ 0x80) as usize] = number as u16;
            }
        }
        Ok(Self {
            codewords,
            points,
            k,
        })
    }

    /// Nothing in it ever changes, so a copy can be itself.
    fn __deepcopy__<'py>(this: Bound<'py, Self>, _memo: Bound<'py, PyAny>) -> Bound<'py, Self> {
        this
    }

    /// Whole frames of bits: the codewords, the scrambler's register and the last sign.
    fn encode<'py>(
        &self,
        py: Python<'py>,
        bits: &[u8],
        mut register: u32,
        mut sign: u8,
    ) -> PyResult<(Bound<'py, PyBytes>, u32, u8)> {
        if bits.len() % (FRAME + self.k) != 0 || bits.iter().any(|bit| *bit > 1) || sign > 1 {
            return Err(PyValueError::new_err("whole V.90 frames of bits"));
        }
        let mut out = Vec::with_capacity(bits.len() / (FRAME + self.k) * FRAME);
        for frame in bits.chunks_exact(FRAME + self.k) {
            let mut scrambled = 0u64;
            for (i, bit) in frame.iter().enumerate() {
                let bit = u32::from(*bit) ^ (register >> 17 ^ register >> 22) & 1;
                register = (register << 1 | bit) & 0x7f_ffff;
                scrambled |= u64::from(bit) << i;
            }
            let mut value = scrambled >> FRAME;
            for (i, points) in self.codewords.iter().enumerate() {
                sign ^= (scrambled >> i & 1) as u8;
                let count = points.len() as u64;
                out.push(points[(value % count) as usize] ^ if sign == 1 { 0 } else { 0x80 });
                value /= count;
            }
        }
        Ok((PyBytes::new(py, &out), register, sign))
    }

    /// Whole frames of codewords: the bits, the descrambler's register (newest bit lowest) and the last sign. None where
    /// they are not all points of the profile.
    fn decode<'py>(
        &self,
        py: Python<'py>,
        codewords: &[u8],
        mut register: u32,
        mut sign: u8,
    ) -> PyResult<Option<(Bound<'py, PyBytes>, u32, u8)>> {
        if codewords.len() % FRAME != 0 || sign > 1 {
            return Err(PyValueError::new_err("whole V.90 frames of codewords"));
        }
        let mut out = Vec::with_capacity(codewords.len() / FRAME * (FRAME + self.k));
        for frame in codewords.chunks_exact(FRAME) {
            let (mut signs, mut value, mut scale) = (0u64, 0u64, 1u64);
            for (i, (codeword, points)) in frame.iter().zip(&self.points).enumerate() {
                let point = points[*codeword as usize];
                if point == NOT_A_POINT {
                    return Ok(None);
                }
                let this = (point >> 8) as u8;
                signs |= u64::from(this ^ sign) << i;
                sign = this;
                value += u64::from(point & 255) * scale;
                scale *= self.codewords[i].len() as u64;
            }
            if value >> self.k != 0 {
                return Ok(None);
            }
            let scrambled = value << FRAME | signs;
            for i in 0..FRAME + self.k {
                let bit = (scrambled >> i & 1) as u32;
                out.push((bit ^ (register >> 17 ^ register >> 22) & 1) as u8);
                register = (register << 1 | bit) & 0x7f_ffff;
            }
        }
        Ok(Some((PyBytes::new(py, &out), register, sign)))
    }
}

const INTERVALS: usize = 12;

/// `PcmUpstreamTransmitter` without a choice of where its samples land.
#[pyclass]
struct V92Upstream {
    /// The levels of each constellation set, lowest first: those of the points -n..n.
    levels: Vec<Vec<f64>>,
    interval_set: [usize; INTERVALS],
    moduli: [i64; INTERVALS],
    total: u128,
    bits: usize,
    gain: f64,
    /// z1, p1, z2 and p2.
    taps: [Vec<f64>; 4],
    label: [usize; 16],
    /// By state and the labels of both pairs; the top bit of a state is Y0.
    next: Vec<u8>,
    states: usize,
}

/// What came before, newest last: u, x and v.
type Past = (Vec<f64>, Vec<f64>, Vec<f64>);

/// The taps times what came before, newest first.
fn against(past: &[f64], taps: &[f64]) -> f64 {
    past.iter()
        .rev()
        .zip(taps)
        .fold(0., |sum, (value, tap)| sum + value * tap)
}

#[pymethods]
impl V92Upstream {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        levels: Vec<Vec<f64>>,
        interval_set: [usize; INTERVALS],
        moduli: [i64; INTERVALS],
        bits: usize,
        gain: f64,
        taps: [Vec<f64>; 4],
        labels: [usize; 16],
        next: &[u8],
    ) -> PyResult<Self> {
        let states = next.len() / 64;
        let fits = levels.iter().all(|l| !l.is_empty() && l.len() % 2 == 0)
            && interval_set.iter().all(|&set| set < levels.len())
            && moduli.iter().all(|m| (1..=1024).contains(m))
            && labels.iter().all(|label| *label < 8)
            && [16, 32, 64].contains(&states)
            && next.len() == 64 * states
            && next.iter().all(|&state| (state as usize) < states);
        let total = moduli.iter().fold(1u128, |total, m| total * *m as u128);
        if !fits || bits > 100 || 1u128 << bits > total {
            return Err(PyValueError::new_err("V.92 upstream profile"));
        }
        let next = next.to_vec();
        Ok(Self {
            levels,
            interval_set,
            moduli,
            total,
            bits,
            gain,
            taps,
            label: labels,
            next,
            states,
        })
    }

    /// Nothing in it ever changes, so a copy can be itself.
    fn __deepcopy__<'py>(this: Bound<'py, Self>, _memo: Bound<'py, PyAny>) -> Bound<'py, Self> {
        this
    }

    /// Whole data frames of scrambled bits: the samples, and the state after them.
    fn encode(
        &self,
        bits: &[u8],
        mut state: usize,
        mut sign: bool,
        past: Past,
    ) -> PyResult<(Vec<f64>, usize, bool, Past)> {
        if self.bits == 0
            || bits.len() % self.bits != 0
            || bits.iter().any(|bit| *bit > 1)
            || state >= self.states
        {
            return Err(PyValueError::new_err("whole V.92 upstream frames of bits"));
        }
        let (mut u, mut x, mut v) = past;
        let [z1, p1, z2, p2] = &self.taps;
        let keep = self.taps.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let mut out = Vec::with_capacity(bits.len() / self.bits * INTERVALS);
        for frame in bits.chunks_exact(self.bits) {
            let value = frame
                .iter()
                .rev()
                .fold(0u128, |value, bit| value << 1 | u128::from(*bit));
            let mut rest = if sign { self.total - 1 - value } else { value };
            sign ^= 2 * value > self.total - 1;
            let mut etas = [0i64; 4];
            for i in 0..INTERVALS {
                let levels = &self.levels[self.interval_set[i]];
                let (n, m, slot) = (levels.len() as i64 / 2, self.moduli[i], i % 4);
                let choice = (rest % m as u128) as i64;
                rest /= m as u128;
                let (base, stride) = if slot < 3 {
                    (choice, m)
                } else {
                    let y0 = (state >= self.states / 2) as i64;
                    (2 * choice + ((etas[0] + etas[1] + etas[2] + y0) & 1), 2 * m)
                };
                // What the past adds is the same for every point.
                let (from_u, from_x) = (against(&u, z1), against(&x, p1));
                let mut best: Option<(f64, f64, i64, f64)> = None;
                let mut eta = base - (base + n).div_euclid(stride) * stride;
                while eta < n {
                    let level = levels[(eta + n) as usize];
                    let sent = level + from_u + from_x;
                    let better = best.is_none_or(|(sent2, level2, ..)| {
                        (sent.abs(), level.abs()) < (sent2.abs(), level2.abs())
                    });
                    if better {
                        best = Some((sent, level, eta, level));
                    }
                    eta += stride;
                }
                let (sent, _, eta, level) = best
                    .ok_or_else(|| PyValueError::new_err("no constellation point in the class"))?;
                let filtered = z2.first().map_or(0., |tap| sent * tap)
                    + against(&x, z2.get(1..).unwrap_or(&[]))
                    + against(&v, p2);
                u.push(level);
                x.push(sent);
                v.push(filtered);
                out.push(self.gain * filtered);
                etas[slot] = eta;
                if slot == 3 {
                    let pair = |a: i64, b: i64| self.label[(4 * (a & 3) + (b & 3)) as usize];
                    let labels = 8 * pair(etas[0], etas[1]) + pair(etas[2], etas[3]);
                    state = self.next[64 * state + labels] as usize;
                }
            }
        }
        for past in [&mut u, &mut x, &mut v] {
            past.drain(..past.len().saturating_sub(keep));
        }
        Ok((out, state, sign, (u, x, v)))
    }
}

/// The sum rounded once, at the end (`math.fsum`), of numbers that are finite and far from overflow.
fn exact_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut parts: Vec<f64> = Vec::new();
    for mut x in values {
        let mut kept = 0;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0. {
                parts[kept] = low;
                kept += 1;
            }
            x = high;
        }
        parts.truncate(kept);
        parts.push(x);
    }
    let Some(mut high) = parts.pop() else {
        return 0.;
    };
    let mut low = 0.;
    while let Some(y) = parts.pop() {
        let x = high;
        high = x + y;
        low = y - (high - x);
        if low != 0. {
            break;
        }
    }
    // Half way between two numbers: what is left says to which side.
    if let Some(rest) = parts.last() {
        if (low < 0. && *rest < 0.) || (low > 0. && *rest > 0.) {
            let y = low * 2.;
            let x = high + y;
            if y == x - high {
                high = x;
            }
        }
    }
    high
}

fn sorted(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut values: Vec<f64> = values.collect();
    values.sort_unstable_by(f64::total_cmp);
    values
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let values = sorted(values);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        (values[half - 1] + values[half]) / 2.
    }
}

/// A new slope, the samples it spans and how many anchors it is from; the delay that counts as low; the intercept.
type ClockFit = (Option<(f64, f64, usize)>, f64, f64);

/// The regression in `v90_media_clock.RtpMediaClock.observe` over anchors (receive sample, media sample).
#[pyfunction]
fn clock_fit(
    anchors: Vec<(f64, f64)>,
    percent: f64,
    least_span: f64,
    slope: f64,
) -> PyResult<ClockFit> {
    if anchors.is_empty()
        || anchors.iter().any(|(rx, at)| !(rx + at).is_finite())
        || !(0. ..=100.).contains(&percent)
    {
        return Err(PyValueError::new_err("anchors of a media clock"));
    }
    let offsets = sorted(anchors.iter().map(|(rx, media)| media - rx));
    let at = percent / 100. * (offsets.len() - 1) as f64;
    let (low, part) = (at as usize, at - at.trunc());
    let limit = match offsets.get(low + 1) {
        None => offsets[low],
        Some(next) if part < 0.5 => offsets[low] + (next - offsets[low]) * part,
        Some(next) => next - (next - offsets[low]) * (1. - part),
    };
    let fit: Vec<(f64, f64)> = anchors
        .iter()
        .copied()
        .filter(|(rx, media)| media - rx <= limit)
        .collect();
    let (first, last) = anchors
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), (rx, _)| {
            (a.min(*rx), b.max(*rx))
        });
    let span = last - first;
    if span < least_span || fit.len() < 6 {
        let intercept = median(anchors.iter().map(|(rx, media)| media - slope * rx));
        return Ok((None, limit, intercept));
    }
    let count = fit.len() as f64;
    let x_mean = exact_sum(fit.iter().map(|(rx, _)| *rx)) / count;
    let y_mean = exact_sum(fit.iter().map(|(_, media)| *media)) / count;
    let below = exact_sum(fit.iter().map(|(rx, _)| (rx - x_mean) * (rx - x_mean)));
    if below <= 0. {
        return Err(PyValueError::new_err("RTP timing anchors do not advance"));
    }
    let slope = exact_sum(
        fit.iter()
            .map(|(rx, media)| (rx - x_mean) * (media - y_mean)),
    ) / below;
    let intercept = median(fit.iter().map(|(rx, media)| media - slope * rx));
    Ok((Some((slope, span, fit.len())), limit, intercept))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(clock_fit, module)?)?;
    module.add_class::<V90Frames>()?;
    module.add_class::<V92Upstream>()
}
