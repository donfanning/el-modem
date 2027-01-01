//! V.92 PCM upstream, the digital modem's receiver: `v92_pcm_upstream_rx._SoftTrellis32`, and whole data frames.
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyRuntimeError, exceptions::PyValueError, prelude::*, types::PyBytes};
use std::collections::VecDeque;

const STATES: usize = 32;
const INTERVALS: usize = 12;
type Points = (i64, i64, i64, i64);

/// One group of four intervals: for each state the one before (-1: none) and the points of the branch from it, and
/// the points nearest to what was received.
struct Group {
    previous: [i8; STATES],
    points: [Points; STATES],
    hard: Points,
}

/// The 32-state trellis over groups of four intervals, with the points nearest to each received value as candidates.
#[pyclass]
struct V92Trellis {
    /// The levels of each constellation set, lowest first: those of the points -n..n.
    levels: Vec<Vec<f64>>,
    /// Whether the nearest of each set are always next to the value: levels in order, clearly apart, not huge.
    orderly: Vec<bool>,
    interval_set: [usize; INTERVALS],
    /// By the last two bits of each point: the subset label of a pair.
    label: [[usize; 4]; 4],
    /// By state and the labels of both pairs.
    next: Vec<u8>,
    candidates: usize,
    lag: usize,
    metrics: [f64; STATES],
    history: VecDeque<Group>,
    seen: usize,
}

#[pymethods]
impl V92Trellis {
    #[new]
    fn new(
        levels: Vec<Vec<f64>>,
        interval_set: [usize; INTERVALS],
        labels: &Bound<'_, PyBytes>,
        next: &Bound<'_, PyBytes>,
        candidates: usize,
        lag: usize,
    ) -> PyResult<Self> {
        let (labels, next) = (labels.as_bytes(), next.as_bytes());
        if levels.iter().any(|l| l.is_empty() || l.len() % 2 == 1)
            || interval_set.iter().any(|&set| set >= levels.len())
            || labels.len() != 16
            || labels.iter().any(|&label| label > 7)
            || next.len() != STATES * 64
            || next.iter().any(|&state| state as usize >= STATES)
            || candidates == 0
            || lag == 0
        {
            return Err(PyValueError::new_err("constellations or trellis tables"));
        }
        let mut metrics = [f64::INFINITY; STATES];
        metrics[0] = 0.;
        Ok(Self {
            orderly: levels.iter().map(|levels| orderly(levels)).collect(),
            levels,
            interval_set,
            label: std::array::from_fn(|a| std::array::from_fn(|b| labels[4 * a + b] as usize)),
            next: next.to_vec(),
            candidates,
            lag,
            metrics,
            history: VecDeque::new(),
            seen: 0,
        })
    }

    /// What comes next may start from any state.
    fn any_state(&mut self) {
        self.metrics = [0.; STATES];
    }

    /// The next four values. Gives the oldest group (decided, nearest) once more than `lag` are held.
    fn push(&mut self, values: [f64; 4]) -> PyResult<Vec<(Points, Points)>> {
        let near = |slot: usize, parity: Option<i64>| {
            let set = self.interval_set[(self.seen + slot) % INTERVALS];
            let (levels, count) = (&self.levels[set], self.candidates);
            nearest(levels, self.orderly[set], values[slot], count, parity)
        };
        let (a, b, c) = (near(0, None), near(1, None), near(2, None));
        let last = [near(3, Some(0)), near(3, Some(1))];
        // In this order, which decides between branches of the same metric.
        let mut branches = Vec::with_capacity(32);
        for &(a, cost_a) in &a {
            for &(b, cost_b) in &b {
                let first = self.label[(a & 3) as usize][(b & 3) as usize];
                for &(c, cost_c) in &c {
                    for y0 in 0..2 {
                        for &(d, cost_d) in &last[(((a + b + c) & 1) ^ y0) as usize] {
                            let labels = 8 * first + self.label[(c & 3) as usize][(d & 3) as usize];
                            let cost = cost_a + cost_b + cost_c + cost_d;
                            branches.push((cost, labels, 16 * y0 as usize, (a, b, c, d)));
                        }
                    }
                }
            }
        }
        let after = |state: usize, labels: usize| self.next[64 * state + labels] as usize;
        let mut best = [f64::INFINITY; STATES];
        for &(cost, labels, from, _) in &branches {
            for state in from..from + 16 {
                let next = after(state, labels);
                best[next] = best[next].min(cost + self.metrics[state]);
            }
        }
        if best.iter().all(|metric| metric.is_infinite()) {
            return Err(PyValueError::new_err(
                "no valid 32-state PCM upstream trellis path",
            ));
        }
        let hard = match (last[0].first(), last[1].first()) {
            (Some(even), Some(odd)) if odd.1 < even.1 => odd,
            (Some(even), _) => even,
            (None, Some(odd)) => odd,
            (None, None) => unreachable!("a branch has a fourth point"),
        };
        let mut group = Group {
            previous: [-1; STATES],
            points: [(0, 0, 0, 0); STATES],
            hard: (a[0].0, b[0].0, c[0].0, hard.0),
        };
        for (cost, labels, from, points) in branches {
            for state in from..from + 16 {
                let (metric, next) = (cost + self.metrics[state], after(state, labels));
                // numpy.isclose with 1e-12 for both tolerances
                if group.previous[next] < 0
                    && (metric - best[next]).abs() <= 1e-12 + 1e-12 * best[next].abs()
                {
                    group.previous[next] = state as i8;
                    group.points[next] = points;
                }
            }
        }
        self.metrics = best;
        self.history.push_back(group);
        self.seen += 4;
        if self.history.len() <= self.lag {
            return Ok(vec![]);
        }
        let state = self.back_to(0)?;
        let oldest = self.history.pop_front().expect("more than lag groups");
        Ok(vec![(oldest.points[state], oldest.hard)])
    }

    /// `PcmUpstreamStreamReceiver._process_frame` for whole data frames of received values, up to and with the first
    /// that decodes to more than its bits can say. `past`: the differential sign, the descrambler's register (newest
    /// bit lowest), the encoder's state and the choices of an unfinished frame. Gives the bits of the good frames, the
    /// sign and register after each of them, what `past` is now, how many decided points were not the nearest, how many
    /// broke the trellis parity, how many frames of values are used, and the choices of the bad frame. None, with
    /// nothing changed, if a value is no number.
    #[allow(clippy::type_complexity)]
    fn receive<'py>(
        &mut self,
        py: Python<'py>,
        values: Vec<f64>,
        moduli: [i64; INTERVALS],
        bits: usize,
        past: Past,
    ) -> PyResult<Option<Received<'py>>> {
        let modulus = Modulus::new(moduli, bits)?;
        let (mut sign, mut register, mut encoder, mut choices) = past;
        if values.len() % INTERVALS != 0 || encoder >= STATES || choices.len() >= INTERVALS {
            return Err(PyValueError::new_err("whole V.92 upstream frames"));
        }
        if values
            .iter()
            .any(|value| value.is_nan() || value.abs() > 1e9)
        {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(values.len() / INTERVALS * bits);
        let (mut after, mut corrected, mut broken, mut used, mut bad) = (vec![], 0, 0, 0, None);
        for frame in values.chunks_exact(INTERVALS) {
            for group in frame.chunks_exact(4) {
                for (points, hard) in self.push([group[0], group[1], group[2], group[3]])? {
                    let (a, b, c, d) = points;
                    corrected += (a != hard.0) as usize
                        + (b != hard.1) as usize
                        + (c != hard.2) as usize
                        + (d != hard.3) as usize;
                    let parity = d & 1;
                    broken += (parity != (a + b + c + (encoder >> 4) as i64) & 1) as usize;
                    for point in [a, b, c, (d - parity) / 2] {
                        choices.push(point.rem_euclid(moduli[choices.len()]));
                    }
                    let label = |a: i64, b: i64| self.label[(a & 3) as usize][(b & 3) as usize];
                    encoder = self.next[64 * encoder + 8 * label(a, b) + label(c, d)] as usize;
                    if choices.len() == INTERVALS {
                        let choices = std::mem::take(&mut choices);
                        if let Some(value) = modulus.value(&choices, &mut sign) {
                            modulus.descramble(value, &mut register, |bit| out.push(bit));
                            after.push((sign, register));
                        } else {
                            bad = Some(choices);
                        }
                    }
                }
            }
            used += 1;
            if bad.is_some() {
                break;
            }
        }
        let past = (sign, register, encoder, choices);
        let bits = PyBytes::new(py, &out);
        Ok(Some((bits, after, past, corrected, broken, used, bad)))
    }

    /// Every group still held, oldest first; the state they end in is known then.
    fn flush(&mut self) -> PyResult<Vec<(Points, Points)>> {
        if self.history.is_empty() {
            return Ok(vec![]);
        }
        let end = self.best_state();
        let mut state = end;
        let mut path = Vec::with_capacity(self.history.len());
        for group in self.history.iter().rev() {
            path.push((group.points[state], group.hard));
            state = before(group, state)?;
        }
        path.reverse();
        self.history.clear();
        self.metrics = [f64::INFINITY; STATES];
        self.metrics[end] = 0.;
        Ok(path)
    }
}

/// The differential sign, the descrambler's register, the encoder's state and the choices so far.
type Past = (bool, u32, usize, Vec<i64>);
type Received<'py> = (
    Bound<'py, PyBytes>,
    Vec<(bool, u32)>,
    Past,
    usize,
    usize,
    usize,
    Option<Vec<i64>>,
);

/// Clause 6.4.1 backwards: a frame's twelve choices to its bits.
struct Modulus {
    moduli: [i64; INTERVALS],
    total: u128,
    bits: usize,
}

impl Modulus {
    fn new(moduli: [i64; INTERVALS], bits: usize) -> PyResult<Self> {
        if moduli.iter().any(|m| !(1..=1024).contains(m)) || !(1..=100).contains(&bits) {
            return Err(PyValueError::new_err("V.92 upstream frame"));
        }
        let total = moduli.iter().fold(1, |total, m| total * *m as u128);
        Ok(Self {
            moduli,
            total,
            bits,
        })
    }

    /// `modulus_decode`: None, and the sign as it was, where the value is more than the bits can say.
    fn value(&self, choices: &[i64], sign: &mut bool) -> Option<u128> {
        let value = (choices.iter().zip(&self.moduli).rev())
            .fold(0u128, |value, (k, m)| value * *m as u128 + *k as u128);
        let value = if *sign { self.total - 1 - value } else { value };
        if value >> self.bits != 0 {
            return None;
        }
        *sign ^= 2 * value > self.total - 1;
        Some(value)
    }

    fn descramble(&self, value: u128, register: &mut u32, mut out: impl FnMut(u8)) {
        for i in 0..self.bits {
            let bit = (value >> i & 1) as u32;
            out((bit ^ (*register >> 4 ^ *register >> 22) & 1) as u8);
            *register = (*register << 1 | bit) & 0x7f_ffff;
        }
    }
}

/// `FrameSlip._count` for `_HardFrames`: how many of the frames that begin with the first value cannot have been sent;
/// with `hdlc` also how many runs of seven ones they hold, once the descrambler has filled. None if a value is no number.
#[pyfunction]
fn v92_faults(
    values: Vec<f64>,
    levels: Vec<PyReadonlyArray1<'_, f64>>,
    interval_set: [usize; INTERVALS],
    moduli: [i64; INTERVALS],
    bits: usize,
    hdlc: bool,
) -> PyResult<Option<usize>> {
    let modulus = Modulus::new(moduli, bits)?;
    let levels = levels
        .iter()
        .map(|levels| levels.as_slice())
        .collect::<Result<Vec<_>, _>>()?;
    if levels.iter().any(|l| l.is_empty()) || interval_set.iter().any(|&set| set >= levels.len()) {
        return Err(PyValueError::new_err("levels to decide between"));
    }
    if values.iter().any(|value| value.is_nan()) {
        return Ok(None);
    }
    let (mut sign, mut register, mut faults, mut ones, mut settled) = (false, 0, 0, 0, 0);
    for frame in values.chunks_exact(INTERVALS) {
        let mut choices = [0; INTERVALS];
        for (i, &value) in frame.iter().enumerate() {
            let levels = levels[interval_set[i]];
            let upper = levels.partition_point(|&level| level < value);
            let at = match upper {
                0 => 0,
                _ if upper == levels.len() => upper - 1,
                _ => upper - (value - levels[upper - 1] <= levels[upper] - value) as usize,
            };
            let point = at as i64 - levels.len() as i64 / 2;
            let choice = if i % 4 == 3 {
                (point - (point & 1)) / 2
            } else {
                point
            };
            choices[i] = choice.rem_euclid(moduli[i]);
        }
        let Some(value) = modulus.value(&choices, &mut sign) else {
            (faults, ones, settled) = (faults + 1, 0, 0);
            continue;
        };
        settled += bits;
        let look = hdlc && settled > 24 + bits;
        modulus.descramble(value, &mut register, |bit| {
            if look {
                ones = if bit == 1 { ones + 1 } else { 0 };
                faults += (ones == 7) as usize;
            }
        });
    }
    Ok(Some(faults))
}

impl V92Trellis {
    fn best_state(&self) -> usize {
        let mut best = 0;
        for (state, metric) in self.metrics.iter().enumerate() {
            if *metric < self.metrics[best] {
                best = state;
            }
        }
        best
    }

    /// The survivor's state after the group `index`.
    fn back_to(&self, index: usize) -> PyResult<usize> {
        let mut state = self.best_state();
        for group in self.history.iter().skip(index + 1).rev() {
            state = before(group, state)?;
        }
        before(&self.history[index], state)?;
        Ok(state)
    }
}

fn before(group: &Group, state: usize) -> PyResult<usize> {
    usize::try_from(group.previous[state])
        .map_err(|_| PyRuntimeError::new_err("broken soft-trellis survivor chain"))
}

/// Whether each level is clearly above the one before, and none is so large that squares lose the difference.
fn orderly(levels: &[f64]) -> bool {
    levels.iter().all(|level| level.abs() <= 1e6) && levels.windows(2).all(|w| w[1] - w[0] >= 1e-3)
}

/// The `count` points (of one parity) nearest to `value` and their squared distances, nearest first, then lowest.
fn nearest(
    levels: &[f64],
    orderly: bool,
    value: f64,
    count: usize,
    parity: Option<i64>,
) -> Vec<(i64, f64)> {
    let lowest = -(levels.len() as i64 / 2);
    // On either side the next 2 `count` hold `count` of each parity; whatever is beyond them is further away.
    let (from, to) = if orderly && value.abs() <= 1e6 {
        let at = levels.partition_point(|&level| level < value);
        let reach = count.saturating_mul(2);
        let to = at.saturating_add(reach).min(levels.len());
        (at.saturating_sub(reach), to)
    } else {
        (0, levels.len())
    };
    let mut found: Vec<(i64, f64)> = Vec::with_capacity(count.min(to - from) + 1);
    for (level, point) in levels[from..to].iter().zip(lowest + from as i64..) {
        if parity.is_some_and(|parity| point & 1 != parity) {
            continue;
        }
        let cost = (value - level) * (value - level);
        if !cost.is_finite() || found.len() == count && cost >= found[count - 1].1 {
            continue;
        }
        let at = found.partition_point(|&(_, other)| other <= cost);
        found.insert(at, (point, cost));
        found.truncate(count);
    }
    found
}

/// For values received one after another, the first in interval `at`: the nearest level of its interval's set, and how
/// far apart the two levels around it are.
#[pyfunction]
fn v92_decide<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    levels: Vec<PyReadonlyArray1<'py, f64>>,
    at: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let levels = levels
        .iter()
        .map(|levels| levels.as_slice())
        .collect::<Result<Vec<_>, _>>()?;
    if levels.is_empty() || levels.iter().any(|levels| levels.len() < 2) {
        return Err(PyValueError::new_err("levels to decide between"));
    }
    let (decided, spacing): (Vec<f64>, Vec<f64>) = (values.as_slice()?.iter().zip(at..))
        .map(|(&value, at)| {
            let levels = levels[at % levels.len()];
            let upper = levels[1..levels.len() - 1].partition_point(|&level| level < value) + 1;
            let (low, high) = (levels[upper - 1], levels[upper]);
            let nearest = if high - value < value - low {
                high
            } else {
                low
            };
            (nearest, high - low)
        })
        .unzip();
    Ok((
        PyArray1::from_vec(py, decided),
        PyArray1::from_vec(py, spacing),
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(v92_decide, module)?)?;
    module.add_function(wrap_pyfunction!(v92_faults, module)?)?;
    module.add_class::<V92Trellis>()
}
