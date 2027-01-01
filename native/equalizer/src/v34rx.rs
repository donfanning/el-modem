//! V.34 data mode, the receiver: symbols from the interpolated signal (equalizer, carrier and clock loops, slicer) and
//! the 16-state trellis detector, as runs over many symbols.
//!
//! Python (v34_rx.py `SymbolEq`, v34_viterbi.py `TrellisDetector`) owns the state and does everything rare: a run ends
//! before the first symbol that is not an ordinary one. The trellis detector gives the same as the Numba kernel to the
//! last bit. In the equalizer NumPy adds up in its own order, so there both paths agree to about ten digits.
use crate::v34::{label, modulo_bit, trellis_step, turned, Precoder, TABLE13};
use crate::v34watch::{around, slide, weighed};
use numpy::{
    Complex64 as C, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray1,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::f64::consts::PI;

const NEVER: f64 = 1e18; // the cost of what the constellation cannot send
const STATES: usize = 16;
const ENTRY: usize = 5 * STATES; // bytes kept for an interval: for each state, the one before it and both points

fn power(z: C) -> f64 {
    z.re * z.re + z.im * z.im
}

/// The pairs of subset labels that give each Y2 Y1 (Table 13), by the change of Y0 (whether the two points are turned by
/// an odd number of quarters from each other: a point's label is odd where it is turned so itself). Labels 4 apart give
/// the same, so these are the lower ones.
const PAIRS: [[[(usize, usize); 2]; 4]; 2] = [
    [
        [(0, 0), (2, 2)],
        [(0, 2), (2, 0)],
        [(1, 1), (3, 3)],
        [(1, 3), (3, 1)],
    ],
    [
        [(0, 1), (2, 3)],
        [(0, 3), (2, 1)],
        [(1, 2), (3, 0)],
        [(1, 0), (3, 2)],
    ],
];

/// The two kinds of points (`V34Points::place`) with each subset label; it is odd where they are turned by an odd number
/// of quarters.
const KINDS: [[usize; 2]; 8] = [
    [0, 10],
    [3, 9],
    [5, 15],
    [6, 12],
    [2, 8],
    [1, 11],
    [7, 13],
    [4, 14],
];
const MARGIN: i64 = 4;

/// A constellation of whole odd coordinates: its points, and where each is.
#[pyclass(frozen)]
struct V34Points {
    points: Vec<C>,
    /// Which point is at (re, im), both counted in steps of two from `least`; -1 for none.
    grid: Vec<i32>,
    least: (f64, f64),
    size: (i64, i64),
    labels: Vec<[u8; 64]>,
    /// By offset (re, im modulo 8), subset label and rotation parity: is there such a point at all?
    present: Vec<[[bool; 2]; 8]>,
    /// For each new state, the 16 ways into it: old state and Y4 Y3 Y2 Y1 (Table 13).
    into: Vec<[(u8, u8); 16]>,
    /// Table 13 the other way around: for each Y4 Y3 Y2 Y1 the pairs of labels that give it, 8 * the first + the second.
    pairs: [[u8; 4]; 16],
    /// For each new state, the four old ones that lead to it, in order, and the Y2 Y1 that do (Y4 and Y3 make no
    /// difference to it).
    from: [[(u8, u8); 4]; STATES],
    /// Which points have the same coordinates modulo 8 (`place`), and with them the same subset label. None for a
    /// constellation without a point of each of these kinds.
    kinds: Option<[Vec<usize>; 16]>,
    /// `grid` with MARGIN more on every side.
    wide: Vec<i32>,
}

/// A symbol without a precoder: for each subset label its nearest point and how far that is, and the nearest of all.
struct Near {
    far: [u64; 8], // a float's bits
    index: [i64; 8],
    nearest: usize,
}

struct Heard {
    y: C,
    c: C,
    best: [[f64; 2]; 8],
    index: [[i32; 2]; 8],
}

/// The nearer of two points (how far, which), or the first of the two where they are as near. How far: a float's bits,
/// which are in the order of the floats from 0 on, so that this takes no jump that nobody can foresee.
fn nearer(a: (u64, i64), b: (u64, i64)) -> (u64, i64) {
    let better = (b.0 < a.0) | (b.0 == a.0) & (b.1 < a.1);
    (
        if better { b.0 } else { a.0 },
        if better { b.1 } else { a.1 },
    )
}
const NOTHING: (u64, i64) = (u64::MAX, i64::MAX);

/// The four columns (or rows) of points around a coordinate: the first one's coordinate, its number in
/// `V34Points::wide`, and how far each is, squared.
struct Around {
    least: f64,
    first: i64,
    far: [f64; 4],
}

impl Around {
    /// `least`, `size`: of the constellation. None where two are as near, or far outside.
    fn new(v: f64, least: f64, size: i64) -> Option<Self> {
        let steps = (v - least) / 2. + MARGIN as f64;
        if !(steps >= 1. && steps < (size + MARGIN) as f64) {
            return None;
        }
        let below = steps as i32;
        let left = steps - f64::from(below);
        if left < 1e-8 || left > 1. - 1e-8 || (left - 0.5).abs() < 1e-8 {
            return None;
        }
        let first = i64::from(below) - 1;
        let start = least + 2. * f64::from(below - 1 - MARGIN as i32);
        let far = [start - v, start + 2. - v, start + 4. - v, start + 6. - v].map(|v| v * v);
        Some(Self {
            least: start,
            first,
            far,
        })
    }

    /// Which of the four has this coordinate modulo 8 (`V34Points::place`).
    fn at(&self, place: usize) -> usize {
        place.wrapping_sub((self.least as i32 - 1) as usize >> 1) & 3
    }
}

impl V34Points {
    fn at(&self, re: i64, im: i64) -> Option<usize> {
        if re < 0 || im < 0 || re >= self.size.0 || im >= self.size.1 {
            return None;
        }
        usize::try_from(self.grid[(re * self.size.1 + im) as usize]).ok()
    }

    /// Where a point is in the pattern that repeats every 8.
    fn place(p: &C) -> usize {
        let place = |v: f64| ((v as i64 - 1) >> 1 & 3) as usize;
        4 * place(p.re) + place(p.im)
    }

    /// What `hear` finds, sooner. Points of a kind are 8 apart, so well inside the constellation one of the sixteen
    /// around `y` is the nearest of its kind; at its edge, where that one is missing, the search goes on.
    /// None where two are as near, or far outside.
    fn near(&self, y: C) -> Option<Near> {
        self.kinds.as_ref()?;
        let (row, column) = (
            Around::new(y.re, self.least.0, self.size.0)?,
            Around::new(y.im, self.least.1, self.size.1)?,
        );
        let width = self.size.1 + 2 * MARGIN;
        let from = row.first * width + column.first;
        let there = |kind: usize| {
            let (i, j) = (row.at(kind >> 2), column.at(kind));
            let point = self.wide.get((from + i as i64 * width + j as i64) as usize);
            (
                (row.far[i] + column.far[j]).to_bits(),
                point.map_or(-1, |point| i64::from(*point)),
            )
        };
        let (mut far, mut index) = ([0; 8], [0; 8]);
        let mut first = NOTHING;
        for l in 0..8 {
            let (one, two) = (there(KINDS[l][0]), there(KINDS[l][1]));
            let mut best = nearer(one, two);
            if one.1 | two.1 < 0 {
                best = NOTHING;
                for point in [one, two] {
                    if point.1 >= 0 {
                        best = nearer(best, point);
                    }
                }
                for (kind, missing) in KINDS[l].iter().zip([one, two]) {
                    if missing.1 < 0 && missing.0 < best.0 {
                        let place = C::new(
                            row.least + 2. * row.at(kind >> 2) as f64,
                            column.least + 2. * column.at(*kind) as f64,
                        );
                        best = self.farther(y, place, *kind, best);
                    }
                }
            }
            (far[l], index[l]) = best;
            first = nearer(first, best);
        }
        Some(Near {
            far,
            index,
            nearest: first.1 as usize,
        })
    }

    /// `best`, or a nearer point of this kind; there is none at `place`, where the nearest to `y` would be.
    fn farther(&self, y: C, place: C, kind: usize, mut best: (u64, i64)) -> (u64, i64) {
        for i in 0..9 {
            let point = place + C::new(8. * (i / 3 - 1) as f64, 8. * (i % 3 - 1) as f64);
            let far = power(point - y).to_bits();
            if far <= best.0 {
                let number = |v: f64, least: f64| (v - least) as i64 >> 1;
                let there = self.at(
                    number(point.re, self.least.0),
                    number(point.im, self.least.1),
                );
                if let Some(there) = there {
                    best = nearer(best, (far, there as i64));
                }
            }
        }
        // Two steps away it is 12 at least.
        if best.0 >= 144f64.to_bits() {
            for i in self.kinds.iter().flat_map(|kinds| &kinds[kind]) {
                best = nearer(best, (power(self.points[*i] - y).to_bits(), *i as i64));
            }
        }
        best
    }

    /// `DataRx.nearest_point`.
    #[inline(always)]
    fn nearest(&self, y: C) -> C {
        if y.re.is_finite() && y.im.is_finite() {
            let point = C::new(2. * (y.re / 2.).floor() + 1., 2. * (y.im / 2.).floor() + 1.);
            let place = |v: f64, least: f64| ((v - least) / 2.) as i64;
            if (y.re - point.re).abs() < 1. - 1e-10
                && (y.im - point.im).abs() < 1. - 1e-10
                && point.re >= self.least.0
                && point.im >= self.least.1
                && self
                    .at(place(point.re, self.least.0), place(point.im, self.least.1))
                    .is_some()
            {
                return point;
            }
        }
        self.nearest_of_all(y)
    }

    #[cold]
    fn nearest_of_all(&self, y: C) -> C {
        let mut best = (f64::INFINITY, self.points[0]);
        for point in &self.points {
            let far = power(point - y);
            if far < best.0 {
                best = (far, *point);
            }
        }
        best.1
    }

    /// One symbol of `v34_trellis_native._pair`: the best point of every class, and the precoder's next past.
    fn hear(&self, wave: C, precoder: &mut Precoder) -> Heard {
        let (p, c) = precoder.next();
        let delta = c - p;
        let y = wave + p - c;
        let offset = ((c.re as i64).rem_euclid(8) * 8 + (c.im as i64).rem_euclid(8)) as usize;
        let mut out = Heard {
            y,
            c,
            best: [[NEVER; 2]; 8],
            index: [[-1; 2]; 8],
        };
        let mut nearest = (f64::INFINITY, 0);
        let same = delta.re == 0. && delta.im == 0. && y == wave;
        let within = |v: f64, least: f64, size: i64| {
            least - 8. <= v && v <= least + 2. * (size - 1) as f64 + 8.
        };
        let mut found = false;
        if same
            && self.points.len() >= 256
            && within(y.re, self.least.0, self.size.0)
            && within(y.im, self.least.1, self.size.1)
        {
            // Every class has a point within 8 of anywhere inside: only those need a look.
            let re0 = ((y.re - self.least.0) / 2.).floor() as i64;
            let im0 = ((y.im - self.least.1) / 2.).floor() as i64;
            for re in (re0 - 4).max(0)..(re0 + 6).min(self.size.0) {
                for im in (im0 - 4).max(0)..(im0 + 6).min(self.size.1) {
                    let Some(i) = self.at(re, im) else { continue };
                    let far = power(self.points[i] - y);
                    if far >= 64. {
                        continue;
                    }
                    if far < nearest.0 || far == nearest.0 && i < nearest.1 {
                        nearest = (far, i);
                    }
                    let (l, pa) = (usize::from(self.labels[i][offset]), i & 1);
                    if far < out.best[l][pa]
                        || far == out.best[l][pa] && (i as i32) < out.index[l][pa]
                    {
                        out.best[l][pa] = far;
                        out.index[l][pa] = i as i32;
                    }
                }
            }
            found = (0..8)
                .all(|l| (0..2).all(|pa| !self.present[offset][l][pa] || out.best[l][pa] < 64.));
            if !found {
                out.best = [[NEVER; 2]; 8];
                out.index = [[-1; 2]; 8];
                nearest = (f64::INFINITY, 0);
            }
        }
        if !found {
            for (i, point) in self.points.iter().enumerate() {
                let far = power(point - y);
                if far < nearest.0 {
                    nearest = (far, i);
                }
                let cost = if same {
                    far
                } else {
                    power(point + delta - wave)
                };
                let (l, pa) = (usize::from(self.labels[i][offset]), i & 1);
                if cost < out.best[l][pa] {
                    out.best[l][pa] = cost;
                    out.index[l][pa] = i as i32;
                }
            }
        }
        precoder.push(self.points[nearest.1] + delta);
        out
    }
}

type Slicer = ([C; 3], [C; 3], f64); // the precoder's coefficients, its last symbols and its coarse step

#[pymethods]
impl V34Points {
    /// `quarter`: the L/4 points of the quarter superconstellation in use.
    #[new]
    fn new(quarter: Vec<C>) -> PyResult<Self> {
        let odd = |v: f64| v.abs() < 1000. && (v as i64) as f64 == v && v as i64 & 1 == 1;
        if quarter.is_empty()
            || quarter.len() > 4096
            || !quarter.iter().all(|p| odd(p.re) && odd(p.im))
        {
            return Err(PyValueError::new_err("constellation points"));
        }
        let points: Vec<C> = quarter
            .iter()
            .flat_map(|p| (0..4).map(|turns| turned(*p, turns)))
            .collect();
        let edge = |value: fn(&C) -> f64, sign: f64| {
            sign * points
                .iter()
                .map(|p| sign * value(p))
                .fold(f64::INFINITY, f64::min)
        };
        let least = (edge(|p| p.re, 1.), edge(|p| p.im, 1.));
        let steps = |most: f64, least: f64| ((most - least) / 2.) as i64 + 1;
        let size = (
            steps(edge(|p| p.re, -1.), least.0),
            steps(edge(|p| p.im, -1.), least.1),
        );
        let mut grid = vec![-1; (size.0 * size.1) as usize];
        let mut labels = Vec::with_capacity(points.len());
        let mut present = vec![[[false; 2]; 8]; 64];
        for (i, p) in points.iter().enumerate() {
            let place = ((p.re - least.0) / 2.) as i64 * size.1 + ((p.im - least.1) / 2.) as i64;
            grid[place as usize] = i as i32;
            let mut row = [0; 64];
            for (offset, entry) in row.iter_mut().enumerate() {
                let shift = C::new((offset / 8) as f64, (offset % 8) as f64);
                let l = shifted_label(*p, shift);
                *entry = l as u8;
                present[offset][l][i & 1] = true;
            }
            labels.push(row);
        }
        let mut into = vec![vec![]; STATES];
        for state in 0..STATES as u8 {
            for y in 0..16 {
                let mut d = [state >> 3 & 1, state >> 2 & 1, state >> 1 & 1, state & 1];
                trellis_step(&mut d, y);
                let next = d[0] << 3 | d[1] << 2 | d[2] << 1 | d[3];
                into[usize::from(next)].push((state, y));
            }
        }
        let into: Vec<[(u8, u8); 16]> = into
            .into_iter()
            .map(|ways| ways.try_into().expect("16 ways into every state"))
            .collect();
        let from = std::array::from_fn(|target| {
            let ways: &[(u8, u8); 16] = &into[target];
            std::array::from_fn(|i| (ways[4 * i].0, ways[4 * i].1 & 3))
        });
        let mut pairs = [[0; 4]; 16];
        for (y, pairs) in pairs.iter_mut().enumerate() {
            let given = (0..64).filter(|pair| usize::from(TABLE13[pair / 8][pair % 8]) == y);
            for (to, pair) in pairs.iter_mut().zip(given) {
                *to = pair as u8;
            }
        }
        let mut kinds: [Vec<usize>; 16] = Default::default();
        for (i, point) in points.iter().enumerate() {
            kinds[Self::place(point)].push(i);
        }
        let whole = KINDS.iter().enumerate().all(|(l, of)| {
            of.iter().all(|kind| {
                let alike = |i: &usize| usize::from(labels[*i][0]) == l && i & 1 == l & 1;
                !kinds[*kind].is_empty() && kinds[*kind].iter().all(alike)
            })
        });
        let row = (size.1 + 2 * MARGIN) as usize;
        let mut wide = vec![-1; (size.0 + 2 * MARGIN) as usize * row];
        for (from, to) in grid
            .chunks_exact(size.1 as usize)
            .zip(wide.chunks_exact_mut(row).skip(MARGIN as usize))
        {
            to[MARGIN as usize..][..from.len()].copy_from_slice(from);
        }
        Ok(Self {
            points,
            grid,
            least,
            size,
            labels,
            present,
            into,
            pairs,
            from,
            kinds: whole.then_some(kinds),
            wide,
        })
    }

    /// `TrellisDetector.feed` for pairs of symbols (`waves`), one entry of `inversions` for each: (points decided, the
    /// trellis state before each decided pair, metric, its offset, the precoder's past, what is kept, the symbols as
    /// the decoder saw them, if `hear`). `kept`: the intervals not decided yet, ENTRY bytes each; more than `depth` of them are
    /// not kept. `erased`: nothing was heard in these.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn detect<'py>(
        &self,
        py: Python<'py>,
        waves: Vec<C>,
        inversions: &[u8],
        erased: bool,
        metric: PyReadonlyArray1<'py, f64>,
        mut offset: f64,
        slicer: Slicer,
        kept: &[u8],
        depth: usize,
        hear: bool,
    ) -> PyResult<(
        Vec<C>,
        Vec<u8>,
        Bound<'py, PyArray1<f64>>,
        f64,
        [C; 3],
        Bound<'py, PyBytes>,
        Vec<C>,
    )> {
        if waves.len() != 2 * inversions.len() || kept.len() % ENTRY != 0 {
            return Err(PyValueError::new_err("symbol pairs and what is kept"));
        }
        if !waves.iter().all(|y| y.re.is_finite() && y.im.is_finite()) {
            return Err(PyValueError::new_err("finite received symbols required"));
        }
        let mut precoder = Precoder::new(slicer)?;
        let mut metric = sums_of(&metric)?;
        check_kept(kept)?;
        let plain = precoder.idle() && !erased;
        let (given, mut before) = (kept, 0); // `before`: how much of it is no longer kept
        let mut kept = Vec::with_capacity(given.len() + ENTRY * inversions.len());
        kept.extend_from_slice(given);
        let (mut points, mut states, mut heard) = (vec![], vec![], vec![]);
        for (pair, inversion) in waves.chunks_exact(2).zip(inversions) {
            let near = if plain {
                self.near(pair[0]).zip(self.near(pair[1]))
            } else {
                None
            };
            let inverted = i64::from(inversion & 1);
            let (new, entries) = if let Some((first, second)) = near {
                if hear {
                    let zero = C::new(0., 0.);
                    heard.extend([pair[0] + zero, pair[1] + zero]);
                }
                precoder.push(self.points[first.nearest]);
                precoder.push(self.points[second.nearest]);
                self.advance(&metric, &first, &second, inverted as usize)
            } else {
                let first = self.hear(pair[0], &mut precoder);
                let second = self.hear(pair[1], &mut precoder);
                if hear {
                    heard.extend([first.y, second.y]);
                }
                let flip = (inverted ^ modulo_bit(first.c, second.c)) as usize;
                self.advance_any(&metric, &first, &second, flip, erased)?
            };
            kept.extend_from_slice(&entries);
            let least = new.iter().copied().fold(f64::INFINITY, f64::min);
            metric = new.map(|sum| sum - least);
            offset += least;
            if (kept.len() - before) / ENTRY > depth {
                let (state, a, b) =
                    self.decided(Self::path(&metric, &kept[before..]).last().unwrap())?;
                states.push(state);
                points.extend([a, b]);
                before += ENTRY;
            }
        }
        Ok((
            points,
            states,
            PyArray1::from_slice(py, &metric),
            offset,
            precoder.past(),
            PyBytes::new(py, &kept[before..]),
            heard,
        ))
    }

    /// `TrellisDetector.flush`: decide all that is kept. The points, and the trellis state before each pair.
    fn finish(
        &self,
        metric: PyReadonlyArray1<'_, f64>,
        kept: &[u8],
    ) -> PyResult<(Vec<C>, Vec<u8>)> {
        check_kept(kept)?;
        let path: PyResult<Vec<_>> = Self::path(&sums_of(&metric)?, kept)
            .map(|entry| self.decided(entry))
            .collect();
        let mut path = path?;
        path.reverse();
        Ok((
            path.iter().flat_map(|(_, a, b)| [*a, *b]).collect(),
            path.iter().map(|(state, ..)| *state).collect(),
        ))
    }
}

/// `v34_trellis_native.layouts`: the subset label of a point moved by whole steps, whatever their parity.
fn shifted_label(p: C, shift: C) -> usize {
    let a = (p.re as i64 + shift.re as i64 - 1).div_euclid(2);
    let b = (p.im as i64 + shift.im as i64 - 1).div_euclid(2);
    let f = |t: i64| (t + 1).div_euclid(2);
    (((f(a) ^ f(b)) & 1) << 2 | (a & 1) << 1 | ((a + b) & 1)) as usize
}

fn sums_of(metric: &PyReadonlyArray1<'_, f64>) -> PyResult<[f64; STATES]> {
    let sums = metric.as_slice()?.try_into();
    sums.map_err(|_| PyValueError::new_err("one path metric for each state"))
}

fn check_kept(kept: &[u8]) -> PyResult<()> {
    let states = kept
        .chunks_exact(5)
        .all(|entry| usize::from(entry[0]) < STATES);
    if kept.len() % ENTRY != 0 || !states {
        return Err(PyValueError::new_err("kept intervals"));
    }
    Ok(())
}

impl V34Points {
    /// An interval of a constellation with every label in it: the new path metrics, and what to keep of it. As
    /// `advance_any`, which adds up all 256 ways and all pairs of points for each: here every sum that decides
    /// something is one of a few least ones.
    fn advance(
        &self,
        metric: &[f64; STATES],
        first: &Near,
        second: &Near,
        flip: usize,
    ) -> ([f64; STATES], [u8; ENTRY]) {
        // The nearer point of two labels 4 apart; the lower label where they are as near.
        let lower = |near: &Near| -> [(f64, i64); 4] {
            std::array::from_fn(|l| {
                let (far, label) = nearer((near.far[l], l as i64), (near.far[l + 4], l as i64 + 4));
                (f64::from_bits(far), label)
            })
        };
        let (one, two) = (lower(first), lower(second));
        // By Y0 before the interval and Y2 Y1: the least cost of a pair of points, and that pair.
        let mut best = [[0.; 4]; 2];
        let mut points = [[0; 4]; 2]; // both, 16 bits each
        for y0 in 0..2 {
            for (y, pairs) in PAIRS[y0 ^ flip].iter().enumerate() {
                let [pair, other] = pairs.map(|(a, b)| {
                    let ((a, la), (b, lb)) = (one[a], two[b]);
                    ((a + b).to_bits(), 8 * la + lb)
                });
                let (cost, pair) = nearer(pair, other);
                let a = first.index[(pair >> 3 & 7) as usize] as u16;
                let b = second.index[(pair & 7) as usize] as u16;
                best[y0][y] = f64::from_bits(cost);
                points[y0][y] = u32::from(b) << 16 | u32::from(a);
            }
        }
        let mut new = [0.; STATES];
        let mut entries = [0; ENTRY];
        for ((ways, new), entry) in self
            .from
            .iter()
            .zip(&mut new)
            .zip(entries.chunks_exact_mut(5))
        {
            // The first of those that are as good.
            let (mut least, mut which) = (u64::MAX, 0);
            for (i, (state, y)) in ways.iter().enumerate() {
                let sum = metric[usize::from(state & 15)]
                    + best[usize::from(state & 1)][usize::from(y & 3)];
                let better = sum.to_bits() < least;
                least = if better { sum.to_bits() } else { least };
                which = if better { i } else { which };
            }
            let (state, y) = ways[which & 3];
            *new = f64::from_bits(least);
            entry[0] = state;
            let points = points[usize::from(state & 1)][usize::from(y & 3)];
            entry[1..].copy_from_slice(&points.to_le_bytes());
        }
        (new, entries)
    }

    /// As `advance`, for any constellation, and for an interval in which nothing was heard (`erased`).
    fn advance_any(
        &self,
        metric: &[f64; STATES],
        first: &Heard,
        second: &Heard,
        flip: usize,
        erased: bool,
    ) -> PyResult<([f64; STATES], [u8; ENTRY])> {
        let mut cost = [[[0.; 8]; 8]; 2];
        let mut parity = [[[0; 8]; 8]; 2];
        for u in 0..2 {
            for s0 in 0..8 {
                for s1 in 0..8 {
                    let a = first.best[s0][0] + second.best[s1][u];
                    let b = first.best[s0][1] + second.best[s1][1 ^ u];
                    parity[u][s0][s1] = usize::from(b < a);
                    cost[u][s0][s1] = if erased && (a < NEVER || b < NEVER) {
                        0.
                    } else {
                        a.min(b)
                    };
                }
            }
        }
        // The best pair of subsets for each Y4..Y1; the first of those that are as good.
        let pairs: [[(f64, usize); 16]; 2] = std::array::from_fn(|u| {
            std::array::from_fn(|y| {
                let of = |pair: u8| {
                    (
                        cost[u][usize::from(pair / 8)][usize::from(pair % 8)],
                        usize::from(pair),
                    )
                };
                let [first, others @ ..] = &self.pairs[y];
                others.iter().fold(of(*first), |best, pair| {
                    let next = of(*pair);
                    let better = next.0 < best.0;
                    (
                        if better { next.0 } else { best.0 },
                        if better { next.1 } else { best.1 },
                    )
                })
            })
        });
        let mut new = [0.; STATES];
        let mut entries = [0; ENTRY];
        for (target, ways) in self.into.iter().enumerate() {
            let way = |(state, y): &(u8, u8)| {
                let (cost, pair) = pairs[usize::from(state & 1) ^ flip][usize::from(*y)];
                (metric[usize::from(*state)] + cost, pair)
            };
            // The least sum first, without a branch: which of them it is cannot be foreseen.
            let sums: [f64; 16] = std::array::from_fn(|i| way(&ways[i]).0);
            let least = |a: f64, b: f64| if b < a { b } else { a };
            let four: [f64; 4] = std::array::from_fn(|i| {
                least(
                    least(sums[i], sums[i + 4]),
                    least(sums[i + 8], sums[i + 12]),
                )
            });
            new[target] = least(least(four[0], four[1]), least(four[2], four[3]));
            let as_good = ways.iter().zip(sums).filter(|(_, sum)| *sum == new[target]);
            let earliest = as_good.map(|(at, _)| (at.0, way(at).1)).min();
            let Some((state, pair)) = earliest else {
                return Err(PyValueError::new_err("path metrics"));
            };
            let u = usize::from(state & 1) ^ flip;
            let (s0, s1) = (pair / 8, pair % 8);
            let turned = parity[u][s0][s1];
            let entry = &mut entries[5 * target..5 * target + 5];
            entry[0] = state;
            for (at, index) in [
                (1, first.index[s0][turned]),
                (3, second.index[s1][turned ^ u]),
            ] {
                let index = if index < 0 {
                    self.points.len() - 1
                } else {
                    index as usize
                };
                entry[at..at + 2].copy_from_slice(&(index as u16).to_le_bytes());
            }
        }
        Ok((new, entries))
    }

    /// The best path back through all of `kept`, newest interval first: what is kept for the state it goes through (see
    /// `decided`).
    fn path<'a>(metric: &[f64; STATES], kept: &'a [u8]) -> impl Iterator<Item = &'a [u8]> {
        let mut state = 0;
        for (i, sum) in metric.iter().enumerate() {
            if *sum < metric[state] {
                state = i;
            }
        }
        kept.chunks_exact(ENTRY).rev().map(move |interval| {
            let entry = &interval[5 * state..5 * state + 5];
            state = usize::from(entry[0]);
            entry
        })
    }

    /// The state before an interval, and its two points.
    fn decided(&self, entry: &[u8]) -> PyResult<(u8, C, C)> {
        let point = |at: usize| {
            let index = u16::from_le_bytes([entry[at], entry[at + 1]]);
            let point = self.points.get(usize::from(index)).copied();
            point.ok_or_else(|| PyValueError::new_err("kept points"))
        };
        Ok((entry[0], point(1)?, point(3)?))
    }
}

/// The trajectory grid of `SymbolEq._build_grid`: first symbol, shift, dt, velocity, half a symbol in samples, spare
/// entries at the front, how many symbols it serves, and how far dt may be from it.
type Grid = (i64, i64, f64, f64, f64, i64, i64, f64);
/// Symbol, dt, velocity, carrier phase and frequency.
type Loops = (i64, f64, f64, f64, f64);
/// Windows seen, their mean power and its variance, symbols since the last; symbols a window has, and over how many
/// windows at most it averages (`InputPowerGuard._learn_data`).
type Learning = (i64, f64, f64, i64, i64, i64);

/// `v34_rx.decide4`: the training point (1 + j turned by quarters) of the same quarter, ties included.
#[pyfunction]
#[pyo3(name = "v34_training_point")]
pub fn training_point(y: C) -> C {
    let turned = y / C::new(1., 1.);
    let quarters = (-turned.im.atan2(turned.re) / (PI / 2.)).round_ties_even() as i64;
    match quarters.rem_euclid(4) {
        0 => C::new(1., 1.),
        1 => C::new(1., -1.),
        2 => C::new(-1., -1.),
        _ => C::new(-1., 1.),
    }
}

/// Four numbers next to each other: what one instruction works on where the processor can.
const WIDE: usize = 4;
type Row = [f64; WIDE];

#[inline(always)]
fn row(of: impl Fn(usize) -> f64) -> Row {
    std::array::from_fn(of)
}

/// Complex numbers with the real and the imaginary parts apart, and room for a whole `Row` behind the last.
struct Apart {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Apart {
    fn new(of: &[C]) -> Self {
        let room = || Vec::with_capacity(of.len() + WIDE);
        let (mut re, mut im) = (room(), room());
        re.extend(of.iter().map(|z| z.re));
        im.extend(of.iter().map(|z| z.im));
        for part in [&mut re, &mut im] {
            part.resize(of.len() + WIDE, 0.);
        }
        Self { re, im }
    }

    #[inline(always)]
    fn rows(&self, at: usize) -> (&Row, &Row) {
        let part = |of: &[f64]| -> *const Row { of[at..at + WIDE].as_ptr().cast() };
        // SAFETY: so many numbers are there, and an array of them is aligned as they are.
        unsafe { (&*part(&self.re), &*part(&self.im)) }
    }
}

/// The angle of `z`: a few terms of the series are as good for a small one.
#[inline(always)]
fn angle(z: C) -> f64 {
    let t = z.im / z.re;
    if z.re <= 0. || t.abs() > 0.05 {
        return z.im.atan2(z.re);
    }
    let square = t * t;
    let series = (1..=6)
        .rev()
        .fold(1. / 15., |sum, i| 1. / (2 * i + 1) as f64 - square * sum);
    t - t * square * series
}

/// What a run of data symbols goes by, and what it changes.
struct Reading<'a> {
    points: &'a V34Points,
    grids: [Apart; 3],
    grid: Grid,
    loops: Loops,
    gains: (f64, f64, f64, f64),
    rows: Vec<(C, C, C)>,
    precoder: Precoder,
    training: bool,
    sums: (f64, f64),
    least: Option<f64>,
    learning: Option<Learning>,
    /// Where symbol 0 would be, the number of the first one and the samples between two: the places to be told.
    along: Option<(f64, f64, f64)>,
    out: Vec<C>,
    told: Vec<f64>,
    gradient: Option<(f64, f64)>,
    last: Option<f64>,
    due: bool,
}

wide! {
    /// Up to `count` symbols of a run (`v34_symbols`).
    fn read_symbols(run: &mut Reading<'_>, h: &mut [C], count: usize) {
        let length = h.len();
        let (first, shift, grid_dt, grid_velocity, half, margin, served, tolerance) = run.grid;
        let (mut k, mut dt, mut velocity, mut phase, mut freq) = run.loops;
        let (mu, kp, ki, fastest) = run.gains;
        let [value, slope, bend] = &run.grids;
        let blocks = length.div_ceil(WIDE);
        let block = |b: usize, of: &dyn Fn(usize) -> f64| -> Row {
            std::array::from_fn(|i| if b * WIDE + i < length { of(b * WIDE + i) } else { 0. })
        };
        let mut taps_re: Vec<Row> = (0..blocks).map(|b| block(b, &|i| h[i].re)).collect();
        let mut taps_im: Vec<Row> = (0..blocks).map(|b| block(b, &|i| h[i].im)).collect();
        // Past the last tap there is nothing: `there` takes those places out.
        let there: Vec<Row> = (0..blocks).map(|b| block(b, &|_| 1.)).collect();
        let rest: Vec<Row> = (0..blocks)
            .map(|b| block(b, &|i| -grid_velocity * (shift + i as i64 - (length / 2) as i64) as f64 / 2.))
            .collect();
        let (mut window_re, mut window_im) = (vec![[0.; WIDE]; blocks], vec![[0.; WIDE]; blocks]);
        while run.out.len() < count && !run.due {
            let ahead = k - first;
            if !(0..served).contains(&ahead) || velocity.abs() <= 1e-12 && grid_velocity.abs() <= 1e-12 {
                break;
            }
            let away = dt - (grid_dt + shift as f64 * half + grid_velocity * ahead as f64);
            let start = 2 * ahead + shift + margin;
            if !(-tolerance..=tolerance).contains(&away)
                || start < 0
                || start as usize + length + WIDE > value.re.len()
            {
                break;
            }
            let start = start as usize;
            let (mut re, mut im, mut squares) = ([0.; WIDE], [0.; WIDE], [[0.; WIDE]; 2]);
            for b in 0..blocks {
                let (h_re, h_im) = (&taps_re[b], &taps_im[b]);
                let ((value_re, value_im), (slope_re, slope_im)) =
                    (value.rows(start + b * WIDE), slope.rows(start + b * WIDE));
                let by = row(|i| rest[b][i] + away);
                let w_re = row(|i| (value_re[i] + slope_re[i] * by[i]) * there[b][i]);
                let w_im = row(|i| (value_im[i] + slope_im[i] * by[i]) * there[b][i]);
                squares = [
                    row(|i| squares[0][i] + w_re[i] * w_re[i]),
                    row(|i| squares[1][i] + w_im[i] * w_im[i]),
                ];
                re = row(|i| re[i] + (w_re[i] * h_re[i] - w_im[i] * h_im[i]));
                im = row(|i| im[i] + (w_re[i] * h_im[i] + w_im[i] * h_re[i]));
                (window_re[b], window_im[b]) = (w_re, w_im);
            }
            let energy: f64 = squares.iter().flatten().sum();
            if let Some(least) = run.least {
                if !energy.is_finite() || energy < least {
                    break;
                }
                if let Some((windows, mean, variance, skip, every, most)) = &mut run.learning {
                    *skip += 1;
                    if *skip >= *every && energy > 0. {
                        *skip = 0;
                        *windows += 1;
                        let weight = 1. / (*windows).min(*most) as f64;
                        let off = energy.min(2. * *mean) - *mean;
                        *mean += weight * off;
                        *variance += weight * (off * off - *variance);
                        run.due = *windows % 16 == 0;
                    }
                }
                run.last = Some(energy);
            }
            let (sin, cos) = phase.sin_cos();
            let turn = C::new(cos, -sin);
            let y = C::new(re.iter().sum(), im.iter().sum()) * turn;
            let d = {
                let (p, c) = run.precoder.next();
                let target = if run.training {
                    training_point(y)
                } else {
                    run.points.nearest(y + p - c) + c - p
                };
                run.precoder.push(target);
                target
            };
            if let Some((origin, number, spacing)) = run.along {
                let place = origin + (number + run.out.len() as f64) * spacing + dt;
                run.told.extend([place, phase, y.re - d.re, y.im - d.im]);
            }
            run.sums.0 += power(d - y);
            run.sums.1 += power(d);
            if k % 2 == 0 {
                let (mut re, mut im) = ([0.; WIDE], [0.; WIDE]);
                for b in 0..blocks {
                    let (h_re, h_im) = (&taps_re[b], &taps_im[b]);
                    let ((slope_re, slope_im), (bend_re, bend_im)) =
                        (slope.rows(start + b * WIDE), bend.rows(start + b * WIDE));
                    let by = row(|i| rest[b][i] + away);
                    let tilt_re = row(|i| slope_re[i] + bend_re[i] * by[i]);
                    let tilt_im = row(|i| slope_im[i] + bend_im[i] * by[i]);
                    re = row(|i| re[i] + (tilt_re[i] * h_re[i] - tilt_im[i] * h_im[i]));
                    im = row(|i| im[i] + (tilt_re[i] * h_im[i] + tilt_im[i] * h_re[i]));
                }
                let tilt = C::new(re.iter().sum(), im.iter().sum()) * turn;
                run.rows.push((tilt, y, d - y));
                if run.rows.len() == 16 {
                    let (correction, information, energy) = timing(&run.rows);
                    run.rows.clear();
                    run.gradient = Some((correction, information / energy));
                    if information > energy * 0.01 {
                        dt += 0.3 * correction;
                        velocity = (velocity + 0.0005 * correction).clamp(-fastest, fastest);
                    }
                }
            }
            let correction = (d - y) * C::new(cos, sin) * (mu / (energy + 1e-9));
            for (h, (w_re, w_im)) in taps_re.iter_mut().zip(window_re.iter().zip(&window_im)) {
                *h = row(|i| h[i] + (w_re[i] * correction.re + w_im[i] * correction.im));
            }
            for (h, (w_re, w_im)) in taps_im.iter_mut().zip(window_re.iter().zip(&window_im)) {
                *h = row(|i| h[i] + (w_re[i] * correction.im - w_im[i] * correction.re));
            }
            if power(d) > 0. {
                let cross = y * d.conj();
                let error = angle(cross);
                freq += ki * error;
                phase += kp * error + freq;
            }
            dt += velocity;
            k += 1;
            run.out.push(y);
        }
        for (i, tap) in h.iter_mut().enumerate() {
            *tap = C::new(taps_re[i / WIDE][i % WIDE], taps_im[i / WIDE][i % WIDE]);
        }
        run.loops = (k, dt, velocity, phase, freq);
    }
}

/// `SymbolEq.step` with `ReceiveModel.decide` (without a slicer: `decide4`), for up to `count` ordinary data symbols:
/// all loops running, power above `least` and the window on the trajectory grid. Stops before the first one that is not,
/// and after one where the power guard has 16 more windows (the last value given: Python then sets its band).
/// `h` is changed in place. Returns (symbols, loops, gradient rows, the last timing error and information, slicer's
/// past, sums of squared errors and decisions, learning, last power, a row for each symbol where `along` is given: its
/// place, carrier phase and error; band due).
#[pyfunction]
#[pyo3(signature = (points, h, grids, grid, loops, gains, rows, slicer, sums, least, learning, count, along))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn v34_symbols<'py>(
    py: Python<'py>,
    points: &V34Points,
    mut h: PyReadwriteArray1<'_, C>,
    grids: [PyReadonlyArray1<'_, C>; 3],
    grid: Grid,
    loops: Loops,
    gains: (f64, f64, f64, f64),
    rows: Vec<(C, C, C)>,
    slicer: Option<Slicer>,
    sums: (f64, f64),
    least: Option<f64>,
    learning: Option<Learning>,
    count: usize,
    along: Option<(f64, f64, f64)>,
) -> PyResult<(
    Vec<C>,
    Loops,
    Vec<(C, C, C)>,
    Option<(f64, f64)>,
    [C; 3],
    (f64, f64),
    Option<Learning>,
    Option<f64>,
    Bound<'py, PyArray2<f64>>,
    bool,
)> {
    let h = h.as_slice_mut()?;
    let [value, slope, bend] = [
        grids[0].as_slice()?,
        grids[1].as_slice()?,
        grids[2].as_slice()?,
    ];
    if h.is_empty()
        || h.len() % 2 == 1
        || slope.len() != value.len()
        || bend.len() != value.len()
        || rows.len() >= 16
        || count > 1 << 16
    {
        return Err(PyValueError::new_err("taps, grids or gradient rows"));
    }
    let mut run = Reading {
        points,
        grids: [value, slope, bend].map(Apart::new),
        grid,
        loops,
        gains,
        rows,
        training: slicer.is_none(),
        precoder: Precoder::new(slicer.unwrap_or(([C::new(0., 0.); 3], [C::new(0., 0.); 3], 2.)))?,
        sums,
        least,
        learning,
        along,
        out: Vec::with_capacity(count),
        told: Vec::with_capacity(if along.is_some() { 4 * count } else { 0 }),
        gradient: None,
        last: None,
        due: false,
    };
    read_symbols(&mut run, h, count);
    let rows = run.told.len() / 4;
    let told = PyArray1::from_vec(py, run.told).reshape([rows, 4])?;
    Ok((
        run.out,
        run.loops,
        run.rows,
        run.gradient,
        run.precoder.past(),
        run.sums,
        run.learning,
        run.last,
        told,
        run.due,
    ))
}

/// `SymbolEq._gradient_timing` for 16 observations: the correction, the information in them and their energy.
fn timing(rows: &[(C, C, C)]) -> (f64, f64, f64) {
    let zero = C::new(0., 0.);
    let (mut energy, mut slopes) = (0., 0.);
    let (mut cross, mut score, mut gain) = (zero, zero, zero);
    for (slope, value, error) in rows {
        energy += power(*value);
        slopes += power(*slope);
        cross += value.conj() * slope;
        score += slope.conj() * error;
        gain += value.conj() * error;
    }
    let energy = energy + 1e-12;
    let information = slopes - power(cross) / energy;
    let score = (score - cross.conj() * gain / energy).re;
    let correction = (score / information.max(1e-12)).clamp(-0.1, 0.1);
    (correction, information, energy)
}

/// `interp_pair` with the second derivative: windowed-sinc interpolation of `z` at `positions`, and how it changes.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v34_grid<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'py, C>,
    positions: PyReadonlyArray1<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<C>>,
    Bound<'py, PyArray1<C>>,
    Bound<'py, PyArray1<C>>,
)> {
    let (z, positions) = (z.as_slice()?, positions.as_slice()?);
    if z.is_empty() || !positions.iter().all(|p| p.is_finite()) {
        return Err(PyValueError::new_err("signal and positions"));
    }
    let mut out = [(); 3].map(|()| Vec::with_capacity(positions.len()));
    read(z, positions, None, &mut out);
    let [value, slope, bend] = out.map(|list| PyArray1::from_vec(py, list));
    Ok((value, slope, bend))
}

/// The same at evenly spaced places, `step` apart from `first` on: those up to `last`, but at least `least` and at most
/// `most` of them.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn v34_grid_along<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'py, C>,
    first: f64,
    step: f64,
    last: f64,
    least: usize,
    most: usize,
) -> PyResult<(
    Bound<'py, PyArray1<C>>,
    Bound<'py, PyArray1<C>>,
    Bound<'py, PyArray1<C>>,
)> {
    let z = z.as_slice()?;
    let near = |v: f64| v.abs() < 1e12;
    if z.is_empty() || !(near(first) && near(last) && near(step) && step > 0.) || most > 1 << 16 {
        return Err(PyValueError::new_err("signal and places"));
    }
    let places: Vec<f64> = (0..most)
        .map(|i| first + i as f64 * step)
        .enumerate()
        .take_while(|(i, place)| *i < least || *place <= last)
        .map(|(_, place)| place)
        .collect();
    let mut out = [(); 3].map(|()| Vec::with_capacity(places.len()));
    read(z, &places, Some(step), &mut out);
    let [value, slope, bend] = out.map(|list| PyArray1::from_vec(py, list));
    Ok((value, slope, bend))
}

/// On four numbers at a time where the processor can; the sums are the same on every processor. `step`: the places are
/// this far apart.
fn read(z: &[C], positions: &[f64], step: Option<f64>, out: &mut [Vec<C>; 3]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has it.
        return unsafe { read_wide(z, positions, step, out) };
    }
    read_plain(z, positions, step, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn read_wide(z: &[C], positions: &[f64], step: Option<f64>, out: &mut [Vec<C>; 3]) {
    read_plain(z, positions, step, out);
}

#[inline(always)]
fn read_plain(z: &[C], positions: &[f64], step: Option<f64>, out: &mut [Vec<C>; 3]) {
    const HALF: f64 = 6.;
    let turn = PI / HALF;
    let places: [f64; 12] = std::array::from_fn(|i| i as f64 - 5.);
    let sign: [f64; 12] = std::array::from_fn(|i| if i % 2 == 0 { -1. } else { 1. });
    let (sm, cm) = (
        places.map(|m| (turn * m).sin()),
        places.map(|m| (turn * m).cos()),
    );
    // From one of evenly spaced places to the next both angles turn by as much: worked out anew only now and then, and
    // near a whole number, where the weights are the quotient of two small ones.
    let forward = step.map(|step| [PI, turn].map(|a| C::from_polar(1., a * (step - step.floor()))));
    let back = [PI, turn].map(|a| C::from_polar(1., -a));
    let mut angles = [C::new(1., 0.); 2];
    let mut before = 0.;
    for (at, position) in positions.iter().enumerate() {
        let whole = position.floor();
        let part = position - whole;
        match forward {
            Some(forward) if at % 16 != 0 && (0.01..0.99).contains(&part) => {
                let wrapped = part < before;
                for ((angle, forward), back) in angles.iter_mut().zip(forward).zip(back) {
                    *angle *= forward;
                    if wrapped {
                        *angle *= back;
                    }
                }
            }
            _ => angles = [PI, turn].map(|a| C::from_polar(1., a * part)),
        }
        before = part;
        let [C { re: cf, im: sf }, C { re: ca, im: sa }] = angles;
        let mut weights = [[0.; 12]; 3];
        for i in 0..12 {
            let d = places[i] - part;
            let zero = d.abs() < 1e-12;
            let one_by = 1. / if zero { 1. } else { d };
            let (sine, cosine) = (-sign[i] * sf, sign[i] * cf);
            let sinc = if zero { 1. } else { sine * one_by * (1. / PI) };
            let dsinc = if zero { 0. } else { (cosine - sinc) * one_by };
            let bent = (-PI * sine - 2. * dsinc) * one_by;
            let bent = if zero { -PI * PI / 3. } else { bent };
            let (cos, sin) = (cm[i] * ca + sm[i] * sa, sm[i] * ca - cm[i] * sa);
            let window = 0.5 + 0.5 * cos;
            let dwindow = -0.5 * turn * sin;
            let bent_window = -0.5 * turn * turn * cos;
            weights[0][i] = sinc * window;
            weights[1][i] = -(dsinc * window + sinc * dwindow);
            weights[2][i] = bent * window + 2. * dsinc * dwindow + sinc * bent_window;
        }
        let near = around(z, (whole as i64).saturating_sub(5));
        for (list, weights) in out.iter_mut().zip(&weights) {
            list.push(weighed(&near, weights));
        }
    }
}

/// `to_baseband` and `Phase3Rx.update_baseband`: `x`, whose first sample is number `first`, mixed down from `carrier`
/// (radians a sample) and put through the symmetric low-pass `taps`, as many samples out as in.
#[pyfunction]
fn v34_baseband<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    first: i64,
    carrier: f64,
    taps: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let (x, taps) = (x.as_slice()?, taps.as_slice()?);
    let half = taps.len() / 2;
    if taps.len() % 2 == 0 || (0..half).any(|i| (taps[i] - taps[taps.len() - 1 - i]).abs() > 1e-12)
    {
        return Err(PyValueError::new_err(
            "an odd number of symmetric taps required",
        ));
    }
    let mut mixed = [vec![0.; x.len() + 2 * half], vec![0.; x.len() + 2 * half]];
    let step = C::from_polar(1., -carrier);
    for (part, block) in x.chunks(32).enumerate() {
        let mut turn = C::from_polar(1., -carrier * (first + 32 * part as i64) as f64);
        for (at, sample) in (half + 32 * part..).zip(block) {
            mixed[0][at] = turn.re * sample;
            mixed[1][at] = turn.im * sample;
            turn *= step;
        }
    }
    let [re, im] = mixed.map(|part| {
        let mut out = vec![0.; x.len()];
        slide(&part, taps, &mut out);
        out
    });
    let out = re
        .into_iter()
        .zip(im)
        .map(|(re, im)| C::new(re, im))
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

/// `StreamQam._render_chunk`: the real part of `matrix` times `symbols`, at each sample times its `carrier` and `turn`.
#[pyfunction]
fn v34_render<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
    carrier: PyReadonlyArray1<'py, C>,
    symbols: Vec<C>,
    turn: C,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (rows, columns) = matrix.as_array().dim();
    let (matrix, carrier) = (matrix.as_slice()?, carrier.as_slice()?);
    if columns == 0 || columns != symbols.len() || rows != carrier.len() {
        return Err(PyValueError::new_err(
            "a symbol for each column, a carrier for each row",
        ));
    }
    let out = matrix
        .chunks_exact(columns)
        .zip(carrier)
        .map(|(row, carrier)| {
            let mut sums = [C::new(0., 0.); 4];
            let (weights, near) = (row.chunks_exact(4), symbols.chunks_exact(4));
            for (weight, near) in weights.remainder().iter().zip(near.remainder()) {
                sums[0] += near * weight;
            }
            for (weights, near) in weights.zip(near) {
                sums = std::array::from_fn(|i| sums[i] + near[i] * weights[i]);
            }
            (sums.iter().sum::<C>() * carrier * turn).re
        });
    let out: Vec<f64> = out.collect();
    Ok(PyArray1::from_vec(py, out))
}

/// The first place where `z` matches `pattern` better than `threshold` (a normalised correlation, as `detect_s_flip`
/// takes it), and the correlation there.
#[pyfunction]
fn v34_first_match(
    z: PyReadonlyArray1<'_, C>,
    pattern: PyReadonlyArray1<'_, C>,
    threshold: f64,
) -> PyResult<Option<(usize, C)>> {
    let (z, pattern) = (z.as_slice()?, pattern.as_slice()?);
    let length = pattern.len();
    if length < 2 || threshold <= 0. {
        return Err(PyValueError::new_err("pattern and threshold"));
    }
    let product = |a: &[C], b: &[C]| {
        let (mut re, mut im) = (0., 0.);
        for (a, b) in a.iter().zip(b) {
            re += a.re * b.re + a.im * b.im;
            im += a.im * b.re - a.re * b.im;
        }
        C::new(re, im)
    };
    if z.len() < length {
        return Ok(None);
    }
    let places = z.len() - length + 1;
    let part = (2 * length / 3).max(1);
    let energy = |a: &[C]| a.iter().map(|a| power(*a)).sum::<f64>();
    let (whole, rest) = (energy(pattern), energy(&pattern[part..]));
    // The first part of the pattern at every place.
    let real = |a: &[C]| a.iter().map(|a| a.re).collect::<Vec<_>>();
    let imaginary = |a: &[C]| a.iter().map(|a| a.im).collect::<Vec<_>>();
    let (long_re, long_im) = (real(z), imaginary(z));
    let (short_re, short_im) = (real(&pattern[..part]), imaginary(&pattern[..part]));
    let along = |long: &[f64], short: &[f64]| {
        let mut out = vec![0.; places];
        slide(long, short, &mut out);
        out
    };
    let (rr, ii) = (along(&long_re, &short_re), along(&long_im, &short_im));
    let (ir, ri) = (along(&long_im, &short_re), along(&long_re, &short_im));
    let powers: Vec<f64> = z.iter().map(|a| power(*a)).collect();
    let front = window_sums(&powers, part, places);
    let back = window_sums(&powers[part..], length - part, places);
    for at in 0..places {
        let least = threshold * ((front[at] + back[at]) * whole + 1e-9).sqrt();
        let sum = C::new(rr[at] + ii[at], ir[at] - ri[at]);
        // The rest adds this much at most: most places need no more than the first part.
        if sum.norm_sqr().sqrt() + (back[at] * rest).sqrt() <= least {
            continue;
        }
        let sum = sum + product(&z[at + part..at + length], &pattern[part..]);
        if sum.norm() > least {
            return Ok(Some((at, sum)));
        }
    }
    Ok(None)
}

/// The sum of `length` values from each of the first `places` on. A window lies in two neighbouring blocks of that length:
/// it is the end of one and the beginning of the other, so that nothing is ever taken off. A running sum loses what is
/// faint after something loud.
fn window_sums(values: &[f64], length: usize, places: usize) -> Vec<f64> {
    let mut sums = vec![0.; places];
    for start in (0..places).step_by(length) {
        let next = start + length;
        let mut sum = 0.;
        for at in (start..next).rev() {
            sum += values[at];
            if at < places {
                sums[at] = sum;
            }
        }
        sum = 0.;
        for at in next..(next + length - 1).min(places + length - 1) {
            sum += values[at];
            sums[at + 1 - length] += sum;
        }
    }
    sums
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    debug_assert_eq!(
        shifted_label(C::new(1., 1.), C::new(0., 0.)),
        label(C::new(1., 1.))
    );
    module.add_class::<V34Points>()?;
    module.add_function(wrap_pyfunction!(training_point, module)?)?;
    module.add_function(wrap_pyfunction!(v34_symbols, module)?)?;
    module.add_function(wrap_pyfunction!(v34_render, module)?)?;
    module.add_function(wrap_pyfunction!(v34_baseband, module)?)?;
    module.add_function(wrap_pyfunction!(v34_first_match, module)?)?;
    module.add_function(wrap_pyfunction!(v34_grid, module)?)?;
    module.add_function(wrap_pyfunction!(v34_grid_along, module)?)
}
