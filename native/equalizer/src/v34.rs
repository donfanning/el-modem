//! V.34 data mode: mapping frames (V.34 clause 9) to symbols and back, and the scrambler.
//!
//! Python (v34_data.py `DataTx`, v34_datarx.py `DataRx`) owns the state. Every operation on a float is the one the
//! Python code does, in its order, so both paths give the same numbers to the last bit.
use numpy::Complex64 as C;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

const SIDE: i64 = 47; // the outermost coordinate of the superconstellation (Figure 5)

/// Table 13: the subset labels of the two symbols -> Y4 Y3 Y2 Y1.
pub const TABLE13: [[u8; 8]; 8] = [
    [0, 0, 1, 1, 8, 8, 9, 9],
    [3, 2, 2, 3, 11, 10, 10, 11],
    [5, 5, 4, 4, 13, 13, 12, 12],
    [6, 7, 7, 6, 14, 15, 15, 14],
    [8, 8, 9, 9, 0, 0, 1, 1],
    [11, 10, 10, 11, 3, 2, 2, 3],
    [13, 13, 12, 12, 5, 5, 4, 4],
    [14, 15, 15, 14, 6, 7, 7, 6],
];

pub fn turned(p: C, clockwise: i64) -> C {
    match clockwise.rem_euclid(4) {
        0 => p,
        1 => C::new(p.im, -p.re),
        2 => C::new(-p.re, -p.im),
        _ => C::new(-p.im, p.re),
    }
}

/// `subset_label` of a point with odd coordinates.
pub fn label(y: C) -> usize {
    let a = (y.re.round_ties_even() as i64 - 1).div_euclid(2);
    let b = (y.im.round_ties_even() as i64 - 1).div_euclid(2);
    let f = |t: i64| ((t + 1) >> 1) & 1;
    ((f(a) ^ f(b)) << 2 | (a & 1) << 1 | ((a + b) & 1)) as usize
}

pub fn modulo_bit(c1: C, c2: C) -> i64 {
    let half = |v: f64| (v / 2.).round_ties_even() as i64;
    (half(c1.re) + half(c1.im) + half(c2.re) + half(c2.im)).rem_euclid(2)
}

/// The nearest multiple of `step`; ties go to the smaller one (9.6.2).
fn rounded(v: f64, step: f64) -> f64 {
    let q = v / step;
    let n = (q.abs() - 0.5).ceil();
    if n != 0. {
        n.copysign(q) * step
    } else {
        0.
    }
}

/// The precoder: three coefficients and the last three symbols it gave.
#[derive(Clone, Copy)]
pub struct Precoder {
    h: [C; 3],
    past: [C; 3],
    coarse: f64,
}

impl Precoder {
    /// From its coefficients, its last three symbols and the step 2^w of c(n).
    pub fn new((h, past, coarse): ([C; 3], [C; 3], f64)) -> PyResult<Self> {
        let finite = |x: &C| x.re.is_finite() && x.im.is_finite();
        if !(h.iter().chain(&past).all(finite) && (coarse == 2. || coarse == 4.)) {
            return Err(PyValueError::new_err("precoder state"));
        }
        Ok(Self { h, past, coarse })
    }
    pub fn past(&self) -> [C; 3] {
        self.past
    }
    /// Whether it does nothing.
    pub fn idle(&self) -> bool {
        self.h.iter().all(|h| h.re == 0. && h.im == 0.)
    }
    /// p(n) and c(n), 9.6.2.
    pub fn next(&self) -> (C, C) {
        if self.idle() {
            return (C::new(0., 0.), C::new(0., 0.));
        }
        let mut q = C::new(0., 0.);
        for (x, h) in self.past.iter().zip(&self.h) {
            q.re += x.re * h.re - x.im * h.im;
            q.im += x.re * h.im + x.im * h.re;
        }
        let fine = 2f64.powi(-7);
        let p = C::new(rounded(q.re, fine), rounded(q.im, fine));
        (
            p,
            C::new(rounded(p.re, self.coarse), rounded(p.im, self.coarse)),
        )
    }
    pub fn push(&mut self, x: C) {
        self.past = [x, self.past[0], self.past[1]];
    }
}

/// The next state of the trellis encoder with 16, 32 or 64 states (Figures 10 to 12): its delays, the last one Y0.
pub fn trellis_step(d: &mut [u8], y: u8) {
    let [y1, y2, y3, y4] = [y & 1, y >> 1 & 1, y >> 2 & 1, y >> 3 & 1];
    match *d {
        [a, b, c, e] => d.copy_from_slice(&[e, a ^ y2 ^ e, b ^ y2, c ^ y1]),
        [a, b, c, e, f] => d.copy_from_slice(&[f, a ^ y2, b ^ y1, c ^ y4, e ^ y2]),
        [a, b, c, e, f, g] => {
            let (ab, by1) = (a ^ b, b ^ y1);
            d.copy_from_slice(&[
                y4 ^ ab ^ (by1 & c),
                ab ^ y3 ^ (y2 & c) ^ e,
                by1 ^ c,
                c,
                g,
                f ^ y2 ^ c,
            ]);
        }
        _ => {}
    }
}

/// Ring counts of the shell mapper (9.4), as `ShellMapper` has them.
struct Shell {
    m: i64,
    g2: Vec<i64>,
    g4: Vec<i64>,
    z8: Vec<i64>,
    g2_sums: Vec<Vec<i64>>,
    g4_sums: Vec<Vec<i64>>,
}

fn at(counts: &[i64], p: i64) -> i64 {
    usize::try_from(p).map_or(0, |p| counts.get(p).copied().unwrap_or(0))
}

/// How many entries are not above `value`, less one.
fn last_not_above(sums: &[i64], value: i64) -> usize {
    sums.partition_point(|s| *s <= value) - 1
}

impl Shell {
    fn new(m: i64) -> Self {
        fn folded(counts: &[i64], length: i64) -> Vec<Vec<i64>> {
            (0..length)
                .map(|total| {
                    let mut sums = vec![0];
                    for left in 0..=total {
                        let count = at(counts, left) * at(counts, total - left);
                        sums.push(sums[left as usize] + count);
                    }
                    sums
                })
                .collect()
        }
        let last = |sums: &Vec<Vec<i64>>| -> Vec<i64> {
            sums.iter().map(|row| *row.last().unwrap()).collect()
        };
        let g2: Vec<i64> = (0..2 * m)
            .map(|p| {
                if p <= 2 * (m - 1) {
                    m - (p - m + 1).abs()
                } else {
                    0
                }
            })
            .collect();
        let g2_sums = folded(&g2, 4 * (m - 1) + 1);
        let g4 = last(&g2_sums);
        let g4_sums = folded(&g4, 8 * (m - 1) + 1);
        let mut z8 = vec![0];
        for count in last(&g4_sums) {
            z8.push(z8.last().unwrap() + count);
        }
        Self {
            m,
            g2,
            g4,
            z8,
            g2_sums,
            g4_sums,
        }
    }

    /// `ShellMapper.indices`: the eight rings of a rank below 2^K.
    fn rings(&self, r0: i64) -> [i64; 8] {
        let a = last_not_above(&self.z8[..self.z8.len() - 1], r0);
        let row = &self.g4_sums[a];
        let r1 = r0 - self.z8[a];
        let b = last_not_above(row, r1);
        let r1 = r1 - row[b];
        let (r2, r3) = (r1 % self.g4[b], r1 / self.g4[b]);
        let row = &self.g2_sums[b];
        let c = last_not_above(row, r2);
        let r4 = r2 - row[c];
        let row = &self.g2_sums[a - b];
        let d = last_not_above(row, r3);
        let r5 = r3 - row[d];
        let (e, f) = (r4 % self.g2[c], r4 / self.g2[c]);
        let (g, h) = (r5 % self.g2[d], r5 / self.g2[d]);
        let pair = |total: usize, low: i64| {
            let total = total as i64;
            if total < self.m {
                [low, total - low]
            } else {
                [total - (self.m - 1 - low), self.m - 1 - low]
            }
        };
        let [p, q, r, s] = [pair(c, e), pair(b - c, f), pair(d, g), pair(a - b - d, h)];
        [p[0], p[1], q[0], q[1], r[0], r[1], s[0], s[1]]
    }

    /// `inverse_shell`: the rank of eight rings.
    fn rank(&self, r: [i64; 8]) -> i64 {
        let m = self.m;
        let (c, bc, d, ad) = (r[0] + r[1], r[2] + r[3], r[4] + r[5], r[6] + r[7]);
        let b = c + bc;
        let a = b + d + ad;
        let low = |total: i64, first: i64, second: i64| {
            if total < m {
                first
            } else {
                m - 1 - second
            }
        };
        let (e, f) = (low(c, r[0], r[1]), low(bc, r[2], r[3]));
        let (g, h) = (low(d, r[4], r[5]), low(ad, r[6], r[7]));
        let r2 = e + at(&self.g2, c) * f + self.g2_sums[b as usize][c as usize];
        let r3 = g + at(&self.g2, d) * h + self.g2_sums[(a - b) as usize][d as usize];
        self.z8[a as usize] + self.g4_sums[a as usize][b as usize] + r2 + at(&self.g4, b) * r3
    }
}

/// What a mapping frame leaves behind: Z(m-1), the trellis encoder's delays, the 4D symbol counter, the precoder's past.
type Coder = (i64, Vec<u8>, usize, [C; 3]);

/// The tables of one data rate: immutable.
#[pyclass(frozen)]
struct V34Frames {
    b: usize,
    k: usize,
    q: usize,
    high: Vec<bool>,
    inversion: Vec<u8>,
    quarter: Vec<C>,
    /// Which point of `quarter`, and turned how often, by coordinates; -1 where this constellation has none.
    index: Vec<i16>,
    shell: Option<Shell>,
}

impl V34Frames {
    /// V0(m): the inversion at the start of every half data frame.
    fn inverted(&self, m4: usize, offset: usize) -> i64 {
        let half = 2 * self.high.len();
        if m4 % half != 0 {
            return 0;
        }
        i64::from(self.inversion[(m4 / half + offset) % self.inversion.len()])
    }

    fn cell(p: C) -> Option<usize> {
        let one = |v: f64| {
            let n = v as i64;
            (n as f64 == v && n & 1 == 1 && n.abs() <= SIDE).then_some(((n + SIDE) / 2) as usize)
        };
        Some(one(p.re)? * (SIDE as usize + 1) + one(p.im)?)
    }

    /// The quarter point and the turns of an exact point of this constellation.
    fn find(&self, p: C) -> Option<(i64, i64)> {
        let index = i64::from(self.index[Self::cell(p)?]);
        (index >= 0).then_some((index >> 2, index & 3))
    }

    fn check(&self, coder: &Coder, h: &[C; 3]) -> PyResult<()> {
        let numbers = coder.3.iter().chain(h);
        if !(4..=6).contains(&coder.1.len()) || coder.1.iter().any(|bit| *bit > 1) {
            return Err(PyValueError::new_err("trellis encoder state"));
        }
        if !(0..4).contains(&coder.0)
            || numbers
                .into_iter()
                .any(|x| !x.re.is_finite() || !x.im.is_finite())
        {
            return Err(PyValueError::new_err("mapper state"));
        }
        Ok(())
    }
}

#[pymethods]
impl V34Frames {
    /// `points`: the L/4 points of the quarter superconstellation in use; `rings`: M, or 0 without a shell mapper.
    #[new]
    fn new(
        b: usize,
        k: usize,
        q: usize,
        rings: i64,
        high: Vec<u8>,
        inversion: Vec<u8>,
        points: Vec<C>,
    ) -> PyResult<Self> {
        let whole = if k > 0 { k + 12 + 8 * q } else { b };
        if b != whole
            || !(8..=12).contains(&b) && k == 0
            || k > 32
            || q > 8
            || !(0..=64).contains(&rings)
            || (rings == 0) != (k == 0)
            || points.len() != (rings.max(1) as usize) << q
            || high.is_empty()
            || inversion.is_empty()
        {
            return Err(PyValueError::new_err("frame parameters"));
        }
        let side = SIDE as usize + 1;
        let mut index = vec![-1; side * side];
        for (i, point) in points.iter().enumerate() {
            for turns in 0..4 {
                let cell = Self::cell(turned(*point, turns))
                    .ok_or_else(|| PyValueError::new_err("constellation point"))?;
                index[cell] = (4 * i) as i16 + turns as i16;
            }
        }
        let shell = (k > 0).then(|| Shell::new(rings));
        if shell
            .as_ref()
            .is_some_and(|s| *s.z8.last().unwrap() < 1 << k)
        {
            return Err(PyValueError::new_err("too few rings"));
        }
        Ok(Self {
            b,
            k,
            q,
            high: high.iter().map(|high| *high != 0).collect(),
            inversion,
            quarter: points,
            index,
            shell,
        })
    }

    /// `DataTx.mapping_frame` for one mapping frame per entry of `high`: the symbols, and the state after them.
    /// `linear`: the mean power of the symbols where they are to be expanded (V.34 9.7), else 0. They are given `scale`
    /// times as large.
    #[pyo3(signature = (bits, high, coder, h, coarse, offset, linear=0., scale=1.))]
    #[allow(clippy::too_many_arguments)]
    fn send(
        &self,
        bits: &[u8],
        high: Vec<u8>,
        coder: Coder,
        h: [C; 3],
        coarse: f64,
        offset: usize,
        linear: f64,
        scale: f64,
    ) -> PyResult<(Vec<C>, Coder)> {
        self.check(&coder, &h)?;
        let high: Vec<bool> = high.iter().map(|high| *high != 0).collect();
        if bits.len()
            != high
                .iter()
                .map(|high| self.b - usize::from(!high))
                .sum::<usize>()
        {
            return Err(PyValueError::new_err("bits for the mapping frames"));
        }
        if self.k == 0 && self.b < 9 && high.contains(&false) {
            return Err(PyValueError::new_err("a low frame has at least 8 bits"));
        }
        let (mut z, mut delays, mut m4, past) = coder;
        let mut precoder = Precoder { h, past, coarse };
        let mut out = Vec::with_capacity(8 * high.len());
        let mut at = 0;
        let mut take = |count: usize| {
            let value = bits[at..at + count]
                .iter()
                .enumerate()
                .fold(0, |value, (i, bit)| value | i64::from(*bit != 0) << i);
            at += count;
            value
        };
        for high in high {
            let rings = match &self.shell {
                Some(shell) => shell.rings(take(self.k - usize::from(!high))),
                None => [0; 8],
            };
            let size = self.b - usize::from(!high);
            for j in 0..4 {
                let (i1, turns, qa, qb) = if self.k > 0 {
                    (take(1), take(2), take(self.q), take(self.q))
                } else {
                    (take(1), take(if j + 8 < size { 2 } else { 1 }), 0, 0)
                };
                z = (z + turns) % 4;
                let v0 = self.quarter[(qa + (rings[2 * j] << self.q)) as usize];
                let v1 = self.quarter[(qb + (rings[2 * j + 1] << self.q)) as usize];
                let (p0, c0) = precoder.next();
                let y0 = turned(v0, z) + c0;
                let x0 = y0 - p0;
                precoder.push(x0);
                let (p1, c1) = precoder.next();
                let u0 = i64::from(*delays.last().unwrap())
                    ^ modulo_bit(c0, c1)
                    ^ self.inverted(m4, offset);
                let y1 = turned(v1, z + 2 * i1 + u0) + c1;
                let x1 = y1 - p1;
                precoder.push(x1);
                out.extend([x0, x1]);
                trellis_step(&mut delays, TABLE13[label(y0)][label(y1)]);
                m4 += 1;
            }
        }
        for x in &mut out {
            if linear > 0. {
                let zeta = 0.3125 * x.norm().powi(2) / linear;
                *x *= 1. + zeta / 6. + zeta * zeta / 120.;
            }
            *x *= scale;
        }
        Ok((out, (z, delays, m4, precoder.past)))
    }

    /// `DataRx.decode_frame` for eight decided points: the bits, the state after them, and how many of the four pairs
    /// broke the trellis. None where one is no point of the constellation: the Python code finds the nearest.
    /// `states`: the 16-state trellis state each pair was decided in, where the detector gives it.
    #[pyo3(signature = (points, high, coder, h, coarse, offset, states=None))]
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn receive<'py>(
        &self,
        py: Python<'py>,
        points: [C; 8],
        high: bool,
        coder: Coder,
        h: [C; 3],
        coarse: f64,
        offset: usize,
        states: Option<[u8; 4]>,
    ) -> PyResult<Option<(Bound<'py, PyBytes>, Coder, usize)>> {
        self.check(&coder, &h)?;
        let (mut z, mut delays, mut m4, past) = coder;
        let mut precoder = Precoder { h, past, coarse };
        let mut bits = Vec::with_capacity(self.b);
        let state = (&mut z, &mut delays, &mut m4, &mut precoder);
        let states = states.as_ref().map(|states| &states[..]);
        Ok(self
            .decode(&points, high, state, offset, states, &mut bits)
            .map(|broken| {
                let coder = (z, delays, m4, precoder.past);
                (PyBytes::new(py, &bits), coder, broken)
            }))
    }

    /// `receive` for one mapping frame per entry of `high`, and the bits descrambled (`v34_descramble`, after the bits
    /// `before`): the plain bits, the last 23 before descrambling, the state, and how many pairs broke the trellis.
    #[pyo3(signature = (points, high, coder, h, coarse, offset, states, before, tap))]
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn receive_many<'py>(
        &self,
        py: Python<'py>,
        points: Vec<C>,
        high: Vec<u8>,
        coder: Coder,
        h: [C; 3],
        coarse: f64,
        offset: usize,
        states: Option<Vec<u8>>,
        before: &[u8],
        tap: usize,
    ) -> PyResult<Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Coder, usize)>> {
        self.check(&coder, &h)?;
        if points.len() != 8 * high.len()
            || states
                .as_ref()
                .is_some_and(|s| s.len() != 4 * high.len() || s.iter().any(|state| *state > 15))
        {
            return Err(PyValueError::new_err("points for the mapping frames"));
        }
        if self.k == 0 && self.b < 9 && high.contains(&0) {
            return Err(PyValueError::new_err("a low frame has at least 8 bits"));
        }
        let mut line = descrambler(before, tap)?;
        let (mut z, mut delays, mut m4, past) = coder;
        let mut precoder = Precoder { h, past, coarse };
        let mut broken = 0;
        for (i, (points, high)) in points.chunks_exact(8).zip(&high).enumerate() {
            let state = (&mut z, &mut delays, &mut m4, &mut precoder);
            let states = states.as_ref().map(|states| &states[4 * i..4 * i + 4]);
            match self.decode(points, *high != 0, state, offset, states, &mut line) {
                Some(count) => broken += count,
                None => return Ok(None),
            }
        }
        let (plain, last) = (descrambled(&line, tap), &line[line.len() - 23..]);
        Ok(Some((
            PyBytes::new(py, &plain),
            PyBytes::new(py, last),
            (z, delays, m4, precoder.past),
            broken,
        )))
    }
}

type State<'a> = (
    &'a mut i64,
    &'a mut Vec<u8>,
    &'a mut usize,
    &'a mut Precoder,
);

impl V34Frames {
    /// One mapping frame: its bits go behind those in `bits`, and how many of its pairs broke the trellis is returned.
    /// None, and nothing done, where one of the `points` is none of the constellation.
    fn decode(
        &self,
        points: &[C],
        high: bool,
        (z, delays, m4, precoder): State,
        offset: usize,
        states: Option<&[u8]>,
        bits: &mut Vec<u8>,
    ) -> Option<usize> {
        let mut found = [(0, 0); 8];
        for (found, point) in found.iter_mut().zip(points) {
            *found = self.find(*point)?;
        }
        let (mut rings, mut groups, mut broken) = ([0; 8], [(0, 0, 0, 0); 4], 0);
        for j in 0..4 {
            if let Some(states) = states {
                *delays = (0..4).rev().map(|shift| states[j] >> shift & 1).collect();
            }
            let ((qa, ra), (qb, rb)) = (found[2 * j], found[2 * j + 1]);
            let turns = (ra - *z).rem_euclid(4);
            *z = ra;
            let mut cs = [C::new(0., 0.); 2];
            for (c, u) in cs.iter_mut().zip([points[2 * j], points[2 * j + 1]]) {
                let (p, coarse) = precoder.next();
                *c = coarse;
                precoder.push(u + coarse - p);
            }
            let u0 = i64::from(*delays.last().unwrap())
                ^ self.inverted(*m4, offset)
                ^ modulo_bit(cs[0], cs[1]);
            *m4 += 1;
            let diff = (rb - *z - u0).rem_euclid(4);
            broken += usize::from(diff % 2 == 1);
            let labels = [
                label(points[2 * j] + cs[0]),
                label(points[2 * j + 1] + cs[1]),
            ];
            trellis_step(delays, TABLE13[labels[0]][labels[1]]);
            let mask = (1 << self.q) - 1;
            rings[2 * j] = qa >> self.q;
            rings[2 * j + 1] = qb >> self.q;
            groups[j] = (diff / 2, turns, qa & mask, qb & mask);
        }
        let mut put =
            |value: i64, count: usize| bits.extend((0..count).map(|t| (value >> t & 1) as u8));
        let size = self.b - usize::from(!high);
        if let Some(shell) = &self.shell {
            put(shell.rank(rings), self.k - usize::from(!high));
        }
        for (j, (i1, turns, qa, qb)) in groups.into_iter().enumerate() {
            put(i1, 1);
            put(turns, if self.k > 0 || j + 8 < size { 2 } else { 1 });
            put(qa, self.q);
            put(qb, self.q);
        }
        Some(broken)
    }
}

/// `Scrambler.step` for every bit (clause 7): the bits for the line, and the register after them, newest bit first.
#[pyfunction]
fn v34_scramble<'py>(
    py: Python<'py>,
    bits: &[u8],
    register: [u8; 23],
    tap: usize,
) -> PyResult<(Bound<'py, PyBytes>, Vec<u8>)> {
    if !(1..=23).contains(&tap) {
        return Err(PyValueError::new_err("scrambler tap"));
    }
    let mut line: Vec<u8> = register.iter().rev().copied().collect();
    for bit in bits {
        let now = line.len();
        line.push(bit ^ line[now - tap] ^ line[now - 23]);
    }
    let register = line[line.len() - 23..].iter().rev().copied().collect();
    Ok((PyBytes::new(py, &line[23..]), register))
}

/// `descramble_stream`: `before` are the last received bits, at most 23; bits before those count as zeros.
#[pyfunction]
fn v34_descramble<'py>(
    py: Python<'py>,
    bits: &[u8],
    before: &[u8],
    tap: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut line = descrambler(before, tap)?;
    line.extend_from_slice(bits);
    Ok(PyBytes::new(py, &descrambled(&line, tap)))
}

/// The 23 bits before the first one to descramble, zeros where there were not that many.
fn descrambler(before: &[u8], tap: usize) -> PyResult<Vec<u8>> {
    if !(1..=23).contains(&tap) || before.len() > 23 {
        return Err(PyValueError::new_err("descrambler state"));
    }
    let mut line = vec![0; 23 - before.len()];
    line.extend_from_slice(before);
    Ok(line)
}

fn descrambled(line: &[u8], tap: usize) -> Vec<u8> {
    (23..line.len())
        .map(|i| line[i] ^ line[i - tap] ^ line[i - 23])
        .collect()
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<V34Frames>()?;
    module.add_function(wrap_pyfunction!(v34_scramble, module)?)?;
    module.add_function(wrap_pyfunction!(v34_descramble, module)?)
}
