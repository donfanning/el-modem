//! Fourier transforms of a real signal whose length is a power of two, for the search for our own echo (v34echo.rs).
//! The numbers stand in rows, and every step takes whole rows, so that a processor that does four sums at once can; the
//! results are the same on every processor.
use std::{f64::consts::PI, sync::OnceLock};

/// Real and imaginary parts, apart.
#[derive(Clone, Default)]
pub struct Parts {
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

type Turn = (f64, f64);

/// What a transform of `rows * columns` complex numbers needs, and one of twice as many real ones.
struct Plan {
    rows: usize,
    columns: usize,
    /// exp(-2 pi i k / 2size) for k up to `size`.
    half: Parts,
    /// Where a transform of `rows` leaves each of its results, and one of `columns`.
    order: [Vec<usize>; 2],
    /// What turns the number at (row, column) between the two.
    between: Parts,
}

impl Plan {
    fn of(size: usize) -> &'static Plan {
        static KNOWN: [OnceLock<Plan>; 20] = [const { OnceLock::new() }; 20];
        assert!(size.is_power_of_two() && size >= 16);
        KNOWN[size.trailing_zeros() as usize].get_or_init(|| {
            let columns = 1 << (size.trailing_zeros() / 2);
            let rows = size / columns;
            let turn = |k: usize| (-PI * k as f64 / size as f64).sin_cos();
            let order = [places(rows), places(columns)];
            let mut between = Parts::default();
            let mut result = vec![0; rows]; // which result a row holds
            for (k, row) in order[0].iter().enumerate() {
                result[*row] = k;
            }
            for k in &result {
                between
                    .re
                    .extend((0..columns).map(|c| turn(2 * c * k % (2 * size)).1));
                between
                    .im
                    .extend((0..columns).map(|c| turn(2 * c * k % (2 * size)).0));
            }
            Plan {
                rows,
                columns,
                half: Parts {
                    re: (0..=size).map(|k| turn(k).1).collect(),
                    im: (0..=size).map(|k| turn(k).0).collect(),
                },
                order,
                between,
            }
        })
    }

    /// exp(-2 pi i k / 2size), for k below twice `size`.
    fn turn(&self, k: usize) -> Turn {
        match k.checked_sub(self.half.re.len()) {
            None => (self.half.re[k], self.half.im[k]),
            Some(past) => (-self.half.re[past + 1], -self.half.im[past + 1]),
        }
    }
}

/// Where `down` leaves each result: the digits of its number in turn, the last one first.
fn places(length: usize) -> Vec<usize> {
    let mut places = vec![0];
    let mut left = length;
    while left > 1 {
        let digit = if left % 4 == 0 { 4 } else { 2 };
        left /= digit;
        let known = places.clone();
        places = (0..digit)
            .flat_map(|d| known.iter().map(move |place| place + d * left))
            .collect();
    }
    places
}

/// Two rows: their sum, and their difference.
#[inline(always)]
fn two(a: &mut [f64], b: &mut [f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        (*a, *b) = (*a + *b, *a - *b);
    }
}

/// Four rows: the four sums of a radix-4 step, the last three turned by `w`.
#[inline(always)]
fn four(re: [&mut [f64]; 4], im: [&mut [f64]; 4], w: [Turn; 3]) {
    let ([a, b, c, d], [ai, bi, ci, di]) = (re, im);
    let n = a.len();
    let (b, c, d) = (&mut b[..n], &mut c[..n], &mut d[..n]);
    let (ai, bi, ci, di) = (&mut ai[..n], &mut bi[..n], &mut ci[..n], &mut di[..n]);
    let turned = |x: f64, y: f64, w: Turn| (x * w.0 - y * w.1, x * w.1 + y * w.0);
    for q in 0..n {
        let (sum, gap) = ((a[q] + c[q], ai[q] + ci[q]), (a[q] - c[q], ai[q] - ci[q]));
        let (other, cross) = ((b[q] + d[q], bi[q] + di[q]), (b[q] - d[q], bi[q] - di[q]));
        (a[q], ai[q]) = (sum.0 + other.0, sum.1 + other.1);
        (b[q], bi[q]) = turned(gap.0 + cross.1, gap.1 - cross.0, w[0]);
        (c[q], ci[q]) = turned(sum.0 - other.0, sum.1 - other.1, w[1]);
        (d[q], di[q]) = turned(gap.0 - cross.1, gap.1 + cross.0, w[2]);
    }
}

/// a * w for complex numbers, over a row.
#[inline(always)]
fn turn_row(re: &mut [f64], im: &mut [f64], w_re: &[f64], w_im: &[f64]) {
    for ((re, im), (c, s)) in re.iter_mut().zip(im).zip(w_re.iter().zip(w_im)) {
        (*re, *im) = (*re * c - *im * s, *re * s + *im * c);
    }
}

/// From the transform of pairs (even, odd) of real numbers to that of the numbers, for k = 1.. (`low`, forwards) and
/// size - k (`high`, backwards); `way`: 1, and -1 for the way back.
#[inline(always)]
fn unpair(low: [&mut [f64]; 2], high: [&mut [f64]; 2], w: [&[f64]; 2], way: f64) {
    let ([lr, li], [hr, hi]) = (low, high);
    let n = lr.len();
    let (li, hr, hi, wr, wi) = (
        &mut li[..n],
        &mut hr[..n],
        &mut hi[..n],
        &w[0][..n],
        &w[1][..n],
    );
    for i in 0..n {
        let j = n - 1 - i;
        let even = (0.5 * (lr[i] + hr[j]), 0.5 * (li[i] - hi[j]));
        let odd = (0.5 * (li[i] + hi[j]), 0.5 * (hr[j] - lr[i]));
        let (x, y) = (odd.0 * way, odd.1 * way);
        let turned = (x * wr[i] - y * wi[i] * way, x * wi[i] * way + y * wr[i]);
        (lr[i], li[i]) = (even.0 + turned.0, even.1 + turned.1);
        (hr[j], hi[j]) = (even.0 - turned.0, turned.1 - even.1);
    }
}

/// A function over rows for the processor at hand. The rows are arguments of their own: only then does the compiler know
/// that they do not overlap.
macro_rules! by_rows {
    ($name:ident, $wide:ident, $plain:ident, ($($arg:ident: $type:ty),*), $body:expr) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        fn $wide($($arg: $type),*) {
            $body
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        fn $plain($($arg: $type),*) {
            $body
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn $name($($arg: $type),*) {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has it.
                return unsafe { $wide($($arg),*) };
            }
            $plain($($arg),*)
        }
    };
}

by_rows!(two_rows, two_wide, two_plain, (a: &mut [f64], b: &mut [f64]), two(a, b));
by_rows!(
    four_rows, four_wide, four_plain,
    (a: &mut [f64], b: &mut [f64], c: &mut [f64], d: &mut [f64],
     ai: &mut [f64], bi: &mut [f64], ci: &mut [f64], di: &mut [f64], w: [Turn; 3]),
    four([a, b, c, d], [ai, bi, ci, di], w)
);
by_rows!(
    turned_row, turned_wide, turned_plain,
    (re: &mut [f64], im: &mut [f64], w_re: &[f64], w_im: &[f64]),
    turn_row(re, im, w_re, w_im)
);
by_rows!(
    unpaired, unpaired_wide, unpaired_plain,
    (lr: &mut [f64], li: &mut [f64], hr: &mut [f64], hi: &mut [f64], w_re: &[f64], w_im: &[f64], way: f64),
    unpair([lr, li], [hr, hi], [w_re, w_im], way)
);

/// `count` rows of the same length, one after the other.
fn rows_of<const COUNT: usize>(part: &mut [f64], length: usize) -> [&mut [f64]; COUNT] {
    let mut rows = part.chunks_exact_mut(length);
    std::array::from_fn(|_| rows.next().unwrap())
}

/// Transforms every column of `rows` rows. The results are left in the order of `places`.
fn down(z: &mut Parts, rows: usize, plan: &Plan) {
    let width = z.re.len() / rows;
    let mut length = rows;
    while length > 1 {
        let digit = if length % 4 == 0 { 4 } else { 2 };
        let part = length / digit;
        let turn = 2 * (plan.rows * plan.columns / length);
        let parts = z.re.chunks_exact_mut(length * width);
        for (re, im) in parts.zip(z.im.chunks_exact_mut(length * width)) {
            if digit == 2 {
                for z in [re, im] {
                    let [a, b] = rows_of(z, width);
                    two_rows(a, b);
                }
                continue;
            }
            let [a, b, c, d] = rows_of(re, part * width);
            let [ai, bi, ci, di] = rows_of(im, part * width);
            for p in 0..part {
                let row = p * width..(p + 1) * width;
                four_rows(
                    &mut a[row.clone()],
                    &mut b[row.clone()],
                    &mut c[row.clone()],
                    &mut d[row.clone()],
                    &mut ai[row.clone()],
                    &mut bi[row.clone()],
                    &mut ci[row.clone()],
                    &mut di[row],
                    std::array::from_fn(|i| plan.turn((i + 1) * p * turn)),
                );
            }
        }
        length = part;
    }
}

/// Rows become columns; `order`: the row that becomes each column. Both lengths are multiples of four.
fn turn_over(from: &[f64], order: &[usize], out: &mut Vec<f64>) {
    let (height, width) = (order.len(), from.len() / order.len());
    out.resize(from.len(), 0.);
    for (at, rows) in order.chunks_exact(4).enumerate() {
        let rows: [&[f64]; 4] = std::array::from_fn(|i| &from[rows[i] * width..][..width]);
        for (column, out) in out.chunks_exact_mut(4 * height).enumerate() {
            let block: [[f64; 4]; 4] =
                rows.map(|row| row[4 * column..4 * column + 4].try_into().unwrap());
            for (i, out) in out.chunks_exact_mut(height).enumerate() {
                out[4 * at..4 * at + 4].copy_from_slice(&[
                    block[0][i],
                    block[1][i],
                    block[2][i],
                    block[3][i],
                ]);
            }
        }
    }
}

/// The transform of `z` in place; `spare` is written over.
fn transform(z: &mut Parts, spare: &mut Parts, plan: &Plan) {
    let (rows, columns) = (plan.rows, plan.columns);
    down(z, rows, plan);
    turned_row(&mut z.re, &mut z.im, &plan.between.re, &plan.between.im);
    turn_over(&z.re, &plan.order[0], &mut spare.re);
    turn_over(&z.im, &plan.order[0], &mut spare.im);
    down(spare, columns, plan);
    for (from, out) in [(&spare.re, &mut z.re), (&spare.im, &mut z.im)] {
        for (row, out) in plan.order[1].iter().zip(out.chunks_exact_mut(rows)) {
            out.copy_from_slice(&from[row * rows..(row + 1) * rows]);
        }
    }
}

fn unpair_all(z: &mut Parts, plan: &Plan, way: f64) {
    let half = plan.rows * plan.columns;
    let (low_re, high_re) = z.re.split_at_mut(half / 2);
    let (low_im, high_im) = z.im.split_at_mut(half / 2);
    unpaired(
        &mut low_re[1..],
        &mut low_im[1..],
        &mut high_re[1..half / 2],
        &mut high_im[1..half / 2],
        &plan.half.re[1..],
        &plan.half.im[1..],
        way,
    );
    (z.re[half / 2], z.im[half / 2]) = (z.re[half / 2], -z.im[half / 2]);
}

/// numpy.fft.rfft(signal, size), into `out`.
pub fn forward(signal: &[f64], size: usize, out: &mut Parts, spare: &mut Parts) {
    let plan = Plan::of(size / 2);
    // Two numbers of the signal make one complex one.
    let signal = &signal[..signal.len().min(size)];
    let (pairs, last) = signal.split_at(signal.len() & !1);
    out.re.clear();
    out.im.clear();
    out.re.resize(size / 2, 0.);
    out.im.resize(size / 2, 0.);
    let parts = out.re.iter_mut().zip(&mut out.im);
    for (pair, (re, im)) in pairs.chunks_exact(2).zip(parts) {
        (*re, *im) = (pair[0], pair[1]);
    }
    if let [last] = last {
        out.re[pairs.len() / 2] = *last;
    }
    transform(out, spare, plan);
    unpair_all(out, plan, 1.);
    let (first, second) = (out.re[0], out.im[0]);
    (out.re[0], out.im[0]) = (first + second, 0.);
    out.re.push(first - second);
    out.im.push(0.);
}

/// numpy.fft.irfft(z, size), into `out`; `z` is used up.
pub fn backward(z: &mut Parts, size: usize, out: &mut Vec<f64>, spare: &mut Parts) {
    let plan = Plan::of(size / 2);
    let (first, last) = (z.re[0], z.re[size / 2]);
    z.re.truncate(size / 2);
    z.im.truncate(size / 2);
    (z.re[0], z.im[0]) = (0.5 * (first + last), 0.5 * (first - last));
    unpair_all(z, plan, -1.);
    // Backward is forward with the parts exchanged.
    std::mem::swap(&mut z.re, &mut z.im);
    transform(z, spare, plan);
    let scale = 2. / size as f64;
    out.clear();
    out.extend(
        z.im.iter()
            .zip(&z.re)
            .flat_map(|(a, b)| [scale * a, scale * b]),
    );
}
