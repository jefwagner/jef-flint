//! `dot` and `matmul`: sums of products that stay narrow.
//!
//! The methods themselves are in the trait [`FlintND`](super::FlintND).
//!
//! The sums are those of [`reduce`](super::reduce), with one more thing to keep track of:
//! what rounding the products loses. For the lower bounds:
//!
//! ```text
//! p = min(x * y)          over the four pairs of bounds, each rounded to nearest
//! e = min(fma(x, y, -p))  exactly what p lost, unless the products are tiny
//! s, lost = two_sum(s, p)
//! E = nd(nd(E + lost) + e)
//! ```
//!
//! For the smallest floats `e` is itself rounded, and the step down covers that too. The
//! whole argument is in `notes/summation.md`.

use std::simd::prelude::*;
use std::simd::{Select, StdFloat};

use super::reduce::{LANES, Reducible, Reduction, Sum, SumState, Tracked};
use super::shape::Layout;
use super::{FlintND, FlintNDVec, FlintNDView};
use crate::{Flint, FlintView};

// -----------------------------------------------------------------------
// The processor's FMA
// -----------------------------------------------------------------------

/// A calculation that is much faster with the processor's fused multiply-add. Its result
/// is the same without.
trait Kernel {
    type Output;

    /// Must be `inline(always)`, like all that it calls in its loops: only then are they
    /// compiled once more for [`run_with_fma`].
    fn run(self) -> Self::Output;
}

/// Compiled for processors that have an FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn run_with_fma<K: Kernel>(kernel: K) -> K::Output {
    kernel.run()
}

/// Run a kernel, as fast as this processor can.
fn run<K: Kernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the processor has both features that the function needs.
        return unsafe { run_with_fma(kernel) };
    }
    kernel.run()
}

// -----------------------------------------------------------------------
// Sums of products
// -----------------------------------------------------------------------

/// `N` intervals, as f64.
type Bounds<const N: usize> = (Simd<f64, N>, Simd<f64, N>);

impl<const N: usize> SumState<N> {
    #[inline(always)]
    fn zero() -> Self {
        SumState {
            lb: Tracked::new(Simd::splat(0.0)),
            minus_ub: Tracked::new(Simd::splat(0.0)),
        }
    }

    /// Add `a * b`.
    #[inline(always)]
    fn add_product<T: Reducible>(&mut self, a: Bounds<N>, b: Bounds<N>) {
        // Infinity times 0 is NaN. That is rare, so the branch is cheaper than always
        // looking for it.
        if (a.0 * b.0).is_nan().any() {
            self.add_smallest::<T>(a, b, smallest_number);
        } else {
            self.add_smallest::<T>(a, b, smallest);
        }
    }

    #[inline(always)]
    fn add_smallest<T: Reducible>(
        &mut self,
        a: Bounds<N>,
        b: Bounds<N>,
        smallest: impl Fn([Simd<f64, N>; 4]) -> Simd<f64, N>,
    ) {
        let pairs = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)];
        let products = pairs.map(|(x, y)| x * y);
        let min = smallest(products);
        let minus_max = smallest(products.map(|p| -p));
        self.lb.add(min);
        self.minus_ub.add(minus_max);
        if !T::PRODUCTS_ARE_EXACT {
            // Of all four pairs, because more than one can have the smallest product
            // after rounding. The others can't give less than the right ones.
            let lost = pairs.map(|(x, y)| x.mul_add(y, -min));
            self.lb.lose(smallest(lost));
            let lost = pairs.map(|(x, y)| (-x).mul_add(y, -minus_max));
            self.minus_ub.lose(smallest(lost));
        }
    }
}

/// The smallest number in each lane, if the first is not NaN. A NaN among the others is
/// skipped.
#[inline(always)]
fn smallest<const N: usize>([first, others @ ..]: [Simd<f64, N>; 4]) -> Simd<f64, N> {
    let mut min = first;
    for x in others {
        // One instruction, where `simd_min` needs three. Comparing the other way round, or
        // in pairs, could let a NaN replace the smallest number and then skip the NaN.
        min = x.simd_lt(min).select(x, min);
    }
    min
}

/// The smallest number in each lane, as `*` finds it: NaN only if all four are, which
/// means that a factor is NaN, or `[-inf, inf] * 0`.
#[inline(always)]
fn smallest_number<const N: usize>([a, b, c, d]: [Simd<f64, N>; 4]) -> Simd<f64, N> {
    a.simd_min(b).simd_min(c).simd_min(d)
}

/// The elements from `start`, and 0 after the last one.
#[inline(always)]
fn load<T: Reducible>(from: &FlintView<'_, T>, start: usize) -> Bounds<LANES> {
    let part = |bounds: &[T]| {
        let rest = &bounds[start..];
        T::widen(match rest.first_chunk::<LANES>() {
            Some(whole) => *whole,
            None => std::array::from_fn(|i| rest.get(i).copied().unwrap_or(T::zero())),
        })
    };
    (part(from.lb), part(from.ub))
}

/// The sum of `a[i] * b[i]`, for at least one element.
#[inline(always)]
fn dot_flat<T: Reducible>(a: FlintView<'_, T>, b: FlintView<'_, T>) -> Flint<T> {
    let len = a.lb.len();
    let mut lanes = SumState::<LANES>::zero();
    for start in (0..len).step_by(LANES) {
        lanes.add_product::<T>(load(&a, start), load(&b, start));
    }
    let mut state = <Sum as Reduction<T>>::lane(&lanes, 0);
    for i in 1..len.min(LANES) {
        <Sum as Reduction<T>>::join(&mut state, <Sum as Reduction<T>>::lane(&lanes, i));
    }
    finish(state, len, |i| (at(&a, i), at(&b, i)))
}

/// The result of a sum of `len` products. `factors` gives those of one product.
fn finish<T: Reducible>(
    state: SumState<1>,
    len: usize,
    factors: impl Fn(usize) -> (Flint<T>, Flint<T>),
) -> Flint<T> {
    let factors = &factors;
    let products = || {
        (0..len).map(move |i| {
            let (a, b) = factors(i);
            a * b
        })
    };
    <Sum as Reduction<T>>::finish(state, products)
}

fn at<T: Copy>(a: &FlintView<'_, T>, i: usize) -> Flint<T> {
    Flint {
        lb: a.lb[i],
        ub: a.ub[i],
    }
}

struct Dot<'a, T> {
    a: FlintView<'a, T>,
    b: FlintView<'a, T>,
}

impl<T: Reducible> Kernel for Dot<'_, T> {
    type Output = Flint<T>;

    #[inline(always)]
    fn run(self) -> Flint<T> {
        dot_flat(self.a, self.b)
    }
}

/// `None` unless both have one axis, of the same length.
pub(super) fn dot<T: Reducible>(a: FlintNDView<'_, T>, b: FlintNDView<'_, T>) -> Option<Flint<T>> {
    if a.ndim() != 1 || a.shape() != b.shape() {
        return None;
    }
    if a.size() == 0 {
        return Some(exactly_zero());
    }
    Some(a.with_flat(|a| b.with_flat(|b| run(Dot { a, b }))))
}

fn exactly_zero<T: Reducible>() -> Flint<T> {
    Flint {
        lb: T::zero(),
        ub: T::zero(),
    }
}

// -----------------------------------------------------------------------
// Matrices
// -----------------------------------------------------------------------

/// Where the matrices of an array are: the layout of one, and of the places where they
/// start.
struct Matrices<'a, T> {
    view: FlintNDView<'a, T>,
    starts: Layout,
    matrix: Layout,
}

impl<'a, T: Reducible> Matrices<'a, T> {
    /// A single axis is a row, or a column if `is_right`.
    fn new(view: FlintNDView<'a, T>, is_right: bool) -> Self {
        let (layout, ndim) = (view.layout(), view.ndim());
        let split = ndim.saturating_sub(2);
        let matrix = if ndim == 1 {
            layout.as_matrix(is_right)
        } else {
            layout.axes(split..ndim)
        };
        Matrices {
            view,
            starts: layout.axes(0..split),
            matrix,
        }
    }

    fn at(&self, start: usize) -> FlintNDView<'a, T> {
        self.view.with_layout(self.matrix.at(start))
    }
}

/// Products of matrices, one after the other.
struct MatMul<'a, T> {
    a: Matrices<'a, T>,
    b: Matrices<'a, T>,
    result: FlintNDVec<T>,
}

/// Some columns of the right matrix, copied so that what is used together is together.
struct Columns<T> {
    lb: Vec<T>,
    ub: Vec<T>,
}

impl<T: Reducible> Columns<T> {
    /// Copy `count` columns from `start` on, row by row, with 0 up to `width` columns.
    #[inline(always)]
    fn copy(&mut self, b: &FlintNDView<'_, T>, start: usize, count: usize, width: usize) {
        let [down, right] = [b.strides()[0], b.strides()[1]];
        let first = b.offset() as isize + start as isize * right;
        for (to, from) in [(&mut self.lb, b.lb()), (&mut self.ub, b.ub())] {
            to.clear();
            for row in 0..b.shape().dims()[0] {
                let position = first + row as isize * down;
                to.extend((0..count).map(|i| from[(position + i as isize * right) as usize]));
                to.resize((row + 1) * width, T::zero());
            }
        }
    }

    fn view(&self) -> FlintView<'_, T> {
        FlintView {
            lb: &self.lb,
            ub: &self.ub,
        }
    }
}

/// Whether to calculate a few columns, less than [`LANES`], one by one with
/// [`dot_flat`]. Otherwise each takes as long as `LANES` of them.
///
/// It must depend on the shape only: the two ways can differ in the last bits.
fn one_by_one(columns: usize, len: usize) -> bool {
    // A step of either takes as long. `dot_flat` needs one for LANES elements, and then
    // adds up the lanes, which takes about as long as 4 steps.
    columns * (len.div_ceil(LANES) + 4) < len
}

impl<T: Reducible> MatMul<'_, T> {
    /// Multiply two matrices. `to` is the position of the first element of the result.
    #[inline(always)]
    fn multiply(
        &mut self,
        a: FlintView<'_, T>,
        b: &FlintNDView<'_, T>,
        to: usize,
        copy: &mut Columns<T>,
    ) {
        let [len, columns] = [b.shape().dims()[0], b.shape().dims()[1]];
        let rows = a.lb.len() / len;
        let row = |i: usize| FlintView {
            lb: &a.lb[i * len..][..len],
            ub: &a.ub[i * len..][..len],
        };
        let mut write = |i: usize, j: usize, x: Flint<T>| {
            self.result.data.lb[to + i * columns + j] = x.lb;
            self.result.data.ub[to + i * columns + j] = x.ub;
        };
        let mut start = 0;
        while start < columns {
            let count = LANES.min(columns - start);
            if count < LANES && one_by_one(count, len) {
                copy.copy(b, start, 1, 1);
                for i in 0..rows {
                    write(i, start, dot_flat(row(i), copy.view()));
                }
                start += 1;
                continue;
            }
            copy.copy(b, start, count, LANES);
            let b = copy.view();
            for i in 0..rows {
                let a = row(i);
                let mut lanes = SumState::<LANES>::zero();
                for k in 0..len {
                    let a = (T::widen([a.lb[k]; LANES]), T::widen([a.ub[k]; LANES]));
                    lanes.add_product::<T>(a, load(&b, k * LANES));
                }
                for j in 0..count {
                    let state = <Sum as Reduction<T>>::lane(&lanes, j);
                    let factors = |k| (at(&a, k), at(&b, k * LANES + j));
                    write(i, start + j, finish(state, len, factors));
                }
            }
            start += count;
        }
    }
}

impl<T: Reducible> Kernel for MatMul<'_, T> {
    type Output = FlintNDVec<T>;

    #[inline(always)]
    fn run(mut self) -> FlintNDVec<T> {
        let mut columns = Columns {
            lb: Vec::new(),
            ub: Vec::new(),
        };
        let size = self.a.matrix.shape().dims()[0] * self.b.matrix.shape().dims()[1];
        let starts = self.a.starts.positions().zip(self.b.starts.positions());
        for (i, (a, b)) in starts.enumerate() {
            let (a, b) = (self.a.at(a), self.b.at(b));
            let copy;
            let a = match a.as_flat() {
                Some(flat) => flat,
                None => {
                    copy = a.to_nd_vec().data;
                    FlintView {
                        lb: &copy.lb,
                        ub: &copy.ub,
                    }
                }
            };
            self.multiply(a, &b, i * size, &mut columns);
        }
        self.result
    }
}

fn prepare<'a, T: Reducible>(
    a: FlintNDView<'a, T>,
    b: FlintNDView<'a, T>,
) -> Option<MatMul<'a, T>> {
    let shape = a.shape().matmul(b.shape())?;
    let (mut a, mut b) = (Matrices::new(a, false), Matrices::new(b, true));
    let starts = a.starts.shape().broadcast(b.starts.shape())?;
    a.starts = a.starts.broadcast_to(starts)?;
    b.starts = b.starts.broadcast_to(starts)?;
    let result = FlintNDVec::full(exactly_zero(), shape.dims())?;
    Some(MatMul { a, b, result })
}

/// `None` if the shapes don't fit.
pub(super) fn matmul<T: Reducible>(
    a: FlintNDView<'_, T>,
    b: FlintNDView<'_, T>,
) -> Option<FlintNDVec<T>> {
    let product = prepare(a, b)?;
    // sums of nothing are exactly 0
    if product.result.size() == 0 || a.size() == 0 || b.size() == 0 {
        return Some(product.result);
    }
    Some(run(product))
}

#[cfg(test)]
mod test {
    use super::super::exact::{Exact, Random};
    use super::super::shape::test_broadcast::indices;
    use super::super::{AxisIndex, Shape};
    use super::*;
    use crate::next_up_down::NextUpDown;

    fn exactly<T: Copy>(x: T) -> Flint<T> {
        Flint { lb: x, ub: x }
    }

    macro_rules! product_tests {
        ($module:ident, $T:ident) => {
            mod $module {
                use super::*;

                const INF: $T = $T::INFINITY;
                const TINY: $T = $T::from_bits(1);

                type Pairs = Vec<(Flint<$T>, Flint<$T>)>;

                fn vec(flints: &[Flint<$T>], shape: &[usize]) -> FlintNDVec<$T> {
                    FlintNDVec::from_values(flints, shape).unwrap()
                }

                fn bits(x: Flint<$T>) -> (u64, u64) {
                    // different numbers have different bits as f64 too
                    (f64::from(x.lb).to_bits(), f64::from(x.ub).to_bits())
                }

                fn all_bits(x: &FlintNDVec<$T>) -> (Shape, Vec<(u64, u64)>) {
                    (x.shape(), x.view().elements().map(bits).collect())
                }

                /// Without the processor's FMA the result must have the same bits.
                fn dot(pairs: &Pairs) -> Flint<$T> {
                    let (a, b): (Vec<_>, Vec<_>) = pairs.iter().copied().unzip();
                    let (a, b) = (vec(&a, &[a.len()]), vec(&b, &[b.len()]));
                    let result = a.dot(&b).unwrap();
                    if !pairs.is_empty() {
                        let (a, b) = (a.view().as_flat().unwrap(), b.view().as_flat().unwrap());
                        assert_eq!(bits(result), bits(Dot { a, b }.run()));
                    }
                    result
                }

                fn matmul(a: &impl FlintND<$T>, b: &impl FlintND<$T>) -> FlintNDVec<$T> {
                    let result = a.matmul(b).unwrap();
                    if result.size() > 0 && a.size() > 0 {
                        let slow = prepare(a.view(), b.view()).unwrap().run();
                        assert_eq!(all_bits(&result), all_bits(&slow));
                    }
                    result
                }

                /// The pair of bounds with the smallest product, both as f64. The upper
                /// bound is that of the negated products.
                fn smallest_pair(a: Flint<$T>, b: Flint<$T>, sign: f64) -> (f64, f64) {
                    let ends = |x: Flint<$T>| [f64::from(x.lb), f64::from(x.ub)];
                    let all = ends(a).map(|a| ends(b).map(|b| (sign * a, b)));
                    let all = all.into_iter().flatten();
                    let smaller = |(a, b): (f64, f64), (c, d): (f64, f64)| {
                        // rounding keeps the order, so only ties need more
                        if a * b != c * d {
                            return if a * b < c * d { (a, b) } else { (c, d) };
                        }
                        let mut difference = Exact::of_products([(a, b)]);
                        difference.add_product(-c, d);
                        if difference.sign() <= 0 {
                            (a, b)
                        } else {
                            (c, d)
                        }
                    };
                    all.reduce(smaller).unwrap()
                }

                /// Checks one bound, negated if it is the upper: not above the exact
                /// result, and not further from it than `notes/summation.md` says.
                fn check_bound(pairs: &[(f64, f64)], bound: f64, what: &str) {
                    let exact = Exact::of_products(pairs.iter().copied());
                    let off = exact.minus(bound);
                    assert!(off.sign() >= 0, "{what}: {bound} is too far inside");
                    let (n, u) = (pairs.len() as f64 + 8.0, 2f64.powi(-53));
                    let size = exact.size() as $T;
                    let ulp = f64::from(size.nu() - size);
                    let sizes: f64 = pairs.iter().map(|(x, y)| (x * y).abs()).sum();
                    let limit = 3.0 * ulp + 8.0 * n * n * u * u * sizes + 4.0 * n * 5e-324;
                    let off = off.size();
                    assert!(off <= limit, "{what}: {off:e} off, more than {limit:e}");
                }

                fn check(pairs: &Pairs, result: Flint<$T>, what: &str) {
                    if pairs.is_empty() {
                        assert_eq!((0, 0), bits(result), "{what}");
                        return;
                    }
                    for (sign, bound) in [(1.0, result.lb), (-1.0, -result.ub)] {
                        let pairs = pairs.iter().map(|&(a, b)| smallest_pair(a, b, sign));
                        check_bound(&pairs.collect::<Vec<_>>(), bound.into(), what);
                    }
                }

                const KINDS: usize = 10;

                /// Pairs whose products are hard to add up, of the kind `kind`.
                fn pairs(kind: usize, n: usize, random: &mut Random) -> Pairs {
                    let two: $T = 2.0;
                    // the square root of the smallest float, about
                    let small = two.powi(($T::MIN_EXP - $T::MANTISSA_DIGITS as i32) / 2);
                    let mut one = |i: usize| {
                        let unit = random.unit() as $T;
                        let signed = 2.0 * unit - 1.0;
                        let size = two.powi(random.below(50) as i32 - 25);
                        match kind {
                            0 => exactly(unit),
                            1 => exactly(signed),
                            2 => exactly(signed * size),
                            3 => Flint::from(signed),
                            // often contains 0
                            4 => Flint {
                                lb: signed - unit,
                                ub: signed + 0.5 * unit,
                            },
                            // few bits differ, so that rounded products are often the same
                            5 => {
                                let near = |k: usize| 1.0 + k as $T * $T::EPSILON;
                                let sign = if signed < 0.0 { -1.0 } else { 1.0 };
                                let (a, b) = (near(random.below(4)), near(random.below(4)));
                                let (a, b) = (sign * a, -b);
                                Flint {
                                    lb: a.min(b),
                                    ub: a.max(b),
                                }
                            }
                            // products near the smallest floats
                            6 => exactly(signed * small),
                            7 => Flint {
                                lb: signed * small,
                                ub: (signed + unit) * small * size,
                            },
                            // the same, after a large product whose loss is large too
                            8 if i < 2 => exactly(1.0 + unit),
                            8 => exactly(signed * small * two.powi(random.below(40) as i32)),
                            _ => exactly(signed * two.powi(2 * random.below(28) as i32)),
                        }
                    };
                    let mut pairs: Pairs = (0..n).map(|i| (one(i), one(i))).collect();
                    if kind == 9 {
                        // cancels almost completely: each product once more, negated
                        for i in 0..n / 2 {
                            pairs[n - 1 - i] = (pairs[i].1, -pairs[i].0);
                        }
                    }
                    pairs
                }

                #[test]
                fn test_dot_contains_the_exact_result_and_is_narrow() {
                    let mut random = Random(1);
                    for n in (0..34).chain([1; 40]).chain([2; 40]).chain([100, 1000]) {
                        for kind in 0..KINDS {
                            let pairs = pairs(kind, n, &mut random);
                            check(&pairs, dot(&pairs), &format!("{n} of kind {kind}"));
                        }
                    }
                }

                #[test]
                fn test_dot_of_many() {
                    let mut random = Random(2);
                    for kind in [0, 1, 3, 4, 9] {
                        let pairs = pairs(kind, 100_000, &mut random);
                        check(&pairs, dot(&pairs), &format!("kind {kind}"));
                    }
                }

                /// `[-1, 1] * [-1 - e, 1]` and its like: every sign of both factors.
                #[test]
                fn test_every_combination_of_signs() {
                    let ends = [-2.0, -1.0 - $T::EPSILON, -1.0, 0.0, TINY, 1.0, 3.0];
                    let mut flints = Vec::new();
                    for (i, &lb) in ends.iter().enumerate() {
                        flints.extend(ends[i..].iter().map(|&ub| Flint { lb, ub }));
                    }
                    for &a in &flints {
                        for &b in &flints {
                            for n in [1, 3, 9] {
                                check(&vec![(a, b); n], dot(&vec![(a, b); n]), "signs");
                            }
                        }
                    }
                }

                /// With infinity, overflow and NaN: a bound is that of `*` and `+` if the
                /// sum of the rounded products isn't finite, and otherwise stays narrow.
                #[test]
                fn test_special_bounds() {
                    let max = $T::MAX;
                    let all = [
                        exactly(0.0),
                        exactly(1.0),
                        exactly(-2.0),
                        exactly(max),
                        exactly(-max / 2.0),
                        Flint { lb: -INF, ub: INF },
                        Flint { lb: max, ub: INF },
                        Flint { lb: -INF, ub: -1.0 },
                        Flint { lb: 0.0, ub: INF },
                        Flint { lb: 0.0, ub: 1.0 },
                        Flint { lb: -1.0, ub: max },
                        exactly(TINY),
                        exactly($T::NAN),
                    ];
                    let mut random = Random(3);
                    let (mut plain_ones, mut narrow_ones) = (0, 0);
                    for turn in 0..20_000 {
                        // NaN in only some of them
                        let count = all.len() - usize::from(turn % 8 != 0);
                        let n = 1 + random.below(8);
                        let mut one = |i| match i {
                            0..4 => all[random.below(count)],
                            _ => exactly(1.0),
                        };
                        let pairs: Pairs = (0..n).map(|i| (one(i), one(i))).collect();
                        let result = dot(&pairs);
                        let products = pairs.iter().map(|&(a, b)| a * b);
                        let plain = products.reduce(|a, b| a + b).unwrap();
                        let what = format!("{pairs:?}: {result:?}");
                        if pairs.iter().any(|(a, b)| a.is_nan() || b.is_nan()) {
                            assert!(result.lb.is_nan() && result.ub.is_nan(), "{what}");
                            continue;
                        }
                        assert!(result.lb < INF && result.ub > -INF, "{what}");
                        let bounds = [(1.0, result.lb, plain.lb), (-1.0, -result.ub, -plain.ub)];
                        for (sign, bound, plain) in bounds {
                            let smallest = pairs.iter().map(|&(a, b)| {
                                let ends = |x: Flint<$T>| [f64::from(x.lb), f64::from(x.ub)];
                                let all = ends(a).map(|a| ends(b).map(|b| sign * a * b));
                                let all = all.into_iter().flatten();
                                // all NaN only for [-inf, inf] * 0
                                all.reduce(f64::min).unwrap()
                            });
                            let smallest: Vec<_> = smallest.collect();
                            let mut sum = 0.0;
                            let is_finite = smallest.iter().all(|x| {
                                sum += x;
                                sum.is_finite()
                            });
                            if !is_finite {
                                assert_eq!(plain.to_bits(), bound.to_bits(), "{what}");
                                plain_ones += 1;
                            } else if bound != -INF {
                                // these products are exact, or too small to matter
                                if sum.abs() > f64::from(max) {
                                    // only f32: finite as f64
                                    assert!(sum > 0.0 && bound == max, "{what}");
                                    continue;
                                }
                                let pairs: Vec<_> = smallest.iter().map(|&x| (x, 1.0)).collect();
                                check_bound(&pairs, bound.into(), &what);
                                narrow_ones += 1;
                            }
                        }
                    }
                    assert!(plain_ones > 5000 && narrow_ones > 1000);
                }

                /// The pairs that a matrix product adds up for each element, by numpy's
                /// rule, picked out one by one.
                fn check_matmul(a: FlintNDView<'_, $T>, b: FlintNDView<'_, $T>) {
                    let result = matmul(&a, &b);
                    let (dims_a, dims_b) = (a.shape().dims().to_vec(), b.shape().dims().to_vec());
                    let what = format!("{dims_a:?} @ {dims_b:?}");
                    let len = *dims_a.last().unwrap();
                    let is_row = dims_a.len() == 1;
                    let is_column = dims_b.len() == 1;
                    let mut count = 0;
                    for index in indices(result.shape().dims()) {
                        let mut stack = index.clone();
                        let column = if is_column { None } else { stack.pop() };
                        let row = if is_row { None } else { stack.pop() };
                        // the last axes of the stack, and 0 where the length is 1
                        let place = |dims: &[usize]| -> Vec<usize> {
                            let dims = &dims[..dims.len().saturating_sub(2)];
                            let index = &stack[stack.len() - dims.len()..];
                            let index = index.iter().zip(dims);
                            index
                                .map(|(&i, &dim)| if dim == 1 { 0 } else { i })
                                .collect()
                        };
                        let pairs = (0..len).map(|k| {
                            let (mut i, mut j) = (place(&dims_a), place(&dims_b));
                            i.extend(row);
                            i.push(k);
                            j.push(k);
                            j.extend(column);
                            (a.get(&i).unwrap(), b.get(&j).unwrap())
                        });
                        let element = result.get(&index).unwrap();
                        check(&pairs.collect(), element, &what);
                        count += 1;
                    }
                    assert_eq!(count, result.size());
                }

                fn random_array(shape: &[usize], random: &mut Random) -> FlintNDVec<$T> {
                    let kind = random.below(KINDS);
                    let pairs = pairs(kind, shape.iter().product(), random);
                    vec(&pairs.iter().map(|x| x.0).collect::<Vec<_>>(), shape)
                }

                #[test]
                fn test_matmul_of_random_shapes() {
                    let mut random = Random(4);
                    for turn in 0..1500 {
                        let (ndim_a, ndim_b) = (1 + turn % 4, 1 + turn / 4 % 4);
                        let mut stack = [0; 2].map(|_| 1 + random.below(3));
                        if random.below(20) == 0 {
                            stack[random.below(2)] = 0;
                        }
                        // lengths of 0 seldom, and of 1 often
                        let mut length = || [0, 1, 1, 2, 3, 3, 4, 7, 9, 10][random.below(10)];
                        let (rows, len, columns) = (length(), length(), length());
                        let mut dims = |ndim: usize, end: [usize; 2], is_right: bool| {
                            if ndim == 1 {
                                return vec![end[usize::from(!is_right)]];
                            }
                            let mut dims = stack[4 - ndim..].to_vec();
                            for dim in &mut dims {
                                if random.below(3) == 0 {
                                    *dim = 1;
                                }
                            }
                            dims.extend(end);
                            dims
                        };
                        let a = dims(ndim_a, [rows, len], false);
                        let b = dims(ndim_b, [len, columns], true);
                        let (a, b) = (random_array(&a, &mut random), random_array(&b, &mut random));
                        check_matmul(a.view(), b.view());
                    }
                }

                /// Long enough for both ways to calculate the last columns.
                #[test]
                fn test_matmul_of_larger_matrices() {
                    let mut random = Random(5);
                    for (rows, len, columns) in [(3, 100, 11), (2, 100, 1), (2, 33, 15), (1, 9, 16)]
                    {
                        assert!(len != 100 || one_by_one(columns % 8, len));
                        let a = random_array(&[rows, len], &mut random);
                        let b = random_array(&[len, columns], &mut random);
                        check_matmul(a.view(), b.view());
                    }
                }

                #[test]
                fn test_matmul_with_eight_dimensions() {
                    let mut random = Random(6);
                    let a = random_array(&[2, 1, 1, 2, 1, 1, 3, 2], &mut random);
                    let b = random_array(&[2, 1, 1, 3, 1, 2, 4], &mut random);
                    let shape = a.shape().matmul(b.shape()).unwrap();
                    assert_eq!([2, 2, 1, 2, 3, 1, 3, 4], shape.dims());
                    check_matmul(a.view(), b.view());
                }

                /// Any view gives the same bits as its copy.
                #[test]
                fn test_layouts_do_not_matter() {
                    let mut random = Random(7);
                    let every_second = AxisIndex::Slice {
                        start: 1,
                        step: 2,
                        len: 4,
                    };
                    let backward = AxisIndex::Slice {
                        start: 7,
                        step: -1,
                        len: 4,
                    };
                    let index = [AxisIndex::All, every_second, backward];
                    for _ in 0..20 {
                        let a = random_array(&[2, 9, 9], &mut random);
                        let b = random_array(&[9, 9, 2], &mut random);
                        let a = a.view().slice(&index).unwrap();
                        let b = b.view().transpose().slice(&index).unwrap();
                        let column = b.slice(&[AxisIndex::At(1), AxisIndex::At(2)]).unwrap();
                        let one = a.slice(&[AxisIndex::At(0); 2]).unwrap();
                        let repeated = column.broadcast_to(&[2, 4, 4]).unwrap();
                        for (a, b) in [
                            (a, b),
                            (b, a),
                            (a, column),
                            (column, b),
                            (repeated, a),
                            (a, repeated),
                        ] {
                            let copies = matmul(&a.to_nd_vec(), &b.to_nd_vec());
                            assert_eq!(all_bits(&copies), all_bits(&matmul(&a, &b)));
                            check_matmul(a, b);
                        }
                        let copies = one.to_nd_vec().dot(&column.to_nd_vec()).unwrap();
                        assert_eq!(bits(copies), bits(one.dot(&column).unwrap()));
                    }
                }

                #[test]
                fn test_shapes_that_do_not_fit() {
                    let array = |dims: &[usize]| {
                        let one = vec(&[exactly(1.0)], &[]);
                        one.view()
                            .broadcast_to(dims)
                            .map(|view| view.to_nd_vec())
                            .unwrap()
                    };
                    for (a, b) in [
                        (&[][..], &[][..]),
                        (&[], &[1]),
                        (&[1], &[]),
                        (&[2], &[3]),
                        (&[1], &[3]),
                        (&[2, 3], &[2, 3]),
                        (&[2, 3], &[2]),
                        (&[2], &[3, 2]),
                        (&[0], &[1]),
                        (&[2, 3, 3], &[3, 3, 3]),
                    ] {
                        assert!(array(a).matmul(&array(b)).is_none(), "{a:?} {b:?}");
                    }
                    for (a, b) in [
                        (&[2][..], &[3][..]),
                        (&[], &[]),
                        (&[1, 2], &[2]),
                        (&[2], &[2, 1]),
                    ] {
                        assert!(array(a).dot(&array(b)).is_none(), "{a:?} {b:?}");
                    }
                    // too big for a shape
                    let long = 1 << 40;
                    let one = vec(&[exactly(1.0)], &[1, 1]);
                    let column = one.view().broadcast_to(&[long, 1]).unwrap();
                    assert!(column.matmul(&column.transpose()).is_none());
                }
            }
        };
    }

    /// For `cargo test --release -- --ignored time_without`: ns for each product.
    #[test]
    #[ignore = "measures time"]
    fn time_without_the_processors_fma() {
        let mut random = Random(8);
        let mut x = || {
            (0..1000)
                .map(|_| 2.0 * random.unit() - 1.0)
                .collect::<Vec<f64>>()
        };
        let (a, b) = (x(), x());
        let dot = || Dot {
            a: FlintView { lb: &a, ub: &a },
            b: FlintView { lb: &b, ub: &b },
        };
        for (name, f) in [
            (
                "this processor",
                (|dot| run(dot)) as fn(Dot<'_, f64>) -> Flint<f64>,
            ),
            ("without FMA", |dot| dot.run()),
        ] {
            let time = |_| {
                let start = std::time::Instant::now();
                for _ in 0..1000 {
                    std::hint::black_box(f(dot()));
                }
                start.elapsed().as_secs_f64() * 1e3
            };
            println!(
                "{name}: {:.1} ns",
                (0..10).map(time).fold(f64::INFINITY, f64::min)
            );
        }
    }

    product_tests!(f32_tests, f32);
    product_tests!(f64_tests, f64);

    #[test]
    fn test_shape_of_a_matrix_product() {
        let shape = |dims: &[usize]| Shape::new(dims).unwrap();
        for (a, b, result) in [
            (&[3][..], &[3][..], &[][..]),
            (&[2, 3], &[3], &[2]),
            (&[3], &[3, 4], &[4]),
            (&[2, 3], &[3, 4], &[2, 4]),
            (&[5, 2, 3], &[3, 4], &[5, 2, 4]),
            (&[5, 1, 2, 3], &[6, 3, 4], &[5, 6, 2, 4]),
            (&[5, 2, 3], &[3], &[5, 2]),
            (&[3], &[5, 3, 4], &[5, 4]),
            (&[2, 0], &[0, 4], &[2, 4]),
        ] {
            assert_eq!(shape(a).matmul(shape(b)), Some(shape(result)));
        }
    }
}
