//! Reductions: `sum`, `prod`, `mean`, `min` and `max`, over all elements or
//! along some axes.
//!
//! The methods themselves are in the trait [`FlintND`](super::FlintND).
//!
//! # How a sum stays narrow
//!
//! `+` rounds each bound outward, so a million of them widen a sum by a million
//! ULP. [`Tracked`] rounds outward too, but only where it hardly shows. For the
//! lower bounds `x`:
//!
//! ```text
//! s, e = two_sum(s, x)   s is rounded to nearest, e is exactly what that lost
//! E = nd(E + e)          rounded down: never above the exact sum of the e
//! ```
//!
//! No `two_sum` loses anything, so the exact sum is `s` plus all the `e`, and
//! `nd(s + E)` can't be above it. The `e` are about 1e16 times smaller than the
//! sum, and so are the ULPs by which adding them up is off. The whole argument, and
//! where it stops working, is in `notes/summation.md`.

use std::simd::prelude::*;
use std::simd::{Select, SimdElement};

use num_traits::Float;

use super::shape::{Layout, Split};
use super::{FlintND, FlintNDVec, FlintNDView, Shape};
use crate::next_up_down::NextUpDown;
use crate::{Flint, FlintArray, FlintVec, FlintView};

/// Elements that are reduced side by side.
const LANES: usize = 8;

/// The number of elements that are copied at a time, if they are not contiguous.
const BLOCK: usize = 1024;

/// The number of results that are calculated side by side, a multiple of
/// [`LANES`]. Their accumulators fit into the processor's fastest cache.
const COLUMNS: usize = 256;

// -----------------------------------------------------------------------
// Numbers
// -----------------------------------------------------------------------

/// The float types whose arrays can be reduced: `f32` and `f64`.
pub trait Reducible: Float + NextUpDown + SimdElement {
    /// Exactly the same numbers as `f64`.
    #[doc(hidden)]
    fn widen<const N: usize>(x: [Self; N]) -> Simd<f64, N>;

    /// A number below `x`, or equal to it if both are infinite.
    #[doc(hidden)]
    fn below(x: f64) -> Self;

    #[doc(hidden)]
    fn mul_lanes<const N: usize>(
        a: FlintArray<Self, N>,
        b: FlintArray<Self, N>,
    ) -> FlintArray<Self, N>;

    /// The smaller of each pair, or NaN if either is NaN.
    #[doc(hidden)]
    fn min_lanes<const N: usize>(a: [Self; N], b: [Self; N]) -> [Self; N];
}

macro_rules! impl_reducible {
    ($T:ident, $below:expr) => {
        impl Reducible for $T {
            #[inline(always)]
            fn widen<const N: usize>(x: [$T; N]) -> Simd<f64, N> {
                Simd::from_array(x).cast()
            }

            #[inline(always)]
            fn below(x: f64) -> $T {
                $below(x.nd())
            }

            #[inline(always)]
            fn mul_lanes<const N: usize>(
                a: FlintArray<$T, N>,
                b: FlintArray<$T, N>,
            ) -> FlintArray<$T, N> {
                a * b
            }

            #[inline(always)]
            fn min_lanes<const N: usize>(a: [$T; N], b: [$T; N]) -> [$T; N] {
                let (a, b) = (Simd::from_array(a), Simd::from_array(b));
                // a NaN in `a` stays, because no comparison with it is true
                (b.simd_lt(a) | b.is_nan()).select(b, a).to_array()
            }
        }
    };
}

impl_reducible!(f32, |x: f64| (x as f32).nd());
impl_reducible!(f64, |x: f64| x);

// -----------------------------------------------------------------------
// Sums with their rounding errors
// -----------------------------------------------------------------------

/// `N` running sums, rounded to nearest, and what the rounding lost, rounded
/// down.
#[derive(Copy, Clone)]
struct Tracked<const N: usize> {
    sum: Simd<f64, N>,
    error: Simd<f64, N>,
}

impl<const N: usize> Tracked<N> {
    #[inline(always)]
    fn new(x: Simd<f64, N>) -> Self {
        Tracked {
            sum: x,
            error: Simd::splat(0.0),
        }
    }

    #[inline(always)]
    fn add(&mut self, x: Simd<f64, N>) {
        // Knuth's two_sum: `sum + lost` is exactly `self.sum + x`, whichever of the
        // two is larger. It only needs the operations in exactly this order.
        let sum = self.sum + x;
        let x_part = sum - self.sum;
        let sum_part = sum - x_part;
        let lost = (self.sum - sum_part) + (x - x_part);
        self.sum = sum;
        self.error = (self.error + lost).nd();
    }

    fn lane(&self, i: usize) -> Tracked<1> {
        Tracked {
            sum: Simd::splat(self.sum[i]),
            error: Simd::splat(self.error[i]),
        }
    }
}

impl Tracked<1> {
    fn join(&mut self, other: Self) {
        self.add(other.sum);
        self.error = (self.error + other.error).nd();
    }

    /// A number that is not above the exact sum, or `None` if something overflowed
    /// or was infinite or NaN, so that the errors mean nothing.
    fn below<T: Reducible>(self) -> Option<T> {
        // Overflow and infinity make `lost` NaN, never infinite, and NaN stays.
        let result = self.sum[0] + self.error[0];
        result.is_finite().then(|| T::below(result))
    }
}

// -----------------------------------------------------------------------
// The reductions
// -----------------------------------------------------------------------

/// How to reduce at least one element to one.
trait Reduction<T: Reducible> {
    /// `N` reductions side by side.
    type State<const N: usize>: Copy;

    fn start<const N: usize>(x: FlintArray<T, N>) -> Self::State<N>;

    fn add<const N: usize>(state: &mut Self::State<N>, x: FlintArray<T, N>);

    fn lane<const N: usize>(state: &Self::State<N>, i: usize) -> Self::State<1>;

    fn join(state: &mut Self::State<1>, other: Self::State<1>);

    /// The result. `elements` gives all the elements once more.
    fn finish<I: Iterator<Item = Flint<T>>>(
        state: Self::State<1>,
        elements: impl Fn() -> I,
    ) -> Flint<T>;
}

/// The sum, with tracked errors.
struct Sum;

/// The sums of the lower bounds, and of the negated upper bounds. Negating them
/// turns rounding up into rounding down.
#[derive(Copy, Clone)]
struct SumState<const N: usize> {
    lb: Tracked<N>,
    minus_ub: Tracked<N>,
}

impl<T: Reducible> Reduction<T> for Sum {
    type State<const N: usize> = SumState<N>;

    #[inline(always)]
    fn start<const N: usize>(x: FlintArray<T, N>) -> SumState<N> {
        SumState {
            lb: Tracked::new(T::widen(x.lb)),
            minus_ub: Tracked::new(-T::widen(x.ub)),
        }
    }

    #[inline(always)]
    fn add<const N: usize>(state: &mut SumState<N>, x: FlintArray<T, N>) {
        state.lb.add(T::widen(x.lb));
        state.minus_ub.add(-T::widen(x.ub));
    }

    fn lane<const N: usize>(state: &SumState<N>, i: usize) -> SumState<1> {
        SumState {
            lb: state.lb.lane(i),
            minus_ub: state.minus_ub.lane(i),
        }
    }

    fn join(state: &mut SumState<1>, other: SumState<1>) {
        state.lb.join(other.lb);
        state.minus_ub.join(other.minus_ub);
    }

    fn finish<I: Iterator<Item = Flint<T>>>(
        state: SumState<1>,
        elements: impl Fn() -> I,
    ) -> Flint<T> {
        // Plain interval addition is wider, but right for infinity and overflow. A
        // bound that doesn't need it stays narrow.
        let plain = |bound: fn(Flint<T>) -> T| {
            let bounds = elements().map(bound);
            bounds.reduce(|sum, x| (sum + x).nd()).unwrap_or(T::zero())
        };
        let lb = state.lb.below().unwrap_or_else(|| plain(|x| x.lb));
        let minus_ub = state.minus_ub.below().unwrap_or_else(|| plain(|x| -x.ub));
        Flint { lb, ub: -minus_ub }
    }
}

/// The product, with the multiplication of flints.
struct Product;

impl<T: Reducible> Reduction<T> for Product {
    type State<const N: usize> = FlintArray<T, N>;

    #[inline(always)]
    fn start<const N: usize>(x: FlintArray<T, N>) -> FlintArray<T, N> {
        x
    }

    #[inline(always)]
    fn add<const N: usize>(state: &mut FlintArray<T, N>, x: FlintArray<T, N>) {
        *state = T::mul_lanes(*state, x);
    }

    fn lane<const N: usize>(state: &FlintArray<T, N>, i: usize) -> FlintArray<T, 1> {
        lane(state, i)
    }

    fn join(state: &mut FlintArray<T, 1>, other: FlintArray<T, 1>) {
        *state = T::mul_lanes(*state, other);
    }

    fn finish<I: Iterator<Item = Flint<T>>>(
        state: FlintArray<T, 1>,
        _elements: impl Fn() -> I,
    ) -> Flint<T> {
        only(state)
    }
}

/// The minimum, or the maximum if `MAX`: the smallest or largest of each bound.
struct Extreme<const MAX: bool>;

/// The negated elements if `negate`, still with each bound in its own array.
#[inline(always)]
fn negated_if<T: Reducible, const N: usize>(negate: bool, x: FlintArray<T, N>) -> FlintArray<T, N> {
    if negate {
        FlintArray {
            lb: x.lb.map(|b| -b),
            ub: x.ub.map(|b| -b),
        }
    } else {
        x
    }
}

impl<T: Reducible, const MAX: bool> Reduction<T> for Extreme<MAX> {
    type State<const N: usize> = FlintArray<T, N>;

    #[inline(always)]
    fn start<const N: usize>(x: FlintArray<T, N>) -> FlintArray<T, N> {
        negated_if(MAX, x)
    }

    #[inline(always)]
    fn add<const N: usize>(state: &mut FlintArray<T, N>, x: FlintArray<T, N>) {
        let x = negated_if(MAX, x);
        state.lb = T::min_lanes(state.lb, x.lb);
        state.ub = T::min_lanes(state.ub, x.ub);
    }

    fn lane<const N: usize>(state: &FlintArray<T, N>, i: usize) -> FlintArray<T, 1> {
        lane(state, i)
    }

    fn join(state: &mut FlintArray<T, 1>, other: FlintArray<T, 1>) {
        state.lb = T::min_lanes(state.lb, other.lb);
        state.ub = T::min_lanes(state.ub, other.ub);
    }

    fn finish<I: Iterator<Item = Flint<T>>>(
        state: FlintArray<T, 1>,
        _elements: impl Fn() -> I,
    ) -> Flint<T> {
        only(negated_if(MAX, state))
    }
}

fn lane<T: Copy, const N: usize>(x: &FlintArray<T, N>, i: usize) -> FlintArray<T, 1> {
    FlintArray {
        lb: [x.lb[i]],
        ub: [x.ub[i]],
    }
}

fn only<T: Copy>(x: FlintArray<T, 1>) -> Flint<T> {
    Flint {
        lb: x.lb[0],
        ub: x.ub[0],
    }
}

// -----------------------------------------------------------------------
// Which elements go where
// -----------------------------------------------------------------------

/// The `N` elements from `start`. Past the end, 1 is used.
#[inline(always)]
fn load<T: Float, const N: usize>(x: &FlintView<'_, T>, start: usize) -> FlintArray<T, N> {
    let load = |x: &[T]| match x[start..].first_chunk() {
        Some(lanes) => *lanes,
        None => {
            let mut lanes = [T::one(); N];
            lanes[..x.len() - start].copy_from_slice(&x[start..]);
            lanes
        }
    };
    FlintArray {
        lb: load(x.lb),
        ub: load(x.ub),
    }
}

/// `f` with more and more elements of a view, at least one, in row-major order. All
/// parts but the last have a multiple of [`LANES`] elements. `copy` is used for
/// elements that aren't contiguous.
fn for_each_part<T: Copy>(
    view: FlintNDView<'_, T>,
    copy: &mut FlintVec<T>,
    mut f: impl FnMut(FlintView<'_, T>),
) {
    if let Some(flat) = view.as_flat() {
        return f(flat);
    }
    copy.lb.clear();
    copy.ub.clear();
    let mut rows = view.layout().rows();
    while let Some(start) = rows.starts.next() {
        rows.copy(view.lb(), start, &mut copy.lb);
        rows.copy(view.ub(), start, &mut copy.ub);
        if copy.lb.len() >= BLOCK {
            let whole = copy.lb.len() / LANES * LANES;
            f(FlintView {
                lb: &copy.lb[..whole],
                ub: &copy.ub[..whole],
            });
            copy.lb.drain(..whole);
            copy.ub.drain(..whole);
        }
    }
    if !copy.lb.is_empty() {
        f(FlintView {
            lb: &copy.lb,
            ub: &copy.ub,
        });
    }
}

/// Reduce a few elements, at least one, without lanes.
#[inline(always)]
fn one_by_one<T: Reducible, R: Reduction<T>>(
    mut elements: impl Iterator<Item = FlintArray<T, 1>>,
) -> R::State<1> {
    let mut state = R::start(elements.next().expect("there are elements"));
    elements.for_each(|x| R::add(&mut state, x));
    state
}

/// Reduce all the elements of a view, at least two, to one.
fn to_one<T: Reducible, R: Reduction<T>>(
    view: FlintNDView<'_, T>,
    copy: &mut FlintVec<T>,
) -> Flint<T> {
    if view.size() < 2 * LANES {
        let state = match view.as_flat() {
            Some(flat) => one_by_one::<T, R>((0..flat.lb.len()).map(|i| load(&flat, i))),
            None => one_by_one::<T, R>(view.elements().map(|x| FlintArray {
                lb: [x.lb],
                ub: [x.ub],
            })),
        };
        return R::finish(state, || view.elements());
    }
    // The lanes, and the elements that don't fill them. Which elements go where
    // depends on their number only, so a view gives the same bits as its copy.
    let mut lanes: Option<R::State<LANES>> = None;
    let mut rest: Option<R::State<1>> = None;
    for_each_part(view, copy, |part| {
        let whole = part.lb.len() / LANES * LANES;
        let mut start = 0;
        if whole > 0 {
            let mut state = lanes.unwrap_or_else(|| {
                start = LANES;
                R::start(load(&part, 0))
            });
            for i in (start..whole).step_by(LANES) {
                R::add(&mut state, load(&part, i));
            }
            lanes = Some(state);
        }
        for i in whole..part.lb.len() {
            match &mut rest {
                Some(state) => R::add(state, load(&part, i)),
                None => rest = Some(R::start(load(&part, i))),
            }
        }
    });
    let lanes = lanes.iter();
    let lanes = lanes.flat_map(|lanes| (0..LANES).map(|i| R::lane(lanes, i)));
    let state = lanes.chain(rest).reduce(|mut state, other| {
        R::join(&mut state, other);
        state
    });
    R::finish(state.expect("there are elements"), || view.elements())
}

/// Reduce along `reduced` for each element of a row of results, by adding up whole
/// rows. `row` is the first row, and must have one axis. `reduced` has at least two
/// elements.
fn to_row<T: Reducible, R: Reduction<T>>(
    row: FlintNDView<'_, T>,
    reduced: &Layout,
    copy: &mut FlintVec<T>,
    to: &mut FlintVec<T>,
) {
    let (len, stride) = (row.size(), row.strides()[0]);
    let mut states: Vec<R::State<LANES>> = Vec::with_capacity(len.min(COLUMNS).div_ceil(LANES));
    let column = |i: usize| reduced.at((row.offset() as isize + i as isize * stride) as usize);
    for start in (0..len).step_by(COLUMNS) {
        let width = COLUMNS.min(len - start);
        states.clear();
        for position in column(start).positions() {
            let part = if stride == 1 {
                let range = position..position + width;
                FlintView {
                    lb: &row.lb()[range.clone()],
                    ub: &row.ub()[range],
                }
            } else {
                copy.lb.clear();
                copy.ub.clear();
                let position = |i| (position as isize + i as isize * stride) as usize;
                copy.lb.extend((0..width).map(|i| row.lb()[position(i)]));
                copy.ub.extend((0..width).map(|i| row.ub()[position(i)]));
                FlintView {
                    lb: &copy.lb,
                    ub: &copy.ub,
                }
            };
            let columns = (0..width).step_by(LANES);
            if states.is_empty() {
                states.extend(columns.map(|i| R::start(load(&part, i))));
            } else {
                for (state, i) in states.iter_mut().zip(columns) {
                    R::add(state, load(&part, i));
                }
            }
        }
        for i in 0..width {
            let state = R::lane(&states[i / LANES], i % LANES);
            let elements = || row.with_layout(column(start + i)).elements();
            push(to, R::finish(state, elements));
        }
    }
}

fn push<T>(to: &mut FlintVec<T>, x: Flint<T>) {
    to.lb.push(x.lb);
    to.ub.push(x.ub);
}

/// Reduce all the elements. `None` if there are none.
fn reduce_all<T: Reducible, R: Reduction<T>>(view: FlintNDView<'_, T>) -> Option<Flint<T>> {
    match view.size() {
        0 => None,
        1 => view.elements().next(),
        _ => Some(to_one::<T, R>(view, &mut empty())),
    }
}

fn empty<T>() -> FlintVec<T> {
    FlintVec {
        lb: Vec::new(),
        ub: Vec::new(),
    }
}

/// Reduce along some axes. `None` if they aren't axes of the view, each at most
/// once. If they have no elements, every result is `none`. Without that it is `None`
/// again, as in numpy also if there are no results.
fn reduce_axes<T: Reducible, R: Reduction<T>>(
    view: FlintNDView<'_, T>,
    axes: &[usize],
    none: Option<Flint<T>>,
) -> Option<FlintNDVec<T>> {
    let shape = view.shape().reduced(axes, false)?;
    if count(view.shape(), axes)? == 0 {
        return FlintNDVec::full(none?, shape.dims());
    }
    let mut data = FlintVec {
        lb: Vec::with_capacity(shape.size()),
        ub: Vec::with_capacity(shape.size()),
    };
    if shape.size() == 0 {
        return Some(FlintNDVec { data, shape });
    }
    let Split {
        kept,
        reduced,
        last_is_reduced,
    } = view.layout().split(axes);
    match reduced.shape().size() {
        1 => data = view.to_nd_vec().data,
        // Elements that are next to each other are reduced to one, or belong to
        // results that are next to each other. The strides must not decide it, or a
        // view could give other bits than its copy.
        _ if last_is_reduced => {
            let mut copy = empty();
            for position in kept.positions() {
                let elements = view.with_layout(reduced.at(position));
                push(&mut data, to_one::<T, R>(elements, &mut copy));
            }
        }
        _ => {
            let mut copy = empty();
            let rows = kept.rows();
            for start in rows.starts {
                let row = Layout::row(start, rows.len, rows.stride);
                to_row::<T, R>(view.with_layout(row), &reduced, &mut copy, &mut data);
            }
        }
    }
    Some(FlintNDVec { data, shape })
}

/// The number of elements that `axes` reduce to one, or `None` if they are wrong.
fn count(shape: Shape, axes: &[usize]) -> Option<usize> {
    shape.reduced(axes, false)?;
    Some(axes.iter().map(|&axis| shape.dims()[axis]).product())
}

fn exactly<T: Float>(x: T) -> Flint<T> {
    Flint { lb: x, ub: x }
}

pub(super) fn sum<T: Reducible>(a: FlintNDView<'_, T>) -> Flint<T> {
    reduce_all::<T, Sum>(a).unwrap_or(exactly(T::zero()))
}

pub(super) fn sum_axes<T: Reducible>(
    a: FlintNDView<'_, T>,
    axes: &[usize],
) -> Option<FlintNDVec<T>> {
    reduce_axes::<T, Sum>(a, axes, Some(exactly(T::zero())))
}

pub(super) fn prod<T: Reducible>(a: FlintNDView<'_, T>) -> Flint<T> {
    reduce_all::<T, Product>(a).unwrap_or(exactly(T::one()))
}

pub(super) fn prod_axes<T: Reducible>(
    a: FlintNDView<'_, T>,
    axes: &[usize],
) -> Option<FlintNDVec<T>> {
    reduce_axes::<T, Product>(a, axes, Some(exactly(T::one())))
}

pub(super) fn mean<T: Reducible>(a: FlintNDView<'_, T>) -> Flint<T>
where
    Flint<T>: From<usize>,
{
    sum(a) / a.size()
}

pub(super) fn mean_axes<T: Reducible>(
    a: FlintNDView<'_, T>,
    axes: &[usize],
) -> Option<FlintNDVec<T>>
where
    Flint<T>: From<usize>,
{
    let count = Flint::from(count(a.shape(), axes)?);
    let mut means = sum_axes(a, axes)?;
    for (lb, ub) in means.data.lb.iter_mut().zip(&mut means.data.ub) {
        let mean = Flint { lb: *lb, ub: *ub } / count;
        (*lb, *ub) = (mean.lb, mean.ub);
    }
    Some(means)
}

/// The maximum if `MAX`, otherwise the minimum.
pub(super) fn extreme<T: Reducible, const MAX: bool>(a: FlintNDView<'_, T>) -> Option<Flint<T>> {
    reduce_all::<T, Extreme<MAX>>(a)
}

/// The maxima if `MAX`, otherwise the minima.
pub(super) fn extreme_axes<T: Reducible, const MAX: bool>(
    a: FlintNDView<'_, T>,
    axes: &[usize],
) -> Option<FlintNDVec<T>> {
    reduce_axes::<T, Extreme<MAX>>(a, axes, None)
}

#[cfg(test)]
mod test {
    use std::collections::HashMap;

    use super::super::AxisIndex;
    use super::super::shape::test_broadcast::indices;
    use super::*;

    /// An exact sum of f64, as a binary number with 32 bits per limb, the first
    /// worth 2^-1074.
    #[derive(Clone)]
    struct Exact([i64; 70]);

    impl Exact {
        fn new() -> Self {
            Exact([0; 70])
        }

        /// Add `x` once, or subtract it if `sign` is -1. At most 2^30 times.
        fn add(&mut self, x: f64, sign: i64) {
            assert!(x.is_finite());
            let bits = x.to_bits();
            let sign = if x < 0.0 { -sign } else { sign };
            let fraction = bits & ((1 << 52) - 1);
            let (mantissa, shift) = match (bits >> 52) & 0x7ff {
                0 => (fraction, 0),
                exponent => (fraction | (1 << 52), exponent as usize - 1),
            };
            let shifted = u128::from(mantissa) << (shift % 32);
            for k in 0..3 {
                let limb = (shifted >> (32 * k)) as u32;
                self.0[shift / 32 + k] += sign * i64::from(limb);
            }
        }

        fn of(x: impl IntoIterator<Item = f64>) -> Self {
            let mut sum = Self::new();
            x.into_iter().for_each(|x| sum.add(x, 1));
            sum
        }

        /// Carry, so that all limbs but the last are from 0 to 2^32 - 1.
        fn carried(&self) -> [i64; 70] {
            let mut limbs = self.0;
            for k in 0..69 {
                limbs[k + 1] += limbs[k] >> 32;
                limbs[k] &= 0xffff_ffff;
            }
            limbs
        }

        /// -1, 0 or 1.
        fn sign(&self) -> i64 {
            let limbs = self.carried();
            match limbs[69] {
                0 => i64::from(limbs.iter().any(|&limb| limb != 0)),
                last => last.signum(),
            }
        }

        fn minus(&self, x: f64) -> Self {
            let mut result = self.clone();
            result.add(x, -1);
            result
        }

        /// The size of the sum, to a relative accuracy of about 1e-9 or better.
        fn size(&self) -> f64 {
            let mut positive = self.clone();
            if self.sign() < 0 {
                positive.0.iter_mut().for_each(|limb| *limb = -*limb);
            }
            let limbs = positive.carried();
            let Some(top) = limbs.iter().rposition(|&limb| limb != 0) else {
                return 0.0;
            };
            (top.saturating_sub(2)..=top)
                .map(|k| {
                    let half = 2f64.powi(16 * k as i32 - 537);
                    limbs[k] as f64 * half * half
                })
                .sum()
        }
    }

    #[test]
    fn test_exact_sums_are_exact() {
        let sum = Exact::of([1e300, 1.0, -1e300, 5e-324]);
        assert_eq!(1, sum.minus(1.0).sign());
        assert_eq!(0, sum.minus(1.0).minus(5e-324).sign());
        assert_eq!(-1, sum.minus(1.0 + f64::EPSILON).sign());
        for x in [5e-324, 1e-310, 0.1, 3.0, f64::MAX] {
            assert!((Exact::of([-x]).size() / x - 1.0).abs() < 1e-8, "{x}");
        }
    }

    /// xorshift64
    struct Random(u64);

    impl Random {
        fn bits(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// From 0 to 1.
        fn unit(&mut self) -> f64 {
            (self.bits() >> 11) as f64 * 2f64.powi(-53)
        }
    }

    macro_rules! reduction_tests {
        ($module:ident, $T:ident) => {
            mod $module {
                use super::*;

                const INF: $T = $T::INFINITY;

                fn vec(flints: &[Flint<$T>], shape: &[usize]) -> FlintNDVec<$T> {
                    FlintNDVec::from_values(flints, shape).unwrap()
                }

                fn exact(x: &[$T]) -> FlintNDVec<$T> {
                    FlintNDVec::from_bounds(x.to_vec(), x.to_vec(), &[x.len()]).unwrap()
                }

                fn bits(x: Flint<$T>) -> (u64, u64) {
                    // different numbers have different bits as f64 too
                    (f64::from(x.lb).to_bits(), f64::from(x.ub).to_bits())
                }

                fn all_bits(x: &FlintNDVec<$T>) -> Vec<(u64, u64)> {
                    x.view().elements().map(bits).collect()
                }

                /// Checks one bound, negated if it is the upper: not above the exact
                /// sum, and not further from it than `notes/summation.md` says.
                fn check_bound(x: &[f64], bound: f64, what: &str) {
                    let exact = Exact::of(x.iter().copied());
                    let off = exact.minus(bound);
                    assert!(off.sign() >= 0, "{what}: {bound} is too far inside");
                    let (n, u) = (x.len() as f64, 2f64.powi(-53));
                    let size = exact.size() as $T;
                    let ulp = f64::from(size.nu() - size);
                    let sizes: f64 = x.iter().map(|x| x.abs()).sum();
                    let limit = 3.0 * ulp + 4.0 * n * n * u * u * sizes + 2.0 * n * 5e-324;
                    let off = off.size();
                    assert!(off <= limit, "{what}: {off:e} off, more than {limit:e}");
                }

                fn check_sum(elements: &[Flint<$T>], sum: Flint<$T>, what: &str) {
                    let lb: Vec<_> = elements.iter().map(|x| f64::from(x.lb)).collect();
                    let minus_ub: Vec<_> = elements.iter().map(|x| -f64::from(x.ub)).collect();
                    check_bound(&lb, sum.lb.into(), what);
                    check_bound(&minus_ub, (-sum.ub).into(), what);
                }

                /// Numbers that are hard to add up, of the kind `kind`.
                fn numbers(kind: usize, n: usize, random: &mut Random) -> Vec<Flint<$T>> {
                    let tiny = $T::from_bits(1);
                    let mut x: Vec<Flint<$T>> = (0..n)
                        .map(|i| {
                            let one = random.unit() as $T;
                            let signed = 2.0 * one - 1.0;
                            let power = (random.bits() % 60) as i32 - 30;
                            match kind {
                                0 => exactly(one),
                                1 => exactly(signed),
                                2 => exactly(signed * (2.0 as $T).powi(power)),
                                // cancels almost completely
                                3 if i % 2 == 0 => exactly(one * 1e10 + tiny),
                                3 => exactly(-1e10 / 3.0),
                                4 => exactly(tiny * (random.bits() % 1000) as $T),
                                5 => exactly(-tiny * (random.bits() % 3) as $T),
                                6 => Flint::from(signed),
                                _ => Flint {
                                    lb: signed - one,
                                    ub: signed + one * one,
                                },
                            }
                        })
                        .collect();
                    if kind == 3 {
                        // each number once more, negated, in another order
                        let half = n / 2;
                        for i in 0..half {
                            x[n - 1 - i] = -x[i];
                        }
                    }
                    x
                }

                const KINDS: usize = 8;

                #[test]
                fn test_sum_contains_the_exact_sum_and_is_narrow() {
                    let mut random = Random(1);
                    for n in (0..100).chain([1000, 1024, 1033]) {
                        for kind in 0..KINDS {
                            let x = numbers(kind, n, &mut random);
                            let what = format!("{n} numbers of kind {kind}");
                            check_sum(&x, vec(&x, &[n]).sum(), &what);
                        }
                    }
                }

                /// 100 times the sum of the errors is rounded to nearest, and each time
                /// upward. Without rounding it down the lower bound would be too high.
                #[test]
                fn test_errors_are_rounded_in_the_safe_direction() {
                    let big = (2.0 as $T).powi(54);
                    let small = 1.5 * (2.0 as $T).powi(-53);
                    let mut x = vec![big, 1.0];
                    x.extend([small; 100]);
                    x.push(-big);
                    for sign in [1.0, -1.0] {
                        // each number twice in a row for two columns, or once for each lane
                        for copies in [2, LANES] {
                            let all: Vec<_> = x
                                .iter()
                                .flat_map(|&x| vec![exactly(sign * x); copies])
                                .collect();
                            let a = vec(&all, &[x.len(), copies]);
                            check_sum(&all, a.sum(), "all");
                            let x = &all.iter().copied().step_by(copies).collect::<Vec<_>>();
                            let sums = a.sum_axes(&[0]).unwrap();
                            sums.view()
                                .elements()
                                .for_each(|sum| check_sum(x, sum, "column"));
                        }
                    }
                }

                #[test]
                fn test_sum_of_a_million() {
                    let mut random = Random(2);
                    for kind in [0, 1, 3, 7] {
                        let x = numbers(kind, 1_000_000, &mut random);
                        check_sum(&x, vec(&x, &[x.len()]).sum(), &format!("kind {kind}"));
                    }
                }

                #[test]
                fn test_sum_of_columns_contains_the_exact_sums() {
                    let mut random = Random(3);
                    for (n, columns) in [(2, 300), (100, 3), (1000, 9)] {
                        for kind in 0..KINDS {
                            let x = numbers(kind, n * columns, &mut random);
                            let sums = vec(&x, &[n, columns]).sum_axes(&[0]).unwrap();
                            for column in 0..columns {
                                let x: Vec<_> =
                                    x.iter().skip(column).step_by(columns).copied().collect();
                                let what = format!("column {column} of kind {kind}");
                                check_sum(&x, sums.get(&[column]).unwrap(), &what);
                            }
                        }
                    }
                }

                #[test]
                fn test_none_and_one() {
                    let none = exact(&[]);
                    assert_eq!((0, 0), bits(none.sum()));
                    assert_eq!(bits(exactly(1.0)), bits(none.prod()));
                    assert_eq!(bits(Flint { lb: -INF, ub: INF }), bits(none.mean()));
                    assert!(none.min().is_none() && none.max().is_none());
                    let one = Flint { lb: 0.1, ub: 0.3 };
                    let array = vec(&[one], &[1, 1]);
                    for result in [array.sum(), array.prod()] {
                        assert_eq!(bits(one), bits(result));
                    }
                    assert_eq!(bits(one), bits(array.min().unwrap()));
                    assert_eq!(bits(one), bits(array.max().unwrap()));
                    assert_eq!(bits(one / 1), bits(array.mean()));
                }

                /// Overflow and infinity: `[inf, inf]` never comes out, and the answer
                /// is inside.
                #[test]
                fn test_sum_that_overflows() {
                    let max = $T::MAX;
                    let half = max / 2.0;
                    for n in [2, 3, 5, 17, 100] {
                        let sum = exact(&vec![max; n]).sum();
                        assert_eq!((max, INF), (sum.lb, sum.ub));
                        let sum = exact(&vec![-max; n]).sum();
                        assert_eq!((-INF, -max), (sum.lb, sum.ub));

                        // only partial sums overflow, whatever the order
                        let mut x = vec![max; n];
                        x.extend(vec![-max; n]);
                        x.push(1.0);
                        for turn in 0..x.len() {
                            x.rotate_left(1);
                            let sum = exact(&x).sum();
                            assert!(sum.lb <= 1.0 && 1.0 <= sum.ub, "{n}, {turn}: {sum:?}");
                            assert!(sum.lb != INF && sum.ub != -INF);
                        }
                        // the largest numbers with small ones that are lost or not
                        for small in [1.0, half * $T::EPSILON, max * $T::EPSILON] {
                            for (a, b) in [(max, -small), (max, small), (-max, small)] {
                                let mut x = vec![b; n];
                                x[0] = a;
                                let sum = exact(&x).sum();
                                let exact = Exact::of(x.iter().map(|&x| f64::from(x)));
                                if sum.lb != -INF {
                                    assert!(exact.minus(sum.lb.into()).sign() >= 0);
                                }
                                if sum.ub != INF {
                                    assert!(exact.minus(sum.ub.into()).sign() <= 0);
                                }
                                assert!(sum.lb != INF && sum.ub != -INF);
                                assert!(!sum.is_nan());
                            }
                        }
                    }
                }

                #[test]
                fn test_sum_with_infinite_bounds() {
                    let big = Flint {
                        lb: $T::MAX,
                        ub: INF,
                    };
                    let everything = Flint { lb: -INF, ub: INF };
                    let above = Flint { lb: 1.0, ub: INF };
                    let two = exactly(2.0 as $T);
                    for n in [1, 2, 20] {
                        for position in [0, n / 2, n] {
                            let sum = |x| {
                                let mut all = vec![two; n];
                                all.insert(position, x);
                                vec(&all, &[n + 1]).sum()
                            };
                            assert_eq!(bits(everything), bits(sum(everything)));
                            let result = sum(big);
                            assert_eq!(INF, result.ub);
                            assert!(result.lb <= $T::MAX && result.lb >= $T::MAX / 2.0);
                            // the finite bound stays narrow
                            let (result, right) = (sum(above), 1.0 + 2.0 * n as $T);
                            assert_eq!((right.nd(), INF), (result.lb, result.ub));
                        }
                    }
                    let sum = vec(&[big, -big, big], &[3]).sum();
                    assert_eq!(bits(everything), bits(sum));
                }

                #[test]
                fn test_nan_anywhere_gives_nan() {
                    for n in [2, 3, 15, 16, 17, 40] {
                        for position in 0..n {
                            let mut x = vec![exactly(2.0 as $T); n];
                            x[position] = exactly($T::NAN);
                            let is_nan = |x: Flint<$T>| x.lb.is_nan() && x.ub.is_nan();
                            let a = vec(&x, &[n]);
                            assert!(is_nan(a.sum()) && is_nan(a.prod()) && is_nan(a.mean()));
                            assert!(is_nan(a.min().unwrap()) && is_nan(a.max().unwrap()));
                            // in one of two columns
                            x.extend(vec![exactly(2.0); n]);
                            let a = vec(&x, &[2, n]);
                            for (a, axis) in [(a.view().transpose(), [0]), (a.view(), [1])] {
                                for result in [
                                    a.sum_axes(&axis),
                                    a.prod_axes(&axis),
                                    a.mean_axes(&axis),
                                    a.min_axes(&axis),
                                    a.max_axes(&axis),
                                ] {
                                    let result = result.unwrap();
                                    assert!(is_nan(result.get(&[0]).unwrap()));
                                    assert!(!result.get(&[1]).unwrap().is_nan());
                                }
                            }
                        }
                    }
                }

                /// Small intervals with integer bounds, so that products are exact.
                fn small(shape: &[usize], random: &mut Random) -> FlintNDVec<$T> {
                    let flints: Vec<_> = (0..shape.iter().product())
                        .map(|_| {
                            let lb = (random.bits() % 6) as $T - 3.0;
                            Flint {
                                lb,
                                ub: lb + (random.bits() % 2) as $T,
                            }
                        })
                        .collect();
                    vec(&flints, shape)
                }

                /// Checks every reduction of `a` along `axes` against the elements,
                /// picked out one by one.
                fn check_axes(a: FlintNDView<'_, $T>, axes: &[usize]) {
                    let dims = a.shape().dims().to_vec();
                    let shape = a.shape().reduced(axes, false).unwrap();
                    let keep = |index: &[usize]| -> Vec<usize> {
                        let kept = (0..index.len()).filter(|axis| !axes.contains(axis));
                        kept.map(|axis| index[axis]).collect()
                    };
                    assert_eq!(keep(&dims), shape.dims());
                    let what = format!("{dims:?} along {axes:?}");
                    let mut parts: HashMap<Vec<usize>, Vec<Flint<$T>>> = HashMap::new();
                    for index in indices(&dims) {
                        let part = parts.entry(keep(&index)).or_default();
                        part.push(a.get(&index).unwrap());
                    }
                    let (sum, prod) = (a.sum_axes(axes).unwrap(), a.prod_axes(axes).unwrap());
                    let mean = a.mean_axes(axes).unwrap();
                    let (min, max) = (a.min_axes(axes), a.max_axes(axes));
                    let of_none = axes.iter().any(|&axis| dims[axis] == 0);
                    assert_eq!((of_none, of_none), (min.is_none(), max.is_none()));
                    for result in [&sum, &prod, &mean].into_iter().chain(&min).chain(&max) {
                        assert_eq!(shape, result.shape(), "{what}");
                        assert_eq!(shape.size(), result.view().elements().count());
                    }
                    for index in indices(shape.dims()) {
                        let x = parts.remove(&index).unwrap_or_default();
                        let get = |a: &FlintNDVec<$T>| a.get(&index).unwrap();
                        check_sum(&x, get(&sum), &what);
                        assert_eq!(bits(get(&sum) / x.len()), bits(get(&mean)), "{what}");

                        let product = x.iter().fold((1.0, 1.0), |p: (f64, f64), x| {
                            let (lb, ub) = (f64::from(x.lb), f64::from(x.ub));
                            let all = [p.0 * lb, p.0 * ub, p.1 * lb, p.1 * ub];
                            let min = all.into_iter().fold(f64::INFINITY, f64::min);
                            (min, all.into_iter().fold(-f64::INFINITY, f64::max))
                        });
                        let result = get(&prod);
                        let (lb, ub) = (f64::from(result.lb), f64::from(result.ub));
                        assert!(lb <= product.0 && product.1 <= ub, "{what}");
                        let room = x.len() as f64 * 4.0 * f64::from($T::EPSILON);
                        let room = room * (1.0 + product.0.abs().max(product.1.abs()));
                        assert!(product.0 - lb <= room && ub - product.1 <= room, "{what}");

                        if let (Some(min), Some(max)) = (&min, &max) {
                            let lb = || x.iter().map(|x| x.lb);
                            let ub = || x.iter().map(|x| x.ub);
                            let smallest = (lb().fold(INF, $T::min), ub().fold(INF, $T::min));
                            let largest = (lb().fold(-INF, $T::max), ub().fold(-INF, $T::max));
                            let (min, max) = (get(min), get(max));
                            assert_eq!(smallest, (min.lb, min.ub), "{what}");
                            assert_eq!(largest, (max.lb, max.ub), "{what}");
                        }
                    }
                    if axes.len() == dims.len() {
                        let same = |all: Option<Flint<$T>>, along: &Option<FlintNDVec<$T>>| {
                            let along = along.as_ref().map(|a| bits(a.get(&[]).unwrap()));
                            assert_eq!(all.map(bits), along, "{what}");
                        };
                        same(Some(a.sum()), &Some(sum));
                        same(Some(a.prod()), &Some(prod));
                        same(Some(a.mean()), &Some(mean));
                        same(a.min(), &min);
                        same(a.max(), &max);
                    }
                }

                /// All sets of axes.
                fn sets(ndim: usize) -> impl Iterator<Item = Vec<usize>> {
                    (0..1_usize << ndim)
                        .map(move |set| (0..ndim).filter(|axis| set >> axis & 1 == 1).collect())
                }

                #[test]
                fn test_every_set_of_axes() {
                    let mut random = Random(4);
                    let shapes: [&[usize]; 16] = [
                        &[],
                        &[1],
                        &[0],
                        &[19],
                        &[2, 3],
                        &[17, 2],
                        &[2, 17],
                        &[3, 1],
                        &[0, 3],
                        &[3, 0],
                        &[2, 3, 4],
                        &[4, 1, 5],
                        &[2, 0, 3],
                        &[2, 3, 2, 3],
                        &[1, 5, 2, 1],
                        &[3, 1, 9, 2],
                    ];
                    for shape in shapes {
                        let a = small(shape, &mut random);
                        for axes in sets(shape.len()) {
                            check_axes(a.view(), &axes);
                            check_axes(a.view().transpose(), &axes);
                        }
                    }
                    let a = small(&[2, 1, 3, 2, 1, 2, 2, 3], &mut random);
                    for axes in [vec![0, 2, 5], vec![7], vec![6, 3, 0], (0..8).collect()] {
                        check_axes(a.view(), &axes);
                    }
                }

                /// More results than are calculated side by side, and more elements than
                /// are copied at a time.
                #[test]
                fn test_long_rows() {
                    let mut random = Random(5);
                    for shape in [[2, 600], [600, 2], [3, 257], [40, 60]] {
                        let a = small(&shape, &mut random);
                        for axes in [vec![], vec![0], vec![1]] {
                            check_axes(a.view(), &axes);
                            check_axes(a.view().transpose(), &axes);
                        }
                    }
                }

                #[test]
                fn test_views_give_the_bits_of_their_copy() {
                    let mut random = Random(6);
                    let shape = [6, 40, 70];
                    let flints = numbers(2, shape.iter().product(), &mut random);
                    let a = vec(&flints, &shape);
                    let slice = |start, step, len| AxisIndex::Slice { start, step, len };
                    let sliced = [slice(1, 2, 3), slice(39, -1, 40), slice(3, 2, 33)];
                    let views = [
                        a.view(),
                        a.view().transpose(),
                        a.view().slice(&sliced).unwrap(),
                        a.view().slice(&sliced).unwrap().transpose(),
                        a.view().slice(&[AxisIndex::At(2)]).unwrap(),
                        a.view().slice(&[slice(5, -1, 6)]).unwrap(),
                        a.view()
                            .slice(&[AxisIndex::At(2), slice(0, 1, 1)])
                            .unwrap()
                            .broadcast_to(&[30, 1, 70])
                            .unwrap(),
                    ];
                    for view in views {
                        let copy = view.to_nd_vec();
                        assert_eq!(bits(copy.sum()), bits(view.sum()));
                        assert_eq!(bits(copy.prod()), bits(view.prod()));
                        assert_eq!(bits(copy.min().unwrap()), bits(view.min().unwrap()));
                        assert_eq!(bits(copy.max().unwrap()), bits(view.max().unwrap()));
                        for axes in sets(view.ndim()) {
                            let same = |a: Option<FlintNDVec<$T>>, b: Option<FlintNDVec<$T>>| {
                                assert_eq!(all_bits(&a.unwrap()), all_bits(&b.unwrap()));
                            };
                            same(copy.sum_axes(&axes), view.sum_axes(&axes));
                            same(copy.prod_axes(&axes), view.prod_axes(&axes));
                            same(copy.mean_axes(&axes), view.mean_axes(&axes));
                            same(copy.min_axes(&axes), view.min_axes(&axes));
                            same(copy.max_axes(&axes), view.max_axes(&axes));
                        }
                    }
                }

                /// A column that overflows doesn't change the others.
                #[test]
                fn test_overflow_along_an_axis() {
                    let max = $T::MAX;
                    let x = [max, 1.0, max, 2.0, -max, 4.0];
                    let a = exact(&x).reshape(&[3, 2]).unwrap();
                    let narrow = (7.0 as $T).nd();
                    let sums = a.sum_axes(&[0]).unwrap();
                    let first = sums.get(&[0]).unwrap();
                    assert!(first.lb <= max && first.ub >= max);
                    assert_eq!(narrow, sums.get(&[1]).unwrap().lb);
                    let sums = a.view().transpose().sum_axes(&[1]).unwrap();
                    let first = sums.get(&[0]).unwrap();
                    assert!(first.lb <= max && first.ub >= max);
                    assert_eq!(narrow, sums.get(&[1]).unwrap().lb);
                }

                #[test]
                fn test_wrong_axes_give_none() {
                    let a = exact(&[1.0; 6]).reshape(&[2, 3]).unwrap();
                    for axes in [&[2][..], &[0, 0], &[1, 0, 1], &[0, 1, 2], &[usize::MAX]] {
                        assert!(a.sum_axes(axes).is_none() && a.prod_axes(axes).is_none());
                        assert!(a.mean_axes(axes).is_none());
                        assert!(a.min_axes(axes).is_none() && a.max_axes(axes).is_none());
                    }
                }

                #[test]
                fn test_reductions_of_inline_arrays_and_mutable_views() {
                    let mut a = super::super::super::FlintNDArray::<$T, 4>::from_values(
                        [1, 2, 3, 4],
                        &[2, 2],
                    )
                    .unwrap();
                    assert!(a.sum() == Flint::from(10) && a.prod() == Flint::from(24));
                    let view = a.view_mut();
                    assert!(view.mean() == Flint::<$T>::from(2.5));
                    assert_eq!(4.0, view.max().unwrap().lb);
                    assert_eq!(1.0, view.min_axes(&[0]).unwrap().get(&[0]).unwrap().ub);
                }
            }
        };
    }

    reduction_tests!(f32_tests, f32);
    reduction_tests!(f64_tests, f64);
}
