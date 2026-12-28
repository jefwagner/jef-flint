use num_traits::Float;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::simd::prelude::*;

use crate::next_up_down::NextUpDown;
use crate::{Flint, FlintArray, FlintMut, FlintRef, FlintVec, FlintView, FlintViewMut};

// -----------------------------------------------------------------------
// AsFlintSlice — internal borrow trait for FlintVec / FlintView ops,
// avoids cloning the entire vec when the rhs is a FlintView.
// -----------------------------------------------------------------------

trait AsFlintSlice<T> {
    fn lb_slice(&self) -> &[T];
    fn ub_slice(&self) -> &[T];
}

impl<T> AsFlintSlice<T> for FlintVec<T> {
    fn lb_slice(&self) -> &[T] {
        &self.lb
    }
    fn ub_slice(&self) -> &[T] {
        &self.ub
    }
}

impl<'a, T> AsFlintSlice<T> for FlintView<'a, T> {
    fn lb_slice(&self) -> &[T] {
        self.lb
    }
    fn ub_slice(&self) -> &[T] {
        self.ub
    }
}

impl<'a, T> AsFlintSlice<T> for FlintViewMut<'a, T> {
    fn lb_slice(&self) -> &[T] {
        self.lb
    }
    fn ub_slice(&self) -> &[T] {
        self.ub
    }
}

// -----------------------------------------------------------------------
// Unary negation
// IEEE 754 negation is exact for all finite values and ±infinity, so
// bounds are simply swapped without any ULP expansion.
// -----------------------------------------------------------------------

impl<T> Neg for Flint<T>
where
    T: Float,
{
    type Output = Flint<T>;
    /// Negate the interval by swapping and negating the bounds.
    fn neg(self) -> Flint<T> {
        Flint {
            lb: -self.ub,
            ub: -self.lb,
        }
    }
}

impl<'a, T> Neg for FlintRef<'a, T>
where
    T: Float,
{
    type Output = Flint<T>;
    /// Negate the interval by swapping and negating the bounds.
    fn neg(self) -> Flint<T> {
        Flint {
            lb: -*self.ub,
            ub: -*self.lb,
        }
    }
}

// -----------------------------------------------------------------------
// Addition
// result.lb = (self.lb + rhs.lb).nd()
// result.ub = (self.ub + rhs.ub).nu()
// -----------------------------------------------------------------------

impl<T, Rhs> Add<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Add two intervals; expands the result by 1 ULP outward.
    fn add(self, rhs: Rhs) -> Flint<T> {
        let rhs: Flint<T> = rhs.into();
        Flint {
            lb: (self.lb + rhs.lb).nd(),
            ub: (self.ub + rhs.ub).nu(),
        }
    }
}

impl<'a, T, Rhs> Add<Rhs> for FlintRef<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Add two intervals; expands the result by 1 ULP outward.
    fn add(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() + rhs
    }
}

impl<T, Rhs> AddAssign<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn add_assign(&mut self, rhs: Rhs) {
        *self = *self + rhs;
    }
}

// -----------------------------------------------------------------------
// Subtraction
// result.lb = (self.lb - rhs.ub).nd()   // smallest possible difference
// result.ub = (self.ub - rhs.lb).nu()   // largest possible difference
// -----------------------------------------------------------------------

impl<T, Rhs> Sub<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Subtract two intervals; expands the result by 1 ULP outward.
    fn sub(self, rhs: Rhs) -> Flint<T> {
        let rhs: Flint<T> = rhs.into();
        Flint {
            lb: (self.lb - rhs.ub).nd(),
            ub: (self.ub - rhs.lb).nu(),
        }
    }
}

impl<'a, T, Rhs> Sub<Rhs> for FlintRef<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Subtract two intervals; expands the result by 1 ULP outward.
    fn sub(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() - rhs
    }
}

impl<T, Rhs> SubAssign<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn sub_assign(&mut self, rhs: Rhs) {
        *self = *self - rhs;
    }
}

// -----------------------------------------------------------------------
// Multiplication
// Evaluates all four boundary products to handle sign changes correctly:
//   p = [self.lb*rhs.lb, self.lb*rhs.ub, self.ub*rhs.lb, self.ub*rhs.ub]
//   result.lb = min(p).nd()
//   result.ub = max(p).nu()
// min and max skip NaN, so they give NaN only if all four products are NaN.
// Without a NaN operand that means [-inf, inf] * [0, 0], which gives
// [-inf, inf]: the exact result is 0 if the first operand was a number, and
// doesn't exist if it came from a division by zero.
// -----------------------------------------------------------------------

impl<T, Rhs> Mul<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Multiply two intervals using all four boundary products. Gives
    /// `[-inf, inf]` for `[-inf, inf] * 0`, and NaN if either is NaN.
    fn mul(self, rhs: Rhs) -> Flint<T> {
        let rhs: Flint<T> = rhs.into();
        let p1 = self.lb * rhs.lb;
        let p2 = self.lb * rhs.ub;
        let p3 = self.ub * rhs.lb;
        let p4 = self.ub * rhs.ub;
        let lo = p1.min(p2).min(p3).min(p4);
        let hi = p1.max(p2).max(p3).max(p4);
        // all four products are infinity times zero
        if lo.is_nan() && !self.is_nan() && !rhs.is_nan() {
            return Flint {
                lb: T::neg_infinity(),
                ub: T::infinity(),
            };
        }
        Flint {
            lb: lo.nd(),
            ub: hi.nu(),
        }
    }
}

impl<'a, T, Rhs> Mul<Rhs> for FlintRef<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Multiply two intervals using all four boundary products.
    fn mul(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() * rhs
    }
}

impl<T, Rhs> MulAssign<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn mul_assign(&mut self, rhs: Rhs) {
        *self = *self * rhs;
    }
}

// -----------------------------------------------------------------------
// Division
// Evaluates all four boundary quotients (same pattern as multiplication).
// If the divisor contains zero, only its nonzero numbers count:
// - Zero is one of its bounds: the quotients at that bound are infinite, with
//   the sign of the numbers next to it. The sign of the zero takes care of that,
//   so it is made +0 for a lower and -0 for an upper bound. 0/0 is NaN, which
//   min and max skip.
// - Zero is inside: the quotient grows without limit on both sides, which gives
//   [-inf, inf]. But zero divided by such an interval is zero.
// - The divisor is exactly zero: there is no quotient at all. That gives
//   [-inf, inf] too, which stands for "no information".
// -----------------------------------------------------------------------

impl<T, Rhs> Div<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Divide two intervals using all four boundary quotients.
    ///
    /// Only the nonzero numbers in the divisor count: `1 / [0, 4]` is
    /// `[1/4, inf]`, and 0 divided by an interval around 0 is 0. A divisor of
    /// exactly 0 gives `[-inf, inf]`, also for 0/0. NaN if either is NaN.
    fn div(self, rhs: Rhs) -> Flint<T> {
        let rhs: Flint<T> = rhs.into();
        let (zero, inf) = (T::zero(), T::infinity());
        // Without branches, so that loops over scalars can use SIMD.
        let is_inside = (rhs.lb < zero) & (rhs.ub > zero);
        let is_nonzero = (self.lb < zero) | (self.ub > zero);
        let is_zero = (rhs.lb == zero) & (rhs.ub == zero);
        let is_everything = ((is_inside & is_nonzero) | is_zero) & (self.lb <= self.ub);
        // +0 as the lower bound, -0 as the upper bound
        let (rlb, rub) = (rhs.lb + zero, -(zero - rhs.ub));
        let q1 = self.lb / rlb;
        let q2 = self.lb / rub;
        let q3 = self.ub / rlb;
        let q4 = self.ub / rub;
        let lo = q1.min(q2).min(q3).min(q4).nd();
        let hi = q1.max(q2).max(q3).max(q4).nu();
        Flint {
            lb: if is_everything { -inf } else { lo },
            ub: if is_everything { inf } else { hi },
        }
    }
}

impl<'a, T, Rhs> Div<Rhs> for FlintRef<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    /// Divide two intervals using all four boundary quotients.
    fn div(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() / rhs
    }
}

impl<T, Rhs> DivAssign<Rhs> for Flint<T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn div_assign(&mut self, rhs: Rhs) {
        *self = *self / rhs;
    }
}

// -----------------------------------------------------------------------
// FlintMut arithmetic
// Non-assign ops convert to owned and delegate; assign ops mutate the
// underlying floats through the &'a mut T fields.
// -----------------------------------------------------------------------

impl<'a, T> Neg for FlintMut<'a, T>
where
    T: Float,
{
    type Output = Flint<T>;
    fn neg(self) -> Flint<T> {
        -self.to_owned()
    }
}

impl<'a, T, Rhs> Add<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    fn add(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() + rhs
    }
}

impl<'a, T, Rhs> AddAssign<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn add_assign(&mut self, rhs: Rhs) {
        let result = self.to_owned() + rhs;
        *self.lb = result.lb;
        *self.ub = result.ub;
    }
}

impl<'a, T, Rhs> Sub<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    fn sub(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() - rhs
    }
}

impl<'a, T, Rhs> SubAssign<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn sub_assign(&mut self, rhs: Rhs) {
        let result = self.to_owned() - rhs;
        *self.lb = result.lb;
        *self.ub = result.ub;
    }
}

impl<'a, T, Rhs> Mul<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    fn mul(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() * rhs
    }
}

impl<'a, T, Rhs> MulAssign<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn mul_assign(&mut self, rhs: Rhs) {
        let result = self.to_owned() * rhs;
        *self.lb = result.lb;
        *self.ub = result.ub;
    }
}

impl<'a, T, Rhs> Div<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    type Output = Flint<T>;
    fn div(self, rhs: Rhs) -> Flint<T> {
        self.to_owned() / rhs
    }
}

impl<'a, T, Rhs> DivAssign<Rhs> for FlintMut<'a, T>
where
    T: Float + NextUpDown,
    Rhs: Into<Flint<T>>,
{
    fn div_assign(&mut self, rhs: Rhs) {
        let result = self.to_owned() / rhs;
        *self.lb = result.lb;
        *self.ub = result.ub;
    }
}

// -----------------------------------------------------------------------
// SIMD multiplication and division, shared by all the array types below
// -----------------------------------------------------------------------

/// Interval multiplication on SIMD vectors of bounds, by the same rule as the
/// scalar `Mul`.
trait SimdMul: Sized {
    /// Lower and upper bounds of `[slb, sub] * [rlb, rub]`, lane by lane,
    /// rounded outward.
    fn mul_bounds(slb: Self, sub: Self, rlb: Self, rub: Self) -> (Self, Self);
}

macro_rules! impl_simd_mul {
    ($T:ident) => {
        impl<const N: usize> SimdMul for Simd<$T, N> {
            #[inline]
            fn mul_bounds(slb: Self, sub: Self, rlb: Self, rub: Self) -> (Self, Self) {
                let p1 = slb * rlb;
                let p2 = slb * rub;
                let p3 = sub * rlb;
                let p4 = sub * rub;
                let lo = p1.simd_min(p2).simd_min(p3).simd_min(p4).nd();
                let hi = p1.simd_max(p2).simd_max(p3).simd_max(p4).nu();
                // rare, so the branch is cheaper than always doing the rest
                let lo_nan = lo.is_nan();
                if !lo_nan.any() {
                    return (lo, hi);
                }
                // without a NaN operand, all four products are infinity times zero
                let nan = slb.is_nan() | sub.is_nan() | rlb.is_nan() | rub.is_nan();
                let everything = lo_nan & !nan;
                (
                    everything.select(Simd::splat($T::NEG_INFINITY), lo),
                    everything.select(Simd::splat($T::INFINITY), hi),
                )
            }
        }
    };
}

impl_simd_mul!(f32);
impl_simd_mul!(f64);

/// Interval division on SIMD vectors of bounds, by the same rule as the
/// scalar `Div`.
trait SimdDiv: Sized {
    /// Lower and upper bounds of `[slb, sub] / [rlb, rub]`, lane by lane,
    /// rounded outward.
    fn div_bounds(slb: Self, sub: Self, rlb: Self, rub: Self) -> (Self, Self);
}

macro_rules! impl_simd_div {
    ($T:ident) => {
        impl<const N: usize> SimdDiv for Simd<$T, N> {
            #[inline]
            fn div_bounds(slb: Self, sub: Self, rlb: Self, rub: Self) -> (Self, Self) {
                let zero = Simd::splat(0.0);
                let has_zero = rlb.simd_le(zero) & rub.simd_ge(zero);
                // mostly there is no zero in any lane, and nothing special to do
                let is_special = has_zero.any();
                let (rlb, rub) = if is_special {
                    // +0 as the lower bound, -0 as the upper bound
                    (rlb + zero, -(zero - rub))
                } else {
                    (rlb, rub)
                };
                let q1 = slb / rlb;
                let q2 = slb / rub;
                let q3 = sub / rlb;
                let q4 = sub / rub;
                let lo = q1.simd_min(q2).simd_min(q3).simd_min(q4).nd();
                let hi = q1.simd_max(q2).simd_max(q3).simd_max(q4).nu();
                if !is_special {
                    return (lo, hi);
                }
                let is_inside = rlb.simd_lt(zero) & rub.simd_gt(zero);
                let is_zero = rlb.simd_eq(rub);
                let self_is_zero = slb.simd_eq(zero) & sub.simd_eq(zero);
                let nan = slb.is_nan() | sub.is_nan();
                let everything = has_zero & (is_zero | (is_inside & !self_is_zero)) & !nan;
                (
                    everything.select(Simd::splat($T::NEG_INFINITY), lo),
                    everything.select(Simd::splat($T::INFINITY), hi),
                )
            }
        }
    };
}

impl_simd_div!(f32);
impl_simd_div!(f64);

// -----------------------------------------------------------------------
// FlintArray arithmetic
// All ops are element-wise; multiplication and division use the four-
// boundary min/max pattern via SIMD simd_min/simd_max.
// -----------------------------------------------------------------------

impl<const N: usize> Neg for FlintArray<f32, N> {
    type Output = FlintArray<f32, N>;
    fn neg(self) -> FlintArray<f32, N> {
        let lb = -Simd::<f32, N>::from_array(self.ub);
        let ub = -Simd::<f32, N>::from_array(self.lb);
        FlintArray {
            lb: lb.to_array(),
            ub: ub.to_array(),
        }
    }
}

impl<const N: usize> Neg for FlintArray<f64, N> {
    type Output = FlintArray<f64, N>;
    fn neg(self) -> FlintArray<f64, N> {
        let lb = -Simd::<f64, N>::from_array(self.ub);
        let ub = -Simd::<f64, N>::from_array(self.lb);
        FlintArray {
            lb: lb.to_array(),
            ub: ub.to_array(),
        }
    }
}

macro_rules! impl_array_arith {
    ($T:ty) => {
        impl<const N: usize, Rhs> Add<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            type Output = FlintArray<$T, N>;
            fn add(self, rhs: Rhs) -> FlintArray<$T, N> {
                let rhs = rhs.into();
                let slb = Simd::<$T, N>::from_array(self.lb);
                let sub = Simd::<$T, N>::from_array(self.ub);
                let rlb = Simd::<$T, N>::from_array(rhs.lb);
                let rub = Simd::<$T, N>::from_array(rhs.ub);
                FlintArray {
                    lb: (slb + rlb).nd().to_array(),
                    ub: (sub + rub).nu().to_array(),
                }
            }
        }

        impl<const N: usize, Rhs> AddAssign<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            fn add_assign(&mut self, rhs: Rhs) {
                *self = *self + rhs;
            }
        }

        impl<const N: usize, Rhs> Sub<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            type Output = FlintArray<$T, N>;
            fn sub(self, rhs: Rhs) -> FlintArray<$T, N> {
                let rhs = rhs.into();
                let slb = Simd::<$T, N>::from_array(self.lb);
                let sub = Simd::<$T, N>::from_array(self.ub);
                let rlb = Simd::<$T, N>::from_array(rhs.lb);
                let rub = Simd::<$T, N>::from_array(rhs.ub);
                FlintArray {
                    lb: (slb - rub).nd().to_array(),
                    ub: (sub - rlb).nu().to_array(),
                }
            }
        }

        impl<const N: usize, Rhs> SubAssign<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            fn sub_assign(&mut self, rhs: Rhs) {
                *self = *self - rhs;
            }
        }

        impl<const N: usize, Rhs> Mul<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            type Output = FlintArray<$T, N>;
            fn mul(self, rhs: Rhs) -> FlintArray<$T, N> {
                let rhs = rhs.into();
                let slb = Simd::<$T, N>::from_array(self.lb);
                let sub = Simd::<$T, N>::from_array(self.ub);
                let rlb = Simd::<$T, N>::from_array(rhs.lb);
                let rub = Simd::<$T, N>::from_array(rhs.ub);
                let (lo, hi) = SimdMul::mul_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }
        }

        impl<const N: usize, Rhs> MulAssign<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            fn mul_assign(&mut self, rhs: Rhs) {
                *self = *self * rhs;
            }
        }

        impl<const N: usize, Rhs> Div<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            type Output = FlintArray<$T, N>;
            fn div(self, rhs: Rhs) -> FlintArray<$T, N> {
                let rhs = rhs.into();
                let slb = Simd::<$T, N>::from_array(self.lb);
                let sub = Simd::<$T, N>::from_array(self.ub);
                let rlb = Simd::<$T, N>::from_array(rhs.lb);
                let rub = Simd::<$T, N>::from_array(rhs.ub);
                let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }
        }

        impl<const N: usize, Rhs> DivAssign<Rhs> for FlintArray<$T, N>
        where
            Rhs: Into<FlintArray<$T, N>>,
        {
            fn div_assign(&mut self, rhs: Rhs) {
                *self = *self / rhs;
            }
        }
    };
}

impl_array_arith!(f32);
impl_array_arith!(f64);

// -----------------------------------------------------------------------
// Scalar-on-left FlintArray ops: Flint<T> op FlintArray<T,N>
// For Add and Mul (commutative) we splat the scalar and delegate to the
// array impl.  For Sub and Div (non-commutative) the SIMD splat pattern
// is applied directly.
// -----------------------------------------------------------------------

macro_rules! impl_scalar_array_arith {
    ($T:ty) => {
        impl<const N: usize> Add<FlintArray<$T, N>> for Flint<$T> {
            type Output = FlintArray<$T, N>;
            fn add(self, rhs: FlintArray<$T, N>) -> FlintArray<$T, N> {
                rhs + self  // commutative: delegate to array + scalar
            }
        }

        impl<const N: usize> Sub<FlintArray<$T, N>> for Flint<$T> {
            type Output = FlintArray<$T, N>;
            fn sub(self, rhs: FlintArray<$T, N>) -> FlintArray<$T, N> {
                // splat(self) - rhs element-wise
                let slb = Simd::<$T, N>::splat(self.lb);
                let sub = Simd::<$T, N>::splat(self.ub);
                let rlb = Simd::<$T, N>::from_array(rhs.lb);
                let rub = Simd::<$T, N>::from_array(rhs.ub);
                FlintArray {
                    lb: (slb - rub).nd().to_array(),
                    ub: (sub - rlb).nu().to_array(),
                }
            }
        }

        impl<const N: usize> Mul<FlintArray<$T, N>> for Flint<$T> {
            type Output = FlintArray<$T, N>;
            fn mul(self, rhs: FlintArray<$T, N>) -> FlintArray<$T, N> {
                rhs * self  // commutative: delegate to array * scalar
            }
        }

        impl<const N: usize> Div<FlintArray<$T, N>> for Flint<$T> {
            type Output = FlintArray<$T, N>;
            fn div(self, rhs: FlintArray<$T, N>) -> FlintArray<$T, N> {
                // splat(self) / rhs element-wise using 4-boundary min/max
                let slb = Simd::<$T, N>::splat(self.lb);
                let sub = Simd::<$T, N>::splat(self.ub);
                let rlb = Simd::<$T, N>::from_array(rhs.lb);
                let rub = Simd::<$T, N>::from_array(rhs.ub);
                let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }
        }
    };
}

impl_scalar_array_arith!(f32);
impl_scalar_array_arith!(f64);

// -----------------------------------------------------------------------
// FlintVec / FlintView arithmetic
// Chunked SIMD (lane = 8) with scalar fallback for the remainder.
// FlintView binary ops return FlintVec (owned) since slices are immutable.
// FlintView has no assign ops.
// -----------------------------------------------------------------------

macro_rules! impl_vec_view_arith {
    ($T:ty, $S8:ty) => {
        impl Neg for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn neg(self) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let neg_lb = -<$S8>::from_slice(&self.ub[s..]);
                    let neg_ub = -<$S8>::from_slice(&self.lb[s..]);
                    lb.extend_from_slice(&neg_lb.to_array());
                    ub.extend_from_slice(&neg_ub.to_array());
                }
                for j in (chunks * L)..n {
                    lb.push(-self.ub[j]);
                    ub.push(-self.lb[j]);
                }
                FlintVec { lb, ub }
            }
        }

        impl<Rhs: AsFlintSlice<$T>> Add<Rhs> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = <$S8>::from_slice(&self.lb[s..]) + <$S8>::from_slice(&rlb[s..]);
                    let hi = <$S8>::from_slice(&self.ub[s..]) + <$S8>::from_slice(&rub[s..]);
                    lb.extend_from_slice(&lo.nd().to_array());
                    ub.extend_from_slice(&hi.nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] + rlb[j]).nd());
                    ub.push((self.ub[j] + rub[j]).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<Rhs: AsFlintSlice<$T>> AddAssign<Rhs> for FlintVec<$T> {
            fn add_assign(&mut self, rhs: Rhs) {
                // replace self by consuming it; safe since self is &mut
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned + rhs;
            }
        }

        impl<Rhs: AsFlintSlice<$T>> Sub<Rhs> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = <$S8>::from_slice(&self.lb[s..]) - <$S8>::from_slice(&rub[s..]);
                    let hi = <$S8>::from_slice(&self.ub[s..]) - <$S8>::from_slice(&rlb[s..]);
                    lb.extend_from_slice(&lo.nd().to_array());
                    ub.extend_from_slice(&hi.nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] - rub[j]).nd());
                    ub.push((self.ub[j] - rlb[j]).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<Rhs: AsFlintSlice<$T>> SubAssign<Rhs> for FlintVec<$T> {
            fn sub_assign(&mut self, rhs: Rhs) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned - rhs;
            }
        }

        impl<Rhs: AsFlintSlice<$T>> Mul<Rhs> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let rl = <$S8>::from_slice(&rlb[s..]);
                    let ru = <$S8>::from_slice(&rub[s..]);
                    let (lo, hi) = SimdMul::mul_bounds(slb, sub, rl, ru);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let p = Flint { lb: self.lb[j], ub: self.ub[j] } * Flint { lb: rlb[j], ub: rub[j] };
                    lb.push(p.lb);
                    ub.push(p.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl<Rhs: AsFlintSlice<$T>> MulAssign<Rhs> for FlintVec<$T> {
            fn mul_assign(&mut self, rhs: Rhs) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned * rhs;
            }
        }

        impl<Rhs: AsFlintSlice<$T>> Div<Rhs> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let rl = <$S8>::from_slice(&rlb[s..]);
                    let ru = <$S8>::from_slice(&rub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rl, ru);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = Flint { lb: self.lb[j], ub: self.ub[j] } / Flint { lb: rlb[j], ub: rub[j] };
                    lb.push(q.lb);
                    ub.push(q.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl<Rhs: AsFlintSlice<$T>> DivAssign<Rhs> for FlintVec<$T> {
            fn div_assign(&mut self, rhs: Rhs) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned / rhs;
            }
        }

        impl<'a> Neg for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn neg(self) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let neg_lb = -<$S8>::from_slice(&self.ub[s..]);
                    let neg_ub = -<$S8>::from_slice(&self.lb[s..]);
                    lb.extend_from_slice(&neg_lb.to_array());
                    ub.extend_from_slice(&neg_ub.to_array());
                }
                for j in (chunks * L)..n {
                    lb.push(-self.ub[j]);
                    ub.push(-self.lb[j]);
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Add<Rhs> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = <$S8>::from_slice(&self.lb[s..]) + <$S8>::from_slice(&rlb[s..]);
                    let hi = <$S8>::from_slice(&self.ub[s..]) + <$S8>::from_slice(&rub[s..]);
                    lb.extend_from_slice(&lo.nd().to_array());
                    ub.extend_from_slice(&hi.nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] + rlb[j]).nd());
                    ub.push((self.ub[j] + rub[j]).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Sub<Rhs> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = <$S8>::from_slice(&self.lb[s..]) - <$S8>::from_slice(&rub[s..]);
                    let hi = <$S8>::from_slice(&self.ub[s..]) - <$S8>::from_slice(&rlb[s..]);
                    lb.extend_from_slice(&lo.nd().to_array());
                    ub.extend_from_slice(&hi.nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] - rub[j]).nd());
                    ub.push((self.ub[j] - rlb[j]).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Mul<Rhs> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let rl = <$S8>::from_slice(&rlb[s..]);
                    let ru = <$S8>::from_slice(&rub[s..]);
                    let (lo, hi) = SimdMul::mul_bounds(slb, sub, rl, ru);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let p = Flint { lb: self.lb[j], ub: self.ub[j] } * Flint { lb: rlb[j], ub: rub[j] };
                    lb.push(p.lb);
                    ub.push(p.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Div<Rhs> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: Rhs) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let rl = <$S8>::from_slice(&rlb[s..]);
                    let ru = <$S8>::from_slice(&rub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rl, ru);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = Flint { lb: self.lb[j], ub: self.ub[j] } / Flint { lb: rlb[j], ub: rub[j] };
                    lb.push(q.lb);
                    ub.push(q.ub);
                }
                FlintVec { lb, ub }
            }
        }

        // -----------------------------------------------------------------------
        // FlintViewMut arithmetic
        // Non-assign ops delegate to FlintView (returning FlintVec).
        // Assign ops mutate the underlying slices in place using the same chunked
        // SIMD pattern as FlintVec.
        // -----------------------------------------------------------------------

        impl<'a> Neg for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn neg(self) -> FlintVec<$T> {
                -(FlintView::<$T> { lb: self.lb, ub: self.ub })
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Add<Rhs> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: Rhs) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } + rhs
            }
        }

        impl<Rhs: AsFlintSlice<$T>> AddAssign<Rhs> for FlintViewMut<'_, $T> {
            fn add_assign(&mut self, rhs: Rhs) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = (<$S8>::from_slice(&self.lb[s..]) + <$S8>::from_slice(&rlb[s..])).nd();
                    let hi = (<$S8>::from_slice(&self.ub[s..]) + <$S8>::from_slice(&rub[s..])).nu();
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    self.lb[j] = (self.lb[j] + rlb[j]).nd();
                    self.ub[j] = (self.ub[j] + rub[j]).nu();
                }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Sub<Rhs> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: Rhs) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } - rhs
            }
        }

        impl<Rhs: AsFlintSlice<$T>> SubAssign<Rhs> for FlintViewMut<'_, $T> {
            fn sub_assign(&mut self, rhs: Rhs) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = (<$S8>::from_slice(&self.lb[s..]) - <$S8>::from_slice(&rub[s..])).nd();
                    let hi = (<$S8>::from_slice(&self.ub[s..]) - <$S8>::from_slice(&rlb[s..])).nu();
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    self.lb[j] = (self.lb[j] - rub[j]).nd();
                    self.ub[j] = (self.ub[j] - rlb[j]).nu();
                }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Mul<Rhs> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: Rhs) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } * rhs
            }
        }

        impl<Rhs: AsFlintSlice<$T>> MulAssign<Rhs> for FlintViewMut<'_, $T> {
            fn mul_assign(&mut self, rhs: Rhs) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let rl = <$S8>::from_slice(&rlb[s..]);
                    let ru = <$S8>::from_slice(&rub[s..]);
                    let (lo, hi) = SimdMul::mul_bounds(slb, sub, rl, ru);
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let p = Flint { lb: self.lb[j], ub: self.ub[j] } * Flint { lb: rlb[j], ub: rub[j] };
                    self.lb[j] = p.lb;
                    self.ub[j] = p.ub;
                }
            }
        }

        impl<'a, Rhs: AsFlintSlice<$T>> Div<Rhs> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: Rhs) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } / rhs
            }
        }

        impl<Rhs: AsFlintSlice<$T>> DivAssign<Rhs> for FlintViewMut<'_, $T> {
            fn div_assign(&mut self, rhs: Rhs) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = rhs.lb_slice();
                let rub = rhs.ub_slice();
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let rl = <$S8>::from_slice(&rlb[s..]);
                    let ru = <$S8>::from_slice(&rub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rl, ru);
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = Flint { lb: self.lb[j], ub: self.ub[j] } / Flint { lb: rlb[j], ub: rub[j] };
                    self.lb[j] = q.lb;
                    self.ub[j] = q.ub;
                }
            }
        }

        // -----------------------------------------------------------------------
        // Scalar broadcast ops: FlintVec / FlintView / FlintViewMut op Flint<T>
        // and the reverse Flint<T> op FlintVec / FlintView.
        // These are separate from the slice-based ops above and use Simd::splat
        // to broadcast the scalar bounds across each chunk.
        // -----------------------------------------------------------------------

        impl Add<Flint<$T>> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    lb.extend_from_slice(&(<$S8>::from_slice(&self.lb[s..]) + rlb).nd().to_array());
                    ub.extend_from_slice(&(<$S8>::from_slice(&self.ub[s..]) + rub).nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] + rhs.lb).nd());
                    ub.push((self.ub[j] + rhs.ub).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl AddAssign<Flint<$T>> for FlintVec<$T> {
            fn add_assign(&mut self, rhs: Flint<$T>) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned + rhs;
            }
        }

        impl Sub<Flint<$T>> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    lb.extend_from_slice(&(<$S8>::from_slice(&self.lb[s..]) - rub).nd().to_array());
                    ub.extend_from_slice(&(<$S8>::from_slice(&self.ub[s..]) - rlb).nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] - rhs.ub).nd());
                    ub.push((self.ub[j] - rhs.lb).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl SubAssign<Flint<$T>> for FlintVec<$T> {
            fn sub_assign(&mut self, rhs: Flint<$T>) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned - rhs;
            }
        }

        impl Mul<Flint<$T>> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let (lo, hi) = SimdMul::mul_bounds(slb, sub, rlb, rub);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let p = Flint { lb: self.lb[j], ub: self.ub[j] } * rhs;
                    lb.push(p.lb);
                    ub.push(p.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl MulAssign<Flint<$T>> for FlintVec<$T> {
            fn mul_assign(&mut self, rhs: Flint<$T>) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned * rhs;
            }
        }

        impl Div<Flint<$T>> for FlintVec<$T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = Flint { lb: self.lb[j], ub: self.ub[j] } / rhs;
                    lb.push(q.lb);
                    ub.push(q.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl DivAssign<Flint<$T>> for FlintVec<$T> {
            fn div_assign(&mut self, rhs: Flint<$T>) {
                let owned = std::mem::replace(self, FlintVec { lb: vec![], ub: vec![] });
                *self = owned / rhs;
            }
        }

        // scalar + / - / * / / FlintVec (scalar on left, consumes vec)
        impl Add<FlintVec<$T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: FlintVec<$T>) -> FlintVec<$T> { rhs + self }
        }

        impl Sub<FlintVec<$T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: FlintVec<$T>) -> FlintVec<$T> {
                // splat(self) - rhs[i] for each i
                const L: usize = 8;
                let n = rhs.lb.len();
                let slb = <$S8>::splat(self.lb);
                let sub = <$S8>::splat(self.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    lb.extend_from_slice(&(slb - <$S8>::from_slice(&rhs.ub[s..])).nd().to_array());
                    ub.extend_from_slice(&(sub - <$S8>::from_slice(&rhs.lb[s..])).nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb - rhs.ub[j]).nd());
                    ub.push((self.ub - rhs.lb[j]).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl Mul<FlintVec<$T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: FlintVec<$T>) -> FlintVec<$T> { rhs * self }
        }

        impl Div<FlintVec<$T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: FlintVec<$T>) -> FlintVec<$T> {
                // splat(self) / rhs[i] using 4-boundary min/max
                const L: usize = 8;
                let n = rhs.lb.len();
                let slb = <$S8>::splat(self.lb);
                let sub = <$S8>::splat(self.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let rl = <$S8>::from_slice(&rhs.lb[s..]);
                    let ru = <$S8>::from_slice(&rhs.ub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rl, ru);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = self / Flint { lb: rhs.lb[j], ub: rhs.ub[j] };
                    lb.push(q.lb);
                    ub.push(q.ub);
                }
                FlintVec { lb, ub }
            }
        }

        // FlintView + scalar and scalar + FlintView (no assign — views are immutable)

        impl<'a> Add<Flint<$T>> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    lb.extend_from_slice(&(<$S8>::from_slice(&self.lb[s..]) + rlb).nd().to_array());
                    ub.extend_from_slice(&(<$S8>::from_slice(&self.ub[s..]) + rub).nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] + rhs.lb).nd());
                    ub.push((self.ub[j] + rhs.ub).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a> Sub<Flint<$T>> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    lb.extend_from_slice(&(<$S8>::from_slice(&self.lb[s..]) - rub).nd().to_array());
                    ub.extend_from_slice(&(<$S8>::from_slice(&self.ub[s..]) - rlb).nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb[j] - rhs.ub).nd());
                    ub.push((self.ub[j] - rhs.lb).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a> Mul<Flint<$T>> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let (lo, hi) = SimdMul::mul_bounds(slb, sub, rlb, rub);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let p = Flint { lb: self.lb[j], ub: self.ub[j] } * rhs;
                    lb.push(p.lb);
                    ub.push(p.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a> Div<Flint<$T>> for FlintView<'a, $T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: Flint<$T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = Flint { lb: self.lb[j], ub: self.ub[j] } / rhs;
                    lb.push(q.lb);
                    ub.push(q.ub);
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a> Add<FlintView<'a, $T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: FlintView<'a, $T>) -> FlintVec<$T> { rhs + self }
        }

        impl<'a> Sub<FlintView<'a, $T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: FlintView<'a, $T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = rhs.lb.len();
                let slb = <$S8>::splat(self.lb);
                let sub = <$S8>::splat(self.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    lb.extend_from_slice(&(slb - <$S8>::from_slice(&rhs.ub[s..])).nd().to_array());
                    ub.extend_from_slice(&(sub - <$S8>::from_slice(&rhs.lb[s..])).nu().to_array());
                }
                for j in (chunks * L)..n {
                    lb.push((self.lb - rhs.ub[j]).nd());
                    ub.push((self.ub - rhs.lb[j]).nu());
                }
                FlintVec { lb, ub }
            }
        }

        impl<'a> Mul<FlintView<'a, $T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: FlintView<'a, $T>) -> FlintVec<$T> { rhs * self }
        }

        impl<'a> Div<FlintView<'a, $T>> for Flint<$T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: FlintView<'a, $T>) -> FlintVec<$T> {
                const L: usize = 8;
                let n = rhs.lb.len();
                let slb = <$S8>::splat(self.lb);
                let sub = <$S8>::splat(self.ub);
                let mut lb = Vec::with_capacity(n);
                let mut ub = Vec::with_capacity(n);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let rl = <$S8>::from_slice(&rhs.lb[s..]);
                    let ru = <$S8>::from_slice(&rhs.ub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rl, ru);
                    lb.extend_from_slice(&lo.to_array());
                    ub.extend_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = self / Flint { lb: rhs.lb[j], ub: rhs.ub[j] };
                    lb.push(q.lb);
                    ub.push(q.ub);
                }
                FlintVec { lb, ub }
            }
        }

        // FlintViewMut + scalar (non-assign delegates to FlintView + scalar)

        impl<'a> Add<Flint<$T>> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn add(self, rhs: Flint<$T>) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } + rhs
            }
        }

        impl<'a> Sub<Flint<$T>> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn sub(self, rhs: Flint<$T>) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } - rhs
            }
        }

        impl<'a> Mul<Flint<$T>> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn mul(self, rhs: Flint<$T>) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } * rhs
            }
        }

        impl<'a> Div<Flint<$T>> for FlintViewMut<'a, $T> {
            type Output = FlintVec<$T>;
            fn div(self, rhs: Flint<$T>) -> FlintVec<$T> {
                FlintView::<$T> { lb: self.lb, ub: self.ub } / rhs
            }
        }

        impl AddAssign<Flint<$T>> for FlintViewMut<'_, $T> {
            fn add_assign(&mut self, rhs: Flint<$T>) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = (<$S8>::from_slice(&self.lb[s..]) + rlb).nd();
                    let hi = (<$S8>::from_slice(&self.ub[s..]) + rub).nu();
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    self.lb[j] = (self.lb[j] + rhs.lb).nd();
                    self.ub[j] = (self.ub[j] + rhs.ub).nu();
                }
            }
        }

        impl SubAssign<Flint<$T>> for FlintViewMut<'_, $T> {
            fn sub_assign(&mut self, rhs: Flint<$T>) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let lo = (<$S8>::from_slice(&self.lb[s..]) - rub).nd();
                    let hi = (<$S8>::from_slice(&self.ub[s..]) - rlb).nu();
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    self.lb[j] = (self.lb[j] - rhs.ub).nd();
                    self.ub[j] = (self.ub[j] - rhs.lb).nu();
                }
            }
        }

        impl MulAssign<Flint<$T>> for FlintViewMut<'_, $T> {
            fn mul_assign(&mut self, rhs: Flint<$T>) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let (lo, hi) = SimdMul::mul_bounds(slb, sub, rlb, rub);
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let p = Flint { lb: self.lb[j], ub: self.ub[j] } * rhs;
                    self.lb[j] = p.lb;
                    self.ub[j] = p.ub;
                }
            }
        }

        impl DivAssign<Flint<$T>> for FlintViewMut<'_, $T> {
            fn div_assign(&mut self, rhs: Flint<$T>) {
                const L: usize = 8;
                let n = self.lb.len();
                let rlb = <$S8>::splat(rhs.lb);
                let rub = <$S8>::splat(rhs.ub);
                let chunks = n / L;
                for i in 0..chunks {
                    let s = i * L;
                    let slb = <$S8>::from_slice(&self.lb[s..]);
                    let sub = <$S8>::from_slice(&self.ub[s..]);
                    let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                    self.lb[s..s + L].copy_from_slice(&lo.to_array());
                    self.ub[s..s + L].copy_from_slice(&hi.to_array());
                }
                for j in (chunks * L)..n {
                    let q = Flint { lb: self.lb[j], ub: self.ub[j] } / rhs;
                    self.lb[j] = q.lb;
                    self.ub[j] = q.ub;
                }
            }
        }
    };
}

impl_vec_view_arith!(f32, f32x8);
impl_vec_view_arith!(f64, f64x8);

// -----------------------------------------------------------------------
// Row/column-wise broadcasting: FlintArray<T,16> op FlintArray<T,4>
//
// Row-major 4×4 layout: element at (row, col) is stored at index row*4+col.
//   row_wise: element i uses rhs[i/4]  → [a,a,a,a, b,b,b,b, c,c,c,c, d,d,d,d]
//   col_wise: element i uses rhs[i%4]  → [a,b,c,d, a,b,c,d, a,b,c,d, a,b,c,d]
//
// Both return a new owned FlintArray<T,16>.
// -----------------------------------------------------------------------

macro_rules! impl_row_col_wise {
    ($T:ty) => {
        impl FlintArray<$T, 16> {
            fn row_broadcast(rhs: FlintArray<$T, 4>) -> (Simd<$T, 16>, Simd<$T, 16>) {
                let lb = std::array::from_fn::<$T, 16, _>(|i| rhs.lb[i / 4]);
                let ub = std::array::from_fn::<$T, 16, _>(|i| rhs.ub[i / 4]);
                (Simd::from_array(lb), Simd::from_array(ub))
            }

            fn col_broadcast(rhs: FlintArray<$T, 4>) -> (Simd<$T, 16>, Simd<$T, 16>) {
                let lb = std::array::from_fn::<$T, 16, _>(|i| rhs.lb[i % 4]);
                let ub = std::array::from_fn::<$T, 16, _>(|i| rhs.ub[i % 4]);
                (Simd::from_array(lb), Simd::from_array(ub))
            }

            /// Adds `rhs[i]` to every element of row `i`. The array is a row-major 4×4 matrix.
            pub fn row_wise_add(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::row_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                FlintArray { lb: (slb + rlb).nd().to_array(), ub: (sub + rub).nu().to_array() }
            }

            /// Subtracts `rhs[i]` from every element of row `i`. The array is a row-major 4×4 matrix.
            pub fn row_wise_sub(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::row_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                FlintArray { lb: (slb - rub).nd().to_array(), ub: (sub - rlb).nu().to_array() }
            }

            /// Multiplies every element of row `i` by `rhs[i]`. The array is a row-major 4×4 matrix.
            pub fn row_wise_mul(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::row_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                let (lo, hi) = SimdMul::mul_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }

            /// Divides every element of row `i` by `rhs[i]`. The array is a row-major 4×4 matrix.
            pub fn row_wise_div(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::row_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }

            /// Adds `rhs[j]` to every element of column `j`. The array is a row-major 4×4 matrix.
            pub fn col_wise_add(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::col_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                FlintArray { lb: (slb + rlb).nd().to_array(), ub: (sub + rub).nu().to_array() }
            }

            /// Subtracts `rhs[j]` from every element of column `j`. The array is a row-major 4×4 matrix.
            pub fn col_wise_sub(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::col_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                FlintArray { lb: (slb - rub).nd().to_array(), ub: (sub - rlb).nu().to_array() }
            }

            /// Multiplies every element of column `j` by `rhs[j]`. The array is a row-major 4×4 matrix.
            pub fn col_wise_mul(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::col_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                let (lo, hi) = SimdMul::mul_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }

            /// Divides every element of column `j` by `rhs[j]`. The array is a row-major 4×4 matrix.
            pub fn col_wise_div(&self, rhs: FlintArray<$T, 4>) -> FlintArray<$T, 16> {
                let (rlb, rub) = Self::col_broadcast(rhs);
                let slb = Simd::<$T, 16>::from_array(self.lb);
                let sub = Simd::<$T, 16>::from_array(self.ub);
                let (lo, hi) = SimdDiv::div_bounds(slb, sub, rlb, rub);
                FlintArray {
                    lb: lo.to_array(),
                    ub: hi.to_array(),
                }
            }
        }
    };
}

impl_row_col_wise!(f32);
impl_row_col_wise!(f64);

#[cfg(test)]
mod test {
    use super::*;
    use crate::{flint32, flint32_arr, flint32_vec, flint64, flint64_arr, flint64_vec};

    fn width<T: std::ops::Sub<Output = T>>(f: Flint<T>) -> T {
        f.ub - f.lb
    }

    // ---- Negation ----

    #[test]
    fn test_neg_flint() {
        let a: Flint<f64> = Flint { lb: 1.0, ub: 2.0 };
        let neg_a = -a;
        assert_eq!(neg_a.lb, -2.0_f64);
        assert_eq!(neg_a.ub, -1.0_f64);
    }

    #[test]
    fn test_neg_flintref() {
        let a: Flint<f64> = Flint { lb: 1.0, ub: 2.0 };
        let neg_a = -a.as_ref();
        assert_eq!(neg_a.lb, -2.0_f64);
        assert_eq!(neg_a.ub, -1.0_f64);
    }

    #[test]
    fn test_neg_straddle_zero() {
        // negating a zero-straddling interval returns the same interval
        let z: Flint<f32> = Flint { lb: -1.0, ub: 1.0 };
        let neg_z = -z;
        assert_eq!(neg_z.lb, -1.0_f32);
        assert_eq!(neg_z.ub, 1.0_f32);
    }

    #[test]
    fn test_neg_negative_interval() {
        let n: Flint<f64> = Flint { lb: -5.0, ub: -3.0 };
        let neg_n = -n;
        assert_eq!(neg_n.lb, 3.0_f64);
        assert_eq!(neg_n.ub, 5.0_f64);
    }

    // ---- Addition ----

    #[test]
    fn test_add_exact_integers() {
        // integer intervals within exact representation range are zero-width;
        // addition of exact values stays exact (up to ULP rounding at boundaries)
        let sum = flint64!(1_i32) + flint64!(2_i32);
        assert_eq!(sum, 3_i32);
    }

    #[test]
    fn test_add_interval_growth() {
        // each addition widens the interval by at least 1 ULP on each side
        let w0 = width(flint64!(0.2_f64));
        let w1 = width(flint64!(0.2_f64) + flint64!(0.2_f64));
        assert!(w1 > w0, "interval should grow after addition");
    }

    #[test]
    fn test_add_captures_0p2_x3_equals_0p6() {
        // Regardless of native float behavior, the Flint interval for
        // 0.2 + 0.2 + 0.2 must overlap the exact value 0.6.
        let sum = flint32!(0.2_f32) + flint32!(0.2_f32) + flint32!(0.2_f32);
        assert_eq!(sum, 0.6_f32);
    }

    #[test]
    fn test_add_interval_contains_exact_result_f64() {
        // Classic f64 pitfall: 0.1 + 0.2 is not exactly 0.3 in IEEE 754.
        assert_ne!(0.1_f64 + 0.2_f64, 0.3_f64);
        // With Flint, the interval for 0.1 + 0.2 must contain 0.3.
        let sum = flint64!(0.1_f64) + flint64!(0.2_f64);
        assert_eq!(sum, 0.3_f64);
    }

    #[test]
    fn test_add_flintref_rhs() {
        let a = flint64!(1.0_f64);
        let b = flint64!(2.0_f64);
        assert_eq!(a + b.as_ref(), 3.0_f64);
    }

    #[test]
    fn test_add_assign() {
        let mut x = flint32!(1.0_f32);
        x += flint32!(2.0_f32);
        assert_eq!(x, 3.0_f32);
    }

    // ---- Subtraction ----

    #[test]
    fn test_sub_floats() {
        let diff = flint32!(0.6_f32) - flint32!(0.2_f32);
        assert_eq!(diff, 0.4_f32);
    }

    #[test]
    fn test_sub_exact_integers() {
        let diff = flint64!(5_i32) - flint64!(3_i32);
        assert_eq!(diff, 2_i32);
    }

    #[test]
    fn test_sub_assign() {
        let mut x = flint64!(5.0_f64);
        x -= flint64!(3.0_f64);
        assert_eq!(x, 2.0_f64);
    }

    // ---- Multiplication ----

    #[test]
    fn test_mul_positive() {
        let p = flint64!(3.0_f64) * flint64!(4.0_f64);
        assert_eq!(p, 12.0_f64);
    }

    #[test]
    fn test_mul_sign_change() {
        // [-2, 3] * [1, 2]: products are -4, -2, 3, 6 → result straddles [-4, 6]
        let a: Flint<f64> = Flint { lb: -2.0, ub: 3.0 };
        let b: Flint<f64> = Flint { lb: 1.0, ub: 2.0 };
        let p = a * b;
        assert!(p.lb <= -4.0_f64, "lb should be ≤ -4.0 (got {})", p.lb);
        assert!(p.ub >= 6.0_f64, "ub should be ≥ 6.0 (got {})", p.ub);
    }

    #[test]
    fn test_mul_assign() {
        let mut x = flint32!(3.0_f32);
        x *= flint32!(4.0_f32);
        assert_eq!(x, 12.0_f32);
    }

    // ---- Division ----

    #[test]
    fn test_div_third() {
        // 1/3 is not exactly representable; the interval must contain the true value
        let q = flint64!(1.0_f64) / flint64!(3.0_f64);
        assert_eq!(q, 1.0_f64 / 3.0_f64);
    }

    #[test]
    fn test_div_exact() {
        let q = flint64!(6_i32) / flint64!(2_i32);
        assert_eq!(q, 3_i32);
    }

    #[test]
    fn test_div_assign() {
        let mut x = flint32!(6.0_f32);
        x /= flint32!(2.0_f32);
        assert_eq!(x, 3.0_f32);
    }

    // ---- FlintArray ----

    fn arr_width_f32<const N: usize>(a: FlintArray<f32, N>) -> [f32; N] {
        let mut w = [0.0_f32; N];
        for i in 0..N {
            w[i] = a.ub[i] - a.lb[i];
        }
        w
    }

    #[test]
    fn test_array_neg() {
        let a = flint32_arr!(1.0_f32, -2.0_f32, 3.0_f32);
        let neg_a = -a;
        // lb should be ≤ -original_ub and ub ≥ -original_lb
        assert!(neg_a.lb[0] <= -a.ub[0] && neg_a.ub[0] >= -a.lb[0]);
        assert!(neg_a.lb[1] <= -a.ub[1] && neg_a.ub[1] >= -a.lb[1]);
        assert!(neg_a.lb[2] <= -a.ub[2] && neg_a.ub[2] >= -a.lb[2]);
    }

    #[test]
    fn test_array_add_exact_integers() {
        let a = flint32_arr!(1_i32, 2_i32, 3_i32);
        let b = flint32_arr!(4_i32, 5_i32, 6_i32);
        let sum = a + b;
        // exact integer addition must contain the true result
        assert!(sum.lb[0] <= 5.0_f32 && 5.0_f32 <= sum.ub[0]);
        assert!(sum.lb[1] <= 7.0_f32 && 7.0_f32 <= sum.ub[1]);
        assert!(sum.lb[2] <= 9.0_f32 && 9.0_f32 <= sum.ub[2]);
    }

    #[test]
    fn test_array_add_interval_growth() {
        // 0.2 + 0.2 interval must widen vs a single 0.2 interval
        let w0 = arr_width_f32(flint32_arr!(0.2_f32))[0];
        let w1 = arr_width_f32(flint32_arr!(0.2_f32) + flint32_arr!(0.2_f32))[0];
        assert!(w1 > w0, "array interval should grow after addition");
    }

    #[test]
    fn test_array_add_captures_0p1_plus_0p2_f64() {
        assert_ne!(0.1_f64 + 0.2_f64, 0.3_f64);
        let a = flint64_arr!(0.1_f64, 0.1_f64);
        let b = flint64_arr!(0.2_f64, 0.2_f64);
        let sum = a + b;
        assert!(sum.lb[0] <= 0.3_f64 && 0.3_f64 <= sum.ub[0]);
    }

    #[test]
    fn test_array_sub() {
        let a = flint32_arr!(0.6_f32, 1.0_f32);
        let b = flint32_arr!(0.2_f32, 0.5_f32);
        let diff = a - b;
        assert!(diff.lb[0] <= 0.4_f32 && 0.4_f32 <= diff.ub[0]);
        assert!(diff.lb[1] <= 0.5_f32 && 0.5_f32 <= diff.ub[1]);
    }

    #[test]
    fn test_array_mul_sign_change() {
        // element 0: [-2,3] * [1,2] → lb ≤ -4, ub ≥ 6
        let a = FlintArray::<f64, 1> { lb: [-2.0], ub: [3.0] };
        let b = FlintArray::<f64, 1> { lb: [1.0], ub: [2.0] };
        let p = a * b;
        assert!(p.lb[0] <= -4.0_f64, "lb should be ≤ -4.0 (got {})", p.lb[0]);
        assert!(p.ub[0] >= 6.0_f64, "ub should be ≥ 6.0 (got {})", p.ub[0]);
    }

    #[test]
    fn test_array_mul_positive() {
        let a = flint64_arr!(3.0_f64, 2.0_f64);
        let b = flint64_arr!(4.0_f64, 5.0_f64);
        let p = a * b;
        assert!(p.lb[0] <= 12.0_f64 && 12.0_f64 <= p.ub[0]);
        assert!(p.lb[1] <= 10.0_f64 && 10.0_f64 <= p.ub[1]);
    }

    #[test]
    fn test_array_div_third() {
        let a = flint64_arr!(1.0_f64, 2.0_f64);
        let b = flint64_arr!(3.0_f64, 4.0_f64);
        let q = a / b;
        assert!(q.lb[0] <= 1.0_f64 / 3.0_f64 && 1.0_f64 / 3.0_f64 <= q.ub[0]);
        assert!(q.lb[1] <= 0.5_f64 && 0.5_f64 <= q.ub[1]);
    }

    #[test]
    fn test_array_add_assign() {
        let mut a = flint32_arr!(1.0_f32, 2.0_f32);
        a += flint32_arr!(3.0_f32, 4.0_f32);
        assert!(a.lb[0] <= 4.0_f32 && 4.0_f32 <= a.ub[0]);
        assert!(a.lb[1] <= 6.0_f32 && 6.0_f32 <= a.ub[1]);
    }

    #[test]
    fn test_array_rhs_from_raw_array() {
        // Rhs: Into<FlintArray<f32,2>> should accept [f32; 2]
        let a = flint32_arr!(1.0_f32, 2.0_f32);
        let sum = a + [3.0_f32, 4.0_f32];
        assert!(sum.lb[0] <= 4.0_f32 && 4.0_f32 <= sum.ub[0]);
        assert!(sum.lb[1] <= 6.0_f32 && 6.0_f32 <= sum.ub[1]);
    }

    // ---- FlintVec ----

    #[test]
    fn test_vec_neg() {
        let v = flint32_vec![1.0_f32, -2.0_f32, 3.0_f32];
        let neg_v = -v.clone();
        for i in 0..3 {
            assert!(neg_v.lb[i] <= -v.ub[i] && neg_v.ub[i] >= -v.lb[i]);
        }
    }

    #[test]
    fn test_vec_add_exact_integers() {
        let a = flint32_vec![1, 2, 3];
        let b = flint32_vec![4, 5, 6];
        let sum = a + b;
        assert!(sum.lb[0] <= 5.0_f32 && 5.0_f32 <= sum.ub[0]);
        assert!(sum.lb[1] <= 7.0_f32 && 7.0_f32 <= sum.ub[1]);
        assert!(sum.lb[2] <= 9.0_f32 && 9.0_f32 <= sum.ub[2]);
    }

    #[test]
    fn test_vec_add_interval_growth() {
        let w0 = flint64_vec![0.2_f64].ub[0] - flint64_vec![0.2_f64].lb[0];
        let a = flint64_vec![0.2_f64];
        let b = flint64_vec![0.2_f64];
        let sum = a + b;
        let w1 = sum.ub[0] - sum.lb[0];
        assert!(w1 > w0, "vec interval should grow after addition");
    }

    #[test]
    fn test_vec_mul_sign_change() {
        let a = FlintVec::<f64> { lb: vec![-2.0], ub: vec![3.0] };
        let b = FlintVec::<f64> { lb: vec![1.0], ub: vec![2.0] };
        let p = a * b;
        assert!(p.lb[0] <= -4.0_f64);
        assert!(p.ub[0] >= 6.0_f64);
    }

    #[test]
    fn test_vec_div_third() {
        let a = flint64_vec![1.0_f64];
        let b = flint64_vec![3.0_f64];
        let q = a / b;
        assert!(q.lb[0] <= 1.0_f64 / 3.0_f64 && 1.0_f64 / 3.0_f64 <= q.ub[0]);
    }

    #[test]
    fn test_vec_add_assign() {
        let mut a = flint32_vec![1.0_f32, 2.0_f32];
        let b = flint32_vec![3.0_f32, 4.0_f32];
        a += b;
        assert!(a.lb[0] <= 4.0_f32 && 4.0_f32 <= a.ub[0]);
        assert!(a.lb[1] <= 6.0_f32 && 6.0_f32 <= a.ub[1]);
    }

    #[test]
    fn test_vec_chunked_remainder_length_9() {
        // length 9 = one full chunk of 8 + one scalar remainder
        let a = flint64_vec![1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let b = flint64_vec![2.0_f64, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        let sum = a + b;
        assert_eq!(sum.lb.len(), 9);
        for i in 0..9 {
            assert!(sum.lb[i] <= 3.0_f64 && 3.0_f64 <= sum.ub[i]);
        }
    }

    // ---- FlintView as RHS ----

    #[test]
    fn test_vec_add_view_rhs() {
        let a = flint32_vec![1.0_f32, 2.0_f32];
        let b = flint32_vec![3.0_f32, 4.0_f32];
        let view = FlintView { lb: &b.lb, ub: &b.ub };
        let sum = a + view;
        assert!(sum.lb[0] <= 4.0_f32 && 4.0_f32 <= sum.ub[0]);
        assert!(sum.lb[1] <= 6.0_f32 && 6.0_f32 <= sum.ub[1]);
    }

    #[test]
    fn test_view_neg() {
        let v = flint32_vec![1.0_f32, -2.0_f32];
        let view = FlintView { lb: &v.lb, ub: &v.ub };
        let neg_view = -view;
        assert!(neg_view.lb[0] <= -v.ub[0] && neg_view.ub[0] >= -v.lb[0]);
        assert!(neg_view.lb[1] <= -v.ub[1] && neg_view.ub[1] >= -v.lb[1]);
    }

    #[test]
    fn test_view_add() {
        let a = flint64_vec![1.0_f64, 2.0_f64];
        let b = flint64_vec![3.0_f64, 4.0_f64];
        let va = FlintView { lb: &a.lb, ub: &a.ub };
        let vb = FlintView { lb: &b.lb, ub: &b.ub };
        let sum = va + vb;
        assert!(sum.lb[0] <= 4.0_f64 && 4.0_f64 <= sum.ub[0]);
        assert!(sum.lb[1] <= 6.0_f64 && 6.0_f64 <= sum.ub[1]);
    }

    // ---- FlintMut scalar arithmetic ----

    #[test]
    fn test_mut_neg() {
        let a = flint64!(2.0_f64);
        let mut lb = a.lb;
        let mut ub = a.ub;
        let m = FlintMut { lb: &mut lb, ub: &mut ub };
        let neg = -m;
        assert!(neg.lb <= -2.0_f64 && -2.0_f64 <= neg.ub);
        assert!(neg.lb < 0.0 && neg.ub < 0.0);
    }

    #[test]
    fn test_mut_add_sub() {
        let a = flint64!(1.0_f64);
        let b = flint64!(2.0_f64);
        let mut lb = a.lb;
        let mut ub = a.ub;
        let m = FlintMut { lb: &mut lb, ub: &mut ub };
        let sum = m + b;
        assert!(sum.lb <= 3.0_f64 && 3.0_f64 <= sum.ub);

        let mut lb2 = a.lb;
        let mut ub2 = a.ub;
        let m2 = FlintMut { lb: &mut lb2, ub: &mut ub2 };
        let diff = m2 - flint64!(0.5_f64);
        assert!(diff.lb <= 0.5_f64 && 0.5_f64 <= diff.ub);
    }

    #[test]
    fn test_mut_mul_div() {
        let a = flint64!(3.0_f64);
        let mut lb = a.lb;
        let mut ub = a.ub;
        let m = FlintMut { lb: &mut lb, ub: &mut ub };
        let prod = m * flint64!(2.0_f64);
        assert!(prod.lb <= 6.0_f64 && 6.0_f64 <= prod.ub);

        let mut lb2 = a.lb;
        let mut ub2 = a.ub;
        let m2 = FlintMut { lb: &mut lb2, ub: &mut ub2 };
        let quot = m2 / flint64!(2.0_f64);
        assert!(quot.lb <= 1.5_f64 && 1.5_f64 <= quot.ub);
    }

    #[test]
    fn test_mut_assign_ops() {
        let a = flint64!(1.0_f64);
        let mut lb = a.lb;
        let mut ub = a.ub;

        // add_assign
        {
            let mut m = FlintMut { lb: &mut lb, ub: &mut ub };
            m += flint64!(2.0_f64);
        }
        assert!(lb <= 3.0_f64 && 3.0_f64 <= ub);

        // sub_assign
        {
            let mut m = FlintMut { lb: &mut lb, ub: &mut ub };
            m -= flint64!(1.0_f64);
        }
        assert!(lb <= 2.0_f64 && 2.0_f64 <= ub);

        // mul_assign
        {
            let mut m = FlintMut { lb: &mut lb, ub: &mut ub };
            m *= flint64!(3.0_f64);
        }
        assert!(lb <= 6.0_f64 && 6.0_f64 <= ub);

        // div_assign
        {
            let mut m = FlintMut { lb: &mut lb, ub: &mut ub };
            m /= flint64!(2.0_f64);
        }
        assert!(lb <= 3.0_f64 && 3.0_f64 <= ub);
    }

    #[test]
    fn test_mut_assign_writes_through() {
        // Verify the assign op actually mutates the underlying floats,
        // not just local copies.
        let mut val_lb = 1.0_f32.nd();
        let mut val_ub = 1.0_f32.nu();
        let original_lb = val_lb;
        {
            let mut m = FlintMut { lb: &mut val_lb, ub: &mut val_ub };
            m += flint32!(1.0_f32);
        }
        assert!(val_lb != original_lb, "lb should have changed after add_assign");
        assert!(val_lb <= 2.0_f32 && 2.0_f32 <= val_ub);
    }

    // ---- FlintViewMut array arithmetic ----

    #[test]
    fn test_view_mut_neg() {
        let v = flint64_vec![1.0_f64, -2.0_f64];
        let mut lb = v.lb.clone();
        let mut ub = v.ub.clone();
        let vm = FlintViewMut { lb: &mut lb, ub: &mut ub };
        let neg = -vm;
        assert!(neg.lb[0] <= -1.0_f64 && -1.0_f64 <= neg.ub[0]);
        assert!(neg.lb[1] <= 2.0_f64 && 2.0_f64 <= neg.ub[1]);
    }

    #[test]
    fn test_view_mut_add_matches_view() {
        // FlintViewMut + rhs should give the same result as FlintView + rhs
        let a = flint64_vec![1.0_f64, 2.0_f64, 3.0_f64];
        let b = flint64_vec![4.0_f64, 5.0_f64, 6.0_f64];

        let va = FlintView { lb: &a.lb, ub: &a.ub };
        let vb = FlintView { lb: &b.lb, ub: &b.ub };
        let expected = va + vb;

        let mut lb_m = a.lb.clone();
        let mut ub_m = a.ub.clone();
        let vma = FlintViewMut { lb: &mut lb_m, ub: &mut ub_m };
        let vb2 = FlintView { lb: &b.lb, ub: &b.ub };
        let result = vma + vb2;

        assert_eq!(expected.lb, result.lb);
        assert_eq!(expected.ub, result.ub);
    }

    #[test]
    fn test_view_mut_add_assign() {
        let a = flint64_vec![1.0_f64, 2.0_f64, 3.0_f64];
        let b = flint64_vec![4.0_f64, 5.0_f64, 6.0_f64];
        let mut lb = a.lb.clone();
        let mut ub = a.ub.clone();
        {
            let mut vm = FlintViewMut { lb: &mut lb, ub: &mut ub };
            vm += FlintView { lb: &b.lb, ub: &b.ub };
        }
        assert!(lb[0] <= 5.0_f64 && 5.0_f64 <= ub[0]);
        assert!(lb[1] <= 7.0_f64 && 7.0_f64 <= ub[1]);
        assert!(lb[2] <= 9.0_f64 && 9.0_f64 <= ub[2]);
    }

    #[test]
    fn test_view_mut_sub_assign() {
        let a = flint64_vec![5.0_f64, 6.0_f64];
        let b = flint64_vec![1.0_f64, 2.0_f64];
        let mut lb = a.lb.clone();
        let mut ub = a.ub.clone();
        {
            let mut vm = FlintViewMut { lb: &mut lb, ub: &mut ub };
            vm -= FlintView { lb: &b.lb, ub: &b.ub };
        }
        assert!(lb[0] <= 4.0_f64 && 4.0_f64 <= ub[0]);
        assert!(lb[1] <= 4.0_f64 && 4.0_f64 <= ub[1]);
    }

    #[test]
    fn test_view_mut_mul_assign() {
        let a = flint64_vec![2.0_f64, 3.0_f64];
        let b = flint64_vec![4.0_f64, 5.0_f64];
        let mut lb = a.lb.clone();
        let mut ub = a.ub.clone();
        {
            let mut vm = FlintViewMut { lb: &mut lb, ub: &mut ub };
            vm *= FlintView { lb: &b.lb, ub: &b.ub };
        }
        assert!(lb[0] <= 8.0_f64 && 8.0_f64 <= ub[0]);
        assert!(lb[1] <= 15.0_f64 && 15.0_f64 <= ub[1]);
    }

    #[test]
    fn test_view_mut_div_assign() {
        let a = flint64_vec![6.0_f64, 9.0_f64];
        let b = flint64_vec![2.0_f64, 3.0_f64];
        let mut lb = a.lb.clone();
        let mut ub = a.ub.clone();
        {
            let mut vm = FlintViewMut { lb: &mut lb, ub: &mut ub };
            vm /= FlintView { lb: &b.lb, ub: &b.ub };
        }
        assert!(lb[0] <= 3.0_f64 && 3.0_f64 <= ub[0]);
        assert!(lb[1] <= 3.0_f64 && 3.0_f64 <= ub[1]);
    }

    #[test]
    fn test_view_mut_assign_writes_through() {
        // Verify the assign op mutates the underlying vec data
        let a = flint32_vec![1.0_f32, 2.0_f32, 3.0_f32];
        let b = flint32_vec![1.0_f32, 1.0_f32, 1.0_f32];
        let mut lb = a.lb.clone();
        let mut ub = a.ub.clone();
        let original_lb0 = lb[0];
        {
            let mut vm = FlintViewMut { lb: &mut lb, ub: &mut ub };
            vm += FlintView { lb: &b.lb, ub: &b.ub };
        }
        assert!(lb[0] != original_lb0, "lb[0] should have changed");
        assert!(lb[0] <= 2.0_f32 && 2.0_f32 <= ub[0]);
        assert!(lb[1] <= 3.0_f32 && 3.0_f32 <= ub[1]);
        assert!(lb[2] <= 4.0_f32 && 4.0_f32 <= ub[2]);
    }

    // ---- Broadcasting: FlintArray + scalar (array-on-left) ----

    #[test]
    fn test_array_add_scalar() {
        let arr = flint32_arr!(1, 2, 3, 4);
        let result = arr + flint32!(10_i32);
        for (i, e) in [11.0_f32, 12.0, 13.0, 14.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_array_sub_scalar() {
        let arr = flint32_arr!(10, 20, 30, 40);
        let result = arr - flint32!(5_i32);
        for (i, e) in [5.0_f32, 15.0, 25.0, 35.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_array_mul_scalar() {
        let arr = flint64_arr!(1, 2, 3, 4);
        let result = arr * flint64!(3_i32);
        for (i, e) in [3.0_f64, 6.0, 9.0, 12.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_array_div_scalar() {
        let arr = flint64_arr!(4, 8, 12, 16);
        let result = arr / flint64!(4_i32);
        for (i, e) in [1.0_f64, 2.0, 3.0, 4.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_array_add_assign_scalar() {
        let mut arr = flint32_arr!(1, 2, 3, 4);
        arr += flint32!(10_i32);
        for (i, e) in [11.0_f32, 12.0, 13.0, 14.0].iter().enumerate() {
            assert!(arr.lb[i] <= *e && *e <= arr.ub[i]);
        }
    }

    #[test]
    fn test_array_sub_assign_scalar() {
        let mut arr = flint64_arr!(10, 20, 30);
        arr -= flint64!(5_i32);
        for (i, e) in [5.0_f64, 15.0, 25.0].iter().enumerate() {
            assert!(arr.lb[i] <= *e && *e <= arr.ub[i]);
        }
    }

    #[test]
    fn test_array_mul_assign_scalar() {
        let mut arr = flint32_arr!(1, 2, 3);
        arr *= flint32!(4_i32);
        for (i, e) in [4.0_f32, 8.0, 12.0].iter().enumerate() {
            assert!(arr.lb[i] <= *e && *e <= arr.ub[i]);
        }
    }

    #[test]
    fn test_array_div_assign_scalar() {
        let mut arr = flint64_arr!(6, 12, 18);
        arr /= flint64!(3_i32);
        for (i, e) in [2.0_f64, 4.0, 6.0].iter().enumerate() {
            assert!(arr.lb[i] <= *e && *e <= arr.ub[i]);
        }
    }

    // ---- Broadcasting: scalar + FlintArray (scalar-on-left) ----

    #[test]
    fn test_scalar_add_array() {
        let arr = flint32_arr!(1, 2, 3, 4);
        let result = flint32!(10_i32) + arr;
        for (i, e) in [11.0_f32, 12.0, 13.0, 14.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_sub_array() {
        // scalar - arr[i] for each i (non-commutative)
        let arr = flint32_arr!(1, 2, 3, 4);
        let result = flint32!(10_i32) - arr;
        for (i, e) in [9.0_f32, 8.0, 7.0, 6.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_mul_array() {
        let arr = flint64_arr!(1, 2, 3, 4);
        let result = flint64!(3_i32) * arr;
        for (i, e) in [3.0_f64, 6.0, 9.0, 12.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_div_array() {
        // scalar / arr[i] for each i (non-commutative)
        let arr = flint64_arr!(1, 2, 4, 8);
        let result = flint64!(8_i32) / arr;
        for (i, e) in [8.0_f64, 4.0, 2.0, 1.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_sub_array_asymmetric() {
        // scalar - arr ≠ arr - scalar when values differ
        let arr = flint32_arr!(1, 2, 3);
        let s = flint32!(2_i32);
        let arr_minus_s = arr - s;  // [1, 0, -1]
        let s_minus_arr = s - arr;  // [1, 0, -1] reversed sign on arr side... actually [1, 0, -1]
        // element 2: arr[2]-s = 1, s-arr[2] = -1
        assert!(arr_minus_s.lb[2] <= 1.0_f32 && 1.0_f32 <= arr_minus_s.ub[2]);
        assert!(s_minus_arr.lb[2] <= -1.0_f32 && -1.0_f32 <= s_minus_arr.ub[2]);
    }

    // ---- Broadcasting: FlintVec + scalar (both directions) ----

    #[test]
    fn test_vec_add_scalar() {
        let v = flint32_vec![1, 2, 3, 4];
        let result = v + flint32!(10_i32);
        for (i, e) in [11.0_f32, 12.0, 13.0, 14.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_vec_sub_scalar() {
        let v = flint64_vec![10, 20, 30];
        let result = v - flint64!(5_i32);
        for (i, e) in [5.0_f64, 15.0, 25.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_vec_mul_scalar() {
        let v = flint32_vec![1, 2, 3];
        let result = v * flint32!(4_i32);
        for (i, e) in [4.0_f32, 8.0, 12.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_vec_div_scalar() {
        let v = flint64_vec![4, 8, 12];
        let result = v / flint64!(4_i32);
        for (i, e) in [1.0_f64, 2.0, 3.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_vec_add_assign_scalar() {
        let mut v = flint32_vec![1, 2, 3];
        v += flint32!(10_i32);
        for (i, e) in [11.0_f32, 12.0, 13.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_vec_sub_assign_scalar() {
        let mut v = flint64_vec![10, 20, 30];
        v -= flint64!(5_i32);
        for (i, e) in [5.0_f64, 15.0, 25.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_vec_mul_assign_scalar() {
        let mut v = flint32_vec![1, 2, 3];
        v *= flint32!(3_i32);
        for (i, e) in [3.0_f32, 6.0, 9.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_vec_div_assign_scalar() {
        let mut v = flint64_vec![6, 12, 18];
        v /= flint64!(3_i32);
        for (i, e) in [2.0_f64, 4.0, 6.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_scalar_add_vec() {
        let v = flint32_vec![1, 2, 3];
        let result = flint32!(10_i32) + v;
        for (i, e) in [11.0_f32, 12.0, 13.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_sub_vec() {
        let v = flint32_vec![1, 2, 3];
        let result = flint32!(10_i32) - v;
        for (i, e) in [9.0_f32, 8.0, 7.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_mul_vec() {
        let v = flint64_vec![1, 2, 3];
        let result = flint64!(4_i32) * v;
        for (i, e) in [4.0_f64, 8.0, 12.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_div_vec() {
        let v = flint64_vec![1, 2, 3, 4];
        let result = flint64!(12_i32) / v;
        for (i, e) in [12.0_f64, 6.0, 4.0, 3.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    // test that chunked SIMD + scalar remainder both fire for scalar broadcast
    #[test]
    fn test_vec_scalar_broadcast_long() {
        let n = 9_usize;
        let v = flint32_vec![1, 1, 1, 1, 1, 1, 1, 1, 1];
        let result = v + flint32!(5_i32);
        assert_eq!(result.lb.len(), n);
        for i in 0..n {
            assert!(result.lb[i] <= 6.0_f32 && 6.0_f32 <= result.ub[i]);
        }
    }

    // ---- Broadcasting: FlintView + scalar (both directions) ----

    #[test]
    fn test_view_add_scalar() {
        let v = flint64_vec![1, 2, 3, 4];
        let view = FlintView { lb: &v.lb, ub: &v.ub };
        let result = view + flint64!(10_i32);
        for (i, e) in [11.0_f64, 12.0, 13.0, 14.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_view_sub_scalar() {
        let v = flint32_vec![10, 20, 30];
        let view = FlintView { lb: &v.lb, ub: &v.ub };
        let result = view - flint32!(5_i32);
        for (i, e) in [5.0_f32, 15.0, 25.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_add_view() {
        let v = flint32_vec![1, 2, 3];
        let view = FlintView { lb: &v.lb, ub: &v.ub };
        let result = flint32!(10_i32) + view;
        for (i, e) in [11.0_f32, 12.0, 13.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_scalar_sub_view() {
        let v = flint64_vec![1, 2, 3];
        let view = FlintView { lb: &v.lb, ub: &v.ub };
        let result = flint64!(10_i32) - view;
        for (i, e) in [9.0_f64, 8.0, 7.0].iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    // ---- Broadcasting: FlintViewMut assign ops ----

    #[test]
    fn test_viewmut_add_assign_scalar() {
        let mut v = flint32_vec![1, 2, 3];
        {
            let mut vm = FlintViewMut { lb: &mut v.lb, ub: &mut v.ub };
            vm += flint32!(10_i32);
        }
        for (i, e) in [11.0_f32, 12.0, 13.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_viewmut_sub_assign_scalar() {
        let mut v = flint64_vec![10, 20, 30];
        {
            let mut vm = FlintViewMut { lb: &mut v.lb, ub: &mut v.ub };
            vm -= flint64!(5_i32);
        }
        for (i, e) in [5.0_f64, 15.0, 25.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_viewmut_mul_assign_scalar() {
        let mut v = flint32_vec![1, 2, 3];
        {
            let mut vm = FlintViewMut { lb: &mut v.lb, ub: &mut v.ub };
            vm *= flint32!(4_i32);
        }
        for (i, e) in [4.0_f32, 8.0, 12.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    #[test]
    fn test_viewmut_div_assign_scalar() {
        let mut v = flint64_vec![6, 12, 18];
        {
            let mut vm = FlintViewMut { lb: &mut v.lb, ub: &mut v.ub };
            vm /= flint64!(3_i32);
        }
        for (i, e) in [2.0_f64, 4.0, 6.0].iter().enumerate() {
            assert!(v.lb[i] <= *e && *e <= v.ub[i]);
        }
    }

    // ---- Row/col-wise 4→16 methods ----

    #[test]
    fn test_row_wise_add_f32() {
        // each row i gets +rhs[i]
        let mat = flint32_arr!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        let rhs = flint32_arr!(10, 20, 30, 40);
        let result = mat.row_wise_add(rhs);
        let expected = [11.0_f32, 12.0, 13.0, 14.0,
                        25.0,     26.0, 27.0, 28.0,
                        39.0,     40.0, 41.0, 42.0,
                        53.0,     54.0, 55.0, 56.0];
        for (i, e) in expected.iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i],
                    "row_wise_add[{i}]: expected {e}, got [{}, {}]", result.lb[i], result.ub[i]);
        }
    }

    #[test]
    fn test_col_wise_add_f32() {
        // each col j gets +rhs[j]
        let mat = flint32_arr!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        let rhs = flint32_arr!(10, 20, 30, 40);
        let result = mat.col_wise_add(rhs);
        let expected = [11.0_f32, 22.0, 33.0, 44.0,
                        15.0,     26.0, 37.0, 48.0,
                        19.0,     30.0, 41.0, 52.0,
                        23.0,     34.0, 45.0, 56.0];
        for (i, e) in expected.iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i],
                    "col_wise_add[{i}]: expected {e}, got [{}, {}]", result.lb[i], result.ub[i]);
        }
    }

    #[test]
    fn test_row_wise_sub_f64() {
        // mat - splat_row(rhs): each row i subtracts rhs[i]
        let mat = flint64_arr!(5, 5, 5, 5, 10, 10, 10, 10, 15, 15, 15, 15, 20, 20, 20, 20);
        let rhs = flint64_arr!(1, 2, 3, 4);
        let result = mat.row_wise_sub(rhs);
        let expected = [4.0_f64, 4.0, 4.0, 4.0,
                        8.0,     8.0, 8.0, 8.0,
                        12.0,    12.0, 12.0, 12.0,
                        16.0,    16.0, 16.0, 16.0];
        for (i, e) in expected.iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_col_wise_mul_f32() {
        // col j is scaled by rhs[j]
        let mat = flint32_arr!(1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4);
        let rhs = flint32_arr!(1, 2, 3, 4);
        let result = mat.col_wise_mul(rhs);
        let expected = [1.0_f32, 2.0, 3.0, 4.0,
                        2.0,     4.0, 6.0, 8.0,
                        3.0,     6.0, 9.0, 12.0,
                        4.0,     8.0, 12.0, 16.0];
        for (i, e) in expected.iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_row_wise_div_f64() {
        let mat = flint64_arr!(2, 4, 6, 8, 3, 6, 9, 12, 4, 8, 12, 16, 5, 10, 15, 20);
        let rhs = flint64_arr!(1, 3, 4, 5);
        let result = mat.row_wise_div(rhs);
        let expected = [2.0_f64, 4.0, 6.0, 8.0,
                        1.0,     2.0, 3.0, 4.0,
                        1.0,     2.0, 3.0, 4.0,
                        1.0,     2.0, 3.0, 4.0];
        for (i, e) in expected.iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
    }

    #[test]
    fn test_col_wise_sub_div_f32() {
        // col_wise_sub: mat[i*4+j] - rhs[j]
        let mat = flint32_arr!(5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8);
        let rhs = flint32_arr!(1, 2, 3, 4);
        let result = mat.col_wise_sub(rhs);
        let expected = [4.0_f32, 4.0, 4.0, 4.0,
                        4.0,     4.0, 4.0, 4.0,
                        4.0,     4.0, 4.0, 4.0,
                        4.0,     4.0, 4.0, 4.0];
        for (i, e) in expected.iter().enumerate() {
            assert!(result.lb[i] <= *e && *e <= result.ub[i]);
        }
        // col_wise_div: mat[i*4+j] / rhs[j], rhs = [1,2,4,8]
        let rhs2 = flint32_arr!(1, 2, 4, 8);
        let mat2 = flint32_arr!(2, 4, 8, 16, 2, 4, 8, 16, 2, 4, 8, 16, 2, 4, 8, 16);
        let result2 = mat2.col_wise_div(rhs2);
        let expected2 = [2.0_f32; 16];
        for (i, e) in expected2.iter().enumerate() {
            assert!(result2.lb[i] <= *e && *e <= result2.ub[i]);
        }
    }

    // ---- Division by an interval containing zero ----

    const EVERYTHING: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
    const TINY: f64 = 5e-324;

    fn div_bounds(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let q = Flint { lb: a.0, ub: a.1 } / Flint { lb: b.0, ub: b.1 };
        (q.lb, q.ub)
    }

    #[test]
    fn test_div_by_interval_containing_zero() {
        for a in [(1.0, 2.0), (-2.0, -1.0), (-1.0, 1.0)] {
            assert_eq!(EVERYTHING, div_bounds(a, (-1.0, 2.0)));
        }
        // 0 divided by anything but 0 is 0
        assert_eq!((-TINY, TINY), div_bounds((0.0, 0.0), (-1.0, 2.0)));
    }

    #[test]
    fn test_div_by_interval_touching_zero() {
        for b in [(0.0, 1.0), (-0.0, 1.0)] {
            let q = div_bounds((1.0, 2.0), b);
            assert_eq!((1.0.nd(), f64::INFINITY), q);
        }
        for b in [(-1.0, 0.0), (-1.0, -0.0)] {
            let q = div_bounds((1.0, 2.0), b);
            assert_eq!((f64::NEG_INFINITY, (-1.0).nu()), q);
        }
        assert_eq!(EVERYTHING, div_bounds((1.0, 2.0), (0.0, 0.0)));
    }

    #[test]
    fn test_div_by_smallest_nonzero_is_not_special() {
        let q = div_bounds((1.0, 1.0), (TINY, 1.0));
        assert_eq!((1.0.nd(), f64::INFINITY), q);
        let q = div_bounds((1.0, 1.0), (-1.0, -TINY));
        assert_eq!((f64::NEG_INFINITY, (-1.0).nu()), q);
    }

    #[test]
    fn test_div_nan_and_zero() {
        let nan = (f64::NAN, f64::NAN);
        for (a, b) in [(nan, (-1.0, 1.0)), (nan, (0.0, 0.0)), ((1.0, 2.0), nan)] {
            let q = div_bounds(a, b);
            assert!(q.0.is_nan() && q.1.is_nan());
        }
    }

    #[test]
    fn test_div_by_zero_all_scalar_forms() {
        let one = Flint::<f64> { lb: 1.0, ub: 1.0 };
        let zero = Flint::<f64> { lb: -1.0, ub: 1.0 };
        let q = one.as_ref() / zero;
        assert_eq!(EVERYTHING, (q.lb, q.ub));
        let mut q = one;
        q /= zero;
        assert_eq!(EVERYTHING, (q.lb, q.ub));
        let mut x = one;
        let q = x.as_mut() / zero;
        assert_eq!(EVERYTHING, (q.lb, q.ub));
        let mut m = x.as_mut();
        m /= zero;
        assert_eq!(EVERYTHING, (x.lb, x.ub));
        let q = Flint::<f32> { lb: 1.0, ub: 1.0 } / Flint::<f32> { lb: -1.0, ub: 1.0 };
        assert_eq!((f32::NEG_INFINITY, f32::INFINITY), (q.lb, q.ub));
    }

    // ---- Array division, checked against the scalar ----

    // 15 elements: 8 in the SIMD lanes, 7 in the remainder. The 7 cases repeat,
    // so each is in both parts; rotating the divisors covers all 49 pairs.
    macro_rules! array_division_tests {
        ($name:ident, $T:ident) => {
            mod $name {
                use super::*;

                const N: usize = 15;
                const NAN: $T = $T::NAN;
                const INF: $T = $T::INFINITY;
                const NUMERATORS: [($T, $T); 7] = [
                    (1.0, 2.0),
                    (-2.0, -1.0),
                    (-1.0, 1.0),
                    (0.0, 0.0),
                    ($T::MAX, INF),
                    (-INF, INF),
                    (NAN, NAN),
                ];
                const DIVISORS: [($T, $T); 7] = [
                    (1.0, 2.0),
                    (-2.0, -1.0),
                    (-1.0, 2.0),
                    (0.0, 1.0),
                    (-1.0, -0.0),
                    (0.0, 0.0),
                    (NAN, NAN),
                ];

                fn flint((lb, ub): ($T, $T)) -> Flint<$T> {
                    Flint { lb, ub }
                }

                fn array<const M: usize>(cases: [($T, $T); 7], shift: usize) -> FlintArray<$T, M> {
                    FlintArray {
                        lb: std::array::from_fn(|i| cases[(i + shift) % 7].0),
                        ub: std::array::from_fn(|i| cases[(i + shift) % 7].1),
                    }
                }

                fn vec(cases: [($T, $T); 7], shift: usize) -> FlintVec<$T> {
                    let a = array::<N>(cases, shift);
                    FlintVec {
                        lb: a.lb.to_vec(),
                        ub: a.ub.to_vec(),
                    }
                }

                /// Check that element i of the result is `a(i) / b(i)`.
                fn check(
                    lb: &[$T],
                    ub: &[$T],
                    a: impl Fn(usize) -> Flint<$T>,
                    b: impl Fn(usize) -> Flint<$T>,
                ) {
                    let same = |x: $T, y: $T| x == y || (x.is_nan() && y.is_nan());
                    for i in 0..lb.len() {
                        let q = a(i) / b(i);
                        assert!(
                            same(q.lb, lb[i]) && same(q.ub, ub[i]),
                            "element {i}: scalar [{}, {}], array [{}, {}]",
                            q.lb,
                            q.ub,
                            lb[i],
                            ub[i]
                        );
                    }
                }

                #[test]
                fn test_div_flintarray_matches_scalar() {
                    let num = |i: usize| flint(NUMERATORS[i % 7]);
                    let a = array::<N>(NUMERATORS, 0);
                    for k in 0..7 {
                        let den = |i: usize| flint(DIVISORS[(i + k) % 7]);
                        let b = array::<N>(DIVISORS, k);
                        let q = a / b;
                        check(&q.lb, &q.ub, num, den);
                        let mut q = a;
                        q /= b;
                        check(&q.lb, &q.ub, num, den);
                        let q = a / den(0);
                        check(&q.lb, &q.ub, num, |_| den(0));
                        let mut q = a;
                        q /= den(0);
                        check(&q.lb, &q.ub, num, |_| den(0));
                        let q = num(k) / array::<N>(DIVISORS, 0);
                        check(&q.lb, &q.ub, |_| num(k), |i| flint(DIVISORS[i % 7]));
                    }
                }

                #[test]
                fn test_div_flintvec_matches_scalar() {
                    let num = |i: usize| flint(NUMERATORS[i % 7]);
                    for k in 0..7 {
                        let den = |i: usize| flint(DIVISORS[(i + k) % 7]);
                        let q = vec(NUMERATORS, 0) / vec(DIVISORS, k);
                        check(&q.lb, &q.ub, num, den);
                        let mut q = vec(NUMERATORS, 0);
                        q /= vec(DIVISORS, k);
                        check(&q.lb, &q.ub, num, den);
                        let q = vec(NUMERATORS, 0) / den(0);
                        check(&q.lb, &q.ub, num, |_| den(0));
                        let mut q = vec(NUMERATORS, 0);
                        q /= den(0);
                        check(&q.lb, &q.ub, num, |_| den(0));
                        let q = num(k) / vec(DIVISORS, 0);
                        check(&q.lb, &q.ub, |_| num(k), |i| flint(DIVISORS[i % 7]));
                    }
                }

                #[test]
                fn test_div_flintview_matches_scalar() {
                    let num = |i: usize| flint(NUMERATORS[i % 7]);
                    let a = vec(NUMERATORS, 0);
                    for k in 0..7 {
                        let den = |i: usize| flint(DIVISORS[(i + k) % 7]);
                        let b = vec(DIVISORS, k);
                        let q = FlintView::<$T> {
                            lb: &a.lb,
                            ub: &a.ub,
                        } / FlintView::<$T> {
                            lb: &b.lb,
                            ub: &b.ub,
                        };
                        check(&q.lb, &q.ub, num, den);
                        let q = FlintView::<$T> {
                            lb: &a.lb,
                            ub: &a.ub,
                        } / den(0);
                        check(&q.lb, &q.ub, num, |_| den(0));
                        let q = num(k)
                            / FlintView::<$T> {
                                lb: &b.lb,
                                ub: &b.ub,
                            };
                        check(&q.lb, &q.ub, |_| num(k), den);
                    }
                }

                #[test]
                fn test_div_flintviewmut_matches_scalar() {
                    let num = |i: usize| flint(NUMERATORS[i % 7]);
                    for k in 0..7 {
                        let den = |i: usize| flint(DIVISORS[(i + k) % 7]);
                        let mut a = vec(NUMERATORS, 0);
                        let q = FlintViewMut::<$T> {
                            lb: &mut a.lb,
                            ub: &mut a.ub,
                        } / vec(DIVISORS, k);
                        check(&q.lb, &q.ub, num, den);
                        let q = FlintViewMut::<$T> {
                            lb: &mut a.lb,
                            ub: &mut a.ub,
                        } / den(0);
                        check(&q.lb, &q.ub, num, |_| den(0));
                        let mut m = FlintViewMut::<$T> {
                            lb: &mut a.lb,
                            ub: &mut a.ub,
                        };
                        m /= vec(DIVISORS, k);
                        check(&a.lb, &a.ub, num, den);
                        let mut a = vec(NUMERATORS, 0);
                        let mut m = FlintViewMut::<$T> {
                            lb: &mut a.lb,
                            ub: &mut a.ub,
                        };
                        m /= den(0);
                        check(&a.lb, &a.ub, num, |_| den(0));
                    }
                }

                #[test]
                fn test_div_row_col_wise_matches_scalar() {
                    for j in 0..7 {
                        let num = |i: usize| flint(NUMERATORS[(i + j) % 7]);
                        let a = array::<16>(NUMERATORS, j);
                        for k in 0..7 {
                            let den = |i: usize| flint(DIVISORS[(i + k) % 7]);
                            let b = array::<4>(DIVISORS, k);
                            let q = a.row_wise_div(b);
                            check(&q.lb, &q.ub, num, |i| den(i / 4));
                            let q = a.col_wise_div(b);
                            check(&q.lb, &q.ub, num, |i| den(i % 4));
                        }
                    }
                }

                #[test]
                fn test_div_array_by_interval_containing_zero() {
                    let q = vec([(1.0, 1.0); 7], 0) / vec([(-1.0, 1.0); 7], 0);
                    assert_eq!(vec![-INF; N], q.lb);
                    assert_eq!(vec![INF; N], q.ub);
                }
            }
        };
    }

    array_division_tests!(div_f32, f32);
    array_division_tests!(div_f64, f64);

    // ---- Overflow ----

    #[test]
    fn test_overflow_is_contained() {
        let big: Flint<f64> = 1e308.into();
        let max: Flint<f64> = f64::MAX.into();
        for f in [big * 10.0, max + max, max - (-max), big / 0.1] {
            assert_eq!((f64::MAX, f64::INFINITY), (f.lb, f.ub));
        }
        for f in [-big * 10.0, -max - max, -max + (-max), -big / 0.1] {
            assert_eq!((f64::NEG_INFINITY, f64::MIN), (f.lb, f.ub));
        }
    }

    #[test]
    fn test_array_overflow_matches_scalar() {
        // 11 elements: 8 in the SIMD lanes, 3 in the remainder
        let x: Vec<f64> = (0..11)
            .map(|i| if i % 2 == 0 { 1e308 } else { -1e308 })
            .collect();
        let a = FlintVec::<f64> {
            lb: x.nd(),
            ub: x.nu(),
        };
        let ten: Flint<f64> = 10.0.into();
        let result = a * ten;
        for (i, x) in x.iter().enumerate() {
            let expected = Flint::<f64>::from(*x) * ten;
            assert_eq!((expected.lb, expected.ub), (result.lb[i], result.ub[i]));
            assert!(expected.lb.is_finite() || expected.ub.is_finite());
        }
    }

    // ---- [-inf, inf] times zero ----

    #[test]
    fn test_mul_everything_by_zero_is_everything() {
        let everything = Flint::<f64> { lb: EVERYTHING.0, ub: EVERYTHING.1 };
        for zero in [(0.0, 0.0), (-0.0, 0.0), (-0.0, -0.0)] {
            let zero = Flint::<f64> { lb: zero.0, ub: zero.1 };
            for p in [everything * zero, zero * everything] {
                assert_eq!(EVERYTHING, (p.lb, p.ub));
            }
        }
        let p = Flint::<f32> { lb: f32::NEG_INFINITY, ub: f32::INFINITY } * 0;
        assert_eq!((f32::NEG_INFINITY, f32::INFINITY), (p.lb, p.ub));
    }

    #[test]
    fn test_mul_one_sided_infinity_by_zero_is_near_zero() {
        for f in [f64::INFINITY, f64::NEG_INFINITY] {
            let p = Flint::<f64>::from(f) * 0;
            assert_eq!((-TINY, TINY), (p.lb, p.ub));
        }
    }

    #[test]
    fn test_mul_nan_is_nan() {
        let nan = Flint::<f64> { lb: f64::NAN, ub: f64::NAN };
        let everything = Flint::<f64> { lb: EVERYTHING.0, ub: EVERYTHING.1 };
        for other in [everything, 0.into(), 1.into(), nan] {
            for p in [nan * other, other * nan] {
                assert!(p.lb.is_nan() && p.ub.is_nan());
            }
        }
    }

    // ---- Array multiplication, checked against the scalar ----

    // 15 elements, as for division above: each case is in both the SIMD lanes
    // and the remainder, and rotating the second operand covers all pairs.
    macro_rules! array_multiplication_tests {
        ($name:ident, $T:ident) => {
            mod $name {
                use super::*;

                const N: usize = 15;
                const INF: $T = $T::INFINITY;
                const CASES: [($T, $T); 7] = [
                    (1.0, 2.0),
                    (-2.0, 3.0),
                    (0.0, 0.0),
                    (-0.0, 0.0),
                    ($T::MAX, INF),
                    (-INF, INF),
                    ($T::NAN, $T::NAN),
                ];

                fn case(i: usize) -> Flint<$T> {
                    let (lb, ub) = CASES[i % 7];
                    Flint { lb, ub }
                }

                fn array<const M: usize>(shift: usize) -> FlintArray<$T, M> {
                    FlintArray {
                        lb: std::array::from_fn(|i| case(i + shift).lb),
                        ub: std::array::from_fn(|i| case(i + shift).ub),
                    }
                }

                fn vec(shift: usize) -> FlintVec<$T> {
                    let a = array::<N>(shift);
                    FlintVec { lb: a.lb.to_vec(), ub: a.ub.to_vec() }
                }

                fn view(v: &FlintVec<$T>) -> FlintView<'_, $T> {
                    FlintView { lb: &v.lb, ub: &v.ub }
                }

                fn view_mut(v: &mut FlintVec<$T>) -> FlintViewMut<'_, $T> {
                    FlintViewMut { lb: &mut v.lb, ub: &mut v.ub }
                }

                /// Check that element i of the result is `case(i) * b(i)`.
                fn check(lb: &[$T], ub: &[$T], b: impl Fn(usize) -> Flint<$T>) {
                    let same = |x: $T, y: $T| x == y || (x.is_nan() && y.is_nan());
                    for i in 0..lb.len() {
                        let p = case(i) * b(i);
                        assert!(
                            same(p.lb, lb[i]) && same(p.ub, ub[i]),
                            "element {i}: scalar {p:?}, array [{}, {}]",
                            lb[i],
                            ub[i]
                        );
                    }
                }

                #[test]
                fn test_mul_flintarray_matches_scalar() {
                    for k in 0..7 {
                        let p = array::<N>(0) * array::<N>(k);
                        check(&p.lb, &p.ub, |i| case(i + k));
                        let mut p = array::<N>(0);
                        p *= array::<N>(k);
                        check(&p.lb, &p.ub, |i| case(i + k));
                        for p in [array::<N>(0) * case(k), case(k) * array::<N>(0)] {
                            check(&p.lb, &p.ub, |_| case(k));
                        }
                    }
                }

                #[test]
                fn test_mul_flintvec_matches_scalar() {
                    for k in 0..7 {
                        let mut q = vec(0);
                        q *= vec(k);
                        for p in [vec(0) * vec(k), q] {
                            check(&p.lb, &p.ub, |i| case(i + k));
                        }
                        let mut q = vec(0);
                        q *= case(k);
                        for p in [vec(0) * case(k), case(k) * vec(0), q] {
                            check(&p.lb, &p.ub, |_| case(k));
                        }
                    }
                }

                #[test]
                fn test_mul_flintview_matches_scalar() {
                    let a = vec(0);
                    for k in 0..7 {
                        let p = view(&a) * vec(k);
                        check(&p.lb, &p.ub, |i| case(i + k));
                        for p in [view(&a) * case(k), case(k) * view(&a)] {
                            check(&p.lb, &p.ub, |_| case(k));
                        }
                    }
                }

                #[test]
                fn test_mul_flintviewmut_matches_scalar() {
                    for k in 0..7 {
                        let mut a = vec(0);
                        let p = view_mut(&mut a) * vec(k);
                        check(&p.lb, &p.ub, |i| case(i + k));
                        let p = view_mut(&mut a) * case(k);
                        check(&p.lb, &p.ub, |_| case(k));
                        let mut m = view_mut(&mut a);
                        m *= vec(k);
                        check(&a.lb, &a.ub, |i| case(i + k));
                        let mut a = vec(0);
                        let mut m = view_mut(&mut a);
                        m *= case(k);
                        check(&a.lb, &a.ub, |_| case(k));
                    }
                }

                #[test]
                fn test_mul_row_col_wise_matches_scalar() {
                    let a = array::<16>(0);
                    for k in 0..7 {
                        let p = a.row_wise_mul(array::<4>(k));
                        check(&p.lb, &p.ub, |i| case(i / 4 + k));
                        let p = a.col_wise_mul(array::<4>(k));
                        check(&p.lb, &p.ub, |i| case(i % 4 + k));
                    }
                }
            }
        };
    }

    array_multiplication_tests!(mul_f32, f32);
    array_multiplication_tests!(mul_f64, f64);
}
