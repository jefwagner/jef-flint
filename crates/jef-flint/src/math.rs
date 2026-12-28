use num_traits::Float;

use crate::math_lib::MathLib;
use crate::next_up_down::NextUpDown;
use crate::{Flint, FlintArray, FlintVec, FlintView};

// -----------------------------------------------------------------------
// Internal helpers
// -----------------------------------------------------------------------

#[inline]
fn fmin4<T: PartialOrd + Copy>(a: T, b: T, c: T, d: T) -> T {
    let lo = if a <= b { a } else { b };
    let lo = if lo <= c { lo } else { c };
    if lo <= d { lo } else { d }
}

#[inline]
fn fmax4<T: PartialOrd + Copy>(a: T, b: T, c: T, d: T) -> T {
    let hi = if a >= b { a } else { b };
    let hi = if hi >= c { hi } else { c };
    if hi >= d { hi } else { d }
}

// -----------------------------------------------------------------------
// Scalar Flint<T> — functions that need no math library
// -----------------------------------------------------------------------

impl<T> Flint<T>
where
    T: Float + NextUpDown + Copy,
{
    // --- Special value queries ---

    /// True if either bound is NaN.
    pub fn is_nan(&self) -> bool {
        self.lb.is_nan() || self.ub.is_nan()
    }

    /// True if either bound is infinite.
    pub fn is_infinite(&self) -> bool {
        self.lb.is_infinite() || self.ub.is_infinite()
    }

    /// True if both bounds are finite.
    pub fn is_finite(&self) -> bool {
        self.lb.is_finite() && self.ub.is_finite()
    }

    // --- Absolute value ---

    /// The absolute value, which is exact. If the interval contains 0, the lower
    /// bound is 0.
    pub fn abs(&self) -> Flint<T> {
        if self.ub < T::zero() {
            // entirely negative: flip
            Flint { lb: -self.ub, ub: -self.lb }
        } else if self.lb < T::zero() {
            // straddles zero: lb = 0, ub = max of |lb|, ub
            let max_abs = if -self.lb > self.ub { -self.lb } else { self.ub };
            Flint { lb: T::zero(), ub: max_abs }
        } else {
            *self
        }
    }

    // --- Power / root functions ---

    /// Square root. Returns NaN interval for inputs entirely below 0.
    /// For inputs straddling 0, clamps lb to 0.
    pub fn sqrt(&self) -> Flint<T> {
        if self.ub < T::zero() {
            Flint { lb: T::nan(), ub: T::nan() }
        } else if self.lb < T::zero() {
            Flint { lb: T::zero(), ub: self.ub.sqrt().nu() }
        } else {
            // a lower bound of inf stands for anything above the largest number
            Flint { lb: self.lb.min(T::max_value()).sqrt().nd(), ub: self.ub.sqrt().nu() }
        }
    }
}

// -----------------------------------------------------------------------
// Scalar Flint<T> — elementary functions
//
// Every function follows the same rules:
// - NaN only comes from a NaN bound, or from an input entirely outside the
//   domain. An input partly outside gives the range over the part inside.
// - An infinite bound stands for numbers that are too large for a float.
// - The bounds are rounded outward by 1 ULP from the results of `MathLib`,
//   which are at most 1 ULP off.
// -----------------------------------------------------------------------

impl<T: MathLib> Flint<T> {
    // --- Internal helpers ---

    fn nan() -> Self {
        Flint { lb: T::nan(), ub: T::nan() }
    }

    fn everything() -> Self {
        Flint { lb: T::neg_infinity(), ub: T::infinity() }
    }

    /// The same numbers, with bounds that are safe to calculate with: a lower
    /// bound of `inf` becomes the largest finite number, because it stands for
    /// anything above that, and `-0` becomes `0`.
    fn normalized(&self) -> Self {
        if self.is_nan() {
            return Self::nan();
        }
        Flint {
            lb: self.lb.min(T::max_value()) + T::zero(),
            ub: self.ub.max(T::min_value()) + T::zero(),
        }
    }

    /// Rounds both bounds outward by 1 ULP.
    fn outward(lb: T, ub: T) -> Self {
        Flint { lb: lb.nd(), ub: ub.nu() }
    }

    /// The range of a function that never decreases.
    fn increasing(&self, f: impl Fn(T) -> T) -> Self {
        let x = self.normalized();
        Self::outward(f(x.lb), f(x.ub))
    }

    /// The range of a logarithm, which never decreases and is `-inf` at `edge`,
    /// the lower end of its domain.
    fn logarithm(&self, edge: T, f: impl Fn(T) -> T) -> Self {
        let x = self.normalized();
        if x.ub < edge {
            return Self::nan();
        }
        Self::outward(f(x.lb.max(edge)), f(x.ub))
    }

    /// The range of `|x|`, without rounding.
    fn magnitude(&self) -> Self {
        if self.lb > T::zero() {
            *self
        } else if self.ub < T::zero() {
            -*self
        } else {
            Flint { lb: T::zero(), ub: self.ub.max(-self.lb) }
        }
    }

    // --- Power / root functions ---

    /// Cube root. Monotonically increasing, defined for all reals.
    pub fn cbrt(&self) -> Flint<T> {
        self.increasing(T::cbrt_near)
    }

    /// General power `self ^ exp`.
    ///
    /// The result is the interval around all the powers that exist: those of
    /// positive numbers, of zero to a power from 0 up (`0^0` is 1), and of
    /// negative numbers to an integer. So for negative numbers, only the integers
    /// inside `exp` count: -2 to the power `[1.9, 2.1]` is 4, and to the power
    /// `[2, 3]` it is `[-8, 4]`. If there are none, the result is NaN.
    ///
    /// Exactly 0 to a negative power is `[-inf, inf]`, like `1/0`.
    pub fn powf<R: Into<Flint<T>>>(&self, exp: R) -> Flint<T> {
        let (x, e) = (self.normalized(), exp.into().normalized());
        if x.is_nan() || e.is_nan() {
            return Self::nan();
        }
        if x.lb < T::zero() {
            return x.power_below_zero(e);
        }
        if x.ub == T::zero() {
            return Self::power_of_zero(e);
        }
        x.power_corners(e)
    }

    /// `0 ^ e`, which is exact for positive exponents. Those from 0 up count.
    fn power_of_zero(e: Self) -> Self {
        let (zero, one) = (T::zero(), T::one());
        if e.ub < zero {
            return Self::everything();
        }
        Flint {
            lb: if e.ub > zero { zero } else { one.nd() },
            ub: if e.lb > zero { zero } else { one.nu() },
        }
    }

    /// `self ^ e`, where `self` has negative values.
    fn power_below_zero(&self, e: Self) -> Self {
        // the numbers from 0 up; `0^0` is with the even integers
        let above = if self.ub > T::zero() {
            Some(Flint { lb: T::zero(), ub: self.ub }.power_corners(e))
        } else if self.ub == T::zero() && e.ub > T::zero() {
            Some(Flint { lb: T::zero(), ub: T::zero() })
        } else {
            None
        };
        // The negative numbers, by their size. If that starts at 0, it stands for
        // the numbers close to 0.
        let size = Flint { lb: (-self.ub).max(T::zero()), ub: -self.lb };
        let even = e.even_integers().map(|n| size.power_corners(n));
        let odd = e.odd_integers().map(|n| -size.power_corners(n));
        let parts = [above, even, odd].into_iter().flatten();
        let all = parts.reduce(|a, b| Flint { lb: a.lb.min(b.lb), ub: a.ub.max(b.ub) });
        all.unwrap_or_else(|| {
            // no power exists; 0 is at the edge of where they do
            if self.ub == T::zero() { Self::everything() } else { Self::nan() }
        })
    }

    /// `self ^ e`, where `self` is nowhere negative. The power is monotonic in
    /// each argument, so its extremes are at the corners.
    fn power_corners(&self, e: Self) -> Self {
        let p00 = self.lb.powf_near(e.lb);
        let p10 = self.ub.powf_near(e.lb);
        let y = if e.lb == e.ub {
            Self::outward(p00.min(p10), p00.max(p10))
        } else {
            let p01 = self.lb.powf_near(e.ub);
            let p11 = self.ub.powf_near(e.ub);
            Self::outward(fmin4(p00, p01, p10, p11), fmax4(p00, p01, p10, p11))
        };
        // no power is negative
        Flint { lb: y.lb.max(T::zero()), ub: y.ub }
    }

    /// The first and the last even integer in the interval.
    fn even_integers(&self) -> Option<Self> {
        self.integers(|n| n % (T::one() + T::one()) == T::zero())
    }

    /// The first and the last odd integer in the interval.
    fn odd_integers(&self) -> Option<Self> {
        self.integers(|n| (n % (T::one() + T::one())).abs() == T::one())
    }

    /// The first and the last integer in the interval that is `wanted`, where
    /// every other integer is.
    ///
    /// From 2/epsilon on, every float is an even integer. The odd ones between them
    /// are no floats, and neither is anything that an infinite bound stands for. The
    /// bound of the interval then takes their place, which is at most 1 outside.
    fn integers(&self, wanted: impl Fn(T) -> bool) -> Option<Self> {
        let (first, last) = (self.lb.ceil(), self.ub.floor());
        if first == last {
            return wanted(first).then_some(Flint { lb: first, ub: last });
        }
        let one = T::one();
        let next = if !wanted(first) && (first + one) - first == one { first + one } else { first };
        let previous = if !wanted(last) && last - (last - one) == one { last - one } else { last };
        (next <= previous).then_some(Flint { lb: next, ub: previous })
    }

    /// `sqrt(self² + other²)`. Handles sign correctly for all quadrants.
    pub fn hypot<R: Into<Flint<T>>>(&self, other: R) -> Flint<T> {
        let (x, y) = (self.normalized(), other.into().normalized());
        if x.is_nan() || y.is_nan() {
            return Self::nan();
        }
        let (x, y) = (x.magnitude(), y.magnitude());
        let lo = x.lb.hypot_near(y.lb);
        // hypot(0,0) = 0 exactly; otherwise round outward
        let lo = if lo == T::zero() { T::zero() } else { lo.nd() };
        Flint { lb: lo, ub: x.ub.hypot_near(y.ub).nu() }
    }

    // --- Exponential functions (all monotonically increasing) ---

    /// `e^x`, defined for all reals.
    pub fn exp(&self) -> Flint<T> {
        self.increasing(T::exp_near)
    }

    /// `2^x`, defined for all reals.
    pub fn exp2(&self) -> Flint<T> {
        self.increasing(T::exp2_near)
    }

    /// `e^x - 1`, accurate near zero.
    pub fn exp_m1(&self) -> Flint<T> {
        self.increasing(T::exp_m1_near)
    }

    // --- Log functions ---

    /// Natural log. Returns NaN for inputs entirely < 0; -∞ lb for inputs straddling 0.
    pub fn ln(&self) -> Flint<T> {
        self.logarithm(T::zero(), T::ln_near)
    }

    /// log base 2.
    pub fn log2(&self) -> Flint<T> {
        self.logarithm(T::zero(), T::log2_near)
    }

    /// log base 10.
    pub fn log10(&self) -> Flint<T> {
        self.logarithm(T::zero(), T::log10_near)
    }

    /// `ln(1 + x)`, accurate near zero. Domain: (-1, ∞).
    pub fn ln_1p(&self) -> Flint<T> {
        self.logarithm(-T::one(), T::ln_1p_near)
    }

    /// Log with arbitrary interval base, as the quotient of two natural logs.
    ///
    /// Only the numbers above 0 in the base count, without 1: `log(2, [0, 1/2])` is
    /// `[-1, 0]`, and `log(2, [1, 4])` is `[1/2, inf]`. A base with 1 inside gives
    /// `[-inf, inf]`, except that the log of 1 is 0. So does a base without any such
    /// number, as long as it reaches 0 or 1.
    ///
    /// Returns NaN if self or the base is entirely negative.
    pub fn log<R: Into<Flint<T>>>(&self, base: R) -> Flint<T> {
        let (zero, one) = (T::zero(), T::one());
        let (x, b) = (self.normalized(), base.into().normalized());
        let y = x.ln();
        if y.is_nan() || b.is_nan() || b.ub < zero {
            return Self::nan();
        }
        let has_one = b.lb <= one && b.ub >= one;
        if b.lb > zero && !has_one && !(b.ub.is_infinite() && y.is_infinite()) {
            return y / b.ln();
        }
        // the base reaches a point where its logarithm is 0 or infinite
        let is_one = |x: &Self| x.lb == one && x.ub == one;
        if b.ub == zero || is_one(&b) {
            return Self::everything();
        }
        if is_one(&x) {
            return Self::outward(zero, zero);
        }
        if b.lb < one && b.ub > one {
            return Self::everything();
        }
        if x.ub == zero {
            // the limit is infinite for every base
            let above_one = Self::outward(T::neg_infinity(), T::neg_infinity());
            return if b.ub > one { above_one } else { -above_one };
        }
        x.signed_ln() / b.signed_ln()
    }

    /// The natural log, not rounded across 0, so that the log of 1 is exact.
    fn signed_ln(&self) -> Self {
        let y = self.ln();
        Flint {
            lb: if self.lb >= T::one() { y.lb.max(T::zero()) } else { y.lb },
            ub: if self.ub <= T::one() { y.ub.min(T::zero()) } else { y.ub },
        }
    }

    // --- Hyperbolic functions ---

    /// sinh: monotonically increasing.
    pub fn sinh(&self) -> Flint<T> {
        self.increasing(T::sinh_near)
    }

    /// cosh: minimum at x=0. If interval straddles 0, lb = 1.
    pub fn cosh(&self) -> Flint<T> {
        let x = self.normalized();
        if x.is_nan() {
            return x;
        }
        let x = x.magnitude();
        let lb = if x.lb == T::zero() { T::one() } else { x.lb.cosh_near().nd() };
        Flint { lb, ub: x.ub.cosh_near().nu() }
    }

    /// tanh: monotonically increasing.
    pub fn tanh(&self) -> Flint<T> {
        self.increasing(T::tanh_near)
    }

    // --- Inverse hyperbolic ---

    /// asinh: monotonically increasing, domain all reals.
    pub fn asinh(&self) -> Flint<T> {
        self.increasing(T::asinh_near)
    }

    /// acosh: monotonically increasing on [1, ∞). Returns NaN for inputs entirely < 1.
    pub fn acosh(&self) -> Flint<T> {
        let x = self.normalized();
        if x.is_nan() || x.ub < T::one() {
            return Self::nan();
        }
        let lb = if x.lb < T::one() { T::zero() } else { x.lb.acosh_near().nd() };
        Flint { lb, ub: x.ub.acosh_near().nu() }
    }

    /// atanh: monotonically increasing on (-1, 1). Returns ±∞ at boundaries.
    pub fn atanh(&self) -> Flint<T> {
        self.within_one(T::atanh_near)
    }

    /// The range of an increasing function whose domain is [-1, 1].
    fn within_one(&self, f: impl Fn(T) -> T) -> Self {
        let x = self.normalized();
        if x.is_nan() || x.ub < -T::one() || x.lb > T::one() {
            return Self::nan();
        }
        Self::outward(f(x.lb.max(-T::one())), f(x.ub.min(T::one())))
    }

    // --- Trigonometric functions ---

    /// sin: 1 or -1 is a bound if the interval contains a maximum or a minimum.
    pub fn sin(&self) -> Flint<T> {
        let x = self.normalized();
        let ((a, slope_a), (b, slope_b)) = (x.lb.sin_cos_near(), x.ub.sin_cos_near());
        x.wave(a, b, slope_a > T::zero(), slope_b > T::zero())
    }

    /// cos: 1 or -1 is a bound if the interval contains a maximum or a minimum.
    pub fn cos(&self) -> Flint<T> {
        let x = self.normalized();
        let ((sin_a, a), (sin_b, b)) = (x.lb.sin_cos_near(), x.ub.sin_cos_near());
        if x.lb == x.ub {
            return Self::outward(a, b);
        }
        // The slope of cos is -sin. At 0, where it is flat, what counts is the
        // slope inside the interval.
        x.wave(a, b, sin_a < T::zero(), sin_b <= T::zero())
    }

    /// The range of sin or cos, given its values `a` and `b` at the two ends, and
    /// whether it rises there.
    ///
    /// The turning points inside are found from the slopes and the width, and
    /// not by counting periods, which is inexact for large arguments.
    fn wave(&self, a: T, b: T, rises_at_lb: bool, rises_at_ub: bool) -> Self {
        if self.is_nan() {
            return Self::nan();
        }
        // The width is rounded, but if it is really at least π or 2π, then it is
        // also at least `PI()` or `TAU()`, which are rounded in the same way.
        let width = self.ub - self.lb;
        let is_same = rises_at_lb == rises_at_ub;
        if self.is_infinite() || width >= T::TAU() || (is_same && width >= T::PI()) {
            // a maximum and a minimum, or both ends next to one
            return Flint { lb: -T::one(), ub: T::one() };
        }
        let y = Self::outward(a.min(b), a.max(b));
        if is_same {
            y
        } else if rises_at_lb {
            Flint { lb: y.lb, ub: T::one() }
        } else {
            Flint { lb: -T::one(), ub: y.ub }
        }
    }

    /// tan: returns `[-inf, inf]` if the interval crosses a pole at π/2 + kπ.
    pub fn tan(&self) -> Flint<T> {
        let x = self.normalized();
        if x.is_nan() {
            return x;
        }
        // see `wave` for the width
        if x.is_infinite() || x.ub - x.lb >= T::PI() {
            return Self::everything();
        }
        let (a, b) = (x.lb.tan_near(), x.ub.tan_near());
        // Over less than π, tan is lower at the end only if there is a pole in
        // between. The same value at both ends means a tiny width or almost π.
        if a > b || (a == b && x.ub - x.lb > T::one()) {
            return Self::everything();
        }
        Self::outward(a, b)
    }

    /// asin: monotonically increasing on [-1, 1], range [-π/2, π/2].
    /// Clamps out-of-domain endpoints rather than returning NaN for partial overlaps.
    pub fn asin(&self) -> Flint<T> {
        self.within_one(T::asin_near)
    }

    /// acos: monotonically **decreasing** on [-1, 1], range [0, π].
    /// Note: lb of result = acos(ub of input), ub of result = acos(lb of input).
    pub fn acos(&self) -> Flint<T> {
        // increasing in -x
        let y = (-*self).within_one(|x| (-x).acos_near());
        // acos(1) = 0 exactly
        Flint { lb: if self.ub >= T::one() { y.lb.max(T::zero()) } else { y.lb }, ub: y.ub }
    }

    /// atan: monotonically increasing, defined for all reals.
    pub fn atan(&self) -> Flint<T> {
        self.increasing(T::atan_near)
    }

    /// atan2(self, x): the angles of all points in the box, except the origin.
    ///
    /// The result lies in [-π, π], with one exception: if y has negative values
    /// and reaches 0 where x is negative, the box crosses the cut between π and
    /// -π. To keep the angles in one interval, those below the axis are then given
    /// 2π higher, so the upper bound is above π.
    pub fn atan2<R: Into<Flint<T>>>(&self, other: R) -> Flint<T> {
        let (y, x) = (self.normalized(), other.into().normalized());
        if y.is_nan() || x.is_nan() {
            return Self::nan();
        }
        let zero = T::zero();
        if y.lb >= zero {
            return y.angles_above(x);
        }
        if y.ub < zero || (y.ub == zero && x.lb >= zero) {
            return -(-y).angles_above(x);
        }
        // y has negative values and reaches 0
        if x.lb >= zero {
            return Self::outward(y.lb.atan2_near(x.lb), y.ub.atan2_near(x.lb));
        }
        if x.ub > zero {
            // the box goes round the origin, or ends at the cut on both sides
            return Self::outward(-T::PI(), T::PI());
        }
        let lo = y.ub.atan2_near(if y.ub > zero { x.ub } else { x.lb });
        // The upper bound is π + φ. Adding the parts of π that a float can't hold
        // keeps the total error below 1 ULP.
        let phi = (-y.lb).atan2_near(-x.ub);
        let sum = T::PI() + phi;
        let rest = (T::PI() - sum) + phi;
        Self::outward(lo, sum + (rest + T::PI_REST))
    }

    /// The angles of the points `(x, self)`, where `self` is nowhere negative.
    fn angles_above(&self, x: Self) -> Self {
        let (y, zero) = (self, T::zero());
        // which corners are the extremes, avoiding the origin
        let lowest = if x.ub > zero { y.lb } else { y.ub };
        let highest = if x.lb >= zero { y.ub } else { y.lb };
        let lo = if lowest == zero && x.ub <= zero {
            // only y = 0 is left; (0, 0) gives 0
            if x.lb < zero { T::PI() } else { zero }
        } else {
            lowest.atan2_near(x.ub)
        };
        let hi = if highest == zero && x.lb >= zero { zero } else { highest.atan2_near(x.lb) };
        Self::outward(lo, hi)
    }
}

// -----------------------------------------------------------------------
// Macro: generate element-wise methods on FlintArray, FlintVec, FlintView
// -----------------------------------------------------------------------

macro_rules! impl_unary_for_arrays {
    // Without a math library
    ($func:ident) => {
        impl<T: Float + NextUpDown + Copy, const N: usize> FlintArray<T, N> {
            #[doc = concat!("[`Flint::", stringify!($func), "`] of each element.")]
            pub fn $func(&self) -> FlintArray<T, N> {
                let mut lb = [T::zero(); N];
                let mut ub = [T::zero(); N];
                for i in 0..N {
                    let r = Flint { lb: self.lb[i], ub: self.ub[i] }.$func();
                    lb[i] = r.lb;
                    ub[i] = r.ub;
                }
                FlintArray { lb, ub }
            }
        }
        impl<T: Float + NextUpDown + Copy> FlintVec<T> {
            #[doc = concat!("[`Flint::", stringify!($func), "`] of each element.")]
            pub fn $func(&self) -> FlintVec<T> {
                let mut lb = Vec::with_capacity(self.lb.len());
                let mut ub = Vec::with_capacity(self.ub.len());
                for i in 0..self.lb.len() {
                    let r = Flint { lb: self.lb[i], ub: self.ub[i] }.$func();
                    lb.push(r.lb);
                    ub.push(r.ub);
                }
                FlintVec { lb, ub }
            }
        }
        impl<'a, T: Float + NextUpDown + Copy> FlintView<'a, T> {
            #[doc = concat!("[`Flint::", stringify!($func), "`] of each element.")]
            pub fn $func(&self) -> FlintVec<T> {
                let mut lb = Vec::with_capacity(self.lb.len());
                let mut ub = Vec::with_capacity(self.ub.len());
                for i in 0..self.lb.len() {
                    let r = Flint { lb: self.lb[i], ub: self.ub[i] }.$func();
                    lb.push(r.lb);
                    ub.push(r.ub);
                }
                FlintVec { lb, ub }
            }
        }
    };
    // With a math library
    ($func:ident, library) => {
        impl<T: MathLib, const N: usize> FlintArray<T, N> {
            #[doc = concat!("[`Flint::", stringify!($func), "`] of each element.")]
            pub fn $func(&self) -> FlintArray<T, N> {
                let mut lb = [T::zero(); N];
                let mut ub = [T::zero(); N];
                for i in 0..N {
                    let r = Flint { lb: self.lb[i], ub: self.ub[i] }.$func();
                    lb[i] = r.lb;
                    ub[i] = r.ub;
                }
                FlintArray { lb, ub }
            }
        }
        impl<T: MathLib> FlintVec<T> {
            #[doc = concat!("[`Flint::", stringify!($func), "`] of each element.")]
            pub fn $func(&self) -> FlintVec<T> {
                let mut lb = Vec::with_capacity(self.lb.len());
                let mut ub = Vec::with_capacity(self.ub.len());
                for i in 0..self.lb.len() {
                    let r = Flint { lb: self.lb[i], ub: self.ub[i] }.$func();
                    lb.push(r.lb);
                    ub.push(r.ub);
                }
                FlintVec { lb, ub }
            }
        }
        impl<'a, T: MathLib> FlintView<'a, T> {
            #[doc = concat!("[`Flint::", stringify!($func), "`] of each element.")]
            pub fn $func(&self) -> FlintVec<T> {
                let mut lb = Vec::with_capacity(self.lb.len());
                let mut ub = Vec::with_capacity(self.ub.len());
                for i in 0..self.lb.len() {
                    let r = Flint { lb: self.lb[i], ub: self.ub[i] }.$func();
                    lb.push(r.lb);
                    ub.push(r.ub);
                }
                FlintVec { lb, ub }
            }
        }
    };
}

impl_unary_for_arrays!(abs);
impl_unary_for_arrays!(sqrt);
impl_unary_for_arrays!(cbrt, library);
impl_unary_for_arrays!(exp, library);
impl_unary_for_arrays!(exp2, library);
impl_unary_for_arrays!(exp_m1, library);
impl_unary_for_arrays!(ln, library);
impl_unary_for_arrays!(log2, library);
impl_unary_for_arrays!(log10, library);
impl_unary_for_arrays!(ln_1p, library);
impl_unary_for_arrays!(sinh, library);
impl_unary_for_arrays!(cosh, library);
impl_unary_for_arrays!(tanh, library);
impl_unary_for_arrays!(asinh, library);
impl_unary_for_arrays!(acosh, library);
impl_unary_for_arrays!(atanh, library);
impl_unary_for_arrays!(atan, library);
impl_unary_for_arrays!(sin, library);
impl_unary_for_arrays!(cos, library);
impl_unary_for_arrays!(tan, library);
impl_unary_for_arrays!(asin, library);
impl_unary_for_arrays!(acos, library);

// -----------------------------------------------------------------------
// Binary functions on array types (scalar-broadcast second argument)
// -----------------------------------------------------------------------

impl<T: MathLib, const N: usize> FlintArray<T, N> {
    /// [`Flint::powf`] of each element, all with the same exponent.
    pub fn powf<R: Into<Flint<T>> + Copy>(&self, exp: R) -> FlintArray<T, N> {
        let mut lb = [T::zero(); N];
        let mut ub = [T::zero(); N];
        for i in 0..N {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.powf(exp);
            lb[i] = r.lb;
            ub[i] = r.ub;
        }
        FlintArray { lb, ub }
    }

    /// [`Flint::hypot`] of each element, all with the same `other`.
    pub fn hypot<R: Into<Flint<T>> + Copy>(&self, other: R) -> FlintArray<T, N> {
        let mut lb = [T::zero(); N];
        let mut ub = [T::zero(); N];
        for i in 0..N {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.hypot(other);
            lb[i] = r.lb;
            ub[i] = r.ub;
        }
        FlintArray { lb, ub }
    }

    /// [`Flint::log`] of each element, all with the same base.
    pub fn log<R: Into<Flint<T>> + Copy>(&self, base: R) -> FlintArray<T, N> {
        let mut lb = [T::zero(); N];
        let mut ub = [T::zero(); N];
        for i in 0..N {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.log(base);
            lb[i] = r.lb;
            ub[i] = r.ub;
        }
        FlintArray { lb, ub }
    }
}

impl<T: MathLib, const N: usize> FlintArray<T, N> {
    /// [`Flint::atan2`] of each element as `y`, all with the same `x`, which is `other`.
    pub fn atan2<R: Into<Flint<T>> + Copy>(&self, other: R) -> FlintArray<T, N> {
        let mut lb = [T::zero(); N];
        let mut ub = [T::zero(); N];
        for i in 0..N {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.atan2(other);
            lb[i] = r.lb;
            ub[i] = r.ub;
        }
        FlintArray { lb, ub }
    }
}

impl<T: MathLib> FlintVec<T> {
    /// [`Flint::powf`] of each element, all with the same exponent.
    pub fn powf<R: Into<Flint<T>> + Copy>(&self, exp: R) -> FlintVec<T> {
        let mut lb = Vec::with_capacity(self.lb.len());
        let mut ub = Vec::with_capacity(self.ub.len());
        for i in 0..self.lb.len() {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.powf(exp);
            lb.push(r.lb);
            ub.push(r.ub);
        }
        FlintVec { lb, ub }
    }

    /// [`Flint::hypot`] of each element, all with the same `other`.
    pub fn hypot<R: Into<Flint<T>> + Copy>(&self, other: R) -> FlintVec<T> {
        let mut lb = Vec::with_capacity(self.lb.len());
        let mut ub = Vec::with_capacity(self.ub.len());
        for i in 0..self.lb.len() {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.hypot(other);
            lb.push(r.lb);
            ub.push(r.ub);
        }
        FlintVec { lb, ub }
    }

    /// [`Flint::log`] of each element, all with the same base.
    pub fn log<R: Into<Flint<T>> + Copy>(&self, base: R) -> FlintVec<T> {
        let mut lb = Vec::with_capacity(self.lb.len());
        let mut ub = Vec::with_capacity(self.ub.len());
        for i in 0..self.lb.len() {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.log(base);
            lb.push(r.lb);
            ub.push(r.ub);
        }
        FlintVec { lb, ub }
    }
}

impl<T: MathLib> FlintVec<T> {
    /// [`Flint::atan2`] of each element as `y`, all with the same `x`, which is `other`.
    pub fn atan2<R: Into<Flint<T>> + Copy>(&self, other: R) -> FlintVec<T> {
        let mut lb = Vec::with_capacity(self.lb.len());
        let mut ub = Vec::with_capacity(self.ub.len());
        for i in 0..self.lb.len() {
            let r = Flint { lb: self.lb[i], ub: self.ub[i] }.atan2(other);
            lb.push(r.lb);
            ub.push(r.ub);
        }
        FlintVec { lb, ub }
    }
}

// -----------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------

#[cfg(test)]
mod test {
    use super::*;
    use crate::{flint64, flint64_arr, flint64_vec};
    use std::f64::consts;

    // Helper: check Flint<f64> contains a value.
    fn contains(f: Flint<f64>, v: f64) -> bool {
        f.lb <= v && v <= f.ub
    }

    // Helper: check Flint<f64> is a valid (non-inverted) interval.
    fn valid(f: Flint<f64>) -> bool {
        f.lb <= f.ub
    }

    // --- Special value queries ---

    #[test]
    fn test_special_values() {
        let f: Flint<f64> = 0.0_f64.into();
        assert!(!f.is_nan());
        assert!(f.is_finite());
        assert!(!f.is_infinite());

        let f: Flint<f64> = 1.0_f64.into();
        assert!(!f.is_nan());
        assert!(f.is_finite());
        assert!(!f.is_infinite());

        let f = Flint { lb: 0.0_f64, ub: f64::INFINITY };
        assert!(!f.is_nan());
        assert!(!f.is_finite());
        assert!(f.is_infinite());

        let f = Flint { lb: f64::NAN, ub: f64::NAN };
        assert!(f.is_nan());
        assert!(!f.is_finite());
        assert!(!f.is_infinite());
    }

    // --- abs ---

    #[test]
    fn test_abs() {
        // entirely negative
        let x: Flint<f64> = (-2_i32).into();
        let y = x.abs();
        assert!(contains(y, 2.0));
        assert_eq!(y.ub - y.lb, x.ub - x.lb); // same width

        // entirely positive
        let x: Flint<f64> = (2_i32).into();
        assert!(contains(x.abs(), 2.0));

        // straddles zero: lb = 0, ub = max(|lb|, ub)
        let x = Flint { lb: -1.0_f64, ub: 1.0_f64 };
        let y = x.abs();
        assert_eq!(0.0, y.lb);
        assert_eq!(1.0, y.ub);
    }

    // --- powf / sqrt / cbrt ---

    #[test]
    fn test_pow() {
        let x: Flint<f64> = 4_i32.into();
        assert!(contains(x.powf(2_i32), 16.0));
        assert!(contains(x.powf(0.5_f64), 2.0));
        // negative base, non-integer exp → NaN
        let x: Flint<f64> = (-1_i32).into();
        assert!(x.powf(0.5_f64).is_nan());
    }

    #[test]
    fn test_sqrt() {
        let x: Flint<f64> = 4_i32.into();
        let y = x.sqrt();
        assert!(y.ub > y.lb); // nonzero width from rounding
        assert!(contains(y, 2.0));

        let x = Flint { lb: -1.0_f64, ub: 4.0_f64 };
        let y = x.sqrt();
        assert_eq!(0.0, y.lb);
        assert!(contains(y, 2.0));

        let x: Flint<f64> = (-14_i32).into();
        assert!(x.sqrt().is_nan());
    }

    #[test]
    fn test_cbrt() {
        let x: Flint<f64> = 8_i32.into();
        let y = x.cbrt();
        assert!(y.ub > y.lb);
        assert!(contains(y, 2.0));
        // negative input: cbrt(-8) = -2
        let x: Flint<f64> = (-8_i32).into();
        assert!(contains(x.cbrt(), -2.0));
    }

    // --- hypot ---

    #[test]
    fn test_hypot() {
        let a: Flint<f64> = flint64!(0.6_f64);
        let b: Flint<f64> = flint64!(0.8_f64);
        assert!(contains(a.hypot(b), 1.0));
        assert!(contains((-a).hypot(b), 1.0));
        assert!(contains(a.hypot(-b), 1.0));
        assert!(contains((-a).hypot(-b), 1.0));

        // interval containing 0 in first arg: min is hypot(0,1)=1, we round down so lb < 1
        let a = Flint { lb: -1.0_f64, ub: 1.0_f64 };
        let c = a.hypot(1_i32);
        assert!(c.lb < 1.0);
        assert!(contains(c, consts::SQRT_2));

        // both args straddle zero: min is hypot(0,0) = 0
        let c = a.hypot(a);
        assert_eq!(0.0, c.lb);
        assert!(contains(c, consts::SQRT_2));
    }

    // --- exp family ---

    #[test]
    fn test_exp() {
        let x: Flint<f64> = 1_i32.into();
        assert!(contains(x.exp(), consts::E));
    }

    #[test]
    fn test_exp2() {
        let x: Flint<f64> = flint64!(0.5_f64);
        assert!(contains(x.exp2(), consts::SQRT_2));
    }

    #[test]
    fn test_exp_m1() {
        // For very small x, exp_m1(x) ≈ x + x²/2 (not exactly x).
        // Check that the result interval contains the actual float result.
        let v = 1.0e-15_f64.exp_m1();
        let x: Flint<f64> = flint64!(1.0e-15_f64);
        assert!(contains(x.exp_m1(), v));
    }

    // --- log family ---

    #[test]
    fn test_ln() {
        let x: Flint<f64> = flint64!(consts::E);
        assert!(contains(x.ln(), 1.0));
        // interval straddling 0: lower bound should be -∞
        let x = Flint { lb: -1.0e-8_f64, ub: 1.0e-8_f64 };
        assert!(x.ln().is_infinite());
        // entirely negative: NaN
        let x: Flint<f64> = (-1.0_f64).into();
        assert!(x.ln().is_nan());
    }

    #[test]
    fn test_log10() {
        let x: Flint<f64> = flint64!(1.0e-15_f64);
        assert!(contains(x.log10(), -15.0));
        let x = Flint { lb: -1.0e-8_f64, ub: 1.0e-8_f64 };
        assert!(x.log10().is_infinite());
        let x: Flint<f64> = (-1.0_f64).into();
        assert!(x.log10().is_nan());
    }

    #[test]
    fn test_log2() {
        let x: Flint<f64> = (1_i32 << 25_i32).into();
        assert!(contains(x.log2(), 25.0));
        let x = Flint { lb: -1.0e-8_f64, ub: 1.0e-8_f64 };
        assert!(x.log2().is_infinite());
        let x: Flint<f64> = (-1.0_f64).into();
        assert!(x.log2().is_nan());
    }

    #[test]
    fn test_ln_1p() {
        // ln_1p(x) < x for x > 0, so test containment of the actual float result.
        let v = 1.0e-15_f64.ln_1p();
        let x: Flint<f64> = flint64!(1.0e-15_f64);
        assert!(contains(x.ln_1p(), v));
        // ln(1 + (-1)) = ln(0) = -∞
        let x: Flint<f64> = (-1.0_f64).into();
        assert!(x.ln_1p().is_infinite());
        // ln(1 + x) for x < -1: NaN
        let x: Flint<f64> = (-2.0_f64).into();
        assert!(x.ln_1p().is_nan());
    }

    #[test]
    fn test_log() {
        // log(9, 3) = 2
        let x: Flint<f64> = 9_i32.into();
        assert!(contains(x.log(3_i32), 2.0));
        // entirely negative: NaN
        let x: Flint<f64> = (-1_i32).into();
        assert!(x.log(10_i32).is_nan());
        // negative base → NaN
        let x: Flint<f64> = 1_i32.into();
        assert!(x.log(-1_i32).is_nan());
    }

    // --- trig ---

    #[test]
    fn test_sin() {
        // sin(π) = 0
        let x: Flint<f64> = flint64!(consts::PI);
        assert!(contains(x.sin(), 0.0));
        // interval containing π/2 (maximum): ub must be 1
        let x = Flint { lb: 1.0_f64, ub: 2.0_f64 };
        let y = x.sin();
        assert_eq!(1.0, y.ub);
        assert!(contains(y, 1.0_f64.sin()));
        // interval containing 3π/2 (minimum): lb must be -1
        let x = Flint { lb: 4.0_f64, ub: 5.0_f64 };
        let y = x.sin();
        assert_eq!(-1.0, y.lb);
        // wide interval containing both extrema
        let x = Flint { lb: 4.0_f64, ub: 8.0_f64 };
        let y = x.sin();
        assert_eq!(-1.0, y.lb);
        assert_eq!(1.0, y.ub);
    }

    #[test]
    fn test_cos() {
        // cos(π/2) = 0
        let x: Flint<f64> = flint64!(consts::FRAC_PI_2);
        assert!(contains(x.cos(), 0.0));
        // interval crossing π (minimum): lb must be -1
        let x = Flint { lb: 3.0_f64, ub: 3.5_f64 };
        assert_eq!(-1.0, x.cos().lb);
        // interval crossing 0/2π (maximum): ub must be 1
        let x = Flint { lb: -0.1_f64, ub: 0.1_f64 };
        assert_eq!(1.0, x.cos().ub);
        // interval crossing both extrema
        let x = Flint { lb: 3.1_f64, ub: 6.3_f64 };
        let y = x.cos();
        assert_eq!(-1.0, y.lb);
        assert_eq!(1.0, y.ub);
    }

    #[test]
    fn test_tan() {
        // tan(π/4) = 1
        let x: Flint<f64> = flint64!(consts::FRAC_PI_4);
        assert!(contains(x.tan(), 1.0));
        // interval crossing discontinuity → infinite sentinel
        let x = Flint { lb: 1.5_f64, ub: 1.6_f64 };
        let y = x.tan();
        assert!(y.is_infinite());
    }

    // --- inverse trig ---

    #[test]
    fn test_asin() {
        assert!(contains(flint64!(0.5_f64).asin(), consts::FRAC_PI_2 / 3.0));
        // lb out of domain: clamp to -π/2
        let x = Flint { lb: -1.1_f64, ub: -0.9_f64 };
        assert_eq!(-consts::FRAC_PI_2.nu(), x.asin().lb); // FRAC_PI_2 < π/2
        // ub out of domain: clamp to π/2
        let x = Flint { lb: 0.9_f64, ub: 1.1_f64 };
        assert_eq!(consts::FRAC_PI_2.nu(), x.asin().ub);
        // entirely out of domain: NaN
        assert!(flint64!(-1.1_f64).asin().is_nan());
        assert!(flint64!(1.1_f64).asin().is_nan());
    }

    #[test]
    fn test_acos() {
        // acos(0.5) = π/3
        assert!(contains(flint64!(0.5_f64).acos(), consts::FRAC_PI_3));
        // lb out of domain: ub clamps to π
        let x = Flint { lb: -1.1_f64, ub: -0.9_f64 };
        assert_eq!(consts::PI.nu(), x.acos().ub); // PI < π
        // ub out of domain: lb clamps to 0
        let x = Flint { lb: 0.9_f64, ub: 1.1_f64 };
        assert_eq!(0.0, x.acos().lb);
        // entirely out of domain: NaN
        assert!(flint64!(-1.1_f64).acos().is_nan());
        assert!(flint64!(1.1_f64).acos().is_nan());
        // acos is decreasing: acos([0.3, 0.7]) = [acos(0.7), acos(0.3)]
        let x = Flint { lb: 0.3_f64, ub: 0.7_f64 };
        let y = x.acos();
        assert!(valid(y));
        assert!(contains(y, 0.3_f64.acos()));
        assert!(contains(y, 0.7_f64.acos()));
        assert!(y.lb < y.ub);
    }

    #[test]
    fn test_atan() {
        assert!(contains(flint64!(1_i32).atan(), consts::FRAC_PI_4));
    }

    #[test]
    fn test_atan2() {
        let zero = Flint { lb: -1.0e-8_f64, ub: 1.0e-8_f64 };
        let one: Flint<f64> = 1.0_f64.into();
        // positive x-axis
        assert!(contains(zero.atan2(one), 0.0));
        // Q1
        assert!(contains(one.atan2(one), consts::FRAC_PI_4));
        // positive y-axis
        assert!(contains(one.atan2(zero), consts::FRAC_PI_2));
        // Q2
        assert!(contains(one.atan2(-one), 3.0 * consts::FRAC_PI_4));
        // negative x-axis
        let z = zero.atan2(-one);
        assert!(valid(z) && contains(z, consts::PI));
        // Q3
        assert!(contains((-one).atan2(-one), -3.0 * consts::FRAC_PI_4));
        // negative y-axis
        assert!(contains((-one).atan2(zero), -consts::FRAC_PI_2));
        // Q4
        assert!(contains((-one).atan2(one), -consts::FRAC_PI_4));
        // origin: full circle
        let z = zero.atan2(zero);
        assert!(z.ub - z.lb >= consts::TAU);
    }

    // --- logic errors found by the survey ---

    fn flint(lb: f64, ub: f64) -> Flint<f64> {
        Flint { lb, ub }
    }

    fn is_everything(f: Flint<f64>) -> bool {
        f.lb == f64::NEG_INFINITY && f.ub == f64::INFINITY
    }

    /// Whether the bounds are within 2 ULP of `lb` and `ub`, or so.
    fn is_about(f: Flint<f64>, lb: f64, ub: f64) -> bool {
        let near = |x: f64, y: f64| x == y || (x - y).abs() <= 4.5e-16 * y.abs().max(1e-300);
        near(f.lb, lb) && near(f.ub, ub)
    }

    #[test]
    fn test_sin_minimum_after_maximum() {
        assert_eq!(flint(0.0, 5.0).sin().lb, -1.0);
        assert_eq!(flint(0.0, 5.0).sin().ub, 1.0);
        assert_eq!(flint(0.0, 6.28).sin().lb, -1.0);
    }

    #[test]
    fn test_sin_and_cos_of_large_arguments() {
        // reference values from mpmath
        let x = flint(59656995828.7588, 59656995833.47119);
        assert_eq!((x.sin().lb, x.sin().ub), (-1.0, 1.0));
        let x = flint(76835669614.98117, 76835669619.69354);
        assert_eq!((x.cos().lb, x.cos().ub), (-1.0, 1.0));
        let x = flint(1.0e15, 1.0e15 + 3.0);
        assert!(is_about(x.sin(), -1.0, 0.8582727931702359), "{:?}", x.sin());
        assert!(is_about(x.cos(), -1.0, 0.38693848622168864), "{:?}", x.cos());
        // neighbouring floats that are more than 2π apart
        let x = flint(1.0e22, 1.0e22.nu());
        assert_eq!((x.sin().lb, x.sin().ub), (-1.0, 1.0));
        assert_eq!((x.cos().lb, x.cos().ub), (-1.0, 1.0));
    }

    #[test]
    fn test_cos_at_zero() {
        // cos turns at 0, which is inside, at an end or the whole interval
        assert!(is_about(flint(0.0, 0.0).cos(), 1.0, 1.0));
        assert!(is_about(flint(0.0, 1.0).cos(), 0.5403023058681398, 1.0));
        assert!(is_about(flint(-1.0, 0.0).cos(), 0.5403023058681398, 1.0));
        assert!(is_about(flint(-1.0, 0.5).cos(), 0.5403023058681398, 1.0));
        assert_eq!(flint(0.0, 4.0).cos().lb, -1.0);
        assert_eq!(flint(-4.0, 0.0).cos().lb, -1.0);
    }

    #[test]
    fn test_trig_with_infinite_bounds() {
        for x in [flint(f64::MAX, f64::INFINITY), flint(f64::NEG_INFINITY, 0.0)] {
            assert_eq!((x.sin().lb, x.sin().ub), (-1.0, 1.0));
            assert_eq!((x.cos().lb, x.cos().ub), (-1.0, 1.0));
            assert!(is_everything(x.tan()));
        }
    }

    #[test]
    fn test_tan_across_a_pole() {
        assert!(is_everything(flint(1.0, 2.0).tan()));
        assert!(is_everything(flint(-2.0, -1.0).tan()));
        assert!(is_everything(flint(0.0, 10.0).tan()));
        // the exact width is over π, but it rounds to the float below π
        assert!(is_everything(flint(-4.7125188515668235, -1.5709261979770301).tan()));
        assert!(is_about(flint(-1.0, 1.0).tan(), -1.557407724654902, 1.557407724654902));
    }

    #[test]
    fn test_powers_of_negative_numbers() {
        assert!(is_about(flint(-1.0, 1.0).powf(2), 0.0, 1.0));
        assert!(is_about(flint(-3.0, 2.0).powf(3), -27.0, 8.0));
        assert!(is_about(flint(-3.0, -2.0).powf(2), 4.0, 9.0));
        assert!(is_about(flint(-2.0, -1.0).powf(-1), -1.0, -0.5));
        assert!(is_about(flint(-2.0, -1.0).powf(0), 1.0, 1.0));
        assert!(is_everything(flint(-1.0, 1.0).powf(-1)));
        assert!(is_about(flint(-1.0, 0.0).powf(-3), f64::NEG_INFINITY, -1.0));
        assert!(is_about(flint(-2.0, 1.0).powf(-2), 0.25, f64::INFINITY));
        // only the integers in the exponent count: 1, 2 and 3
        assert!(is_about(flint(-2.0, -1.0).powf(flint(1.0, 3.0)), -8.0, 4.0));
        assert!(is_about(flint(0.0, 1.0).powf(-1), 1.0, f64::INFINITY));
    }

    #[test]
    fn test_log_with_a_base_around_one() {
        let two = flint(2.0, 2.0);
        assert!(is_everything(two.log(flint(0.5, 2.0))));
        assert!(is_about(two.log(flint(1.0, 2.0)), 1.0, f64::INFINITY));
        assert!(is_about(two.log(flint(0.5, 1.0)), f64::NEG_INFINITY, -1.0));
        assert!(contains(two.log(flint(2.0, 4.0)), 0.5));
        let large = flint(f64::MAX, f64::INFINITY);
        let y = large.log(large);
        assert!(y.lb <= 0.0 && y.lb > -1e-300 && y.ub == f64::INFINITY);
        assert!(is_everything(two.log(flint(0.0, 4.0))));
    }

    #[test]
    fn test_atan2_at_the_cut() {
        use consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let (below, above) = (flint(-1.0, 0.0), flint(0.0, 1.0));
        let (left, right) = (flint(-2.0, -1.0), flint(1.0, 2.0));
        assert!(is_about(below.atan2(left), PI, 5.0 * FRAC_PI_4));
        assert!(is_about(above.atan2(left), 3.0 * FRAC_PI_4, PI));
        assert!(is_about(below.atan2(right), -FRAC_PI_4, 0.0));
        assert!(is_about(flint(-1.0, 1.0).atan2(left), 3.0 * FRAC_PI_4, 5.0 * FRAC_PI_4));
        // boxes with the origin on their edge
        assert!(is_about(below.atan2(flint(-1.0, 1.0)), -PI, PI));
        assert!(is_about(above.atan2(flint(-1.0, 1.0)), 0.0, PI));
        assert!(is_about(flint(-1.0, 1.0).atan2(above), -FRAC_PI_2, FRAC_PI_2));
        assert!(is_about(below.atan2(below), PI, 3.0 * FRAC_PI_2));
        assert!(is_about(above.atan2(flint(0.0, 0.0)), FRAC_PI_2, FRAC_PI_2));
        assert!(contains(flint(0.0, 0.0).atan2(flint(0.0, 0.0)), 0.0));
        // the sign of a zero doesn't matter
        assert!(is_about(flint(-0.0, 1.0).atan2(left), 3.0 * FRAC_PI_4, PI));
    }

    #[test]
    fn test_results_of_pi_are_rounded_outward() {
        // π lies between PI and the next float
        let one = flint(1.0, 1.0);
        assert!(flint(-1.0, 1.0).atan2(flint(-1.0, 1.0)).ub > consts::PI);
        assert!(flint(-1.0, 1.0).atan2(flint(-1.0, 1.0)).lb < -consts::PI);
        assert!(flint(0.0, 0.0).atan2(-one).ub > consts::PI);
    }

    #[test]
    fn test_infinite_bounds_stand_for_large_numbers() {
        // e.g. the square root of a number just too large for a float
        let x = flint(f64::INFINITY, f64::INFINITY);
        assert!(x.sqrt().lb < 1.4e154);
        assert!(x.cbrt().lb < 5.7e102);
        assert!(x.ln().lb < 710.0);
        assert!(x.acosh().lb < 711.0);
        assert!(x.atan2(x).lb <= 0.0 && x.atan2(x).ub > consts::FRAC_PI_2);
    }

    #[test]
    fn test_nan_bounds_give_nan() {
        let nan = [flint(f64::NAN, 1.0), flint(0.5, f64::NAN), flint(f64::NAN, f64::NAN)];
        for x in nan {
            let one = flint(1.5, 1.5);
            for y in [x.sin(), x.cos(), x.tan(), x.exp(), x.ln(), x.cosh(), x.asin(), x.acos()] {
                assert!(y.is_nan());
            }
            for y in [x.powf(one), one.powf(x), x.hypot(one), one.hypot(x), x.atan2(one)] {
                assert!(y.is_nan());
            }
            assert!(one.atan2(x).is_nan() && x.log(one).is_nan() && one.log(x).is_nan());
        }
    }

    // --- hyperbolic ---

    #[test]
    fn test_sinh() {
        let e = consts::E;
        let expected = 0.5 * (e - 1.0 / e);
        let x: Flint<f64> = 1_i32.into();
        assert!(contains(x.sinh(), expected));
        assert!(contains((-x).sinh(), -expected));
    }

    #[test]
    fn test_cosh() {
        let e = consts::E;
        let expected = 0.5 * (e + 1.0 / e);
        let x: Flint<f64> = 1_i32.into();
        assert!(contains(x.cosh(), expected));
        assert!(contains((-x).cosh(), expected)); // cosh is even
        // interval straddling 0: lb = 1 exactly
        let zero = Flint { lb: -1.0e-8_f64, ub: 1.0e-8_f64 };
        assert_eq!(1.0, zero.cosh().lb);
    }

    #[test]
    fn test_tanh() {
        let e = consts::E;
        let expected = (e - 1.0 / e) / (e + 1.0 / e);
        let x: Flint<f64> = 1_i32.into();
        assert!(contains(x.tanh(), expected));
        assert!(contains((-x).tanh(), -expected));
    }

    // --- inverse hyperbolic ---

    #[test]
    fn test_asinh() {
        let e = consts::E;
        let x: Flint<f64> = flint64!(0.5 * (e - 1.0 / e));
        assert!(contains(x.asinh(), 1.0));
    }

    #[test]
    fn test_acosh() {
        let e = consts::E;
        let x: Flint<f64> = flint64!(0.5 * (e + 1.0 / e));
        assert!(contains(x.acosh(), 1.0));
        // acosh(1) = 0
        assert!(contains(flint64!(1.0_f64).acosh(), 0.0));
        // acosh for x < 1: NaN
        assert!(flint64!(0.0_f64).acosh().is_nan());
    }

    #[test]
    fn test_atanh() {
        let e = consts::E;
        let x: Flint<f64> = flint64!((e - 1.0 / e) / (e + 1.0 / e));
        assert!(contains(x.atanh(), 1.0));
        // atanh(±1) = ±∞
        assert!(flint64!(1.0_f64).atanh().is_infinite());
        assert!(flint64!(-1.0_f64).atanh().is_infinite());
        // |x| > 1: NaN
        assert!(flint64!(1.1_f64).atanh().is_nan());
        assert!(flint64!(-1.1_f64).atanh().is_nan());
    }

    // --- array / vec smoke tests ---

    #[test]
    fn test_array_unary() {
        // FlintArray: abs element-wise
        let a: crate::FlintArray<f64, 4> = flint64_arr!(-2, -1, 1, 2);
        let b = a.abs();
        for i in 0..4 {
            assert!(b.lb[i] >= 0.0);
            assert!(b.lb[i] <= b.ub[i]);
        }
        // FlintArray: sqrt element-wise
        let a: crate::FlintArray<f64, 4> = flint64_arr!(1, 4, 9, 16);
        let b = a.sqrt();
        for (i, &expected) in [1.0, 2.0, 3.0, 4.0].iter().enumerate() {
            assert!(b.lb[i] <= expected && expected <= b.ub[i]);
        }
        // FlintArray: sin element-wise
        let a: crate::FlintArray<f64, 2> = flint64_arr!(0, 1);
        let b = a.sin();
        assert!(b.lb[0] <= 0.0 && 0.0 <= b.ub[0]);
        assert!(b.lb[1] <= 1.0_f64.sin() && 1.0_f64.sin() <= b.ub[1]);
    }

    #[test]
    fn test_vec_unary() {
        // FlintVec: exp element-wise
        let v = flint64_vec!(0, 1);
        let r = v.exp();
        assert!(r.lb[0] <= 1.0 && 1.0 <= r.ub[0]);
        assert!(r.lb[1] <= consts::E && consts::E <= r.ub[1]);
    }

    #[test]
    fn test_array_binary() {
        // FlintArray: powf with scalar exponent
        let a: crate::FlintArray<f64, 3> = flint64_arr!(1, 4, 9);
        let b = a.powf(0.5_f64);
        for (i, &expected) in [1.0, 2.0, 3.0].iter().enumerate() {
            assert!(b.lb[i] <= expected && expected <= b.ub[i]);
        }
        // FlintArray: atan2 with scalar x
        let y: crate::FlintArray<f64, 2> = flint64_arr!(1, -1);
        let r = y.atan2(1_i32);
        assert!(r.lb[0] <= consts::FRAC_PI_4 && consts::FRAC_PI_4 <= r.ub[0]);
        assert!(r.lb[1] <= -consts::FRAC_PI_4 && -consts::FRAC_PI_4 <= r.ub[1]);
    }
}
