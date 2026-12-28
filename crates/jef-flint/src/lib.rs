#![doc = include_str!("../README.md")]
#![feature(portable_simd)]
#![warn(missing_docs)]

// Module for getting next representable floating point value
mod next_up_down;
// use next_up_down::NextUpDown;
// Module for printing flints
mod fmt;
// Module for creating flints from other types
mod conv;
// Module for comparisons
mod cmp;
// Module for arithmetic operators
mod arith;
// Module for linear algebra on FlintArray<T,4> and FlintArray<T,16>
mod linalg;
pub use linalg::IDENTITY_4X4;
// Module for standard math functions on all flint types
mod math;
// Module for the floating point math library under them
mod math_lib;
// Survey of the math functions against a correctly rounded library
#[cfg(test)]
mod math_survey;
#[cfg(test)]
mod domain_test;
// Module for arrays that carry a shape
mod nd;
pub use nd::{
    AxisIndex, FlintND, FlintNDArray, FlintNDVec, FlintNDView, FlintNDViewMut, MAX_DIMS, Operand,
    Reducible, Shape,
};

/// A Rounded floating point interval or Flint type
///
/// This type is generic on the underlying float type: f32 or f64
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct Flint<T> {
    lb: T,
    ub: T,
}

/// A Rounded floating point interval
///
/// This type has the interval endpoints as references and can act as a single
/// 'scalar' value reference from a FlintArray or FlintVec.
#[repr(C)]
#[derive(Debug)]
pub struct FlintRef<'a, T> {
    lb: &'a T,
    ub: &'a T,
}

/// A mutable reference to a Flint
#[repr(C)]
#[derive(Debug)]
pub struct FlintMut<'a, T> {
    lb: &'a mut T,
    ub: &'a mut T,
}

/// An owned array of rounded floating point intervals
///
/// # Invariant
/// Callers constructing `FlintArray` directly via struct literal are responsible
/// for maintaining `lb[i] <= ub[i]` for all `i`.  Methods on this type always
/// produce well-formed intervals.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct FlintArray<T, const N: usize> {
    /// The lower bounds
    pub lb: [T; N],
    /// The upper bounds
    pub ub: [T; N],
}

/// An owned dynamically sized vector of floating point intervals
#[repr(C)]
#[derive(Debug, Clone)]
pub struct FlintVec<T> {
    lb: Vec<T>,
    ub: Vec<T>,
}

/// A dynamically sized view (slice) of floating point intervals
///
/// The lower and upper bound slices may be borrowed from a FlintArray or FlintVec.
#[repr(C)]
#[derive(Debug)]
pub struct FlintView<'a, T> {
    lb: &'a [T],
    ub: &'a [T],
}

/// A mutable slice of a floating point intervals
#[repr(C)]
#[derive(Debug)]
pub struct FlintViewMut<'a, T> {
    lb: &'a mut [T],
    ub: &'a mut [T],
}

impl<'a, T> Flint<T> {
    /// Get a reference to the Flint object
    pub fn as_ref(&'a self) -> FlintRef<'a, T> {
        FlintRef {
            lb: &self.lb,
            ub: &self.ub,
        }
    }

    /// Get a mutable reference to the flint object
    pub fn as_mut(&'a mut self) -> FlintMut<'a, T> {
        FlintMut {
            lb: &mut self.lb,
            ub: &mut self.ub,
        }
    }
}

impl<T: Copy> Flint<T> {
    /// A flint with exactly these bounds, which are not widened.
    ///
    /// Gives `None` if they are not an interval: if `lb > ub`, if only one is NaN, or if
    /// both are the same infinity.
    pub fn from_bounds(lb: T, ub: T) -> Option<Self>
    where
        T: num_traits::Float,
    {
        nd::bounds_are_valid(&[lb], &[ub]).then_some(Flint { lb, ub })
    }

    /// The lower bound of the interval
    pub fn lb(&self) -> T {
        self.lb
    }

    /// The upper bound of the interval
    pub fn ub(&self) -> T {
        self.ub
    }
}

impl<'a, T> FlintRef<'a, T>
where
    T: Copy,
{
    /// Turn a reference into a new flint
    pub fn to_owned(&self) -> Flint<T> {
        Flint {
            lb: *self.lb,
            ub: *self.ub,
        }
    }
}

impl<'a, T> FlintMut<'a, T>
where
    T: Copy,
{
    /// Turn a mutable reference into a new flint
    pub fn to_owned(&self) -> Flint<T> {
        Flint {
            lb: *self.lb,
            ub: *self.ub,
        }
    }
}

/// Reading a flat array of flints, which has its lower and its upper bounds in two
/// separate slices ("structure of arrays").
pub trait FlintSoA<T> {
    /// The lower bounds and the upper bounds, which have the same length.
    fn parts(&self) -> (&[T], &[T]);

    /// The flint at index `i`, or `None` if there is none.
    fn get(&self, i: usize) -> Option<FlintRef<'_, T>> {
        let (lb, ub) = self.parts();
        Some(FlintRef {
            lb: lb.get(i)?,
            ub: ub.get(i)?,
        })
    }

    /// A view of the flints in a range of indices.
    ///
    /// # Panics
    /// Panics if the range doesn't fit the array.
    fn slice(&self, r: core::ops::Range<usize>) -> FlintView<'_, T> {
        let (lb, ub) = self.parts();
        FlintView {
            lb: &lb[r.clone()],
            ub: &ub[r],
        }
    }
}

/// Changing a flat array of flints, as [`FlintSoA`] is for reading one.
pub trait FlintSoAMut<T> {
    /// The lower bounds and the upper bounds, which have the same length. Whoever
    /// writes to them has to keep every lower bound at or below its upper bound.
    fn parts_mut(&mut self) -> (&mut [T], &mut [T]);

    /// The flint at index `i` for changing it, or `None` if there is none.
    fn get_mut(&mut self, i: usize) -> Option<FlintMut<'_, T>> {
        let (lb, ub) = self.parts_mut();
        Some(FlintMut {
            lb: lb.get_mut(i)?,
            ub: ub.get_mut(i)?,
        })
    }

    /// A view of the flints in a range of indices, for changing them.
    ///
    /// # Panics
    /// Panics if the range doesn't fit the array.
    fn slice_mut(&mut self, r: core::ops::Range<usize>) -> FlintViewMut<'_, T> {
        let (lb, ub) = self.parts_mut();
        FlintViewMut {
            lb: &mut lb[r.clone()],
            ub: &mut ub[r],
        }
    }
}

impl<T, const N: usize> FlintSoA<T> for FlintArray<T, N> {
    fn parts(&self) -> (&[T], &[T]) {
        (&self.lb[..], &self.ub[..])
    }
}
impl<T, const N: usize> FlintSoAMut<T> for FlintArray<T, N> {
    fn parts_mut(&mut self) -> (&mut [T], &mut [T]) {
        (&mut self.lb[..], &mut self.ub[..])
    }
}

impl<T> FlintSoA<T> for FlintVec<T> {
    fn parts(&self) -> (&[T], &[T]) {
        (&self.lb[..], &self.ub[..])
    }
}
impl<T> FlintSoAMut<T> for FlintVec<T> {
    fn parts_mut(&mut self) -> (&mut [T], &mut [T]) {
        (&mut self.lb[..], &mut self.ub[..])
    }
}

impl<'a, T> FlintSoA<T> for FlintView<'a, T> {
    fn parts(&self) -> (&[T], &[T]) {
        (self.lb, self.ub)
    }
}

impl<'a, T> FlintSoA<T> for FlintViewMut<'a, T> {
    fn parts(&self) -> (&[T], &[T]) {
        (self.lb, self.ub)
    }
}
impl<'a, T> FlintSoAMut<T> for FlintViewMut<'a, T> {
    fn parts_mut(&mut self) -> (&mut [T], &mut [T]) {
        (self.lb, self.ub)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flint_bounds_accessors() {
        let a = Flint {
            lb: 1.0_f32,
            ub: 2.0_f32,
        };
        assert_eq!((a.lb(), a.ub()), (1.0, 2.0));
        let b = Flint {
            lb: -2.0_f64,
            ub: -1.0_f64,
        };
        assert_eq!((b.lb(), b.ub()), (-2.0, -1.0));
    }

    #[test]
    fn test_flint_from_bounds() {
        const INF: f64 = f64::INFINITY;
        for (lb, ub) in [
            (1.0, 2.0),
            (0.1, 0.1),
            (-INF, INF),
            (f64::MAX, INF),
            (0.0, -0.0),
        ] {
            let a = Flint::from_bounds(lb, ub).unwrap();
            assert_eq!(
                (lb.to_bits(), ub.to_bits()),
                (a.lb.to_bits(), a.ub.to_bits())
            );
        }
        assert!(Flint::from_bounds(f32::NAN, f32::NAN).unwrap().is_nan());
        for (lb, ub) in [
            (2.0, 1.0),
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (INF, INF),
            (-INF, -INF),
        ] {
            assert!(Flint::from_bounds(lb, ub).is_none());
        }
    }
}
