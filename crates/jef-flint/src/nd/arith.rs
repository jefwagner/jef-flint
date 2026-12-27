//! Arithmetic on n-dimensional arrays: elementwise, for two operands whose
//! shapes fit together by numpy's rule or for one operand and a scalar.
//!
//! The work is done by the operators of the flat types. Those cut off a longer
//! right side without a warning, so the shapes are made the same here first.

use std::ops::{Add, Div, Mul, Neg, Sub};

use super::view::{assert_same_shape, broadcast, in_blocks};
use super::{FlintND, FlintNDArray, FlintNDVec, FlintNDView};
use crate::Flint;

macro_rules! impl_nd_op {
    ($T:ty, $Op:ident, $op:ident) => {
        // ---- FlintNDView ----

        impl $Op<FlintNDView<'_, $T>> for FlintNDView<'_, $T> {
            type Output = FlintNDVec<$T>;
            /// Elementwise, with numpy's broadcasting: see
            /// [`Shape::broadcast`](super::Shape::broadcast).
            ///
            /// # Panics
            /// Panics if the shapes don't fit together.
            #[track_caller]
            fn $op(self, rhs: FlintNDView<'_, $T>) -> FlintNDVec<$T> {
                if self.shape() != rhs.shape() {
                    let (a, b) = broadcast(self, rhs);
                    return FlintNDVec {
                        data: in_blocks(a, b, |a, b| $Op::$op(a, b)),
                        shape: a.shape(),
                    };
                }
                let data = self.with_flat(|a| rhs.with_flat(|b| $Op::$op(a, b)));
                FlintNDVec {
                    data,
                    shape: self.shape(),
                }
            }
        }

        impl $Op<Flint<$T>> for FlintNDView<'_, $T> {
            type Output = FlintNDVec<$T>;
            /// Elementwise, with the same scalar for every element.
            fn $op(self, rhs: Flint<$T>) -> FlintNDVec<$T> {
                FlintNDVec {
                    data: self.with_flat(|a| $Op::$op(a, rhs)),
                    shape: self.shape(),
                }
            }
        }

        impl $Op<FlintNDView<'_, $T>> for Flint<$T> {
            type Output = FlintNDVec<$T>;
            /// Elementwise, with the same scalar for every element.
            fn $op(self, rhs: FlintNDView<'_, $T>) -> FlintNDVec<$T> {
                FlintNDVec {
                    data: rhs.with_flat(|b| $Op::$op(self, b)),
                    shape: rhs.shape(),
                }
            }
        }

        // ---- The owned types ----

        impl $Op for FlintNDVec<$T> {
            type Output = Self;
            /// Elementwise, with numpy's broadcasting: see
            /// [`Shape::broadcast`](super::Shape::broadcast).
            ///
            /// # Panics
            /// Panics if the shapes don't fit together.
            #[track_caller]
            fn $op(self, rhs: Self) -> Self {
                if self.shape != rhs.shape {
                    return $Op::$op(self.view(), rhs.view());
                }
                FlintNDVec {
                    data: $Op::$op(self.data, rhs.data),
                    shape: self.shape,
                }
            }
        }

        impl<const N: usize> $Op for FlintNDArray<$T, N> {
            type Output = Self;
            /// Elementwise. Both need the same shape, because the result has
            /// `N` elements too; the operators of the views do broadcasting.
            ///
            /// # Panics
            /// Panics if the shapes differ.
            #[track_caller]
            fn $op(self, rhs: Self) -> Self {
                assert_same_shape(self.shape, rhs.shape);
                FlintNDArray {
                    data: $Op::$op(self.data, rhs.data),
                    shape: self.shape,
                }
            }
        }

        impl_nd_op!(owned $T, $Op, $op, FlintNDVec, FlintNDVec<$T>);
        impl_nd_op!(owned $T, $Op, $op, FlintNDArray, FlintNDArray<$T, N>, const N: usize);
    };
    (owned $T:ty, $Op:ident, $op:ident, $Name:ident, $Owned:ty $(, $($param:tt)*)?) => {
        impl$(<$($param)*>)? $Op<Flint<$T>> for $Owned {
            type Output = Self;
            /// Elementwise, with the same scalar for every element.
            fn $op(self, rhs: Flint<$T>) -> Self {
                $Name {
                    data: $Op::$op(self.data, rhs),
                    shape: self.shape,
                }
            }
        }

        impl$(<$($param)*>)? $Op<$Owned> for Flint<$T> {
            type Output = $Owned;
            /// Elementwise, with the same scalar for every element.
            fn $op(self, rhs: $Owned) -> $Owned {
                $Name {
                    data: $Op::$op(self, rhs.data),
                    shape: rhs.shape,
                }
            }
        }
    };
}

macro_rules! impl_nd_arith {
    ($T:ty) => {
        impl_nd_op!($T, Add, add);
        impl_nd_op!($T, Sub, sub);
        impl_nd_op!($T, Mul, mul);
        impl_nd_op!($T, Div, div);

        impl Neg for FlintNDView<'_, $T> {
            type Output = FlintNDVec<$T>;
            /// Elementwise and exact.
            fn neg(self) -> FlintNDVec<$T> {
                FlintNDVec {
                    data: self.with_flat(|a| -a),
                    shape: self.shape(),
                }
            }
        }

        impl Neg for FlintNDVec<$T> {
            type Output = Self;
            /// Elementwise and exact.
            fn neg(self) -> Self {
                FlintNDVec {
                    data: -self.data,
                    shape: self.shape,
                }
            }
        }

        impl<const N: usize> Neg for FlintNDArray<$T, N> {
            type Output = Self;
            /// Elementwise and exact.
            fn neg(self) -> Self {
                FlintNDArray {
                    data: -self.data,
                    shape: self.shape,
                }
            }
        }
    };
}

impl_nd_arith!(f32);
impl_nd_arith!(f64);

#[cfg(test)]
mod test {
    use super::super::AxisIndex;
    use super::super::shape::test_broadcast::{FITS, indices, source};
    use super::*;

    macro_rules! arith_tests {
        ($name:ident, $T:ident) => {
            mod $name {
                use super::*;

                const INF: $T = $T::INFINITY;
                const CASES: [($T, $T); 11] = [
                    (1.0, 2.0),
                    (0.1, 0.3),
                    (-2.0, -1.0),
                    (-1.0, 3.0),
                    (0.0, 0.0),
                    (-0.0, 1.0),
                    (-1.0, 0.0),
                    ($T::MAX, INF),
                    (-INF, $T::MIN),
                    (-INF, INF),
                    ($T::NAN, $T::NAN),
                ];
                const M: usize = CASES.len();

                fn case(i: usize) -> Flint<$T> {
                    let (lb, ub) = CASES[i % M];
                    Flint { lb, ub }
                }

                fn vec(shape: &[usize], shift: usize) -> FlintNDVec<$T> {
                    let size = shape.iter().product();
                    let flints: Vec<_> = (0..size).map(|i| case(i + shift)).collect();
                    FlintNDVec::from_values(&flints, shape).unwrap()
                }

                /// Check that two arrays have the same shape and bits, except
                /// that any NaN matches any other.
                fn check(a: FlintNDView<'_, $T>, b: FlintNDView<'_, $T>) {
                    assert_eq!(a.shape(), b.shape());
                    let bits = |x: &$T| if x.is_nan() { None } else { Some(x.to_bits()) };
                    let all = |v: FlintNDView<'_, $T>| {
                        let flat = v.to_nd_vec().into_flat();
                        flat.lb.iter().chain(&flat.ub).map(bits).collect::<Vec<_>>()
                    };
                    assert_eq!(all(a), all(b));
                }

                /// The result by the scalar operator, one element at a time.
                fn by_scalar(shape: &[usize], f: impl Fn(usize) -> Flint<$T>) -> FlintNDVec<$T> {
                    let size = shape.iter().product();
                    let flints: Vec<_> = (0..size).map(f).collect();
                    FlintNDVec::from_values(&flints, shape).unwrap()
                }

                macro_rules! check_op {
                    ($Op:ident, $op:ident) => {
                        for shape in [&[][..], &[3], &[5, 7], &[2, 3, 4], &[2, 0], &[1; 8]] {
                            let a = vec(shape, 0);
                            for k in 0..M {
                                let b = vec(shape, k);
                                let e = by_scalar(shape, |i| $Op::$op(case(i), case(i + k)));
                                check(e.view(), $Op::$op(a.view(), b.view()).view());
                                check(e.view(), $Op::$op(a.clone(), b).view());
                                let e = by_scalar(shape, |i| $Op::$op(case(i), case(k)));
                                check(e.view(), $Op::$op(a.view(), case(k)).view());
                                check(e.view(), $Op::$op(a.clone(), case(k)).view());
                                let e = by_scalar(shape, |i| $Op::$op(case(k), case(i)));
                                check(e.view(), $Op::$op(case(k), a.view()).view());
                                check(e.view(), $Op::$op(case(k), a.clone()).view());
                            }
                        }
                        // shapes that differ, also of transposed views
                        for (sa, sb, shape) in FITS {
                            for k in 0..M {
                                let (a, b) = (vec(sa, 0), vec(sb, k));
                                let at = |v: &FlintNDVec<$T>, s, i| v.get(&source(i, s)).unwrap();
                                let all = indices(shape);
                                let f =
                                    |i: usize| $Op::$op(at(&a, sa, &all[i]), at(&b, sb, &all[i]));
                                let e = by_scalar(shape, f);
                                check(e.view(), $Op::$op(a.view(), b.view()).view());
                                check(e.view(), $Op::$op(a.clone(), b.clone()).view());
                                let ta = a.view().transpose().to_nd_vec();
                                check(e.view(), $Op::$op(ta.view().transpose(), b.view()).view());
                                let f =
                                    |i: usize| $Op::$op(at(&b, sb, &all[i]), at(&a, sa, &all[i]));
                                check(by_scalar(shape, f).view(), $Op::$op(b, a).view());
                            }
                        }
                        // the fixed-size type; 35 elements hold every case
                        let fixed = |shift| {
                            let flints: [_; 35] = std::array::from_fn(|i| case(i + shift));
                            FlintNDArray::<$T, 35>::from_values(flints, &[5, 7]).unwrap()
                        };
                        for k in 0..M {
                            let (a, b) = (vec(&[5, 7], 0), vec(&[5, 7], k));
                            let e = $Op::$op(a.view(), b.view());
                            check(e.view(), $Op::$op(fixed(0), fixed(k)).view());
                            let e = $Op::$op(a.view(), case(k));
                            check(e.view(), $Op::$op(fixed(0), case(k)).view());
                            let e = $Op::$op(case(k), a.view());
                            check(e.view(), $Op::$op(case(k), fixed(0)).view());
                        }
                        // strided views against contiguous copies of them
                        let parts = [
                            AxisIndex::Slice {
                                start: 5,
                                step: -2,
                                len: 3,
                            },
                            AxisIndex::All,
                            AxisIndex::Slice {
                                start: 1,
                                step: 3,
                                len: 4,
                            },
                        ];
                        for k in 0..M {
                            let (a, b) = (vec(&[6, 4, 11], 0), vec(&[6, 4, 11], k));
                            let (a, b) = (a.view(), b.view());
                            for (a, b) in [
                                (a.transpose(), b.transpose()),
                                (a.slice(&parts).unwrap(), b.slice(&parts).unwrap()),
                            ] {
                                assert!(a.as_flat().is_none());
                                let (ca, cb) = (a.to_nd_vec(), b.to_nd_vec());
                                let e = $Op::$op(ca.clone(), cb.clone());
                                check(e.view(), $Op::$op(a, b).view());
                                check(e.view(), $Op::$op(ca.view(), b).view());
                                check(e.view(), $Op::$op(a, cb.view()).view());
                                let e = $Op::$op(ca.clone(), case(k));
                                check(e.view(), $Op::$op(a, case(k)).view());
                                let e = $Op::$op(case(k), ca);
                                check(e.view(), $Op::$op(case(k), a).view());
                            }
                        }
                    };
                }

                #[test]
                fn test_add_matches_scalar() {
                    check_op!(Add, add);
                }

                #[test]
                fn test_sub_matches_scalar() {
                    check_op!(Sub, sub);
                }

                #[test]
                fn test_mul_matches_scalar() {
                    check_op!(Mul, mul);
                }

                #[test]
                fn test_div_matches_scalar() {
                    check_op!(Div, div);
                }

                #[test]
                fn test_neg_matches_scalar() {
                    let a = vec(&[5, 7], 0);
                    let e = by_scalar(&[5, 7], |i| -case(i));
                    check(e.view(), (-a.view()).view());
                    check(e.view(), (-a.clone()).view());
                    check(e.view().transpose(), (-a.view().transpose()).view());
                    let flints: [_; 35] = std::array::from_fn(case);
                    let a = FlintNDArray::<$T, 35>::from_values(flints, &[5, 7]).unwrap();
                    check(e.view(), (-a).view());
                }

                #[test]
                fn test_broadcast_in_several_blocks() {
                    for (sa, sb, shape) in [
                        (&[700, 3][..], &[3][..], &[700, 3][..]),
                        (&[700, 3], &[700, 1], &[700, 3]),
                        (&[3, 1], &[2500], &[3, 2500]),
                        (&[5, 1, 41], &[17, 1], &[5, 17, 41]),
                        (&[1025], &[1], &[1025]),
                        (&[2048, 1], &[], &[2048, 1]),
                    ] {
                        let (a, b) = (vec(sa, 0), vec(sb, 3));
                        let whole =
                            |v: &FlintNDVec<$T>| v.view().broadcast_to(shape).unwrap().to_nd_vec();
                        let (wa, wb) = (whole(&a), whole(&b));
                        for i in indices(shape) {
                            let e = a.get(&source(&i, sa)).unwrap();
                            assert_eq!(e.lb.to_bits(), wa.get(&i).unwrap().lb.to_bits());
                        }
                        check((wa.view() - wb.view()).view(), (a.view() - b.view()).view());
                        check((wb.view() / wa.view()).view(), (b.view() / a.view()).view());
                        let ta = a.view().transpose().to_nd_vec();
                        check((wa - wb).view(), (ta.view().transpose() - b.view()).view());
                    }
                }

                #[test]
                #[should_panic(expected = "the shapes don't fit together: [2, 3] and [3, 2]")]
                fn test_views_of_different_shape() {
                    let _ = vec(&[2, 3], 0).view() + vec(&[3, 2], 0).view();
                }

                #[test]
                #[should_panic(expected = "the shapes don't fit together: [2, 3] and [2]")]
                fn test_vecs_of_different_shape() {
                    let _ = vec(&[2, 3], 0) * vec(&[2], 0);
                }

                #[test]
                #[should_panic(expected = "the shapes differ: [4] and [2, 2]")]
                fn test_fixed_size_arrays_of_different_shape() {
                    let a = FlintNDArray::<$T, 4>::full(case(0), &[4]).unwrap();
                    let _ = a - a.reshape(&[2, 2]).unwrap();
                }

                #[test]
                #[should_panic(expected = "the shapes differ: [4] and [1, 4]")]
                fn test_fixed_size_arrays_do_not_broadcast() {
                    let a = FlintNDArray::<$T, 4>::full(case(0), &[4]).unwrap();
                    let b = a.reshape(&[1, 4]).unwrap();
                    check((a.view() + b.view()).view(), (b + b).view());
                    let _ = a + b;
                }
            }
        };
    }

    arith_tests!(arith_f32, f32);
    arith_tests!(arith_f64, f64);
}
