//! Elementwise comparison of n-dimensional arrays.
//!
//! These are the scalar's operators, applied to each element: two flints are
//! equal if their intervals overlap, and ordered if they don't. With a NaN,
//! only `!=` is true.

use num_traits::Float;

use super::view::broadcast;
use super::{FlintND, FlintNDArray, FlintNDVec, FlintNDView};
use crate::{Flint, FlintView};

/// The other side of a comparison: a view, or one scalar for every element.
///
/// Flints, views and references to the owned types convert into this, so it
/// rarely has to be written out.
#[derive(Debug, Copy, Clone)]
pub enum Operand<'a, T> {
    /// Compare with the element at the same index, after broadcasting.
    View(FlintNDView<'a, T>),
    /// Compare every element with this scalar.
    Scalar(Flint<T>),
}

impl<T> From<Flint<T>> for Operand<'_, T> {
    fn from(value: Flint<T>) -> Self {
        Operand::Scalar(value)
    }
}

impl<'a, T> From<FlintNDView<'a, T>> for Operand<'a, T> {
    fn from(view: FlintNDView<'a, T>) -> Self {
        Operand::View(view)
    }
}

impl<'a, T: Copy> From<&'a FlintNDVec<T>> for Operand<'a, T> {
    fn from(array: &'a FlintNDVec<T>) -> Self {
        Operand::View(array.view())
    }
}

impl<'a, T: Copy, const N: usize> From<&'a FlintNDArray<T, N>> for Operand<'a, T> {
    fn from(array: &'a FlintNDArray<T, N>) -> Self {
        Operand::View(array.view())
    }
}

/// The elements of a flat view.
fn flints<T: Float>(a: FlintView<'_, T>) -> impl Iterator<Item = Flint<T>> {
    let bounds = a.lb.iter().zip(a.ub);
    bounds.map(|(&lb, &ub)| Flint { lb, ub })
}

/// `f` of each pair of elements, in row-major order.
#[track_caller]
pub(super) fn compare<T: Float>(
    a: FlintNDView<'_, T>,
    b: Operand<'_, T>,
    f: impl Fn(Flint<T>, Flint<T>) -> bool,
) -> Vec<bool> {
    match b {
        Operand::Scalar(b) => a.with_flat(|a| flints(a).map(|a| f(a, b)).collect()),
        Operand::View(b) => {
            if a.shape() != b.shape() {
                let (a, b) = broadcast(a, b);
                return compare(a, Operand::View(b), f);
            }
            a.with_flat(|a| {
                b.with_flat(|b| flints(a).zip(flints(b)).map(|(a, b)| f(a, b)).collect())
            })
        }
    }
}

#[cfg(test)]
mod test {
    use super::super::AxisIndex;
    use super::super::shape::test_broadcast::{FITS, indices, source};
    use super::*;

    macro_rules! cmp_tests {
        ($name:ident, $T:ident) => {
            mod $name {
                use super::*;

                const INF: $T = $T::INFINITY;
                // the last two are not valid intervals, but `from_values` takes
                // any flint
                const CASES: [($T, $T); 10] = [
                    (1.0, 2.0),
                    (2.0, 3.0),
                    (2.5, 4.0),
                    (-1.0, 0.0),
                    (-0.0, 0.0),
                    ($T::MAX, INF),
                    (-INF, INF),
                    ($T::NAN, $T::NAN),
                    ($T::NAN, 1.0),
                    (1.0, $T::NAN),
                ];
                const M: usize = CASES.len();

                fn case(i: usize) -> Flint<$T> {
                    let (lb, ub) = CASES[i % M];
                    Flint { lb, ub }
                }

                fn vec(shift: usize) -> FlintNDVec<$T> {
                    let flints: Vec<_> = (0..20).map(|i| case(i + shift)).collect();
                    FlintNDVec::from_values(&flints, &[4, 5]).unwrap()
                }

                macro_rules! check_cmp {
                    ($method:ident, $op:tt) => {
                        let a = vec(0);
                        let mut any = false;
                        for k in 0..M {
                            let b = vec(k);
                            let e: Vec<_> = (0..20).map(|i| case(i) $op case(i + k)).collect();
                            any |= e.contains(&true);
                            assert_eq!(e, a.$method(&b));
                            assert_eq!(e, a.view().$method(b.view()));
                            // row-major order of the transposed views
                            let t: Vec<_> = (0..20).map(|i| e[i % 4 * 5 + i / 4]).collect();
                            assert_eq!(t, a.view().transpose().$method(b.view().transpose()));
                            let e: Vec<_> = (0..20).map(|i| case(i) $op case(k)).collect();
                            assert_eq!(e, a.$method(case(k)));
                            let last = a.view().slice(&[AxisIndex::All, AxisIndex::At(4)]);
                            let e = [e[4], e[9], e[14], e[19]];
                            assert_eq!(&e[..], last.unwrap().$method(case(k)));
                        }
                        assert!(any);
                        for (sa, sb, shape) in FITS {
                            for k in 0..M {
                                let array = |shape: &[usize], shift| {
                                    let size = shape.iter().product();
                                    let flints: Vec<_> = (0..size).map(|i| case(i + shift)).collect();
                                    FlintNDVec::<$T>::from_values(&flints, shape).unwrap()
                                };
                                let (a, b) = (array(sa, 0), array(sb, k));
                                let pairs = indices(shape).into_iter().map(|i| {
                                    (a.get(&source(&i, sa)).unwrap(), b.get(&source(&i, sb)).unwrap())
                                });
                                let (e, r): (Vec<_>, Vec<_>) = pairs.map(|(x, y)| (x $op y, y $op x)).unzip();
                                assert_eq!((e, r), (a.$method(&b), b.$method(&a)));
                            }
                        }
                    };
                }

                #[test]
                fn test_eq_intervals_matches_scalar() {
                    check_cmp!(eq_intervals, ==);
                }

                #[test]
                fn test_ne_intervals_matches_scalar() {
                    check_cmp!(ne_intervals, !=);
                }

                #[test]
                fn test_lt_intervals_matches_scalar() {
                    check_cmp!(lt_intervals, <);
                }

                #[test]
                fn test_le_intervals_matches_scalar() {
                    check_cmp!(le_intervals, <=);
                }

                #[test]
                fn test_gt_intervals_matches_scalar() {
                    check_cmp!(gt_intervals, >);
                }

                #[test]
                fn test_ge_intervals_matches_scalar() {
                    check_cmp!(ge_intervals, >=);
                }

                #[test]
                fn test_only_ne_is_true_for_nan() {
                    let nan = Flint::<$T>::from($T::NAN);
                    let a = FlintNDArray::<$T, 3>::from_values([1, 2, 3], &[3]).unwrap();
                    let n = FlintNDArray::<$T, 3>::full(nan, &[3]).unwrap();
                    assert_eq!([true; 3], a.ne_intervals(nan)[..]);
                    assert_eq!([true; 3], n.ne_intervals(&n)[..]);
                    for result in [
                        a.eq_intervals(&n),
                        a.lt_intervals(&n),
                        a.le_intervals(&n),
                        a.gt_intervals(&n),
                        a.ge_intervals(&n),
                    ] {
                        assert_eq!([false; 3], result[..]);
                    }
                }

                #[test]
                fn test_compare_empty() {
                    let a = FlintNDVec::<$T>::full(1.into(), &[0, 3]).unwrap();
                    assert!(a.eq_intervals(&a).is_empty());
                }

                #[test]
                #[should_panic(expected = "the shapes don't fit together: [4, 5] and [5, 4]")]
                fn test_compare_different_shape() {
                    let a = vec(0);
                    a.eq_intervals(a.view().transpose());
                }
            }
        };
    }

    cmp_tests!(cmp_f32, f32);
    cmp_tests!(cmp_f64, f64);
}
