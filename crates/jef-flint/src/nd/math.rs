//! Elementary functions of n-dimensional arrays: the scalar's functions,
//! applied to each element.
//!
//! The methods themselves are in the trait [`FlintND`](super::FlintND), written
//! by the macros here.

use super::view::broadcast;
use super::{FlintND, FlintNDVec, FlintNDView, Operand};
use crate::math_lib::MathLib;
use crate::{Flint, FlintVec, FlintView};

/// The elements of a flat view.
fn flints<T: Copy>(a: FlintView<'_, T>) -> impl Iterator<Item = Flint<T>> {
    let bounds = a.lb.iter().zip(a.ub);
    bounds.map(|(&lb, &ub)| Flint { lb, ub })
}

fn collect<T>(flints: impl Iterator<Item = Flint<T>>) -> FlintVec<T> {
    let (lb, ub) = flints.map(|f| (f.lb, f.ub)).unzip();
    FlintVec { lb, ub }
}

/// `f` of each element.
pub(super) fn map<T: Copy>(
    a: FlintNDView<'_, T>,
    f: impl Fn(Flint<T>) -> Flint<T>,
) -> FlintNDVec<T> {
    FlintNDVec {
        data: a.with_flat(|a| collect(flints(a).map(f))),
        shape: a.shape(),
    }
}

/// `f` of each pair of elements.
#[track_caller]
pub(super) fn map_pairs<T: MathLib>(
    a: FlintNDView<'_, T>,
    b: Operand<'_, T>,
    f: impl Fn(Flint<T>, Flint<T>) -> Flint<T>,
) -> FlintNDVec<T> {
    match b {
        Operand::Scalar(b) => map(a, |a| f(a, b)),
        Operand::View(b) => {
            if a.shape() != b.shape() {
                let (a, b) = broadcast(a, b);
                return map_pairs(a, Operand::View(b), f);
            }
            let data = a.with_flat(|a| {
                b.with_flat(|b| collect(flints(a).zip(flints(b)).map(|(a, b)| f(a, b))))
            });
            FlintNDVec {
                data,
                shape: a.shape(),
            }
        }
    }
}

/// Methods for functions of one argument.
macro_rules! unary_functions {
    ($($name:ident)*) => {$(
        #[doc = concat!("[`Flint::", stringify!($name), "`] of each element.")]
        fn $name(&self) -> FlintNDVec<T>
        where
            T: MathLib,
        {
            math::map(self.view(), |x| x.$name())
        }
    )*};
}

/// Methods for functions of two arguments, with the array as the first or, for
/// the second name, as the second.
macro_rules! binary_functions {
    ($($name:ident $reversed:ident)*) => {$(
        #[doc = concat!(
            "[`Flint::", stringify!($name), "`] of each element, and the element at the same ",
            "index of `other` or the same scalar. Arrays are broadcast by numpy's rule: ",
            "see [`Shape::broadcast`].\n\n",
            "# Panics\nPanics if the shapes don't fit together.",
        )]
        #[track_caller]
        fn $name<'a>(&self, other: impl Into<Operand<'a, T>>) -> FlintNDVec<T>
        where
            T: MathLib + 'a,
        {
            math::map_pairs(self.view(), other.into(), |x, y| x.$name(y))
        }

        #[doc = concat!(
            "[`Flint::", stringify!($name), "`] of the scalar `first`, with each element as ",
            "the second argument.",
        )]
        fn $reversed(&self, first: Flint<T>) -> FlintNDVec<T>
        where
            T: MathLib,
        {
            math::map(self.view(), |x| first.$name(x))
        }
    )*};
}

pub(super) use {binary_functions, unary_functions};

#[cfg(test)]
mod test {
    use super::super::shape::test_broadcast::{FITS, source};
    use super::super::{AxisIndex, FlintNDArray, Shape};
    use super::*;

    macro_rules! math_tests {
        ($module:ident, $T:ident, unary { $($name:ident)* } binary { $($name2:ident $reversed:ident)* }) => {
            mod $module {
                use super::*;

                const INF: $T = $T::INFINITY;
                const CASES: [($T, $T); 11] = [
                    (0.25, 0.5),
                    (1.0, 1.0),
                    (-0.5, 0.75),
                    (2.0, 2.0),
                    (0.0, 0.0),
                    (-3.0, -3.0),
                    (3.0, 4.5),
                    (-7.0, -2.0),
                    ($T::MAX, INF),
                    (-INF, INF),
                    ($T::NAN, $T::NAN),
                ];

                fn case(i: usize) -> Flint<$T> {
                    let (lb, ub) = CASES[i % CASES.len()];
                    Flint { lb, ub }
                }

                fn vec(shape: &[usize], shift: usize) -> FlintNDVec<$T> {
                    let size = shape.iter().product();
                    let flints: Vec<_> = (0..size).map(|i| case(i + shift)).collect();
                    FlintNDVec::from_values(&flints, shape).unwrap()
                }

                /// Check the shape, and each element bit for bit. All NaNs count
                /// as the same.
                fn check(a: &FlintNDVec<$T>, shape: Shape, f: impl Fn(&[usize]) -> Flint<$T>) {
                    assert_eq!(a.shape(), shape);
                    let bits = |x: $T| if x.is_nan() { None } else { Some(x.to_bits()) };
                    let mut index = vec![0; shape.ndim()];
                    for _ in 0..shape.size() {
                        let (a, e) = (a.get(&index).unwrap(), f(&index));
                        assert_eq!((bits(a.lb), bits(a.ub)), (bits(e.lb), bits(e.ub)), "{index:?}");
                        for (i, &dim) in index.iter_mut().zip(shape.dims()).rev() {
                            *i += 1;
                            if *i < dim {
                                break;
                            }
                            *i = 0;
                        }
                    }
                }

                /// Calls `f` with arrays of several shapes and with strided views.
                fn each_view(f: impl Fn(FlintNDView<'_, $T>, FlintNDView<'_, $T>)) {
                    for shape in [&[][..], &[3], &[4, 7], &[2, 3, 4], &[2, 0]] {
                        for shift in 0..CASES.len() {
                            f(vec(shape, 0).view(), vec(shape, shift).view());
                        }
                    }
                    let part = |start, step, len| AxisIndex::Slice { start, step, len };
                    let parts = [part(5, -2, 3), AxisIndex::All, part(1, 3, 4)];
                    for shift in 0..CASES.len() {
                        let (a, b) = (vec(&[6, 4, 11], 0), vec(&[6, 4, 11], shift));
                        f(a.view().transpose(), b.view().transpose());
                        let (a, b) = (a.view().slice(&parts), b.view().slice(&parts));
                        assert!(a.unwrap().as_flat().is_none());
                        f(a.unwrap(), b.unwrap());
                    }
                }

                $(
                    #[test]
                    fn $name() {
                        each_view(|a, _| {
                            check(&a.$name(), a.shape(), |i| a.get(i).unwrap().$name());
                        });
                    }
                )*

                $(
                    #[test]
                    fn $name2() {
                        each_view(|a, b| {
                            let (x, y) = (|i: &[usize]| a.get(i).unwrap(), |i: &[usize]| b.get(i).unwrap());
                            check(&a.$name2(b), a.shape(), |i| x(i).$name2(y(i)));
                            for k in 0..CASES.len() {
                                let s = case(k);
                                check(&a.$name2(s), a.shape(), |i| x(i).$name2(s));
                                check(&a.$reversed(s), a.shape(), |i| s.$name2(x(i)));
                            }
                        });
                        for (sa, sb, shape) in FITS {
                            for shift in 0..CASES.len() {
                                let (a, b) = (vec(sa, 0), vec(sb, shift));
                                let x = |i: &[usize]| a.get(&source(i, sa)).unwrap();
                                let y = |i: &[usize]| b.get(&source(i, sb)).unwrap();
                                let shape = Shape::new(shape).unwrap();
                                check(&a.$name2(&b), shape, |i| x(i).$name2(y(i)));
                                check(&b.$name2(&a), shape, |i| y(i).$name2(x(i)));
                            }
                        }
                    }
                )*

                #[test]
                fn test_owned_types() {
                    let a = vec(&[2, 2], 0);
                    let fixed: [_; 4] = std::array::from_fn(case);
                    let fixed = FlintNDArray::<$T, 4>::from_values(fixed, &[2, 2]).unwrap();
                    check(&fixed.exp(), a.shape(), |i| a.get(i).unwrap().exp());
                    check(&a.hypot(&fixed), a.shape(), |i| {
                        a.get(i).unwrap().hypot(a.get(i).unwrap())
                    });
                }

                #[test]
                #[should_panic(expected = "the shapes don't fit together: [2, 3] and [2]")]
                fn test_different_shapes() {
                    let _ = vec(&[2, 3], 0).atan2(&vec(&[2], 0));
                }
            }
        };
    }

    math_tests! {
        math_f32, f32,
        unary {
            abs sqrt cbrt exp exp2 exp_m1 ln log2 log10 ln_1p sinh cosh tanh asinh acosh atanh
            sin cos tan asin acos atan
        }
        binary { powf rpowf hypot rhypot log rlog atan2 ratan2 }
    }
    math_tests! {
        math_f64, f64,
        unary {
            abs sqrt cbrt exp exp2 exp_m1 ln log2 log10 ln_1p sinh cosh tanh asinh acosh atanh
            sin cos tan asin acos atan
        }
        binary { powf rpowf hypot rhypot log rlog atan2 ratan2 }
    }
}
