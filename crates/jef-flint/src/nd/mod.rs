//! Arrays of flints that carry a shape.
//!
//! The name says what the storage is, as with the flat types:
//! [`FlintNDArray`] is inline, [`FlintNDVec`] is on the heap, and
//! [`FlintNDView`] and [`FlintNDViewMut`] borrow. The first two are always
//! contiguous and row-major, so only the views have strides.

use num_traits::Float;

use crate::{Flint, FlintArray, FlintVec};

mod arith;
mod cmp;
#[cfg(test)]
mod exact;
mod fmt;
mod math;
mod product;
mod reduce;
mod select;
mod shape;
mod view;

pub use cmp::Operand;
pub use reduce::Reducible;
pub use shape::{AxisIndex, MAX_DIMS, Shape};
pub use view::{FlintNDView, FlintNDViewMut};

use crate::math_lib::MathLib;
use math::{binary_functions, unary_functions};
use shape::Layout;

/// An owned n-dimensional array of `N` flints, stored inline.
///
/// The element count is fixed at compile time and the shape is a value: 2×8
/// and 4×4 arrays are both `FlintNDArray<T, 16>`. The elements are in
/// row-major order.
///
/// Its operators are those of [`FlintArray`], which compile only for `N` from
/// 1 to 64, the sizes that `std::simd` supports. For other sizes, use the
/// operators of its view.
#[derive(Debug, Copy, Clone)]
pub struct FlintNDArray<T, const N: usize> {
    data: FlintArray<T, N>,
    shape: Shape,
}

/// An owned n-dimensional array of flints, stored on the heap.
///
/// Its size is known at runtime and fixed once it is created. The elements are
/// in row-major order.
#[derive(Debug, Clone)]
pub struct FlintNDVec<T> {
    data: FlintVec<T>,
    shape: Shape,
}

/// What all the n-dimensional types can do: say what their shape is, give their
/// elements through a view, compare and reduce them, and take elementary functions
/// of them.
pub trait FlintND<T: Copy> {
    /// A view of all the elements.
    fn view(&self) -> FlintNDView<'_, T>;

    /// The shape.
    fn shape(&self) -> Shape;

    /// The number of axes.
    fn ndim(&self) -> usize {
        self.shape().ndim()
    }

    /// The number of elements.
    fn size(&self) -> usize {
        self.shape().size()
    }

    /// One element, or `None` if the index is outside the shape or has the
    /// wrong number of axes.
    fn get(&self, index: &[usize]) -> Option<Flint<T>> {
        self.view().element(index)
    }

    /// A copy of the places `indices` along `axis`, in that order and as often as they
    /// are given. The other axes stay whole.
    ///
    /// Gives `None` if the axis or a place doesn't exist, or if the result would be too
    /// big for a [`Shape`].
    fn select(&self, axis: usize, indices: &[usize]) -> Option<FlintNDVec<T>> {
        select::select(self.view(), axis, indices)
    }

    /// A copy of the elements where `mask` is true, in row-major order, with one axis.
    ///
    /// The mask has one bool for each element, in row-major order. The comparisons, such
    /// as [`gt_intervals`](Self::gt_intervals), give that. Gives `None` if it has another
    /// length.
    fn select_mask(&self, mask: &[bool]) -> Option<FlintNDVec<T>> {
        select::select_mask(self.view(), mask)
    }

    /// `==` for each element, in row-major order: true if its interval overlaps the other.
    ///
    /// `other` is broadcast by numpy's rule, and the result has the shape that
    /// [`Shape::broadcast`] gives.
    ///
    /// # Panics
    /// Panics if the shapes don't fit together.
    #[track_caller]
    fn eq_intervals<'a>(&self, other: impl Into<Operand<'a, T>>) -> Vec<bool>
    where
        T: Float + 'a,
    {
        cmp::compare(self.view(), other.into(), |a, b| a == b)
    }

    /// `!=` for each element, in row-major order: true if its interval does not overlap the other, or either is NaN.
    ///
    /// `other` is broadcast by numpy's rule, and the result has the shape that
    /// [`Shape::broadcast`] gives.
    ///
    /// # Panics
    /// Panics if the shapes don't fit together.
    #[track_caller]
    fn ne_intervals<'a>(&self, other: impl Into<Operand<'a, T>>) -> Vec<bool>
    where
        T: Float + 'a,
    {
        cmp::compare(self.view(), other.into(), |a, b| a != b)
    }

    /// `<` for each element, in row-major order: true if its interval is entirely below the other.
    ///
    /// `other` is broadcast by numpy's rule, and the result has the shape that
    /// [`Shape::broadcast`] gives.
    ///
    /// # Panics
    /// Panics if the shapes don't fit together.
    #[track_caller]
    fn lt_intervals<'a>(&self, other: impl Into<Operand<'a, T>>) -> Vec<bool>
    where
        T: Float + 'a,
    {
        cmp::compare(self.view(), other.into(), |a, b| a < b)
    }

    /// `<=` for each element, in row-major order: true if its interval is below or overlaps the other.
    ///
    /// `other` is broadcast by numpy's rule, and the result has the shape that
    /// [`Shape::broadcast`] gives.
    ///
    /// # Panics
    /// Panics if the shapes don't fit together.
    #[track_caller]
    fn le_intervals<'a>(&self, other: impl Into<Operand<'a, T>>) -> Vec<bool>
    where
        T: Float + 'a,
    {
        cmp::compare(self.view(), other.into(), |a, b| a <= b)
    }

    /// `>` for each element, in row-major order: true if its interval is entirely above the other.
    ///
    /// `other` is broadcast by numpy's rule, and the result has the shape that
    /// [`Shape::broadcast`] gives.
    ///
    /// # Panics
    /// Panics if the shapes don't fit together.
    #[track_caller]
    fn gt_intervals<'a>(&self, other: impl Into<Operand<'a, T>>) -> Vec<bool>
    where
        T: Float + 'a,
    {
        cmp::compare(self.view(), other.into(), |a, b| a > b)
    }

    /// `>=` for each element, in row-major order: true if its interval is above or overlaps the other.
    ///
    /// `other` is broadcast by numpy's rule, and the result has the shape that
    /// [`Shape::broadcast`] gives.
    ///
    /// # Panics
    /// Panics if the shapes don't fit together.
    #[track_caller]
    fn ge_intervals<'a>(&self, other: impl Into<Operand<'a, T>>) -> Vec<bool>
    where
        T: Float + 'a,
    {
        cmp::compare(self.view(), other.into(), |a, b| a >= b)
    }

    unary_functions! {
        abs sqrt cbrt exp exp2 exp_m1 ln log2 log10 ln_1p sinh cosh tanh asinh acosh atanh
        sin cos tan asin acos atan
    }

    binary_functions! { powf rpowf hypot rhypot log rlog atan2 ratan2 }

    /// The sum of all elements: exactly 0 if there are none, and the element itself if
    /// there is one.
    ///
    /// It contains the exact sum, and stays a few ULP wide for any number of exact
    /// elements, because the rounding errors are added up too: see `notes/summation.md`
    /// in the repository.
    fn sum(&self) -> Flint<T>
    where
        T: Reducible,
    {
        reduce::sum(self.view())
    }

    /// The sums along `axes`, with the shape that [`Shape::reduced`] gives. See
    /// [`sum`](Self::sum).
    ///
    /// Gives `None` if one of `axes` isn't an axis or is repeated.
    fn sum_axes(&self, axes: &[usize]) -> Option<FlintNDVec<T>>
    where
        T: Reducible,
    {
        reduce::sum_axes(self.view(), axes)
    }

    /// The dot product of two arrays that have one axis each, of the same length: exactly
    /// 0 if there are no elements. Gives `None` for other shapes.
    ///
    /// It contains the exact result, and stays a few ULP wide for any number of exact
    /// elements, because the rounding errors of the products and of the sum are added up
    /// too: see `notes/summation.md` in the repository.
    fn dot(&self, rhs: &impl FlintND<T>) -> Option<Flint<T>>
    where
        T: Reducible,
    {
        product::dot(self.view(), rhs.view())
    }

    /// The matrix product, by the rule of numpy's `@`: the last two axes are those of the
    /// matrices, the others are broadcast, and a single axis is a row on the left and a
    /// column on the right.
    ///
    /// The result has the shape that [`Shape::matmul`] gives, and this gives `None` if that
    /// does. The elements are calculated as in [`dot`](Self::dot), but the products can be
    /// added up in another order, so the last bits can differ.
    fn matmul(&self, rhs: &impl FlintND<T>) -> Option<FlintNDVec<T>>
    where
        T: Reducible,
    {
        product::matmul(self.view(), rhs.view())
    }

    /// The product of all elements: exactly 1 if there are none, and the element itself
    /// if there is one.
    ///
    /// Every multiplication rounds each bound outward by one ULP.
    fn prod(&self) -> Flint<T>
    where
        T: Reducible,
    {
        reduce::prod(self.view())
    }

    /// The products along `axes`, with the shape that [`Shape::reduced`] gives. See
    /// [`prod`](Self::prod).
    ///
    /// Gives `None` if one of `axes` isn't an axis or is repeated.
    fn prod_axes(&self, axes: &[usize]) -> Option<FlintNDVec<T>>
    where
        T: Reducible,
    {
        reduce::prod_axes(self.view(), axes)
    }

    /// The mean of all elements: [`sum`](Self::sum), divided by their number. The mean
    /// of no elements is 0/0, so it is `[-inf, inf]`.
    fn mean(&self) -> Flint<T>
    where
        T: Reducible,
        Flint<T>: From<usize>,
    {
        reduce::mean(self.view())
    }

    /// The means along `axes`, with the shape that [`Shape::reduced`] gives. See
    /// [`mean`](Self::mean).
    ///
    /// Gives `None` if one of `axes` isn't an axis or is repeated.
    fn mean_axes(&self, axes: &[usize]) -> Option<FlintNDVec<T>>
    where
        T: Reducible,
        Flint<T>: From<usize>,
    {
        reduce::mean_axes(self.view(), axes)
    }

    /// The interval of the minimum of all elements: the smallest lower bound and the
    /// smallest upper bound. NaN if any element is.
    ///
    /// It needn't be one of the elements: the minimum of `[0, 4]` and `[1, 2]` is `[0, 2]`.
    /// Gives `None` if there are no elements.
    fn min(&self) -> Option<Flint<T>>
    where
        T: Reducible,
    {
        reduce::extreme::<T, false>(self.view())
    }

    /// The minima along `axes`, with the shape that [`Shape::reduced`] gives. See
    /// [`min`](Self::min).
    ///
    /// Gives `None` if one of `axes` isn't an axis or is repeated, or if one
    /// of them has length 0.
    fn min_axes(&self, axes: &[usize]) -> Option<FlintNDVec<T>>
    where
        T: Reducible,
    {
        reduce::extreme_axes::<T, false>(self.view(), axes)
    }

    /// The interval of the maximum of all elements: the largest lower bound and the
    /// largest upper bound. NaN if any element is.
    ///
    /// It needn't be one of the elements: the maximum of `[0, 4]` and `[1, 2]` is `[1, 4]`.
    /// Gives `None` if there are no elements.
    fn max(&self) -> Option<Flint<T>>
    where
        T: Reducible,
    {
        reduce::extreme::<T, true>(self.view())
    }

    /// The maxima along `axes`, with the shape that [`Shape::reduced`] gives. See
    /// [`max`](Self::max).
    ///
    /// Gives `None` if one of `axes` isn't an axis or is repeated, or if one
    /// of them has length 0.
    fn max_axes(&self, axes: &[usize]) -> Option<FlintNDVec<T>>
    where
        T: Reducible,
    {
        reduce::extreme_axes::<T, true>(self.view(), axes)
    }
}

/// The shape, if it has exactly `size` elements.
fn shape_of_size(dims: &[usize], size: usize) -> Option<Shape> {
    Shape::new(dims).filter(|shape| shape.size() == size)
}

/// True if every pair of bounds is an interval that could hold a number, or is
/// NaN in both bounds.
///
/// `[inf, inf]` isn't one: infinity means "too big for a float", so its lower
/// bound should be the largest float.
pub(crate) fn bounds_are_valid<T: Float>(lb: &[T], ub: &[T]) -> bool {
    lb.len() == ub.len()
        && lb.iter().zip(ub).all(|(&lb, &ub)| {
            (lb <= ub && lb != T::infinity() && ub != T::neg_infinity())
                || (lb.is_nan() && ub.is_nan())
        })
}

// -----------------------------------------------------------------------
// FlintNDArray
// -----------------------------------------------------------------------

impl<T: Copy, const N: usize> FlintNDArray<T, N> {
    /// An array of numbers in row-major order, each converted by
    /// `Flint::from`: floats are widened by one ULP of their own type, and ints
    /// are exact if the float type can hold them.
    ///
    /// Gives `None` if the shape is not valid or doesn't have `N` elements.
    pub fn from_values<V>(values: [V; N], shape: &[usize]) -> Option<Self>
    where
        V: Copy,
        Flint<T>: From<V>,
    {
        let shape = shape_of_size(shape, N)?;
        let flints = values.map(Flint::<T>::from);
        let data = FlintArray {
            lb: flints.map(|f| f.lb),
            ub: flints.map(|f| f.ub),
        };
        Some(FlintNDArray { data, shape })
    }

    /// An array from its lower and upper bounds, in row-major order. The bounds
    /// are not widened.
    ///
    /// Gives `None` if the shape is not valid or doesn't have `N` elements, or
    /// if any pair of bounds is not an interval: if `lb > ub`, if only one is
    /// NaN, or if both are the same infinity.
    pub fn from_bounds(lb: [T; N], ub: [T; N], shape: &[usize]) -> Option<Self>
    where
        T: Float,
    {
        if !bounds_are_valid(&lb, &ub) {
            return None;
        }
        Self::from_flat(FlintArray { lb, ub }, shape)
    }

    /// An array with every element equal to `value`.
    ///
    /// Gives `None` if the shape is not valid or doesn't have `N` elements.
    pub fn full(value: Flint<T>, shape: &[usize]) -> Option<Self> {
        let data = FlintArray {
            lb: [value.lb; N],
            ub: [value.ub; N],
        };
        Self::from_flat(data, shape)
    }

    /// Give a flat array a shape. Its elements are taken in row-major order.
    ///
    /// Gives `None` if the shape is not valid or doesn't have `N` elements.
    pub fn from_flat(data: FlintArray<T, N>, shape: &[usize]) -> Option<Self> {
        let shape = shape_of_size(shape, N)?;
        Some(FlintNDArray { data, shape })
    }

    /// The elements in row-major order, without the shape.
    pub fn into_flat(self) -> FlintArray<T, N> {
        self.data
    }

    /// The same elements, in the same row-major order, with another shape.
    ///
    /// Gives `None` if the shape is not valid or doesn't have `N` elements.
    pub fn reshape(self, shape: &[usize]) -> Option<Self> {
        Self::from_flat(self.data, shape)
    }

    /// A mutable view of all the elements.
    pub fn view_mut(&mut self) -> FlintNDViewMut<'_, T> {
        let layout = Layout::row_major(self.shape);
        FlintNDViewMut::new(&mut self.data.lb, &mut self.data.ub, layout)
    }
}

impl<T: Copy, const N: usize> FlintND<T> for FlintNDArray<T, N> {
    fn view(&self) -> FlintNDView<'_, T> {
        let layout = Layout::row_major(self.shape);
        FlintNDView::new(&self.data.lb, &self.data.ub, layout)
    }

    fn shape(&self) -> Shape {
        self.shape
    }
}

// -----------------------------------------------------------------------
// FlintNDVec
// -----------------------------------------------------------------------

impl<T: Copy> FlintNDVec<T> {
    /// An array of numbers in row-major order, each converted by
    /// `Flint::from`: floats are widened by one ULP of their own type, and ints
    /// are exact if the float type can hold them.
    ///
    /// Gives `None` if the shape is not valid or has another number of
    /// elements.
    pub fn from_values<V>(values: &[V], shape: &[usize]) -> Option<Self>
    where
        V: Copy,
        Flint<T>: From<V>,
    {
        let shape = shape_of_size(shape, values.len())?;
        let (lb, ub) = values
            .iter()
            .map(|&value| {
                let f = Flint::<T>::from(value);
                (f.lb, f.ub)
            })
            .unzip();
        let data = FlintVec { lb, ub };
        Some(FlintNDVec { data, shape })
    }

    /// An array from its lower and upper bounds, in row-major order. The bounds
    /// are not widened.
    ///
    /// Gives `None` if the shape is not valid or has another number of
    /// elements, or if any pair of bounds is not an interval: if `lb > ub`, if
    /// only one is NaN, or if both are the same infinity.
    pub fn from_bounds(lb: Vec<T>, ub: Vec<T>, shape: &[usize]) -> Option<Self>
    where
        T: Float,
    {
        if !bounds_are_valid(&lb, &ub) {
            return None;
        }
        Self::from_flat(FlintVec { lb, ub }, shape)
    }

    /// An array with every element equal to `value`.
    ///
    /// Gives `None` if the shape is not valid.
    pub fn full(value: Flint<T>, shape: &[usize]) -> Option<Self> {
        let shape = Shape::new(shape)?;
        let data = FlintVec {
            lb: vec![value.lb; shape.size()],
            ub: vec![value.ub; shape.size()],
        };
        Some(FlintNDVec { data, shape })
    }

    /// Give a flat vector a shape. Its elements are taken in row-major order.
    ///
    /// Gives `None` if the shape is not valid or has another number of
    /// elements.
    pub fn from_flat(data: FlintVec<T>, shape: &[usize]) -> Option<Self> {
        let shape = shape_of_size(shape, data.lb.len())?;
        Some(FlintNDVec { data, shape })
    }

    /// The elements in row-major order, without the shape.
    pub fn into_flat(self) -> FlintVec<T> {
        self.data
    }

    /// The same elements, in the same row-major order, with another shape.
    ///
    /// Gives `None` if the shape is not valid or has another number of
    /// elements.
    pub fn reshape(self, shape: &[usize]) -> Option<Self> {
        Self::from_flat(self.data, shape)
    }

    /// A mutable view of all the elements.
    pub fn view_mut(&mut self) -> FlintNDViewMut<'_, T> {
        let layout = Layout::row_major(self.shape);
        FlintNDViewMut::new(&mut self.data.lb, &mut self.data.ub, layout)
    }

    /// A view of all the elements in row-major order, with a single axis.
    pub fn flat_view(&self) -> FlintNDView<'_, T> {
        let layout = Layout::row(0, self.shape.size(), 1);
        FlintNDView::new(&self.data.lb, &self.data.ub, layout)
    }

    /// A mutable view of all the elements in row-major order, with a single axis.
    pub fn flat_view_mut(&mut self) -> FlintNDViewMut<'_, T> {
        let layout = Layout::row(0, self.shape.size(), 1);
        FlintNDViewMut::new(&mut self.data.lb, &mut self.data.ub, layout)
    }
}

impl<T: Copy> FlintND<T> for FlintNDVec<T> {
    fn view(&self) -> FlintNDView<'_, T> {
        let layout = Layout::row_major(self.shape);
        FlintNDView::new(&self.data.lb, &self.data.ub, layout)
    }

    fn shape(&self) -> Shape {
        self.shape
    }
}

#[cfg(test)]
mod test {
    use super::*;

    macro_rules! nd_tests {
        ($name:ident, $T:ident) => {
            mod $name {
                use super::*;

                const INF: $T = $T::INFINITY;
                const NAN: $T = $T::NAN;

                fn pair(f: Flint<$T>) -> ($T, $T) {
                    (f.lb, f.ub)
                }

                #[test]
                fn test_from_values_uses_scalar_rules() {
                    let floats = [0.1 as $T, -2.5, 0.0, INF, 1e30, 7.0];
                    let v = FlintNDVec::<$T>::from_values(&floats, &[2, 3]).unwrap();
                    let a = FlintNDArray::<$T, 6>::from_values(floats, &[2, 3]).unwrap();
                    let ints = [0_i64, -3, 1 << 24, (1 << 53) + 1, i64::MAX, i64::MIN];
                    let vi = FlintNDVec::<$T>::from_values(&ints, &[2, 3]).unwrap();
                    let ai = FlintNDArray::<$T, 6>::from_values(ints, &[2, 3]).unwrap();
                    for i in 0..6 {
                        let index = [i / 3, i % 3];
                        let expected = pair(floats[i].into());
                        assert_eq!(expected, pair(v.get(&index).unwrap()));
                        assert_eq!(expected, pair(a.get(&index).unwrap()));
                        let expected = pair(ints[i].into());
                        assert_eq!(expected, pair(vi.get(&index).unwrap()));
                        assert_eq!(expected, pair(ai.get(&index).unwrap()));
                    }
                }

                #[test]
                fn test_wrong_element_count() {
                    let one = Flint::<$T>::from(1);
                    for shape in [&[][..], &[5], &[2, 2], &[2, 3, 0], &[1; 9], &[1 << 33; 2]] {
                        let x = [1.0 as $T; 6];
                        assert!(FlintNDVec::<$T>::from_values(&x, shape).is_none());
                        assert!(FlintNDArray::<$T, 6>::from_values(x, shape).is_none());
                        assert!(FlintNDVec::from_bounds(x.to_vec(), x.to_vec(), shape).is_none());
                        assert!(FlintNDArray::from_bounds(x, x, shape).is_none());
                        assert!(FlintNDArray::<$T, 6>::full(one, shape).is_none());
                        let v = FlintNDVec::full(one, &[6]).unwrap();
                        let a = FlintNDArray::<$T, 6>::full(one, &[6]).unwrap();
                        assert!(FlintNDVec::from_flat(v.clone().into_flat(), shape).is_none());
                        assert!(FlintNDArray::from_flat(a.into_flat(), shape).is_none());
                        assert!(v.reshape(shape).is_none());
                        assert!(a.reshape(shape).is_none());
                    }
                }

                #[test]
                fn test_from_bounds_round_trip() {
                    let lb = [1.0, -INF, -INF, $T::MAX, NAN, -0.0, 0.1, -3.0];
                    let ub = [1.0, INF, $T::MIN, INF, NAN, 0.0, 0.2, -2.0];
                    let bits = |x: &[$T]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let v = FlintNDVec::from_bounds(lb.to_vec(), ub.to_vec(), &[2, 4]).unwrap();
                    assert_eq!(bits(&lb), bits(v.view().lb()));
                    assert_eq!(bits(&ub), bits(v.view().ub()));
                    let a = FlintNDArray::from_bounds(lb, ub, &[2, 4]).unwrap();
                    assert_eq!(bits(&lb), bits(a.view().lb()));
                    assert_eq!(bits(&ub), bits(a.view().ub()));
                }

                #[test]
                fn test_from_bounds_rejects_non_intervals() {
                    for (lb, ub) in [
                        (2.0, 1.0),
                        (NAN, 1.0),
                        (1.0, NAN),
                        (INF, INF),
                        (-INF, -INF),
                        (INF, -INF),
                    ] {
                        let (lb, ub) = ([0.0, lb], [0.0, ub]);
                        assert!(FlintNDArray::from_bounds(lb, ub, &[2]).is_none());
                        assert!(FlintNDVec::from_bounds(lb.to_vec(), ub.to_vec(), &[2]).is_none());
                    }
                    let (short, long) = (vec![1.0 as $T], vec![1.0 as $T; 2]);
                    assert!(FlintNDVec::from_bounds(short.clone(), long.clone(), &[1]).is_none());
                    assert!(FlintNDVec::from_bounds(long, short, &[2]).is_none());
                }

                #[test]
                fn test_full() {
                    let x = Flint::<$T>::from(0.1 as $T);
                    let v = FlintNDVec::full(x, &[2, 3]).unwrap();
                    let a = FlintNDArray::<$T, 6>::full(x, &[2, 3]).unwrap();
                    assert_eq!(
                        (&[x.lb; 6][..], &[x.ub; 6][..]),
                        (v.view().lb(), v.view().ub())
                    );
                    assert_eq!(
                        (&[x.lb; 6][..], &[x.ub; 6][..]),
                        (a.view().lb(), a.view().ub())
                    );
                    assert!(FlintNDVec::full(x, &[1; 9]).is_none());
                }

                #[test]
                fn test_reshape_keeps_order() {
                    let x: [$T; 6] = std::array::from_fn(|i| i as $T);
                    let v = FlintNDVec::from_bounds(x.to_vec(), x.to_vec(), &[2, 3]).unwrap();
                    let v = v.reshape(&[3, 1, 2]).unwrap();
                    let a = FlintNDArray::from_bounds(x, x, &[2, 3]).unwrap();
                    let a = a.reshape(&[3, 1, 2]).unwrap();
                    assert_eq!(&[3, 1, 2], v.shape().dims());
                    assert_eq!(&[3, 1, 2], a.shape().dims());
                    assert_eq!((5.0, 5.0), pair(v.get(&[2, 0, 1]).unwrap()));
                    assert_eq!((5.0, 5.0), pair(a.get(&[2, 0, 1]).unwrap()));
                    assert_eq!(x.to_vec(), v.into_flat().lb);
                    assert_eq!(x, a.into_flat().lb);
                }

                #[test]
                fn test_get_outside_the_shape() {
                    let v = FlintNDVec::full(Flint::<$T>::from(1), &[2, 3]).unwrap();
                    assert!(v.get(&[1, 2]).is_some());
                    for index in [&[][..], &[1], &[2, 0], &[0, 3], &[0, 0, 0]] {
                        assert!(v.get(index).is_none());
                    }
                }

                #[test]
                fn test_zero_dimensions_and_empty() {
                    let v = FlintNDVec::<$T>::from_values(&[2_i32], &[]).unwrap();
                    assert_eq!((0, 1), (v.ndim(), v.size()));
                    assert_eq!((2.0, 2.0), pair(v.get(&[]).unwrap()));
                    let v = FlintNDVec::<$T>::from_values(&[0_i32; 0], &[2, 0]).unwrap();
                    assert_eq!((2, 0), (v.ndim(), v.size()));
                    assert!(v.get(&[0, 0]).is_none());
                    let a = FlintNDArray::<$T, 0>::from_values([0_i32; 0], &[0]).unwrap();
                    assert_eq!((1, 0), (a.ndim(), a.size()));
                }

                #[test]
                fn test_eight_dimensions() {
                    let x: Vec<i32> = (0..256).collect();
                    let v = FlintNDVec::<$T>::from_values(&x, &[2; 8]).unwrap();
                    let last = v.get(&[1, 0, 0, 0, 0, 0, 0, 1]).unwrap();
                    assert_eq!((129.0, 129.0), pair(last));
                }
            }
        };
    }

    nd_tests!(nd_f32, f32);
    nd_tests!(nd_f64, f64);

    #[test]
    fn test_f32_values_widen_by_an_f32_ulp() {
        let v = FlintNDVec::<f64>::from_values(&[0.1_f32], &[1]).unwrap();
        let f = v.get(&[0]).unwrap();
        assert!(f.lb < 0.1 && 0.1 < f.ub);
        assert_eq!(0.1_f32.next_down() as f64, f.lb);
        assert_eq!(0.1_f32.next_up() as f64, f.ub);
    }
}
