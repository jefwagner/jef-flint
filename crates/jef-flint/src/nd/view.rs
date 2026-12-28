//! Borrowed n-dimensional views, with strides.

use std::ops::Range;

use super::shape::{AxisIndex, Layout, Rows, Shape};
use super::{FlintND, FlintNDVec};
use crate::{Flint, FlintVec, FlintView};

/// A borrowed n-dimensional view of flints.
///
/// The element at index `(i, j, ...)` is at position
/// `offset + i * strides[0] + j * strides[1] + ...` in both slices of bounds.
/// Strides count elements, not bytes, and can be negative.
#[derive(Debug)]
pub struct FlintNDView<'a, T> {
    lb: &'a [T],
    ub: &'a [T],
    layout: Layout,
}

// Not derived, because that would need `T: Copy`.
impl<T> Copy for FlintNDView<'_, T> {}
impl<T> Clone for FlintNDView<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: Copy> FlintNDView<'a, T> {
    /// A view of the elements that `layout` picks out of the bounds.
    pub(super) fn new(lb: &'a [T], ub: &'a [T], layout: Layout) -> Self {
        FlintNDView { lb, ub, layout }
    }

    /// The slice that holds the lower bounds. It can hold others too: use
    /// [`strides`](Self::strides) and [`offset`](Self::offset) to find those of
    /// this view.
    pub fn lb(&self) -> &'a [T] {
        self.lb
    }

    /// The slice that holds the upper bounds, laid out like
    /// [`lb`](Self::lb).
    pub fn ub(&self) -> &'a [T] {
        self.ub
    }

    /// The distance between neighbours along each axis, in elements.
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    /// The position of the first element in the slices of bounds.
    pub fn offset(&self) -> usize {
        self.layout.offset()
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Other elements in the same slices of bounds.
    pub(super) fn with_layout(&self, layout: Layout) -> Self {
        FlintNDView { layout, ..*self }
    }

    /// The view repeated for assigning it to a part of the shape `target`, or `None`
    /// if it doesn't fit.
    pub(super) fn assigned_to(self, target: Shape) -> Option<Self> {
        let layout = self.layout.to_assign(target)?;
        Some(FlintNDView { layout, ..self })
    }

    /// The elements in row-major order.
    pub(super) fn elements(self) -> impl Iterator<Item = Flint<T>> {
        self.layout.positions().map(move |p| self.at(p))
    }

    /// One element; `FlintND::get` for all the types.
    pub(super) fn element(&self, index: &[usize]) -> Option<Flint<T>> {
        self.layout.position(index).map(|p| self.at(p))
    }

    /// The element at a position in the slices of bounds.
    fn at(&self, position: usize) -> Flint<T> {
        Flint {
            lb: self.lb[position],
            ub: self.ub[position],
        }
    }

    /// A view of a part of this one, without copying. Missing trailing axes
    /// are taken whole.
    ///
    /// Gives `None` if there are more indices than axes, if an index or slice
    /// goes outside its axis, or if a step is 0.
    pub fn slice(self, index: &[AxisIndex]) -> Option<Self> {
        let layout = self.layout.slice(index)?;
        Some(FlintNDView { layout, ..self })
    }

    /// The view with its axes in reverse order, without copying.
    pub fn transpose(self) -> Self {
        let layout = self.layout.transpose();
        FlintNDView { layout, ..self }
    }

    /// A view of a larger shape that repeats the elements of this one, without
    /// copying, by the rule of [`Shape::broadcast`]. The stride along a repeated
    /// axis is 0.
    ///
    /// Gives `None` if the shape is not valid or this one doesn't fit into it.
    pub fn broadcast_to(self, shape: &[usize]) -> Option<Self> {
        let layout = self.layout.broadcast_to(Shape::new(shape)?)?;
        Some(FlintNDView { layout, ..self })
    }

    /// The elements as a flat view, if they are next to each other in row-major
    /// order.
    pub fn as_flat(&self) -> Option<FlintView<'a, T>> {
        if !self.layout.is_contiguous() {
            return None;
        }
        let start = self.layout.offset();
        let end = start + self.layout.shape().size();
        Some(FlintView {
            lb: &self.lb[start..end],
            ub: &self.ub[start..end],
        })
    }

    /// Copy the elements into a new array, in row-major order.
    pub fn to_nd_vec(&self) -> FlintNDVec<T> {
        let data = match self.as_flat() {
            Some(flat) => FlintVec {
                lb: flat.lb.to_vec(),
                ub: flat.ub.to_vec(),
            },
            None => {
                let size = self.layout.shape().size();
                let mut data = FlintVec {
                    lb: Vec::with_capacity(size),
                    ub: Vec::with_capacity(size),
                };
                self.copy_rows(&mut self.layout.rows(), usize::MAX, &mut data);
                data
            }
        };
        FlintNDVec {
            data,
            shape: self.layout.shape(),
        }
    }

    /// Append the next `count` rows, or all that are left.
    fn copy_rows(&self, rows: &mut Rows, count: usize, to: &mut FlintVec<T>) {
        for _ in 0..count {
            let Some(start) = rows.starts.next() else {
                break;
            };
            rows.copy(self.lb, start, &mut to.lb);
            rows.copy(self.ub, start, &mut to.ub);
        }
    }

    /// Call `f` with the elements as a flat view in row-major order, copying
    /// them first if they are not contiguous.
    pub(super) fn with_flat<R>(&self, f: impl FnOnce(FlintView<'_, T>) -> R) -> R {
        match self.as_flat() {
            Some(flat) => f(flat),
            None => {
                let copy = self.to_nd_vec();
                f(FlintView {
                    lb: &copy.data.lb,
                    ub: &copy.data.ub,
                })
            }
        }
    }
}

impl<T: Copy> FlintND<T> for FlintNDView<'_, T> {
    fn view(&self) -> FlintNDView<'_, T> {
        *self
    }

    fn shape(&self) -> Shape {
        self.layout.shape()
    }
}

/// A borrowed n-dimensional view of flints that can be assigned to.
///
/// It is laid out like [`FlintNDView`].
#[derive(Debug)]
pub struct FlintNDViewMut<'a, T> {
    lb: &'a mut [T],
    ub: &'a mut [T],
    layout: Layout,
}

impl<'a, T: Copy> FlintNDViewMut<'a, T> {
    /// A mutable view of the elements that `layout` picks out of the bounds.
    pub(super) fn new(lb: &'a mut [T], ub: &'a mut [T], layout: Layout) -> Self {
        FlintNDViewMut { lb, ub, layout }
    }

    /// A mutable view of a part of this one, without copying. Missing trailing
    /// axes are taken whole.
    ///
    /// Gives `None` if there are more indices than axes, if an index or slice
    /// goes outside its axis, or if a step is 0.
    pub fn slice_mut(&mut self, index: &[AxisIndex]) -> Option<FlintNDViewMut<'_, T>> {
        let layout = self.layout.slice(index)?;
        Some(FlintNDViewMut::new(self.lb, self.ub, layout))
    }

    /// A mutable view with the axes in reverse order, without copying.
    pub fn transpose_mut(&mut self) -> FlintNDViewMut<'_, T> {
        let layout = self.layout.transpose();
        FlintNDViewMut::new(self.lb, self.ub, layout)
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Set the element at a position in the slices of bounds.
    pub(super) fn set(&mut self, position: usize, value: Flint<T>) {
        self.lb[position] = value.lb;
        self.ub[position] = value.ub;
    }

    /// Set every element to `value`.
    pub fn fill(&mut self, value: Flint<T>) {
        for p in self.layout.positions() {
            self.lb[p] = value.lb;
            self.ub[p] = value.ub;
        }
    }

    /// Copy the elements of `source`, repeating them if it is smaller.
    ///
    /// # Panics
    /// Panics if `source` doesn't fit, by the rule of
    /// [`Shape::can_be_assigned_to`].
    #[track_caller]
    pub fn assign(&mut self, source: FlintNDView<'_, T>) {
        let (to, from) = (self.layout.shape(), source.layout.shape());
        let Some(layout) = source.layout.to_assign(to) else {
            panic!("can't assign an array of shape {from:?} to the shape {to:?}");
        };
        for (to, from) in self.layout.positions().zip(layout.positions()) {
            self.lb[to] = source.lb[from];
            self.ub[to] = source.ub[from];
        }
    }
}

impl<T: Copy> FlintND<T> for FlintNDViewMut<'_, T> {
    fn view(&self) -> FlintNDView<'_, T> {
        FlintNDView::new(self.lb, self.ub, self.layout)
    }

    fn shape(&self) -> Shape {
        self.layout.shape()
    }
}

/// Two views with the same shape, after repeating the elements of each as
/// needed. Panics if their shapes don't fit.
///
/// Callers handle equal shapes themselves: copying the views would take a
/// noticeable part of the time for a few elements.
#[cold]
#[track_caller]
pub(super) fn broadcast<'a, 'b, T: Copy>(
    a: FlintNDView<'a, T>,
    b: FlintNDView<'b, T>,
) -> (FlintNDView<'a, T>, FlintNDView<'b, T>) {
    let fit = a.shape().broadcast(b.shape()).and_then(|shape| {
        let (a, b) = (a.broadcast_to(shape.dims()), b.broadcast_to(shape.dims()));
        a.zip(b)
    });
    fit.unwrap_or_else(|| {
        panic!(
            "the shapes don't fit together: {:?} and {:?}",
            a.shape(),
            b.shape()
        )
    })
}

/// `f` of two views with the same shape, a block of elements at a time.
///
/// A repeated view has to be copied for the flat operators. One block fits into
/// the processor's cache, where a copy of the whole view needs new memory, which
/// takes longer than the arithmetic.
pub(super) fn in_blocks<T: Copy>(
    a: FlintNDView<'_, T>,
    b: FlintNDView<'_, T>,
    f: impl Fn(FlintView<'_, T>, FlintView<'_, T>) -> FlintVec<T>,
) -> FlintVec<T> {
    const BLOCK: usize = 1024;
    let size = a.size();
    if size <= BLOCK {
        return a.with_flat(|a| b.with_flat(|b| f(a, b)));
    }
    // a shape with more than one element has a last axis
    let row = a.shape().dims()[a.ndim() - 1];
    let count = BLOCK.div_ceil(row);
    let mut result = FlintVec {
        lb: Vec::with_capacity(size),
        ub: Vec::with_capacity(size),
    };
    let (mut a, mut b) = (Blocks::new(a), Blocks::new(b));
    for start in (0..size).step_by(count * row) {
        let end = size.min(start + count * row);
        let part = f(a.next(start..end, count), b.next(start..end, count));
        result.lb.extend_from_slice(&part.lb);
        result.ub.extend_from_slice(&part.ub);
    }
    result
}

/// Gives the elements of a view in blocks, for [`in_blocks`].
enum Blocks<'a, T> {
    Flat(FlintView<'a, T>),
    /// The view, its remaining rows, and a copy of the current block.
    Strided(FlintNDView<'a, T>, Box<Rows>, FlintVec<T>),
}

impl<'a, T: Copy> Blocks<'a, T> {
    fn new(view: FlintNDView<'a, T>) -> Self {
        match view.as_flat() {
            Some(flat) => Blocks::Flat(flat),
            None => {
                let (lb, ub) = (Vec::new(), Vec::new());
                Blocks::Strided(view, Box::new(view.layout.rows()), FlintVec { lb, ub })
            }
        }
    }

    /// The next `count` rows, which are the elements of `range`.
    fn next(&mut self, range: Range<usize>, count: usize) -> FlintView<'_, T> {
        match self {
            Blocks::Flat(flat) => FlintView {
                lb: &flat.lb[range.clone()],
                ub: &flat.ub[range],
            },
            Blocks::Strided(view, rows, copy) => {
                copy.lb.clear();
                copy.ub.clear();
                view.copy_rows(rows, count, copy);
                FlintView {
                    lb: &copy.lb,
                    ub: &copy.ub,
                }
            }
        }
    }
}

/// Panics if the shapes differ.
#[track_caller]
pub(super) fn assert_same_shape(a: Shape, b: Shape) {
    assert!(a == b, "the shapes differ: {a:?} and {b:?}");
}

#[cfg(test)]
mod test {
    use super::super::FlintNDArray;
    use super::super::shape::test_broadcast::{FITS, indices, source};
    use super::*;

    const ALL: AxisIndex = AxisIndex::All;

    fn part(start: usize, step: isize, len: usize) -> AxisIndex {
        AxisIndex::Slice { start, step, len }
    }

    /// The indices that an axis index takes from an axis, by a plain
    /// calculation.
    fn taken(index: AxisIndex, dim: usize) -> Vec<usize> {
        match index {
            AxisIndex::All => (0..dim).collect(),
            AxisIndex::At(i) => vec![i],
            AxisIndex::Slice { start, step, len } => (0..len as isize)
                .map(|i| (start as isize + i * step) as usize)
                .collect(),
        }
    }

    /// Every valid way to index an axis, with steps up to 3.
    fn axis_indices(dim: usize) -> Vec<AxisIndex> {
        let mut all = vec![ALL, part(0, 1, 0), part(dim, -1, 0)];
        for start in 0..dim {
            all.push(AxisIndex::At(start));
            for step in [-3, -2, -1, 1, 2, 3] {
                for len in 1..=dim {
                    let last = start as isize + step * (len as isize - 1);
                    if (0..dim as isize).contains(&last) {
                        all.push(part(start, step, len));
                    }
                }
            }
        }
        all
    }

    macro_rules! view_tests {
        ($name:ident, $T:ident) => {
            mod $name {
                use super::*;

                /// An array whose element at row-major position `i` is
                /// `[i, i + 0.5]`.
                fn counting(shape: &[usize]) -> FlintNDVec<$T> {
                    let size = shape.iter().product::<usize>();
                    let lb: Vec<$T> = (0..size).map(|i| i as $T).collect();
                    let ub = lb.iter().map(|x| x + 0.5).collect();
                    FlintNDVec::from_bounds(lb, ub, shape).unwrap()
                }

                fn lower(v: &FlintNDVec<$T>) -> Vec<usize> {
                    let bounds = v.data.lb.iter().zip(&v.data.ub);
                    bounds
                        .map(|(&lb, &ub)| {
                            assert_eq!(lb + 0.5, ub);
                            lb as usize
                        })
                        .collect()
                }

                /// Check one slice of a 3-d array against nested loops over
                /// the indices taken: the shape, every element, and that
                /// `fill` and `assign` change exactly those elements.
                fn check_slice(shape: [usize; 3], index: [AxisIndex; 3]) {
                    let a = counting(&shape);
                    let axes: Vec<_> = (0..3).map(|k| taken(index[k], shape[k])).collect();
                    let mut expected = vec![];
                    for i in &axes[0] {
                        for j in &axes[1] {
                            for k in &axes[2] {
                                expected.push((i * shape[1] + j) * shape[2] + k);
                            }
                        }
                    }
                    let dims: Vec<_> = (0..3)
                        .filter(|&k| !matches!(index[k], AxisIndex::At(_)))
                        .map(|k| axes[k].len())
                        .collect();
                    let view = a.view().slice(&index).unwrap();
                    assert_eq!(dims, view.shape().dims());
                    assert_eq!(expected, lower(&view.to_nd_vec()), "{shape:?} {index:?}");
                    if let Some(flat) = view.as_flat() {
                        let flat: Vec<_> = flat.lb.iter().map(|&x| x as usize).collect();
                        assert_eq!(expected, flat);
                    }

                    let mut filled = a.clone();
                    let value = Flint { lb: -1.0, ub: -0.5 };
                    filled.view_mut().slice_mut(&index).unwrap().fill(value);
                    let mut assigned = a.clone();
                    let source: Vec<$T> = (0..expected.len()).map(|i| 1000.0 + i as $T).collect();
                    let source = FlintNDVec::from_bounds(source.clone(), source, &dims).unwrap();
                    let mut target = assigned.view_mut();
                    target.slice_mut(&index).unwrap().assign(source.view());
                    for p in 0..a.size() {
                        let (f, g) = (filled.data.lb[p], assigned.data.lb[p]);
                        let (fu, gu) = (filled.data.ub[p], assigned.data.ub[p]);
                        match expected.iter().position(|&e| e == p) {
                            Some(i) => {
                                assert_eq!((-1.0, -0.5), (f, fu));
                                assert_eq!((1000.0 + i as $T, 1000.0 + i as $T), (g, gu));
                            }
                            None => {
                                assert_eq!((p as $T, p as $T + 0.5), (f, fu));
                                assert_eq!((p as $T, p as $T + 0.5), (g, gu));
                            }
                        }
                    }
                }

                #[test]
                fn test_slice_every_index() {
                    for shape in [[4, 2, 3], [1, 3, 2], [3, 1, 1], [2, 0, 2], [0, 2, 1]] {
                        for i in axis_indices(shape[0]) {
                            for j in axis_indices(shape[1]) {
                                for k in axis_indices(shape[2]) {
                                    check_slice(shape, [i, j, k]);
                                }
                            }
                        }
                    }
                }

                #[test]
                fn test_slice_takes_missing_axes_whole() {
                    let a = counting(&[2, 3, 2]);
                    let row = a.view().slice(&[AxisIndex::At(1)]).unwrap();
                    assert_eq!(&[3, 2], row.shape().dims());
                    assert_eq!(vec![6, 7, 8, 9, 10, 11], lower(&row.to_nd_vec()));
                    assert_eq!(12, a.view().slice(&[]).unwrap().size());
                }

                #[test]
                fn test_slice_of_a_slice() {
                    let a = counting(&[10]);
                    let odd = a.view().slice(&[part(1, 2, 5)]).unwrap();
                    let back = odd.slice(&[part(4, -2, 3)]).unwrap();
                    assert_eq!(vec![9, 5, 1], lower(&back.to_nd_vec()));
                    assert_eq!((&[-4][..], 9), (back.strides(), back.offset()));
                    let one = back.slice(&[AxisIndex::At(1)]).unwrap();
                    assert_eq!(0, one.ndim());
                    assert_eq!(5.0, one.get(&[]).unwrap().lb);
                }

                #[test]
                fn test_slice_outside_the_shape() {
                    let mut a = counting(&[4, 2]);
                    for index in [
                        &[AxisIndex::At(4)][..],
                        &[ALL, AxisIndex::At(2)],
                        &[ALL, ALL, ALL],
                        &[part(0, 1, 5)],
                        &[part(4, 1, 1)],
                        &[part(1, -1, 3)],
                        &[part(1, 2, 3)],
                        &[part(5, 1, 0)],
                        &[part(0, 0, 1)],
                        &[part(0, 0, 0)],
                        &[part(1, isize::MAX, 2)],
                        &[part(1, isize::MIN, 3)],
                        &[part(1, 1, usize::MAX)],
                    ] {
                        assert!(a.view().slice(index).is_none(), "{index:?}");
                        assert!(a.view_mut().slice_mut(index).is_none(), "{index:?}");
                    }
                }

                #[test]
                fn test_slice_of_one_element_ignores_the_step() {
                    let a = counting(&[4, 2]);
                    for step in [isize::MIN, isize::MAX] {
                        let row = a.view().slice(&[part(3, step, 1)]).unwrap();
                        assert_eq!(vec![6, 7], lower(&row.to_nd_vec()));
                    }
                }

                #[test]
                fn test_transpose() {
                    let mut a = counting(&[2, 3, 4]);
                    let t = a.view().transpose();
                    assert_eq!(&[4, 3, 2], t.shape().dims());
                    for (i, j, k) in [(0, 0, 0), (1, 2, 3), (1, 0, 2), (0, 2, 1)] {
                        let expected = a.get(&[i, j, k]).unwrap().lb;
                        assert_eq!(expected, t.get(&[k, j, i]).unwrap().lb);
                    }
                    let copy = t.to_nd_vec();
                    assert_eq!([0, 12, 4], lower(&copy)[..3]);
                    assert_eq!(lower(&a), lower(&copy.view().transpose().to_nd_vec()));
                    let expected = lower(&a);
                    a.view_mut().fill(0.into());
                    a.view_mut().transpose_mut().assign(copy.view());
                    assert_eq!(expected, lower(&a));
                }

                #[test]
                fn test_assign_from_a_strided_view() {
                    let a = counting(&[3, 3]);
                    let mut b = FlintNDVec::<$T>::full(0.into(), &[3, 3]).unwrap();
                    b.view_mut().assign(a.view().transpose());
                    assert_eq!(vec![0, 3, 6, 1, 4, 7, 2, 5, 8], lower(&b));
                }

                #[test]
                fn test_broadcast_to() {
                    for (a, b, result) in FITS {
                        for dims in [a, b] {
                            // the second is a transposed view with the same shape
                            let reversed: Vec<_> = dims.iter().rev().copied().collect();
                            let (plain, other) = (counting(dims), counting(&reversed));
                            for from in [plain.view(), other.view().transpose()] {
                                let to = from.broadcast_to(result).unwrap();
                                assert_eq!(result, to.shape().dims());
                                let copy = to.to_nd_vec();
                                for i in indices(result) {
                                    let e = from.get(&source(&i, dims)).unwrap();
                                    let bounds = |f: Flint<$T>| (f.lb, f.ub);
                                    assert_eq!(bounds(e), bounds(to.get(&i).unwrap()));
                                    assert_eq!(bounds(e), bounds(copy.get(&i).unwrap()));
                                }
                            }
                        }
                    }
                }

                #[test]
                fn test_broadcast_to_a_shape_that_does_not_fit() {
                    let a = counting(&[2, 1]);
                    for dims in [
                        &[][..],
                        &[2],
                        &[1, 1],
                        &[1, 3],
                        &[3, 2],
                        &[2, 2, 0, 1],
                        &[2; 9],
                    ] {
                        assert!(a.view().broadcast_to(dims).is_none(), "{dims:?}");
                    }
                }

                #[test]
                fn test_repeated_view_is_not_flat() {
                    let a = counting(&[3]);
                    let v = a.view().broadcast_to(&[2, 3]).unwrap();
                    assert_eq!(&[0, 1], v.strides());
                    assert!(v.as_flat().is_none());
                    // one row of it is
                    let row = v.slice(&[AxisIndex::At(1)]).unwrap();
                    assert_eq!(&[0.0, 1.0, 2.0], row.as_flat().unwrap().lb);
                    let back = v.transpose().slice(&[part(2, -2, 2)]).unwrap();
                    assert_eq!(vec![2, 2, 0, 0], lower(&back.to_nd_vec()));
                }

                #[test]
                fn test_assign_repeats_the_source() {
                    let zeros = FlintNDVec::<$T>::full(0.into(), &[2, 3]).unwrap();
                    for (dims, expected) in [
                        (&[][..], [0, 0, 0, 0, 0, 0]),
                        (&[3], [0, 1, 2, 0, 1, 2]),
                        (&[2, 1], [0, 0, 0, 1, 1, 1]),
                        (&[1, 1, 3], [0, 1, 2, 0, 1, 2]),
                        (&[1, 2, 3], [0, 1, 2, 3, 4, 5]),
                    ] {
                        let mut a = zeros.clone();
                        a.view_mut().assign(counting(dims).view());
                        assert_eq!(expected, lower(&a)[..]);
                    }
                    let mut a = counting(&[2, 3]);
                    let mut target = a.view_mut();
                    let mut target = target.slice_mut(&[ALL, part(2, -2, 2)]).unwrap();
                    target.assign(counting(&[2]).view());
                    assert_eq!(vec![1, 1, 0, 1, 4, 0], lower(&a));
                }

                #[test]
                #[should_panic(expected = "can't assign an array of shape [2, 3] to the shape [3]")]
                fn test_assign_does_not_repeat_the_target() {
                    let a = counting(&[2, 3]);
                    counting(&[3]).view_mut().assign(a.view());
                }

                #[test]
                #[should_panic(
                    expected = "can't assign an array of shape [3, 2] to the shape [2, 3]"
                )]
                fn test_assign_different_shape() {
                    let a = counting(&[2, 3]);
                    a.clone().view_mut().assign(a.view().transpose());
                }

                #[test]
                fn test_mutable_view_of_fixed_size_array() {
                    let mut a = FlintNDArray::<$T, 4>::full(1.into(), &[2, 2]).unwrap();
                    let mut m = a.view_mut();
                    m.slice_mut(&[ALL, AxisIndex::At(1)])
                        .unwrap()
                        .fill(2.into());
                    assert_eq!(2.0, m.get(&[1, 1]).unwrap().lb);
                    assert_eq!([1.0, 2.0, 1.0, 2.0], a.into_flat().lb);
                }

                #[test]
                fn test_zero_dimensional_view() {
                    let mut a = counting(&[]);
                    assert_eq!(vec![0], lower(&a.view().transpose().to_nd_vec()));
                    a.view_mut().fill(3.into());
                    assert_eq!(3.0, a.get(&[]).unwrap().lb);
                }
            }
        };
    }

    view_tests!(view_f32, f32);
    view_tests!(view_f64, f64);
}
