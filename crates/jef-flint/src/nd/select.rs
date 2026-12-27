//! Selections: places along one axis, or the elements where a mask is true.
//!
//! The methods that read are in the trait [`FlintND`](super::FlintND). Those that
//! write are here, on [`FlintNDViewMut`].

use super::shape::{Layout, Shape};
use super::{FlintND, FlintNDVec, FlintNDView, FlintNDViewMut};
use crate::{Flint, FlintVec};

/// Places along one axis of a layout, which all exist.
struct Places<'a> {
    /// The axes before and after the selected one.
    before: Layout,
    after: Layout,
    stride: isize,
    indices: &'a [usize],
    /// The shape of the selection.
    shape: Shape,
}

impl<'a> Places<'a> {
    /// `None` if the axis or one of the places doesn't exist, or if the selection
    /// would be too big for a shape.
    fn new(layout: &Layout, axis: usize, indices: &'a [usize]) -> Option<Self> {
        let mut dims = layout.shape().dims().to_vec();
        let dim = *dims.get(axis)?;
        if indices.iter().any(|&i| i >= dim) {
            return None;
        }
        dims[axis] = indices.len();
        Some(Places {
            before: layout.axes(0..axis),
            after: layout.axes(axis + 1..dims.len()),
            stride: layout.strides()[axis],
            indices,
            shape: Shape::new(&dims)?,
        })
    }

    /// The length and the stride of the rows that the selection is made of.
    fn row(&self) -> (usize, isize) {
        let shape = self.after.shape();
        let last = shape.dims().last().zip(self.after.strides().last());
        last.map_or((1, 0), |(&len, &stride)| (len, stride))
    }

    /// `f` of the position where each row starts, in row-major order.
    fn for_each_row(&self, mut f: impl FnMut(usize)) {
        if self.shape.size() == 0 {
            return;
        }
        let has_rows = self.after.shape().ndim() > 1;
        for start in self.before.positions() {
            for &i in self.indices {
                // inside the array, because all the indices are
                let start = (start as isize + i as isize * self.stride) as usize;
                if has_rows {
                    self.after.at(start).rows().starts.for_each(&mut f);
                } else {
                    f(start);
                }
            }
        }
    }
}

pub(super) fn select<T: Copy>(
    a: FlintNDView<'_, T>,
    axis: usize,
    indices: &[usize],
) -> Option<FlintNDVec<T>> {
    let places = Places::new(a.layout(), axis, indices)?;
    let shape = places.shape;
    let (len, stride) = places.row();
    let first = a.offset() as isize;
    // one array of bounds after the other, which reads the memory more in order
    let copy = |bounds: &[T]| {
        if shape.ndim() == 1 {
            // only one row for each place, and much faster than the general case
            let position = |&i: &usize| (first + i as isize * places.stride) as usize;
            return indices.iter().map(|i| bounds[position(i)]).collect();
        }
        let mut to = Vec::with_capacity(shape.size());
        places.for_each_row(|start| {
            if len == 1 {
                to.push(bounds[start]);
            } else if stride == 1 {
                to.extend_from_slice(&bounds[start..start + len]);
            } else {
                let position = |i: usize| (start as isize + i as isize * stride) as usize;
                to.extend((0..len).map(|i| bounds[position(i)]));
            }
        });
        to
    };
    let data = FlintVec {
        lb: copy(a.lb()),
        ub: copy(a.ub()),
    };
    Some(FlintNDVec { data, shape })
}

/// The number of elements that a mask selects, or `None` if it has the wrong length.
fn count(shape: Shape, mask: &[bool]) -> Option<usize> {
    (mask.len() == shape.size()).then(|| mask.iter().filter(|&&selected| selected).count())
}

/// The positions of the elements that a mask selects.
fn masked(layout: &Layout, mask: &[bool]) -> impl Iterator<Item = usize> {
    let all = layout.positions().zip(mask);
    all.filter_map(|(position, &selected)| selected.then_some(position))
}

pub(super) fn select_mask<T: Copy>(a: FlintNDView<'_, T>, mask: &[bool]) -> Option<FlintNDVec<T>> {
    let count = count(a.shape(), mask)?;
    let mut data = FlintVec {
        lb: Vec::with_capacity(count),
        ub: Vec::with_capacity(count),
    };
    for position in masked(a.layout(), mask) {
        data.lb.push(a.lb()[position]);
        data.ub.push(a.ub()[position]);
    }
    FlintNDVec::from_flat(data, &[count])
}

/// Writing to a selection. If something doesn't fit, these write nothing and give
/// `None`.
impl<T: Copy> FlintNDViewMut<'_, T> {
    /// Set every element in the places `indices` along `axis` to `value`.
    ///
    /// Gives `None` if the axis or a place doesn't exist.
    #[must_use = "`None` means that nothing was written"]
    pub fn fill_select(&mut self, axis: usize, indices: &[usize], value: Flint<T>) -> Option<()> {
        let places = Places::new(self.layout(), axis, indices)?;
        let (len, stride) = places.row();
        places.for_each_row(|start| {
            for i in 0..len {
                self.set((start as isize + i as isize * stride) as usize, value);
            }
        });
        Some(())
    }

    /// Copy the elements of `source` to the places `indices` along `axis`, repeating
    /// them if there are fewer. If a place is given more than once, the last value
    /// stays.
    ///
    /// Gives `None` if the axis or a place doesn't exist, or if `source` doesn't fit the
    /// shape that [`FlintND::select`] would give, by the rule of
    /// [`Shape::can_be_assigned_to`].
    #[must_use = "`None` means that nothing was written"]
    pub fn assign_select(
        &mut self,
        axis: usize,
        indices: &[usize],
        source: FlintNDView<'_, T>,
    ) -> Option<()> {
        let places = Places::new(self.layout(), axis, indices)?;
        let mut values = source.assigned_to(places.shape)?.elements();
        let (len, stride) = places.row();
        places.for_each_row(|start| {
            for (i, value) in (0..len).zip(&mut values) {
                self.set((start as isize + i as isize * stride) as usize, value);
            }
        });
        Some(())
    }

    /// Set every element where `mask` is true to `value`. The mask has one bool for
    /// each element, in row-major order.
    ///
    /// Gives `None` if the mask has another length.
    #[must_use = "`None` means that nothing was written"]
    pub fn fill_mask(&mut self, mask: &[bool], value: Flint<T>) -> Option<()> {
        count(self.shape(), mask)?;
        let layout = *self.layout();
        masked(&layout, mask).for_each(|position| self.set(position, value));
        Some(())
    }

    /// Copy the elements of `source` to those where `mask` is true, in row-major order,
    /// or its single element to all of them. The mask has one bool for each element.
    ///
    /// Gives `None` if the mask has another length, or if `source` has neither one
    /// element nor one for each that is selected.
    #[must_use = "`None` means that nothing was written"]
    pub fn assign_mask(&mut self, mask: &[bool], source: FlintNDView<'_, T>) -> Option<()> {
        let shape = Shape::new(&[count(self.shape(), mask)?])?;
        let values = source.assigned_to(shape)?.elements();
        let layout = *self.layout();
        for (position, value) in masked(&layout, mask).zip(values) {
            self.set(position, value);
        }
        Some(())
    }
}

#[cfg(test)]
mod test {
    use super::super::shape::test_broadcast::{indices, source};
    use super::super::{AxisIndex, FlintNDArray};
    use super::*;

    macro_rules! select_tests {
        ($module:ident, $T:ident) => {
            mod $module {
                use super::*;

                const SHAPES: [&[usize]; 12] = [
                    &[],
                    &[1],
                    &[0],
                    &[5],
                    &[3, 4],
                    &[1, 4],
                    &[0, 3],
                    &[3, 0],
                    &[2, 3, 4],
                    &[4, 1, 3],
                    &[2, 3, 2, 3],
                    &[2, 1, 3, 1, 2, 2, 1, 2],
                ];

                /// Every element is different, and so are its two bounds.
                fn counting(shape: &[usize], start: usize) -> FlintNDVec<$T> {
                    let size: usize = shape.iter().product();
                    let lb: Vec<_> = (start..start + size).map(|i| i as $T).collect();
                    let ub = lb.iter().map(|x| x + 0.5).collect();
                    FlintNDVec::from_bounds(lb, ub, shape).unwrap()
                }

                fn bounds<A: FlintND<$T>>(a: &A) -> Vec<($T, $T)> {
                    a.view().elements().map(|x| (x.lb, x.ub)).collect()
                }

                /// The view itself, and views with other strides.
                fn views<'a>(a: &'a FlintNDVec<$T>) -> Vec<FlintNDView<'a, $T>> {
                    let a = a.view();
                    let backward: Vec<_> = (a.shape().dims().iter())
                        .map(|&len| AxisIndex::Slice {
                            start: len.saturating_sub(1),
                            step: -1,
                            len,
                        })
                        .collect();
                    let second: Vec<_> = (a.shape().dims().iter())
                        .map(|&len| AxisIndex::Slice {
                            start: 0,
                            step: 2,
                            len: len.div_ceil(2),
                        })
                        .collect();
                    let mut views = vec![
                        a,
                        a.transpose(),
                        a.slice(&backward).unwrap(),
                        a.slice(&second).unwrap().transpose(),
                    ];
                    if a.ndim() < 8 {
                        let longer = [&[2], a.shape().dims()].concat();
                        views.push(a.broadcast_to(&longer).unwrap());
                    }
                    views
                }

                /// Places along an axis of this length.
                fn places(dim: usize) -> Vec<Vec<usize>> {
                    let mut places = vec![vec![], (0..dim).collect(), (0..dim).rev().collect()];
                    if dim > 0 {
                        places.push(vec![dim - 1]);
                        places.push(vec![0, dim - 1, 0, dim / 2, dim - 1]);
                    }
                    places
                }

                fn masks(size: usize) -> [Vec<bool>; 4] {
                    [
                        vec![false; size],
                        vec![true; size],
                        (0..size).map(|i| i % 3 == 1).collect(),
                        (0..size).map(|i| i * i % 5 < 2).collect(),
                    ]
                }

                #[test]
                fn test_select_takes_the_right_elements() {
                    for shape in SHAPES {
                        let a = counting(shape, 0);
                        for a in views(&a) {
                            for (axis, &dim) in a.shape().dims().iter().enumerate() {
                                for places in places(dim) {
                                    let result = a.select(axis, &places).unwrap();
                                    let mut dims = a.shape().dims().to_vec();
                                    dims[axis] = places.len();
                                    assert_eq!(dims, result.shape().dims());
                                    let right = indices(&dims).into_iter().map(|mut index| {
                                        index[axis] = places[index[axis]];
                                        let x = a.get(&index).unwrap();
                                        (x.lb, x.ub)
                                    });
                                    assert_eq!(right.collect::<Vec<_>>(), bounds(&result));
                                }
                            }
                        }
                    }
                }

                #[test]
                fn test_select_mask_takes_the_right_elements() {
                    for shape in SHAPES {
                        let a = counting(shape, 0);
                        for a in views(&a) {
                            for mask in masks(a.size()) {
                                let result = a.select_mask(&mask).unwrap();
                                let right = bounds(&a).into_iter().zip(&mask);
                                let right: Vec<_> =
                                    right.filter(|(_, m)| **m).map(|(x, _)| x).collect();
                                assert_eq!([right.len()], result.shape().dims());
                                assert_eq!(right, bounds(&result));
                            }
                        }
                    }
                }

                #[test]
                fn test_select_with_a_comparison() {
                    let a = counting(&[2, 3], 0);
                    let three = Flint::<$T>::from(3);
                    let mask = |mask: Vec<bool>| a.select_mask(&mask).unwrap().size();
                    let sizes = (
                        mask(a.lt_intervals(three)),
                        mask(a.eq_intervals(three)),
                        mask(a.gt_intervals(three)),
                    );
                    assert_eq!((3, 1, 2), sizes);
                }

                /// Checks a write to a part of an array: `write` does it, and `expected`
                /// says what the element at an index becomes, or `None` if it stays.
                fn check_write(
                    shape: &[usize],
                    write: impl Fn(&mut FlintNDViewMut<'_, $T>) -> Option<()>,
                    expected: impl Fn(&[usize]) -> Option<($T, $T)>,
                ) {
                    let part: Vec<_> = (shape.iter())
                        .map(|&len| AxisIndex::Slice {
                            start: 1 + 2 * len.saturating_sub(1),
                            step: -2,
                            len,
                        })
                        .collect();
                    // the whole array, and every second element of a larger one, backward
                    let larger: Vec<_> = shape.iter().map(|len| 2 * len + 1).collect();
                    let mut whole = counting(shape, 0);
                    let mut larger = counting(&larger, 0);
                    let (old, old_larger) = (whole.clone(), larger.clone());
                    write(&mut whole.view_mut()).unwrap();
                    write(&mut larger.view_mut().slice_mut(&part).unwrap()).unwrap();
                    let old_part = old_larger.view().slice(&part).unwrap();
                    let mut right = old_larger.clone();
                    for index in indices(shape) {
                        let get = |a: FlintNDView<'_, $T>| {
                            let x = a.get(&index).unwrap();
                            (x.lb, x.ub)
                        };
                        let new = expected(&index);
                        assert_eq!(new.unwrap_or(get(old.view())), get(whole.view()));
                        let (lb, ub) = new.unwrap_or(get(old_part));
                        let one: Vec<_> = index.iter().map(|&i| AxisIndex::At(i)).collect();
                        let mut right = right.view_mut();
                        let mut right = right.slice_mut(&part).unwrap();
                        right.slice_mut(&one).unwrap().fill(Flint { lb, ub });
                    }
                    assert_eq!(bounds(&right), bounds(&larger));
                }

                #[test]
                fn test_write_to_places() {
                    let value = Flint { lb: -2.0, ub: -1.0 };
                    // a larger array of 8 axes would be too large
                    for shape in &SHAPES[1..11] {
                        for (axis, &dim) in shape.iter().enumerate() {
                            for places in places(dim) {
                                let last = |i: usize| places.iter().rposition(|&place| place == i);
                                check_write(
                                    shape,
                                    |a| a.fill_select(axis, &places, value),
                                    |index| last(index[axis]).map(|_| (-2.0, -1.0)),
                                );
                                // whole, and repeated along each axis
                                let mut dims = shape.to_vec();
                                dims[axis] = places.len();
                                for repeated in 0..=shape.len() {
                                    let mut from = dims.clone();
                                    if repeated < shape.len() {
                                        from[repeated] = 1;
                                    }
                                    let values = counting(&from, 1000);
                                    check_write(
                                        shape,
                                        |a| a.assign_select(axis, &places, values.view()),
                                        |index| {
                                            let mut index = index.to_vec();
                                            index[axis] = last(index[axis])?;
                                            let x = values.get(&source(&index, &from)).unwrap();
                                            Some((x.lb, x.ub))
                                        },
                                    );
                                }
                            }
                        }
                    }
                }

                #[test]
                fn test_write_to_a_mask() {
                    let value = Flint { lb: -2.0, ub: -1.0 };
                    for shape in &SHAPES[..11] {
                        let all = indices(shape);
                        for mask in masks(all.len()) {
                            // how many elements before this one are selected
                            let place = |index: &[usize]| {
                                let i = all.iter().position(|other| other == index).unwrap();
                                mask[i].then(|| mask[..i].iter().filter(|&&m| m).count())
                            };
                            check_write(
                                shape,
                                |a| a.fill_mask(&mask, value),
                                |index| place(index).map(|_| (-2.0, -1.0)),
                            );
                            let count = mask.iter().filter(|&&m| m).count();
                            for from in [&[count][..], &[1, count], &[1], &[]] {
                                let values = counting(from, 1000);
                                check_write(
                                    shape,
                                    |a| a.assign_mask(&mask, values.view()),
                                    |index| {
                                        let place = place(index)? as $T;
                                        let place = if values.size() == 1 { 0.0 } else { place };
                                        Some((1000.0 + place, 1000.5 + place))
                                    },
                                );
                            }
                        }
                    }
                }

                #[test]
                fn test_what_does_not_fit_gives_none_and_writes_nothing() {
                    let mut a = counting(&[2, 3], 0);
                    let old = bounds(&a);
                    let value = Flint::<$T>::from(9);
                    let four = counting(&[4], 0);
                    let two_rows = counting(&[2, 3], 0);
                    for (axis, places) in
                        [(0, &[0, 2][..]), (1, &[3]), (2, &[]), (0, &[usize::MAX])]
                    {
                        assert!(a.select(axis, places).is_none());
                        assert!(a.view_mut().fill_select(axis, places, value).is_none());
                        let one = counting(&[], 0);
                        let mut a = a.view_mut();
                        assert!(a.assign_select(axis, places, one.view()).is_none());
                    }
                    for mask in [&[true; 5][..], &[true; 7], &[]] {
                        assert!(a.select_mask(mask).is_none());
                        assert!(a.view_mut().fill_mask(mask, value).is_none());
                        assert!(a.view_mut().assign_mask(mask, four.view()).is_none());
                    }
                    for values in [&four, &two_rows] {
                        let mut a = a.view_mut();
                        assert!(a.assign_select(0, &[1], values.view()).is_none());
                        assert!(a.assign_mask(&[true; 6], values.view()).is_none());
                    }
                    assert_eq!(old, bounds(&a));
                    assert!(counting(&[], 0).select(0, &[]).is_none());
                    // more elements than an isize can count
                    let huge = counting(&[1], 0);
                    let huge = huge.view().broadcast_to(&[1 << 31, 1 << 31, 1]).unwrap();
                    assert!(huge.select(2, &[0, 0, 0]).is_none());
                }

                #[test]
                fn test_flat_mutable_view() {
                    let mut a = counting(&[2, 3], 0);
                    let value = Flint { lb: -2.0, ub: -1.0 };
                    a.flat_view_mut().fill_select(0, &[4, 0], value).unwrap();
                    assert_eq!([2, 3], a.shape().dims());
                    let lb: Vec<_> = bounds(&a).iter().map(|x| x.0).collect();
                    assert_eq!([-2.0, 1.0, 2.0, 3.0, -2.0, 5.0], lb[..]);
                    assert_eq!([1], counting(&[], 0).flat_view_mut().shape().dims());
                }

                #[test]
                fn test_select_from_an_inline_array() {
                    let a = FlintNDArray::<$T, 4>::from_values([1, 2, 3, 4], &[2, 2]).unwrap();
                    let column = a.select(1, &[1]).unwrap();
                    assert_eq!(vec![(2.0, 2.0), (4.0, 4.0)], bounds(&column));
                }
            }
        };
    }

    select_tests!(f32_tests, f32);
    select_tests!(f64_tests, f64);
}
