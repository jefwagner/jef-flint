//! Shapes, and the strided layouts of views.

use std::fmt;
use std::ops::Range;

/// The largest number of dimensions a shape can have.
pub const MAX_DIMS: usize = 8;

/// The length of an n-dimensional array along each of its axes.
///
/// A shape has at most [`MAX_DIMS`] axes. No axes means a single element, and
/// an axis of length 0 means no elements.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    ndim: usize,
    // axes past `ndim` are 0, so that the derived equality is right
    dims: [usize; MAX_DIMS],
}

impl Shape {
    /// A shape from its axis lengths.
    ///
    /// Gives `None` for more than [`MAX_DIMS`] axes, or if the element count
    /// doesn't fit in an `isize`. Axes of length 0 are left out of that count,
    /// so that the strides always fit too.
    pub fn new(dims: &[usize]) -> Option<Self> {
        let mut shape = Shape {
            ndim: dims.len(),
            dims: [0; MAX_DIMS],
        };
        shape.dims.get_mut(..dims.len())?.copy_from_slice(dims);
        let count = dims
            .iter()
            .filter(|&&d| d != 0)
            .try_fold(1_usize, |n, &d| n.checked_mul(d))?;
        isize::try_from(count).ok()?;
        Some(shape)
    }

    /// The axis lengths.
    pub fn dims(&self) -> &[usize] {
        &self.dims[..self.ndim]
    }

    /// The number of axes.
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// The number of elements.
    pub fn size(&self) -> usize {
        self.dims().iter().product()
    }

    /// The shape of a result for two arrays, by numpy's broadcasting rule.
    ///
    /// The shapes are lined up at their last axes. Two axes fit if they have the
    /// same length, or if one has length 1 or is missing: that one is repeated.
    ///
    /// Gives `None` if the shapes don't fit, or if [`Shape::new`] would refuse
    /// the result.
    pub fn broadcast(self, other: Shape) -> Option<Shape> {
        let (long, short) = if self.ndim < other.ndim {
            (other, self)
        } else {
            (self, other)
        };
        let mut dims = long.dims;
        let extra = long.ndim - short.ndim;
        for (dim, &other) in dims[extra..].iter_mut().zip(short.dims()) {
            if *dim == 1 {
                *dim = other;
            } else if other != 1 && other != *dim {
                return None;
            }
        }
        Shape::new(&dims[..long.ndim])
    }

    /// The shape of the matrix product of two arrays, by the rule of numpy's `@`.
    ///
    /// The last two axes are those of the matrices, and the others are broadcast as in
    /// [`broadcast`](Self::broadcast). A shape with one axis is a row on the left and a
    /// column on the right, and the result doesn't have that axis.
    ///
    /// Gives `None` if either has no axes, if the shapes don't fit, or if [`Shape::new`]
    /// would refuse the result.
    pub fn matmul(self, other: Shape) -> Option<Shape> {
        let (a, b) = (self.dims(), other.dims());
        let (&a_len, a_rest) = a.split_last()?;
        // the axis to add up, and those after it
        let (b_rest, b_end) = b.split_at(b.len().saturating_sub(2));
        let (&b_len, columns) = b_end.split_first()?;
        if a_len != b_len {
            return None;
        }
        let (a_rest, rows) = a_rest.split_at(a_rest.len().saturating_sub(1));
        let stack = Shape::new(a_rest)?.broadcast(Shape::new(b_rest)?)?;
        Shape::new(&[stack.dims(), rows, columns].concat())
    }

    /// The shape without some of its axes, or with length 1 there if `keep_axes`:
    /// that of a sum or another reduction along `axes`.
    ///
    /// Gives `None` if one of `axes` isn't an axis of this shape, or is repeated.
    pub fn reduced(self, axes: &[usize], keep_axes: bool) -> Option<Shape> {
        let mut is_reduced = [false; MAX_DIMS];
        for &axis in axes {
            if axis >= self.ndim || is_reduced[axis] {
                return None;
            }
            is_reduced[axis] = true;
        }
        let mut dims = Vec::with_capacity(self.ndim);
        for (&dim, is_reduced) in self.dims().iter().zip(is_reduced) {
            if !is_reduced {
                dims.push(dim);
            } else if keep_axes {
                dims.push(1);
            }
        }
        Shape::new(&dims)
    }

    /// True if an array of this shape can be assigned to a part of an array that
    /// has the shape `target`.
    ///
    /// It can be repeated as in [`broadcast`](Self::broadcast), but `target`
    /// can't. Leading axes that `target` doesn't have must have length 1.
    pub fn can_be_assigned_to(self, target: Shape) -> bool {
        Layout::row_major(self).to_assign(target).is_some()
    }
}

/// Prints the axis lengths, for example `[2, 3]`.
impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.dims().fmt(f)
    }
}

/// What to take along one axis when slicing a view.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AxisIndex {
    /// The whole axis.
    All,
    /// One index. The axis is dropped from the result.
    At(usize),
    /// The `len` indices `start`, `start + step`, `start + 2 * step`, ...
    Slice {
        /// The first index.
        start: usize,
        /// The distance between indices: negative to go backward, never 0.
        step: isize,
        /// The number of indices.
        len: usize,
    },
}

/// Where the elements of a view are in its slices of bounds.
///
/// # Invariant
/// Every index inside the shape is at a valid position in the slices that the
/// layout was made for. In a mutable view, no two indices share a position; only
/// [`broadcast_to`](Self::broadcast_to) makes layouts where they do, and those are
/// for shared views.
#[derive(Debug, Copy, Clone)]
pub(super) struct Layout {
    shape: Shape,
    // in elements; entries past `shape.ndim()` are not used
    strides: [isize; MAX_DIMS],
    offset: usize,
}

impl Layout {
    /// The layout of contiguous row-major data.
    pub(super) fn row_major(shape: Shape) -> Self {
        let mut strides = [0; MAX_DIMS];
        let mut stride = 1;
        for (axis, &dim) in shape.dims().iter().enumerate().rev() {
            strides[axis] = stride;
            // can't overflow: `Shape::new` checked this product
            stride *= dim.max(1) as isize;
        }
        Layout {
            shape,
            strides,
            offset: 0,
        }
    }

    pub(super) fn shape(&self) -> Shape {
        self.shape
    }

    pub(super) fn strides(&self) -> &[isize] {
        &self.strides[..self.shape.ndim]
    }

    pub(super) fn offset(&self) -> usize {
        self.offset
    }

    /// The position of one element, or `None` if the index is outside the
    /// shape or has the wrong number of axes.
    pub(super) fn position(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.shape.ndim {
            return None;
        }
        let mut position = self.offset as isize;
        for ((&i, &dim), &stride) in index.iter().zip(self.shape.dims()).zip(self.strides()) {
            if i >= dim {
                return None;
            }
            position += i as isize * stride;
        }
        Some(position as usize)
    }

    /// The layout of a part of this one. Missing trailing axes are taken whole.
    pub(super) fn slice(&self, index: &[AxisIndex]) -> Option<Self> {
        if index.len() > self.shape.ndim {
            return None;
        }
        let mut dims = [0; MAX_DIMS];
        let mut strides = [0; MAX_DIMS];
        let mut ndim = 0;
        let mut offset = self.offset as isize;
        for (axis, (&dim, &stride)) in self.shape.dims().iter().zip(self.strides()).enumerate() {
            let (new_dim, new_stride) = match index.get(axis).copied().unwrap_or(AxisIndex::All) {
                AxisIndex::All => (dim, stride),
                AxisIndex::At(i) => {
                    if i >= dim {
                        return None;
                    }
                    offset += i as isize * stride;
                    continue;
                }
                AxisIndex::Slice { start, step, len } => {
                    if !slice_fits(start, step, len, dim) {
                        return None;
                    }
                    if len > 0 {
                        offset += start as isize * stride;
                    }
                    // the step of a shorter slice is never used, and could
                    // be large enough to overflow
                    (len, if len > 1 { stride * step } else { stride })
                }
            };
            dims[ndim] = new_dim;
            strides[ndim] = new_stride;
            ndim += 1;
        }
        let shape = Shape { ndim, dims };
        Some(Layout {
            shape,
            strides,
            // with no elements, the offset could point outside the data
            offset: if shape.size() == 0 {
                0
            } else {
                offset as usize
            },
        })
    }

    /// The layout with its axes in reverse order.
    pub(super) fn transpose(mut self) -> Self {
        let ndim = self.shape.ndim;
        self.shape.dims[..ndim].reverse();
        self.strides[..ndim].reverse();
        self
    }

    /// The layout that repeats the elements to fill a larger shape, with stride 0
    /// along each repeated axis. `None` if they don't fit.
    pub(super) fn broadcast_to(&self, shape: Shape) -> Option<Self> {
        let extra = shape.ndim.checked_sub(self.shape.ndim)?;
        let mut strides = [0; MAX_DIMS];
        for (axis, (&dim, &stride)) in self.shape.dims().iter().zip(self.strides()).enumerate() {
            if dim == shape.dims[extra + axis] {
                strides[extra + axis] = stride;
            } else if dim != 1 {
                return None;
            }
        }
        Some(Layout {
            shape,
            strides,
            offset: self.offset,
        })
    }

    /// The layout for assigning the elements to a view of the shape `target`:
    /// repeated, and without the leading axes of length 1 that are too many.
    pub(super) fn to_assign(self, target: Shape) -> Option<Self> {
        let extra = self.shape.ndim.saturating_sub(target.ndim);
        if self.shape.dims[..extra].iter().any(|&dim| dim != 1) {
            return None;
        }
        self.slice(&[AxisIndex::At(0); MAX_DIMS][..extra])?
            .broadcast_to(target)
    }

    /// The layout of one row of `len` elements, the first at position `start`.
    pub(super) fn row(start: usize, len: usize, stride: isize) -> Self {
        let mut row = Layout {
            shape: Shape {
                ndim: 1,
                dims: [0; MAX_DIMS],
            },
            strides: [0; MAX_DIMS],
            offset: start,
        };
        row.shape.dims[0] = len;
        row.strides[0] = stride;
        row
    }

    /// The layout of some neighbouring axes, at index 0 of the others.
    pub(super) fn axes(&self, axes: Range<usize>) -> Self {
        let mut part = Layout::row(self.offset, 0, 0);
        part.shape.ndim = axes.len();
        part.shape.dims[..axes.len()].copy_from_slice(&self.shape.dims[axes.clone()]);
        part.strides[..axes.len()].copy_from_slice(&self.strides[axes]);
        part
    }

    /// The layout of a single axis as a matrix with one row, or one column.
    pub(super) fn as_matrix(&self, is_column: bool) -> Self {
        let (len, stride) = (self.shape.dims[0], self.strides[0]);
        let mut matrix = Layout::row(self.offset, 1, 0);
        matrix.shape.ndim = 2;
        let axis = usize::from(!is_column);
        matrix.shape.dims[1 - axis] = 1;
        matrix.strides[1 - axis] = 0;
        matrix.shape.dims[axis] = len;
        matrix.strides[axis] = stride;
        matrix
    }

    /// The same layout with its first element at another position.
    pub(super) fn at(&self, offset: usize) -> Self {
        Layout { offset, ..*self }
    }

    /// Divide the axes into those in `axes` and the others. The two layouts have the
    /// same elements in the same order, but can have fewer axes.
    pub(super) fn split(&self, axes: &[usize]) -> Split {
        let none = Layout::row(self.offset, 0, 0);
        let (mut kept, mut reduced) = (none, none);
        (kept.shape.ndim, reduced.shape.ndim) = (0, 0);
        let mut last_is_reduced = false;
        for (axis, (&dim, &stride)) in self.shape.dims().iter().zip(self.strides()).enumerate() {
            if dim == 1 {
                continue;
            }
            last_is_reduced = axes.contains(&axis);
            let part = if last_is_reduced {
                &mut reduced
            } else {
                &mut kept
            };
            // Two axes that continue each other become one, for longer rows. The
            // order of the elements stays the same.
            if let Some(last) = part.shape.ndim.checked_sub(1)
                && part.strides[last] == dim as isize * stride
            {
                part.shape.dims[last] *= dim;
                part.strides[last] = stride;
                continue;
            }
            part.shape.dims[part.shape.ndim] = dim;
            part.strides[part.shape.ndim] = stride;
            part.shape.ndim += 1;
        }
        Split {
            kept,
            reduced,
            last_is_reduced,
        }
    }

    /// True if the elements are next to each other, in row-major order.
    pub(super) fn is_contiguous(&self) -> bool {
        let mut expected = 1;
        for (&dim, &stride) in self.shape.dims().iter().zip(self.strides()).rev() {
            if dim == 0 {
                return true;
            }
            // the stride of an axis with one element is never used
            if dim > 1 && stride != expected {
                return self.shape.size() == 0;
            }
            expected *= dim as isize;
        }
        true
    }

    /// The rows along the last axis, in row-major order. The layout must have an
    /// axis.
    pub(super) fn rows(&self) -> Rows {
        let last = self.shape.ndim - 1;
        let mut starts = *self;
        starts.shape.ndim = last;
        starts.shape.dims[last] = 0;
        Rows {
            starts: starts.positions(),
            len: self.shape.dims[last],
            stride: self.strides[last],
        }
    }

    /// The positions of all elements, in row-major order.
    pub(super) fn positions(&self) -> Positions {
        Positions {
            layout: *self,
            index: [0; MAX_DIMS],
            position: self.offset as isize,
            left: self.shape.size(),
        }
    }
}

/// The layout of an array that is reduced along some axes, in two parts.
///
/// Each position in `kept` is that of one result. `reduced`, moved there with
/// [`Layout::at`], has the elements that are reduced to it.
pub(super) struct Split {
    pub(super) kept: Layout,
    pub(super) reduced: Layout,
    /// Whether the last axis that is longer than 1 is one of the reduced.
    pub(super) last_is_reduced: bool,
}

/// True if a slice stays inside an axis of length `dim`.
fn slice_fits(start: usize, step: isize, len: usize, dim: usize) -> bool {
    if step == 0 {
        return false;
    }
    if len == 0 {
        return start <= dim;
    }
    let last = isize::try_from(len - 1)
        .ok()
        .and_then(|n| n.checked_mul(step))
        .and_then(|distance| start.checked_add_signed(distance));
    start < dim && last.is_some_and(|last| last < dim)
}

/// Iterator over the positions of a layout's elements, in row-major order.
pub(super) struct Positions {
    layout: Layout,
    index: [usize; MAX_DIMS],
    position: isize,
    left: usize,
}

impl Iterator for Positions {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        self.left = self.left.checked_sub(1)?;
        let position = self.position as usize;
        for axis in (0..self.layout.shape.ndim).rev() {
            let stride = self.layout.strides[axis];
            self.index[axis] += 1;
            self.position += stride;
            if self.index[axis] < self.layout.shape.dims[axis] {
                break;
            }
            // past the end of this axis: back to its start, and on to the next
            self.position -= stride * self.index[axis] as isize;
            self.index[axis] = 0;
        }
        Some(position)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for Positions {}

/// The rows of a layout. Copying them whole is several times as fast as copying
/// single elements.
pub(super) struct Rows {
    /// Where each row starts.
    pub(super) starts: Positions,
    /// The number of elements in a row.
    pub(super) len: usize,
    /// The distance between neighbours in a row.
    pub(super) stride: isize,
}

impl Rows {
    /// Append the row that starts at the position `start` in `data`.
    pub(super) fn copy<T: Copy>(&self, data: &[T], start: usize, to: &mut Vec<T>) {
        match self.stride {
            0 => to.resize(to.len() + self.len, data[start]),
            1 => to.extend_from_slice(&data[start..start + self.len]),
            stride => {
                let position = |i| (start as isize + i as isize * stride) as usize;
                to.extend((0..self.len).map(|i| data[position(i)]));
            }
        }
    }
}

/// Help for the tests of broadcasting in this module and its neighbours.
#[cfg(test)]
pub(super) mod test_broadcast {
    /// Two shapes that fit together, and the shape of the result.
    pub type Fit = (&'static [usize], &'static [usize], &'static [usize]);
    pub const FITS: [Fit; 14] = [
        (&[2, 3], &[3], &[2, 3]),
        (&[2, 3], &[2, 1], &[2, 3]),
        (&[2, 3], &[1], &[2, 3]),
        (&[2, 3], &[], &[2, 3]),
        (&[4, 1], &[1, 5], &[4, 5]),
        (&[4, 1], &[5], &[4, 5]),
        (&[1, 1, 3], &[2, 1], &[1, 2, 3]),
        (&[3, 1, 2], &[4, 1], &[3, 4, 2]),
        (&[2, 1, 3, 1], &[4, 1, 5], &[2, 4, 3, 5]),
        (&[1; 8], &[2], &[1, 1, 1, 1, 1, 1, 1, 2]),
        (
            &[2, 1, 1, 1, 1, 1, 1, 3],
            &[2, 1],
            &[2, 1, 1, 1, 1, 1, 2, 3],
        ),
        (&[0, 3], &[1], &[0, 3]),
        (&[1, 3], &[0, 1], &[0, 3]),
        (&[0], &[], &[0]),
    ];

    /// All indices of a shape, in row-major order.
    pub fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
        shape.iter().fold(vec![vec![]], |all, &dim| {
            let longer = |i: &Vec<usize>| {
                let start = i.clone();
                (0..dim).map(move |k| [&start[..], &[k]].concat())
            };
            all.iter().flat_map(longer).collect()
        })
    }

    /// Where the element at `index` of the result comes from in an operand.
    pub fn source(index: &[usize], shape: &[usize]) -> Vec<usize> {
        let last = &index[index.len() - shape.len()..];
        let pairs = last.iter().zip(shape);
        pairs
            .map(|(&i, &dim)| if dim == 1 { 0 } else { i })
            .collect()
    }
}

#[cfg(test)]
mod test {
    use super::test_broadcast::FITS;
    use super::*;

    fn shape(dims: &[usize]) -> Shape {
        Shape::new(dims).unwrap()
    }

    #[test]
    fn test_broadcast_shapes_that_fit() {
        for (a, b, result) in FITS {
            let (a, b, result) = (shape(a), shape(b), Some(shape(result)));
            assert_eq!((result, result), (a.broadcast(b), b.broadcast(a)));
            assert_eq!(Some(a), a.broadcast(a));
        }
    }

    #[test]
    fn test_broadcast_shapes_that_do_not_fit() {
        for (a, b) in [
            (&[2, 3][..], &[2][..]),
            (&[2, 3], &[3, 2]),
            (&[2, 3], &[3, 3]),
            (&[2, 3], &[0]),
            (&[2, 0], &[2]),
            (&[2, 1, 3], &[3, 2, 3]),
        ] {
            assert_eq!(None, shape(a).broadcast(shape(b)));
            assert_eq!(None, shape(b).broadcast(shape(a)));
        }
        // each is valid, but the result has too many elements
        let (a, b) = (shape(&[1 << 32, 1]), shape(&[1 << 32]));
        assert_eq!(None, a.broadcast(b));
    }

    #[test]
    fn test_can_be_assigned_to() {
        let to = shape(&[2, 3]);
        for dims in [
            &[][..],
            &[1],
            &[3],
            &[2, 1],
            &[1, 3],
            &[2, 3],
            &[1, 1, 3],
            &[1; 8],
        ] {
            assert!(shape(dims).can_be_assigned_to(to), "{dims:?}");
        }
        for dims in [&[2][..], &[3, 2], &[0], &[0, 3], &[2, 1, 3], &[4, 3]] {
            assert!(!shape(dims).can_be_assigned_to(to), "{dims:?}");
        }
        assert!(shape(&[1, 1]).can_be_assigned_to(shape(&[])));
        assert!(shape(&[1]).can_be_assigned_to(shape(&[0])));
        assert!(!shape(&[2]).can_be_assigned_to(shape(&[1])));
    }

    #[test]
    fn test_shape_size() {
        for (dims, size) in [
            (&[][..], 1),
            (&[5], 5),
            (&[2, 3, 4], 24),
            (&[2, 0, 4], 0),
            (&[1; 8], 1),
        ] {
            let shape = Shape::new(dims).unwrap();
            assert_eq!(
                (dims, dims.len(), size),
                (shape.dims(), shape.ndim(), shape.size())
            );
        }
    }

    #[test]
    fn test_shape_with_too_many_dimensions() {
        assert!(Shape::new(&[1; 8]).is_some());
        assert_eq!(None, Shape::new(&[1; 9]));
    }

    #[test]
    fn test_shape_with_too_many_elements() {
        let max = isize::MAX as usize;
        assert!(Shape::new(&[max]).is_some());
        assert_eq!(None, Shape::new(&[max + 1]));
        assert_eq!(None, Shape::new(&[max, 3]));
        assert_eq!(None, Shape::new(&[1 << 32, 1 << 32]));
        // no elements, but the strides would overflow
        assert_eq!(None, Shape::new(&[0, max, 3]));
    }

    #[test]
    fn test_shape_equality_and_debug() {
        assert_eq!(Shape::new(&[2, 3]), Shape::new(&[2, 3]));
        assert_ne!(Shape::new(&[2]), Shape::new(&[2, 0]));
        assert_eq!("[2, 3]", format!("{:?}", Shape::new(&[2, 3]).unwrap()));
    }

    #[test]
    fn test_row_major_strides() {
        let strides = |dims| {
            Layout::row_major(Shape::new(dims).unwrap())
                .strides()
                .to_vec()
        };
        assert_eq!(vec![12, 4, 1], strides(&[2, 3, 4]));
        assert_eq!(vec![4, 4, 1], strides(&[2, 0, 4]));
        assert!(strides(&[]).is_empty());
    }

    #[test]
    fn test_is_contiguous() {
        let all = AxisIndex::All;
        let first = |len| AxisIndex::Slice {
            start: 0,
            step: 1,
            len,
        };
        let layout = Layout::row_major(Shape::new(&[4, 3, 2]).unwrap());
        assert!(layout.is_contiguous());
        assert!(layout.slice(&[first(2)]).unwrap().is_contiguous());
        assert!(layout.slice(&[AxisIndex::At(1)]).unwrap().is_contiguous());
        // one row of part of the middle axis
        assert!(layout.slice(&[first(1), first(2)]).unwrap().is_contiguous());
        assert!(!layout.slice(&[all, first(2)]).unwrap().is_contiguous());
        assert!(!layout.slice(&[all, all, first(1)]).unwrap().is_contiguous());
        assert!(!layout.transpose().is_contiguous());
        // no elements
        assert!(
            layout
                .slice(&[first(0), all, first(1)])
                .unwrap()
                .is_contiguous()
        );
    }
}
