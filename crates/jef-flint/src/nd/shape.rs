//! Shapes, and the strided layouts of views.

use std::fmt;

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
/// layout was made for, and no two indices share a position.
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

#[cfg(test)]
mod test {
    use super::*;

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
