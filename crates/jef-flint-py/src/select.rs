//! Indexing with masks, integer arrays and `None`.
//!
//! numpy applies its own rules: it indexes the bounds to read, and says which
//! elements a key means to write. Only what differs from numpy is checked here.
//!
//! The plainest keys have a shortcut through the core's `select`: one mask, or one
//! integer array with one axis, with only `:` beside it. That is up to 5 times as fast as
//! indexing both bounds with numpy and copying the results.

use std::sync::Arc;

use jef_flint::{FlintND, FlintNDVec, Shape};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyInt, PyList, PyRange, PySlice, PyTuple};

use crate::array::PyFlintArray;
use crate::operand::Operand;
use crate::{export, numpy};

/// A key that numpy has to explain.
pub struct ArrayKey<'py>(Bound<'py, PyAny>);

impl<'py> ArrayKey<'py> {
    /// `None` for a key of only integers, slices and `...`, or one that is wrong.
    ///
    /// Raises `IndexError` for what numpy would accept and flints don't.
    pub fn new(key: &Bound<'py, PyAny>) -> PyResult<Option<Self>> {
        if let Ok(items) = key.cast::<PyTuple>() {
            let mut needs_numpy = false;
            for item in items {
                needs_numpy |= item.is_instance_of::<PyTuple>() || is_new(&item)?;
            }
            if !needs_numpy {
                return Ok(None);
            }
            let items = items.iter().map(|item| fixed(&item));
            let items = items.collect::<PyResult<Vec<_>>>()?;
            return Ok(Some(ArrayKey(PyTuple::new(key.py(), items)?.into_any())));
        }
        Ok(if is_new(key)? {
            Some(ArrayKey(fixed(key)?))
        } else {
            None
        })
    }

    /// A copy of the elements: a flint where numpy gives a scalar.
    pub fn read(&self, array: Arc<FlintNDVec<f64>>) -> PyResult<Operand> {
        let py = self.0.py();
        if let Some(selection) = self.shortcut(array.shape())? {
            let places = &selection.places;
            numpy::check_memory::<[f64; 2]>(selection.shape)?;
            let result = match selection.axis {
                Some(axis) => array.select(axis, places),
                None => array.flat_view().select(0, places),
            };
            let result = result.expect("the places were checked");
            return Ok(Operand::from_core(result));
        }
        let key = self.copied()?;
        let lb = export::bounds_array(py, array.clone(), false)?.get_item(&key)?;
        let ub = export::bounds_array(py, array, true)?.get_item(&key)?;
        if numpy::is_ndarray(&lb)? {
            return numpy::array_from_own_bounds(&lb, &ub).map(Operand::from_core);
        }
        let numpy = py.import("numpy")?;
        let (lb, ub) = (
            numpy.call_method1("asarray", (lb,))?,
            numpy.call_method1("asarray", (ub,))?,
        );
        let element = numpy::array_from_own_bounds(&lb, &ub)?.get(&[]);
        Ok(Operand::Scalar(element.expect("there is one element")))
    }

    /// The key with copies of its arrays. numpy uses it more than once, and another
    /// thread could change them in between.
    fn copied(&self) -> PyResult<Bound<'py, PyAny>> {
        let copy = |item: Bound<'py, PyAny>| {
            if numpy::is_ndarray(&item)? {
                item.call_method0("copy")
            } else {
                Ok(item)
            }
        };
        match self.0.cast::<PyTuple>() {
            Ok(items) => {
                let items = items.iter().map(copy).collect::<PyResult<Vec<_>>>()?;
                Ok(PyTuple::new(self.0.py(), items)?.into_any())
            }
            Err(_) => copy(self.0.clone()),
        }
    }

    /// The array in the key and its axis, if all the rest is `:`.
    fn only_array(&self) -> PyResult<Option<(usize, Bound<'py, PyAny>)>> {
        let Ok(items) = self.0.cast::<PyTuple>() else {
            let is_array = numpy::is_ndarray(&self.0)?;
            return Ok(is_array.then(|| (0, self.0.clone())));
        };
        let mut array = None;
        for (axis, item) in items.iter().enumerate() {
            if numpy::is_ndarray(&item)? && array.is_none() {
                array = Some((axis, item));
            } else if !(item.is_instance_of::<PySlice>() && item.eq(PySlice::full(item.py()))?) {
                return Ok(None);
            }
        }
        Ok(array)
    }

    /// The elements that the key selects, if it is only a simple mask or integer array
    /// and nothing is wrong. Otherwise numpy has to say what it means.
    fn shortcut(&self, shape: Shape) -> PyResult<Option<Selection>> {
        let Some((axis, array)) = self.only_array()? else {
            return Ok(None);
        };
        let items = self.0.cast::<PyTuple>().map_or(1, |items| items.len());
        if items > shape.ndim() {
            return Ok(None);
        }
        let dim = shape.dims()[axis];
        let kind: char = array.getattr("dtype")?.getattr("kind")?.extract()?;
        let dims: Vec<usize> = array.getattr("shape")?.extract()?;
        let is_whole = items == 1 && dims == shape.dims();
        let places = match kind {
            'b' if is_whole || dims == [dim] => {
                let numpy = array.py().import("numpy")?;
                numpy::integers(&numpy.call_method1("flatnonzero", (array,))?)?.1
            }
            'i' | 'u' if dims.len() == 1 => {
                let mut places = numpy::integers(&array)?.1;
                for place in &mut places {
                    // a negative index has become a huge one
                    if *place >= dim {
                        *place = place.wrapping_add(dim);
                    }
                    if *place >= dim {
                        return Ok(None);
                    }
                }
                places
            }
            _ => return Ok(None),
        };
        let axis = if kind == 'b' && is_whole {
            None
        } else {
            Some(axis)
        };
        let mut selected = match axis {
            Some(_) => shape.dims().to_vec(),
            None => vec![0],
        };
        selected[axis.unwrap_or(0)] = places.len();
        Ok(Shape::new(&selected).map(|shape| Selection {
            shape,
            places,
            axis,
            is_element: false,
        }))
    }

    /// The elements that the key selects in an array of this shape.
    pub fn selection(&self, shape: Shape) -> PyResult<Selection> {
        if let Some(selection) = self.shortcut(shape)? {
            return Ok(selection);
        }
        let key = self.copied()?;
        let numpy = key.py().import("numpy")?;
        // The position of an element is the sum of its index along each axis times the
        // stride. Broadcasting the indices along an axis to the shape of the array
        // takes no memory, so this only makes arrays as large as the selection or as an
        // axis.
        let along = |axis: usize, stride: usize| -> PyResult<Bound<'py, PyAny>> {
            let dim = shape.dims()[axis];
            let mut line = vec![1; shape.ndim() - axis];
            line[0] = dim;
            let options = PyDict::new(self.0.py());
            options.set_item("dtype", "int64")?;
            // without overflow: the last is inside the array, or the array is empty
            let indices = numpy.call_method("arange", (dim,), Some(&options))?;
            let indices = indices.call_method1("reshape", (PyTuple::new(self.0.py(), line)?,))?;
            let all = numpy.call_method1("broadcast_to", (indices, shape.dims()))?;
            all.get_item(&key)?.mul(stride)
        };
        let mut stride = 1;
        let mut sum = None;
        for (axis, &dim) in shape.dims().iter().enumerate().rev() {
            let part = along(axis, if shape.size() == 0 { 0 } else { stride })?;
            sum = Some(match sum {
                Some(sum) => part.add(sum)?,
                None => part,
            });
            stride *= dim.max(1);
        }
        let positions = match sum {
            Some(sum) => sum,
            None => numpy
                .call_method1("zeros", (PyTuple::empty(self.0.py()), "int64"))?
                .get_item(&key)?,
        };
        let is_element = !numpy::is_ndarray(&positions)?;
        let positions = numpy.call_method1("asarray", (positions,))?;
        let (shape, positions) = numpy::integers(&positions)?;
        Ok(Selection {
            shape,
            places: positions,
            axis: None,
            is_element,
        })
    }
}

/// The elements that a key selects.
pub struct Selection {
    pub shape: Shape,
    /// The places along `axis`, or if there is none, the positions in all the array's
    /// elements in row-major order.
    pub places: Vec<usize>,
    pub axis: Option<usize>,
    /// Whether numpy would give a scalar.
    pub is_element: bool,
}

/// Whether an item of a key can't be read as an integer, a slice or `...`, but might
/// be something for numpy.
fn is_new(item: &Bound<'_, PyAny>) -> PyResult<bool> {
    // first the most common, to keep them fast
    if item.is_exact_instance_of::<PyInt>() || item.is_exact_instance_of::<PySlice>() {
        return Ok(false);
    }
    Ok(item.is_none()
        || item.is_instance_of::<PyList>()
        || item.is_instance_of::<PyRange>()
        || numpy::is_ndarray(item)?)
}

/// An item of a key in a form that means the same each time that numpy uses it.
fn fixed<'py>(item: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = item.py();
    if item.is_none() || item.is_instance_of::<PyEllipsis>() || item.is_exact_instance_of::<PyInt>()
    {
        return Ok(item.clone());
    }
    if let Ok(slice) = item.cast::<PySlice>() {
        let part = |name| {
            let part = slice.getattr(name)?;
            if part.is_none() || !part.hasattr("__index__")? {
                Ok(part) // numpy raises the error
            } else {
                part.call_method0("__index__")
            }
        };
        let parts = (part("start")?, part("stop")?, part("step")?);
        return py.get_type::<PySlice>().call1(parts);
    }
    if numpy::is_ndarray(item)? {
        if numpy::is_masked(item)? {
            return Err(PyIndexError::new_err(
                "a masked array can't be an index, because its mask would be lost",
            ));
        }
        let ndim: usize = item.getattr("ndim")?.extract()?;
        if ndim == 0 && item.getattr("dtype")?.getattr("kind")?.eq("b")? {
            return Err(single_bool());
        }
        // without what a subclass, such as a matrix, might do
        return py.import("numpy")?.call_method1("asarray", (item,));
    }
    if item.is_instance_of::<PyList>()
        || item.is_instance_of::<PyRange>()
        || item.is_instance_of::<PyTuple>()
    {
        let numpy = py.import("numpy")?;
        let array = numpy.call_method1("asarray", (item,))?;
        // numpy makes empty lists float arrays, but takes them as an index
        return if array.getattr("size")?.eq(0)? {
            array.call_method1("astype", ("int64",))
        } else {
            Ok(array)
        };
    }
    if item.is_instance_of::<PyBool>()
        || numpy::is_numpy_bool(item)?
        || !item.hasattr("__index__")?
    {
        return Err(wrong_index(item)?);
    }
    item.call_method0("__index__")
}

/// The error for something that can't be an item of a key.
pub fn wrong_index(item: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    if item.is_instance_of::<PyBool>() || numpy::is_numpy_bool(item)? {
        return Ok(single_bool());
    }
    if item.is_instance_of::<PyFlintArray>() {
        return Ok(PyIndexError::new_err(
            "a flint_array can't be an index: use a comparison, as in a[a > 0], \
             or an array of integers",
        ));
    }
    Ok(PyIndexError::new_err(format!(
        "an index must be made of integers, slices, '...', None, and arrays or lists of \
         integers or bools, not '{}'",
        item.get_type().name()?
    )))
}

fn single_bool() -> PyErr {
    PyIndexError::new_err(
        "a single bool can't be an index: a mask must be an array or list of bools",
    )
}

/// Raises `ValueError` for a value that can't be broadcast to a selection.
pub fn does_not_fit(from: Shape, to: Shape) -> PyErr {
    PyValueError::new_err(format!(
        "can't assign an array of shape {} to the shape {}",
        numpy::shape_text(from.dims()),
        numpy::shape_text(to.dims())
    ))
}
