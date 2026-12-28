//! Pickling and loading. The format is described in `notes/nd-arrays.md`.
//!
//! **Pickles refer to the two functions here by name.** After the first release, neither
//! their names nor what they do with the arguments of an old pickle can change.

use jef_flint::{FlintND, FlintNDVec, MAX_DIMS, Shape};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyInt, PyTuple};

use crate::array::PyFlintArray;
use crate::scalar::PyFlint;
use crate::{export, numpy};

/// The format of the arrays that are pickled. A new one gets the next number, and
/// `_array_from_pickle` still has to load the old ones.
const FORMAT: i64 = 1;

/// The bytes of one bound.
const ITEM_SIZE: usize = size_of::<f64>();

/// Make a flint from a pickle.
#[pyfunction]
#[pyo3(signature = (lb, ub, /))]
fn _flint_from_pickle(lb: &Bound<'_, PyAny>, ub: &Bound<'_, PyAny>) -> PyResult<PyFlint> {
    PyFlint::from_exact(lb, ub)
}

/// Make a flint_array from a pickle.
#[pyfunction]
#[pyo3(signature = (format, /, *data))]
fn _array_from_pickle(
    format: &Bound<'_, PyInt>,
    data: &Bound<'_, PyTuple>,
) -> PyResult<PyFlintArray> {
    if !format.as_any().eq(FORMAT)? {
        return Err(PyValueError::new_err(format!(
            "this flint_array was pickled in format {format}, and this version of jef_flint \
             only knows format {FORMAT}"
        )));
    }
    let Ok((shape, lb, ub)) = data.extract::<(Bound<'_, PyAny>, _, _)>() else {
        return Err(PyTypeError::new_err(
            "a pickled flint_array needs a shape and two bounds",
        ));
    };
    let shape = shape_from(&shape)?;
    let (lb, ub) = (bounds_from(&lb, shape)?, bounds_from(&ub, shape)?);
    let array = FlintNDVec::from_bounds(lb, ub, shape.dims());
    let array = array.ok_or_else(numpy::not_intervals)?;
    Ok(PyFlintArray::from_core(array))
}

fn shape_from(shape: &Bound<'_, PyAny>) -> PyResult<Shape> {
    let wrong = || PyTypeError::new_err("the pickled shape is not a tuple of integers");
    let shape = shape.cast::<PyTuple>().map_err(|_| wrong())?;
    let mut dims = Vec::with_capacity(shape.len().min(MAX_DIMS));
    for dim in shape.iter() {
        let dim = dim.cast::<PyInt>().map_err(|_| wrong())?;
        dims.push(dim.extract().map_err(|_| {
            PyValueError::new_err("the pickled shape has a length that is not possible")
        })?);
    }
    Shape::new(&dims).ok_or_else(|| {
        PyValueError::new_err("the pickled shape is too big, or has too many dimensions")
    })
}

/// A copy of pickled bounds, which can be in any contiguous buffer.
fn bounds_from(bounds: &Bound<'_, PyAny>, shape: Shape) -> PyResult<Vec<f64>> {
    let py = bounds.py();
    let bytes = pickle_buffer(bounds)?
        .call_method0("raw")
        .map_err(|error| {
            if error.is_instance_of::<PyBufferError>(py) {
                PyValueError::new_err("the pickled bounds are not contiguous")
            } else {
                error
            }
        })?;
    let bytes = PyBuffer::<u8>::get(&bytes)?;
    let len = bytes.item_count();
    if !len.is_multiple_of(ITEM_SIZE) || len / ITEM_SIZE != shape.size() {
        return Err(PyValueError::new_err(format!(
            "{len} bytes of pickled bounds don't fit the shape {}",
            numpy::shape_text(shape.dims())
        )));
    }
    // for the copy of the bytes and for the numbers
    numpy::check_memory::<[f64; 2]>(shape)?;
    let bytes = bytes.to_vec(py)?;
    let (items, _) = bytes.as_chunks::<ITEM_SIZE>();
    Ok(items.iter().map(|&item| f64::from_le_bytes(item)).collect())
}

/// `pickle.PickleBuffer(obj)`
fn pickle_buffer<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = obj.py();
    let class = CLASS.get_or_try_init(py, || {
        let class = py.import("pickle")?.getattr("PickleBuffer")?;
        PyResult::Ok(class.unbind())
    })?;
    class.bind(py).call1((obj,))
}

/// A function of the package, which a pickle refers to.
fn function<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("jef_flint")?.getattr(name)
}

/// What `__reduce_ex__` of a flint gives: the function to call for loading it, and the
/// arguments.
pub fn reduce_flint<'py>(py: Python<'py>, flint: &PyFlint) -> PyResult<Bound<'py, PyTuple>> {
    let bounds = (flint.0.lb(), flint.0.ub());
    (function(py, "_flint_from_pickle")?, bounds).into_pyobject(py)
}

/// What `__reduce_ex__` of an array gives, for this version of pickle's protocol.
pub fn reduce_array<'py>(
    py: Python<'py>,
    array: &PyFlintArray,
    protocol: i64,
) -> PyResult<Bound<'py, PyTuple>> {
    // one snapshot for both bounds
    let data = array.data();
    let bounds = |upper| -> PyResult<Bound<'py, PyAny>> {
        // From protocol 5 on, pickle can take the memory as it is.
        if protocol >= 5 && cfg!(target_endian = "little") {
            return pickle_buffer(export::bounds(py, data.clone(), upper)?.as_any());
        }
        let view = data.view();
        let values = if upper { view.ub() } else { view.lb() };
        let bytes = PyBytes::new_with(py, size_of_val(values), |bytes| {
            for (to, value) in bytes.as_chunks_mut::<ITEM_SIZE>().0.iter_mut().zip(values) {
                *to = value.to_le_bytes();
            }
            Ok(())
        })?;
        Ok(bytes.into_any())
    };
    let shape = PyTuple::new(py, data.shape().dims())?;
    let arguments = (FORMAT, shape, bounds(false)?, bounds(true)?);
    (function(py, "_array_from_pickle")?, arguments).into_pyobject(py)
}

/// Add the functions that load pickles to the module.
pub fn add_to(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for function in [
        wrap_pyfunction!(_flint_from_pickle, m)?,
        wrap_pyfunction!(_array_from_pickle, m)?,
    ] {
        // pickle writes this name, not that of the compiled module
        function.setattr("__module__", "jef_flint")?;
        m.add_function(function)?;
    }
    Ok(())
}
