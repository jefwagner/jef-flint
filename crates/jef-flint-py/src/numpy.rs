//! Reading numpy arrays and scalars, and making numpy arrays.
//!
//! numpy is reached by calling it from here and through Python's buffer
//! protocol, never through its C API, so one wheel works with numpy 1 and 2.

use std::hint::black_box;

use jef_flint::{Flint, FlintNDVec, MAX_DIMS, Shape};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyByteArray, PyFloat, PyInt, PyTuple, PyType};

/// The class `numpy.<name>`, imported once.
macro_rules! numpy_class {
    ($py:expr, $name:literal) => {{
        static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        CLASS.import($py, "numpy", $name)
    }};
}

/// Whether `obj` is a numpy array, of any dtype.
pub fn is_ndarray(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(numpy_class!(obj.py(), "ndarray")?)
}

/// Whether `obj` is a numpy scalar, of any dtype.
pub fn is_numpy_scalar(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(numpy_class!(obj.py(), "generic")?)
}

/// Whether `obj` is a numpy bool scalar.
pub fn is_numpy_bool(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(numpy_class!(obj.py(), "bool_")?)
}

/// Whether a numpy array is a masked array.
pub fn is_masked(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = array.py();
    if array.is_exact_instance(numpy_class!(py, "ndarray")?) {
        return Ok(false);
    }
    static MASKED: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    array.is_instance(MASKED.import(py, "numpy.ma", "MaskedArray")?)
}

/// The kinds of number that can become flints.
#[derive(Copy, Clone, PartialEq)]
enum Number {
    Float32,
    Float64,
    Signed,
    Unsigned,
}

impl Number {
    /// The kind of number in a numpy array or scalar. Raises `TypeError` for a
    /// dtype that is not supported.
    fn of(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dtype = obj.getattr("dtype")?;
        // `char` tells float64 from a longdouble of the same size
        match (
            dtype.getattr("kind")?.extract::<char>()?,
            dtype.getattr("char")?.extract::<char>()?,
        ) {
            ('f', 'f') => Ok(Number::Float32),
            ('f', 'd') => Ok(Number::Float64),
            ('i', _) => Ok(Number::Signed),
            ('u', _) => Ok(Number::Unsigned),
            _ => Err(PyTypeError::new_err(format!(
                "numpy dtype '{dtype}' is not supported: use float32, float64 or an integer dtype"
            ))),
        }
    }
}

/// A numpy scalar as a flint, by the rules of its dtype.
pub fn flint_from_scalar(obj: &Bound<'_, PyAny>) -> PyResult<Flint<f64>> {
    let number = Number::of(obj)?;
    let value = obj.call_method0("item")?;
    Ok(match number {
        // exact: the value came from a float32
        Number::Float32 => (value.extract::<f64>()? as f32).into(),
        Number::Float64 => value.extract::<f64>()?.into(),
        Number::Signed => value.extract::<i64>()?.into(),
        Number::Unsigned => value.extract::<u64>()?.into(),
    })
}

/// The shape of a numpy array. Raises `TypeError` if it isn't one that can be
/// read, and `ValueError` if it has too many dimensions.
fn readable_shape(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if !is_ndarray(obj)? {
        return Err(PyTypeError::new_err(format!(
            "expected a numpy array, not '{}'",
            obj.get_type().name()?
        )));
    }
    if is_masked(obj)? {
        return Err(PyTypeError::new_err(
            "masked arrays are not supported, because the mask would be lost",
        ));
    }
    let shape: Vec<usize> = obj.getattr("shape")?.extract()?;
    if shape.len() > MAX_DIMS {
        return Err(PyValueError::new_err(format!(
            "arrays have at most {MAX_DIMS} dimensions, not {}",
            shape.len()
        )));
    }
    Ok(shape)
}

/// Copy the elements of a numpy array in row-major order, converted to
/// `dtype`, which must be the native numpy name for `T`.
fn elements<T: Element>(obj: &Bound<'_, PyAny>, dtype: &str) -> PyResult<Vec<T>> {
    let py = obj.py();
    // This also fixes the byte order, the memory order and the alignment. The
    // byte order matters: on little-endian machines, PyO3 0.30 takes big-endian
    // buffers for native ones.
    let native = py
        .import("numpy")?
        .call_method1("require", (obj, dtype, "CA"))?
        // flat, because PyO3 can't read a buffer without dimensions
        .call_method1("reshape", (-1,))?
        // numpy 1 can keep an explicit "<" in the dtype, which PyO3 refuses
        .call_method1("view", (dtype,))?;
    PyBuffer::<T>::get(&native)?.to_vec(py)
}

/// An array of intervals around the numbers in a numpy array.
pub fn array_from_numbers(obj: &Bound<'_, PyAny>) -> PyResult<FlintNDVec<f64>> {
    let shape = readable_shape(obj)?;
    let array = match Number::of(obj)? {
        // not converted to float64 first: that would hide its lower precision
        Number::Float32 => FlintNDVec::from_values(&elements::<f32>(obj, "float32")?, &shape),
        Number::Float64 => FlintNDVec::from_values(&elements::<f64>(obj, "float64")?, &shape),
        Number::Signed => FlintNDVec::from_values(&elements::<i64>(obj, "int64")?, &shape),
        Number::Unsigned => FlintNDVec::from_values(&elements::<u64>(obj, "uint64")?, &shape),
    };
    array.ok_or_else(|| shape_too_big(&shape))
}

/// An array with exactly the given bounds.
pub fn array_from_bounds(
    lb: &Bound<'_, PyAny>,
    ub: &Bound<'_, PyAny>,
) -> PyResult<FlintNDVec<f64>> {
    let shape = readable_shape(lb)?;
    check_same_shape(&shape, &readable_shape(ub)?)?;
    for bounds in [lb, ub] {
        if !matches!(Number::of(bounds)?, Number::Float32 | Number::Float64) {
            return Err(PyTypeError::new_err(format!(
                "bounds must be float64 or float32, not {}",
                bounds.getattr("dtype")?
            )));
        }
    }
    // float32 to float64 is exact
    let (lb, ub) = (elements(lb, "float64")?, elements(ub, "float64")?);
    if Shape::new(&shape).is_none() {
        return Err(shape_too_big(&shape));
    }
    FlintNDVec::from_bounds(lb, ub, &shape).ok_or_else(not_intervals)
}

/// The error for bounds that are no intervals.
pub fn not_intervals() -> PyErr {
    PyValueError::new_err(
        "not every pair of bounds is an interval: each needs lb <= ub, or NaN in both, \
         and can't be the same infinity twice",
    )
}

/// A Python float, a numpy float64 or float32, or an integer that a float holds exactly,
/// as that float.
///
/// Raises `ValueError` for other integers, and `TypeError` for anything else.
pub fn exact_float(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(x) = obj.cast::<PyFloat>() {
        return Ok(x.value());
    }
    if is_numpy_scalar(obj)? {
        Number::of(obj)?; // raises the error for unsupported dtypes
        return exact_float(&obj.call_method0("item")?);
    }
    let Ok(i) = obj.cast::<PyInt>() else {
        return Err(PyTypeError::new_err(format!(
            "a bound must be a float or an integer, not '{}'",
            obj.get_type().name()?
        )));
    };
    match i.extract::<f64>() {
        // Python compares the two exactly
        Ok(x) if i.as_any().eq(x)? => Ok(x),
        _ => Err(PyValueError::new_err(
            "a float can't hold this integer exactly, and rounding would move the bound",
        )),
    }
}

/// An array from the bounds of elements of a `flint_array`, which are intervals.
pub fn array_from_own_bounds(
    lb: &Bound<'_, PyAny>,
    ub: &Bound<'_, PyAny>,
) -> PyResult<FlintNDVec<f64>> {
    let shape = readable_shape(lb)?;
    check_same_shape(&shape, &readable_shape(ub)?)?;
    check_memory::<[f64; 2]>(Shape::new(&shape).ok_or_else(|| shape_too_big(&shape))?)?;
    let (lb, ub) = (elements(lb, "float64")?, elements(ub, "float64")?);
    let array = FlintNDVec::from_bounds(lb, ub, &shape);
    array.ok_or_else(|| PyValueError::new_err("the bounds are not those of an array"))
}

/// The shape and the elements, in row-major order, of an array of integers. Negative
/// ones wrap around.
pub fn integers(obj: &Bound<'_, PyAny>) -> PyResult<(Shape, Vec<usize>)> {
    let shape = readable_shape(obj)?;
    let shape = Shape::new(&shape).ok_or_else(|| shape_too_big(&shape))?;
    check_memory::<[usize; 2]>(shape)?;
    let integers = elements::<i64>(obj, "int64")?;
    Ok((shape, integers.into_iter().map(|i| i as usize).collect()))
}

/// A new numpy bool array.
pub fn bool_array<'py>(
    py: Python<'py>,
    values: &[bool],
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let bytes: Vec<u8> = values.iter().map(|&b| b.into()).collect();
    let memory = PyByteArray::new(py, &bytes);
    let shape = PyTuple::new(py, shape)?;
    numpy_class!(py, "ndarray")?.call1((shape, "bool", memory))
}

fn shape_too_big(shape: &[usize]) -> PyErr {
    PyValueError::new_err(format!("the shape {} is too big", shape_text(shape)))
}

/// Raise `ValueError` if the shapes differ.
pub fn check_same_shape(a: &[usize], b: &[usize]) -> PyResult<()> {
    if a == b {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "the shapes differ: {} and {}",
        shape_text(a),
        shape_text(b)
    )))
}

/// The shape of a result for two arrays, by numpy's broadcasting rule.
///
/// Raises `ValueError` if the shapes don't fit together, and `MemoryError` if
/// there isn't enough memory for the result.
pub fn broadcast_shape(a: Shape, b: Shape) -> PyResult<Shape> {
    if a == b {
        return Ok(a);
    }
    let shape = a.broadcast(b).ok_or_else(|| {
        PyValueError::new_err(format!(
            "the shapes don't fit together: {} and {}",
            shape_text(a.dims()),
            shape_text(b.dims())
        ))
    })?;
    // the bounds of the result and of two repeated operands
    check_memory::<[f64; 6]>(shape)?;
    Ok(shape)
}

/// Raise `MemoryError` if there isn't enough memory for one `T` per element.
///
/// For results that can be much larger than their operands: the core would abort
/// the whole process if it couldn't get the memory.
pub fn check_memory<T>(shape: Shape) -> PyResult<()> {
    // `black_box` keeps the compiler from leaving out an allocation that isn't used
    let mut memory = Vec::<T>::new();
    let result = memory.try_reserve_exact(shape.size());
    black_box(&memory);
    result.map_err(|_| {
        PyMemoryError::new_err(format!(
            "not enough memory for an array of shape {}",
            shape_text(shape.dims())
        ))
    })
}

/// numpy's `AxisError`, for an axis that an array with `ndim` dimensions doesn't have.
pub fn axis_error(axis: &Bound<'_, PyAny>, ndim: usize) -> PyResult<PyErr> {
    let numpy = axis.py().import("numpy")?;
    // numpy 2 has it only here, and numpy before 1.25 only in the main module
    let module = match numpy.getattr_opt("exceptions")? {
        Some(exceptions) => exceptions,
        None => numpy.into_any(),
    };
    let error = module.getattr("AxisError")?.call1((axis, ndim))?;
    Ok(PyErr::from_value(error))
}

/// A shape as Python prints a tuple.
pub fn shape_text(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        _ => {
            let dims: Vec<_> = shape.iter().map(usize::to_string).collect();
            format!("({})", dims.join(", "))
        }
    }
}
