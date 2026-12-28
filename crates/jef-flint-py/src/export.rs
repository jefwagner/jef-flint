//! Lending the bounds of an array to numpy without copying them.

use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::Arc;

use jef_flint::{FlintND, FlintNDVec};
use pyo3::exceptions::PyBufferError;
use pyo3::ffi;
use pyo3::prelude::*;

/// The lower or upper bounds of an array, as a read-only buffer.
///
/// It shares ownership of the array, which is never written to while it is
/// shared, so the bounds stay alive and unchanged as long as this object does.
#[pyclass(name = "_Bounds", module = "jef_flint", frozen)]
pub struct PyBounds {
    data: Arc<FlintNDVec<f64>>,
    upper: bool,
    // in the form that a buffer points to: strides in bytes
    shape: Box<[ffi::Py_ssize_t]>,
    strides: Box<[ffi::Py_ssize_t]>,
}

const ITEM_SIZE: usize = size_of::<f64>();

impl PyBounds {
    fn new(data: Arc<FlintNDVec<f64>>, upper: bool) -> Self {
        // neither overflows: the elements are in memory, and an empty array
        // has no strides that are used
        let view = data.view();
        let shape = view.shape().dims().iter().map(|&n| n as isize).collect();
        let strides = view.strides().iter();
        let strides = strides
            .map(|n| n.wrapping_mul(ITEM_SIZE as isize))
            .collect();
        PyBounds {
            data,
            upper,
            shape,
            strides,
        }
    }

    /// The bounds in row-major order. An owned array is always contiguous.
    fn values(&self) -> &[f64] {
        let view = self.data.view();
        if self.upper { view.ub() } else { view.lb() }
    }
}

/// A read-only numpy array of the lower or upper bounds, without copying.
pub fn bounds_array<'py>(
    py: Python<'py>,
    data: Arc<FlintNDVec<f64>>,
    upper: bool,
) -> PyResult<Bound<'py, PyAny>> {
    py.import("numpy")?
        .call_method1("asarray", (bounds(py, data, upper)?,))
}

/// The lower or upper bounds of an array, as a read-only buffer that is not a copy.
pub fn bounds(
    py: Python<'_>,
    data: Arc<FlintNDVec<f64>>,
    upper: bool,
) -> PyResult<Bound<'_, PyBounds>> {
    Bound::new(py, PyBounds::new(data, upper))
}

#[pymethods]
impl PyBounds {
    /// Fill in `view` for a consumer that asks for a buffer.
    ///
    /// # Safety
    /// Python calls this with a valid `view`.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("the buffer view is null"));
        }
        let asks_for = |flag| flags & flag == flag;
        let bounds = slf.get();
        let error = if asks_for(ffi::PyBUF_WRITABLE) {
            Some("the bounds of a flint_array are read-only")
        } else if asks_for(ffi::PyBUF_F_CONTIGUOUS) && bounds.shape.len() > 1 {
            Some("the bounds of a flint_array are in row-major order")
        } else {
            None
        };
        if let Some(message) = error {
            // SAFETY: `view` is valid, and the protocol asks for a null `obj`
            // on failure.
            unsafe { (*view).obj = ptr::null_mut() };
            return Err(PyBufferError::new_err(message));
        }

        let values = bounds.values();
        // SAFETY: `view` is valid. The pointers in it lead to memory owned by
        // `slf`: its boxes, and the array, which it owns through an `Arc`. `slf`
        // is frozen, and an array is only written to through `Arc::make_mut`,
        // which copies it if it is shared, so nothing moves or changes. `obj`
        // holds a reference to `slf` until the consumer releases the buffer.
        // The buffer is marked read-only, so nobody writes through the casts to
        // `*mut`.
        unsafe {
            (*view).buf = values.as_ptr() as *mut c_void;
            (*view).len = size_of_val(values) as ffi::Py_ssize_t;
            (*view).itemsize = ITEM_SIZE as ffi::Py_ssize_t;
            (*view).readonly = 1;
            (*view).ndim = bounds.shape.len() as c_int;
            (*view).format = if asks_for(ffi::PyBUF_FORMAT) {
                c"d".as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).shape = if asks_for(ffi::PyBUF_ND) {
                bounds.shape.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).strides = if asks_for(ffi::PyBUF_STRIDES) {
                bounds.strides.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
            (*view).obj = slf.into_ptr();
        }
        Ok(())
    }
}
