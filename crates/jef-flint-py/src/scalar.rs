//! `jef_flint.flint`, the core's `Flint<f64>` as an immutable Python type.

use jef_flint::Flint;
use pyo3::basic::CompareOp;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};

/// A rounded floating-point interval.
///
/// Its bounds, `lb` and `ub`, are meant to contain the exact result of the
/// computation that made it. Two flints are equal if their intervals overlap,
/// and ordered if they don't.
#[pyclass(name = "flint", module = "jef_flint", frozen)]
pub struct PyFlint(Flint<f64>);

/// A flint, float or int as a core flint; `None` for any other type.
///
/// Raises `OverflowError` for an int too big for a float.
fn to_flint(obj: &Bound<'_, PyAny>) -> PyResult<Option<Flint<f64>>> {
    if let Ok(f) = obj.cast::<PyFlint>() {
        Ok(Some(f.get().0))
    } else if let Ok(x) = obj.cast::<PyFloat>() {
        Ok(Some(x.value().into()))
    } else if let Ok(i) = obj.cast::<PyInt>() {
        match i.extract::<i64>() {
            Ok(i) => Ok(Some(i.into())),
            // Python rounds the int to the nearest float, and the core widens
            // that by one ULP on each side, so the int stays inside.
            Err(_) => Ok(Some(i.extract::<f64>()?.into())),
        }
    } else {
        Ok(None)
    }
}

impl PyFlint {
    /// Apply `op` to this flint and `other`, or return `NotImplemented` so
    /// that Python tries the other operand and then raises `TypeError`.
    fn binary<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: impl Fn(Flint<f64>, Flint<f64>) -> Flint<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = other.py();
        match to_flint(other)? {
            Some(other) => Ok(Bound::new(py, PyFlint(op(self.0, other)))?.into_any()),
            None => Ok(py.NotImplemented().into_bound(py)),
        }
    }
}

#[pymethods]
impl PyFlint {
    #[new]
    #[pyo3(signature = (value, /))]
    fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        match to_flint(value)? {
            Some(f) => Ok(PyFlint(f)),
            None => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "flint() needs a flint, float or int, not '{}'",
                value.get_type().name()?
            ))),
        }
    }

    /// The lower bound of the interval.
    #[getter]
    fn lb(&self) -> f64 {
        self.0.lb()
    }

    /// The upper bound of the interval.
    #[getter]
    fn ub(&self) -> f64 {
        self.0.ub()
    }

    fn __repr__(&self) -> String {
        self.0.to_string()
    }

    // Equality means overlap, which isn't transitive, so no useful hash can
    // agree with it.
    #[classattr]
    const __hash__: Option<Py<PyAny>> = None;

    // ---- Arithmetic ----

    fn __neg__(&self) -> Self {
        PyFlint(-self.0)
    }

    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| a + b)
    }

    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| b + a)
    }

    fn __sub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| a - b)
    }

    fn __rsub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| b - a)
    }

    fn __mul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| a * b)
    }

    fn __rmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| b * a)
    }

    fn __truediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| a / b)
    }

    fn __rtruediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.binary(other, |a, b| b / a)
    }

    // ---- Comparison ----

    fn __richcmp__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = other.py();
        let Some(other) = to_flint(other)? else {
            return Ok(py.NotImplemented().into_bound(py));
        };
        let result = match self.0.partial_cmp(&other) {
            Some(ordering) => op.matches(ordering),
            // A NaN bound: only `!=` is true.
            None => matches!(op, CompareOp::Ne),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any())
    }
}
