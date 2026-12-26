//! `jef_flint.flint`, the core's `Flint<f64>` as an immutable Python type.

use jef_flint::Flint;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::operand::{Arithmetic, Operand, binary, compare, to_flint};

/// A rounded floating-point interval.
///
/// Its bounds, `lb` and `ub`, are meant to contain the exact result of the
/// computation that made it. Two flints are equal if their intervals overlap,
/// and ordered if they don't.
#[pyclass(name = "flint", module = "jef_flint", frozen)]
pub struct PyFlint(pub Flint<f64>);

#[pymethods]
impl PyFlint {
    #[new]
    #[pyo3(signature = (value, /))]
    fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        match to_flint(value)? {
            Some(f) => Ok(PyFlint(f)),
            None => Err(PyTypeError::new_err(format!(
                "flint() needs a flint, float, int or numpy scalar, not '{}'",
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

    // numpy then leaves operators with its arrays and scalars to this class,
    // instead of looping over them and making arrays of objects.
    #[classattr]
    fn __array_ufunc__() -> Option<Py<PyAny>> {
        None
    }

    // ---- Arithmetic ----

    fn __neg__(&self) -> Self {
        PyFlint(-self.0)
    }

    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Add, Operand::Scalar(self.0), other, false)
    }

    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Add, Operand::Scalar(self.0), other, true)
    }

    fn __sub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Sub, Operand::Scalar(self.0), other, false)
    }

    fn __rsub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Sub, Operand::Scalar(self.0), other, true)
    }

    fn __mul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Mul, Operand::Scalar(self.0), other, false)
    }

    fn __rmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Mul, Operand::Scalar(self.0), other, true)
    }

    fn __truediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Div, Operand::Scalar(self.0), other, false)
    }

    fn __rtruediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        binary(Arithmetic::Div, Operand::Scalar(self.0), other, true)
    }

    // ---- Comparison ----

    fn __richcmp__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        compare(op, Operand::Scalar(self.0), other)
    }
}
