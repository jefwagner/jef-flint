//! `jef_flint.flint`, the core's `Flint<f64>` as an immutable Python type.

use jef_flint::Flint;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::functions::{docstring, logarithm, with_argument};
use crate::operand::{
    Arithmetic, Binary, Operand, binary, compare, compare_flints, power, to_flint,
};
use crate::{numpy, pickle};

/// A rounded floating-point interval.
///
/// Its bounds, `lb` and `ub`, are meant to contain the exact result of the
/// computation that made it. Two flints are equal if their intervals overlap,
/// and ordered if they don't.
///
/// `bool(a)` is the same as `a != 0`, so it is False if `a` could be 0.
#[pyclass(name = "flint", module = "jef_flint", frozen)]
pub struct PyFlint(pub Flint<f64>);

impl PyFlint {
    /// Raises the errors of [`numpy::exact_float`], and `ValueError` if the bounds are not
    /// an interval.
    pub fn from_exact(lb: &Bound<'_, PyAny>, ub: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (lb, ub) = (numpy::exact_float(lb)?, numpy::exact_float(ub)?);
        Flint::from_bounds(lb, ub).map(PyFlint).ok_or_else(|| {
            PyValueError::new_err(
                "the bounds are not an interval: it needs lb <= ub, or NaN in both, and can't \
                 be the same infinity twice",
            )
        })
    }
}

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

    /// A flint with exactly these bounds.
    ///
    /// They are not widened. Each is a float, or an integer that a float holds exactly.
    #[staticmethod]
    fn from_bounds(lb: &Bound<'_, PyAny>, ub: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_exact(lb, ub)
    }

    // ---- Copying and pickling ----

    // A flint never changes, so a copy is the flint itself, as for floats.
    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    fn __reduce_ex__<'py>(&self, py: Python<'py>, _protocol: i64) -> PyResult<Bound<'py, PyTuple>> {
        pickle::reduce_flint(py, self)
    }

    // ---- Bounds ----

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

    fn __bool__(&self) -> bool {
        compare_flints(CompareOp::Ne, self.0, 0.into())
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

    // A flint never changes, so this is the flint itself.
    fn __pos__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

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

    fn __pow__<'py>(
        &self,
        exponent: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        power(Operand::Scalar(self.0), exponent, modulo, false)
    }

    fn __rpow__<'py>(
        &self,
        base: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        power(Operand::Scalar(self.0), base, modulo, true)
    }

    fn __abs__(&self) -> Self {
        PyFlint(self.0.abs())
    }

    // ---- Elementary functions ----
    //
    // PyO3 takes the methods of a class from one block and doesn't expand macros
    // in it, so they are written out.

    #[doc = docstring!(sqrt)]
    fn sqrt(&self) -> Self {
        PyFlint(self.0.sqrt())
    }

    #[doc = docstring!(cbrt)]
    fn cbrt(&self) -> Self {
        PyFlint(self.0.cbrt())
    }

    #[doc = docstring!(exp)]
    fn exp(&self) -> Self {
        PyFlint(self.0.exp())
    }

    #[doc = docstring!(exp2)]
    fn exp2(&self) -> Self {
        PyFlint(self.0.exp2())
    }

    #[doc = docstring!(expm1)]
    fn expm1(&self) -> Self {
        PyFlint(self.0.exp_m1())
    }

    #[doc = docstring!(log2)]
    fn log2(&self) -> Self {
        PyFlint(self.0.log2())
    }

    #[doc = docstring!(log10)]
    fn log10(&self) -> Self {
        PyFlint(self.0.log10())
    }

    #[doc = docstring!(log1p)]
    fn log1p(&self) -> Self {
        PyFlint(self.0.ln_1p())
    }

    #[doc = docstring!(sin)]
    fn sin(&self) -> Self {
        PyFlint(self.0.sin())
    }

    #[doc = docstring!(cos)]
    fn cos(&self) -> Self {
        PyFlint(self.0.cos())
    }

    #[doc = docstring!(tan)]
    fn tan(&self) -> Self {
        PyFlint(self.0.tan())
    }

    #[doc = docstring!(asin)]
    fn asin(&self) -> Self {
        PyFlint(self.0.asin())
    }

    #[doc = docstring!(acos)]
    fn acos(&self) -> Self {
        PyFlint(self.0.acos())
    }

    #[doc = docstring!(atan)]
    fn atan(&self) -> Self {
        PyFlint(self.0.atan())
    }

    #[doc = docstring!(sinh)]
    fn sinh(&self) -> Self {
        PyFlint(self.0.sinh())
    }

    #[doc = docstring!(cosh)]
    fn cosh(&self) -> Self {
        PyFlint(self.0.cosh())
    }

    #[doc = docstring!(tanh)]
    fn tanh(&self) -> Self {
        PyFlint(self.0.tanh())
    }

    #[doc = docstring!(asinh)]
    fn asinh(&self) -> Self {
        PyFlint(self.0.asinh())
    }

    #[doc = docstring!(acosh)]
    fn acosh(&self) -> Self {
        PyFlint(self.0.acosh())
    }

    #[doc = docstring!(atanh)]
    fn atanh(&self) -> Self {
        PyFlint(self.0.atanh())
    }

    #[doc = docstring!(log)]
    #[pyo3(signature = (base=None))]
    fn log<'py>(
        &self,
        py: Python<'py>,
        base: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        logarithm(Operand::Scalar(self.0), base, py)
    }

    #[doc = docstring!(atan2)]
    #[pyo3(signature = (x, /))]
    fn atan2<'py>(&self, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        with_argument(Binary::Atan2, Operand::Scalar(self.0), x)
    }

    #[doc = docstring!(hypot)]
    #[pyo3(signature = (y, /))]
    fn hypot<'py>(&self, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        with_argument(Binary::Hypot, Operand::Scalar(self.0), y)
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
