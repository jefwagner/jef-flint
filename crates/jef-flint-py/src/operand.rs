//! What can stand on either side of an operator, and the operators.
//!
//! `flint` and `flint_array` share this, so that each gives the same result
//! whichever of them Python asks first.

use std::ops::{Add, Div, Mul, Sub};
use std::sync::Arc;

use jef_flint::{Flint, FlintND, FlintNDVec, Operand as CoreOperand};
use pyo3::basic::CompareOp;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt};

use crate::array::PyFlintArray;
use crate::numpy;
use crate::scalar::PyFlint;

/// One side of an operator.
pub enum Operand {
    Scalar(Flint<f64>),
    Array(Arc<FlintNDVec<f64>>),
}

/// A flint, float, int or numpy scalar as a core flint; `None` for any other
/// type.
///
/// Raises `OverflowError` for an int too big for a float, and `TypeError` for
/// a numpy scalar of an unsupported dtype.
pub fn to_flint(obj: &Bound<'_, PyAny>) -> PyResult<Option<Flint<f64>>> {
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
    } else if numpy::is_numpy_scalar(obj)? {
        Ok(Some(numpy::flint_from_scalar(obj)?))
    } else {
        Ok(None)
    }
}

impl Operand {
    /// Anything that can be an operand; `None` for any other type.
    ///
    /// Raises the errors of [`to_flint`], and those of reading a numpy array.
    pub fn new(obj: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if let Ok(array) = obj.cast::<PyFlintArray>() {
            Ok(Some(Operand::Array(array.get().data())))
        } else if let Some(f) = to_flint(obj)? {
            Ok(Some(Operand::Scalar(f)))
        } else if numpy::is_ndarray(obj)? {
            let array = numpy::array_from_numbers(obj)?;
            Ok(Some(Operand::Array(Arc::new(array))))
        } else {
            Ok(None)
        }
    }

    /// As a Python `flint` or `flint_array`.
    pub fn into_python(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(match self {
            Operand::Scalar(f) => Bound::new(py, PyFlint(f))?.into_any(),
            Operand::Array(a) => Bound::new(py, PyFlintArray::new(a))?.into_any(),
        })
    }
}

/// An arithmetic operator.
#[derive(Copy, Clone)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
}

impl Arithmetic {
    fn apply<A, B>(self, a: A, b: B) -> <A as Add<B>>::Output
    where
        A: Add<B>
            + Sub<B, Output = <A as Add<B>>::Output>
            + Mul<B, Output = <A as Add<B>>::Output>
            + Div<B, Output = <A as Add<B>>::Output>,
    {
        match self {
            Arithmetic::Add => a + b,
            Arithmetic::Sub => a - b,
            Arithmetic::Mul => a * b,
            Arithmetic::Div => a / b,
        }
    }
}

/// `a op b`. Raises `ValueError` if both are arrays and their shapes differ.
fn arithmetic(op: Arithmetic, a: Operand, b: Operand) -> PyResult<Operand> {
    let array = match (a, b) {
        (Operand::Scalar(a), Operand::Scalar(b)) => return Ok(Operand::Scalar(op.apply(a, b))),
        (Operand::Array(a), Operand::Scalar(b)) => op.apply(a.view(), b),
        (Operand::Scalar(a), Operand::Array(b)) => op.apply(a, b.view()),
        (Operand::Array(a), Operand::Array(b)) => {
            numpy::check_same_shape(a.shape().dims(), b.shape().dims())?;
            op.apply(a.view(), b.view())
        }
    };
    Ok(Operand::Array(Arc::new(array)))
}

/// `a op b` for Python, or `b op a` if `reflected`. Gives `NotImplemented` if
/// `b` can't be an operand, so that Python tries it and then raises
/// `TypeError`.
pub fn binary<'py>(
    op: Arithmetic,
    a: Operand,
    b: &Bound<'py, PyAny>,
    reflected: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = b.py();
    let Some(b) = Operand::new(b)? else {
        return Ok(py.NotImplemented().into_bound(py));
    };
    let (a, b) = if reflected { (b, a) } else { (a, b) };
    arithmetic(op, a, b)?.into_python(py)
}

/// `a op b` for Python: a bool for two scalars, otherwise a numpy bool array.
/// Gives `NotImplemented` if `b` can't be an operand.
pub fn compare<'py>(
    op: CompareOp,
    a: Operand,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = b.py();
    let Some(b) = Operand::new(b)? else {
        return Ok(py.NotImplemented().into_bound(py));
    };
    let (op, a, b) = match (&a, &b) {
        (Operand::Scalar(a), Operand::Scalar(b)) => {
            let result = compare_flints(op, *a, *b);
            return Ok(PyBool::new(py, result).to_owned().into_any());
        }
        (Operand::Array(a), Operand::Scalar(b)) => (op, a, CoreOperand::Scalar(*b)),
        (Operand::Scalar(a), Operand::Array(b)) => (mirrored(op), b, CoreOperand::Scalar(*a)),
        (Operand::Array(a), Operand::Array(b)) => {
            numpy::check_same_shape(a.shape().dims(), b.shape().dims())?;
            (op, a, CoreOperand::View(b.view()))
        }
    };
    let values = match op {
        CompareOp::Eq => a.eq_intervals(b),
        CompareOp::Ne => a.ne_intervals(b),
        CompareOp::Lt => a.lt_intervals(b),
        CompareOp::Le => a.le_intervals(b),
        CompareOp::Gt => a.gt_intervals(b),
        CompareOp::Ge => a.ge_intervals(b),
    };
    numpy::bool_array(py, &values, a.shape().dims())
}

fn compare_flints(op: CompareOp, a: Flint<f64>, b: Flint<f64>) -> bool {
    match a.partial_cmp(&b) {
        Some(ordering) => op.matches(ordering),
        // A NaN bound: only `!=` is true.
        None => matches!(op, CompareOp::Ne),
    }
}

/// The operator that gives `a op b` as `b mirrored(op) a`.
fn mirrored(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Lt => CompareOp::Gt,
        CompareOp::Le => CompareOp::Ge,
        CompareOp::Gt => CompareOp::Lt,
        CompareOp::Ge => CompareOp::Le,
        CompareOp::Eq | CompareOp::Ne => op,
    }
}
