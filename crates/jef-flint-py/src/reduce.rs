//! The reductions of `flint_array`: which axes a call means, and its errors.

use std::sync::Arc;

use jef_flint::{Flint, FlintND, FlintNDVec};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};

use crate::numpy;
use crate::operand::Operand;

/// What to reduce with.
#[derive(Copy, Clone, Debug)]
pub enum Reduction {
    Sum,
    Prod,
    Mean,
    Min,
    Max,
}

/// The arguments of a reduction.
pub struct Options<'a, 'py> {
    pub axis: Option<&'a Bound<'py, PyAny>>,
    pub keepdims: bool,
    // numpy passes these two as None, in np.sum(a) and its like
    pub dtype: Option<&'a Bound<'py, PyAny>>,
    pub out: Option<&'a Bound<'py, PyAny>>,
}

impl Reduction {
    fn name(self) -> String {
        format!("{self:?}").to_lowercase()
    }

    /// `None` for the minimum or maximum of nothing.
    fn all(self, a: &FlintNDVec<f64>) -> Option<Flint<f64>> {
        match self {
            Reduction::Sum => Some(a.sum()),
            Reduction::Prod => Some(a.prod()),
            Reduction::Mean => Some(a.mean()),
            Reduction::Min => a.min(),
            Reduction::Max => a.max(),
        }
    }

    /// `None` for the minimum or maximum of nothing, if `axes` are valid.
    fn along(self, a: &FlintNDVec<f64>, axes: &[usize]) -> Option<FlintNDVec<f64>> {
        match self {
            Reduction::Sum => a.sum_axes(axes),
            Reduction::Prod => a.prod_axes(axes),
            Reduction::Mean => a.mean_axes(axes),
            Reduction::Min => a.min_axes(axes),
            Reduction::Max => a.max_axes(axes),
        }
    }
}

/// Reduce an array: to a flint if no axes are left, otherwise to an array.
pub fn reduce(with: Reduction, a: &FlintNDVec<f64>, options: Options) -> PyResult<Operand> {
    for (name, value) in [("dtype", options.dtype), ("out", options.out)] {
        if value.is_some() {
            return Err(PyTypeError::new_err(format!(
                "{}() of a flint_array doesn't support {name}: it must be None",
                with.name()
            )));
        }
    }
    let axes = match options.axis {
        Some(axis) => axes(axis, a.ndim())?,
        None => (0..a.ndim()).collect(),
    };
    let repeated = || PyValueError::new_err("duplicate value in 'axis'");
    let shape = a.shape().reduced(&axes, options.keepdims);
    let shape = shape.ok_or_else(repeated)?;
    let none = || {
        PyValueError::new_err(format!(
            "an array of shape {} has no {}imum along these axes, because there are no elements",
            numpy::shape_text(a.shape().dims()),
            with.name()
        ))
    };
    if shape.ndim() == 0 {
        return with.all(a).map(Operand::Scalar).ok_or_else(none);
    }
    // sums of nothing can be many more than the elements
    numpy::check_memory::<[f64; 2]>(shape)?;
    let result = with.along(a, &axes).ok_or_else(none)?;
    let result = result.reshape(shape.dims());
    let result = result.expect("keeping axes doesn't change the size");
    Ok(Operand::Array(Arc::new(result)))
}

/// The axes that the argument `axis` means, in an array with `ndim` of them.
fn axes(axis: &Bound<'_, PyAny>, ndim: usize) -> PyResult<Vec<usize>> {
    if let Ok(axes) = axis.cast::<PyTuple>() {
        return axes.iter().map(|axis| one_axis(&axis, ndim)).collect();
    }
    // as in numpy, an array without axes has an axis 0 if it is not in a tuple
    let one = one_axis(axis, ndim.max(1))?;
    Ok(if ndim == 0 { vec![] } else { vec![one] })
}

fn one_axis(axis: &Bound<'_, PyAny>, ndim: usize) -> PyResult<usize> {
    let is_bool = axis.is_instance_of::<PyBool>() || numpy::is_numpy_bool(axis)?;
    if is_bool || !axis.hasattr("__index__")? {
        return Err(PyTypeError::new_err(format!(
            "axis must be None, an integer or a tuple of integers, not '{}'",
            axis.get_type().name()?
        )));
    }
    let index = match axis.extract::<isize>() {
        Ok(index) => index,
        Err(error) if error.is_instance_of::<PyOverflowError>(axis.py()) => {
            return Err(numpy::axis_error(axis, ndim)?);
        }
        Err(error) => return Err(error),
    };
    let index = if index < 0 {
        index.checked_add_unsigned(ndim)
    } else {
        Some(index)
    };
    match index.and_then(|index| usize::try_from(index).ok()) {
        Some(index) if index < ndim => Ok(index),
        _ => Err(numpy::axis_error(axis, ndim)?),
    }
}
