//! Making arrays from Python lists and tuples.

use jef_flint::{Flint, FlintNDVec, MAX_DIMS};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::array::PyFlintArray;
use crate::numpy;
use crate::operand::to_flint;

/// The items of a list or tuple; `None` for any other type.
///
/// A list is copied, so that it can't change while its items are converted.
fn items<'py>(obj: &Bound<'py, PyAny>) -> Option<Bound<'py, PyTuple>> {
    if let Ok(list) = obj.cast::<PyList>() {
        Some(list.to_tuple())
    } else {
        obj.cast::<PyTuple>().ok().cloned()
    }
}

/// The array that a list or tuple stands for, where nested ones give more
/// dimensions; `None` for any other type.
///
/// Raises `ValueError` if the levels are uneven or more than `MAX_DIMS`, and
/// `TypeError` for an element that can't become a flint.
pub fn array_from_list(obj: &Bound<'_, PyAny>) -> PyResult<Option<FlintNDVec<f64>>> {
    let Some(items) = items(obj) else {
        return Ok(None);
    };
    let mut reader = Reader::default();
    reader.read(&items, 0)?;
    let array = FlintNDVec::from_values(&reader.flints, &reader.shape);
    array.map(Some).ok_or_else(uneven)
}

fn uneven() -> PyErr {
    PyValueError::new_err("the nested lists have different lengths or depths")
}

#[derive(Default)]
struct Reader {
    flints: Vec<Flint<f64>>,
    /// The length of the first list at each level.
    shape: Vec<usize>,
    /// Whether an element has been read, so that there are no more levels.
    is_deepest: bool,
}

impl Reader {
    /// Read the items of a list that is inside `level` others.
    fn read(&mut self, items: &Bound<'_, PyTuple>, level: usize) -> PyResult<()> {
        if level == MAX_DIMS {
            return Err(PyValueError::new_err(format!(
                "arrays have at most {MAX_DIMS} dimensions, and the lists are nested deeper"
            )));
        }
        if level == self.shape.len() && !self.is_deepest {
            self.shape.push(items.len());
        } else if self.shape.get(level) != Some(&items.len()) {
            return Err(uneven());
        }
        for item in items.iter_borrowed() {
            if let Some(items) = self::items(&item) {
                self.read(&items, level + 1)?;
            } else if let Some(f) = to_flint(&item)? {
                if level + 1 != self.shape.len() {
                    return Err(uneven());
                }
                self.is_deepest = true;
                self.flints.push(f);
            } else {
                return Err(unsupported(&item)?);
            }
        }
        Ok(())
    }
}

fn unsupported(item: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    let is_array = item.is_instance_of::<PyFlintArray>() || numpy::is_ndarray(item)?;
    Ok(PyTypeError::new_err(if is_array {
        "a list of arrays can't become a flint_array: use a list of numbers".to_string()
    } else {
        format!(
            "a list needs flints, floats, ints or numpy scalars, not '{}'",
            item.get_type().name()?
        )
    }))
}
