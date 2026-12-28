//! The compiled half of the `jef_flint` Python package.
//!
//! This crate only translates between Python and the core crate. The interval
//! logic lives in `jef-flint`.

use pyo3::prelude::*;

mod array;
mod export;
mod functions;
mod list;
mod numpy;
mod operand;
mod pickle;
mod reduce;
mod scalar;
mod select;

/// The compiled half of the `jef_flint` Python package.
#[pymodule]
mod _jef_flint {
    use super::*;

    #[pymodule_export]
    use crate::array::PyFlintArray;
    #[pymodule_export]
    use crate::scalar::PyFlint;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        crate::functions::add_to(m)?;
        crate::pickle::add_to(m)?;
        m.add("__version__", env!("CARGO_PKG_VERSION"))
    }
}
