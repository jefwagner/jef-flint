//! The compiled half of the `jef_flint` Python package.
//!
//! This crate only translates between Python and the core crate. The interval
//! logic lives in `jef-flint`.

use pyo3::prelude::*;

/// The compiled half of the `jef_flint` Python package.
#[pymodule]
mod _jef_flint {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))
    }
}
