//! The elementary functions of the module, such as `jef_flint.sin`.
//!
//! They convert their arguments and then do what the methods of `flint` and
//! `flint_array` do. Both take their docstrings from `docstring!`.

use jef_flint::FlintND;
use pyo3::prelude::*;

use crate::operand::{Binary, Operand, elementwise};

/// The docstring of a function, which is also that of the method.
macro_rules! docstring {
    (sqrt) => {
        "The square root. Its domain is [0, inf)."
    };
    (cbrt) => {
        "The cube root."
    };
    (exp) => {
        "e to the power x."
    };
    (exp2) => {
        "2 to the power x."
    };
    (expm1) => {
        "`exp(x) - 1`, accurate also near 0."
    };
    (log) => {
        "The natural logarithm, or the logarithm to a base.\n\n\
         Its domain is [0, inf), with -inf at 0. The base has to be above 0; if its \
         interval contains 1, the result is [-inf, inf]."
    };
    (log2) => {
        "The logarithm to base 2. Its domain is [0, inf), with -inf at 0."
    };
    (log10) => {
        "The logarithm to base 10. Its domain is [0, inf), with -inf at 0."
    };
    (log1p) => {
        "`log(1 + x)`, accurate also near 0. Its domain is [-1, inf), with -inf at -1."
    };
    (sin) => {
        "The sine of x radians."
    };
    (cos) => {
        "The cosine of x radians."
    };
    (tan) => {
        "The tangent of x radians: [-inf, inf] if the interval contains a pole."
    };
    (asin) => {
        "The arcsine, from -pi/2 to pi/2. Its domain is [-1, 1]."
    };
    (acos) => {
        "The arccosine, from 0 to pi. Its domain is [-1, 1]."
    };
    (atan) => {
        "The arctangent, from -pi/2 to pi/2."
    };
    (sinh) => {
        "The hyperbolic sine."
    };
    (cosh) => {
        "The hyperbolic cosine."
    };
    (tanh) => {
        "The hyperbolic tangent."
    };
    (asinh) => {
        "The inverse hyperbolic sine."
    };
    (acosh) => {
        "The inverse hyperbolic cosine. Its domain is [1, inf)."
    };
    (atanh) => {
        "The inverse hyperbolic tangent. Its domain is [-1, 1], with -inf and inf at \
         the ends."
    };
    (atan2) => {
        "The angle of the point (x, y) in radians, from -pi to pi. Note the order: y is \
         first.\n\n\
         If y has negative values and reaches 0 where x is negative, the angles jump from \
         -pi to pi. The result is then one interval that runs past pi."
    };
    (hypot) => {
        "The length of the vector (x, y), `sqrt(x**2 + y**2)`."
    };
}
pub(crate) use docstring;

/// Functions of one argument: the name in Python and the name in the core.
macro_rules! unary_functions {
    ($($name:ident = $core:ident;)*) => {
        $(
            #[doc = docstring!($name)]
            #[pyfunction]
            #[pyo3(signature = (x, /))]
            fn $name<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
                match Operand::from_argument(x, concat!(stringify!($name), "()"))? {
                    Operand::Scalar(x) => Operand::Scalar(x.$core()),
                    Operand::Array(x) => Operand::from_core(x.$core()),
                }
                .into_python(x.py())
            }
        )*

        fn add_unary(m: &Bound<'_, PyModule>) -> PyResult<()> {
            $(m.add_function(wrap_pyfunction!($name, m)?)?;)*
            Ok(())
        }
    };
}

unary_functions! {
    sqrt = sqrt;
    cbrt = cbrt;
    exp = exp;
    exp2 = exp2;
    expm1 = exp_m1;
    log2 = log2;
    log10 = log10;
    log1p = ln_1p;
    sin = sin;
    cos = cos;
    tan = tan;
    asin = asin;
    acos = acos;
    atan = atan;
    sinh = sinh;
    cosh = cosh;
    tanh = tanh;
    asinh = asinh;
    acosh = acosh;
    atanh = atanh;
}

#[doc = docstring!(log)]
#[pyfunction]
#[pyo3(signature = (x, /, base=None))]
fn log<'py>(
    x: &Bound<'py, PyAny>,
    base: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    logarithm(Operand::from_argument(x, "log()")?, base, x.py())
}

/// `log(x, base)`, or `log(x)` if there is no base, for the function and the
/// methods.
pub fn logarithm<'py>(
    x: Operand,
    base: Option<&Bound<'py, PyAny>>,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    match (x, base) {
        (x, Some(base)) => with_argument(Binary::Log, x, base),
        (Operand::Scalar(x), None) => Operand::Scalar(x.ln()).into_python(py),
        (Operand::Array(x), None) => Operand::from_core(x.ln()).into_python(py),
    }
}

/// `function(x, y)`, where `y` still has to be converted.
pub fn with_argument<'py>(
    function: Binary,
    x: Operand,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let other = Operand::from_argument(y, function.name())?;
    elementwise(function, x, other)?.into_python(y.py())
}

#[doc = docstring!(atan2)]
#[pyfunction]
#[pyo3(signature = (y, x, /))]
fn atan2<'py>(y: &Bound<'py, PyAny>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_argument(Binary::Atan2, Operand::from_argument(y, "atan2()")?, x)
}

#[doc = docstring!(hypot)]
#[pyfunction]
#[pyo3(signature = (x, y, /))]
fn hypot<'py>(x: &Bound<'py, PyAny>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_argument(Binary::Hypot, Operand::from_argument(x, "hypot()")?, y)
}

/// Add all the functions to the module.
pub fn add_to(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_unary(m)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(atan2, m)?)?;
    m.add_function(wrap_pyfunction!(hypot, m)?)
}
