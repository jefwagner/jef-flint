"""Rounded floating-point intervals.

The elementary functions here take flints, flint arrays, numbers, numpy arrays
and lists, and always give a flint or a flint_array.
"""

from ._jef_flint import (
    __version__,
    _array_from_pickle,  # noqa: F401 (pickles refer to it by this name)
    _flint_from_pickle,  # noqa: F401
    acos,
    acosh,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cbrt,
    cos,
    cosh,
    exp,
    exp2,
    expm1,
    flint,
    flint_array,
    hypot,
    log,
    log1p,
    log2,
    log10,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
)

__all__ = [
    "__version__",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "cos",
    "cosh",
    "exp",
    "exp2",
    "expm1",
    "flint",
    "flint_array",
    "hypot",
    "log",
    "log10",
    "log1p",
    "log2",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
]
