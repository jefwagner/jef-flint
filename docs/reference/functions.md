# Functions

Each argument is a flint, a flint array, a number, a numpy array or a list. The result is a flint, or a flint array if
an argument is an array or a list. Angles are in radians. Flints and arrays have the same functions as methods.

The result contains the value for every number in the interval. Outside a function's domain it is NaN;
see [Functions and powers](../guides/functions.md#outside-the-domain).

## Roots and lengths

```{eval-rst}
.. autofunction:: jef_flint.sqrt

.. autofunction:: jef_flint.cbrt

.. autofunction:: jef_flint.hypot
```

## Exponentials and logarithms

```{eval-rst}
.. autofunction:: jef_flint.exp

.. autofunction:: jef_flint.exp2

.. autofunction:: jef_flint.expm1

.. autofunction:: jef_flint.log

.. autofunction:: jef_flint.log2

.. autofunction:: jef_flint.log10

.. autofunction:: jef_flint.log1p
```

## Trigonometry

```{eval-rst}
.. autofunction:: jef_flint.sin

.. autofunction:: jef_flint.cos

.. autofunction:: jef_flint.tan

.. autofunction:: jef_flint.asin

.. autofunction:: jef_flint.acos

.. autofunction:: jef_flint.atan

.. autofunction:: jef_flint.atan2
```

## Hyperbolic functions

```{eval-rst}
.. autofunction:: jef_flint.sinh

.. autofunction:: jef_flint.cosh

.. autofunction:: jef_flint.tanh

.. autofunction:: jef_flint.asinh

.. autofunction:: jef_flint.acosh

.. autofunction:: jef_flint.atanh
```
