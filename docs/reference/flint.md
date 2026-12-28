# flint

```{eval-rst}
.. autoclass:: jef_flint.flint
```

`value` is a flint, a float, an int or a numpy number of an integer type, `float32` or `float64`. Ints are exact, and
floats are widened; see [Making flints](../guides/making.md).

```{eval-rst}
.. automethod:: jef_flint.flint.from_bounds
```

## Bounds

```{eval-rst}
.. autoattribute:: jef_flint.flint.lb

.. autoattribute:: jef_flint.flint.ub
```

## Operators

| Operator | Result |
|---|---|
| `+ - * / **`, `pow(a, b)` | a flint |
| `-a`, `+a`, `abs(a)` | a flint |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | `True` or `False`; see [Comparing](../guides/comparing.md) |
| `bool(a)`, `if a:` | the same as `a != 0` |

The other operand can be anything that `flint` accepts. With an array, a list or a tuple the result is an array.

## Functions as methods

These are the same as the [functions](functions.md) of the module.

### Roots and lengths

```{eval-rst}
.. automethod:: jef_flint.flint.sqrt

.. automethod:: jef_flint.flint.cbrt

.. automethod:: jef_flint.flint.hypot
```

### Exponentials and logarithms

```{eval-rst}
.. automethod:: jef_flint.flint.exp

.. automethod:: jef_flint.flint.exp2

.. automethod:: jef_flint.flint.expm1

.. automethod:: jef_flint.flint.log

.. automethod:: jef_flint.flint.log2

.. automethod:: jef_flint.flint.log10

.. automethod:: jef_flint.flint.log1p
```

### Trigonometry

```{eval-rst}
.. automethod:: jef_flint.flint.sin

.. automethod:: jef_flint.flint.cos

.. automethod:: jef_flint.flint.tan

.. automethod:: jef_flint.flint.asin

.. automethod:: jef_flint.flint.acos

.. automethod:: jef_flint.flint.atan

.. automethod:: jef_flint.flint.atan2
```

### Hyperbolic functions

```{eval-rst}
.. automethod:: jef_flint.flint.sinh

.. automethod:: jef_flint.flint.cosh

.. automethod:: jef_flint.flint.tanh

.. automethod:: jef_flint.flint.asinh

.. automethod:: jef_flint.flint.acosh

.. automethod:: jef_flint.flint.atanh
```
