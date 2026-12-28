# flint_array

```{eval-rst}
.. autoclass:: jef_flint.flint_array
```

## Making one

`flint_array(...)` itself raises an error that names these three. See [Making flints](../guides/making.md).

```{eval-rst}
.. automethod:: jef_flint.flint_array.from_list

.. automethod:: jef_flint.flint_array.from_numpy

.. automethod:: jef_flint.flint_array.from_bounds
```

## Bounds and shape

```{eval-rst}
.. autoattribute:: jef_flint.flint_array.lb

.. autoattribute:: jef_flint.flint_array.ub

.. autoattribute:: jef_flint.flint_array.shape

.. autoattribute:: jef_flint.flint_array.ndim

.. autoattribute:: jef_flint.flint_array.size

.. autoattribute:: jef_flint.flint_array.T
```

```{eval-rst}
.. automethod:: jef_flint.flint_array.reshape

.. automethod:: jef_flint.flint_array.copy
```

## Operators

| Operator | Result |
|---|---|
| `+ - * / **`, `pow(a, b)` | a flint array |
| `-a`, `+a`, `abs(a)` | a flint array; `+a` is a copy |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | a numpy array of bools; see [Comparing](../guides/comparing.md) |
| `a @ b` | the matrix product; see `dot` below |
| `a[key]`, `a[key] = b` | a copy of the elements, or changes them; see [Arrays](../guides/arrays.md#indexing) |
| `len(a)`, `for x in a` | along the first axis |

The other operand can be a flint, a number, a flint array, a numpy array, or a list or tuple.

## Reductions

```{eval-rst}
.. automethod:: jef_flint.flint_array.sum

.. automethod:: jef_flint.flint_array.prod

.. automethod:: jef_flint.flint_array.mean

.. automethod:: jef_flint.flint_array.min

.. automethod:: jef_flint.flint_array.max

.. automethod:: jef_flint.flint_array.dot
```

## Functions as methods

These are the same as the [functions](functions.md) of the module, for each element.

### Roots and lengths

```{eval-rst}
.. automethod:: jef_flint.flint_array.sqrt

.. automethod:: jef_flint.flint_array.cbrt

.. automethod:: jef_flint.flint_array.hypot
```

### Exponentials and logarithms

```{eval-rst}
.. automethod:: jef_flint.flint_array.exp

.. automethod:: jef_flint.flint_array.exp2

.. automethod:: jef_flint.flint_array.expm1

.. automethod:: jef_flint.flint_array.log

.. automethod:: jef_flint.flint_array.log2

.. automethod:: jef_flint.flint_array.log10

.. automethod:: jef_flint.flint_array.log1p
```

### Trigonometry

```{eval-rst}
.. automethod:: jef_flint.flint_array.sin

.. automethod:: jef_flint.flint_array.cos

.. automethod:: jef_flint.flint_array.tan

.. automethod:: jef_flint.flint_array.asin

.. automethod:: jef_flint.flint_array.acos

.. automethod:: jef_flint.flint_array.atan

.. automethod:: jef_flint.flint_array.atan2
```

### Hyperbolic functions

```{eval-rst}
.. automethod:: jef_flint.flint_array.sinh

.. automethod:: jef_flint.flint_array.cosh

.. automethod:: jef_flint.flint_array.tanh

.. automethod:: jef_flint.flint_array.asinh

.. automethod:: jef_flint.flint_array.acosh

.. automethod:: jef_flint.flint_array.atanh
```
