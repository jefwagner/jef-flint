# The first binding: what the array design should know

Findings from binding the core's `Flint<f64>` as `jef_flint.flint`
(2026-12-25), updated on 2026-12-26 when the core bugs it found were fixed.
`tests/test_scalar.py` pins most of the scalar behavior here; the
numpy-flint column, NaN dropping and `flint` being final are not tested.

## Core behavior that may surprise you

- **Ints are exact, floats are not.** `flint(1)` is `[1, 1]`, but
  `flint(1.0)` is one ULP wider on each side, because a float may already be
  rounded. An array made from an int array and one made from the same values
  as floats will have different bounds. Ints beyond ±2**53 are widened too.
- **Float zero is ±5e-324, not zero.** Int zero is exactly zero.
- **Dividing by exactly 0, or by an interval with 0 inside, gives `[-inf, inf]`,**
  except that 0 divided by such an interval is 0. If 0 is only one of its bounds, the
  result has one side (decision 16). Nothing raises `ZeroDivisionError`.
- **Infinity means "too big for a float".** `flint(inf)` is `[max, inf]`, the
  same as an overflow, because the two can't be told apart. It therefore
  equals `flint(max)`; `inf - inf` is `[-inf, inf]`, and `inf * 0` is ±5e-324.
- **`repr` loses the sign of infinity:** any interval with an infinite bound
  prints as `+/-inf`.
- **NaN is dropped by `min` and `max`** in `Mul` and `Div`, so a result is
  NaN only if all four boundary products or quotients are. Without a NaN
  operand that happens for `[-inf, inf] * 0`, which gives `[-inf, inf]`
  (decision 14), so `(flint(1)/0)*0` is `[-inf, inf]`.

## Differences from numpy-flint

Checked against numpy-flint 0.4.0 from PyPI, on Python 3.12.

| | jef_flint | numpy-flint 0.4.0 |
|---|---|---|
| Bounds | `lb`, `ub` | `a`, `b`, and a tracked middle value `v` |
| `repr` | shortest number inside the bounds | the middle value |
| `flint(0)/0` | `[-inf, inf]` | bounds ±5e-324, middle value NaN |
| `1.0/(flint(1.0)-1.0)` | `[-inf, inf]` | about ±3e15, wrong |
| `flint(10**400)` | `OverflowError` | `SystemError` |
| `flint(1) == "1"` | `False` | `True` |
| `hash()` | `TypeError` | works |
| `bool(flint(0))` | `False`, as `flint(0) != 0` (decision 17) | `False` |
| `float()` | `TypeError` | the middle value |

The division bug, the `SystemError` and `flint(1) == "1"` are numpy-flint
bugs, to fix in that repo if at all.

## In the binding

- **Accepted values** are `flint`, `float` and `int`, with subclasses, and
  since 2026-12-26 numpy scalars of float32, float64 and the integer dtypes.
  Other numpy scalars, and types such as `Fraction`, raise `TypeError`.
- **Ints too big for a float raise `OverflowError` everywhere,** even in
  `==`, where Python's own float returns `False`.
- **Core fields are private.** The binding needed `lb()` and `ub()` added to
  `Flint<T>`. `FlintSoA::parts()` already gives arrays the same access.
- **`flint` is final:** it can't be subclassed.
- **Stale modules:** see the Python commands in `AGENTS.md` for the case
  where the version goes back to one built before.
