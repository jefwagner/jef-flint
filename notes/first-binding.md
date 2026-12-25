# The first binding: what the array design should know

Findings from binding the core's `Flint<f64>` as `jef_flint.flint`
(2026-12-25). `tests/test_scalar.py` pins most of the scalar behavior here; the
numpy-flint column, NaN dropping and `flint` being final are not tested.

## Core behavior that may surprise you

- **Ints are exact, floats are not.** `flint(1)` is `[1, 1]`, but
  `flint(1.0)` is one ULP wider on each side, because a float may already be
  rounded. An array made from an int array and one made from the same values
  as floats will have different bounds. Ints beyond ±2**53 are widened too.
- **Float zero is ±5e-324, not zero.** `flint(1)/0.0` is therefore
  `[-inf, inf]`, while `flint(1)/0` is `[inf, inf]`. Nothing raises
  `ZeroDivisionError`.
- **Division by an interval that contains zero is wrong** (`backlog.md`).
  `1.0/(flint(1.0) - 1.0)` even prints as `0`.
- **Overflow gives `[inf, inf]`,** which leaves out the finite exact result
  (`backlog.md`).
- **`repr` loses the sign of infinity:** any interval with an infinite bound
  prints as `+/-inf`.
- **Negative numbers print long:** `flint(-1.5)` prints as
  `-1.4999999999999998` (`backlog.md`). The value printed is inside the
  interval.
- **NaN is dropped by `min` and `max`** in `Mul` and `Div`, so a result is
  NaN only if all four boundary products or quotients are.

## Differences from numpy-flint

Checked against numpy-flint 0.4.0 from PyPI, on Python 3.12.

| | jef_flint | numpy-flint 0.4.0 |
|---|---|---|
| Bounds | `lb`, `ub` | `a`, `b`, and a tracked middle value `v` |
| `repr` | shortest number inside the bounds | the middle value |
| `flint(-1.5)` prints | `-1.4999999999999998` | `-1.5` |
| `flint(inf)` | `[inf, inf]` | `[1.797...e308, inf]` |
| `flint(1e308)*10.0` | `[inf, inf]` | `[1.797...e308, inf]`, which is contained |
| `flint(1)/0` | `[inf, inf]` | `[-inf, inf]` |
| `flint(0)/0` | NaN bounds | bounds ±5e-324, middle value NaN |
| `1.0/(flint(1.0)-1.0)` | about ±3e15, wrong | the same bounds, also wrong |
| `flint(10**400)` | `OverflowError` | `SystemError` |
| `flint(1) == "1"` | `False` | `True` |
| `hash()` | `TypeError` | works |
| `bool(flint(0))` | `True` (Python's default) | `False` |
| `float()` | `TypeError` | the middle value |

The division bug, the `SystemError` and `flint(1) == "1"` are numpy-flint
bugs, to fix in that repo if at all.

## In the binding

- **Accepted values** are `flint`, `float` and `int`, with subclasses, so
  `np.float64` works and `np.float32`, `np.int64` and `Fraction` raise
  `TypeError`. Array conversion will have to decide these by dtype.
- **Ints too big for a float raise `OverflowError` everywhere,** even in
  `==`, where Python's own float returns `False`.
- **Core fields are private.** The binding needed `lb()` and `ub()` added to
  `Flint<T>`. `FlintSoA::parts()` already gives arrays the same access.
- **`flint` is final:** it can't be subclassed.
- **Stale modules:** see the Python commands in `AGENTS.md` for the case
  where the version goes back to one built before.
