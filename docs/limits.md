# Limits

## What is guaranteed

- **`+ - * /`, `sum`, `mean`, `prod`, `dot` and `@`** give an interval that contains the exact result, if the inputs contain the exact
  inputs. That also holds if numbers get too large, and for a division by 0. Each step is widened by enough to cover its rounding.
- **`sin`, `exp`, `**` and the other elementary functions** are tested to contain the exact result, but not proven to. The tests
  tried millions of numbers for each function, among them those known to be the hardest, and found no miss.
  [How they were tested](https://github.com/jefwagner/jef-flint/blob/main/notes/elementary-functions.md) has the numbers.

A flint only knows about rounding. It doesn't know if a formula is wrong, if a series was cut off too early, or if
a measurement was bad. If a number that you start with has a larger error, say so with
[`from_bounds`](guides/making.md#from-bounds).

## Intervals can get wide

The bounds cover the worst case. In a long calculation the real error is usually much smaller. An interval gets wider than
necessary if a variable occurs more than once, as in `x * x - x`, or if each step uses the result of the one before.

If a result is too wide to be useful, `x == y` becomes true too often, but never false by mistake. Look at `x.ub - x.lb`.

## Speed

Times for a million `float64` elements, measured on one computer:

| | jef-flint | numpy |
|---|---|---|
| `a + b` | 11 ms | 1.3 ms |
| `a.sin()` | 53 ms | 10 ms |
| `a.sum()` | 3 ms | 0.3 ms |
| `a.dot(b)` | 6 ms | 0.05 ms |
| product of two 1000×1000 matrices | 5 s | 0.02 s |

- **Use arrays, not loops.** A loop over single flints is slow, as it is for numpy's numbers.
- **Large matrix products are slow,** because they track every rounding, on one processor core.

## Platforms

Every version is tested on Linux (x86-64 and ARM), macOS (Intel and Apple Silicon) and Windows (x86-64), with Python 3.11, 3.12 and
3.14, and with numpy 1 and numpy 2.

## What is missing

- `cumsum`, `std` and `var`.
- Sorting, joining arrays, and linear algebra beyond `@`.
- `//`, `%` and `round`.
- Complex numbers, and bounds in `float32`.
- At most 8 axes.

[Please report](https://github.com/jefwagner/jef-flint/issues) what you need, or a result that doesn't contain the exact answer.
