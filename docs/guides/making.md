# Making flints

## Ints are exact, floats are widened

```{example}
:output:
from jef_flint import flint

one, tenth = flint(1), flint(0.1)
print(one.lb, one.ub)
print(tenth.lb, tenth.ub)
```

The int 1 is exactly 1. The float 0.1 is not exactly 0.1, because no float is. So a float gets an interval that
reaches one step to each side, to the next floats. In between is the number you meant.

That also holds for a float like `1.0`, which could be the rounded result of a calculation. **If a number is exact,
write it as an int:**

```{example}
:output:
print(flint(1.0).lb, flint(1.0).ub)
print(flint(1) / 4)
```

It can matter. The domain of `acosh` starts at 1, where it rises steeply:

```{example}
:output:
import jef_flint

exact, widened = jef_flint.acosh(1), jef_flint.acosh(1.0)
print(exact.ub)
print(widened.ub)
```

Ints are exact up to 2**53, about 9e15. Larger ones are widened too. An int that is too large for a float raises
`OverflowError`.

## A flint prints as one number

`print` shows the shortest number inside the interval, and not how wide it is. Look at `lb` and `ub` for that:

```{example}
:output:
x = flint(0.1) * 3
print(x)
print(x.lb, x.ub)
```

`+/-inf` means that at least one bound is infinite.

## Arrays

From a numpy array of `float32`, `float64` or any integer type:

```{example}
:output:
import numpy as np

from jef_flint import flint_array

a = flint_array.from_numpy(np.array([[0.1, 0.2], [0.3, 0.4]]))
print(a)
print(a.shape)
```

`float32` numbers are widened by a step of `float32`, which is larger. After that, all calculations use `float64`.

From a list, where each number keeps its own type:

```{example}
:output:
b = flint_array.from_list([1, 0.1])
print(b.ub - b.lb)
```

The 1 stays exact. `np.array([1, 0.1])` would turn it into a float first, and it would be widened.

## From bounds

If you know the bounds, for example of a measurement, use `from_bounds`. They are taken as they are:

```{example}
:output:
length = flint.from_bounds(9.8, 10.2)
area = length * length
print(area.lb, area.ub)

lows, highs = np.array([1.0, 2.0]), np.array([1.5, 2.5])
print(flint_array.from_bounds(lows, highs).ub)
```

A lower bound above the upper one is an error:

```{example}
:raises: ValueError
flint.from_bounds(3, 2)
```

An interval says that the number is somewhere inside, and not where it is most likely. So it is not the same as a
standard deviation.

## Back to floats

A flint is not one float, so `float(x)` and `np.array(a)` raise `TypeError`. Use the bounds, or the middle:

```{example}
:output:
print((a.lb + a.ub) / 2)
```
