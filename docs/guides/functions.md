# Functions and powers

The elementary functions have the names of Python's `math`. Each is a function of the module and a method:

```{example}
:output:
import math

import numpy as np

import jef_flint
from jef_flint import flint, flint_array

x = flint(2)
print(jef_flint.sqrt(x), x.sqrt())
print(jef_flint.cos(0))
print(jef_flint.exp(np.array([0.0, 1.0])))
print(jef_flint.log([1, 8], base=2))
```

The functions of the module also take numbers, numpy arrays and lists. The result is always a flint or a flint array.
[All functions](../reference/functions.md) are in the reference.

`math.sin(x)` and `np.sin(a)` raise `TypeError`, because their results would be single floats.

## An interval goes in, an interval comes out

The result contains the function's value for every number in the interval:

```{example}
:output:
angle = flint.from_bounds(1, 2)
y = angle.sin()
print(y.lb, y.ub)
```

`sin` is largest at π/2, about 1.57, which is inside. So the upper bound is 1, although neither end gives 1.

## Outside the domain

Nothing raises an error.

- **Entirely outside,** the result is NaN.
- **Partly outside,** it is the result for the part inside.

```{example}
:output:
print(flint(-1).sqrt())

y = flint.from_bounds(-1, 4).sqrt()
print(y.lb, y.ub)
```

The second rule helps when rounding moves a number slightly out of the domain. Here `x` should be 0:

```{example}
:output:
x = 0.3 - 0.1 * 3
print(x)
print(flint(x).sqrt())
x = flint(0.3) - flint(0.1) * 3
print(x.sqrt() == 0)
```

With floats the result is lost. With flints it is right.

It can also hide a mistake: a number that is certainly out of the domain gives NaN, but one that is partly out gives no
warning. Check with a comparison if that matters.

## Poles and infinity

- **At a pole** the result is everything, `[-inf, inf]`. So is dividing by an interval that has 0 inside.
- **If 0 is only at the end,** the result has one side.
- **An infinite bound** means "too large for a float".

```{example}
:output:
for y in (flint(1) / 0, 1 / flint.from_bounds(0, 4), flint(math.pi / 2).tan(), flint(1000).exp()):
    print(y.lb, y.ub)
```

Dividing by 0 doesn't raise `ZeroDivisionError`. `[-inf, inf]` says "no information", and equals every number.

## Powers

`a ** b` and `pow(a, b)` are the same:

```{example}
:output:
print(flint(3) ** 2 == 9)
print(flint(2) ** 0.5 == flint(2).sqrt())
```

A negative number has a real power only for an integer exponent. So only the integers in the exponent count:

```{example}
:output:
print(flint(-2) ** 2.0)
print(flint(-2) ** 0.5)

y = flint(-2) ** flint.from_bounds(2, 3)
print(y.lb, y.ub)
```

The last one contains `(-2)**2` and `(-2)**3`.
