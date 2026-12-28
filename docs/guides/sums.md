# Sums and products

Arrays have `sum`, `prod`, `mean`, `min` and `max`, with numpy's `axis` and `keepdims`:

```{example}
:output:
from jef_flint import flint_array

a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
print(a.sum())
print(a.mean(axis=0))
print(a.max(axis=1, keepdims=True))
```

`np.sum(a)`, `np.prod(a)`, `np.mean(a)`, `np.min(a)` and `np.max(a)` work too.

## Use `sum`, not a loop

Every `+` widens the interval a little. After many additions that is a lot. `sum` stays narrow:

```{example}
:output:
ones = flint_array.from_list([1] * 100_000)

one_by_one = sum(ones)      # Python's own sum adds one after the other
at_once = ones.sum()

print(one_by_one.ub - one_by_one.lb)
print(at_once.ub - at_once.lb)
```

The exact sum is inside both.

**How it works:** a float addition loses a little, but that loss can be calculated exactly. `sum` adds up the
losses as well, and widens the result only at the end. [The whole story](https://github.com/jefwagner/jef-flint/blob/main/notes/summation.md)
has an example to follow by hand, and shows why the exact sum is always inside.

If the elements themselves are wide, the sum is wide too.

`mean` is the sum divided by the number of elements, so it is narrow as well. `prod` multiplies one after the other, and gets
a little wider with each element.

## Matrix products

`a @ b` is the matrix product, with numpy's rules for shapes. `a.dot(b)` is the same for one and two axes. Both stay
narrow like `sum`:

```{example}
:output:
m = flint_array.from_list([[1, 2], [3, 4]])
print(m @ m)
print(m[0] @ m[1] == 11)
```

They work with a numpy array on one side. For large matrices they are much slower than numpy; see [Limits](../limits.md#speed).

## `min` and `max`

`a.min()` is the interval of the true minimum, which needn't be one of the elements:

```{intervals}
:alt: a from 0 to 4, b from 1 to 2, and the minimum from 0 to 2
a: 0 4
b: 1 2
min: 0 2
```

```{example}
:output:
import numpy as np

pair = flint_array.from_bounds(np.array([0.0, 1.0]), np.array([4.0, 2.0]))
smallest = pair.min()
print(smallest.lb, smallest.ub)
```

The smallest number is at least 0, and at most 2 because `b` is. Python's own `min(pair)` picks one of the elements, which
may not contain the true minimum. So use the method.

## Nothing to add

The sum of no elements is 0, the product is 1, and the mean is `[-inf, inf]`. `min` and `max` raise `ValueError`.
