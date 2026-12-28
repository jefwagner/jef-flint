# Coming from numpy

A `flint_array` feels like a numpy array: arithmetic, comparisons, broadcasting, indexing, `axis` and `@` follow
numpy's rules. It is its own type, though, and not a numpy dtype.

## What differs

- **Slices are copies.** After `b = a[:, 0]`, writing to `b` doesn't change `a`. Write `a[:, 0] = 1` to change `a`.
- **`a += b` makes a new array.** Other names for the old one don't see the change, and `a` can get a bigger shape.
- **`==` means "could be equal",** and `<` means "certainly less"; see [Comparing](guides/comparing.md).
- **There is one type of element,** `float64` bounds. So there is no `dtype`.
- **Errors don't warn.** Dividing by 0 gives `[-inf, inf]`, and `sqrt(-1)` gives NaN, both silently.
- **A list with something other than numbers is an error,** also for `==`. For `a == ['x', 'y']` numpy gives `False` twice.
- **A single bool is not an index.**

## What to write instead

numpy's own functions don't take flint arrays, except `np.sum`, `np.prod`, `np.mean`, `np.min` and `np.max`:

| numpy | jef-flint |
|---|---|
| `np.array([1, 2])` | `flint_array.from_list([1, 2])` |
| `np.asarray(x)` | `flint_array.from_numpy(x)` |
| `np.zeros((2, 3))` | `flint_array.from_numpy(np.zeros((2, 3), dtype=int))`, exactly 0 |
| `np.sin(x)`, `np.sqrt(x)` | `a.sin()`, `a.sqrt()`, or `jef_flint.sin(a)` |
| `np.arcsin(x)`, `np.arctan2(y, x)` | `a.asin()`, `y.atan2(x)` |
| `np.power(x, 2)`, `np.abs(x)` | `a ** 2`, `abs(a)` |
| `np.dot(x, y)`, `np.matmul(x, y)` | `a.dot(b)`, `a @ b` |
| `np.isclose(x, y)` | `a == b` |
| `np.isnan(x)` | `np.isnan(a.lb)` |
| `x.astype(float)` | `(a.lb + a.ub) / 2` |
| `x.ravel()`, `x.transpose()` | `a.reshape(-1)`, `a.T` |

Without a replacement for now: `cumsum`, `std`, `var`, sorting, `np.linalg`, and joining arrays.

Two of them can be built from the bounds:

```{example}
:output:
import numpy as np

from jef_flint import flint_array

a = flint_array.from_list([1, 2])
b = flint_array.from_list([0.1])

joined = flint_array.from_bounds(np.concatenate([a.lb, b.lb]), np.concatenate([a.ub, b.ub]))
print(joined)

chosen = flint_array.from_list([0, 0])
mask = a > 1
chosen[mask] = a[mask]      # np.where(a > 1, a, 0)
print(chosen)
```

## Together with numpy arrays

A numpy array in a calculation with flints is converted as by `from_numpy`: ints are exact, floats are widened.

```{example}
:output:
x = np.array([1.0, 2.0])
print(type(x * a).__name__)
print(x * a == np.array([1, 4]))
```

If numpy tries to do something itself, you get an error and never a wrong result:

```{example}
:raises: TypeError
np.sin(a)
```
