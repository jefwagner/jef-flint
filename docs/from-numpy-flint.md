# Coming from numpy-flint

[numpy-flint](https://jefwagner.github.io/flint/) is the older package, imported as `flint`. It adds a flint dtype to numpy. jef-flint
is a separate package, and not its next version. This page compares it with numpy-flint 0.5.0. You can
have both installed.

## Which one?

- **numpy-flint,** if flints have to live in ordinary numpy arrays, so that many of numpy's own functions take them. It has a C
  interface. It gets fixes, but no new features.
- **jef-flint** for everything else. It keeps the lower and the upper bounds in two separate arrays, so that the
  processor can work on many at a time. New features go here.

## What to write instead

| numpy-flint | jef-flint |
|---|---|
| `from flint import flint` | `from jef_flint import flint, flint_array` |
| `x.a`, `x.b` | `x.lb`, `x.ub` |
| `x.v` | nothing; `(x.lb + x.ub) / 2` is the middle |
| `x.eps` | `x.ub - x.lb` |
| `x.interval` | `(x.lb, x.ub)` |
| `x.interval = (1, 2)` | `x = flint.from_bounds(1, 2)` |
| `float(x)` | `(x.lb + x.ub) / 2` |
| `np.array([1, 2], dtype=flint)` | `flint_array.from_list([1, 2])` |
| `x.astype(flint)` | `flint_array.from_numpy(x)` |
| `np.sin(a)`, `x.arcsin()` | `a.sin()`, `x.asin()` |
| `np.dot(a, b)` | `a @ b` or `a.dot(b)` |

## What behaves differently

- **No middle value.** numpy-flint also tracks the ordinary float result, as `v`. jef-flint has only the bounds.
- **What is printed.** numpy-flint prints the middle value, jef-flint the shortest number inside the bounds.
- **No hash.** In jef-flint `hash(x)` raises `TypeError`, because `==` doesn't carry over from one flint to the next. A flint can't be the key of a
  dict.
- **Integer arrays stay exact.** `flint_array.from_numpy(np.array([1, 2]))` is exact, where `np.array([1, 2]).astype(flint)` is widened.
- **`flint(-2) ** 2.0`** is 4 in jef-flint, and NaN in numpy-flint.
- **`flint(0) / 0`** is `[-inf, inf]`, "no information". In numpy-flint it is that interval with NaN as its middle value.
- **`sum` stays narrow.** numpy-flint adds with numpy's method, which gets wider with more elements.
- **numpy's functions don't take a `flint_array`,** except `np.sum`, `np.prod`, `np.mean`, `np.min` and `np.max`.
  numpy-flint takes many of them, such as `np.sin`, `np.sort` and `np.concatenate`.
- **Slices are copies,** and not views.
- **`@`, `min` and `max`** work on arrays. numpy-flint has no `@`, and no `min` or `max` for arrays.
- **`cumsum` and sorting** are only in numpy-flint.

The rest is in [Coming from numpy](from-numpy.md).
