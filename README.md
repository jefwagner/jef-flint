# jef-flint

Rounded floating-point intervals, or *flints*, for Python and numpy, written in Rust with SIMD.
A flint holds a lower and an upper bound, with the exact result between them, and two flints are
equal if they could be the same number:

```python
>>> from jef_flint import flint
>>> 0.2*3 == 0.6
False
>>> flint(0.2)*3 == flint(0.6)
True
```

```sh
pip install jef-flint
```

It needs Python 3.11 or later. If there is no wheel for your platform, pip builds the package from
source. For that you need [rustup](https://rustup.rs), which then installs the nightly Rust that
the package asks for. The interface may still change before version 1.0.

Arrays are made from numpy arrays, and give their bounds back as numpy arrays:

```python
>>> import numpy as np
>>> from jef_flint import flint_array
>>> x = np.array([[0.1, 0.2], [0.3, 0.4]])
>>> a = flint_array.from_numpy(x) * 3
>>> a
[[0.3, 0.6], [0.9, 1.2]]
>>> a == np.array([[0.3, 0.6], [0.9, 1.2]])
array([[ True,  True],
       [ True,  True]])
>>> a[:, 0] = 1
>>> a.lb
array([[1. , 0.6],
       [1. , 1.2]])
```

They differ from numpy arrays in a few ways:

- **Slices are copies.** `a[:, 0] = 1` changes `a`, but after `b = a[:, 0]`,
  `b[0] = 5` changes only `b`.
- **`.lb` and `.ub` are read-only snapshots.** They don't copy, and they keep
  their values if `a` changes later.
- **`a += b` makes a new array.** If `b` is bigger, `a` gets the bigger shape,
  where numpy raises an error.

Otherwise shapes are combined as in numpy: a `(100, 3)` array plus a `(3,)` array
adds it to each row.

Masks, integer arrays, lists and `None` work as an index, by numpy's rules:

```python
>>> b = flint_array.from_list([[1, -2, 3], [-4, 5, 0]])
>>> b[:, [2, 0]]
[[3.0, 1.0], [0, -4.0]]
>>> b[b < 0] = 0
>>> b[b > 0]
[1.0, 3.0, 5.0]
>>> b[:, None].shape
(2, 1, 3)
```

**A mask from a comparison is about what is certain.** `b[b > 0]` takes the elements that are
certainly above 0, and `b[b == 0]` those that *could be* 0, which can be many: after some
arithmetic, a small number may not be distinguishable from 0. Every element is in exactly
one of `b < 0`, `b == 0` and `b > 0`, except NaN, which is in none. So `b[b <= 0]` is all that
`b[b > 0]` leaves out, apart from NaN.

If a place occurs twice, as in `b[[0, 0]] += 1`, it changes only once, as in numpy. A single
`True` or `False` is not an index, although numpy accepts it: with a flint `x`, `b[x > 0]` is most
likely a mistake.

`flint_array.from_list([[1, 0.5], [2, 0.1]])` makes an array from a list, and
`flint_array.from_bounds(lb, ub)` from bounds you already have. numpy 1.23.2 or
later is needed, including numpy 2.

The elementary functions have the names of Python's `math`. They are methods, and
functions that also take plain numbers, numpy arrays and lists:

```python
>>> import math, jef_flint
>>> jef_flint.sin(math.pi) == 0
True
>>> flint(math.pi).sin() == 0
True
>>> jef_flint.sin([0, math.pi]) == 0
array([ True,  True])
>>> jef_flint.sqrt(np.array([1.0, 4.0]))
[1.0, 2.0]
>>> flint(3) ** 2 == 9
True
```

- **Ints are exact, floats are widened** by one ULP on each side, because they may
  have been rounded. That can matter: `jef_flint.acosh(1)` is 0 within rounding,
  but `jef_flint.acosh(1.0)` is about `[0, 2.1e-8]`.
- **In a list each element keeps its own type,** so the 1 in `[1, 0.1]` is exact.
  `np.array([1, 0.1])` makes it a float first.
- **Outside its domain a function gives NaN** and doesn't raise an error. If only
  part of the interval is outside, the result is that of the part inside.
- **Powers and absolute values** are `a ** b`, `pow(a, b)` and `abs(a)`.
- **For negative numbers only the integers in an exponent count.** So
  `flint(-2) ** 2.0` is 4, and `flint(-2) ** 0.5` is NaN. An exponent that holds
  both 2 and 3 gives `[-8, 4]`.
- **numpy's own functions** don't take flints: `np.sin(a)` raises `TypeError`. The
  exceptions are the five below.

Arrays have `sum`, `prod`, `mean`, `min` and `max`, with numpy's `axis` and `keepdims`, and
`np.sum(a)` and the like work too. Every `+` widens an interval a little, but `sum`
stays narrow, however many numbers it adds:

```python
>>> ones = flint_array.from_list([1] * 1_000_000)
>>> one_by_one, at_once = sum(ones), ones.sum()
>>> one_by_one.ub - one_by_one.lb
0.00015145039651542902
>>> at_once.ub - at_once.lb
2.3283064365386963e-10
```

The exact sum is still guaranteed to be inside. [How that works](https://github.com/jefwagner/jef-flint/blob/main/notes/summation.md) is worth
a read. `min` is the interval of the true minimum, which needn't be one of the elements: for
`[0, 4]` and `[1, 2]` it is `[0, 2]`.

`a @ b` is the matrix product, with numpy's rules for shapes, and `a.dot(b)` is the same for one and
two dimensions. They stay narrow in the same way:

```python
>>> m = flint_array.from_list([[1, 2], [3, 4]])
>>> m @ m
[[7.0, 10.0], [15.0, 22.0]]
>>> m[0] @ m[1] == 11
True
```

Large matrices are much slower than in numpy: two of 1000×1000 take about 5 seconds.

Flints and arrays can be pickled, so they also work with `multiprocessing`. Every bound comes
back exactly. `a.copy()` gives an independent array, and takes no time until one of the two is
changed:

```python
>>> import pickle
>>> b = pickle.loads(pickle.dumps(a))
>>> c = a.copy()
>>> c[0] = 5
>>> print((a == b).all())
True
```

Pickles made by any version from 0.1.0 on will load in all later ones. As with every pickle, only
load data that you trust.

`flint.from_bounds(1, 2)` makes a flint with exactly these bounds.

## What is a flint?

In floating point, `0.2*3 == 0.6` is false. A flint stores a lower and an
upper bound around a number, and each inexact operation rounds the bounds
outward, so that the exact answer stays between them. Two flints are equal
when their intervals overlap, meaning they could be the same number, and one
is less than another only when the intervals don't overlap. With flints,
`flint(0.2)*3 == flint(0.6)` is true.

As for floats, `if a:` means `if a != 0:`. For a flint, that is false if it *could* be 0,
so `if b: a / b` never divides by something that could be 0.

In that sense the laws of arithmetic hold: `(a/b)*b == a` is true, even if `b` is 0. But
`==` is not transitive, and `a - a` is not exactly 0.
[Which laws hold](https://github.com/jefwagner/jef-flint/blob/main/notes/arithmetic.md) has the details.

The elementary functions, such as `sin` and `exp`, are
[tested](https://github.com/jefwagner/jef-flint/blob/main/notes/elementary-functions.md) to contain the exact answer.

## How it differs from numpy-flint

[numpy-flint](https://github.com/jefwagner/flint) is a C extension that adds
a flint dtype to numpy, so flints live in ordinary numpy arrays, and many of numpy's own
functions work on them. Use it if you need that. It gets fixes, but no new features.

jef-flint is a separate package, not its next version. It keeps the lower and
upper bounds in two separate arrays, so that the arithmetic can use SIMD
instructions. That means its own array type instead of a numpy dtype. New features go here.

## Rust

The intervals are also a Rust crate with the same name,
[`jef-flint`](https://crates.io/crates/jef-flint). It has more than the Python package, such as
`f32` flints and 4×4 matrices.

## Building

jef-flint needs **nightly Rust**, because it uses `std::simd`
(`portable_simd`). `rust-toolchain.toml` pins the version, and rustup
installs it when needed.

```sh
cargo test                 # the Rust crate
uv run pytest              # the Python package; needs uv
```

## License

MIT; see [LICENSE](https://github.com/jefwagner/jef-flint/blob/main/LICENSE). The wheels also contain code from other projects, whose licences are
in [THIRD-PARTY-LICENSES.md](https://github.com/jefwagner/jef-flint/blob/main/THIRD-PARTY-LICENSES.md).
