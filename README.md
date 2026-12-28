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

**[Documentation](https://jefwagner.github.io/jef-flint/)**, with a
[tutorial](https://jefwagner.github.io/jef-flint/tutorial.html),
[guides](https://jefwagner.github.io/jef-flint/guides/index.html) and a
[reference](https://jefwagner.github.io/jef-flint/reference/index.html).

## Install

```sh
pip install jef-flint
```

It needs Python 3.11 or later, and numpy 1.23.2 or later, including numpy 2. If there is no wheel for your
platform, pip builds the package from source. For that you need [rustup](https://rustup.rs), which then
installs the nightly Rust that the package asks for. The interface may still change before version 1.0.

## Arrays

Arrays are made from numpy arrays or lists, and give their bounds back as numpy arrays:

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

Broadcasting, indexing, masks, `sum`, `mean`, `min`, `max` and `@` follow numpy's rules. The elementary functions have
the names of Python's `math`, and are tested to contain the exact answer:

```python
>>> import math, jef_flint
>>> jef_flint.sin([0, math.pi]) == 0
array([ True,  True])
>>> a.sqrt().sum() == jef_flint.sqrt(a).sum()
True
```

Every `+` widens an interval a little, but `sum` and `@` stay narrow, however many numbers they add.

## What to know

- **`==` means "could be equal",** and `<` means "certainly less". So `a[a > 0]` has the elements that are certainly
  above 0. `==` is not transitive.
- **Ints are exact, floats are widened** by one step on each side, because they may have been rounded.
- **It is not a numpy dtype.** `np.sin(a)` raises `TypeError`; use `a.sin()`.
- **Slices are copies.** `a[:, 0] = 1` changes `a`, but after `b = a[:, 0]`, `b[0] = 5` changes only `b`.
- **Nothing warns.** Outside its domain a function gives NaN, and dividing by 0 gives `[-inf, inf]`.

[Coming from numpy](https://jefwagner.github.io/jef-flint/from-numpy.html) has the rest.

## How it differs from numpy-flint

[numpy-flint](https://github.com/jefwagner/flint) is a C extension that adds
a flint dtype to numpy, so flints live in ordinary numpy arrays, and many of numpy's own
functions work on them. Use it if you need that. It gets fixes, but no new features.

jef-flint is a separate package, not its next version. It keeps the lower and
upper bounds in two separate arrays, so that the arithmetic can use SIMD
instructions. That means its own array type instead of a numpy dtype. New features go here.
[Coming from numpy-flint](https://jefwagner.github.io/jef-flint/from-numpy-flint.html) compares the two.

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
