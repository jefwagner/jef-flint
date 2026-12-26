# jef-flint

Rounded floating-point intervals, or *flints*, in Rust with SIMD, on the way
to a Python package.

**Not released yet.** The Rust crate works, and the Python package,
`jef_flint`, has a scalar and an n-dimensional array. Nothing is on PyPI or
crates.io.

```python
>>> from jef_flint import flint
>>> 0.2*3 == 0.6
False
>>> flint(0.2)*3 == flint(0.6)
True
```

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
- **There is no broadcasting yet.** Both sides must have the same shape, or
  one must be a single number.

`flint_array.from_bounds(lb, ub)` makes an array from bounds you already have.
numpy 1.23.2 or later is needed, including numpy 2.

## What is a flint?

In floating point, `0.2*3 == 0.6` is false. A flint stores a lower and an
upper bound around a number, and each inexact operation rounds the bounds
outward, so that the exact answer stays between them. Two flints are equal
when their intervals overlap, meaning they could be the same number, and one
is less than another only when the intervals don't overlap. With flints,
`flint(0.2)*3 == flint(0.6)` is true.

[`crates/jef-flint/README.md`](crates/jef-flint/README.md) explains the
idea at length.

**Known gap:** in the Rust crate's elementary functions (`tan`, `powf`, `log`
and others), the exact answer can fall outside the bounds. The Python package
doesn't have these functions yet. See the [backlog](backlog.md).

## How it differs from numpy-flint

[numpy-flint](https://github.com/jefwagner/flint) is a C extension that adds
a flint dtype to numpy, so flints live in ordinary numpy arrays. It is
released, and it is the one to use today.

jef-flint is a separate package, not its next version. It keeps the lower and
upper bounds in two separate arrays, so that the arithmetic can use SIMD
instructions. That means its own array type instead of a numpy dtype.

## Building

jef-flint needs **nightly Rust**, because it uses `std::simd`
(`portable_simd`). `rust-toolchain.toml` pins the version, and rustup
installs it when needed.

```sh
cargo test                 # the Rust crate
uv run pytest              # the Python package; needs uv
```

## License

MIT; see [LICENSE](LICENSE).
