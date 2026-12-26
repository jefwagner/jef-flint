# jef-flint

Rounded floating-point intervals, or *flints*, in Rust with SIMD, on the way
to a Python package.

**Not released yet.** The Rust crate works, and the Python package,
`jef_flint`, has a scalar type; arrays come next. Nothing is on PyPI or
crates.io.

```python
>>> from jef_flint import flint
>>> 0.2*3 == 0.6
False
>>> flint(0.2)*3 == flint(0.6)
True
```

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
