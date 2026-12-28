# jef-flint

Rounded floating-point intervals, or *flints*, for nightly Rust.

A flint holds a lower and an upper bound, and the exact result of a calculation lies between
them. Every operation that isn't exact moves the bounds outward by one ULP, the distance to the
next floating-point number. So a flint also says how much rounding errors can have added up.

Two flints are equal if their intervals overlap, which means that the exact numbers could be the
same. This makes comparing useful again:

```rust
use jef_flint::flint64;

assert!(0.2 * 3.0 != 0.6);
assert!(flint64!(0.2) * flint64!(3) == flint64!(0.6));
```

In the same way, `a < b` only holds if all of `a` is below all of `b`.

## Nightly Rust

This crate needs nightly Rust, because it uses `std::simd` (`portable_simd`). It is tested with
`nightly-2026-06-26`. Unstable features can change, so a newer nightly may fail to compile it. If
that happens, put this in a `rust-toolchain.toml` in your own project:

```toml
[toolchain]
channel = "nightly-2026-06-26"
```

The interface may still change before version 1.0.

## Types

All of them exist for `f32` and `f64`:

- `Flint` is a single flint. `FlintRef` and `FlintMut` are references to one in an array.
- `FlintNDArray` and `FlintNDVec` are arrays with a shape of up to 8 dimensions, on the stack and on
  the heap. `FlintNDView` and `FlintNDViewMut` are views of them.
- `FlintArray`, `FlintVec`, `FlintView` and `FlintViewMut` are the same without a shape. A
  `FlintArray` of 16 elements is also a 4×4 matrix, with products and determinants.

Arrays keep their lower and their upper bounds in two separate slices, so that the arithmetic can
use SIMD instructions:

```rust
use jef_flint::{FlintND, FlintNDVec};

let a = FlintNDVec::<f64>::from_values(&[0.1, 0.2, 0.3, 0.4], &[2, 2]).unwrap();
let b = a.view() + a.view();
assert_eq!(b.shape().dims(), &[2, 2]);
assert!(b.view().lb()[0] <= 0.2 && 0.2 <= b.view().ub()[0]);
```

## How the bounds are found

IEEE 754 requires that `+ - * /` and the square root give the number nearest to the exact result, so
one ULP outward always contains it. It doesn't require that of functions such as `sin` or `exp`, and
the math libraries of some platforms are off by more than one ULP. So this crate uses the `pxfm`
library for them, and tests that it stays within one ULP. That is a survey of many arguments, and not
a proof. The
[notes](https://github.com/jefwagner/jef-flint/blob/main/notes/elementary-functions.md) describe it.

An interval can grow with every operation, and it contains more than the possible results if the
same number occurs several times in a calculation: `x - x` is not exactly 0.

[Patrikalakis et al.](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node46.html) explain
the mathematics of rounded interval arithmetic.

## Python

There is a Python package with the same name, [`jef-flint`](https://pypi.org/project/jef-flint/),
which works with numpy. Both are developed in
[one repository](https://github.com/jefwagner/jef-flint).

## License

MIT
