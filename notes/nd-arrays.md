# N-dimensional arrays

The design agreed with jef on 2026-12-26: first what the core crate has, then
what is agreed for the Python binding, which is not built yet.

## In the core (`crates/jef-flint/src/nd/`)

`FlintNDArray<T, N>`, `FlintNDVec<T>`, `FlintNDView` and `FlintNDViewMut` are
`FlintArray`, `FlintVec`, `FlintView` and `FlintViewMut` with a shape.

- **The name says what the storage is,** as with the flat types: `Array` is
  inline and sized at compile time, `Vec` is on the heap. So a numpy array of
  any size is read into a `FlintNDVec`.
- **Concrete types, not one generic wrapper** `FlintND<S>`. They follow the
  existing family, and the wrapper doesn't compile with `FlintSoA<T>` as it
  is: its `T` is unconstrained (E0207).
- **The shape is a value,** also in `FlintNDArray`. Putting it in the type
  means computing `N` from it, which needs the incomplete
  `generic_const_exprs`.
- **Row-major,** like numpy's default and the 4×4 methods in `linalg.rs`.
- **Only views have strides.** Importing numbers copies anyway, because one
  float becomes two bounds, so numpy's strides never have to reach an owned
  type. Contiguous owned types export simply and go straight to the flat SIMD
  operators.
- **`FlintNDVec` can't grow,** because numpy may be looking at its memory.
- **Same shape or scalar only.** This is a subset of numpy's broadcasting, so
  the full rule can be added later without changing any result.
- **`from_bounds` rejects `[inf, inf]` and `[-inf, -inf]`:** infinity means
  "too big for a float", so such a pair contains no number. The operators
  never produce one.
- **`None` or panic:** constructors, reshape, `get` and slicing return `None`.
  Operators, comparisons and `assign` can't, so they panic if shapes differ.
  A binding must compare the shapes first.

Limits to know about:

- **`FlintNDArray` operators compile only for `N` from 1 to 64,** the vector
  sizes of `std::simd`. `FlintArray` has the same limit. The operators of its
  view work for any size.
- **Arithmetic on strided views copies them first.** Transposed
  multiplication took about 3.5 times as long as contiguous (100,000 elements,
  2026-12-26).
- **`from_flat`, `full`, `fill` and `from_values` on flints don't check the
  bounds.** They take what a `Flint` or flat array holds.

## Agreed for the Python binding, not built

- **One class,** for `f64`, that owns an `Arc<FlintNDVec<f64>>`. Its name is
  open.
- **`from_numpy(x)`** copies and makes intervals. It takes float32, float64
  and integers; other dtypes raise `TypeError`. Float32 widens by one float32
  ULP, because that is how precisely it was rounded: `from_values` does this.
- **`from_bounds(lb, ub)`** takes the bounds as given, so that a round trip
  through numpy doesn't widen them.
- **`.lb` and `.ub`** are read-only numpy arrays that don't copy. They are
  snapshots: a later write to the flint array copies its data first
  (`Arc::make_mut`) if an export is still alive.
- **Slices copy.** `a[i, j] = x` and `a[:, 0] = x` work, for a scalar or the
  same shape. Writing to a saved slice does not change its parent, unlike
  numpy, and the docs must say so.
- **Arithmetic** takes the same shape or a scalar.
- **Plain ndarrays mix with flints** by the `from_numpy` rules, with
  `__array_ufunc__ = None` on both the array class and the scalar. Without it
  numpy loops over the elements and returns an array of Python objects.
- **Comparisons** return numpy bool arrays.
- **`np.asarray(a)` raises `TypeError`** and points to `.lb` and `.ub`. It has
  to be done explicitly, or numpy treats the array as a sequence.
- **numpy becomes a runtime dependency** of the Python package.

Findings for whoever builds it:

- PyO3's buffer API works with `abi3-py311`, so the numpy crate isn't needed.
- **Byte order, not tested:** reading PyO3 0.30.1's `buffer.rs`, a
  little-endian machine accepts big-endian (`>d`) buffers as native. Test it,
  or have numpy convert to native order first.
- numpy isn't in the dev dependencies yet, and the wheel check in `AGENTS.md`
  needs it too.
- A view gives everything an export needs: `lb()`, `ub()`, `strides()` (in
  elements, not bytes), `offset()` and `shape()`.
