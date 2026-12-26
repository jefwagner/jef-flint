# Goal: flint arrays in Python, with numpy import and export

- **Status:** approved by jef on 2026-12-26
- **Base branch:** `dev`
- **Slug:** `nd-python`
- **Spend cap:** $15

Read `AGENTS.md`, `notes/nd-arrays.md`, `notes/first-binding.md` and
`notes/decisions.md` first. `notes/nd-arrays.md` holds the agreed design and
its reasons; where this file says more, this file wins.

## Goal

`jef_flint.flint_array` is a Python class for n-dimensional arrays of flints.
It is made from numpy arrays, calculates at the speed of the core's SIMD code,
and gives its bounds back as numpy arrays. It wraps the core's
`FlintNDVec<f64>`. The binding only translates; interval logic stays in the
core.

## The class

**Creating**

- `flint_array.from_numpy(x)` copies an ndarray and makes intervals by the
  core's `from_values` rules.
  - It takes float32, float64 and every signed and unsigned integer dtype, in
    any memory order, strides or byte order. Float32 widens by one *float32*
    ULP, so don't convert it to float64 before widening. Integers are exact up
    to 2**53.
  - bool, float16, longdouble, complex, object and any other dtype raise
    `TypeError`. So do masked arrays, because the mask would be lost, and
    anything that isn't an ndarray, such as a list.
- `flint_array.from_bounds(lb, ub)` copies two ndarrays of the same shape,
  float64 or float32, and takes the values unchanged. Pairs that the core's
  `from_bounds` rejects raise `ValueError`; other dtypes raise `TypeError`.
- Calling `flint_array(...)` directly raises a `TypeError` that names both.

**Exporting**

- `.lb` and `.ub` are read-only float64 numpy arrays that share the flint
  array's memory. They can't be made writable.
- An export is a snapshot. It stays valid and unchanged when the flint array
  is later assigned to or deleted. The class holds an `Arc<FlintNDVec<f64>>`,
  the export holds a clone of it, and writing goes through `Arc::make_mut`.
- `np.asarray(a)` raises a `TypeError` that points to `.lb` and `.ub`. Define
  `__array__` for this, accepting numpy 2's `dtype` and `copy` arguments;
  without it numpy treats the array as a sequence.

**Indexing and assignment**

- Integers (also negative, and numpy integers), slices with any step, and one
  `...`. Missing trailing axes are taken whole.
- An integer for every axis gives a `flint`. Anything else gives a new
  `flint_array` with its own copy, also `a[...]` on a 0-dimensional array.
- `a[index] = x` takes a scalar, or a `flint_array` or ndarray of exactly the
  selected shape. If it raises, `a` is unchanged. `a[:] = a` and
  `a[::-1] = a` work: take the value before borrowing `a` mutably.
- Writing to a saved slice does not change its parent, unlike numpy.
- `None`, booleans, lists and index arrays raise `IndexError`, as does an index
  outside the array.

**Arithmetic and comparison**

- `+ - * /` with a scalar or an array of the same shape, on either side, and
  unary `-`. There is no broadcasting. `a += b` makes a new array, as Python
  does by default.
- `== != < <= > >=` give a numpy bool array of the same shape, by the core's
  comparison methods.
- A plain ndarray on either side is converted as in `from_numpy`. Set
  `__array_ufunc__ = None`, so that numpy leaves the operation to us.

**Other**

- `shape`, `ndim`, `size`, `len(a)` (first axis), iteration over the first
  axis, `reshape` (ints or a tuple, with one `-1` allowed) and `.T`. The last
  two copy.
- `bool(a)` raises `ValueError`, as numpy does for more than one element, but
  for any size. The class is not hashable.
- `repr` and `str` print every element, by the core's `Display`, for up to 100
  elements. Above that they print only the shape, for example
  `<flint_array of shape (1000, 1000)>`.

**Errors.** Different shapes and more than 8 dimensions raise `ValueError`, and
the message for different shapes shows both. The core panics on different
shapes, so check first: no Rust panic may reach Python.

## The scalar `flint`

- **numpy scalars** of the dtypes that `from_numpy` takes work wherever a
  number does: in `flint(x)`, in arithmetic and comparison with `flint` and
  `flint_array`, and in assignment. They follow the same rules, so `np.float32`
  widens by a float32 ULP and `np.int64` is exact up to 2**53. Other numpy
  scalars, including `np.bool_`, raise `TypeError`. Python's `bool` keeps
  working as an int.
- **ndarrays mix with `flint`:** `x * flint(2)` and `flint(2) * x` give a
  `flint_array`, and comparisons a bool array. This needs
  `__array_ufunc__ = None` here too.
- Everything else about the scalar stays the same.

## How

- **Reach numpy through Python's buffer protocol,** and by calling numpy from
  the binding where that is simpler. Don't use the `numpy` Rust crate. Keep one
  abi3 wheel for Python 3.11 and later.
- **Convert the byte order in numpy** before reading a buffer. PyO3 0.30.1
  seems to accept big-endian data as native (`is_matching_endian` in its
  `buffer.rs`).
- **Exports** can come from a small private class with `__getbuffer__` that
  owns the `Arc` and the shape and strides that the buffer points to. It must
  refuse requests for a writable buffer.
- Every `unsafe` block has a comment that says why it is sound. Never keep a
  pointer into a numpy array after the call that read it.
- **numpy is a runtime dependency:** `numpy>=1.23.2`, with no upper limit.
  numpy 2 is the main target, so `uv.lock` must hold a numpy 2 version.
- Checked on 2026-12-26 with a stand-in Python class, on numpy 1.23.2 and
  2.5.5: with `__array_ufunc__ = None`, `ndarray + a` and `np.float32(1) + a`
  reach `__radd__` and `ndarray < a` reaches `__gt__`; a raising `__array__`
  makes `np.asarray` raise; an array over a read-only buffer can't be made
  writable.

## Constraints

- The core's existing results and public API don't change. Small additions are
  fine if the binding needs them, with tests in the core.
- No new Rust dependencies. In Python, only numpy.
- No existing test is changed or removed, except one that pins numpy scalars
  being rejected, if there is one.
- Out of scope: broadcasting, mask and integer-array indexing, `sum` and other
  reductions, elementary functions, linear algebra, f32 arrays, building from
  lists, pickling, type stubs, CI and releases.
- If something here proves impossible, or contradicts the code in a way that
  changes the public behaviour, stop as `blocked`. Smaller choices are yours:
  list them in the summary.

## Definition of done

- `cargo test --workspace` and `uv run pytest` pass, the second with numpy 2.
- `cargo clippy --workspace` shows only the 6 baseline warnings, and
  `cargo fmt --check -p jef-flint-py` is clean.
- **The full Python suite passes on one and the same wheel,** installed in
  clean environments outside the repo, with:
  - numpy 1.23.2 on Python 3.11;
  - numpy 2.0 on Python 3.12;
  - the newest numpy 2 on Python 3.14.
- Tests, with fixed seeds where random, cover:
  - indexing, slicing, reshape, `.T`, iteration and assignment against numpy on
    many random shapes and indices, including negative steps, empty results
    and 0 dimensions;
  - `+ - * /` containing the exact result, by `fractions.Fraction`, and
    matching the scalar `flint` bit for bit, for arrays, ndarrays, Python
    numbers and numpy scalars on either side;
  - comparisons matching the scalar, including NaN;
  - `from_numpy` for every accepted dtype, big-endian, Fortran-ordered,
    negatively strided, unaligned and empty input, and every rejected kind;
  - `from_bounds(a.lb, a.ub)` giving identical bits, including infinities and
    NaN;
  - exports sharing memory (two exports of one array have the same data
    address), being read-only, surviving the array's deletion, and keeping
    their values after an assignment;
  - assignment that fails leaving the array unchanged, and `a[:] = a`;
  - every documented exception, for the scalar too;
  - `repr` at 100 and 101 elements.
- **Documents:** the README shows a short numpy example and says that slices
  copy, that exports are snapshots, and that there is no broadcasting yet.
  `AGENTS.md` (summary, layout, test counts, and the wheel check with the three
  numpy versions), `notes/nd-arrays.md`, `notes/first-binding.md` (accepted
  values), `backlog.md` and `changelog.md` agree with the code.
- The summary gives a quick timing of `+` and `*` on a million elements next to
  plain numpy. No speed is required.
- The branch is pushed with a PR to `dev`, not merged.

## Spend

In pi, check the cap with `spend.py`, as the run skill says. Claude Code has no
meter in this repo: skip `spend.py`, and report the spend as "not metered" in
the summary and 0 in the notification.
