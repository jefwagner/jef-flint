# Goal: n-dimensional flint arrays in the core crate

- **Status:** approved by jef on 2026-12-26
- **Base branch:** `dev`
- **Slug:** `nd-core`
- **Spend cap:** $15

Read `AGENTS.md`, `notes/decisions.md`, `notes/first-binding.md` and
`crates/jef-flint/notes.md` first.

## Goal

The core crate (`crates/jef-flint`) gains arrays that carry a shape, as the
counterpart of numpy's ndarray, so that a later run can bind them to Python.
Before that, one multiplication bug is fixed. This is the first of two runs:
**this one is core only.** The Python class and the numpy conversion come next,
and the design agreed for them is recorded here (part 3) so it isn't lost.

## Part 1: `[-inf, inf] * 0` gives `[-inf, inf]`

Now `(flint(1)/0)*0` is NaN, because all four boundary products are
`inf * 0`. The rule jef chose:

> If neither operand has a NaN bound but the product comes out NaN, the result
> is `[-inf, inf]`.

- NaN operands still give NaN. One-sided infinities are unchanged:
  `flint(inf) * 0` stays ±5e-324.
- Why not a tiny interval around zero, as in the IEEE 1788 drafts: here
  `[-inf, inf]` can also come from `1/0`, where no true answer exists.
  `[-inf, inf]` contains 0, so it is safe in both cases.
- `arith.rs` repeats the four-product pattern in the scalar `Mul` and in every
  array type (loops, scalar tails, scalar broadcasting, `row_wise_mul`,
  `col_wise_mul`). Replace the SIMD copies with one shared helper, like the
  existing `SimdDiv`, and the scalar tails with the scalar operator.
- `tests/test_scalar.py::test_everything_times_zero_is_nan` pins the old
  behaviour: change it to the new rule and rename it. Update the matching
  bullet in `notes/first-binding.md`, and add the rule to `notes/decisions.md`
  as jef's decision 14 (2026-12-26).

Commit this part separately, before starting part 2.

## Part 2: the ND types

The name says what the storage is, as with the flat types:

- `FlintNDArray<T, N>`: inline, `N` elements in total, fixed at compile time.
  Like `FlintArray<T, N>`, plus a shape. `Copy`.
- `FlintNDVec<T>`: heap, size known at runtime and **fixed once created**. It
  can be reshaped but not grown. `Clone`.
- `FlintNDView<'a, T>`: borrowed, with signed strides and an offset.
- `FlintNDViewMut<'a, T>`: the same, mutable. It exists for assignment.

Rules:

- **Row-major.** The two owned types are always row-major and contiguous, and
  store no strides. Only the views have strides, counted in elements.
- **The shape is a runtime value,** also in `FlintNDArray`: 2×8 and 4×4 are
  both `FlintNDArray<T, 16>`. Don't use `generic_const_exprs`.
- **At most 8 dimensions,** so that a shape is a small `Copy` value. Zero
  dimensions (one element) and axes of length 0 are valid.
- **The owned types wrap the flat ones** (`FlintArray`, `FlintVec`) and reuse
  their operators. The flat types keep no shape, and their public API and
  results don't change, except for part 1.
- Everything works for `f32` and `f64`.

What they can do:

- **Create,** from row-major data and a shape:
  - from plain numbers, by the existing `Flint<T>: From<V>` rules. So `f32`
    values in an `f64` array widen by one *f32* ULP, and ints stay exact up
    to 2**53;
  - from lower and upper bounds, taken exactly as given. Reject `lb > ub`, a
    NaN in only one bound, `[inf, inf]` and `[-inf, -inf]`. Both bounds NaN is
    valid, so that a NaN element survives a round trip;
  - filled with one `Flint`;
  - from the matching flat type, and back into it.
- **Read:** shape, number of dimensions, number of elements, one element by
  index, and a view. Views expose the bound slices, shape, strides and offset,
  so that a binding can export them. One shared trait covers all the types.
- **Reshape** the owned types without changing the element order.
- **Slice** a view: per axis, either one index (which drops the axis) or a
  start, signed step and length. Missing trailing axes are taken whole. Also
  transpose, which reverses the axes. Neither copies.
- **Copy a view** into a `FlintNDVec`, in row-major order.
- **Assign** into a mutable view: a `Flint` to every element, or a view of
  exactly the same shape.
- **Arithmetic:** `+ - * /` and negation.
  - **Same shape or scalar only,** with the scalar on either side. No
    broadcasting.
  - Two views give a `FlintNDVec`. Two of the same owned type give that type.
    Other mixes go through `.view()`.
  - Contiguous data goes to the flat SIMD operators in one piece. For strided
    views, copying to contiguous first is fine.
- **Compare** elementwise: `==`, `!=`, `<`, `<=`, `>`, `>=` as named methods
  returning `Vec<bool>` in row-major order, for the same shape or a scalar.
  Each must agree with the scalar operator, also for NaN (only `!=` is true).
- **Display** on one line with nested brackets: `[[1, 2.5], [3, 4]]`.

Errors, by the conventions in `AGENTS.md`:

- Constructors, reshape, indexing and slicing return `Option`: `None` for a
  bad shape, count, index or bounds. The element count must not overflow
  silently.
- Operators, comparisons and assignment panic if the shapes differ, with a
  message showing both, and document it under `# Panics`. The flat operators
  silently cut off a longer right side, so check before calling them.

Put the new code in its own module or modules, not in `lib.rs`.

## Part 3: record the design

Write `notes/nd-arrays.md` with the reasons behind part 2 and the design below
for the next run. Update `crates/jef-flint/notes.md` (it says no type carries
shape metadata, which now holds only for the flat types), the type table and
layout in `AGENTS.md`, the test counts, `backlog.md` (replace the entry
"Arrays and numpy conversion in Python" with the next run) and `changelog.md`.

Agreed with jef for the Python binding, **not to be built in this run**:

- One class, for `f64`, that owns an `Arc<FlintNDVec<f64>>`. Its name is open.
- `from_numpy(x)` copies and makes intervals. It takes float32, float64 and
  integers; other dtypes raise `TypeError`. `from_bounds(lb, ub)` takes the
  bounds as given.
- `.lb` and `.ub` are read-only numpy arrays that don't copy. They are
  snapshots: a later write to the flint array copies its data first
  (`Arc::make_mut`) if an export is still alive.
- Slices copy. `a[i, j] = x` and `a[:, 0] = x` work, for a scalar or the same
  shape. Writing to a saved slice does not change its parent, unlike numpy.
- Arithmetic takes the same shape or a scalar. That is a subset of numpy's
  broadcasting, so the full rule can be added without breaking code.
- Plain ndarrays mix with flints by the `from_numpy` rules, with
  `__array_ufunc__ = None` on both the array class and the scalar.
- Comparisons return numpy bool arrays. `np.asarray(a)` raises `TypeError`.
- numpy becomes a runtime dependency of the Python package.
- Findings: PyO3's buffer API works with `abi3-py311`. Reading PyO3 0.30.1's
  `buffer.rs` suggests that on little-endian machines it accepts big-endian
  (`>d`) buffers as native; test this, or normalise the byte order in numpy.

## Constraints

- No changes to `crates/jef-flint-py/`, `python/` or `pyproject.toml`. In
  `tests/`, only the one test named in part 1.
- No new dependencies, including dev-dependencies, and no toolchain change.
- Out of scope: broadcasting, growing, reductions such as `sum`, mask and
  integer-array indexing, elementary functions and linear algebra on ND types,
  and the known bugs in `math.rs`.
- No bulk reformatting or lint cleanup of existing files.
- If something here proves impossible or contradicts the code in a way that
  changes the public design, stop as `blocked`. Smaller choices, such as
  method names, are yours: list them in the summary.

## Definition of done

- `cargo test --workspace` and `uv run pytest` pass. No existing test is
  changed or removed, except the one named in part 1.
- `cargo clippy --workspace` shows no warnings beyond the 6 in the baseline.
- The new source files pass `rustfmt --edition 2024 --check`, and every public
  item in them has a doc comment.
- Tests cover, for both `f32` and `f64`:
  - part 1 for the scalar and every flat array type, at lengths that reach
    both the SIMD loop and the scalar tail, and with NaN operands;
  - ND arithmetic and comparison matching the scalar operators **bit for bit**
    (NaN matches NaN), including infinities, zeros, NaN and divisors
    containing zero;
  - strided and transposed views giving the same bounds as contiguous copies;
  - slicing, including negative steps and empty results, checked against a
    plain index calculation over many shapes, without a random-number crate;
  - assignment changing exactly the selected elements;
  - every documented `None` and panic, 0-dimensional and empty arrays, and
    the 8-dimension limit;
  - bounds surviving a round trip through the constructor unchanged.
- Part 3's documents are written and agree with the code.
- The branch is pushed with a PR to `dev`, not merged.

## Spend

In pi, check the cap with `spend.py`, as the run skill says. Claude Code has no
meter in this repo: skip `spend.py`, and report the spend as "not metered" in
the summary and 0 in the notification.
