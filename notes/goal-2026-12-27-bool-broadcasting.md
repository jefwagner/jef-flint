# Goal: `bool` of a flint, and numpy's broadcasting

**Status:** approved by jef on 2026-12-27.
**Slug:** `bool-broadcasting`. **Base branch:** `dev`. **Spend cap:** $15.

Read `AGENTS.md` first, then `notes/nd-arrays.md` and `notes/arithmetic.md`.

## What should be true at the end

1. `bool(a)` of a `flint` is the same as `a != 0`.
2. Operations on two arrays follow numpy's broadcasting rule, in the Rust core and in
   Python. For example, a `(100, 3)` array plus a `(3,)` array works.

## Part 1: `bool(flint)`

**The rule (jef's decision):** `bool(a)` is `a != 0`. It is `False` if the interval
contains 0, and `True` otherwise.

| `a` | `bool(a)` |
|---|---|
| `flint(0)`, `flint(0.0)`, `flint(-0.0)` | `False` |
| `flint(0.1)*3 - flint(0.3)` | `False` |
| 0 inside, or as one of the bounds: `[-1, 4]`, `[0, 4]`, `[-2, 0]` | `False` |
| `[-inf, inf]`, such as `1 / flint(0)` | `False` |
| `flint(1)`, `flint(-0.5)`, `flint(1e-300)`, `flint(inf)` | `True` |
| NaN | `True`, because `nan != 0`, as for Python's floats |

**Why:** for ints and floats `if a:` means `if a != 0:`. `False` says "could be 0", and
"no information" could be 0. So `if b: a / b` never divides by something that could be 0.
Two other rules were rejected. "`True` if any value isn't 0" would miss almost every
computed 0. "`False` only for narrow intervals" needs an arbitrary limit, and differs from
`a != 0`.

- `not a` therefore means "could be 0", not "is 0". The docstring and `README.md` say so.
- `bool(flint_array)` doesn't change: it raises `ValueError` for every size, also for one
  element, where numpy gives that element's value.

## Part 2: broadcasting

**The rule is numpy's:** line the shapes up at their last axes. Two axis lengths fit if
they are equal or if one is 1; a missing axis counts as 1. An axis of length 1 is repeated.
An axis of length 0 fits only 0 and 1, and gives 0.

**Where it applies in Python,** in both orders, with `flint_array` and numpy arrays:

- `+ - * /` and `**`
- `== != < <= > >=`
- `log`, `atan2` and `hypot`, as methods and as module functions, which also take lists
- `a[...] = b` and other assignments to a part of an array: `b` is stretched to the target,
  the target never changes shape. As in numpy, extra leading axes of `b` are dropped if
  they have length 1: `(1, 1, 3)` can be assigned to `(2, 3)`.

**Errors in Python:**

- Shapes that don't fit raise `ValueError` with both shapes in the message, for operators,
  functions and assignment. That includes `==` and `!=`, as in numpy 2.
- A result too large for memory raises `MemoryError` and doesn't abort the process, for
  example `(10**7, 1) + (1, 10**7)`. Check that the memory can be reserved before computing.
  A shape that the core's `Shape` can't hold raises `ValueError`.

**In the Rust core** (`crates/jef-flint/src/nd/`):

- `Shape` gets a public method for the broadcast shape of two shapes, `None` if they don't
  fit. Views get a public method that gives a view of a larger shape, with stride 0 along
  repeated axes, `None` if it doesn't fit.
- **Only shared views may repeat elements.** `Layout`'s invariant now says that no two
  indices share a position. Change it so that this still holds for every mutable view.
  `as_flat` must not take a repeated view for contiguous data.
- The operators of `FlintNDView` and `FlintNDVec`, the functions of two arguments,
  the comparisons and `assign` broadcast. Shapes that don't fit still panic, with both
  shapes in the message. The doc comments say so.
- **The operators between two owned `FlintNDArray`s keep needing the same shape,** because
  their result has a size fixed at compile time. Their views broadcast. Document it.
- A comparison gives a `Vec<bool>` without a shape; its doc says that it is in row-major
  order of the broadcast shape.

**Decided, don't reopen:**

- `a += b` keeps making a new array. If `b` is bigger, `a` gets the bigger shape, where
  numpy raises an error. Don't add `__iadd__`. Document and test it.
- An index that picks one element, such as `a[0, 0] = b`, keeps taking only a scalar or an
  array without axes.
- `from_bounds(lb, ub)` keeps needing equal shapes: a mismatch there is likely a mistake.
- `a + [1, 2, 3]` stays a `TypeError`. Lists are for functions only.

## Constraints

- **Bit for bit unchanged:** every result for operands of the same shape, or with a scalar.
- **Speed:** those operations are at most 5% slower than on `dev`. The same-shape case must
  take the path that it takes now. If noise makes this hard to decide, say so with numbers.
- No new dependency. No change to scalar arithmetic, `src/math.rs`, `src/arith.rs`,
  `math_lib.rs` or the `pxfm` version. The survey needn't be repeated: only
  `src/nd/math.rs` changes, not `src/math.rs`.
- Existing tests change only where they expect an error for shapes that now fit, or
  `bool(flint(0))` as `True`. The summary lists them.
- Don't reformat existing core files in bulk. New code is fmt-clean and clippy-clean.
- **Out of scope:** `sum` and other reductions, mask and integer-array indexing,
  `np.newaxis` in an index, `broadcast_to` as a Python function, a numpy-style `bool` for
  arrays, broadcasting for the flat types, and special fast paths for broadcasting. A
  simple one is fine if it is needed to meet the measurement below.
- Stop as `blocked` if two rules here contradict each other in a way that matters.

## Definition of done

**`bool`**

- [ ] Python tests for every row of the table, and one that checks `bool(a) == (a != 0)`
      for all of them.
- [ ] A test that `bool(flint_array)` still raises for zero, one and more elements.

**Broadcasting**

- [ ] Core tests for f32 and f64: the shape rule, the repeated view (also of transposed and
      sliced views), every operator, comparison and two-argument function, assignment, and
      the panics.
- [ ] A Python test with many random shape pairs, up to 8 axes and with lengths 0 and 1
      included. Whether they fit, and the resulting shape, agree with numpy's
      `np.broadcast_shapes`. Each element is, bit for bit, what the scalar operation gives.
      Every operator, comparison and function is covered, in both orders, also with a numpy
      array on one side.
- [ ] The same for assignment, compared with assigning to a numpy array, for targets that
      are whole arrays, slices and rows.
- [ ] Assigning an array to a part of itself, as in `a[:] = a[0]`, gives the right values.
- [ ] Exported `.lb` and `.ub` don't change when the array is assigned to by broadcasting.
- [ ] Tests for the messages of `ValueError`, and for `MemoryError`.

**Checks**

- [ ] Bit comparison with `dev` in Rust, for same-shape and scalar operations of all
      operators, comparisons and two-argument functions, on at least 1 million random
      elements each, for f32 and f64: no difference.
- [ ] Speed against `dev` for same-shape and scalar `+ - * /`, small (10 elements) and large
      (1 million). Also measured: `(1000, 1000)` with `(1000,)`, `(1000, 1)` and a scalar,
      next to the same-shape time. **Aim:** at most twice the same-shape time; if it isn't
      met, the summary says why.
- [ ] `cargo test --workspace` and `uv run pytest` pass.
- [ ] The built wheel passes the Python tests with numpy 1.23.2, 2.0 and the newest, as
      `AGENTS.md` describes.
- [ ] `cargo clippy --workspace` has at most the 6 baseline warnings, and
      `cargo fmt --check -p jef-flint-py` is clean.

**Documents**

- [ ] `notes/decisions.md`: 17, `bool(a)` is `a != 0`, with the reasons; 18, numpy's
      broadcasting, with the differences that stay.
- [ ] `notes/nd-arrays.md`: "Same shape or scalar only" is replaced; stride 0 and shared
      views; the measured times.
- [ ] `notes/first-binding.md` (the row for `bool(flint(0))`), and `notes/arithmetic.md` if
      it helps to say there what `not a` means.
- [ ] `README.md`: broadcasting works, `a += b` can grow `a`, and what `if a:` means.
- [ ] `crates/jef-flint/notes.md` (checkbox), doc comments and docstrings, `backlog.md`
      (both entries removed), `changelog.md`, and `AGENTS.md` (status, next step, test
      counts).

**End of the run**

- [ ] Summary in `notes/unsupervised-<date>-bool-broadcasting.md` and this goal as
      `notes/goal-<date>-bool-broadcasting.md`, both committed.
- [ ] Branch pushed, and a PR to `dev` opened but not merged.
- [ ] Exactly one `notify-jef`, with the PR's URL in the subject.
