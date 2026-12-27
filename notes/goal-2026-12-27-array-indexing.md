# Goal: indexing with masks and integer arrays

**Status:** approved by jef on 2026-12-27.
**Slug:** `array-indexing`. **Base branch:** `dev`. **Spend cap:** $15.

Read `AGENTS.md` first, then `notes/nd-arrays.md`, `notes/arithmetic.md` and decisions 17,
18 and 20 in `notes/decisions.md`.

## What should be true at the end

1. In Python, `flint_array` can be read and assigned with numpy's masks, integer arrays and
   `None`, by numpy's rules: `a[a > 0]`, `a[[0, 2]]`, `a[rows, cols]`, `a[:, None]`,
   `a[a < 0] = 0`.
2. In Rust, the `ND` types have the two simple cases, `select` along one axis and
   `select_mask`, and mutable views can write to the same selections.
3. The README says what a mask means for flints.

## What a mask means for flints

- `a[a > 0]` takes the elements that are certainly above 0, `a[a == 0]` those that could be 0.
- For every flint without NaN exactly one of `a < x`, `a == x` and `a > x` is true, with an
  exact scalar or any flint `x`. So the three masks split an array into three parts. NaN is
  in none of them.
- So `a[a <= 0]` and `a[~(a > 0)]` differ only in NaN, which only the second one takes.

Test this, and write it in the README and in `notes/arithmetic.md`, in plain words with a
short example. Nothing in the comparisons changes.

## Part 1: Python

**The approach (decided): numpy applies its own rules.** Don't write them again in Rust.

- **Reading:** export the two bounds, which doesn't copy, index both with the same key, and
  copy the two results into a new `flint_array`. The result is always a copy.
- **Writing:** numpy gives the positions of the selected elements, and the core writes the
  values there. For each axis, let numpy index a broadcast array of that axis' numbers, which
  takes no memory per element, and add them up with the strides. In a trial that agreed with
  indexing `np.arange(a.size).reshape(a.shape)` in numpy 1.23.2, 2.0.2 and 2.5.5. Another way
  is fine if it is as safe. **Never let numpy write into the array's memory.**

**Which keys:** a key takes the new path if it, or an item of a tuple, is a list, a numpy
array or `None`, or if an item of the tuple is itself a tuple or a `range`. A `range` alone counts
too. All other keys keep the path, the speed and the errors that they have now.

- Convert a list once, before it is used for both bounds. An empty list selects nothing.
- An integer array without dimensions counts as an integer, as in numpy.
- The result is a `flint` where numpy gives a scalar, otherwise a `flint_array`.
- `None` adds an axis of length 1, also in keys with only integers, slices and `...`.

**Assignment:**

- The value is what it can be now: a scalar, a flint, a numpy array or a `flint_array`. It is
  broadcast to the shape of the selection as numpy does it.
- If a position is selected more than once, the last value stays, as in numpy. So
  `a[[0, 0]] += 1` adds 1 once. Say so in the docstring or the README.
- **Everything that can fail comes before the first write.** A failed assignment changes
  nothing. Exported `.lb` and `.ub` keep their values, and `a[key] = a` and `a[key] = a[other]`
  give the right result.

**Errors:**

- What numpy refuses is refused with the same kind of error: `IndexError` for an index out of
  range, a mask of the wrong shape, index arrays that don't fit together, too many
  indices, and arrays of floats, strings or objects. A value that doesn't fit raises
  `ValueError`. For an uneven list such as `[[0, 1], [2]]`, `ValueError` and `IndexError`
  are both fine, because numpy versions differ.
- **A single `True` or `False` is still refused** with `IndexError`, as Python bool, numpy
  bool, or bool array without dimensions, alone or in a tuple. numpy adds an axis there,
  and with a flint `x`, `a[x > 0]` would do that by accident. The message says that a mask
  must be an array.
- A `flint` or `flint_array` as an index raises `IndexError`; for the array, the message
  suggests a comparison. A masked array as an index raises too, because its mask would be
  lost.
- A result with more than 8 dimensions raises `ValueError`. One too large for memory raises
  `MemoryError` and doesn't abort the process.

## Part 2: Rust

Written by hand, in `crates/jef-flint/src/nd/`, for f32 and f64:

- **`FlintND::select(axis, &[usize]) -> Option<FlintNDVec<T>>`** takes the given places along
  one axis, in that order, also repeated. The other axes stay. `None` if the axis doesn't
  exist, an index is out of range, or the shape would be too big.
- **`FlintND::select_mask(&[bool]) -> Option<FlintNDVec<T>>`** takes the elements where the
  mask is true, as an array with one axis. The mask has one bool per element in row-major
  order, which is what the comparisons return. `None` if its length is wrong.
- **Writing on `FlintNDViewMut`:** set a selection to one flint, and assign a view to it, for
  both kinds of selection. The view is broadcast like in `assign`. If anything doesn't
  fit, nothing is written and the method says so in its result, instead of a panic. Choose
  names that fit the crate, such as `fill_mask` and `assign_mask`.
- The binding may use these for writing to positions, by treating the array as flat. If
  it needs another small method, keep it `pub` only if it is useful by itself.

**Not `ndarray` (decided):** that crate has neither index arrays nor masks, stores one block
of elements where flints need two, and would bring five crates. Several index arrays at
once, and mixing them with slices, exist only in Python.

## Constraints

- No existing result changes. Existing tests change only where they expect an error for a key
  that now works; the summary lists them.
- No new dependency. No numpy C API: only Python functions and the buffer protocol.
- No change to `src/arith.rs`, `src/math.rs`, `math_lib.rs` or the `pxfm` version.
- **Speed of what exists:** `a[0]`, `a[1, 2]`, `a[1:3]`, `a[:, 0]` and assigning to them are at
  most 5% slower than on `dev`. If noise makes this hard to decide, say so with numbers.
- Don't reformat existing core files in bulk. New code is fmt-clean and clippy-clean.
- **Out of scope:** `take`, `where`, `nonzero`, sorting, `np.add.at`, `np.ix_` as a function
  of ours (its result works as a key), lists as values (`a[idx] = [1, 2]` stays a
  `TypeError`), views that share memory, and conversion to and from `ndarray`.
- Stop as `blocked` if two rules here contradict each other in a way that matters.

## Definition of done

**Core tests,** for f32 and f64

- [ ] `select` along every axis and `select_mask`, compared with picking the elements one by
      one, for arrays with 0 to 4 dimensions and an example with 8, with lengths 0 and 1,
      also of sliced, reversed, transposed and broadcast views.
- [ ] Writing to both selections: the right elements change and no others, repeated indices
      keep the last value, and a refused write changes nothing.
- [ ] Every `None` case.

**Python tests**

- [ ] Random keys against numpy: values bit for bit, shapes, whether the result is a scalar,
      and the kind of error. Up to 8 dimensions, lengths 0 and 1, masks of one or more
      dimensions, integer arrays that broadcast together, negative and repeated indices, lists,
      `None`, and all of these mixed with integers, slices and `...`, also with slices between
      index arrays. The test counts how many keys of each kind it tried.
- [ ] The same keys for assignment, with scalars and with arrays that need broadcasting,
      compared with assigning to numpy arrays of the bounds.
- [ ] Every refused key and value above, with its message, alone and in a tuple.
- [ ] Failed assignments change nothing, exports keep their values, assigning an array to a
      part of itself works, and `a[idx] += 1` counts a repeated index once.
- [ ] The three parts of an array by `<`, `==` and `>`, with NaN and infinite bounds.
- [ ] `MemoryError` for index arrays that broadcast to a huge shape.

**Checks**

- [ ] Speed from Python, next to plain numpy: a mask that takes half of a million elements,
      1000 random rows of `(1000, 1000)`, and 500,000 random elements of a flat million.
      **Aim:** reading takes at most 3 times as long as numpy. If it isn't met, the summary
      says why. Also report 1000 pairs `a[rows, cols]`, assignment for all of these, and two
      elements of a flat million. The last was about 0.6 ms in the trial, because
      finding positions takes time in proportion to the longest axis.
- [ ] Speed of the existing indexing against `dev`, as above.
- [ ] `cargo test --workspace` and `uv run pytest` pass.
- [ ] The built wheel passes the Python tests with numpy 1.23.2, 2.0 and the newest, as
      `AGENTS.md` describes.
- [ ] `cargo clippy --workspace` has at most the 6 baseline warnings, and
      `cargo fmt --check -p jef-flint-py` is clean.

**Documents**

- [ ] `notes/decisions.md`: 21, numpy applies its own indexing rules, what stays different
      (single bools, copies, 8 dimensions), and why Rust has only the two simple cases and no
      `ndarray`.
- [ ] `notes/nd-arrays.md` (how reading and writing work, measured times),
      `notes/arithmetic.md` (the three parts), `README.md` (examples, and what a mask means),
      `crates/jef-flint/notes.md`, doc comments and docstrings, `backlog.md`,
      `changelog.md`, and `AGENTS.md` (status, next step, layout, test counts).

**End of the run**

- [ ] Summary in `notes/unsupervised-<date>-array-indexing.md` and this goal as
      `notes/goal-<date>-array-indexing.md`, both committed.
- [ ] Branch pushed, and a PR to `dev` opened but not merged.
- [ ] Exactly one `notify-jef`, with the PR's URL in the subject.
