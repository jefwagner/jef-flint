# Unsupervised run: n-dimensional arrays in the core (2026-12-26)

**Status: done.** Every condition in the goal
(`notes/goal-2026-12-26-nd-core.md`) is met. Python can't use the new arrays
yet: that is the next run.

## What was done

- **`[-inf, inf] * 0` is `[-inf, inf]`,** no longer NaN, in the scalar and in
  every flat array type (decision 14). The four-product SIMD code, repeated in
  each type, is now one helper.
- **Four new types** in `crates/jef-flint/src/nd/`: `FlintNDArray`,
  `FlintNDVec`, `FlintNDView` and `FlintNDViewMut`. They can be created,
  reshaped, sliced, transposed, assigned to, calculated with, compared and
  printed.
- **The design is recorded** in `notes/nd-arrays.md`, including what was
  agreed for Python. `AGENTS.md`, the backlog, the changelog and the crate's
  notes are up to date.

## Test results

- `cargo test --workspace`: 351 passed (257 before).
- `uv run pytest`: 78 passed. One test was changed, as the goal allowed:
  `test_everything_times_zero_is_nan` is now
  `test_everything_times_zero_is_everything`.
- `cargo clippy --workspace`: the 6 baseline warnings, none new.
- The new files are rustfmt-clean, and all their public items are documented.

## Please check in review

Choices the goal left open:

- **Names:** `from_values`, `from_bounds`, `full`, `from_flat`, `into_flat`,
  `slice(&[AxisIndex])`, `to_nd_vec`, `fill`, `assign`. Comparisons extend the
  existing names: `eq_intervals`, `ne_intervals`, `lt_intervals`, and so on.
- **New public helper types:** `Shape`, `AxisIndex`, `Operand` (an array or a
  scalar, for comparisons), the trait `FlintND` and the constant `MAX_DIMS`.
- **`reshape` consumes the array,** also when it returns `None`.
- **Only `from_bounds` checks bounds.** `full`, `fill` and `from_flat` take
  what the `Flint` or flat array holds.

## What was learned

- **`FlintNDArray` operators compile only for `N` from 1 to 64,** the vector
  sizes of `std::simd`. The flat `FlintArray` already had this limit. The
  operators of its view work for any size.
- **The new zero rule makes `FlintArray` multiplication about 7% slower** (3.6
  to 3.9 ns per element for 16 elements). The first version cost 28%.
- **ND arithmetic adds no measurable cost** on contiguous data. Multiplying
  transposed views took about 3.5 times as long, because they are copied
  first. These were quick timings; the repo has no benchmarks.
- **Whole numbers print as `1.0`,** as the scalar does, so an array prints as
  `[[1.0, 2.5], [3.0, 4.0]]`, not `[[1, 2.5], [3, 4]]` as in the goal's
  example.

## Next steps

1. Review and merge this PR.
2. Plan the Python run from `notes/nd-arrays.md`. The name of the Python class
   is open, and PyO3's handling of big-endian buffers needs a test.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- The core crate of jef-flint has n-dimensional arrays. Next is their Python
  class and numpy conversion; the design is agreed.
- `[-inf, inf] * 0` is `[-inf, inf]` by choice. The IEEE 1788 drafts give
  `[0, 0]`.
