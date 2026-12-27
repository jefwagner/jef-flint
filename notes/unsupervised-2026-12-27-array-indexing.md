# Run summary: indexing with masks and integer arrays

**Status:** done. Branch `agent/2026-12-27-array-indexing`, from `dev`. The goal is in
`notes/goal-2026-12-27-array-indexing.md`.

## What was done

- **Python:** `flint_array` can be read and assigned with masks, integer arrays, lists and
  `None`, by numpy's rules: `a[a > 0]`, `a[[0, 2]]`, `a[rows, cols]`, `a[:, None]`, `a[a < 0] = 0`.
- **Rust:** the `ND` types have `select` along one axis and `select_mask`. Mutable views have
  `fill_select`, `assign_select`, `fill_mask` and `assign_mask`, which return `None` and write
  nothing if something doesn't fit. `FlintNDVec` also has `flat_view` and `flat_view_mut`.
- **What a mask means** is in the README and in `notes/arithmetic.md`: `<`, `==` and `>` split an
  array into three parts, and NaN is in none.
- **Decision 21** says why numpy applies its own rules and why Rust has no `ndarray`.

## Different from what the goal describes

- **The plainest keys don't go through numpy's indexing.** One mask, or one integer array with one
  axis, with only `:` beside it, goes to the core's `select`. With numpy alone, a mask
  on a 2-D array took 4.1 times as long as in numpy and 1000 rows 4.6 times, above the aim
  of 3. Anything unusual or wrong still goes to numpy, which also gives the error.

## Results

Speed from Python in ms, for float64. Assigning is with an array:

| Key | read | numpy | ratio | assign | numpy |
|---|---|---|---|---|---|
| mask, half of `(1000, 1000)` | 10.5 | 5.3 | 2.0 | 4.0 | 5.2 |
| 1000 random rows of it | 2.4 | 1.1 | 2.2 | 3.7 | 0.9 |
| 500,000 random elements of a flat million | 10.1 | 3.4 | 3.0 | 11.7 | 3.0 |
| 1000 pairs `a[rows, cols]` | 0.043 | 0.005 | 8.3 | 0.069 | 0.005 |
| 2 elements of a flat million | 0.007 | 0.001 | 6.1 | 0.007 | 0.001 |

- **The aim for reading is met,** for the third case only just: it measured 3.0 in every run.
- **Small selections** take 6 to 8 times as long as in numpy, but only microseconds.
- **Existing indexing** is 0 to 4% slower than on `dev` (the limit was 5%). The first version was
  up to 12% slower.

## Test results

- `cargo test --workspace`: 513 passed (497 before). clippy: the 6 old warnings. Formatting is
  clean for the binding and `nd/`.
- `uv run pytest`: 732 passed (700 before). The wheel passes all 732 with numpy 1.23.2, 2.0.2
  and 2.5.5.
- 6000 random keys for reading and 6000 for assigning agree with numpy.
- Eight mistakes put into the code on purpose: the tests caught five. Two showed real gaps in the
  tests, which are closed. The last one can't change any result.
- **Changed test:** `test_bad_index_raises_index_error` no longer lists six keys that now work:
  `None`, `(0, None)`, `[0, 1]`, `np.array(0)`, `np.array([0, 1])` and
  `np.zeros((3, 4), dtype=bool)`.

## What was learned

- **`a[a == 0]` can take many elements:** all that could be 0, not only those that are.
- **Differences from numpy** besides a single bool, copies and 8 dimensions:
  - With a mask, a value with extra axes of length 1 in front is accepted, where numpy
    raises.
  - One element, as in `a[np.array(1), 0]`, takes no array with axes. numpy 1.23 allows length 1.
- **`write` must find the data unshared.** A temporary reference in the same statement made each
  assignment copy the whole array, 20 times slower for 1000 pairs.

## Next steps

`dot` and `@`, then pickling and `copy`. Both are in `backlog.md`.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

- `jef_flint.flint_array` supports numpy's masks, integer arrays and `None` as an index, for
  reading and assigning. In Rust, there is `select` and `select_mask`.
