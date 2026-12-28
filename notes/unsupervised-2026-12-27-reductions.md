# `sum` and the other reductions

Run of 2026-12-27 on `agent/2026-12-27-reductions`, from `goal-2026-12-27-reductions.md`.
**Status: done.**

- **`sum`, `prod`, `mean`, `min` and `max`** work on every `ND` type in Rust and on
  `flint_array`, over all elements or along axes. `np.sum(a)` and the like work too.
- **`sum` of a million exact numbers is 2 ULP wide** and contains the exact sum. Adding
  them with `+` gives 1.3 million ULP.
- **`notes/summation.md` explains how that is possible,** with an example to follow by
  hand, the argument step by step, and where it stops working.

## What to know

- **Short axes are slow.** `sum` of `(333333, 3)` takes 12 ms along axis 0 and 22 ms along
  axis 1, against 3 ms for all elements at once. numpy takes 5 and 6 ms. The goal set no limit
  for this case.
- **The argument in the goal needed no correction.** One part of the code rests on a test
  and not on a proof: when the error calculation overflows, the error is always NaN and
  never infinite. That holds for all 260 million pairs of large half precision floats.
- **`mean` differs from numpy in one odd case:** for an array without dimensions, numpy's `sum`
  accepts axis 0, but its `mean` raises. Ours accepts it in all five, as the goal says.
- **`min` and `max` raise for `(0, 0)` along axis 1,** as in numpy, although the result
  would be empty.

## What was done

- **Core:** the new file `nd/reduce.rs`, with methods like `sum()` and
  `sum_axes(&[usize])`, and `Shape::reduced` for the shape of the result.
- **A view gives the same bits as its copy,** because only the shape decides the order
  in which elements are added up.
- **The tests compare with exact sums,** in Rust with a small exact adder, and in Python with
  `Fraction`.
- **Breaking the code on purpose** showed that no test noticed if the errors were not
  rounded down. There is now a test made for it. Leaving out the errors or the fallback
  for overflow makes tests fail as well.
- No existing test or result changed. No new dependency.

## Speed

From Python, best of 5, in microseconds:

| | `a + a` | `sum` | `prod` | `mean` | `min`, `max` |
|---|---|---|---|---|---|
| 10 elements | 0.37 | 0.27 | 0.29 | 0.30 | 0.24 |
| 1000 elements | 2.9 | 3.4 | 4.2 | 3.5 | 1.3 |
| 1 million elements | 11,200 | 3,030 | 6,500 | 3,050 | 1,170 |

`sum` of `(1000, 1000)` takes 3.7 ms along axis 0 and 3.3 ms along axis 1. That is 1.2 and 1.1
times the whole sum, where the goal allows 2.

## Test results

- `cargo test --workspace`: 497 passed (468 before).
- `uv run pytest`: 700 passed (674 before).
- The wheel passes the same tests with numpy 1.23.2 (Python 3.11), 2.0.2 (3.12) and
  2.5.5 (3.14).
- `cargo clippy --workspace`: the 6 baseline warnings. `cargo fmt --check -p jef-flint-py`:
  clean.

## Next steps

- Review and merge the PR.
- Then indexing with masks and integer arrays, or `dot` and `@`. `dot` can use the same
  method, with a fused multiply-add for the errors of the products.

## Spend

Not metered: Claude Code runs on jef's plan, which `spend.py` doesn't measure.

## For the catalog

- jef-flint has `sum`, `prod`, `mean`, `min` and `max`, also through `np.sum` and the like.
- A technique that could be useful elsewhere: error-tracked summation with directed
  rounding of the errors gives a guaranteed interval 2 ULP wide, faster than adding
  intervals one by one (`notes/summation.md`).
