# Unsupervised run: elementary functions that contain the exact answer (2026-12-26)

**Status: done.** Every condition in the goal
(`notes/goal-2026-12-26-elementary.md`) is met. Every function in `math.rs` now
returns an interval that contains the exact answer, as far as a large survey can
show. Rules, tables and method: `notes/elementary-functions.md`.

## What was done

- **The survey:** `math_survey.rs` compares every function with CORE-MATH, and
  `survey/check.py` compares a sample with mpmath. A small part runs with the
  normal tests.
- **Logic errors fixed** in `sin`, `cos`, `tan`, `powf`, `log`, `atan2`, `asin`,
  `acos`, and for infinite bounds. Each has a test that fails on the old code.
- **`pxfm` 0.2.4 replaces the platform's library,** pinned to that version. The
  results are still widened by 1 ULP; no function needed more.
- The `no_std` remark is in `crates/jef-flint/notes.md`.

## Results

| | Before | After |
|---|---|---|
| Sample checked with mpmath, 728,000 results | 15,133 failed | 0 failed |
| Worst library error in that sample | 3.3e8 ULP (`atanh` near -1) | 0.50 ULP |

The new code also had no miss in:

- 10 million random points and up to 2.5 million intervals for each function and
  type
- 6.1 million of the hardest known f64 cases
- every finite f32, for the 22 one-argument functions

**Speed:** about the same, 1.05 times the old time for f64 and 0.94 for f32 on
average. The slowest changes are f32 `hypot` (2.1), `powf` (1.6 to 2.0) and `cos`
(1.7 to 1.9). `tanh`, `sinh` and `asinh` became faster.

## Test results

- `cargo test --workspace`: 367 passed (351 before), in about a second. 7 ignored
  tests are the full survey.
- `uv run pytest`: 455 passed. The wheel passed them too, on Python 3.12 with
  numpy 2.5.5.
- `cargo clippy --workspace`: the 6 baseline warnings. New files are fmt-clean.

## Please check in review

- **Three assertions changed,** as the goal expected: two in `test_asin` and one
  in `test_acos`. They wanted exactly the float π/2 or π, which is below the exact
  value. They now want the next float, which is stricter than the containment
  check that the goal suggested.
- **A lower bound of `inf` now gives lower results.** For example, the square root
  of `[inf, inf]` starts at 1.3e154, the root of the largest float, and not at the
  largest float itself. This follows from "infinity means too large for a float".
- **`cargo test` now needs a C compiler,** for CORE-MATH. The library and the wheel
  don't.

## What was not tested

- **Other platforms** than x86-64 Linux. The part of `pxfm` for processors without
  FMA was tested, in a modified copy, against the hardest cases.
- **All f64 inputs.** That is impossible, so for f64 this is strong evidence and
  not a proof.

## What was learned

- **`pxfm` is not perfectly rounded,** against what my first comparison suggested.
  CORE-MATH's hardest cases showed it for five functions, and the run over every
  f32 for five more, on 11 inputs. The errors are barely over half a ULP, so 1 ULP
  of widening covers them. mpmath checked each such case.
- **Some of the old errors were Rust's and not glibc's.** Rust has its own `asinh`,
  `acosh` and `atanh`. The goal's figure of 2.9 ULP for `cbrt` came from Python;
  Rust's `cbrt` was fine.

## Next steps

1. Review and merge this PR.
2. Choose the next work from `backlog.md`: these functions in Python, or
   broadcasting.
3. Before a release: put `pxfm`'s licence text into the wheels, and run the tests on
   Windows, macOS and ARM.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- jef-flint's elementary functions contain the exact answer in a survey that covers
  every f32 and the hardest known f64 cases. They use the pure-Rust library `pxfm`.
- For checking a math library: CORE-MATH's lists of worst cases found what millions
  of random points did not.
