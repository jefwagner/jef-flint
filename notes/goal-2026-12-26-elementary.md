# Goal: elementary functions that contain the exact answer

**Status: approved by jef on 2026-12-26.**
Base branch: `dev`. Slug: `elementary`. Spend cap: **$15**.

Read `AGENTS.md`, `notes/decisions.md` and `crates/jef-flint/src/math.rs`
first.

## The goal

Every function in `crates/jef-flint/src/math.rs` returns an interval that
contains the exact result for every value in its input intervals, for `f32`
and `f64`, scalar and array. Today this fails in two ways: some functions have
logic errors, and all of them trust the platform's math library to be within
1 ULP, which it is not.

Three things make it true:

1. **A survey** of all the functions, for logic and for accuracy, written up in
   `notes/elementary-functions.md`.
2. **Fixes** for every logic error, each with a regression test.
3. **`pxfm`,** a pure-Rust math library, in place of the platform's. The
   functions keep rounding outward by 1 ULP.

The functions: `abs`, `sqrt`, `cbrt`, `powf`, `hypot`, `exp`, `exp2`,
`exp_m1`, `ln`, `log2`, `log10`, `ln_1p`, `log`, `sinh`, `cosh`, `tanh`,
`asinh`, `acosh`, `atanh`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
`atan2`. `abs` and `sqrt` need no library, but are part of the survey.

## What is known already (2026-12-26, x86-64, glibc 2.39)

Worst f64 errors in small random samples, in ULP: `cbrt` 2.9, `tanh` 1.9,
`atanh` 1.6, `asinh` 1.6, `log10` 1.5, `sinh` 1.5, `acosh` 1.4. The other
one-argument functions stayed below 1.

Logic errors, seen by running the code:

- `sin` of `[0, 5]` gives a lower bound of -0.959 and misses -1.
- `sin` of `[f64::MAX, inf]` has a NaN bound.
- `tan` of `[1, 2]` gives `[inf, -inf]`, which contains nothing.
- `powf`: `[-1, 1]` to the power 2 gives about `[1, 1]` and misses 0.
- `log`: 2 with a base of `[0.5, 2]` gives about `[-1, 1]`, but the values run
  to both infinities.
- `atan2` with `y = [-1, 0]` and a negative `x` gives reversed bounds.
- `asin`, `acos` and `atan2` return π or π/2 without rounding outward.

Suspected from reading: `sin` and `cos` of large arguments, where the period
count is inexact, and `tan` of an interval just under π wide.

`jefwagner/flint` has a survey of the same functions in C, with worst errors
per platform and a method worth copying:
<https://github.com/jefwagner/flint/blob/HEAD/notes/elementary-functions.md>

`pxfm` 0.2.4 against CORE-MATH, a correctly rounded C library:

- f64: no difference in 400,000 points for each of 20 one-argument functions,
  or in 1 to 3 million for `pow`, `atan2` and `hypot`.
- f32, every 13th input: only `asinhf` and `acoshf` differed, on one input
  each, by 1 ULP. So `pxfm` is not perfectly rounded, but 1 ULP of widening
  covers an error that small.
- Speed: 0.55 to 1.95 times glibc's time per call, 1.1 on average.

## Decisions

Decided by jef:

- **`pxfm` is a runtime dependency.** Pin it to an exact version (`=0.2.4`), so
  that a new version is surveyed before it is used.
- **`no_std`:** record in `crates/jef-flint/notes.md` that any future `no_std`
  version has to deal with the `pxfm` dependency at that time.
- **`tan` across a pole returns `[-inf, inf]`.**
- **`atan2` across the ±π cut stays one interval,** which runs past π.

Following from these. Approving this file approves them:

- **`log` with a base interval that contains 1,** also as a bound, returns
  `[-inf, inf]`.
- **NaN means only** a NaN input, or an input entirely outside the function's
  domain. An input partly outside gives the range over the part inside, as
  `sqrt` and `ln` do now. The exceptions, as now: `log` with a base bound at or
  below 0, and the negative bases of `powf` below.
- **An infinite bound stands for arbitrarily large finite values.** So `sin`
  and `cos` with an infinite bound return `[-1, 1]`, and `tan` returns
  `[-inf, inf]`. An indeterminate form such as `log(inf, inf)` returns
  `[-inf, inf]`, as `flint(1)/0*0` does.
- **`powf` with a base that is nowhere negative** takes the four corners.
- **`powf` with a base that has negative values:**
  - If the exponent is a single integer, the result is the range of that
    integer power. An even power of an interval across 0 has its minimum at 0.
  - A negative odd power of a base that contains 0 returns `[-inf, inf]`. A
    negative even power has an upper bound of `inf`.
  - Any other exponent returns NaN, also when its bounds happen to be integers.
- **`atan2`** covers the angles of every point in the box except the origin:
  - `y.lb < 0 <= y.ub` with `x.lb < 0` and `x.ub <= 0` touches or crosses the
    cut, and gives one interval past π: `y = [-1, 0]`, `x = [-2, -1]` gives about
    `[π, 5π/4]`. Angles are then right modulo 2π.
  - `y.lb < 0 <= y.ub` with `x.lb < 0 < x.ub` gives the full circle,
    `[-π, π]`, rounded outward.
  - `atan2(0, 0)` for two exact zeros keeps giving an interval around 0.

## Tightness

Containment must not be bought with needlessly wide results:

- For an exact input, each bound is at most 2 ULP from the exact result.
- For an interval, each bound is at most 2 ULP from the end of the true range.
- Exceptions: the `[-inf, inf]` cases above, and `log`, which is a quotient of
  two rounded logarithms. State its measured width in the notes.
- Overflow is no exception: the bound is then the largest finite number or
  infinity, as now.

If a function can't meet this with 1 ULP of widening, widen that function by
what it needs, and say so in the notes and the summary.

## How

Guidance, not requirements:

- **Order:** write the survey and run it on the old code first, so that its
  failures are on record. Then fix the logic, then switch the library, then
  survey again.
- **Finding extrema without counting periods:** the sign of `cos` at both ends
  tells whether `sin` has turned in between, once the width is known to be
  below or above π and 2π. This works for large arguments too. Near a width of
  exactly π or 2π, choose the wider answer.
- **Dispatch:** the methods are generic over `T: Float`, so they need a small
  trait, implemented for `f32` and `f64`, that calls `f_sin` or `f_sinf`. The
  extra trait bound on the public methods is accepted.
- **`log`** can be the interval quotient of two `ln` results.

## The survey

- **Logic:** many random intervals per function, with a fixed seed, plus
  chosen ones: across extrema, poles and domain edges; bounds at 0, -0, 1 and
  -1; huge, subnormal and infinite bounds; widths near π and 2π. Compare with
  the exact range, and with points inside each interval.
- **Accuracy, f64:** at least a million points per function over its whole
  domain, plus the published worst cases for correct rounding that you can
  find.
- **Accuracy, f32:** all 2^32 inputs of every one-argument function. This took
  about 15 seconds per function at the rate measured on 12 threads.
- **Reference:** CORE-MATH for volume. Check a sample of at least 10,000 points
  per function with mpmath too, because `pxfm` and CORE-MATH may share
  algorithms and so share mistakes.
- **In the test suite:** a smaller, seeded version of the survey for every
  function, which adds at most about 10 seconds to `cargo test`. The `core-math`
  crate may be a dev-dependency; it needs a C compiler, which the container
  has. The full survey stays runnable, for example as ignored tests or an
  example, with its command in the notes.

## Constraints

- No new runtime dependency except `pxfm`. No C code in the built library or
  the wheel.
- `+ - * /`, comparison, conversion and everything in Python keep their
  results.
- Existing tests stay, except where one pins a wrong result. Three are known:
  in `test_asin` the two that expect ±`FRAC_PI_2`, and in `test_acos` the one
  that expects `PI`. Change those to check containment. List every changed
  assertion in the summary.
- Don't reformat or clean up code this work doesn't touch.
- Work in the worktree and push only the agent branch. Don't edit
  `.devcontainer/` or `.github/workflows/`.

**Out of scope:** Python access to these functions, methods for the `ND`
types, SIMD versions, `erf` and `erfc`, new functions, tighter division, a
`no_std` build, CI and releases.

## Definition of done

- The full survey finds no miss for any function, in f32 and f64, and its
  results before and after are in `notes/elementary-functions.md`, with the
  worst error per function, the method and the command to repeat it.
- Every logic error above, and every one the survey finds, has a regression
  test that fails on the old code.
- The tightness rules hold and are tested.
- Array versions give exactly the scalar results, for every function.
- No elementary function in `math.rs` calls the platform's math library any
  more; `sqrt` and `abs` may use the standard library.
- `cargo test --workspace` and `uv run pytest` pass. `cargo clippy --workspace`
  shows no more than the 6 baseline warnings. New files are fmt-clean.
- One wheel builds, and passes the Python suite on Python 3.12 with numpy 2.
- A benchmark of old against new, scalar and for an array of a million
  elements, f32 and f64, is in the notes.
- Documents are updated:
  - `crates/jef-flint/README.md`: IEEE 754 requires correct rounding for
    `+ - * /` and `sqrt`, not for every function. Say what covers the others.
  - `crates/jef-flint/notes.md`: the `no_std` remark.
  - `AGENTS.md`: status, dependencies, test counts, and what to do before
    changing the `pxfm` version.
  - `backlog.md`: remove what is done; add that a released wheel must carry
    `pxfm`'s licence text (BSD-3-Clause or Apache-2.0).
  - `changelog.md`.
- The summary names what was not tested: other platforms than x86-64 Linux,
  and the f64 inputs that random sampling can't cover.
- The branch is pushed with a pull request to `dev`, not merged.

If time or money runs short, stop at a clean point in this order: survey,
logic fixes, library. Each is useful by itself.
