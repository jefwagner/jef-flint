# Do the elementary functions contain the exact answer?

Surveyed on 2026-12-26, on x86-64 Linux with glibc 2.39. In short: before this
work they did not, and now no survey finds a miss, for f32 or f64.

What changed is in `math.rs` and `math_lib.rs`:

- **The library is `pxfm`,** pure Rust, instead of the platform's. The results
  are still rounded outward by 1 ULP.
- **The logic errors below are fixed,** each with a regression test.

## What the functions promise

- **Containment:** the result holds the exact answer for every number in the
  input intervals.
- **Width:** each bound is within 2 ULP of the end of the exact range. `log` is
  the exception, as a quotient of two rounded logarithms: its bounds were within
  7 ULP, and within 3 for half the points. `log(1, base)` is an interval around
  0, at most about 1e-38 wide on each side for f32.
- **NaN** comes only from a NaN bound or from an input entirely outside the
  domain. An input partly outside gives the range over the part inside. Two
  exceptions give NaN: a base of `log` with a bound at or below 0, and negative
  numbers to a power that isn't a single integer.
- **An infinite bound** stands for numbers too large for a float, as in decision
  12. So `sin` of `[1, inf]` is `[-1, 1]`, and the logarithm of `[inf, inf]`
  starts at 709 and not at infinity.
- **`[-inf, inf]`** is the answer of `tan` across a pole, of `log` if the base
  contains 1 or for inf/inf, and of a negative odd power of an interval that has
  negative numbers and contains 0.
- **`atan2` across the cut** at ±π gives one interval that runs past π. Its
  angles are right modulo 2π. Reaching the cut from below is enough: `y =
  [-1, 0]` with `x = [-2, -1]` gives `[π, 5π/4]`.

## Still open: `**` at the edge of its domain

These two follow from the rules above, and are not what a user expects:

- `flint(-2) ** 2.0` is NaN: the float 2.0 becomes an interval around 2, which is
  no longer a whole number. `flint(-2) ** 2` is about 4.
- `flint(0.0) ** 0.5` is NaN: the float 0.0 becomes an interval that reaches just
  below zero, where fractional powers don't exist. `flint(0.0).sqrt()` is about 0.

jef leans towards yes on both of these, but has not decided (2026-12-26):

- Count a whole-number float exponent as exact, only when it is an exponent.
- Use only the part of the base from 0 up for fractional powers, as `sqrt` does.

They get a run of their own, which should look from two sides: what someone who
comes from real analysis expects of these functions, and the present rule that an
interval across the edge of a function's domain is cut to the part inside.

Related cases, seen on 2026-12-26 and also undecided:

- `flint(0) ** 0.5` is `[-5e-324, 5e-324]`. It holds the exact answer, but it reaches
  below zero, so `(flint(0) ** 0.5) ** 0.5` is NaN.
- `[-1, 4] ** 0.5` and `flint(0.0) ** flint(0.0)` are NaN too.
- `flint(0) ** -1` is `[1.8e308, inf]`, but `1 / flint(0)` is `[-inf, inf]`.
- `log(2, 0.0)` is NaN, because the base reaches just below zero. Bases are not cut
  to the part above zero.

## Logic errors that were fixed

- **`sin`:** `[0, 5]` missed -1, because the minimum after a maximum was never
  looked for.
- **`sin` and `cos` of large arguments:** the periods were counted inexactly, so
  extremes were missed, or found where there were none. Now the slopes at both
  ends and the width decide, which works for any size.
- **`sin`, `cos` and `tan` of an infinite bound** gave NaN.
- **`tan` across a pole** gave `[inf, -inf]`. A width that rounds to just under
  π slipped through as well.
- **`powf` of negative numbers:** `[-1, 1]` squared missed 0, `[-1, 1]**-1`
  missed nearly everything, and `[-2, -1]**[1, 3]` gave a number where most
  powers don't exist.
- **`log`** with 1 inside the base's interval.
- **`atan2`** with y reaching 0 from below, or with the origin on the edge of the
  box.
- **`asin`, `acos` and `atan2`** returned π/2 or π as the nearest float. In f64
  that is below the exact value.
- **A lower bound of `inf`** gave results that were too high, for example in
  `sqrt`, `cbrt` and the logarithms.

## Accuracy before and after

From `check.py`: 10,000 points and 4,000 intervals for each function and type.
"Error" is the worst error of the library at a point, in ULP; more than 1 is too
much. "Failed" counts points and intervals that missed a part of the exact range
or were too wide.

| Function | f64 error | f64 failed | f32 error | f32 failed |
|---|---|---|---|---|
| `sqrt` | 0.50 | 35 | 0.50 | 34 |
| `cbrt` | 0.50 | 64 | 0.50 | 63 |
| `exp`, `exp2` | 0.50 | 0 | 0.50 | 0 |
| `exp_m1` | 0.74 | 0 | 0.74 | 0 |
| `ln` | 0.50 | 28 | 0.65 | 28 |
| `log2` | 0.50 | 32 | 0.75 | 33 |
| `log10` | **1.52** | 73 | **1.59** | 98 |
| `ln_1p` | 0.74 | 37 | 0.73 | 37 |
| `sinh` | **1.56** | 109 | **1.68** | 104 |
| `cosh` | 0.99 | 0 | **1.37** | 3 |
| `tanh` | **1.85** | 413 | **1.89** | 416 |
| `asinh` | **1.38** | 100 | **1.30** | 93 |
| `acosh` | **1.30** | 44 | **1.41** | 39 |
| `atanh` | **3.3e8** | 738 | **3.6e5** | 796 |
| `sin` | 0.51 | 743 | 0.55 | 974 |
| `cos` | 0.51 | 160 | 0.55 | 185 |
| `tan` | 0.53 | 2392 | 0.76 | 2454 |
| `asin` | 0.51 | 1070 | 0.75 | 0 |
| `acos` | 0.50 | 379 | 0.74 | 0 |
| `atan` | 0.51 | 0 | 0.77 | 0 |
| `powf` | 0.50 | 371 | 0.50 | 373 |
| `hypot` | 0.53 | 0 | 0.50 | 0 |
| `atan2` | 0.51 | 273 | **1.19** | 151 |
| `log` | 2.15 | 1005 | 2.00 | 1186 |

**After: 0 failed for every function, and a worst error of 0.50 ULP.**

- `asinh`, `acosh` and `atanh` came from Rust's standard library and not from
  glibc. Its `atanh` loses its accuracy close to -1:
  `atanh(-0.9999999999055759)` was off in the eighth digit.
- `cbrt` was accurate here, against the 2.9 ULP that Python shows on the same
  machine, so Rust apparently doesn't use glibc's.

## The full survey of the new code

| Part | Size | Misses |
|---|---|---|
| Random points | 10 million for each function and type | 0 |
| Random intervals | 2.5 million, or 0.5 million boxes for two arguments | 0 |
| CORE-MATH's hardest f64 cases | 6.1 million arguments, 23 functions | 0 |
| The same for f32 `powf`, `hypot`, `atan2` | 136,000 pairs | 0 |
| Every finite f32 | 4.3 billion for each of 22 functions | 0 |

- **`pxfm` is not perfectly rounded.** In the hardest cases, `cbrt`, `sin`, `cos`,
  `powf` and f32 `hypot` sometimes take the other neighbour. So do f32 `exp`,
  `exp2`, `exp_m1`, `asinh` and `acosh`, for 11 inputs in all. The error is then
  still 0.50 ULP to two digits. There the reference lies right on a bound, so
  CORE-MATH alone can't tell whether the exact answer is inside. The survey calls
  these results unsure, and mpmath decided each of them: all were good.
- **Processors without FMA** use other code in `pxfm`, with a few other results in
  the last bit. The hardest cases passed there too, in a copy of the crate with
  the detection switched off.

What this does not show:

- **It is not a proof for f64.** There are too many inputs to try them all. An
  error over 1 ULP would have to hide from the random points and from the known
  hardest cases.
- **Only x86-64 Linux was tested.** `pxfm` doesn't use the platform's math
  library, so other systems should agree, but nobody has checked.
- **`log`** was compared with a reference that is itself rounded, and exactly only
  in the sample for mpmath.

## Speed

New time divided by old, for a million intervals with two different bounds, in
blocks of 100:

| Function | f64 | f32 |
|---|---|---|
| `sqrt` | 0.96 | 0.93 |
| `cbrt` | 0.59 | 1.09 |
| `exp` | 1.12 | 1.81 |
| `exp2` | 1.58 | 1.88 |
| `exp_m1` | 1.13 | 0.68 |
| `ln` | 1.04 | 1.26 |
| `log2` | 1.20 | 1.12 |
| `log10` | 0.70 | 0.64 |
| `ln_1p` | 1.10 | 0.86 |
| `sinh` | 0.67 | 0.43 |
| `cosh` | 1.08 | 0.78 |
| `tanh` | 0.81 | 0.34 |
| `asinh` | 0.74 | 0.49 |
| `acosh` | 0.81 | 0.65 |
| `atanh` | 0.79 | 0.55 |
| `sin` | 1.71 | 1.56 |
| `cos` | 1.89 | 1.68 |
| `tan` | 1.18 | 0.64 |
| `asin` | 1.19 | 0.98 |
| `acos` | 1.33 | 0.89 |
| `atan` | 1.01 | 0.73 |
| `powf` | 1.64 | 1.96 |
| `hypot` | 1.04 | 2.09 |
| `atan2` | 0.86 | 0.89 |
| `log` | 1.31 | 1.43 |
| **Geometric mean** | **1.05** | **0.94** |

- `sin` and `cos` need both functions at both ends, to find the extremes.
- Single flints gave nearly the same ratios.
- The arrays are plain loops over the scalar functions, as before. SLEEF has SIMD
  versions, but promises 1 ULP, which leaves no room for more error, and in a
  quick test was clearly faster than glibc only with AVX2.

## Repeating it

Do this before changing the version of `pxfm` or anything in `math.rs`. The
normal tests contain a small sample of it, which takes under a second. They need a
C compiler, for CORE-MATH.

```sh
mkdir -p target/survey/wc && export DUMP=$PWD/target/survey WORST_CASES=$PWD/target/survey/wc
# the hardest cases, 94 MB; f32 has files for only three functions
u=https://raw.githubusercontent.com/mockingbirdnest/core-math/HEAD/src
for f in acos acosh asin asinh atan atan2 atanh cbrt cos cosh exp exp2 expm1 \
         hypot log log10 log1p log2 pow sin sinh tan tanh; do
  curl -sfo $WORST_CASES/$f.wc $u/binary64/$f/$f.wc
done
for f in atan2 hypot pow; do
  curl -sfo $WORST_CASES/${f}f.wc $u/binary32/$f/${f}f.wc
done
# the survey: about 3 minutes, and 12 more for every f32
cargo test --release -p jef-flint --lib full_ -- --ignored --nocapture --test-threads=1
# the exact check: about a minute for each file
uv run --no-project --with mpmath --with gmpy2 --with numpy \
  python crates/jef-flint/survey/check.py $DUMP/*.txt
```

Both must report no failures. The first writes the unsure results to
`$DUMP/unsure-*.txt`, and the second decides them.
