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
  domain. An input partly outside gives the range over the part inside.
- **An infinite bound** stands for numbers too large for a float, as in decision
  12. So `sin` of `[1, inf]` is `[-1, 1]`, and the logarithm of `[inf, inf]`
  starts at 709 and not at infinity.
- **`[-inf, inf]`** is the answer of `tan` across a pole, of `log` if 1 is inside
  the base, and of a negative odd power of an interval with numbers on both sides of
  0. It also stands for "no information": see "Powers" and "`log` with a base" below.
- **`atan2` across the cut** at ±π gives one interval that runs past π. Its
  angles are right modulo 2π. Reaching the cut from below is enough: `y =
  [-1, 0]` with `x = [-2, -1]` gives `[π, 5π/4]`.

## Powers

**The rule** (decision 15): cut base and exponent together to the pairs for which
`x^y` is a real number, and give the interval around their results. These pairs are:

- `x > 0`, with any `y`
- `x = 0`, with `y >= 0`, where `0^0` is 1 as in Python
- `x < 0`, with an integer `y`

Without any such pair the result is `[-inf, inf]` if the base reaches 0, and otherwise
NaN (decision 16).

| Base | Exponent | Result |
|---|---|---|
| -2 | the float 2.0 | 4 |
| -2 | `[2, 3]` | `[-8, 4]` |
| -2 | 0.5 | NaN |
| `[-1, 4]` | 0.5 | `[0, 2]`, like `sqrt` |
| `[0, 4]` | -1 | `[1/4, inf]` |
| `[-2, 0]` | -1 | `[-inf, -1/2]` |

**Why:**

- **It is the rule of the other functions,** applied to two arguments. If the true
  `x^y` exists, it is in the result.
- **Whole-number floats need no special case.** An interval around 2 has 2 as its
  only integer. That also works for a computed exponent, such as `flint(0.1) * 30`.
- **The price** is a wide answer for a wide exponent, where it was NaN before.

**0 to a negative power** doesn't exist:

- **A base of exactly 0** gives `[-inf, inf]` for negative exponents, like
  `1 / flint(0)`. If the exponent also has values from 0 up, only those count:
  `flint(0) ** [-1, 1]` is `[0, 1]`.
- **A base that only ends at 0** has other numbers, so it gives one infinity. This
  makes `[0, 4] ** -1` narrower than `[0, 0] ** -1`, although it is the wider base.
- **`[-2, 0] ** -0.5`** has no valid pair either, so it is `[-inf, inf]`.

**The sign is kept:** no bound is rounded across 0, as `sqrt` does it, and `0^y` is
exactly 0 for `y > 0`. Otherwise a second power could be NaN.

**One exception to the width of 2 ULP:** an odd integer from 2**53 on (2**24 for f32)
is not a float. If the exponent ends next to one and the base is negative, a bound is
wider by up to a factor `|x|`. Such a base is close to -1, or the result is 0 or infinite anyway.

## `log` with a base

`log(x, base)` is `ln(x) / ln(base)`, for `base > 0` without 1. The base is cut to those
numbers (decision 16):

| x | Base | Result |
|---|---|---|
| 2 | the float 0.0 | `[-0.00093, 0]` |
| 2 | `[0, 1/2]` | `[-1, 0]` |
| 2 | `[1, 4]` | `[1/2, inf]` |
| 2 | `[1/2, 1]` | `[-inf, -1]` |
| 2 | 1 inside, such as the float 1.0 | `[-inf, inf]` |
| 2 | exactly 0 or 1 | `[-inf, inf]`, no information |
| 1 | any with a valid number | 0 |

- **It doesn't divide the rounded logarithms** if the base touches 0 or 1. `ln(1)` is
  rounded to both sides of 0, which would hide that the base only touches 1. Those cases
  keep the sign of each logarithm.
- **Other bases keep the old way,** and all their bits. There `log(1, base)` and
  `log(0, base)` are a little wider than they have to be; see the end of
  `notes/arithmetic.md`.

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

The survey of 2026-12-26 for the new rule of powers was a full one again, with 0
misses. It checked `powf` for 1 million boxes more closely than before: an exponent
is also tried at the integers in it, and NaN is no longer skipped. A normal test also
compares 100,000 powers of each float type with the definition of the rule.

What this does not show:

- **It is not a proof for f64.** There are too many inputs to try them all. An
  error over 1 ULP would have to hide from the random points and from the known
  hardest cases.
- **The full survey was only run on x86-64 Linux.** The small sample in the normal
  tests also passes on ARM Linux, macOS and Windows; CI runs it there.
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
