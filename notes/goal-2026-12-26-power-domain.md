# Goal: powers of intervals that reach zero or below

**Status: approved by jef on 2026-12-26.**
Base branch: `dev`. Slug: `power-domain`. Spend cap: **$15**.

Read `AGENTS.md`, `notes/elementary-functions.md` (above all "Still open"),
`powf` in `crates/jef-flint/src/math.rs`, `math_survey.rs` and `survey/check.py`
first.

## The goal

`x ** y`, which is `powf` in the core, gives NaN only if no part of its input has
a real answer:

```python
>>> flint(-2) ** 2.0 == 4          # today NaN
True
>>> flint(0.0) ** 0.5 == 0         # today NaN
True
>>> flint(-2) ** (flint(0.1)*30) == -8      # today NaN
True
```

## The rule

jef's rule for functions with a limited domain is to cut the input to the part
inside the domain. Here it applies to base and exponent together:

1. **Valid pairs.** `x**y` is a real number if
   - `x > 0`, or
   - `x = 0` and `y >= 0`, where `0**0` is 1 as in Python, or
   - `x < 0` and `y` is an integer.
2. **The result** is the smallest interval around `x**y` for all valid pairs in the
   two intervals, rounded outward as now. So if the true `x**y` exists, it is
   inside.
3. **A base of exactly `[0, 0]`** and an exponent interval that has negative values:
   - if the exponent contains a negative odd integer, the result is `[-inf, inf]`,
     like `1/flint(0)`. 1/x goes to both infinities around 0, and an exact 0
     doesn't say from which side it came.
   - otherwise 0 to a negative power counts as +inf, as it does today.
4. **No valid pair.** If the base contains 0, as in `[-2, 0] ** -0.5`, treat it as
   exactly 0, by rule 3. Otherwise the result is NaN.
5. **NaN** in a bound of either argument gives NaN, as now.
6. **The sign.** A bound isn't rounded across 0 if all the exact results are on one
   side of it. So `flint(0) ** 0.5` starts at 0 and not at -5e-324, as `sqrt` does.

No exponent is a special case: a float exponent stays an interval, and `-2` to an
interval around 2 is 4 because 2 is the only integer in it.

### Expected results

Before rounding outward. "big" is the largest float. Intervals are exact bounds,
and `2.0` is the interval that `flint(2.0)` gives.

| base | exponent | result | today |
|---|---|---|---|
| `[-3, -2]` | 2.0 | `[4, 9]` | NaN |
| `[-3, -2]` | 3.0 | `[-27, -8]` | NaN |
| `[-2, -2]` | `[2, 3]` | `[-8, 4]` | NaN |
| `[-2, -1]` | `[1, 3]` | `[-8, 4]` | NaN |
| `[-3, -2]` | `[0, 1]` | `[-3, 1]` | NaN |
| `[-3, -2]` | 0.5, or 1/3 | NaN | NaN |
| `[-1, 4]` | 0.5 | `[0, 2]` | NaN |
| `[-1, 4]` | 1.0 | `[-1, 4]` | NaN |
| `[-1, 4]` | 2.0 | `[0, 16]` | NaN |
| `[-1, 4]` | -1, or -1.0 | `[-inf, inf]` | `[-inf, inf]`, NaN |
| `[0, 4]` | -1, or -1.0 | `[1/4, inf]` | the same |
| `[-2, 0]` | -1, or -1.0 | `[-inf, -1/2]` | `[-inf, inf]`, NaN |
| `[-2, 0]` | 0.5 | `[0, 0]` | NaN |
| `[-2, 0]` | -0.5 | `[big, inf]` | NaN |
| `[0, 0]` | -1, -1.0, -3, or `[-1, 1]` | `[-inf, inf]` | `[big, inf]`; `[0, inf]` for the last |
| `[0, 0]` | -2, or -0.5 | `[big, inf]` | the same |
| `[0, 0]` | 0 | `[1, 1]` | the same |
| `[0, 0]` | 0.5 | `[0, 0]` | the same, but reaches below 0 |

## Decided by jef (2026-12-26)

- Cut both arguments to the valid pairs. This replaces the earlier leaning towards
  counting a whole-number float exponent as exact.
- Wide answers for wide exponents are fine: `flint(-2) ** [2, 3]` is `[-8, 4]`.
- `flint(0) ** -1` matches `1/flint(0)`, with the consequences in rule 3.
- `[0, 4] ** -1` stays `[1/4, inf]`, although `1/[0, 4]` is `[-inf, inf]`. Only 0
  itself is invalid there, and the rest is positive.

Following from these; approving this file approves them:

- `[-2, 0] ** -1` becomes `[-inf, -1/2]`, the mirror image of `[0, 2] ** -1`.
- Rule 4 for `[-2, 0] ** -0.5`, and rule 6.

## How

Guidance, not requirements:

- Split the base at 0. The part from 0 up is `power_corners`, as now. For the part
  below 0, only the integers in the exponent count. `|x|**n` is monotonic in `n`, so
  the smallest and largest even integer and the smallest and largest odd one are
  enough. The result is the interval around both parts.
- **Large exponents:** from 2**53 (f64) or 2**24 (f32) every float is an even
  integer, but an interval between two of them contains odd ones too. Infinite
  bounds stand for "too large for a float", so they also contain both.
- Keep the path for a base that is nowhere negative as short as it is.

## Constraints

- **Results stay the same, bit for bit,** for a base with `lb > 0`, for a base below
  0 with an exact integer exponent, and for NaN input. Elsewhere they change only as
  the rule says.
- Only `powf` and its helpers in `math.rs` change, for scalars and through them for
  every array type, `**` and `pow()` in Python. `math_lib.rs`, the version of `pxfm`
  and all other functions stay as they are.
- Two existing assertions in `test_powers_of_negative_numbers` contradict the rule
  and have to change: `[-1, 0] ** -3` is now `[-inf, -1]`, and `[-2, -1] ** [1, 3]`
  is now `[-8, 4]`. No other existing test is changed, except in the survey as below.
- No new dependency.
- Work in the worktree and push only the agent branch. Don't edit `.devcontainer/`
  or `.github/workflows/`.

**Out of scope:** `log` with a base that reaches 0 (`log(2, 0.0)` stays NaN and stays
in the backlog), tighter division, an integer-power function, and speed work.

If the rule turns out to contradict itself somewhere that matters, stop as `blocked`
and explain it.

## Definition of done

- Every row of the table is a test in the core, for f32 and f64, and the three
  examples at the top are tests in Python, for `flint` and `flint_array`.
- Tests of these properties, over many intervals of every kind, for f32 and f64:
  - **Containment:** for valid pairs inside the intervals, also with integer
    exponents and negative bases, the exact result is inside.
  - **NaN** comes out only if an input is NaN, or there is no valid pair and no 0 in
    the base.
  - **Tightness:** the bounds are within 2 ULP of the ends of the exact range,
    measured as in the survey.
  - **A narrower input gives a result inside that of a wider one.** The exceptions
    are the bases treated as exactly 0 by rules 3 and 4.
  - `a ** 0.5` overlaps `sqrt(a)`, `a ** 1.0` overlaps `a`, and `a ** -1` overlaps
    `1/a`, and none is NaN where the other is not.
  - Exponents around 2**24, 2**53 and infinity with negative bases.
- **The survey knows the new rule.** `math_survey.rs` no longer skips NaN for powers
  of negative numbers, and its samples include exponents with integers inside and
  bases that contain 0. `check.py` follows the rule by its own calculation, not by a
  copy of the Rust code. The full survey, as `notes/elementary-functions.md`
  describes it, reports no failures.
- The results that must stay the same are compared, bit for bit, with those of `dev`
  on at least a million random inputs. The summary reports it.
- `cargo test --workspace` and `uv run pytest` pass. `cargo clippy --workspace` shows
  no more than the 6 baseline warnings, and `cargo fmt --check -p jef-flint-py` is
  clean.
- The summary gives the time of `powf` before and after, for positive and for
  negative bases. For positive bases it is at most 10% slower; if that can't be
  reached, the summary says why.
- Documents are updated:
  - `notes/elementary-functions.md`: the rule under "What the functions promise",
    the reasons for it, and "Still open" reduced to what is still open.
  - `notes/decisions.md`: a new decision with jef's choices above.
  - `backlog.md`: remove the entry on powers, keep `log(2, 0.0)`, and add to
    "Tighter division" that `1/flint(0)` has to stay `[-inf, inf]`, to match
    `flint(0) ** -1`.
  - `README.md`: replace the bullet that says these powers give NaN.
  - The doc comments of `powf`, `changelog.md`, and the status and test counts in
    `AGENTS.md`.
- The branch is pushed with a pull request to `dev`, not merged.
