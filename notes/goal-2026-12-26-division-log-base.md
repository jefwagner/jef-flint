# Goal: division at zero, the base of `log`, and one principle for both

**Status: approved by jef on 2026-12-26.**
Base branch: `dev`. Slug: `division-log-base`. Spend cap: **$15**.

Read `AGENTS.md`, `notes/elementary-functions.md` (above all "Powers"), decisions 12
to 15 in `notes/decisions.md`, the division in `crates/jef-flint/src/arith.rs`
(scalar `Div` and `SimdDiv`), and `log` and `powf` in `math.rs` first.

## The goal

Division, `log(x, base)` and `**` follow the same principle:

1. **Cut to what is valid.** The result is the smallest interval around the answers
   for all valid pairs in the two inputs, rounded outward as now.
2. **No valid pair, but an input reaches the edge** of the domain, as in `1/0`: the
   result is `[-inf, inf]`, "no information". It overlaps everything, so it can't
   contradict a law of arithmetic.
3. **Entirely outside the domain,** as in `sqrt(-1)`, or a NaN input: NaN.

Functions of one argument keep their limits at the edge: `log(0)` is still
`[-inf, -big]`, and `log1p(-1)` and `atanh(±1)` also stay as they are.

## The rules

**Division, `a / b`.** Valid: `b` is not 0.

- `b` exactly 0: `[-inf, inf]`, also for `0/0`.
- `a` exactly 0, and `b` not exactly 0: 0, also if 0 is inside `b`.
- 0 at one end of `b`: only the side that `b` has.
- 0 strictly inside `b`, and `a` not exactly 0: `[-inf, inf]`.

**`log(x, base)`.** Valid: `base > 0` and `base` not 1, and `x >= 0`, where `x = 0`
counts as the limit, as in `log(0)`.

- `x` entirely below 0, or `base` entirely below 0: NaN.
- No valid base left, which is a base of exactly 1, or one that ends at 0 from
  below, or exactly 0: `[-inf, inf]`.
- `x` exactly 1, with a valid base: 0.
- 1 strictly inside `base`: `[-inf, inf]`. 1 at one end: one side.

**Powers.** Only the case without a valid pair changes: exactly 0, or a base that
ends at 0 from below, to a power with no valid pair is `[-inf, inf]`. This replaces
the special rule for negative odd integers.

### Expected results

Before rounding outward. "big" is the largest float. Intervals and ints are exact
bounds; `0.0` and `1.0` are the intervals that `flint()` makes of them.

| Expression | Result | Today |
|---|---|---|
| `1 / [0, 4]` | `[1/4, inf]` | `[-inf, inf]` |
| `1 / [-2, 0]` | `[-inf, -1/2]` | `[-inf, inf]` |
| `[-3, -2] / [0, 4]` | `[-inf, -1/2]` | `[-inf, inf]` |
| `[0, 2] / [0, 4]` | `[0, inf]` | `[-inf, inf]` |
| `[-1, 2] / [0, 4]` | `[-inf, inf]` | the same |
| `1 / [-1, 4]`, `1 / 0`, `1 / 0.0`, `0 / 0` | `[-inf, inf]` | the same |
| `0 / [0, 4]`, `0 / [-1, 4]`, `0 / 0.0` | 0 | `[-inf, inf]` |
| `0.0 / 0` | `[-inf, inf]` | the same |
| `log(2, 0.0)` | about `[-0.00093, 0]` (f64) | NaN |
| `log(2, [0, 1/2])` | `[-1, 0]` | NaN |
| `log(2, [-1, 1/2])` | `[-1, 0]` | NaN |
| `log(2, [0, 1])` | `[-inf, 0]` | NaN |
| `log(2, [0, 4])` | `[-inf, inf]` | NaN |
| `log(2, 0)`, `log(2, [-2, 0])` | `[-inf, inf]` | NaN |
| `log(2, [-2, -1])` | NaN | the same |
| `log(2, [1, 4])` | `[1/2, inf]` | `[-inf, inf]` |
| `log(2, [1/2, 1])` | `[-inf, -1]` | `[-inf, inf]` |
| `log(2, 1)`, `log(2, 1.0)`, `log(1, 1)` | `[-inf, inf]` | the same |
| `log(1, [1/2, 4])`, `log(1, 1.0)` | 0 | `[-inf, inf]` |
| `log([1, 2], [1, 4])` | `[0, inf]` | `[-inf, inf]` |
| `log(0, [0, 1/2])` | `[big, inf]` | NaN |
| `log([0, 1/4], [0, 1/2])` | `[0, inf]` | NaN |
| `0 ** -1` | `[-inf, inf]` | the same |
| `0 ** -2`, `0 ** -0.5`, `[-2, 0] ** -0.5` | `[-inf, inf]` | `[big, inf]` |
| `0 ** [-1, 1]` | `[0, 1]` | `[-inf, inf]` |
| `0 ** [-0.5, 0.5]` | `[0, 1]` | `[0, inf]` |
| `[0, 4] ** -1`, `[-2, 0] ** -1` | `[1/4, inf]`, `[-inf, -1/2]` | the same |

## Decided by jef (2026-12-26)

- The principle above, including the changes to `flint(0) ** -2`.
- `flint(0) / b` is 0 if `b` contains any nonzero value.
- `log(2, flint(0))` is `[-inf, inf]`, so that `log(x, b) * log(b) == log(x)` holds.
- Tighter division may be slower. A prototype measured 6-7% for arrays, 3-5% for f64
  scalars, 24% for f32 scalars, and 1.9 times for f64 scalars when half of the divisors
  touch 0. This replaces the condition in decision 13.

Following from these; approving this file approves them:

- `0 ** [-1, 1]` is `[0, 1]`: valid pairs exist, so the invalid ones are left out, as
  in `0 / [-1, 4]`. It was `[-inf, inf]` by the rule for odd integers.
- `log(1, 1.0)` is 0, as `0 / 0.0` is.

## Constraints

- **Results stay the same, bit for bit:**
  - quotients whose divisor doesn't contain 0, and NaN inputs
  - `log(x, base)` for a base above 0 that doesn't contain 1, unless `x` contains 0
    or infinity and the base reaches infinity
  - powers, except for a base that is exactly 0 or ends at 0 from below
- So `0 / 2` is still ±5e-324, and a quotient may still be rounded across 0. The new
  results are rounded in the same way.
- Scalars, SIMD arrays, the remainder loops, and row- and column-wise division give the
  same bits.
- Only division, `log`, `powf` and their helpers change. `math_lib.rs`, the version of
  `pxfm`, multiplication (decision 14) and all other functions stay as they are.
- Existing tests change only where they contradict the table: divisors that contain 0,
  bases of `log` that touch or contain 0 or 1, and powers of 0. The summary lists them.
- No new dependency.
- Work in the worktree and push only the agent branch. Don't edit `.devcontainer/` or
  `.github/workflows/`.

**Out of scope:** broadcasting, `bool(flint(0))`, `atan2` across the cut, and rounding
of quotients across 0.

If the rules contradict each other somewhere that matters, stop as `blocked` and
explain it.

## How

Guidance, not requirements:

- **Division:** if the lower bound 0 is made `+0` and the upper bound 0 is made `-0`,
  the corner quotients come out right by themselves, and `min` and `max` drop the
  NaN of 0/0. Only the two `[-inf, inf]` cases need a mask.
- **`log`** can't divide the rounded logarithms: `ln(1)` is rounded to both sides of
  0, which hides that the base only touches 1. Keep the sign of each logarithm in the
  new cases, and leave the old path for the others.

## Definition of done

- Every row of the table is a test in the core, for f32 and f64, and the most
  important ones in Python, for `flint` and `flint_array`.
- Tests over many intervals of every kind, for f32 and f64, for division, `log` and
  powers:
  - **The definition:** the results match an enumeration of the valid pairs that
    shares no code with the implementation, within 2 ULP, or for `log` the width that
    `notes/elementary-functions.md` allows.
  - **A narrower input gives a result inside that of a wider one,** except where the
    narrower one has no valid pair.
  - **Arrays give the scalar's bits.**
- **The laws of arithmetic are tests.** With `==`, over 0, 0.0, intervals that touch or
  cross 0, and infinity: `(a/b)*b == a`, `(a*b)/b == a`, `a/b == a*(1/b)`,
  `(a+b)/c == a/c + b/c`, `(a*c)/(b*c) == a/b`, `a/a == 1`, associativity and
  distributivity, `a**-2 * a**2 == 1`, `a**-2 == 1/a**2`, and
  `log(x, b) * log(b) == log(x)`. Where a law fails because no real answer exists, as
  for `sqrt(a)**2 == a` with a negative `a`, the test names the case.
- The survey and `check.py` know the new rule of `log`, by a calculation of their own.
  Wrong answers that are made up for `check.py` are caught. The full survey, as
  `notes/elementary-functions.md` describes it, reports no failures.
- The results that must stay the same are compared, bit for bit, with those of `dev` on
  at least a million random inputs for each of division, `log` and powers.
- `cargo test --workspace` and `uv run pytest` pass. `cargo clippy --workspace` shows no
  more than the 6 baseline warnings, and `cargo fmt --check -p jef-flint-py` is clean.
- **Speed** before and after is in the summary: division for arrays and scalars, with
  and without zeros in the divisor, and `log`. Without zeros, arrays and f64 scalars
  are at most 10% slower, and f32 scalars at most 25%. If that can't be reached, the
  summary says why.
- Documents are updated:
  - `notes/arithmetic.md` is new: which laws hold with `==` and why, and where they
    break down: `==` and `<=` aren't transitive, nothing can be cancelled, `a - a` is
    not exactly 0, no real answer gives NaN, `atan2` across the cut, and
    `flint(0) / flint(0.0)` is 0 and not 1.
  - `notes/decisions.md`: a new decision with the principle. 13 and 15 point to it.
  - `notes/elementary-functions.md`: `log`, "Powers", and "Still open".
  - `notes/first-binding.md`, `backlog.md`, `changelog.md`, the doc comments, and the
    status and test counts in `AGENTS.md`.
  - `README.md`: one or two lines on what `==` guarantees, with a link to the note.
- The branch is pushed with a pull request to `dev`, not merged.
