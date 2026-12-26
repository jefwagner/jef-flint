# One rule for division, `log` and powers

Run of 2026-12-26 on `agent/2026-12-26-division-log-base`, from
`goal-2026-12-26-division-log-base.md`. **Status: done.**

`1 / [0, 4]` is now `[1/4, inf]`, `flint(0) / 0.0` is 0, and `log(2, 0.0)` is just below
0 instead of NaN. The laws of arithmetic hold with `==`, also around 0, and are tested.

## Please check: where the goal disagreed with itself

The goal asked for both of these, and for `log` around an exact 0 or 1 they conflict:

- Logs whose base doesn't touch 0 or 1 keep every bit.
- A narrower input gives a result inside that of a wider one.

**I kept the bits.** `log(1, base)` was already an interval around 0 of up to ±2e-308. For
a base that touches 1 it is now ±5e-324, so the narrower base can give the slightly wider
answer. `log(0, base)` is infinite, and its finite bound is the largest float for a base
that touches 0 or 1, and up to 700 times smaller for others. All results contain the true
answer. Changing the old bits would make `log` simpler and more precise;
it is in the backlog under "Small".

## What was done

- **Division:** the scalar version and the SIMD kernel, which every array type uses.
- **`log(x, base)`** cuts the base to the numbers above 0 without 1.
- **Powers:** every negative power of exactly 0 is `[-inf, inf]`. The special rule for
  negative odd integers is gone.
- **`notes/arithmetic.md`** says which laws hold, why, and where they break down.
- **New tests** in `domain_test.rs`, for f32 and f64: the goal's table, 200,000 random
  inputs each for division and `log` against the definition, narrower inputs, arrays
  against scalars, and the laws.
- **Existing tests that changed,** all for the reasons that the goal names:
  `test_div_by_interval_containing_zero`, `test_div_by_interval_touching_zero`,
  `test_log_with_a_base_around_one`, `test_powers_of_zero_and_impossible_powers` (in
  Python), and in the survey the rules for powers of 0 and for `log`.

## Speed

Time after divided by time before, for 1000 divisions in a loop:

| | f64 | f32 |
|---|---|---|
| arrays, no zeros in the divisor | 0.85 | 0.84 |
| arrays, half the divisors end at 0 | 1.05 | 1.06 |
| scalars, no zeros | 1.10 | 1.04 |
| scalars, half the divisors end at 0 | 1.7 | 1.06 |
| `log(x, base)` | 1.07 | 1.11 |

Arrays got faster because a group of divisors without any zero now skips the special
cases. **f64 scalars are right at the limit of 10%.**

## Test results

- `cargo test --workspace`: 451 passed (433 before).
- `uv run pytest`: 618 passed (613 before).
- `cargo clippy`: the 6 baseline warnings. `cargo fmt --check -p jef-flint-py`: clean.
- **Same bits as `dev`** for 2 million random inputs each of division, `log` and powers, for
  f32 and f64: 0 of 12 million differ.
- **Full survey: 0 failures** for all functions, including every f32 for the 22 functions
  of one argument. For `log` that is 20 million points and 29 million pairs inside boxes.
  The exact check with mpmath found 0 failures too, and it caught all 11 wrong answers that
  I made up to test it. Apart from the logs of exactly 0 and around 1, every `log` it
  checked was within 7 ULP.

## Next steps

1. Review and merge this PR, above all the point under "Please check".
2. Choose what is next from `backlog.md`: `bool(flint(0))`, or broadcasting.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- jef-flint has a note on which laws of arithmetic hold for intervals whose `==` means
  "could be equal": all the usual ones for `+ - * /`, as long as a real answer exists.
  Nothing is released yet.
