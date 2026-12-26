# Powers of numbers around and below zero

Run of 2026-12-26 on `agent/2026-12-26-power-domain`, from
`goal-2026-12-26-power-domain.md`. **Status: done.**

`flint(-2) ** 2.0` is now 4 and `flint(0.0) ** 0.5` is 0. Both were NaN.

## Please check: where the goal disagreed with itself

The goal asked for two things that can't both hold:

- No power is rounded across 0 (rule 6).
- Powers of positive numbers keep every bit.

`flint(2) ** -2000` used to start at -5e-324, just below 0. **I followed rule 6
everywhere.** Otherwise `[1e-300] ** 2` would reach below 0 where the wider
`[0, 1] ** 2` doesn't, and the goal rules that out. All other bits are the same.

For the same reason `flint(0) ** 2` is now exactly `[0, 0]`, not ±5e-324.

## What was done

- **The rule:** `powf` cuts base and exponent to the pairs that have a real answer. It
  works for scalars and all arrays, and for `**` and `pow()` in Python. Every row of
  the goal's table is a test, for f32 and f64.
- **`flint(0) ** -1`** is `[-inf, inf]`, the same as `1/flint(0)`.
- **The survey** no longer skips NaN for powers, and tries the integers inside an
  exponent. `check.py` calculates the rule by itself. It caught all 9 wrong answers
  that I made up to test it.
- Two assertions in `test_powers_of_negative_numbers` changed, as the goal says. No
  other existing test did, apart from the survey.

## What was learned

- **One case is wider than 2 ULP.** Odd integers from 2**53 on (2**24 for f32) are not
  floats. For a negative base and an exponent that ends next to one, a bound can be
  wider by a factor `|x|`. The exact answer is still inside. `check.py` accepts this
  case.
- `log(2, 0.0)` is still NaN and is in the backlog, as agreed.

## Speed

`powf` on 200,000 intervals, time after divided by time before:

| | f64 | f32 |
|---|---|---|
| positive base, exponent 2 | 0.70 | 0.68 |
| positive base, float exponent 2.5 | 1.01 | 1.02 |
| negative base, exponent 2 | 1.16 | 1.14 |
| negative base, exponent 3 | 1.34 | 1.39 |
| negative base, exponent -1 | 1.20 | 0.79 |

A negative base with a float exponent takes about 35 ns for each element. Before, it
returned NaN in 5 ns.

## Test results

- `cargo test --workspace`: 433 passed (423 before).
- `uv run pytest`: 613 passed (609 before).
- `cargo clippy`: the 6 baseline warnings. `cargo fmt --check -p jef-flint-py`: clean.
- **Same bits as `dev`** on 2.4 million random inputs, except for bounds that moved
  from ∓5e-324 to 0.
- **Full survey: 0 failures.** For powers, that is 20 million points, 127 million pairs
  inside boxes, and CORE-MATH's hardest cases. The exact check with mpmath found 0
  failures, and the pass over every f32 found 0 for the 22 functions of one argument.

## Next steps

1. Review and merge this PR, above all the point under "Please check".
2. Choose what is next from `backlog.md`: tighter division at zero, whether the base of
   `log` should be cut too, or broadcasting.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- In jef-flint, a power is NaN only if no part of its input has a real answer. Nothing
  is released yet.
