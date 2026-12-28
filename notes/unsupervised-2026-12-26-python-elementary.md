# Elementary functions in Python

Run of 2026-12-26 on `agent/2026-12-26-python-elementary`, from
`goal-2026-12-26-python-elementary.md`. **Status: done.** Everything in the
definition of done is met.

`jef_flint.sin(math.pi) == 0` is now `True`.

## What was done

- **Functions and methods.** 23 functions with the names of Python's `math`, as
  `jef_flint.sin(x)` and as `a.sin()`. The functions also take plain numbers, numpy
  arrays, lists and tuples.
- **Powers and absolute values:** `a ** b`, `pow(a, b)` and `abs(a)`, also with a
  number or numpy array on the left of `**`. Nothing in the module has the name of a
  Python builtin.
- **`flint_array.from_list`** makes an array from nested lists. Each element converts
  as `flint()` does it, so ints stay exact.
- **In the core,** the n-dimensional types and views have the functions too.
- `math.rs`, `math_lib.rs`, the version of `pxfm` and the existing tests are
  unchanged.

## What was learned

- **The two deferred cases have relatives.** They are recorded and not decided, in
  `notes/elementary-functions.md` under "Still open":
  - `flint(0) ** 0.5` contains 0 but reaches `-5e-324`, so taking the root again
    gives NaN.
  - `flint(0) ** -1` is `[1.8e308, inf]`, but `1 / flint(0)` is `[-inf, inf]`.
  - `log(2, 0.0)` is NaN, because the base reaches just below zero.
- **Functions are slower against numpy than arithmetic is.** They go through the
  elements one by one. For a million values from 0 to 1:

  | | flint_array | numpy | ratio |
  |---|---|---|---|
  | `sin` | 57 ms | 9.8 ms | 5.8 |
  | `exp` | 22 ms | 5.5 ms | 4.0 |
  | `sqrt` | 11 ms | 1.3 ms | 7.9 |

  For values from -100 to 100 the ratio is 2.5 for `sin` and 2.8 for `exp`.
  Converting a numpy array first adds about 15 ms.

## Test results

- `cargo test --workspace`: 423 passed (367 before).
- `uv run pytest`: 609 passed (455 before).
- One wheel passed all 609 tests with numpy 1.23.2 on Python 3.11, 2.0.2 on 3.12 and
  2.5.5 on 3.14.
- `cargo clippy`: the 6 baseline warnings. `cargo fmt --check -p jef-flint-py` and
  the new core file are clean.

## Next steps

1. Review and merge this PR.
2. Think through the rules of `**` at the edge of its domain; see `backlog.md`.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- jef-flint has the elementary functions in Python, as functions and methods, and
  makes arrays from lists. Nothing is released yet.
