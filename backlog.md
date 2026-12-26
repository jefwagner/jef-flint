# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Core bugs

Found on 2026-12-25; fix them in the session after the first binding. Each
has a strict `xfail` test in `tests/test_scalar.py`: remove the marker with
the fix. The first breaks containment, in the scalar and array operators.

- **Division by an interval that contains zero.** `Div` takes the smallest
  and largest of the four boundary quotients, which is wrong when zero lies
  inside the divisor. `1.0/(1.0-1.0)` gives about ±3e15, but the divisor
  contains 1e-20, whose reciprocal is 1e20. The comment above `Div` in
  `arith.rs` says no special case is needed; it is. To decide: what to return
  (probably `[-inf, inf]`), and what a divisor with zero as one of its bounds
  gives.
- **Negative numbers print long.** `flint(-1.5)` prints as
  `-1.4999999999999998`, because `Display` in `fmt.rs` shortens the upper
  bound toward zero, which leaves a negative interval. Containment holds; the
  printed value is inside. Probable fix: print `-` and then the mirrored
  positive interval.

## Next

- **More containment bugs, in `math.rs`.** Found on 2026-12-25 by reading, not
  yet tested. Python can't reach these functions yet.
  - `tan` across a pole returns `[inf, -inf]`, which contains nothing.
  - `powf` checks only the corners, so `[-1, 1]` squared misses 0.
  - `log` has the same problem when the base's interval contains 1.
  - One ULP of widening may not be enough for any function there except
    `sqrt`. jef found that gcc's C math library documents errors of 2 to 4 ULP
    for some functions, not 1. The core rounds them all by one ULP, and
    `crates/jef-flint/README.md` says that IEEE 754 requires 1 ULP of every
    math operation. It does for `+ - * /` and `sqrt`, but not for these.
    To do: find what is guaranteed for the library Rust calls on each
    platform, measure it, then widen per function or use a correctly rounded
    library.

- **Tighter division when zero is a bound of the divisor.** The rule in
  `todo.md` gives `[-inf, inf]` for any divisor containing zero. When zero is
  only one of its bounds, the proper range is one-sided: `1/[0, a]` is
  `[nd(1/a), inf]`, and `1/[-a, 0]` is `[-inf, nu(-1/a)]`. Benchmark both
  rules, scalar and SIMD. If the proper range is as fast, use it; otherwise
  keep the simple rule.

- **Arrays and numpy conversion in Python,** including where an array's shape
  is kept (the Rust types carry none). Gets its own design session in
  control first.

- **`bool(flint(0))` is `True`,** Python's default for any object. To decide:
  what "is zero" means for an interval. numpy-flint gives `False`.

## Small

- `add` and `uiadd` in `lib.rs` are public but look like early SIMD
  experiments. Remove them before a release.
- Comments in `.devcontainer/Dockerfile.local` still describe flint's `rust/`
  directory and C extension. Changing them needs a re-render on the host.
