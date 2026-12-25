# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Core bugs

Found on 2026-12-25; fix them in the session after the first binding. Each
has a strict `xfail` test in `tests/test_scalar.py`: remove the marker with
the fix. The first two break containment, in the scalar and array operators.

- **Division by an interval that contains zero.** `Div` takes the smallest
  and largest of the four boundary quotients, which is wrong when zero lies
  inside the divisor. `1.0/(1.0-1.0)` gives about ±3e15, but the divisor
  contains 1e-20, whose reciprocal is 1e20. The comment above `Div` in
  `arith.rs` says no special case is needed; it is. To decide: what to return
  (probably `[-inf, inf]`), and what a divisor with zero as one of its bounds
  gives.
- **Overflow.** `1e308*10.0` gives `[inf, inf]`, but the exact result, 1e309,
  is finite. `nd` leaves infinities unchanged, so a lower bound that
  overflows stays at `inf`. To decide: how to tell an overflow from a real
  infinity in the input. numpy-flint keeps the largest finite float as the
  lower bound, for infinite inputs too.
- **Negative numbers print long.** `flint(-1.5)` prints as
  `-1.4999999999999998`, because `Display` in `fmt.rs` shortens the upper
  bound toward zero, which leaves a negative interval. Containment holds; the
  printed value is inside. Probable fix: print `-` and then the mirrored
  positive interval.

## Next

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
