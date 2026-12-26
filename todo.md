# todo

**Goal:** scalar and array arithmetic contain the exact result under overflow
and division by zero, and negative flints print short.

Branch `agent/2026-12-25-core-bugs`, off `dev`; one commit per item. Items 1,
2 and 4 each remove their strict `xfail` in `tests/test_scalar.py`, and each
fix removes its entry from `backlog.md`.

- [x] **1. Make overflow stay contained.** `nd` steps from `+inf` down to the
  largest finite float, and `nu` from `-inf` up to the smallest, as IEEE 754
  defines them: scalar and SIMD, `f32` and `f64`.
  - `1e308*10.0` gives `[1.797e308, inf]`, and so does `flint(inf)`: a stored
    infinity means "too big for a float" (decided by jef).
  - So `inf - inf` becomes `[-inf, inf]`, and `inf * 0` becomes ±5e-324.
    NaN stays NaN.
  - The tests in `next_up_down.rs`, `conv.rs` and `test_scalar.py` that pin
    the old rule change; no other test should.
- [x] **2. Make scalar division by an interval containing zero contained.** It
  returns `[-inf, inf]`, also when zero is only a bound of the divisor or the
  whole divisor (decided by jef). NaN in either operand still gives NaN.
  - The wrong comment above `Div` in `arith.rs` is corrected.
- [x] **3. Make array division follow the same rule.** The 20 copies of the
  division code in `arith.rs` move to shared helpers.
  - Tests check that every array type and operand order, assignment operators
    included, matches the scalar in both the SIMD lanes and the remainder.
- [ ] **4. Print negative flints as short as positive ones.** Format the
  mirrored interval with `-` in front, so `flint(-1.5)` prints `-1.5`. Arrays
  share the code.

Then `close-chunk` and a PR into `dev`.
