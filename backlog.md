# Backlog

Ideas and known problems, most important first. Triaged in planning.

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

- **Tighter division when zero is a bound of the divisor.** The rule now
  gives `[-inf, inf]` for any divisor containing zero. When zero is
  only one of its bounds, the proper range is one-sided: `1/[0, a]` is
  `[nd(1/a), inf]`, and `1/[-a, 0]` is `[-inf, nu(-1/a)]`. Benchmark both
  rules, scalar and SIMD. If the proper range is as fast, use it; otherwise
  keep the simple rule.

- **`bool(flint(0))` is `True`,** Python's default for any object. To decide:
  what "is zero" means for an interval. numpy-flint gives `False`.

- **Broadcasting by numpy's rule,** for example `(100, 3)` with `(3,)`. Arrays
  now take the same shape or a scalar, which is a subset of it.

- **More for `flint_array`:** `sum` and other reductions, building one from a
  list of flints, mask and integer-array indexing, pickling and `copy`.

## Small

- PyO3's `is_matching_endian` (0.30.1, `buffer.rs`) seems to have `<` and `>`
  the wrong way round on little-endian machines. Report it upstream.

- `add` and `uiadd` in `lib.rs` are public but look like early SIMD
  experiments. Remove them before a release.
- Comments in `.devcontainer/Dockerfile.local` still describe flint's `rust/`
  directory and C extension. Changing them needs a re-render on the host.
