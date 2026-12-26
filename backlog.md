# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Next

- **The rules of `**` at the edge of its domain,** in a run of its own.
  `flint(-2) ** 2.0` and `flint(0.0) ** 0.5` give NaN. jef leans towards counting
  a whole-number float exponent as exact, and towards using only the part of the
  base from 0 up, as `sqrt` does. To think through first: what someone who comes
  from real analysis expects, and the present rule that an interval across the edge
  of a domain is cut to the part inside. Related cases are in
  `notes/elementary-functions.md` under "Still open".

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

- **More for `flint_array`:** `sum` and other reductions, mask and
  integer-array indexing, pickling and `copy`.

## Before a release

- **The licence of `pxfm`** (BSD-3-Clause or Apache-2.0) has to go into every
  wheel, because the compiled module contains it.
- **Run the elementary functions' survey** on Windows, macOS and ARM, at least the
  sample in the normal tests. Only x86-64 Linux has been tested.

## Small

- `pxfm` 0.2.4 is not correctly rounded in some of CORE-MATH's hardest cases, for
  `cbrt`, `sin`, `cos`, `pow` and `hypotf`. Harmless here; report it upstream.

- PyO3's `is_matching_endian` (0.30.1, `buffer.rs`) seems to have `<` and `>`
  the wrong way round on little-endian machines. Report it upstream.

- `add` and `uiadd` in `lib.rs` are public but look like early SIMD
  experiments. Remove them before a release.
- Comments in `.devcontainer/Dockerfile.local` still describe flint's `rust/`
  directory and C extension. Changing them needs a re-render on the host.
