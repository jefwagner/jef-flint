# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Next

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

- `log(1, base)` could be ±5e-324 for every base, and `log(0, base)` `[1.8e308, inf]`,
  as they are now for a base that touches 0 or 1 (`notes/arithmetic.md`, the end). That
  would leave one way to calculate `log`, but changes some bits.

- `pxfm` 0.2.4 is not correctly rounded in some of CORE-MATH's hardest cases, for
  `cbrt`, `sin`, `cos`, `pow` and `hypotf`. Harmless here; report it upstream.

- PyO3's `is_matching_endian` (0.30.1, `buffer.rs`) seems to have `<` and `>`
  the wrong way round on little-endian machines. Report it upstream.

- `add` and `uiadd` in `lib.rs` are public but look like early SIMD
  experiments. Remove them before a release.
- Comments in `.devcontainer/Dockerfile.local` still describe flint's `rust/`
  directory and C extension. Changing them needs a re-render on the host.
