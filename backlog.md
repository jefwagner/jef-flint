# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Next

- **More reductions:** `cumsum`, `std` and `var`. The mean occurs many times in `var`, which
  makes a naive interval too wide.
- **Faster products of large matrices:** threads, or midpoints and radii with numpy's own `@`,
  which gives wider intervals and so would be a separate function.

## Before a release

- **The format of pickles is fixed from then on** (decision 23). Look at it once more, and add
  stored pickles to `tests/test_pickle.py` if it has changed.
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
