# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Next

The release comes first; see below.

- **More reductions:** `cumsum`, `std` and `var`. The mean occurs many times in `var`, which
  makes a naive interval too wide.
- **Faster products of large matrices:** threads, or midpoints and radii with numpy's own `@`,
  which gives wider intervals and so would be a separate function.

## Before a release

- **CI that builds and tests the wheels,** for Linux (`manylinux`, x86-64 and ARM), macOS and Windows,
  with the sample of the elementary functions' survey on each. Only x86-64 Linux has been tested. It
  also builds the crate with the newest nightly, and publishes to TestPyPI and PyPI without tokens.
  Agents can't push workflow files, so jef has to push them.
- **The rest of `notes/releasing.md`.**

## Small

- `log(1, base)` could be ±5e-324 for every base, and `log(0, base)` `[1.8e308, inf]`,
  as they are now for a base that touches 0 or 1 (`notes/arithmetic.md`, the end). That
  would leave one way to calculate `log`, but changes some bits.

- `pxfm` 0.2.4 is not correctly rounded in some of CORE-MATH's hardest cases, for
  `cbrt`, `sin`, `cos`, `pow` and `hypotf`. Harmless here; report it upstream.

- PyO3's `is_matching_endian` (0.30.1, `buffer.rs`) seems to have `<` and `>`
  the wrong way round on little-endian machines. Report it upstream.

- Comments in `.devcontainer/Dockerfile.local` still describe flint's `rust/`
  directory and C extension. Changing them needs a re-render on the host.
