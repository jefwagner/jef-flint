# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Next

- **More reductions:** `cumsum`, `std` and `var`. The mean occurs many times in `var`, which
  makes a naive interval too wide.
- **Faster products of large matrices:** threads, or midpoints and radii with numpy's own `@`,
  which gives wider intervals and so would be a separate function.

## Releasing

- **Publish the crate from `release.yml` too,** with a trusted publisher. jef has to add that on crates.io first, which is
  possible now that the crate exists. Then no version needs a token any more.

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
