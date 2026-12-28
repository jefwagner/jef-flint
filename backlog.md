# Backlog

Ideas and known problems, most important first. Triaged in planning.

## Next

The release comes first; see below.

- **More reductions:** `cumsum`, `std` and `var`. The mean occurs many times in `var`, which
  makes a naive interval too wide.
- **Faster products of large matrices:** threads, or midpoints and radii with numpy's own `@`,
  which gives wider intervals and so would be a separate function.

## Before a release

In this order:

- **The first run of CI,** on the PR that adds it: fix what fails on the platforms that were never tested. Then add
  the classifiers for macOS and Windows to `pyproject.toml`.
- **Documentation with Sphinx, on GitHub Pages:** reference pages from the docstrings, and text on getting started, what
  `==` and `<` mean, coming from numpy, coming from numpy-flint, and why results stay narrow (much of that is in
  `notes/`). Its address goes in `[project.urls]` before publishing, because those links are fixed for each version.
  The Rust docs need nothing: docs.rs builds them.
- **The rest of `notes/releasing.md`.**

## After the release

- **Publish the crate from `release.yml` too,** with a trusted publisher. crates.io allows that only once the crate
  exists.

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
