# Changelog

Dated history, newest first. Written by the `close-chunk` skill.

## 2026-12-25: a new repo and its first Python binding

Brief: `brief-2026-12-25-new-repo.md`

jef-flint now has its own repo, split from numpy-flint's `rust/` directory,
and works from Python: `from jef_flint import flint` gives a scalar for which
`flint(0.2)*3 == flint(0.6)`.

- **The repo stands alone,** with its own `AGENTS.md`, README and backlog.
  The decisions it starts from are in `notes/decisions.md`.
- **The core crate is `jef-flint`,** in `crates/jef-flint/`. The code moved
  unchanged; the one addition is public access to a flint's bounds.
- **The Python package builds as one wheel** for Python 3.11 and later, from
  a thin PyO3 crate.
- **`jef_flint.flint` is an immutable scalar** with arithmetic, negation and
  comparison. Its containment is checked against exact fractions.
- **Three core bugs were found and left for the next session,** as jef
  decided: division by an interval that contains zero and overflow both break
  containment, and negative numbers print long. Strict `xfail` tests pin them,
  and they are at the top of `backlog.md`.
- **numpy-flint 0.4.0 has the same division bug,** and two smaller ones of its
  own. The comparison is in `notes/first-binding.md`, with what the array
  design should know.

Tests: 233 in Rust; in Python, 70 passed and 3 expected failures. The
development build was checked on Python 3.12, the wheel on 3.11 and 3.14.
