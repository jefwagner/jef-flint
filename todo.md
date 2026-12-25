# todo: the first Python binding

**Session goal:** from Rust to `import jef_flint`, ending with a scalar type.
Source: control's `brief-2026-12-25-new-repo.md`, Part 2. One commit per item,
all on `agent/2026-12-25-first-binding`, off `dev`.

**Baseline (2026-12-25):** `cargo test` 232 passed; `cargo clippy` 6 warnings;
`cargo fmt --check` not clean.

- [x] **1. The repo stands alone**, so that a new session can work from it
  without flint.
  - `AGENTS.md`, adapted from flint's: Project summary, layout, build and
    test, modes, containment, credentials, branches, git. "Rust crate
    conventions" carried over whole; nothing about the C extension.
  - `CLAUDE.md` importing it, `README.md`, `backlog.md`, `changelog.md`.
  - `notes/decisions.md` records the brief's decisions 1–11.
  - Top of `backlog.md`: the two core containment bugs, to fix in the next
    session (scalar and array operators):
    - dividing by an interval that contains zero: `1.0/(1.0-1.0)` gives about
      ±3e15, but the divisor contains 1e-20, whose reciprocal is 1e20;
    - overflow: `1e308*10.0` gives `[inf, inf]`, but the exact 1e309 is finite.
  - No crate changes.

- [x] **2. The core crate is `jef-flint`**, so that its name and place are
  settled before anything depends on it.
  - `git mv flint-simd crates/jef-flint`; package `flint` becomes `jef-flint`
    (library `jef_flint`), version `0.1.0`, `publish = false`. Update paths
    in docs, and in `AGENTS.md`.
  - Done when 232 tests pass, clippy still gives 6 warnings, and the diff is
    only moves and renames. No reformatting.

- [ ] **3. `import jef_flint` works**, so that the path from Rust to Python is
  proven before the type is added.
  - `crates/jef-flint-py/` (PyO3, `publish = false`) builds
    `jef_flint._jef_flint`; `python/jef_flint/__init__.py`; `pyproject.toml`
    with maturin, `requires-python = ">=3.11"`, abi3 (`abi3-py311`), and
    maturin and pytest in a dev dependency group. No runtime dependencies.
  - Test first: the import succeeds, and `jef_flint.__version__` matches the
    crate version.
  - Done when a wheel builds and imports in clean 3.11 and 3.14 venvs,
    `cargo test --workspace` passes, new code is fmt- and clippy-clean, and
    the commands are in `AGENTS.md`.

- [ ] **4. `jef_flint.flint` is an immutable scalar type** over the core's
  `Flint<f64>`, so that `flint(0.2)*3 == flint(0.6)` in Python.
  - Core: public `lb()` and `ub()` accessors on `Flint<T>`, with a Rust test.
    The binding can't read the bounds without them.
  - The rest is pytest first:
    - construction from `float`, `int` and `flint`; read-only `lb` and `ub`;
    - `+ - * /` and negation, with a plain number on either side;
    - unsupported operands: `TypeError` for arithmetic and ordering, `False`
      for `==`;
    - containment, for a fixed-seed random sample checked with
      `fractions.Fraction`. The sample avoids overflow and divisors
      containing zero; strict `xfail` tests pin those two known bugs;
    - ints up to 2**53 in size are exact, larger ones are contained, and ones
      too big for a float raise `OverflowError`;
    - comparison follows the core: equal means overlap, ordering means no
      overlap, NaN is never equal or ordered;
    - edge values pinned as the core has them: ±0, ±inf, NaN, division by an
      interval containing zero;
    - `repr` as the core prints it, including `+/-inf` for any infinite bound;
    - `hash()` raises `TypeError`.
  - Any other containment failure is a new core bug: stop and tell jef. Never
    loosen the test.
  - `notes/first-binding.md` records what the array design should know: core
    surprises, differences from numpy-flint, awkward spots in the binding.

**Close:** `close-chunk` on the same branch, then a PR into `dev` with
`gh pr create`. jef merges it.
