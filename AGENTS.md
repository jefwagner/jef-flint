# AGENTS.md — jef-flint

## Project summary

**jef-flint** is a rounded floating-point interval library in nightly Rust,
to be used from Python as `jef_flint`. A flint holds a lower and an upper
bound meant to contain the exact result of a computation; every inexact
operation rounds the bounds outward by one ULP. The Rust crate has scalars,
flat and n-dimensional arrays, comparisons, arithmetic, elementary functions
and 4×4 linear algebra.

It exists to make floating-point equality meaningful: `flint(0.2)*3 ==
flint(0.6)` is true because equality means the intervals overlap ("could be
equal"), and ordering means they don't. The question it answers is whether
that can be had at array speed, from Python, without being a numpy dtype.

The key idea is the layout: an array of flints is stored as two separate
arrays, one of lower and one of upper bounds, so the arithmetic vectorises
with `std::simd`. That is why it needs nightly Rust, and why it is a new
package and not a new version of **numpy-flint** (`jefwagner/flint`), the C
extension that registers a numpy dtype and is now in maintenance only. The
interval logic lives in a pure-Rust core crate; the Python binding only
translates.

**Status:** started on 2026-12-25 from numpy-flint's `rust/` directory. The
core crate works (532 tests). Its `+ - * /` contain the exact result, also
under overflow and division by zero, and so do its elementary functions in
every test of the survey in `notes/elementary-functions.md`. From Python (3.11 and later),
`jef_flint.flint` is a scalar and `jef_flint.flint_array` an n-dimensional
array, with arithmetic, comparison, the elementary functions, and conversion
from lists and from and to numpy, numpy's broadcasting and indexing, `sum`, `prod`,
`mean`, `min` and `max`, `dot` and `@`, and pickling and copying (1491 tests). Version 0.1.0
of both packages was released on 2026-12-28, on PyPI and crates.io. CI tests
them on Linux, macOS and Windows. The documentation site is in `docs/`, and is published from `main` at
<https://jefwagner.github.io/jef-flint/>. Next: nothing is planned yet; the ideas, `cumsum`, `std` and `var` first, are
in `backlog.md`.

## System layout

- `Cargo.toml`, `Cargo.lock` — the workspace. `Cargo.toml` holds the one
  version number: both crates and the Python package take it from there.
- `rust-toolchain.toml` — pins `nightly-2026-06-26`.
- `crates/jef-flint/` — the core crate (package `jef-flint`, library
  `jef_flint`); see Rust crate conventions below. `notes.md` holds its design
  notes and TODO list, `README.md` explains what a flint is.
- `crates/jef-flint-py/` — the binding crate (PyO3, abi3 for Python 3.11 and
  later), which builds the module `jef_flint._jef_flint`. It only translates;
  interval logic goes in the core. It has no Rust tests, because a test
  binary would have to link to libpython. `scalar.rs` (`flint`), `array.rs`
  (`flint_array`), `operand.rs` (the operators of both), `functions.rs` (the
  module's elementary functions, and the docstrings they share with the
  methods), `list.rs` (reading lists), `numpy.rs` (reading numpy values),
  `reduce.rs` (the arguments and errors of `sum` and the like), `select.rs`
  (indexing with masks, integer arrays and `None`), `export.rs`
  (lending the bounds to numpy), `pickle.rs` (the format of pickles).
- `python/jef_flint/` — the Python package, which re-exports the compiled
  module. Development builds put the `.so` here (gitignored).
- `tests/` — the pytest suite, which tests the binding: `test_import.py`
  (version), `test_scalar.py` (`flint`), `test_array.py` (`flint_array`),
  `test_functions.py` (elementary functions, powers and lists),
  `test_broadcast.py` (arrays of different shapes), `test_reduce.py` (`sum`,
  `prod`, `mean`, `min` and `max`), `test_select.py` (masks and integer arrays),
  `test_operand_lists.py` (lists as operands), `test_matmul.py` (`@` and `dot`), `test_pickle.py` (pickles, which must keep loading,
  and copies), `test_licenses.py`, `test_docs_examples.py` (the examples of the site and the
  README) and `test_docs_site.py` (builds the site; skipped without the docs group).
- `THIRD-PARTY-LICENSES.md` — the licences of all the code in the wheel. After changing a
  dependency or the toolchain, run `python3 scripts/third_party_licenses.py`, which writes it.
- `ci/` — the scripts that GitHub Actions runs, and their tests (`test_ci.py`). The
  workflows are in `.github/workflows/`, which agents can't push to. New versions of them wait in `ci/workflows/`
  until jef moves them. See `notes/ci.md`.
- `docs/` — the documentation site for the Python package, with Sphinx. `docs/README.md` says how to build it
  and how to write an example. Its reference is made from the docstrings in the binding.
- `pyproject.toml`, `uv.lock` — the maturin build and the locked dev tools.
- `agentkit.toml` — the container's specification; agent-kit renders
  `.devcontainer/` from it (see Containment).
- `.devcontainer/` — the agent container, with pi and Claude Code. Generated
  by `agentkit render`: **never edit it by hand**, except `Dockerfile.local`.
  Rendered: `Dockerfile`, `devcontainer.json`, `git-askpass.sh` (supplies the
  repo PAT) and `gh-wrapper.sh` (baked in as `/usr/local/bin/gh`).
  `Dockerfile.local` is this repo's own, appended to the rendered
  `Dockerfile`: it bakes in the pinned nightly and uv Pythons 3.11–3.14.
- `notes/` — lasting knowledge; `notes/decisions.md` holds the decisions this
  repo started from, `notes/first-binding.md` what the scalar binding showed
  about the core and how it differs from numpy-flint, `notes/nd-arrays.md` the
  design of the n-dimensional arrays and their binding,
  `notes/elementary-functions.md` the rules and the survey of the elementary
  functions, `notes/arithmetic.md` which laws of arithmetic hold and where not,
  `notes/summation.md` why `sum`, `dot` and `@` stay narrow and still contain the exact result,
  `notes/ci.md` what CI runs and how to change it, `notes/releasing.md` the steps for
  publishing. `notes/from-control/`
  is gitignored: **never commit it.**
- `.pi-sessions/` — pi's sessions (gitignored).
- `CLAUDE.md` — imports this file for Claude Code.
- `todo.md`, `backlog.md`, `changelog.md` — planning and history.

## Build and test

Free to run without asking (read-only checks). Checked in the container on
2026-12-28.

Everything uses the pinned nightly through `rust-toolchain.toml`; no
`+nightly` is needed. The crate uses `#![feature(portable_simd)]` and
**will not compile on stable**. A
toolchain bump changes `rust-toolchain.toml` and `ARG RUST_NIGHTLY` in
`.devcontainer/Dockerfile.local` together; jef then re-renders and rebuilds
on the host.

### Rust

```sh
cargo test --workspace     # 532 and 8 doc tests passed, all in the core; needs a C compiler
cargo test cmp::           # a subset, by test-path substring
cargo clippy --workspace   # baseline: 6 warnings, all in the core
cargo fmt --check -p jef-flint-py   # clean; the core is not
cargo check / cargo doc
```

Don't mix bulk reformatting or lint cleanups into unrelated changes. **The
rendered VS Code settings format Rust files on save**, and the core is not
fmt-clean, so saving one of its files in the editor reformats it: check
`git diff` before committing.

New code is fmt-clean and clippy-clean.

### Python

Python 3.11 and later, from one abi3 wheel. The image has uv Pythons
3.11–3.14. It also has a system Python 3.12 (`/usr/bin/python3`): don't build
against it; use `-p` as below.

```sh
uv sync -p 3.12            # .venv, with a development build of the module
uv run pytest              # 1487 passed, 1 skipped; rebuilds first if a Rust source changed
uv run pytest ci           # 20 passed: the scripts for CI
uv run -p 3.13 --group docs pytest tests/test_docs_site.py    # 4 passed: the site
uv build --wheel -o target/wheels     # jef_flint-<version>-cp311-abi3-*.whl
```

If the version tests fail after the version goes *back* to one built before
(a revert, or a branch switch), Cargo has reused a stale module. Rebuild it:
`cargo clean --release -p jef-flint-py && touch Cargo.toml`.

numpy 2 is the main target, and `uv.lock` holds it. numpy 1 is supported from
1.23.2, so a change to the binding must also pass there. To check a wheel,
run this. It installs the wheel in clean venvs with the oldest numpy, the first
numpy 2 and the newest, and runs the tests from outside the repo, so that they
import the wheel and not `python/`. The folder must hold only one wheel.

```sh
uv run --no-project -p 3.12 ci/install_and_test.py wheel target/wheels
```

## Rust crate conventions (`crates/jef-flint`)

**Types.** `Flint<T>` is a lower/upper bound pair (`lb`, `ub`) for `f32`/`f64`.
Arrays use a struct-of-arrays layout (separate `lb` and `ub` arrays) so the
arithmetic vectorises:

| Type | Kind |
|------|------|
| `Flint<T>` | Owned scalar (`Copy`) |
| `FlintRef<'a, T>` / `FlintMut<'a, T>` | Borrowed scalar (shared / mutable) |
| `FlintArray<T, N>` | Owned fixed-size array; `N` encodes shape (e.g. 16 for 4×4) |
| `FlintVec<T>` | Owned heap-allocated array |
| `FlintView<'a, T>` / `FlintViewMut<'a, T>` | Borrowed slice of an array or vec |
| `FlintNDArray<T, N>` | `FlintArray` with a shape; `N` is the element count |
| `FlintNDVec<T>` | `FlintVec` with a shape; can't grow |
| `FlintNDView<'a, T>` / `FlintNDViewMut<'a, T>` | Borrowed, with a shape and strides |

`FlintSoA` / `FlintSoAMut` are the shared traits over the flat array types,
which carry no shape: multi-dimensional meaning there comes from `N` and the
methods built on it. `FlintND` is the shared trait over the `ND` types. They
are row-major with at most 8 dimensions, and only the views have strides.
Rationale and TODO list: `notes.md` and `notes/nd-arrays.md`.

**Layout.** `src/lib.rs` (feature flags, type definitions, SoA traits),
`next_up_down.rs` (`NextUpDown`: scalar, SIMD, array, Vec), `fmt.rs`
(Display/Debug: shortest number inside the interval), `conv.rs` (From/Into,
creation macros), `cmp.rs` (PartialEq/PartialOrd), `arith.rs` (operators,
scalar/array broadcasting), `linalg.rs` (4×4 linear algebra, `IDENTITY_4X4`),
`math.rs` (elementary functions), `math_lib.rs` (the floating point library
under them, `pxfm`), `math_survey.rs` (tests them against CORE-MATH), `domain_test.rs` (tests of division and `log` at the edge of their domains, and of the laws of arithmetic), `nd/` (the `ND` types: `mod.rs` owned types
and `FlintND`, `shape.rs`, `view.rs`, `arith.rs`, `cmp.rs`, `fmt.rs`, `math.rs`,
`reduce.rs` with `sum` and the other reductions, `product.rs` with `dot` and `matmul`,
`select.rs` with selections, `exact.rs` with exact arithmetic for the tests).
`survey/check.py` checks them against mpmath.
Deps: `num-traits`, `ryu`, `pxfm`, and `core-math` (C) for the tests only;
edition 2024.

**`pxfm` is pinned.** Before changing its version, or `math.rs`, repeat the full
survey as `notes/elementary-functions.md` says. Never call the elementary
functions of `Float` or `std` in the library: they use the platform's.

**Style.**
- `rustfmt` defaults (no `rustfmt.toml`), 4-space indentation, trailing commas
  in multi-line literals, arguments and match arms; `where` clauses on their
  own line when bounds are complex.
- `///` doc comments on all public items; `//` for inline notes, no `/* */`;
  separate sections of large `impl` blocks with `// ----` lines.
- Imports: `std`/core, then external crates, then `crate::`.
  `use std::simd::prelude::*;` plus other SIMD items one by one (e.g.
  `use std::simd::Select;`). Test modules use `use super::*;`. External
  crates imported directly, without aliases. `#[allow(unused_imports)]` only
  for items needed solely by a macro expansion.
- Naming: `PascalCase` types and traits, `snake_case` functions and macros
  (`flint32!`), `SCREAMING_SNAKE_CASE` constants, single-letter type
  parameters (`T` float type, `N` lane/element count), private `snake_case`
  fields. `lb`/`ub` are canonical: don't spell out lower/upper bound.

**Errors.** A pure numeric library: the public API never fails and panics
only on programmer error.
- `.expect("descriptive message")` in internal helpers where failure means a
  bug; never bare `unwrap()` in library code.
- `unsafe { std::str::from_utf8_unchecked(...) }` only for buffers known to be
  ASCII, with a comment saying why.
- `partial_cmp` returns `None` whenever either operand has a `NaN` bound;
  never silently drop NaN information.
- No `Result` types yet. For future fallible operations: `Option<T>` when a
  value can't be represented, `Result<T, E>` for parsing or I/O.

**Tests.** Inline `#[cfg(test)] mod test { ... }` at the bottom of each file
(`lib.rs` and `fmt.rs` use `mod tests`; prefer `mod test` in new files). Plain
`assert_eq!` / `assert!` / `assert_ne!`, no test framework. One behaviour per
test, named `test_<what_is_being_tested>`.

**Patterns.**
- Generic floats: `T: num_traits::Float + Copy + ...`, only the bounds the
  body uses.
- SIMD: `std::simd` with lane counts as `const` generics; local aliases such as
  `SIMDf32xN = Simd<f32, N>` for readability.
- Prefer `macro_rules!` over proc macros for repetitive `impl`s. Exported macros
  only use what is public and stable, or they don't work in other crates.
- Keep the checkbox list in `notes.md` current (`[x]` done, `[_]` pending).

**Avoid.**
- `unwrap()`, `std::process::exit`, or panics reachable from the public API.
- New dependencies without checking `no_std` support (`no_std` may become a
  goal; see `notes.md`).

## Modes of work

The modes and their rules come from the global instructions
(`~/.pi/agent/AGENTS.md`, and `~/.claude/CLAUDE.md` for Claude Code) and the
skills: `pair`, `tdd-plan` then `tdd-implement`, `unsupervised-goal` then
`unsupervised-run` (`/skill:<name>` in pi, `/<name>` in Claude Code). The
default is **pair**. All three modes are allowed in this repo, for both pi
and Claude Code, **inside the devcontainer only**; switching is jef's call.

What this repo adds:

- **Read-only checks** pair mode may run freely: the commands under Build and
  test, with builds and venvs kept to gitignored paths or a tmpdir.
- **Unsupervised base branch:** `dev`. A run never pushes to `dev` or `main`:
  it pushes its `agent/<slug>` branch and jef merges the PR. The end-of-run
  checks are `cargo test --workspace` and `uv run pytest`.
- **Spend.** pi uses the lab-bot's spend-capped OpenRouter key; check it with
  `spend.py` as the unsupervised skills say. Claude Code runs on jef's plan,
  which is usage-capped rather than metered, so it has no `spend.py` meter.

## Planning and progress files

`todo.md` (current session, 1–4 commit-sized items), `backlog.md` (persistent
ideas, triaged in planning), `changelog.md` (dated history, written by
`close-chunk`). Lasting knowledge goes in `notes/`.

## Containment

**Work inside the devcontainer.** The container is generated from
`agentkit.toml` by agent-kit and is never hand-edited. jef starts it on the
host with `agentkit up ~/projects/jef-flint` and enters it with `agentkit
shell ~/projects/jef-flint -- claude` (or `-- pi`). The rendered
`initializeCommand` refuses a plain `devcontainer up`. The properties below
are enforced by the container, not promised by this file: a session on the
host has the personal SSH key and defeats all of it. If a session is running
outside the container, say so before doing anything else.

### What the container enforces

- **No personal SSH key**, and git has no SSH transport.
- **One GitHub credential**: the repo-scoped PAT, mounted read-only. No other
  repo's PAT, no lab-bot GitHub credential.
- **One API key**: the lab-bot's spend-capped OpenRouter key at
  `~/.pi/agent/auth.json`, for pi, mounted read-only.
- **One Claude login**: jef's usage-capped Claude plan, signed in once and
  kept in the `jef-flint-claude-config` Docker volume at `~/.claude`; the
  host's `~/.claude` is not mounted. `docker volume rm
  jef-flint-claude-config` revokes it from the container.
- **`~/wiki/` is read-only.** So are the instructions, the skills and
  `~/tools/spend.py`.
- **No mail credentials.** The one writable mount outside the workspace,
  besides the Claude volume, is `~/outbox`, where `notify-jef` drops a
  message for agentd on the host to check and send.
- `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, no published
  ports, no docker socket.

### Credentials

Agent sessions push as `jefwagner` with a fine-grained PAT scoped to
`jefwagner/jef-flint` only (Contents and Pull requests read/write; see the
`pat-setup` skill). It lives at `~/.config/jef/jef-flint-pat` (mode 600,
outside the repo) and is mounted at the same path. The rendered
`.devcontainer/git-askpass.sh` reads it at call time; `devcontainer.json`
sets `GIT_ASKPASS`, `GIT_TERMINAL_PROMPT=0` and `GIT_SSH_COMMAND=/bin/false`.
The remote is HTTPS.

`gh` is installed behind a rendered wrapper, `/usr/local/bin/gh`, which runs
the real `gh` with the same PAT for that call only. It refuses `gh auth` (it
can print the token) and `gh pr merge` (agents open PRs; jef merges).
Hygiene, not a boundary: the real `gh` is reachable by path, which the global
rules forbid.

The PAT has **no Workflows permission**, so a push that changes
`.github/workflows/` is refused; jef makes such changes on the host (`notes/ci.md`). It can
read Actions, so `gh run list` and `gh run view` are for looking at CI. If a git
command prompts interactively, something is misconfigured: stop and say so.

### Branches

- **`main` is the release branch.** It holds what is released, and takes changes only by PR from `dev`. A merge into it
  publishes the documentation site.
- **`dev` is the working branch** and GitHub's default branch. It takes
  changes only by PR from feature branches, which jef merges with a merge
  commit.
- Both are protected by a GitHub ruleset (on since 2026-12-25): PRs required,
  no force-pushes, no deletion, no bypassing.
- Feature branches start from `dev`: `agent/<meaningful-name>` for agent
  work, `jef/<meaningful-name>` for jef's. Never commit to `main` or `dev`
  directly, and never push or merge to them.
- Unattended work always runs in a worktree (the `unsupervised-run` skill).

### Residual risk

- **Damage within this repo.** `reset --hard`, `rm` and force-pushes to
  unprotected branches are still possible, hence worktrees and branches.
- **Spend.** `spend.py` reports and refuses; nothing else interrupts. Treat a
  non-zero `spend.py` exit as a stop signal.
- **Publishing.** This container has no PyPI or crates.io credential, and none may be
  added. But the PAT can push tags, and a tag `v*` starts a release to PyPI. What stops an
  agent is that GitHub then waits for jef's approval. **Never push a tag.** jef publishes,
  as `notes/releasing.md` says. The repo is public, so anything pushed is too.

## Git

- Remote: jef's own **public** repo, `https://github.com/jefwagner/jef-flint`,
  over HTTPS.
- Commit identity comes from the repo-local git config. Style: short
  imperative summary line (≤72 chars), blank line, then a body saying what
  changed and why.
- Never commit unless asked in that same turn, except as the `tdd` and
  `unsupervised` modes allow. No history rewriting: merges and new commits
  only, never force-push.

## Wiki

`~/wiki/` is **mounted read-only**. Read it freely, but **never write to it,
and don't write wiki proposals.** Things worth keeping go in `notes/` and
`changelog.md` (the `close-chunk` skill); unsupervised runs put them in the
summary's "For the catalog" section.
