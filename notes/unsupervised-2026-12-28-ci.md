# Run summary: CI and publishing workflows

**Status:** done. Branch `agent/2026-12-28-ci`, from `dev`. The goal is in `notes/goal-2026-12-28-ci.md`.
**CI had not run yet at the end of this run, and nothing was published.** What came after is in the next section.

## After the run

jef moved the workflow files, and CI ran on the PR. Everything passed except the Rust tests on Windows, which didn't
compile: CORE-MATH's `lgamma` sets `signgam`, which Microsoft's headers don't have. A flag in
`.cargo/config.toml` fixed that, and all 14 checks passed in the second run. So the survey sample now passes on all five platforms, and
the classifiers for macOS and Windows are in `pyproject.toml`. Uploading is still untested.

The rest of this file is as it was written at the end of the run.

## What jef has to do

The workflow files are in `ci/workflows/`, because agents can't push them to where GitHub looks. On the host,
in the repo:

```sh
git fetch
git switch --detach origin/agent/2026-12-28-ci
mkdir -p .github
git mv ci/workflows .github/workflows
git commit -m "Move the workflows to where GitHub runs them"
git push origin HEAD:agent/2026-12-28-ci
git switch dev
```

`--detach` is needed because the branch is in use by the worktree in the container.

**What should happen then:** the PR gets 14 checks, one of them "Newest nightly". Some of the others will
probably fail the first time. We fix those on this PR before you merge it. Nothing in it can
publish: `release.yml` only starts by hand or for a tag `v*`.

## What was done

- **`ci.yml`, `build.yml` and `release.yml`,** as the goal describes. `release.yml` publishes to TestPyPI when started by
  hand on `main`, and to PyPI for a tag `v*` on `main`, after jef's approval.
- **Scripts in `ci/`** do most of the work, so most fixes don't need jef to push. They have 20 tests, for example with the
  wrong branch, a tag that isn't on `main`, a tag with another version, and a missing or wrong wheel.
- **Trial versions** for TestPyPI, such as `0.1.0.dev5`. `test_import.py` now knows that Cargo writes them
  as `0.1.0-dev.5`.
- **`.gitattributes`** keeps LF line ends on Windows, so that the packages have the same text everywhere.
- **Documents:** `notes/ci.md` is new, and `notes/releasing.md` has the new order of release day. The Sphinx docs are in
  the backlog.

## Test results, all on Linux x86-64

- `cargo test --workspace`: 532 passed, and 8 doc tests. `uv run pytest`: 861 passed. `uv run pytest ci`: 20 passed.
- The wheel with Python 3.11, 3.12 and 3.14 and numpy 1.23.2, 2.0.2 and 2.5.5, and the install from source with Python 3.13
  and stable Rust as the default: 859 passed each, and 2 that need the repo were skipped.
- The same wheel tests pass with a trial version, for the wheel and the source package.
- `actionlint` with `shellcheck` passes, also after moving the files as above.
- Clippy has the 6 known warnings. `cargo doc`, `cargo fmt`, `cargo publish --dry-run` and `twine check --strict` pass.

**Not possible here:** building in the `manylinux2014` container, because there is no Docker; everything on ARM, macOS and
Windows; the newest nightly; and uploading.

## What is most likely to fail

- **Windows:** compiling CORE-MATH, the C code that the survey compares with. All its files for f32 and f64 compile with
  Clang (from zig) for Windows with the MinGW headers. The runner uses Microsoft's headers, which I couldn't try.
  If it can't work, the goal has a way out: correct results in a file made on Linux.
- **macOS and ARM:** the survey sample, or a test that expects exact bits, since `pxfm` runs other code there. If a
  result is really outside its interval, that is a finding about the library, and not about CI.
- **Linux:** the name of the `manylinux2014` wheel. The check before publishing expects it exactly.
- **Newest nightly:** the code, if `std::simd` has changed in the last six months.

## What was learned

- **zig as linker** also makes a `manylinux2014` wheel, and works here without Docker. But it puts LLVM's `libunwind`
  into the wheel, which would need another licence text, so I didn't use it.
- **PyPI accepts a file it already has if it is identical** (from its source code). So if an upload stops halfway, "Re-run
  failed jobs" is safe.
- **The approval for `pypi` is the only thing that stops an agent from releasing,** because the token here can push
  tags. `AGENTS.md` now says never to push one.

## Next steps

1. Move the workflow files, and fix the first run together.
2. Add the classifiers for macOS and Windows.
3. Documentation with Sphinx, then the release by `notes/releasing.md`.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

- jef-flint has CI and publishing workflows (not run yet): wheels for Linux, macOS and Windows, TestPyPI by hand from
  `main`, PyPI by tag. Still not released.
