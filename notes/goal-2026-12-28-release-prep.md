# Goal: prepare the 0.1.0 release

**Status:** approved by jef on 2026-12-28.
**Base branch:** `dev`. **Spend cap:** $10. **Slug:** `release-prep`.

Read `AGENTS.md` first, then `backlog.md` ("Before a release") and `notes/decisions.md`.

## The goal

Everything in the repo is ready for publishing version 0.1.0 of `jef-flint` on crates.io (the
core crate) and on PyPI (the Python package) on the same day. **Nothing is published in this
run.** CI that builds and tests wheels on every platform is part 2, a later run.

No result of any calculation changes, and the Python package behaves as before.

## Part 1: licences

- **The wheel** gets the licence texts of everything compiled into it, in one file such as
  `THIRD-PARTY-LICENSES.md`, listed in `license-files` in `pyproject.toml`. The backlog only names
  `pxfm`, but the module also contains `ryu`, `num-traits`, PyO3, its runtime dependencies, and
  parts of Rust's standard library.
  - Work out the list from `cargo tree -p jef-flint-py -e normal`, for all targets and not only
    Linux. Crates that only run during the build (such as `syn` and `quote`) don't belong in it.
  - Take the texts, with their copyright lines, from the sources of the crates. Never write them from
    memory. If a crate offers a choice of licences, choose one and say which.
  - The file is also in the source package.
- **A test** fails if a crate that is compiled into the module is missing from the file, or has
  another version there. It may be skipped where there is no repo or no `cargo`, such as in the
  wheel tests. Those check instead that the installed package contains both licence files.
- **The Rust crate** gets a copy of `LICENSE` in `crates/jef-flint/`. A test or check makes sure that it
  equals the one at the root.

## Part 2: the Rust crate (`crates/jef-flint`)

- **Remove `add` and `uiadd`** from `lib.rs`, with their tests. Nothing uses them.
- **Describe every public item.** 113 have no `///` comment now, mostly in `math.rs` and `arith.rs`. Add
  `#![warn(missing_docs)]`, so that the compiler reports new ones. Say what an item does, and for
  the elementary functions what happens at the edge of the domain, checked against the code and
  the notes. Where a macro makes the methods, let it make the comments too.
- **Rewrite `README.md`.** It has lost its formulas, so some sentences make no sense. The new one is
  short and says:
  - what a flint is and why equality means overlap;
  - an example in Rust, which `cargo test` runs as a doc test;
  - the main types, in a short list;
  - that the crate needs nightly Rust, which nightly it is tested with, and that a newer one may
    break it, because our `rust-toolchain.toml` doesn't apply to people who use the crate;
  - that the interface may still change before 1.0;
  - that there is a Python package of the same name, with links to it and to the repo.
  
  Keep any explanation from the old README that is correct and still useful. Keep the reference to
  Patrikalakis et al.
- **`Cargo.toml`:** `repository`, `readme`, `keywords` and `categories` (only categories that exist on
  crates.io), and `rust-version` only if it helps with a nightly crate. `notes.md` and `survey/`
  stay out of the package. Remove `publish = false` here, and only here: the binding crate keeps it.
- **The 4×4 linear algebra stays public.** jef decided this. Don't remove or rename anything else
  that is public. If something looks as if it shouldn't be public, list it in the summary.

## Part 3: the author's email address

jef wants it out of what gets published. In both `Cargo.toml` files `authors` becomes
`["Jef Wagner"]`, as in `pyproject.toml`. Check that the address is in none of the built
packages: the `.crate` file, the wheel and the source package. Don't rewrite git history.

## Part 4: the Python package

- **The source package contains `rust-toolchain.toml`.** Without it, installing from source with stable
  Rust fails, because `cargo` doesn't know that it needs nightly. Test it: build the source package,
  install it in a clean venv from outside the repo with no toolchain override, and run the tests
  against that install. The default toolchain in the container is stable, so this is a real test.
- **`pyproject.toml`:** `[project.urls]`, keywords and classifiers. Only use classifiers that exist, and
  none for a platform that hasn't been tested. Don't add a licence classifier, because the
  `license` field replaces it.
- **The root `README.md`** is also the PyPI page, and what is published can't be changed afterwards. So
  write it as it should read on release day:
  - `pip install jef-flint`, and what someone needs who has no matching wheel;
  - no "Not released yet", and no "on the way to a Python package";
  - the interface and the format of pickles: 0.1.0 is a release, so the promise that pickles keep
    loading holds from it on;
  - the section on numpy-flint no longer says that numpy-flint is the one to use today. Say fairly
    what each is for;
  - all links work on PyPI, so none are relative.
  
  All Python examples still pass as doctests.

## Part 5: the format of pickles

It is fixed from 0.1.0 on. Compare `pickle.rs` and the stored pickles in `tests/test_pickle.py` with the
description in `notes/nd-arrays.md`. No change is expected. If you find something that would have to
change, don't change it: explain it in the summary, because jef should decide that.

## Part 6: `notes/releasing.md`

The steps for release day, for jef, who has published on PyPI but never on crates.io. Look up
the current rules of both sites, link the pages, and say when you looked. Never write rules from
memory. It covers:

- the crates.io account, the verified email address, and a token with as few rights as possible;
  whether the first version needs a token; and how later versions can be published from GitHub
  Actions without one, on both sites;
- that tokens are used on the host or in GitHub Actions, and never in this container;
- the order: CI is green, a test on TestPyPI, the dry run, the PR from `dev` to `main`, crates.io first
  and PyPI right after it, the tag, and the GitHub release;
- how to check both packages afterwards, and what to do if one of the two fails;
- what can't be undone, and what yanking does on each site;
- docs.rs: which nightly it builds with, and what that means for this crate.

## Constraints

- **Never publish.** Not to TestPyPI either. `cargo publish` only with `--dry-run`. No tags, no PR to
  `main`, no GitHub release.
- The version stays 0.1.0.
- No new dependency, no new functions, and no change in any result or in speed.
- No bulk reformatting of the core. New code is clean for `rustfmt` and clippy.
- No changes to `.github/workflows/` or `.devcontainer/`.
- Don't install a Rust toolchain: that writes outside the workspace. Testing with a newer nightly
  belongs to part 2.
- Requests to outside sites contain nothing about jef, apart from the name of the package.
- If two rules here contradict each other in a way that matters, stop as `blocked`.

## Definition of done

1. `cargo publish --dry-run -p jef-flint` passes from a clean commit, and `cargo package --list` shows no
   file that doesn't belong there.
2. `cargo test --workspace` passes, with the doc test from the README. The only tests that are gone are
   those of `add` and `uiadd`.
3. The core compiles with no `missing_docs` warning, and `cargo doc` gives no warning. clippy gives at
   most the 6 old warnings. `cargo fmt --check -p jef-flint-py` is clean.
4. `uv run pytest` passes. The wheel passes with numpy 1.23.2, 2.0 and the newest, as `AGENTS.md`
   describes, and the install from the source package passes too.
5. The wheel and the source package contain both licence files. The licence test fails when a crate is
   taken out of the file; try it.
6. The email address is in none of the three packages.
7. The metadata of the wheel and the source package is valid: check it with `twine check --strict`, run
   through `uvx` with its cache and tools in the scratch directory.
8. The Python examples in the README pass, and no link in either README is relative or broken.
9. Documents are up to date:
   - `notes/releasing.md` is new;
   - `backlog.md` loses what is done, and gets part 2: CI that builds and tests wheels for Linux
     (`manylinux`, x86-64 and ARM), macOS and Windows, the survey's sample on each, a build of the
     crate with the newest nightly, and publishing without tokens. Say there that jef has to push
     the workflow files;
   - `notes/decisions.md` gets decision 24: both packages are released on the same day, so that the
     name belongs to the project on both sites, and `cumsum`, `std` and `var` wait until after 0.1.0;
   - `changelog.md`, and `AGENTS.md` (status, next step, layout, test counts, and what it says about
     publishing).
10. The run ends as the `unsupervised-run` skill says: summary, copy of this file in `notes/`, push, a PR
    to `dev`, and one notification.
