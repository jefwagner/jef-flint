# Run summary: prepare the 0.1.0 release

**Status:** done. Branch `agent/2026-12-28-release-prep`, from `dev`. The goal is in
`notes/goal-2026-12-28-release-prep.md`. **Nothing was published.**

## What was done

- **The Rust crate can be published:** `cargo publish --dry-run` passes. It has a licence file, a new
  README with tested examples, and a description of every public item. `add` and `uiadd` are gone.
- **A bug fixed that the goal didn't know about:** the six creation macros, such as `flint64!` and
  `flint64_vec!`, only worked inside the crate itself. `flint64_vec!` and `flint32_vec!` used private fields, the
  array macros needed an unstable feature, and all needed imports. I rewrote their contents. They give the same
  results, and each now has an example that is tested as another crate would use it.
- **Licences:** `THIRD-PARTY-LICENSES.md` has the texts for the 8 crates in the wheel and for Rust's
  standard library, which is also compiled in. `scripts/third_party_licenses.py` writes it, and a test fails
  if it is out of date.
- **Installing from source works** where stable Rust is the default. Without the added
  `rust-toolchain.toml` it fails, which I also checked.
- **The Python package** has its links, keywords and classifiers. The README is written as it should
  read on release day, so on GitHub it is a little early now.
- **Your email address** is in none of the three packages. It is still in the git history.
- **`notes/releasing.md`** has the steps for release day, from the current rules.

## Test results

- `cargo test --workspace`: 532 passed, and 8 new doc tests. The two that are gone tested `add` and
  `uiadd`. No `missing_docs` or `cargo doc` warning, and clippy has the 6 old ones.
- `uv run pytest`: 861 passed (858 before).
- The wheel with Python 3.11, 3.12 and 3.14 and numpy 1.23.2, 2.0 and the newest, and the install from
  source with Python 3.13: 859 passed each. The other 2 need the repo and are skipped there.
- `twine check --strict` passes for the wheel and the source package. All Python examples in the README pass.
- The licence test fails as it should for a missing crate, a wrong version and another toolchain.

## The format of pickles

It matches its description, and I found nothing to change.

## Worth checking in the review

- **Both READMEs,** because what is published can't be changed afterwards. The one on numpy-flint says that it
  "gets fixes, but no new features". Is that what you want to say?
- **"Beta"** is the development status I chose for PyPI.
- **Links that don't work yet:** those to the two packages, and those to `main`, until the PR from `dev` is merged.
- **Public things that you may want to look at before 0.1.0:** `det2` and `det3`, which seem made for one project,
  and `FlintSoAMut::parts_mut` and the public fields of `FlintArray`, which let a user make a lower bound
  higher than its upper bound.

## What was learned

- **docs.rs builds with the newest nightly,** now half a year newer than ours, and that can't be set. If it
  can't compile the crate, there is no documentation page. I couldn't test that here, because a newer
  toolchain would be installed outside the workspace. So it is the first thing CI should show.
- **A pending publisher on PyPI** makes the first release possible without a token, but doesn't reserve the
  name. crates.io needs a token for the first version.
- Both names were still free on 2026-12-28.

## Next steps

Part 2: CI that builds and tests the wheels on every platform (`backlog.md`). Then the release.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

- `jef-flint` is ready for its first release, 0.1.0, on crates.io and PyPI on the same day. It waits for CI
  on macOS, Windows and ARM.
