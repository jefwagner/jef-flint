# CI

What GitHub Actions runs, and how to change it. Publishing is in `notes/releasing.md`.

## The workflows

- **`ci.yml`** runs for every PR to `dev` or `main`, and for every merge into them. It calls `build.yml`, and on Linux
  x86-64 it also checks formatting (of the binding), clippy, the Rust docs, the dry run of `cargo publish`, the
  Python tests with a development build, and the scripts in `ci/`.
- **`build.yml`** builds and tests the packages. `ci.yml` and `release.yml` call it.
- **`docs.yml`** builds and tests the documentation site for every PR, and publishes it from `main` to
  <https://jefwagner.github.io/jef-flint/>. The built site is an artifact of each run, `github-pages`, to download and look at.
- **`release.yml`** publishes the Python package. PyPI and TestPyPI know it by its file name.

| Platform | Runner | Compiler for the Rust tests |
|---|---|---|
| Linux x86-64 | `ubuntu-24.04` | GCC |
| Linux ARM | `ubuntu-24.04-arm` | GCC |
| macOS Intel | `macos-15-intel` | Clang |
| macOS Apple Silicon | `macos-15` | Clang |
| Windows x86-64 | `windows-2025` | Clang |

On each of them, `build.yml` builds the wheel and tests it with three versions of Python and numpy, and runs the
Rust tests. Those contain the sample of the survey of the elementary functions, which matters because `pxfm`
has separate code for ARM and for processors with FMA. The C compiler is for CORE-MATH, which the survey
compares with; Microsoft's can't compile it. On Windows it also needs the flag in
`.cargo/config.toml`, because Microsoft's headers have no `signgam`. The Linux wheels are built in the `manylinux2014` container, so
they work with glibc 2.17 and later.

**No Windows on ARM:** numpy has wheels for it only from 2.3.0 on, so we couldn't test the older ones.

## The newest nightly

One job of `ci.yml` builds the crate and its docs and runs its tests with the newest nightly, on every PR and
once a week, because docs.rs uses that one. It can fail without any change of ours. It then has a red
mark, but the PR can still be merged. So don't make this job a required check.

GitHub turns off the weekly run if nothing happens in the repo for 60 days. It can be turned on again on the
Actions page.

## Changing something

- **Most of the logic is in `ci/`,** which agents can push. `uv run pytest ci` tests it.
- **Agents can't push `.github/workflows/`.** They put the new version of the file in `ci/workflows/`, and jef
  moves it into place on the host.
- **Check a workflow** with `uvx --with shellcheck-py --from actionlint-py actionlint`. That looks in
  `.github/workflows/`. Files in `ci/workflows/` have to be copied to a `.github/workflows/` in an empty git
  repo first, so that the calls to `build.yml` can be checked.
- **Actions are pinned to a commit,** with the version in a comment, because a tag can be moved. A new version needs
  both changed.
- **Versions to keep together:** maturin 1.17.1 is in `build.yml` twice, and in `uv.lock`.
- A new dependency or toolchain also needs `THIRD-PARTY-LICENSES.md` written again; a test says so. We build the Linux
  wheels in the container and not with zig as linker, because zig puts LLVM's `libunwind` into the wheel,
  which would be one more licence.
- `.gitattributes` keeps LF line ends on Windows, so that the packages have the same text everywhere.
