# Goal: a documentation site for jef-flint

**Status:** approved by jef on 2026-12-28.
**Base branch:** `dev`. **Branch:** `agent/<date>-docs-site`. **Spend cap:** $10.

Read `AGENTS.md`, `README.md`, `notes/ci.md` and `notes/releasing.md` first.

## Goal

A site for the Python package at `https://jefwagner.github.io/jef-flint/`, built with Sphinx and hosted on GitHub Pages. It
has a tutorial, guides and a reference, it is written for people who use numpy, and every example on it is
tested. The README becomes shorter and links to it.

The site is written and built in this run, but **not published:** it goes live when jef merges `dev` into `main` on
release day, before anything is on PyPI.

## The model: jef-scad

jef's project [jef-scad](https://jefwagner.github.io/jef-scad/) has the setup to follow. Its repo is public:
`https://github.com/jefwagner/jef-scad`. See `docs/conf.py`, `docs/README.md`, `docs/_ext/`, `docs/_static/site.css`,
`tests/test_docs_examples.py`, `tests/test_docs_site.py` and `.github/workflows/docs.yml`. Both projects are jef's, so its
code may be copied and adapted.

- **The same:** Sphinx, the furo theme, Markdown pages (MyST), the sections of the sidebar, how a page looks, and the
  `{example}` block, which runs the code and shows what it prints or the error it raises.
- **Different:** no 3D pictures, so no `render.py`, font or notebook viewers. And the reference uses Sphinx's `autodoc`, which imports the
  package, because here the compiled module has the docstrings and there is no stub file.

## The site

Everything is in `docs/`.

### Pages

- **Home:** what a flint is, how to install it, a short example, the status (beta), and where to go next.
- **Tutorial:** one worked example, from a comparison that fails with floats to a calculation with arrays whose
  result can be trusted. Choose something that a scientist or engineer could really need.
- **Guides,** one short page each:
  - making flints: ints are exact, floats are widened, lists, numpy arrays, `from_bounds`;
  - comparing: what `==`, `<` and `if a:` mean, "could be equal" and "certainly less", and why `==` isn't transitive;
  - arrays: shapes, broadcasting, indexing and masks, copies, getting the bounds back;
  - functions and powers, and what happens outside a function's domain and at poles;
  - sums and products: why `sum`, `dot` and `@` stay narrow, explained for users. The derivation stays in
    `notes/summation.md`, with a link;
  - saving, copying and `multiprocessing`.
- **Coming from numpy:** what is the same, what differs, and what to write instead.
- **Coming from numpy-flint:** the same for `jefwagner/flint`. **Check every claim by running both packages.** Install
  `numpy-flint` from PyPI in a venv in a temporary directory.
- **Limits:** what is guaranteed and what is only tested, speed, platforms, and what is missing.
- **Reference:** `flint`, `flint_array` and the module's functions, grouped by what they do.
- **Rust:** no pages, only a link to `https://docs.rs/jef-flint`, which works after the release.

### Text

- Short, plain sentences, and one idea at a time. Say what to do before why. No marketing.
- Get the terms right: a flint's interval is meant to contain the exact result, `==` means "could be equal", and
  the functions are *tested* to contain it, not proven. `notes/arithmetic.md` and `notes/elementary-functions.md` say what holds.
- Don't promise what isn't true yet. The site describes 0.1.0, as it will be on release day.
- Two to four simple drawings of intervals on a number line, where they explain more than text: for example for
  overlap, order, and why `==` isn't transitive. SVG, with alt text, and readable in light and dark mode.

### Reference

- Made from the docstrings. Improve a docstring where it reads badly on the page, or where something is missing, such as what an argument
  means. That changes only text in the binding: no behaviour and no signature.
- `flint_array` can't be called to make an array, so the page must not show `(*_args, **_kwargs)`.
- No private name appears, such as `_jef_flint`.

## Tests

- **Every Python example on the site runs,** and shows what it really prints. A plain Python block that isn't tested is an
  error. This test needs no Sphinx, so it also runs in the normal suite.
- **The site builds without warnings,** the reference has every public name with a description, and every page can be reached
  from the home page. These need the `docs` group, and are skipped without it.
- **The README's Python examples** are tested too.
- In a copy without the repo, as `ci/install_and_test.py` makes, all of these are skipped and don't fail.

## Dependencies

- A `docs` group in `[dependency-groups]`, locked in `uv.lock`: `sphinx`, `furo` and `myst-parser`. Add others only with a
  reason. They may need a newer Python than 3.11: use a marker for that, and leave `requires-python` as it is.
- The package itself gets no new dependency.

## Publishing

- `docs.yml`, like jef-scad's: it builds and tests the site on every PR to `dev` or `main`, keeps the result as an artifact to
  download, and publishes it only from `main`, on a push or a manual run. Only the publishing job gets `pages: write` and
  `id-token: write`. Actions are pinned to a commit, as `notes/ci.md` says.
- **Agents can't push `.github/workflows/`.** The file goes in `ci/workflows/docs.yml`, and jef moves it on the PR's
  branch. Check it with `actionlint`, and rehearse the move in a clone.
- jef has to do this once on GitHub: Settings → Pages → Source "GitHub Actions", and then allow the branch `main` in the
  environment `github-pages`. It normally allows only the default branch, which is `dev` here. Look this up again before writing it
  down.
- `Documentation = "https://jefwagner.github.io/jef-flint/"` in `[project.urls]`.

## The README

- Shorter: PyPI keeps it for ever with 0.1.0. Keep what a flint is, the example with `0.2*3`, installation, a short example
  with arrays, the main differences from numpy, how it differs from numpy-flint, the Rust crate, and building. Link to
  the site for the rest.
- **Nothing gets lost:** all that is taken out is on the site. Go through the old README point by point to check that.
- Links are absolute, so that they work on PyPI. `twine check --strict` passes.
- The crate's README stays as it is.

## Other documents

- `docs/README.md`: how to build the site and write an example.
- `notes/releasing.md`: the setup on GitHub, and a step to look at the site after merging into `main` and before publishing the
  packages. `notes/ci.md`: the new workflow.
- `AGENTS.md` (layout, commands, test counts, status), `backlog.md`, `notes/decisions.md` and `changelog.md`.
- The PR's text starts with what jef has to do: the commands for moving the file, and the settings on GitHub. As in PR #15,
  use `git switch --detach`, because the worktree holds the branch.

## Constraints

- No new functions, no changed results, and no change to the API of either package. If writing the docs shows a bug or something confusing,
  write it down in the summary, and describe the real behaviour.
- Publish nothing: no site, no packages, no tags, no PR to `main`.
- No version of the site per release, no analytics, and nothing loaded from other sites, such as fonts or scripts.
- Don't change `.devcontainer/`, the pinned nightly, or `pxfm`.
- Generated files stay out of the repo. Browsers or other tools go in a gitignored path or a temporary directory.

## Definition of done

1. The site has all the pages above, and builds with warnings as errors.
2. The tests above pass, and fail as they should: tried with a wrong example, a public name missing from the reference, and a page
   that nothing links to.
3. `cargo test --workspace`, `uv run pytest` and `uv run pytest ci` pass, and so do the wheel with three numpy versions and the install from
   source.
4. The pages were looked at in a browser, in light and dark mode and at the width of a phone. If no browser can run here, the
   summary says so, and tells jef what to look at.
5. The README is shorter, its examples pass, and the point-by-point check found nothing lost.
6. `docs.yml` passes `actionlint`, and its commands were run here.
7. The summary has the exact steps for jef. The branch is pushed, the PR to `dev` is open, and jef has been notified once.
