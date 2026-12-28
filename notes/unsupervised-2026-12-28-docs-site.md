# Run summary: a documentation site

**Status:** done. Branch `agent/2026-12-28-docs-site`, from `dev`. The goal is in `notes/goal-2026-12-28-docs-site.md`.
**Nothing is published:** the site goes live when `dev` is merged into `main`.

## What jef has to do

**1. Move the workflow file,** on the host, in the repo:

```sh
git fetch
git switch --detach origin/agent/2026-12-28-docs-site
git mv ci/workflows/docs.yml .github/workflows/docs.yml
git commit -m "Move the docs workflow to where GitHub runs it"
git push origin HEAD:agent/2026-12-28-docs-site
git switch dev
```

The PR then gets a check "Build the site". "Publish the site" is skipped until `main`.

**2. Look at the site in a browser.** No browser could run in the container, so **nobody has seen the pages yet.** Download
the artifact `github-pages` from the run of "Docs", unzip it, unpack the `artifact.tar` in it, and open `index.html`. Or build it with the two
commands in `docs/README.md`. Look at:

- light and dark mode, with the button at the top right, above all the drawings in "Comparing" and "Sums and products";
- a narrow window, for the tables in "Coming from numpy" and "Coming from numpy-flint";
- the text itself, and the README.

**3. Before release day, on GitHub:**

- Settings → Pages → Source: "GitHub Actions".
- Settings → Environments → `github-pages` → "Deployment branches and tags": add `main`. GitHub normally allows only the
  default branch, `dev`, and then publishing is refused.

## What was done

- **The site,** in `docs/`: home, tutorial, six guides, "Coming from numpy", "Coming from numpy-flint", limits and reference.
  It follows jef-scad, with its `{example}` block.
- **The tutorial** is about points on the edge between two triangles. With floats, 5 of 11 points are in neither. With flints
  all are found, also with large map coordinates, where a fixed tolerance fails.
- **Drawings of intervals** are made from a few numbers in the page, and take their colors from the theme.
- **The README** went from about 1280 to 560 words. Everything taken out is on the site: I compared them point by point.
- **`docs.yml`** builds and tests the site for every PR, and publishes it from `main`.
- **Three docstrings** were changed a little (`hypot`, `expm1`, `log1p`). No behaviour changed.

## Test results

- `cargo test --workspace`: 532 passed, and 8 doc tests. `uv run pytest`: 878 passed, and the site's test skipped, because it needs the docs
  group. `uv run pytest ci`: 20 passed.
- With the docs group: 21 passed, 4 of them on the built site. It builds without warnings.
- A wrong example, a missing name and a page without a link to it each make a test fail.
- The wheel with three numpy versions and the install from source: 859 passed each. The 4 skipped need the repo.
- `cargo publish --dry-run` and `twine check --strict` pass. PyPI's sidebar will have the link.
- `docs.yml` passes `actionlint`, also after moving it, and its commands ran in a fresh clone.
- "Coming from numpy-flint" was checked by running numpy-flint 0.5.0 beside jef-flint.
- **Links that don't work yet:** those to `main`, to the site, and to docs.rs. They need the release.
- **The drawings** were rendered on their own in light and dark colors, and looked right.

## What I noticed

Not changed, because the goal says so. The first two are in the backlog.

- **`a == [1, 2]` with a list is just `False`,** while `a + [1, 2]` raises an error. That is easy to miss. The site says so.
- **`+a` raises `TypeError`,** although `-a` works.
- **numpy-flint 0.5.0** has fixed what `notes/first-binding.md` says about 0.4.0: the wrong division, the `SystemError`, and
  `flint(1) == "1"`.
- **`UV_PROJECT_ENVIRONMENT` is `/workspace/.venv`** in the container, so all worktrees share one environment. Two `uv run` at the same
  time with different versions of Python break each other. Setting it to another folder for one of them helps.

## Next steps

1. The three points above.
2. The release, by `notes/releasing.md`.

## Spend

Not metered: this ran in Claude Code on jef's plan.

## For the catalog

- jef-flint has a documentation site like jef-scad's, at `https://jefwagner.github.io/jef-flint/` from release day on.
