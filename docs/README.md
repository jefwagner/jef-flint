# The site

Pages in Markdown (MyST), built with Sphinx and the furo theme, like those of jef-scad. From the repo's
root, with [uv](https://docs.astral.sh/uv/) and rustup:

```sh
uv sync -p 3.13 --group docs
uv run --no-sync sphinx-build -W --keep-going -d target/docs/doctrees docs target/docs/html
```

Then open `target/docs/html/index.html` in a browser. Sphinx needs Python 3.13 or later. A plain `uv sync` or
`uv run` removes the docs group again.

- **Python on a page is an `{example}`,** which the tests run. `_ext/examples.py` says how to write one. Plain
  Python fences aren't allowed, so that nothing on the site is untested.
- **Drawings of intervals** are `{intervals}` blocks; see `_ext/intervals_directive.py`.
- **The reference** is made from the docstrings, which are in `crates/jef-flint-py/src/`. A new public name
  needs a line in a page under `reference/`.
- `tests/test_docs_examples.py` runs the examples, also those of the README. `tests/test_docs_site.py` builds the site.
- `docs.yml` publishes the site from `main`; see `notes/ci.md`.
