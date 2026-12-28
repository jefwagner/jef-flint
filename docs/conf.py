"""Sphinx configuration of the jef-flint site. `docs/README.md` says how to build it."""

import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_ext"))

project = "jef-flint"
author = "Jef Wagner"
copyright = "2026, Jef Wagner"
_cargo = tomllib.loads((HERE.parent / "Cargo.toml").read_text(encoding="utf-8"))
release = version = _cargo["workspace"]["package"]["version"]

extensions = ["myst_parser", "sphinx.ext.autodoc", "example_directive", "intervals_directive"]
exclude_patterns = ["README.md", "_ext"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# The reference comes from the docstrings of the compiled module, so it has to be installed.
autodoc_member_order = "bysource"
toc_object_entries_show_parents = "hide"
default_role = "code"  # the docstrings write code in single backticks


def _no_call_for_flint_array(app, what, name, obj, options, args, returns):
    """`flint_array(...)` only raises an error, so the reference shows no arguments."""
    if name == "jef_flint.flint_array":
        return "", None
    return None


def setup(app):
    app.connect("autodoc-process-signature", _no_call_for_flint_array)


html_theme = "furo"
html_title = "jef-flint"
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_copy_source = False
html_show_sourcelink = False
html_theme_options = {
    "source_repository": "https://github.com/jefwagner/jef-flint/",
    "source_branch": "main",
    "source_directory": "docs/",
}
