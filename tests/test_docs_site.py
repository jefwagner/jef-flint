"""The documentation site builds without a warning, and its reference has every public name.

Needs the docs group: `uv sync -p 3.13 --group docs`. Without it, this is skipped.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

import jef_flint

DOCS = Path(__file__).resolve().parents[1] / "docs"
if not DOCS.is_dir():
    pytest.skip("needs the repository", allow_module_level=True)
for package in ("sphinx", "furo", "myst_parser"):
    pytest.importorskip(package, reason="needs the docs group")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("site")
    command = [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-q", "-j", "auto"]
    command += ["-d", folder / "doctrees", DOCS, folder / "html"]
    run = subprocess.run(command, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return folder / "html"


def article(page):
    """The page itself, without the menus around it."""
    return page.read_text(encoding="utf-8").split("<article", 1)[1].split("</article", 1)[0]


def test_every_public_name_is_in_the_reference_with_a_description(site):
    names = {f"jef_flint.{n}" for n in dir(jef_flint) if not n.startswith("_")}
    for cls in (jef_flint.flint, jef_flint.flint_array):
        names |= {f"jef_flint.{cls.__name__}.{n}" for n in vars(cls) if not n.startswith("_")}
    assert {"jef_flint.sin", "jef_flint.flint.lb", "jef_flint.flint_array.sum"} <= names

    described = {}
    entry = r'<dt[^>]* id="(jef_flint[^"]*)">.*?</dt>\s*<dd>(<p>\s*\S)?'
    for page in (site / "reference").glob("*.html"):
        for name, text in re.findall(entry, article(page), re.DOTALL):
            assert name not in described, f"{name} is there twice"
            described[name] = bool(text)
    assert not sorted(names - described.keys()), "not in the reference"
    assert not sorted(described.keys() - names), "not a public name"
    assert not sorted(n for n in names if not described[n]), "no description"


def test_the_reference_shows_nothing_private(site):
    for page in (site / "reference").glob("*.html"):
        text = re.sub(r"<[^>]+>", "", article(page))
        assert not re.findall(r"_jef_flint|_from_pickle|\*_", text), page.name


def test_every_page_is_reachable_from_the_home_page(site):
    seen, todo = set(), [site / "index.html"]
    while todo:
        page = todo.pop().resolve()
        if page not in seen:
            seen.add(page)
            links = re.findall(r'href="([^":#]+\.html)', article(page))
            todo += [page.parent / link for link in links]
    pages = {
        (site / path.relative_to(DOCS)).with_suffix(".html").resolve()
        for path in DOCS.rglob("*.md")
        if path != DOCS / "README.md"
    }
    assert not pages - seen, "no link leads to them"


def test_nothing_is_loaded_from_other_sites(site):
    for page in site.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        loaded = re.findall(r'<(?:script|img|iframe)[^>]* src="([^"]*)"', text)
        loaded += re.findall(r'<link[^>]* rel="stylesheet"[^>]* href="([^"]*)"', text)
        assert not [url for url in loaded if "//" in url], page.name
