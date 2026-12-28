"""Every Python example on the documentation site and in the README runs.

`docs/_ext/examples.py` finds and runs the `{example}` blocks; the site's build uses the same
code. No Sphinx is needed here.
"""

import doctest
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
if not DOCS.is_dir():
    pytest.skip("needs the repository", allow_module_level=True)
sys.path.insert(0, str(DOCS / "_ext"))

import examples


def _pages():
    for page in examples.pages():
        if examples.read_page(page):
            yield pytest.param(page, id=page.relative_to(DOCS).as_posix())


@pytest.mark.parametrize("page", list(_pages()))
def test_the_examples_of_a_page_run(page, tmp_path):
    examples.run_page(page, tmp_path)


def test_no_page_has_python_that_is_not_an_example():
    fence = r"^\s*(?:```|~~~|:::)\s*\{?(?:python|py|pycon|code|code-block)\b.*"
    untested = [
        f"{page.relative_to(DOCS).as_posix()}: {found}"
        for page in examples.pages()
        for found in re.findall(fence, page.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    assert not untested, "write it as an {example}, which the tests run"


@pytest.mark.parametrize(
    "block, message",
    [
        ("1 / 0", "ZeroDivisionError"),
        (":raises: ValueError\n1 / 0", "ZeroDivisionError"),
        (":raises: ValueError\nx = 1", "no ValueError"),
        ("print(1)", "don't match"),
        (":output:\nx = 1", "don't match"),
        (":outptu:\nprint(1)", "unknown options"),
    ],
)
def test_a_wrong_example_is_an_error(block, message, tmp_path, monkeypatch):
    monkeypatch.setattr(examples, "DOCS", tmp_path)
    page = tmp_path / "page.md"
    page.write_text(f"```{{example}}\n{block}\n```\n", encoding="utf-8")
    with pytest.raises(examples.ExampleError, match=message):
        examples.run_page(page, tmp_path)


def test_the_readme():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    assert all(block.startswith(">>> ") for block in blocks)
    test = doctest.DocTestParser().get_doctest("\n".join(blocks), {}, "README.md", None, 0)
    assert len(test.examples) > 10
    runner = doctest.DocTestRunner()
    runner.run(test)
    assert runner.summarize().failed == 0
