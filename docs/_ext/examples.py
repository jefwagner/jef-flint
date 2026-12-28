"""The site's examples: found in the pages, run, and handed to the tests and to the build.

Every Python example on the site is an `{example}` block in a page under `docs/`:

    ```{example}
    :output:
    print(flint(0.2) * 3 == flint(0.6))
    ```

The blocks of one page run in order and share their names, as a reader would type them.
`tests/test_docs_examples.py` runs them, and the build (`example_directive.py`) runs them again
for what it shows. No Sphinx is needed here. Adapted from jef-scad.

Options, each on a line of its own at the top of the block:

- `output`: show what the block prints. A block that prints needs it.
- `raises`: the error the block ends in; its type and message are shown.
"""

import contextlib
import io
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOCS = Path(__file__).resolve().parents[1]
OPTIONS = {"output", "raises"}

_BLOCK = re.compile(r"^```\{example\}[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
_OPTION = re.compile(r":([a-z]+):[ \t]*(.*)")


@dataclass
class Example:
    """One `{example}` block, and after `run_page`, what came of it."""

    page: Path
    number: int
    line: int
    code: str
    options: dict[str, str]
    output: str = ""
    error: str = ""

    @property
    def where(self) -> str:
        return f"{self.page.relative_to(DOCS).as_posix()}:{self.line} (example {self.number})"


class ExampleError(Exception):
    """An example that doesn't do what its page says."""


def pages() -> list[Path]:
    """The site's Markdown pages."""
    return sorted(p for p in DOCS.rglob("*.md") if not p.relative_to(DOCS).parts[0].startswith("_"))


def read_page(page: Path) -> list[Example]:
    """The page's examples, in order."""
    text = page.read_text(encoding="utf-8")
    found = []
    for number, match in enumerate(_BLOCK.finditer(text), start=1):
        lines = match[1].splitlines(keepends=True)
        options = {}
        while lines and (option := _OPTION.fullmatch(lines[0].rstrip("\n"))):
            options[option[1]] = option[2].strip()
            lines.pop(0)
        code = "".join(lines).strip("\n") + "\n"
        line = text.count("\n", 0, match.start()) + 1
        example = Example(page, number, line, code, options)
        if unknown := options.keys() - OPTIONS:
            raise ExampleError(f"{example.where}: unknown options {sorted(unknown)}")
        found.append(example)
    return found


@contextlib.contextmanager
def _inside(folder: Path) -> Iterator[None]:
    before = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def run_page(page: Path, folder: Path) -> list[Example]:
    """Run the page's examples in the empty `folder`; raise `ExampleError` if one is wrong."""
    examples = read_page(page)
    names: dict[str, Any] = {"__name__": "example"}
    with _inside(folder):
        for example in examples:
            _run(example, names)
    return examples


def _run(example: Example, names: dict[str, Any]) -> None:
    options, printed = example.options, io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(example.code, example.where, "exec"), names)
    except Exception as error:
        if type(error).__name__ != options.get("raises"):
            raise ExampleError(f"{example.where}: {type(error).__name__}: {error}") from error
        example.error = f"{type(error).__name__}: {error}"
    else:
        if "raises" in options:
            raise ExampleError(f"{example.where}: no {options['raises']} was raised")
    example.output = printed.getvalue()
    if bool(example.output) != ("output" in options):
        raise ExampleError(f"{example.where}: `output` and what it prints don't match")
