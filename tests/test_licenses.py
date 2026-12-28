"""The licences of everything that is compiled into the module are in the package."""

import re
import shutil
import subprocess
import tomllib
from importlib.metadata import files
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
THIRD_PARTY = ROOT / "THIRD-PARTY-LICENSES.md"

in_the_repo = pytest.mark.skipif(
    not THIRD_PARTY.exists() or shutil.which("cargo") is None,
    reason="needs the repository and cargo",
)


def test_the_package_contains_the_licenses():
    names = {file.name for file in files("jef-flint") if "licenses" in file.parts}
    assert names == {"LICENSE", "THIRD-PARTY-LICENSES.md"}


@in_the_repo
def test_no_crate_is_missing():
    """If this fails, run scripts/third_party_licenses.py."""
    command = "cargo tree --locked -p jef-flint-py -e normal,no-proc-macro --target all"
    tree = subprocess.run(
        [*command.split(), "--prefix", "none", "--format", "{p}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    used = {tuple(line.split()[:2]) for line in tree.splitlines()}
    used = {(name, version[1:]) for name, version in used if not name.startswith("jef-flint")}
    assert len(used) > 5
    ours, std = THIRD_PARTY.read_text().split("## Rust's standard library, from ")
    assert set(re.findall(r"^### (\S+) (\S+)$", ours, re.M)) == used
    toolchain = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())
    assert std.splitlines()[0] == toolchain["toolchain"]["channel"]


@in_the_repo
def test_the_crate_has_our_license():
    crate = ROOT / "crates" / "jef-flint" / "LICENSE"
    assert crate.read_bytes() == (ROOT / "LICENSE").read_bytes()
