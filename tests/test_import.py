import importlib.metadata
import tomllib
from pathlib import Path

import jef_flint
from jef_flint import _jef_flint

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_the_crate():
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text())
    assert jef_flint.__version__ == cargo["workspace"]["package"]["version"]


def test_version_matches_the_installed_package():
    # Cargo writes the version of a trial build as 0.1.0-dev.5, and Python as 0.1.0.dev5.
    version = jef_flint.__version__.replace("-dev.", ".dev")
    assert version == importlib.metadata.version("jef-flint")


def test_version_comes_from_the_compiled_module():
    assert jef_flint.__version__ is _jef_flint.__version__
