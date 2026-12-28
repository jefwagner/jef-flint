"""Installs a wheel or the source package in clean environments, and runs the tests there.

    python ci/install_and_test.py wheel <dir>     # with three versions of Python and numpy
    python ci/install_and_test.py source <dir>    # compiles it, where stable Rust is the default

The tests run in a copy outside the repo, so that they import what was installed and not
`python/jef_flint`. It needs `uv`.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The oldest numpy we support, the first numpy 2, and the newest.
WHEEL_SETUPS = [("3.11", "numpy==1.23.2"), ("3.12", "numpy==2.0.*"), ("3.14", "numpy>=2")]
SOURCE_SETUPS = [("3.13", "numpy>=2")]


def run(*command, **options):
    print("+", *command, flush=True)
    subprocess.run([str(part) for part in command], check=True, **options)


def python_in(environment):
    if sys.platform == "win32":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def install_and_test(package, python, numpy, folder):
    environment, copy = folder / f"venv-{python}", folder / f"repo-{python}"
    copy.mkdir()
    shutil.copy(ROOT / "Cargo.toml", copy)
    ignored = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "tests", copy / "tests", ignore=ignored)
    # Not from inside the repo, whose rust-toolchain.toml would decide the version of Rust.
    # `only-managed` because a runner's own Python can differ from uv's.
    managed = ("--python-preference", "only-managed")
    run("uv", "venv", "--no-project", *managed, "-p", python, environment, cwd=folder)
    executable = python_in(environment)
    run("uv", "pip", "install", "-p", executable, "--only-binary", "numpy",
        "--no-cache", package, numpy, "pytest", cwd=folder)  # fmt: skip
    where = "import jef_flint, numpy; print(jef_flint.__file__, 'with numpy', numpy.__version__)"
    run(executable, "-c", where, cwd=copy)
    run(executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", cwd=copy)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["wheel", "source"])
    parser.add_argument("folder", type=Path)
    arguments = parser.parse_args()
    pattern = "*.whl" if arguments.kind == "wheel" else "*.tar.gz"
    packages = sorted(arguments.folder.resolve().glob(pattern))
    if len(packages) != 1:
        raise SystemExit(f"expected one {pattern} in {arguments.folder}, and found {len(packages)}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        folder = Path(folder).resolve()
        if arguments.kind == "source":
            if os.environ.get("RUSTUP_TOOLCHAIN"):
                raise SystemExit("RUSTUP_TOOLCHAIN is set, so this wouldn't test the default")
            command = ["rustc", "--version"]
            version = subprocess.run(
                command, cwd=folder, capture_output=True, text=True, check=True
            )
            print(version.stdout, flush=True)
            if "nightly" in version.stdout:
                raise SystemExit("the default Rust has to be stable for this test")
        setups = WHEEL_SETUPS if arguments.kind == "wheel" else SOURCE_SETUPS
        for python, numpy in setups:
            install_and_test(packages[0], python, numpy, folder)


if __name__ == "__main__":
    main()
