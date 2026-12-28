"""Decides whether something may be published.

    python ci/check_release.py ref               # may this branch or tag be published?
    python ci/check_release.py packages <dir>    # are these the packages to publish?

`ref` is for GitHub Actions, and reads what started the workflow from the environment. A start
by hand has to be on `main`. A tag has to be `v` and the version in `Cargo.toml`, on a commit that
is on `main`.
"""

import argparse
import email
import io
import os
import re
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

WHEELS = {
    "Linux x86-64": r"manylinux2014_x86_64\.manylinux_2_17_x86_64",
    "Linux ARM": r"manylinux2014_aarch64\.manylinux_2_17_aarch64",
    "macOS Intel": r"macosx_10_\d+_x86_64",
    "macOS Apple Silicon": r"macosx_11_0_arm64",
    "Windows x86-64": r"win_amd64",
}


def cargo_version(root=ROOT):
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    return manifest["workspace"]["package"]["version"]


def python_version(version):
    """The version as Python writes it: `0.1.0-dev.5` is `0.1.0.dev5`."""
    return version.replace("-dev.", ".dev")


def is_on_main(root):
    # HEAD and not GITHUB_SHA, which can be the tag instead of its commit.
    command = ["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"]
    code = subprocess.run(command, cwd=root, check=False).returncode
    if code not in (0, 1):
        raise SystemExit("git can't compare this commit with origin/main")
    return code == 0


def check_ref(event, ref, root=ROOT):
    """Says why this can't be published, or gives None."""
    if event == "workflow_dispatch":
        return None if ref == "refs/heads/main" else f"start this on main, and not on {ref}"
    if event != "push" or not ref.startswith("refs/tags/v"):
        return f"nothing is published for {event} of {ref}"
    expected = "refs/tags/v" + cargo_version(root)
    if ref != expected:
        return f"the tag is {ref}, but the version in Cargo.toml needs {expected}"
    return None if is_on_main(root) else f"the commit of {ref} is not on main"


def version_inside(path):
    """The name and version in the package's own metadata."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            (name,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            data = wheel.read(name)
    else:
        with tarfile.open(path) as source:
            (name,) = [n for n in source.getnames() if re.fullmatch(r"[^/]+/PKG-INFO", n)]
            data = source.extractfile(name).read()
    fields = email.message_from_binary_file(io.BytesIO(data))
    return fields["Name"], fields["Version"]


def check_packages(folder, version):
    """Lists what is wrong with the packages: a wheel for each platform, one source package."""
    problems = []
    base = re.escape(f"jef_flint-{version}")
    expected = {name: f"{base}-cp311-abi3-{tag}\\.whl" for name, tag in WHEELS.items()}
    expected["source"] = f"{base}\\.tar\\.gz"
    files = sorted(path for path in Path(folder).rglob("*") if path.is_file())
    left = list(files)
    for name, pattern in expected.items():
        found = [path for path in files if re.fullmatch(pattern, path.name)]
        if len(found) != 1:
            problems.append(f"{name}: expected one package, and found {len(found)}")
        left = [path for path in left if path not in found]
    problems += [f"unexpected file: {path.name}" for path in left]
    for path in files:
        if path not in left:
            inside = version_inside(path)
            if inside != ("jef-flint", version):
                problems.append(f"{path.name}: the metadata says {inside}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ref")
    commands.add_parser("packages").add_argument("folder", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "ref":
        problem = check_ref(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"])
        problems = [problem] if problem else []
    else:
        problems = check_packages(arguments.folder, python_version(cargo_version()))
    if problems:
        raise SystemExit("not ready to publish:\n" + "\n".join(problems))
    print("ready to publish", python_version(cargo_version()))


if __name__ == "__main__":
    main()
