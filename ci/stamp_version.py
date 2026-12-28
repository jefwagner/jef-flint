"""Gives a trial build its own version: `0.1.0` becomes `0.1.0-dev.<number>`.

Python writes that as `0.1.0.dev<number>`. A file name can be used only once on TestPyPI, so
every trial needs a new version. This changes `Cargo.toml` and `Cargo.lock`, and is meant for
a runner of GitHub's, where the change is thrown away. Never commit it.

    python ci/stamp_version.py <number>
"""

import argparse
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OURS = ("jef-flint", "jef-flint-py")


def replace_once(pattern, new, text):
    text, count = re.subn(pattern, new, text, flags=re.M)
    if count != 1:
        raise SystemExit(f"expected one match of {pattern!r}, and found {count}")
    return text


def stamp(root, number):
    manifest, lock = root / "Cargo.toml", root / "Cargo.lock"
    text = manifest.read_text(encoding="utf-8")
    old = tomllib.loads(text)["workspace"]["package"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", old):
        raise SystemExit(f"the version is {old}, which can't get a dev number")
    new = f"{old}-dev.{number}"
    text = replace_once(f'^version = "{re.escape(old)}"$', f'version = "{new}"', text)
    locked = lock.read_text(encoding="utf-8")
    for name in OURS:
        entry = f'name = "{name}"\nversion = '
        locked = replace_once(f'^{entry}"{re.escape(old)}"$', f'{entry}"{new}"', locked)
    manifest.write_text(text, encoding="utf-8", newline="\n")
    lock.write_text(locked, encoding="utf-8", newline="\n")
    return new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("number", type=int)
    print("version", stamp(ROOT, parser.parse_args().number))
