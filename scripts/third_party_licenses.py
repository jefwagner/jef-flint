"""Writes THIRD-PARTY-LICENSES.md, the licences of everything compiled into the module.

Run it when a dependency or the Rust toolchain changes; `tests/test_licenses.py` fails until
then. It takes the texts from the sources of the crates: ours are in cargo's registry, and
those of Rust's standard library are downloaded, because rustup doesn't install them.

    python3 scripts/third_party_licenses.py
"""

import io
import json
import re
import subprocess
import tarfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What `library/std/Cargo.toml` uses on Linux, macOS and Windows, and what that uses.
STD_CRATES = [
    "addr2line",
    "adler2",
    "cfg-if",
    "foldhash",
    "gimli",
    "hashbrown",
    "libc",
    "memchr",
    "miniz_oxide",
    "object",
    "rustc-demangle",
]

# Where there is a choice, the first of these that a crate has.
FILES = [
    ("MIT", r"LICENSE-MIT(\.\w+)?"),
    ("BSL-1.0", r"LICENSE-BOOST"),
    (None, r"LICENSE(\.\w+)?"),
]


def run(*command):
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "third-party-licenses"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def choose(names, name):
    for kind, pattern in FILES:
        for file in sorted(names):
            if re.fullmatch(pattern, file):
                return kind, file
    raise SystemExit(f"no licence file in {name}")


def kind_of(text):
    """The licence of a file that doesn't say it in its name."""
    if "Redistributions in binary form" in text and "Neither the name" in text:
        return "BSD-3-Clause"
    if "Permission is hereby granted, free of charge" in text and "sublicense" in text:
        return "MIT"
    if "Permission is granted to anyone to use this software for any purpose" in text:
        return "Zlib"
    raise SystemExit("unknown licence:\n" + text[:300])


def section(name, version, offered, kind, text):
    text = text.strip("\n")
    kind = kind or kind_of(text)
    choice = f"{offered}; used here under {kind}" if offered != kind else kind
    return f"### {name} {version}\n\nLicence: {choice}\n\n```text\n{text}\n```\n"


def our_crates():
    lines = run(
        *"cargo tree --locked -p jef-flint-py -e normal,no-proc-macro --target all".split(),
        *("--prefix", "none", "--format", "{p}"),
    )
    used = {tuple(line.split()[:2]) for line in lines.splitlines()}
    metadata = json.loads(run("cargo", "metadata", "--locked", "--format-version", "1"))
    for package in sorted(metadata["packages"], key=lambda p: p["name"]):
        name, version = package["name"], package["version"]
        if (name, "v" + version) not in used or package["source"] is None:
            continue
        folder = Path(package["manifest_path"]).parent
        kind, file = choose([p.name for p in folder.iterdir()], name)
        text = (folder / file).read_text()
        yield section(name, version, package["license"], kind, text)


def std_crates(source):
    lock = tomllib.loads(download(f"{source}/library/Cargo.lock").decode())
    versions = {p["name"]: p["version"] for p in lock["package"]}
    for name in STD_CRATES:
        folder = f"{name}-{versions[name]}"
        url = f"https://static.crates.io/crates/{name}/{folder}.crate"
        with tarfile.open(fileobj=io.BytesIO(download(url))) as crate:
            names = [n.removeprefix(folder + "/") for n in crate.getnames()]
            kind, file = choose(names, name)
            text = crate.extractfile(f"{folder}/{file}").read().decode()
            manifest = tomllib.loads(crate.extractfile(f"{folder}/Cargo.toml").read().decode())
        yield section(name, versions[name], manifest["package"]["license"], kind, text)


def main():
    commit = re.search(r"commit-hash: (\w+)", run("rustc", "-vV"))[1]
    source = f"https://raw.githubusercontent.com/rust-lang/rust/{commit}"
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    parts = [
        "# Third-party licences\n",
        "The compiled module in the Python package contains code from the projects below. The\n"
        "licence of jef-flint itself is in `LICENSE`. Written by\n"
        "`scripts/third_party_licenses.py`: don't edit it by hand.\n",
        "## Crates\n",
        *our_crates(),
        f"## Rust's standard library, from {channel}\n",
        section(
            "std, core and alloc",
            f"({channel})",
            "MIT OR Apache-2.0",
            "MIT",
            download(f"{source}/LICENSE-MIT").decode(),
        ),
        section(
            "Unicode data in core",
            f"({channel})",
            "Unicode-3.0",
            "Unicode-3.0",
            download(f"{source}/LICENSES/Unicode-3.0.txt").decode(),
        ),
        section(
            "compiler_builtins",
            f"({channel})",
            "MIT AND Apache-2.0 WITH LLVM-exception",
            "both",
            download(f"{source}/library/compiler-builtins/LICENSE.txt").decode(),
        ),
        *std_crates(source),
    ]
    (ROOT / "THIRD-PARTY-LICENSES.md").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
