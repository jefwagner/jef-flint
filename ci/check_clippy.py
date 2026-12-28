"""Fails if clippy has more warnings than the known ones, which are all in the core.

    python ci/check_clippy.py
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWN = 6


def warnings(lines):
    """The warnings with a place in the code, each once, from cargo's JSON messages."""
    found = {}
    for line in lines:
        message = json.loads(line)
        if message["reason"] != "compiler-message":
            continue
        message = message["message"]
        if message["level"] in ("warning", "error") and message["spans"]:
            found[message["rendered"]] = None
    return list(found)


def main():
    command = "cargo clippy --locked --workspace --message-format=json".split()
    # A failure is handled below, after showing the messages.
    result = subprocess.run(
        command, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", check=False
    )
    found = warnings(result.stdout.splitlines())
    print(*found, sep="\n")
    print(f"{len(found)} warnings, {KNOWN} known")
    if result.returncode or len(found) > KNOWN:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
