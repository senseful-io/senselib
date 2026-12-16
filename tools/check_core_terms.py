# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Fail if the core package names an ocean term, SeaSenseLib or an ocean library.

    python tools/check_core_terms.py [package directory]

The core knows no domain. Copyright and license header lines are skipped,
since imported files name SeaSenseLib there by law, and so is the exact line
that says a file contains SeaSenseLib's code. Any other allowed occurrence
must be listed in tools/core_terms_allowed.txt as
``<path relative to the package>: <exact line text>``, so each one is visible
in review.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TERMS = re.compile(r"sea_water|oceanogra|seasenselib|cnv_|gsw", re.IGNORECASE)
HEADER = re.compile(r"^\s*#\s*SPDX-")
IMPORT_NOTE = "# Contains code from SeaSenseLib (MIT)."
SUFFIXES = {".py", ".json", ".toml", ".txt", ".csv"}
ROOT = Path(__file__).resolve().parent.parent
ALLOWED_FILE = Path(__file__).resolve().parent / "core_terms_allowed.txt"


def load_allowed() -> set[tuple[str, str]]:
    allowed = set()
    if ALLOWED_FILE.is_file():
        for raw in ALLOWED_FILE.read_text(encoding="utf-8").splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            path, _, text = raw.partition(": ")
            allowed.add((path.strip(), text.strip()))
    return allowed


def find_terms(package: Path, allowed: set[tuple[str, str]]) -> list[str]:
    findings = []
    for path in sorted(package.rglob("*")):
        if path.suffix not in SUFFIXES or not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(package).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if HEADER.match(line) or line == IMPORT_NOTE or not TERMS.search(line):
                continue
            if (relative, line.strip()) in allowed:
                continue
            findings.append(f"{relative}:{number}: {line.strip()}")
    return findings


def main(argv: list[str]) -> int:
    package = Path(argv[1]) if len(argv) > 1 else ROOT / "src" / "senselib"
    findings = find_terms(package, load_allowed())
    if findings:
        print("The core must not name ocean terms, SeaSenseLib or ocean libraries:", file=sys.stderr)
        for finding in findings:
            print(f"  {finding}", file=sys.stderr)
        print(
            "Move the term into a domain package, or, if it is a neutral table entry, "
            f"list the line in {ALLOWED_FILE.relative_to(ROOT)}.",
            file=sys.stderr,
        )
        return 1
    print(f"No ocean terms in {package}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
