# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""REUSE.toml and the files that hold code from SeaSenseLib agree.

Every file with the header line that marks SeaSenseLib code is listed in an
entry of REUSE.toml with SeaSenseLib's copyright lines, every code file listed
there has that line, and every path that REUSE.toml lists exists.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = "# Contains code from SeaSenseLib (MIT)."
SCANNED = ("src", "tests", "tools")
SEASENSELIB = "SeaSenseLib contributors"


def _list(value: str | list[str]) -> list[str]:
    return [value] if isinstance(value, str) else value


def _annotations() -> list[dict]:
    return tomllib.loads((ROOT / "REUSE.toml").read_text(encoding="utf-8"))["annotations"]


def _listed_with_seasenselib() -> set[str]:
    return {path for entry in _annotations()
            if any(SEASENSELIB in line for line in _list(entry["SPDX-FileCopyrightText"]))
            for path in _list(entry["path"])}


def _marked() -> set[str]:
    found = set()
    for folder in SCANNED:
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                if MARK in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    found.add(path.relative_to(ROOT).as_posix())
    return found


def test_every_file_with_seasenselib_code_is_listed_with_its_copyright_lines():
    assert _marked() - _listed_with_seasenselib() == set()


def test_every_code_file_listed_with_seasenselib_says_so_in_its_header():
    listed_code = {path for path in _listed_with_seasenselib() if path.endswith(".py")}
    assert listed_code - _marked() == set()


def test_every_path_in_reuse_toml_exists():
    for entry in _annotations():
        for path in _list(entry["path"]):
            if any(sign in path for sign in "*?["):
                assert any(ROOT.glob(path)), f"{path} matches no file"
            else:
                assert (ROOT / path).is_file(), f"{path} does not exist"
