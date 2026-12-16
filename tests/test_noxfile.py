# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The nox sessions ``wheel`` and ``lint``.

``wheel`` builds in its own folder and keeps only the checked pair. ``lint``
validates CITATION.cff with cffconvert, which the lint group installs.

``noxfile.py`` is loaded with a stand-in for nox, and each session runs with a
stand-in session whose ``uv build`` writes a small sdist and wheel.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
import tomllib
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def noxfile(monkeypatch, tmp_path):
    stand_in = types.ModuleType("nox")
    stand_in.options = types.SimpleNamespace()
    stand_in.session = lambda **kwargs: (lambda function: function)
    stand_in.Session = object
    monkeypatch.setitem(sys.modules, "nox", stand_in)
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "automatic")
    spec = importlib.util.spec_from_file_location("noxfile_under_test", ROOT / "noxfile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path / "checkout")
    return module


class Session:
    def __init__(self, tmp: Path, posargs: list[str], failing: str | None = None) -> None:
        self.tmp, self.posargs, self.failing = tmp, posargs, failing
        self.built_in: Path | None = None
        self.runs: list[tuple[str, ...]] = []

    def create_tmp(self) -> str:
        self.tmp.mkdir(parents=True, exist_ok=True)
        return str(self.tmp)

    def run(self, *args, external=False) -> None:
        self.runs.append(args)
        if args[:2] == ("uv", "build"):
            self.built_in = Path(args[args.index("--out-dir") + 1])
            self.built_in.mkdir(parents=True, exist_ok=True)
            with tarfile.open(self.built_in / "senselib-9.9.9.tar.gz", "w:gz") as archive:
                member = tarfile.TarInfo("senselib-9.9.9/README.md")
                member.size = 2
                archive.addfile(member, io.BytesIO(b"ok"))
            (self.built_in / "senselib-9.9.9-py3-none-any.whl").write_bytes(b"wheel")
        if args[0] == self.failing:
            raise RuntimeError(f"{self.failing} failed")

    def install(self, *args) -> None:
        pass

    def chdir(self, path) -> None:
        pass

    def log(self, text) -> None:
        pass


def test_the_checked_pair_is_copied_and_nothing_else_in_the_folder_is_touched(noxfile, tmp_path):
    keep = tmp_path / "dist"
    keep.mkdir()
    (keep / "notes.txt").write_text("mine", encoding="utf-8")
    (keep / "senselib-0.0.0-py3-none-any.whl").write_bytes(b"older")
    session = Session(tmp_path / "session", [str(keep)])
    noxfile.wheel(session)
    assert session.built_in.is_relative_to(session.tmp)
    assert sorted(p.name for p in keep.iterdir()) == [
        "notes.txt", "senselib-0.0.0-py3-none-any.whl", "senselib-9.9.9-py3-none-any.whl", "senselib-9.9.9.tar.gz"]
    assert (keep / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert (keep / "senselib-0.0.0-py3-none-any.whl").read_bytes() == b"older"
    assert (keep / "senselib-9.9.9-py3-none-any.whl").read_bytes() == b"wheel"


@pytest.mark.parametrize("failing", ["python", "pytest"])
def test_nothing_is_copied_when_a_check_fails(noxfile, tmp_path, failing):
    keep = tmp_path / "dist"
    keep.mkdir()
    (keep / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(RuntimeError, match=f"{failing} failed"):
        noxfile.wheel(Session(tmp_path / "session", [str(keep)], failing=failing))
    assert [p.name for p in keep.iterdir()] == ["notes.txt"]


def test_a_second_build_replaces_the_first_in_the_session_folder(noxfile, tmp_path):
    session = Session(tmp_path / "session", [])
    noxfile.wheel(session)
    noxfile.wheel(session)
    assert sorted(p.name for p in session.built_in.iterdir()) == [
        "senselib-9.9.9-py3-none-any.whl", "senselib-9.9.9.tar.gz"]


def test_lint_validates_the_citation_file_with_cffconvert_from_the_lint_group(noxfile, tmp_path, monkeypatch):
    monkeypatch.setattr(noxfile, "_install", lambda session, *args: None)
    session = Session(tmp_path / "session", [])
    noxfile.lint(session)
    assert ("cffconvert", "--validate", "-i", "CITATION.cff") in session.runs
    with (ROOT / "pyproject.toml").open("rb") as handle:
        lint_group = tomllib.load(handle)["dependency-groups"]["lint"]
    assert any(requirement.startswith("cffconvert") for requirement in lint_group)
