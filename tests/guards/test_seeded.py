# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The guards fail on a seeded violation.

Each test copies the package, plants one violation and checks that the guard
fails on the copy.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "senselib"
sys.path.insert(0, str(ROOT / "tools"))

from check_cheap_import import loaded_forbidden  # noqa: E402
from check_core_terms import find_terms, load_allowed  # noqa: E402


@pytest.fixture
def package_copy(tmp_path: Path) -> Path:
    target = tmp_path / "src" / "senselib"
    shutil.copytree(PACKAGE, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def test_core_terms_pass_on_the_package():
    assert find_terms(PACKAGE, load_allowed()) == []


def test_core_terms_fail_on_a_seeded_term(package_copy: Path):
    (package_copy / "seeded.py").write_text('NAME = "sea_water_temperature"\n', encoding="utf-8")
    assert find_terms(package_copy, load_allowed()) == ['seeded.py:1: NAME = "sea_water_temperature"']


def test_core_terms_skip_only_the_exact_import_note(package_copy: Path):
    (package_copy / "noted.py").write_text("# Contains code from SeaSenseLib (MIT).\n", encoding="utf-8")
    (package_copy / "seeded.py").write_text("# Contains code from SeaSenseLib (MIT) and sea_water.\n",
                                            encoding="utf-8")
    assert find_terms(package_copy, load_allowed()) == [
        "seeded.py:1: # Contains code from SeaSenseLib (MIT) and sea_water."]


def test_cheap_import_fails_on_a_seeded_import(package_copy: Path, tmp_path: Path):
    fake = tmp_path / "fake" / "matplotlib"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("", encoding="utf-8")
    init = package_copy / "__init__.py"
    init.write_text(init.read_text(encoding="utf-8") + "\nimport matplotlib\n", encoding="utf-8")
    pythonpath = os.pathsep.join([str(package_copy.parent), str(fake.parent)])
    assert loaded_forbidden(pythonpath=pythonpath) == ["matplotlib"]


def _lint_imports(project: Path) -> subprocess.CompletedProcess[str]:
    pytest.importorskip("importlinter")
    shutil.copy(ROOT / "pyproject.toml", project / "pyproject.toml")
    lint = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    assert lint is not None, "lint-imports is not installed next to this Python"
    return subprocess.run(
        [lint],
        cwd=project,
        env={**os.environ, "PYTHONPATH": str(project / "src")},
        capture_output=True,
        text=True,
    )


def test_import_contracts_pass_on_the_package(package_copy: Path):
    result = _lint_imports(package_copy.parent.parent)
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_contracts_fail_on_a_seeded_domain_import(package_copy: Path):
    (package_copy / "seeded.py").write_text("import gsw\n", encoding="utf-8")
    result = _lint_imports(package_copy.parent.parent)
    assert result.returncode == 1
    assert "senselib.seeded -> gsw" in result.stdout
