# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Packaging checks that run with the normal tests: the version, a cheap import, and the public names.

The version comes from the installed metadata, and from the source checkout's
pyproject.toml only when the package lies in ``src/senselib`` below it.

``import senselib`` loads no heavy library and no other SenseLib module. Its
public names, and the modules ``contracts`` and ``errors``, load on first use;
``dir(senselib)`` lists exactly these, and the imports for type checkers name
the same objects as the lazy names.

The check of a built wheel parses every JSON resource, in folders at any depth.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

import senselib
from senselib import _version

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from check_cheap_import import loaded_forbidden  # noqa: E402
from check_wheel import json_resources  # noqa: E402


def test_version_matches_pyproject():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        expected = tomllib.load(handle)["project"]["version"]
    assert senselib.__version__ == expected
    assert senselib.get_version() == expected


UNPACKED = """
import json, subprocess, sys
from importlib.metadata import version
sys.path.insert(0, sys.argv[1])
import senselib
from senselib.__main__ import main
data = senselib.read(sys.argv[2])
try:
    sys.argv = ["senselib", "--version"]
    main()
except SystemExit:
    pass
print(json.dumps({"metadata": version("senselib"), "public": senselib.__version__, "file": senselib.__file__,
                  "processor": data.attrs["processor_version"], "history": data.attrs["history"]}))
"""


def test_a_wheel_unpacked_below_a_project_with_another_version_keeps_its_own(tmp_path):
    project = tmp_path / "project"
    site = project / ".venv" / "lib" / "python3" / "site-packages"
    site.mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nname = "senselib"\nversion = "0.0.2"\n', encoding="utf-8")
    shutil.copytree(Path(senselib.__file__).parent, site / "senselib", ignore=shutil.ignore_patterns("__pycache__"))
    info = site / "senselib-0.0.1+unpacked.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: senselib\nVersion: 0.0.1+unpacked\n", encoding="utf-8")
    station = tmp_path / "station.csv"
    station.write_text("time,temperature [degree_C]\n2026-11-10T10:00,4.5\n", encoding="utf-8")
    run = subprocess.run([sys.executable, "-I", "-c", UNPACKED, str(site), str(station)], capture_output=True,
                         text=True, check=False, timeout=120, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    found = json.loads(lines[-1])
    assert Path(found["file"]).is_relative_to(site)
    assert found["metadata"] == found["public"] == found["processor"] == "0.0.1+unpacked"
    assert "v0.0.1+unpacked" in found["history"]
    assert lines[0] == "senselib 0.0.1+unpacked"


def test_the_checkout_version_is_read_only_from_src_senselib_below_it(tmp_path):
    def layout(*parts: str, name: str = "senselib") -> Path:
        package = tmp_path.joinpath(*parts)
        package.mkdir(parents=True)
        root = package.parent.parent if package.parent.name == "src" else tmp_path / parts[0]
        (root / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "9.9.9"\n', encoding="utf-8")
        return package

    assert _version._find_project_version(layout("checkout", "src", "senselib")) == "9.9.9"
    assert _version._find_project_version(layout("project", ".venv", "lib", "site-packages", "senselib")) is None
    assert _version._find_project_version(layout("other", "src", "senselib", name="other")) is None
    assert _version._find_project_version(tmp_path / "nowhere" / "src" / "senselib") is None


@pytest.mark.parametrize("metadata, checkout, expected", [
    ("1.2.3", "9.9.9", "1.2.3"),
    (None, "9.9.9", "9.9.9"),
    (None, None, "unknown"),
])
def test_the_installed_metadata_comes_before_the_checkout(monkeypatch, metadata, checkout, expected):
    def installed(name):
        if metadata is None:
            raise PackageNotFoundError(name)
        return metadata

    monkeypatch.setattr(_version, "package_version", installed)
    monkeypatch.setattr(_version, "_find_project_version", lambda: checkout)
    assert _version.get_version.__wrapped__() == expected


def test_import_senselib_is_cheap():
    assert loaded_forbidden() == []


def test_import_senselib_loads_no_plugin_and_no_other_senselib_module():
    code = ("import senselib, sys; dir(senselib); "
            "print(' '.join(sorted(m for m in sys.modules if m.split('.')[0] == 'senselib')))")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert run.stdout.split() == ["senselib", "senselib._version"]


def test_dir_lists_the_public_names_and_nothing_else():
    assert dir(senselib) == sorted([*senselib.__all__, "contracts", "errors"])
    for name in dir(senselib):
        assert getattr(senselib, name) is not None, name


def test_contracts_and_errors_load_on_first_access_after_a_bare_import():
    code = """
import json, sys
import senselib
loaded = lambda: sorted(m for m in sys.modules if m.split(".")[0] == "senselib")
before = loaded()
try:
    raise senselib.errors.SenseLibError("x")
except senselib.errors.SenseLibError:
    caught = True
reader = senselib.contracts.Reader
print(json.dumps({"before": before, "after": loaded(), "caught": caught,
                  "same": senselib.errors is sys.modules["senselib.errors"]
                          and reader is sys.modules["senselib.contracts"].Reader}))
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    result = json.loads(run.stdout)
    assert result["before"] == ["senselib", "senselib._version"]
    assert result["after"] == ["senselib", "senselib._version", "senselib.contracts", "senselib.errors"]
    assert result["caught"] and result["same"]


def test_type_checkers_see_each_lazy_name_from_its_module():
    tree = ast.parse((ROOT / "src" / "senselib" / "__init__.py").read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
    seen, modules = {}, set()
    for node in block.body:
        assert isinstance(node, ast.ImportFrom) and node.level == 1, ast.unparse(node)
        for alias in node.names:
            assert alias.asname == alias.name, f"re-export {alias.name} as {alias.name}"
            if node.module is None:
                modules.add(alias.name)
            else:
                seen[alias.name] = f"senselib.{node.module}"
    assert seen == senselib._LAZY
    assert modules == set(senselib._MODULES) == {"contracts", "errors"}


def test_the_wheel_check_parses_every_json_resource_in_folders_at_any_depth():
    folder = ROOT / "src" / "senselib" / "resources"
    parsed, problems = json_resources(folder)
    assert problems == []
    assert parsed == sorted(f"resources/{path.relative_to(folder).as_posix()}" for path in folder.rglob("*.json"))
    assert any(path.count("/") > 2 for path in parsed)


def test_the_wheel_check_names_each_json_resource_that_does_not_parse(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "top.json").write_text("{}", encoding="utf-8")
    (tmp_path / "a" / "b" / "broken.json").write_text('{"x": }', encoding="utf-8")
    (tmp_path / "a" / "b" / "latin.json").write_bytes(b'"\xe9"')
    parsed, problems = json_resources(tmp_path)
    assert parsed == ["resources/top.json"]
    assert [problem.split(" is not valid JSON: ")[0] for problem in problems] == [
        "resources/a/b/broken.json", "resources/a/b/latin.json"]


def test_the_wheel_check_reports_a_folder_without_json(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("{", encoding="utf-8")
    assert json_resources(tmp_path) == ([], ["no JSON file found below resources"])
