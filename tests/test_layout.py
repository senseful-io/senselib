# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The package keeps its layout.

The root of the package holds only ``__init__.py``, ``__main__.py``,
``_version.py``, ``py.typed`` and the two modules that code imports by name,
``contracts.py`` and ``errors.py``; everything else is in a folder. The
folders of built-in plugins, ``readers``, ``writers`` and ``plotters``, hold
only ``__init__.py`` and one module per built-in plugin. Helpers go in a
subfolder named ``common``. Built-in plugins do not import each other: every
module in those folders imports from SenseLib only ``contracts``, ``errors``
and its own folder's ``common``. The check reads the imports of every module
there, so a new plugin is covered without a list.
"""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

from senselib.registry.plugins import BUILTINS

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "senselib"
KIND_FOLDERS = {"reader": "readers", "writer": "writers", "plotter": "plotters"}
ROOT_FILES = {"__init__.py", "__main__.py", "_version.py", "py.typed", "contracts.py", "errors.py"}


def _module(target: str) -> str:
    """The module of a BUILTINS entry such as ``senselib.readers.csv:CsvReader``."""
    return target.partition(":")[0]


def _senselib_imports(source: str, package: str) -> list[tuple[int, str]]:
    """Line and absolute name of everything from SenseLib that the source imports, also inside functions.

    ``package`` is the package that holds the module. ``from X import a`` gives
    ``X.a``, since ``a`` may be a module.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
            found += [(node.lineno, f"{base}.{alias.name}") for alias in node.names]
    return sorted((line, name) for line, name in found if name.partition(".")[0] == "senselib")


def test_the_package_root_holds_only_its_entry_files_contracts_and_errors():
    files = {path.name for path in PACKAGE.iterdir() if path.is_file()}
    assert files == ROOT_FILES, f"move {', '.join(sorted(files - ROOT_FILES)) or '-'} into a folder"


def test_every_built_in_plugin_kind_has_a_folder():
    assert set(BUILTINS) <= set(KIND_FOLDERS)


def test_every_built_in_plugin_is_in_the_folder_of_its_kind():
    for kind, entries in BUILTINS.items():
        for key, target in entries.items():
            folder, _, name = _module(target).removeprefix("senselib.").rpartition(".")
            assert folder == KIND_FOLDERS[kind], f"the {kind} '{key}' is not in {KIND_FOLDERS[kind]}/: {target}"
            assert (PACKAGE / folder / f"{name}.py").is_file(), target


def test_the_plugin_folders_hold_only_built_in_plugins_and_common():
    named = {_module(target) for entries in BUILTINS.values() for target in entries.values()}
    for folder in KIND_FOLDERS.values():
        modules = {f"senselib.{folder}.{path.stem}" for path in (PACKAGE / folder).glob("*.py")
                   if path.name != "__init__.py"}
        assert modules - named == set(), (f"{folder}/ holds modules that are no built-in plugin; "
                                          f"move helpers to {folder}/common/")
        folders = {path.name for path in (PACKAGE / folder).iterdir() if path.is_dir()} - {"common", "__pycache__"}
        assert folders == set(), f"{folder}/ holds folders other than common/"


def test_built_in_plugins_import_from_senselib_only_contracts_errors_and_their_own_common():
    wrong = []
    for folder in KIND_FOLDERS.values():
        allowed = ("senselib.contracts", "senselib.errors", f"senselib.{folder}.common")
        for path in sorted((PACKAGE / folder).rglob("*.py")):
            package = ".".join(path.parent.relative_to(PACKAGE.parent).parts)
            for line, name in _senselib_imports(path.read_text(encoding="utf-8"), package):
                if not any(name == prefix or name.startswith(prefix + ".") for prefix in allowed):
                    wrong.append(f"{path.relative_to(PACKAGE.parent)}:{line} imports {name}")
    assert wrong == [], ("built-in plugins import from SenseLib only contracts, errors and their own "
                         "common/:\n" + "\n".join(wrong))


def test_the_import_check_finds_relative_absolute_and_nested_imports():
    source = """\
from . import netcdf
from .netcdf import NetCdfReader
import senselib.writers.csv
from senselib.plotters import time_series
from ..contracts import Reader
from .common import helpers
import numpy as np


def later():
    from ..pipeline import utils
"""
    assert _senselib_imports(source, "senselib.readers") == [
        (1, "senselib.readers.netcdf"),
        (2, "senselib.readers.netcdf.NetCdfReader"),
        (3, "senselib.writers.csv"),
        (4, "senselib.plotters.time_series"),
        (5, "senselib.contracts.Reader"),
        (6, "senselib.readers.common.helpers"),
        (11, "senselib.pipeline.utils"),
    ]
