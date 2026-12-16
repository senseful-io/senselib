# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures: installed plugin distributions without pip, and isolated plugin state.

A distribution is a ``<name>-<version>.dist-info`` folder with ``METADATA``
and ``entry_points.txt`` next to its modules, in a folder on ``sys.path``.
``importlib.metadata`` finds it exactly as it finds a pip install.
"""

from __future__ import annotations

import importlib
import sys
import textwrap
from pathlib import Path

import pytest


class Site:
    """A folder on sys.path where tests install distributions."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def install(self, name: str, entry_points: dict[str, dict[str, str]], modules: dict[str, str]) -> None:
        for relative, source in modules.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source), encoding="utf-8")
        info = self.root / f"{name.replace('-', '_')}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n", encoding="utf-8")
        lines = []
        for group, entries in entry_points.items():
            lines.append(f"[{group}]")
            lines.extend(f"{key} = {value}" for key, value in entries.items())
        (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        importlib.invalidate_caches()


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    from senselib.registry import plugins

    before = set(sys.modules)
    declared = len(plugins._DECLARED)
    yield Site(root)
    for name in set(sys.modules) - before:
        module = sys.modules[name]
        if getattr(module, "__file__", None) and str(root) in str(module.__file__):
            del sys.modules[name]
    del plugins._DECLARED[declared:]


@pytest.fixture(autouse=True)
def isolated_declarations():
    """Decorators used in one test must not leak into the next."""
    from senselib.registry import plugins

    declared = len(plugins._DECLARED)
    yield
    del plugins._DECLARED[declared:]


@pytest.fixture
def session():
    """A session with SenseLib's built-ins and this process's declarations, and no installed plugins."""
    from senselib.registry.plugins import BUILTINS, Session

    return Session(builtins=BUILTINS, installed=False)
