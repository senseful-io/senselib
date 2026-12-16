# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""Version helpers for SenseLib.

The version comes from the metadata of the installed distribution. Without
it, as when the package is imported from SenseLib's source checkout, it comes
from the checkout's pyproject.toml: the one that names senselib and sits above
``src/senselib``. No other pyproject.toml is read.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Dict, Optional


PACKAGE_NAME = "senselib"


def _load_project_table(pyproject_path: Path) -> Dict[str, str]:
    """Load the PEP 621 project table from pyproject.toml."""
    import tomllib

    with pyproject_path.open("rb") as handle:
        project = tomllib.load(handle).get("project", {})
    return {
        key: value
        for key, value in project.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _read_pyproject_version(pyproject_path: Path) -> Optional[str]:
    """Read the package version from a pyproject.toml file."""
    project = _load_project_table(pyproject_path)

    if project.get("name") != PACKAGE_NAME:
        return None

    version = project.get("version")
    if version is None:
        return None

    return str(version)


def _find_project_version(package_dir: Optional[Path] = None) -> Optional[str]:
    """The version in the pyproject.toml of SenseLib's source checkout, when the package lies in one.

    The package then sits in ``<checkout>/src/senselib``, and
    ``<checkout>/pyproject.toml`` names senselib. A pyproject.toml elsewhere
    above the package, as that of a project whose environment holds an
    installed senselib, is not read.
    """
    package = Path(__file__).resolve().parent if package_dir is None else package_dir
    if package.parent.name != "src":
        return None
    pyproject_path = package.parent.parent / "pyproject.toml"
    if not pyproject_path.is_file():
        return None
    try:
        return _read_pyproject_version(pyproject_path)
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_version() -> str:
    """Return the current SenseLib version: from the installed metadata, else from the source checkout."""
    try:
        return package_version(PACKAGE_NAME)
    except PackageNotFoundError:
        pass

    project_version = _find_project_version()
    if project_version is not None:
        return project_version
    return "unknown"


__version__ = get_version()


__all__ = ["PACKAGE_NAME", "__version__", "get_version"]
