# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Tables that ship inside a package, as JSON.

SenseLib's own tables and presets are in ``senselib.resources``. An
application that runs SenseLib can keep its tables in a package of its own,
and name that package.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any


def load_json(path: str, package: str = "senselib.resources") -> dict[str, Any]:
    """Load a JSON table that ships inside a package.

    Parameters
    ----------
    path : str
        The file's path inside the package, such as ``"presets/default.json"``.
    package : str, default "senselib.resources"
        The package that holds the file.

    Returns
    -------
    dict
        The table.
    """
    with resources.files(package).joinpath(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = ["load_json"]
