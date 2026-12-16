# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Fail if ``import senselib`` loads a heavy, optional or domain library.

    python tools/check_cheap_import.py

Imports senselib in a fresh interpreter, as installed in the current
environment, and lists which forbidden modules ended up in ``sys.modules``.
"""

from __future__ import annotations

import os
import subprocess
import sys

FORBIDDEN = (
    "matplotlib",
    "pint",
    "netCDF4",
    "openpyxl",
    "scipy",
    "seasenselib",
    "senselib_ocean",
    "gsw",
    "pycnv",
    "mhkit",
    "dolfyn",
    "pyrsktools",
    "seabirdscientific",
)


def loaded_forbidden(python: str = sys.executable, pythonpath: str | None = None) -> list[str]:
    """Return the forbidden top-level modules that ``import senselib`` loads."""
    env = dict(os.environ)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    result = subprocess.run(
        [python, "-c", "import senselib, sys; print('\\n'.join(sys.modules))"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    loaded = {name.split(".", 1)[0] for name in result.stdout.split()}
    return sorted(set(FORBIDDEN) & loaded)


def main() -> int:
    found = loaded_forbidden()
    if found:
        print(f"'import senselib' loads {', '.join(found)}.", file=sys.stderr)
        print("Move those imports inside the functions that need them.", file=sys.stderr)
        return 1
    print("'import senselib' loads no heavy, optional or domain library.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
