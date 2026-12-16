# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Check an installed senselib wheel from outside the source tree.

    python -I tools/check_wheel.py

Run in a fresh environment that has only the wheel installed. Checks that the
package imports, that its license files and notice are in the distribution,
that it holds no examples, that every JSON resource parses, in folders at any
depth, and that no plugin package is installed alongside it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.resources
import json
import sys
from importlib.resources.abc import Traversable
from pathlib import Path

REQUIRED_LICENSE_FILES = {"LICENSE", "NOTICE", "AUTHORS", "Apache-2.0.txt", "MIT.txt"}


def json_resources(folder: Traversable, name: str = "resources") -> tuple[list[str], list[str]]:
    """Parse every .json file below *folder*, in folders at any depth.

    Returns the paths of the files that parse and one problem for each file
    that does not, or a single problem when there is no JSON file at all.
    """
    parsed, problems = [], []
    pending = [(folder, name)]
    while pending:
        current, prefix = pending.pop()
        for entry in sorted(current.iterdir(), key=lambda item: item.name):
            path = f"{prefix}/{entry.name}"
            if entry.is_dir():
                pending.append((entry, path))
            elif entry.name.endswith(".json"):
                try:
                    json.loads(entry.read_text(encoding="utf-8"))
                except ValueError as error:
                    problems.append(f"{path} is not valid JSON: {error}")
                else:
                    parsed.append(path)
    if not parsed and not problems:
        problems.append(f"no JSON file found below {name}")
    return sorted(parsed), problems



def main() -> int:
    problems = []

    import senselib

    source_tree = Path(__file__).resolve().parent.parent / "src"
    if Path(senselib.__file__).resolve().is_relative_to(source_tree):
        problems.append("senselib was imported from the source tree, not from the wheel")

    distribution = importlib.metadata.distribution("senselib")
    if distribution.version != senselib.__version__:
        problems.append(f"version {senselib.__version__} differs from metadata {distribution.version}")

    expression = distribution.metadata.get("License-Expression")
    if expression != "Apache-2.0 AND MIT":
        problems.append(f"License-Expression is {expression!r}, expected 'Apache-2.0 AND MIT'")

    shipped = {Path(str(f)).name for f in distribution.files or () if "licenses" in Path(str(f)).parts}
    missing = REQUIRED_LICENSE_FILES - shipped
    if missing:
        problems.append(f"license files missing from the wheel: {', '.join(sorted(missing))}")

    examples = sorted(str(f) for f in distribution.files or () if "examples" in Path(str(f)).parts)
    if examples:
        problems.append(f"the wheel holds examples: {', '.join(examples)}")

    if not importlib.resources.files("senselib").joinpath("py.typed").is_file():
        problems.append("py.typed is missing from the wheel")

    installed = {p.relative_to(Path(senselib.__file__).parent).as_posix()
                 for p in Path(senselib.__file__).parent.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    sources = {p.relative_to(source_tree / "senselib").as_posix()
               for p in (source_tree / "senselib").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    if installed != sources:
        problems.append(f"the wheel's files differ from the source tree: only in the wheel "
                        f"{sorted(installed - sources)}, only in the source {sorted(sources - installed)}")

    resources = importlib.resources.files("senselib").joinpath("resources")
    if resources.is_dir():
        problems.extend(json_resources(resources)[1])
    else:
        problems.append("the folder resources is missing from the wheel")

    from senselib.registry.plugins import KIND_GROUPS, PACKAGE_GROUP

    plugins = sorted({entry.dist.name for group in (PACKAGE_GROUP, *KIND_GROUPS.values())
                      for entry in importlib.metadata.entry_points(group=group)
                      if entry.dist is not None and entry.dist.name != "senselib"})
    if plugins:
        problems.append(f"plugin packages are installed ({', '.join(plugins)}); "
                        "this check needs an environment with the wheel alone")

    for problem in problems:
        print(f"wheel check: {problem}", file=sys.stderr)
    if not problems:
        print(f"wheel check: senselib {senselib.__version__} is complete", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
