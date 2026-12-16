# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""SenseLib on its own, with a one-file plugin installed as a user would.

    python -I tools/check_standalone.py before WORK
    (install WORK/my-logger)
    python -I tools/check_standalone.py after WORK
    (install WORK/broken-plugin)
    python -I tools/check_standalone.py broken WORK

Run in an environment with the senselib wheel (and its ``plot`` extra) and no
other plugin package; ``nox -s standalone`` does all of it. ``before`` writes
the plugin package and converts a file to compare with later; ``after``
checks that the installed plugin is found with no flag, works through
``--plugin`` and the API, and changes nothing for other files; ``broken``
checks that a broken plugin is listed with its problem while everything else
keeps working.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

PLUGIN = '''
"""Reads the files of a weather logger."""
import pandas as pd
from senselib import reader


@reader(
    "my-logger",
    extensions=[".log", ".csv"],
    names={"temperature": ["T1"], "relative_humidity": ["RH"]},
    units={"T1": "degree_C", "RH": "%"},
)
def read_my_logger(path):
    return pd.read_csv(path, sep=";", decimal=",", parse_dates=["Zeit"], index_col="Zeit")
'''

PYPROJECT = '''
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "{name}"
version = "1.0"
dependencies = ["senselib"]

[project.entry-points."senselib.plugins"]
{module} = "{module}"

[tool.setuptools]
py-modules = ["{module}"]
'''

LOG = "Zeit;T1;RH;Luefter\n2026-11-10 10:00;4,5;80;1\n2026-11-10 10:10;4,7;81;0\n"
STATION = "time,temperature [degree_C],RH [%]\n2026-11-10T10:00,4.5,80\n2026-11-10T10:10,4.7,81\n"
VOLATILE = {"processor_execution_time_utc", "history", "date_created", "date_modified", "raw_metadata",
            "processor_runtime_version", "processor_os"}


def senselib(*args: str, work: Path) -> subprocess.CompletedProcess:
    command = [str(Path(sys.executable).parent / "senselib"), *args]
    return subprocess.run(command, cwd=work, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          timeout=300, check=False)


def package(work: Path, name: str, module: str, source: str) -> None:
    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pyproject.toml").write_text(PYPROJECT.format(name=name, module=module), encoding="utf-8")
    (folder / f"{module}.py").write_text(textwrap.dedent(source), encoding="utf-8")


def same_dataset(first: Path, second: Path) -> list[str]:
    import xarray as xr

    with xr.open_dataset(first) as a, xr.open_dataset(second) as b:
        problems = []
        if set(a.variables) != set(b.variables):
            problems.append(f"variables differ: {sorted(a.variables)} != {sorted(b.variables)}")
            return problems
        for name in a.variables:
            if not a[name].equals(b[name]) or a[name].attrs != b[name].attrs:
                problems.append(f"{name} differs")
        for key in set(a.attrs) | set(b.attrs):
            if key not in VOLATILE and a.attrs.get(key) != b.attrs.get(key):
                problems.append(f"global attribute {key} differs")
        return problems


def before(work: Path) -> list[str]:
    problems = []
    work.mkdir(parents=True, exist_ok=True)
    package(work, "my-logger", "my_logger", PLUGIN)
    package(work, "broken-plugin", "broken_plugin", "raise RuntimeError('this plugin cannot start')\n")
    (work / "plugin_file.py").write_text(textwrap.dedent(PLUGIN).replace('"my-logger"', '"my-file-logger"'),
                                         encoding="utf-8")
    (work / "station.log").write_text(LOG, encoding="utf-8")
    (work / "station.csv").write_text(STATION, encoding="utf-8")
    run = senselib("convert", "-i", "station.csv", "-o", "before.nc", "-q", work=work)
    if run.returncode:
        problems.append(f"convert before installing the plugin failed: {run.stderr}")
    return problems


def after(work: Path) -> list[str]:
    problems = []
    others = [name for name in _plugin_distributions() if name != "my-logger"]
    if others:
        problems.append(f"other plugin packages are installed ({', '.join(others)}); "
                        "this check needs an environment with the wheel and my-logger alone")

    listing = senselib("list", "readers", "--output", "json", work=work)
    rows = {row["key"]: row for row in json.loads(listing.stdout or "[]")}
    row = rows.get("my-logger", {})
    if (row.get("status"), row.get("origin"), row.get("source")) != ("ok", "native", "my-logger"):
        problems.append(f"the installed plugin is not listed as expected: {row}")

    run = senselib("convert", "-i", "station.log", "-o", "station.nc", work=work)
    if run.returncode or run.stdout:
        problems.append(f"convert with the installed plugin failed: {run.returncode} {run.stderr}")
    else:
        import xarray as xr

        with xr.open_dataset(work / "station.nc") as ds:
            expected = {"temperature", "relative_humidity", "Luefter"}
            if not expected <= set(ds.data_vars) or ds["temperature"].attrs.get("units") != "degC":
                problems.append(f"the plugin's output is not as expected: {sorted(ds.data_vars)}")

    run = senselib("convert", "-i", "station.csv", "-o", "after.nc", work=work)
    if run.returncode:
        problems.append(f"convert of another file failed after installing the plugin: {run.stderr}")
    else:
        problems += [f"installing the plugin changed another file's result: {p}"
                     for p in same_dataset(work / "before.nc", work / "after.nc")]

    run = senselib("convert", "-i", "station.log", "-o", "file.nc", "-f", "my-file-logger",
                   "--plugin", "plugin_file.py", "-q", work=work)
    if run.returncode:
        problems.append(f"--plugin failed: {run.stderr}")

    for args in (["show", "-i", "station.nc", "-q"],
                 ["plot", "time-series", "-i", "station.nc", "-o", "series.png", "-y", "temperature", "-q"]):
        run = senselib(*args, work=work)
        if run.returncode:
            problems.append(f"senselib {args[0]} failed: {run.stderr}")

    api = subprocess.run([sys.executable, "-I", "-c", textwrap.dedent('''
        import pandas as pd
        import senselib
        ds = senselib.read("station.log")
        assert "temperature" in ds, list(ds)
        def read_any(path):
            return pd.read_csv(path, sep=";", decimal=",")
        raw = senselib.read("station.log", reader=read_any, raw_only=True)
        assert "T1" in raw, list(raw)
        print("ok")
    ''')], cwd=work, capture_output=True, text=True, check=False)
    if api.stdout.strip() != "ok":
        problems.append(f"the API with the plugin failed: {api.stderr}")
    return problems


def broken(work: Path) -> list[str]:
    problems = []
    listing = senselib("list", "--output", "json", work=work)
    try:
        rows = {row["key"]: row for row in json.loads(listing.stdout)}
    except ValueError:
        return [f"list --output json is not valid JSON with a broken plugin: {listing.stdout[:200]}"]
    if rows.get("broken_plugin", {}).get("status") != "broken":
        problems.append(f"the broken plugin is not listed as broken: {rows.get('broken_plugin')}")
    if rows.get("my-logger", {}).get("status") != "ok":
        problems.append("the good plugin is no longer usable next to a broken one")
    run = senselib("convert", "-i", "station.log", "-o", "again.nc", "-q", work=work)
    if run.returncode:
        problems.append(f"convert failed next to a broken plugin: {run.stderr}")
    return problems


def _plugin_distributions() -> list[str]:
    """Installed distributions other than senselib that offer it plugins through entry points."""
    import importlib.metadata

    from senselib.registry.plugins import KIND_GROUPS, PACKAGE_GROUP

    return sorted({entry.dist.name for group in (PACKAGE_GROUP, *KIND_GROUPS.values())
                   for entry in importlib.metadata.entry_points(group=group)
                   if entry.dist is not None and entry.dist.name != "senselib"})


def main() -> int:
    phase, work = sys.argv[1], Path(sys.argv[2])
    problems = {"before": before, "after": after, "broken": broken}[phase](work)
    for problem in problems:
        print(f"standalone ({phase}): {problem}", file=sys.stderr)
    if not problems:
        print(f"standalone ({phase}): ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
