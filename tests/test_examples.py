# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The examples work as their README and the main README describe them.

Each ``senselib`` command in a code block of ``examples/README.md``, and in the
section "Use" of the main README, runs as a separate process in a copy of the
examples, in the order given; so does the Python block of that section. A
conversion with a metadata file leaves no note about missing units and applies
every entry of the file, and the ``flag_values`` it gives are written in the
type of their variable, as CF asks. The times of both data sets state their
zone and are read as UTC. The plot commands need matplotlib and are left out
without it.

The CTD data set marks 14 of its 90 scans in the column ``flag``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
PLUGIN = EXAMPLES / "plugins" / "my-logger"
NO_UNIT = re.compile(r"These variables state no unit, and none is assumed: (.*?)\. To give one")


def _commands(text: str, sections: set[str] | None = None) -> dict[str, list[list[str]]]:
    """The senselib commands in the code blocks of a README, by section, each as its arguments."""
    found: dict[str, list[list[str]]] = {}
    heading = None
    in_block = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_block = not in_block
        elif not in_block and line.startswith("## "):
            heading = line[3:]
        elif in_block and line.startswith("senselib ") and (sections is None or heading in sections):
            found.setdefault(heading, []).append(shlex.split(line)[1:])
    return found


COMMANDS = {
    **_commands((EXAMPLES / "README.md").read_text(encoding="utf-8")),
    **{f"README: {heading}": commands for heading, commands in
       _commands((ROOT / "README.md").read_text(encoding="utf-8"), {"Use"}).items()},
}


def _option(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


def test_every_example_has_commands():
    assert set(COMMANDS) == {"Weather station", "CTD cast in the Jade Bay", "Reader plugin", "README: Use"}
    for heading, commands in COMMANDS.items():
        assert any(args[0] == "convert" for args in commands), heading


@pytest.mark.parametrize("heading", sorted(COMMANDS))
def test_each_command_runs_and_a_metadata_file_is_applied_in_full(heading, tmp_path):
    shutil.copytree(EXAMPLES, tmp_path / "examples", ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "MPLBACKEND": "Agg"}
    without_unit: dict[str, list[str]] = {}
    for args in COMMANDS[heading]:
        if args[0] == "plot" and importlib.util.find_spec("matplotlib") is None:
            continue
        run = subprocess.run([sys.executable, "-m", "senselib", *args], cwd=tmp_path, env=env, text=True,
                             capture_output=True, stdin=subprocess.DEVNULL, timeout=300, check=False)
        assert run.returncode == 0, f"senselib {shlex.join(args)}\n{run.stderr}"
        output = _option(args, "-o")
        if output is not None:
            assert (tmp_path / output).is_file()
        if args[0] != "convert":
            continue
        note = NO_UNIT.search(run.stderr)
        metadata_file = _option(args, "--metadata-file")
        if metadata_file is None:
            without_unit[_option(args, "-i")] = re.findall(r"'([^']+)'", note.group(1)) if note else []
            continue
        assert note is None, run.stderr
        metadata = json.loads((tmp_path / metadata_file).read_text(encoding="utf-8"))
        assert metadata["global"] and metadata["variables"]
        # A variable without a unit gets one from the metadata file, or the attributes of a CF flag.
        described = {name for name, attrs in metadata["variables"].items()
                     if {"units", "flag_values", "flag_meanings"} & set(attrs)}
        assert set(without_unit.get(_option(args, "-i"), [])) <= described
        with xr.open_dataset(tmp_path / output) as dataset:
            for key, value in metadata["global"].items():
                assert dataset.attrs.get(key) == value, key
            for name, attrs in metadata["variables"].items():
                for key, value in attrs.items():
                    written = dataset[name].attrs.get(key)
                    if isinstance(value, list):
                        written = np.asarray(written).tolist()
                    assert written == value, f"{name}: {key}"
        flags = [name for name, attrs in metadata["variables"].items() if "flag_values" in attrs]
        with xr.open_dataset(tmp_path / output, decode_cf=False) as raw:
            for name in flags:
                assert np.asarray(raw[name].attrs["flag_values"]).dtype == raw[name].dtype, name
        if heading == "CTD cast in the Jade Bay":
            assert flags == ["flag"]
    if heading == "Weather station":
        assert without_unit == {"examples/data/weather-station.csv": ["wind_dir"]}
    if heading == "CTD cast in the Jade Bay":
        assert without_unit == {"examples/data/ctd-jade-bay.csv": ["flag"]}


@pytest.mark.parametrize("name", ["weather-station.csv", "ctd-jade-bay.csv"])
def test_the_times_of_each_data_set_are_read_as_utc(name, tmp_path):
    shutil.copy(EXAMPLES / "data" / name, tmp_path / name)
    run = subprocess.run([sys.executable, "-m", "senselib", "convert", "-i", name, "-o", "out.nc"], cwd=tmp_path,
                         text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=300, check=False)
    assert run.returncode == 0, run.stderr
    assert "time zone" not in run.stderr
    with xr.open_dataset(tmp_path / "out.nc") as dataset:
        assert dataset["time"].attrs["time_zone"].startswith("UTC")


def _ctd_rows() -> list[list[str]]:
    header, *rows = (EXAMPLES / "data" / "ctd-jade-bay.csv").read_text(encoding="utf-8").splitlines()
    assert header.split(",")[-1] == "flag"
    return [row.split(",") for row in rows]


def test_the_ctd_data_set_marks_14_of_its_90_scans_in_the_column_flag():
    flags = [row[-1] for row in _ctd_rows()]
    assert len(flags) == 90 and set(flags) == {"0", "1"} and flags.count("1") == 14


def test_the_plugin_reads_its_data_log(tmp_path):
    work = tmp_path / "work"
    shutil.copytree(PLUGIN, work, ignore=shutil.ignore_patterns("__pycache__"))
    run = subprocess.run([sys.executable, "-m", "senselib", "convert", "-i", "data.log", "-o", "data.nc",
                          "--plugin", "my_logger.py"], cwd=work, text=True, capture_output=True,
                         stdin=subprocess.DEVNULL, timeout=300, check=False)
    assert run.returncode == 0, run.stderr
    assert "(read as 'my-logger')" in run.stderr
    with xr.open_dataset(work / "data.nc") as dataset:
        assert list(dataset.data_vars) == ["temperature"]
        assert dataset["temperature"].attrs["units"] == "degC"
        assert dataset["temperature"].attrs["original_name"] == "T1"
        assert dataset.sizes["time"] == 6


def test_the_python_block_of_the_readmes_use_section_runs_as_written(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    use = readme[readme.index("\n## Use\n"):]
    use = use[:use.index("\n## ", 1)]
    (code,) = re.findall(r"^```python\n(.*?)^```", use, re.S | re.M)
    shutil.copytree(EXAMPLES, tmp_path / "examples", ignore=shutil.ignore_patterns("__pycache__"))
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, text=True, capture_output=True,
                         stdin=subprocess.DEVNULL, timeout=300, check=False)
    assert run.returncode == 0, run.stderr
    with xr.open_dataset(tmp_path / "weather-station.nc") as dataset:
        assert "temperature" in dataset


def test_the_plugin_files_are_the_ones_in_the_main_readme():
    blocks = re.findall(r"^```(?:python|toml)\n(.*?)^```", (ROOT / "README.md").read_text(encoding="utf-8"),
                        re.S | re.M)
    assert (PLUGIN / "my_logger.py").read_text(encoding="utf-8") in blocks
    assert (PLUGIN / "pyproject.toml").read_text(encoding="utf-8") in blocks
