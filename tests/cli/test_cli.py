# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The senselib CLI as a workflow sees it, run as a separate process.

stdout holds only what was asked for, messages go to stderr, exit codes are
0, 1 and 2, nothing is asked, and no network is used. Each command works.
Common files convert with one command and no options, and common mistakes
get a message that says what to do.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "data"
OCEAN = re.compile(r"sea_water|ocean|cnv|sbe|seabird|whp|ctd|salt water|cruise", re.IGNORECASE)

# Imported first in every run: any attempt to open a network connection fails the run.
NO_NETWORK = '''
import socket

def _refuse(*args, **kwargs):
    raise SystemExit("network access attempted")

socket.socket.connect = _refuse
socket.socket.connect_ex = _refuse
socket.create_connection = _refuse
'''


@pytest.fixture
def cli(tmp_path):
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(NO_NETWORK, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()

    def run(*args: str, site: Path | None = None) -> subprocess.CompletedProcess:
        paths = [str(guard)] + ([str(site)] if site else []) + [os.environ.get("PYTHONPATH", "")]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p), "MPLBACKEND": "Agg"}
        return subprocess.run([sys.executable, "-m", "senselib", *args], cwd=work, env=env, text=True,
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=120, check=False)

    run.work = work
    return run


def station(folder: Path, name: str = "station.csv") -> Path:
    path = folder / name
    path.write_text("time,temperature [degree_C],RH [%]\n2026-11-10T10:00,4.5,80\n2026-11-10T10:10,4.7,81\n",
                    encoding="utf-8")
    return path


# --- streams, exit codes, no prompts, no network ---------------------------


def test_convert_writes_nothing_to_stdout(cli):
    station(cli.work)
    run = cli("convert", "-i", "station.csv", "-o", "station.nc")
    assert run.returncode == 0, run.stderr
    assert run.stdout == ""
    assert "note: Wrote station.nc from station.csv (read as 'csv')." in run.stderr
    assert "network access attempted" not in run.stderr
    assert (cli.work / "station.nc").exists()


def test_an_unusable_output_is_found_before_the_input_is_read(cli):
    run = cli("convert", "-i", "missing.csv", "-o", "out.xyz")
    assert run.returncode == 2
    assert "No writer found for extension: .xyz." in run.stderr
    assert "missing.csv" not in run.stderr


def test_quiet_leaves_out_notes(cli):
    station(cli.work)
    run = cli("convert", "-i", "station.csv", "-o", "station.nc", "--quiet")
    assert (run.returncode, run.stdout, run.stderr) == (0, "", "")


def test_listing_in_json_is_the_only_output(cli):
    run = cli("list", "--output", "json")
    assert run.returncode == 0 and run.stderr == ""
    rows = json.loads(run.stdout)
    assert {(row["type"], row["key"]) for row in rows} >= {
        ("reader", "csv"), ("reader", "netcdf"), ("writer", "netcdf"), ("writer", "csv"),
        ("writer", "excel"), ("plotter", "time-series")}


def test_listing_stays_valid_json_with_a_broken_plugin(cli, site):
    site.install("broken-plugin", {"senselib.plugins": {"broken": "broken_plugin"}},
                 {"broken_plugin.py": "raise RuntimeError('cannot start')\n"})
    site.install("good-plugin", {"senselib.plugins": {"good": "good_plugin"}}, {"good_plugin.py": '''
        import pandas as pd
        from senselib import reader

        @reader("good-format", extensions=[".good"])
        def read_good(path):
            return pd.DataFrame({"x": [1.0]})
    '''})
    run = cli("list", "--output", "json", site=site.root)
    assert run.returncode == 0, run.stderr
    rows = {row["key"]: row for row in json.loads(run.stdout)}
    assert rows["good-format"]["status"] == "ok"
    assert rows["good-format"]["source"] == "good-plugin"
    assert rows["broken"]["status"] == "broken"
    assert "cannot start" in rows["broken"]["problem"]

    table = cli("list", site=site.root)
    assert table.returncode == 0
    assert "broken (package, broken-plugin): broken:" in table.stdout


WRITER = """
from pathlib import Path

from senselib import Writer, WriteResult


class OtherWriter(Writer):
    extension = "{extension}"

    def write(self, dataset, target, options=None):
        Path(target).write_text("{key}")
        return WriteResult(target=Path(target))
"""


def test_convert_names_the_writer_it_chose_and_asks_when_it_cannot_choose(cli, site):
    station(cli.work)
    for key, extension in (("aaa", ".nc"), ("foo-a", ".foo"), ("foo-b", ".foo")):
        module = key.replace("-", "_") + "_writer"
        site.install(f"{key}-writer", {"senselib.writers": {key: f"{module}:OtherWriter"}},
                     {f"{module}.py": WRITER.format(extension=extension, key=key)})
    run = cli("convert", "-i", "station.csv", "-o", "out.nc", site=site.root)
    assert run.returncode == 0, run.stderr
    assert ("note: writer: Used 'netcdf' for out.nc. Installed plugins also write '.nc' files: aaa. To use one of "
            "them: --output-format KEY.\n") in run.stderr
    run = cli("convert", "-i", "station.csv", "-o", "out.foo", site=site.root)
    assert run.returncode == 2
    assert "Several writers write '.foo' files: foo-a, foo-b. Choose one with --output-format KEY" in run.stderr
    assert not (cli.work / "out.foo").exists()
    run = cli("convert", "-i", "station.csv", "-o", "out.foo", "--output-format", "foo-b", site=site.root)
    assert run.returncode == 0, run.stderr
    assert (cli.work / "out.foo").read_text() == "foo-b"


def test_show_prints_the_dataset_on_stdout(cli):
    station(cli.work)
    run = cli("show", "-i", "station.csv", "-q")
    assert run.returncode == 0 and run.stderr == ""
    assert "<xarray.Dataset>" in run.stdout and "temperature" in run.stdout


@pytest.mark.parametrize("args, code, message", [
    (["convert", "-i", "missing.csv", "-o", "out.nc"], 1, "error: The file missing.csv does not exist. Check the path."),
    (["convert", "-i", "station.csv", "-o", "out.xyz"], 2, "error: No writer found for extension: .xyz."),
    (["convert", "-i", "station.csv"], 2, "the following arguments are required: -o/--output"),
    (["convert", "-i", "station.csv", "-o", "out.nc", "--frobnicate"], 2, "unrecognized arguments: --frobnicate"),
    (["frobnicate"], 2, "invalid choice: 'frobnicate'"),
    ([], 2, "error: name a command: convert, show, list, plot."),
])
def test_exit_codes(cli, args, code, message):
    station(cli.work)
    run = cli(*args)
    assert run.returncode == code
    assert run.stdout == ""
    assert message in run.stderr


@pytest.mark.parametrize("log, reason", [
    ("logs", "it is a folder"),
    ("taken/run.log", "part of its path is a file, not a folder"),
], ids=["a folder", "under a file"])
def test_a_log_file_that_cannot_be_opened_stops_with_a_message_and_exit_code_2(cli, log, reason):
    station(cli.work)
    (cli.work / "logs").mkdir()
    (cli.work / "taken").write_text("a file, not a folder", encoding="utf-8")
    run = cli("convert", "-i", "station.csv", "-o", "out.nc", "--verbose-log", log)
    assert run.returncode == 2
    assert run.stdout == ""
    assert (f"error: The log file {log} cannot be opened: {reason}. "
            "Give --verbose-log a file in a writable folder.") in run.stderr
    assert "Traceback" not in run.stderr
    assert not (cli.work / "out.nc").exists()


def test_help_and_version_go_to_stdout(cli):
    for args in (["-h"], ["convert", "-h"], ["list", "-h"], ["plot", "time-series", "-h"], ["--version"]):
        run = cli(*args)
        assert run.returncode == 0 and run.stdout and run.stderr == "", args
    assert "--dual-axis" in cli("plot", "time-series", "-h").stdout


def test_plot_without_a_file_needs_a_display(cli):
    station(cli.work)
    run = cli("plot", "time-series", "-i", "station.csv", "-q")
    if importlib.util.find_spec("matplotlib") is None:
        assert run.returncode == 1 and "senselib[plot]" in run.stderr
        return
    assert run.returncode == 1
    assert run.stdout == ""
    assert "error: There is no display to show the plot on. Write it to a file instead, with -o plot.png." in run.stderr
    assert list(cli.work.iterdir()) == [cli.work / "station.csv"]


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs the plot extra (matplotlib)")
def test_plot_without_a_file_shows_the_figure(monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from senselib.cli.commands import plot as plot_command

    shown = []
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "TkAgg")
    monkeypatch.setattr(plt, "figure", lambda figure=None, **kwargs: shown.append(figure))
    monkeypatch.setattr(plt, "show", lambda: shown.append("show"))
    figure = Figure()
    plot_command.show(figure)
    assert shown == [figure, "show"]


# --- each command of the CLI -------------------------------------------------


def test_each_command(cli):
    station(cli.work)
    assert cli("convert", "-i", "station.csv", "-o", "station.nc", "-q").returncode == 0
    assert cli("convert", "-i", "station.nc", "-o", "copy.csv", "-q").returncode == 0
    assert "temperature" in (cli.work / "copy.csv").read_text().splitlines()[0]
    assert "temperature" in cli("show", "-i", "station.nc", "-s", "example").stdout
    assert "time-series" in cli("list", "plotters").stdout
    run = cli("plot", "time-series", "-i", "station.nc", "-o", "series.png", "-y", "temperature,RH", "--dual-axis")
    if importlib.util.find_spec("matplotlib") is None:
        assert run.returncode == 1
        assert 'error: Plotting needs matplotlib. Install it with: pip install "senselib[plot]"' in run.stderr
    else:
        assert run.returncode == 0, run.stderr
        assert (cli.work / "series.png").stat().st_size > 0


def test_the_pipeline_options_work(cli):
    station(cli.work)
    run = cli("convert", "-i", "station.csv", "-o", "raw.nc", "--raw-only", "-q")
    assert run.returncode == 0, run.stderr
    with xr.open_dataset(cli.work / "raw.nc") as raw:
        assert "processor_name" not in raw.attrs
    run = cli("convert", "-i", "station.csv", "-o", "mapped.nc", "--pipeline-apply-stages", "mapping",
              "-m", "humidity=RH", "-q")
    assert run.returncode == 0, run.stderr
    with xr.open_dataset(cli.work / "mapped.nc") as mapped:
        assert "humidity" in mapped and "Conventions" not in mapped.attrs
    for args in (["--pipeline-profile", "minimal"], ["--pipeline-skip-stages", "validation"],
                 ["--pipeline-skip-handlers", "metadata_enrichment:acdd"],
                 ["--metadata", '{"global": {"title": "Roof"}}'], ["--processing-protocol"]):
        run = cli("convert", "-i", "station.csv", "-o", "out.nc", "-q", *args)
        assert run.returncode == 0, (args, run.stderr)
    assert json.loads((cli.work / "out.nc.processing.protocol.json").read_text())["command"] == "convert"


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def link(folder: Path, name: str, target: Path, hard: bool = False) -> None:
    try:
        (os.link if hard else os.symlink)(target, folder / name)
    except (OSError, NotImplementedError):
        pytest.skip("This system does not let the tests make a link.")


SAME_FILE = "are the same file, and SenseLib does not write over a file it reads."


@pytest.mark.parametrize("args, words", [
    (["convert", "-o", "station.csv"], "The output station.csv and the input station.csv " + SAME_FILE),
    (["convert", "-o", "{work}/station.csv"], "the input station.csv " + SAME_FILE),
    (["convert", "-o", "symbolic.csv"], "The output symbolic.csv and the input station.csv " + SAME_FILE),
    (["convert", "-o", "hard.csv"], "The output hard.csv and the input station.csv " + SAME_FILE),
    (["convert", "-o", "out.nc", "--verbose-log", "station.csv"],
     "The log station.csv and the input station.csv " + SAME_FILE + " Choose another path for the log with "
     "--verbose-log PATH."),
    (["convert", "-o", "out.nc", "--processing-protocol", "./station.csv"],
     "The processing protocol station.csv and the input station.csv " + SAME_FILE),
    (["convert", "-o", "out.nc", "--metadata-file", "meta.json", "--processing-protocol", "meta.json"],
     "The processing protocol meta.json and the metadata file meta.json " + SAME_FILE),
    (["convert", "-o", "out.nc", "--pipeline-file", "pipe.json", "--verbose-log", "pipe.json"],
     "The log pipe.json and the pipeline file pipe.json " + SAME_FILE),
    (["convert", "-o", "out.nc", "--plugin", "plugin.py", "--verbose-log", "plugin.py"],
     "The log plugin.py and the plugin file plugin.py " + SAME_FILE),
    (["convert", "-o", "out.nc", "--processing-protocol", "out.nc"],
     "The processing protocol out.nc and the output out.nc are the same file, so one would overwrite the other."),
    (["convert", "-o", "out.nc", "--verbose-log", "--processing-protocol", "out.nc.log"],
     "The log out.nc.log and the processing protocol out.nc.log are the same file"),
    (["show", "--verbose-log", "hard.csv"], "The log hard.csv and the input station.csv " + SAME_FILE),
    (["show", "--metadata-file", "meta.json", "--processing-protocol", "meta.json"],
     "The processing protocol meta.json and the metadata file meta.json " + SAME_FILE),
    (["plot", "time-series", "-y", "temperature", "-o", "figure.png"],
     "The plot figure.png and the input station.csv " + SAME_FILE + " Choose another path for the plot with -o."),
    (["plot", "time-series", "-y", "temperature", "-o", "station.csv"], "The plot station.csv and the input"),
    (["plot", "time-series", "-y", "temperature", "-o", "out.png", "--verbose-log", "meta.json",
      "--metadata-file", "meta.json"], "The log meta.json and the metadata file meta.json " + SAME_FILE),
])
def test_no_file_a_command_reads_is_written_over(cli, args, words):
    source = station(cli.work)
    (cli.work / "meta.json").write_text('{"global": {"title": "Roof"}}', encoding="utf-8")
    (cli.work / "pipe.json").write_text('{"stages": []}', encoding="utf-8")
    (cli.work / "plugin.py").write_text("", encoding="utf-8")
    if "symbolic.csv" in args or "figure.png" in args:
        link(cli.work, "symbolic.csv" if "symbolic.csv" in args else "figure.png", source)
    if "hard.csv" in args:
        link(cli.work, "hard.csv", source, hard=True)
    read = {name: sha256(cli.work / name) for name in ("station.csv", "meta.json", "pipe.json", "plugin.py")}
    before = sorted(path.name for path in cli.work.iterdir())
    command, rest = args[0], [a.format(work=cli.work) for a in args[1:]]
    plotter = 1 if command == "plot" else 0
    run = cli(command, *rest[:plotter], "-i", "station.csv", *rest[plotter:])
    assert run.returncode == 2, run.stderr
    assert words in run.stderr and "Traceback" not in run.stderr
    assert run.stderr.count("\n") == 1 and run.stdout == ""
    assert {name: sha256(cli.work / name) for name in read} == read
    assert sorted(path.name for path in cli.work.iterdir()) == before


def test_an_output_through_links_is_written_where_they_lead_unless_that_is_the_input(cli):
    source = station(cli.work)
    (cli.work / "links").mkdir()
    (cli.work / "data").mkdir()
    (cli.work / "data" / "out.csv").write_text("old", encoding="utf-8")
    link(cli.work, "chain.csv", Path("station.csv"))
    link(cli.work / "links", "input.csv", Path("..") / "chain.csv")
    link(cli.work / "links", "out.csv", Path("..") / "data" / "out.csv")
    link(cli.work / "links", "out.nc", Path("..") / "data" / "out.nc")
    before = sha256(source)
    for args in (["-i", "station.csv", "-o", "links/input.csv"], ["-i", "links/input.csv", "-o", "station.csv"]):
        run = cli("convert", *args)
        assert run.returncode == 2, run.stderr
        assert SAME_FILE in run.stderr and run.stdout == ""
    assert sha256(source) == before
    run = cli("convert", "-i", "station.csv", "-o", "links/out.csv", "-q")
    assert run.returncode == 0, run.stderr
    assert (cli.work / "links" / "out.csv").is_symlink()
    assert (cli.work / "data" / "out.csv").read_text(encoding="utf-8").startswith("time,")
    run = cli("convert", "-i", "station.csv", "-o", "links/out.nc", "-q")
    assert run.returncode == 0, run.stderr
    assert (cli.work / "links" / "out.nc").is_symlink()
    with xr.open_dataset(cli.work / "data" / "out.nc") as written:
        assert "time" in written.coords
    assert sorted(p.name for p in (cli.work / "data").iterdir()) == ["out.csv", "out.nc"]
    assert sha256(source) == before


def test_a_command_that_writes_over_nothing_it_reads_runs_and_leaves_its_input_unchanged(cli):
    source = station(cli.work)
    (cli.work / "meta.json").write_text('{"global": {"title": "Roof"}}', encoding="utf-8")
    before = (sha256(source), sha256(cli.work / "meta.json"))
    run = cli("convert", "-i", "station.csv", "-o", "out.nc", "--metadata-file", "meta.json", "--verbose-log",
              "--processing-protocol", "-q")
    assert run.returncode == 0, run.stderr
    assert (sha256(source), sha256(cli.work / "meta.json")) == before
    assert {"out.nc", "out.nc.log", "out.nc.processing.protocol.json"} <= {p.name for p in cli.work.iterdir()}


def strict_json(path: Path):
    """The JSON in ``path``; NaN and Infinity, which JSON does not allow, raise ValueError."""
    def refuse(constant):
        raise ValueError(f"{constant} is not JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def test_the_processing_protocol_is_valid_json_also_after_a_second_pass(cli):
    weather = EXAMPLES / "weather-station.csv"
    run = cli("convert", "-i", str(weather), "-o", "weather.nc", "--metadata-file",
              str(EXAMPLES / "weather-station.metadata.json"), "--processing-protocol", "first.json", "-q")
    assert run.returncode == 0, run.stderr
    run = cli("convert", "-i", "weather.nc", "-o", "second.nc", "--processing-protocol", "second.json", "-q")
    assert run.returncode == 0, run.stderr
    assert strict_json(cli.work / "first.json")["input_file"] == str(weather)
    assert strict_json(cli.work / "second.json")["input_file"] == "weather.nc"


def test_numpy_numbers_and_numbers_that_are_not_finite_are_converted_for_the_protocol(cli):
    attributes = {"valid_min": np.nan, "valid_max": np.inf, "low": -np.inf, "count": np.int64(3),
                  "flags": np.array([1, 2], dtype="i2")}
    xr.Dataset({"x": ("i", [1.0, 2.0], attributes)}, attrs={"gain": np.float32(0.5)}).to_netcdf(cli.work / "odd.nc")
    run = cli("convert", "-i", "odd.nc", "-o", "out.nc", "--processing-protocol", "odd.json", "-q")
    assert run.returncode == 0, run.stderr
    recorded = strict_json(cli.work / "odd.json")["metadata_registry"]["x.all_attributes"]
    assert recorded == {"valid_min": "NaN", "valid_max": "Infinity", "low": "-Infinity", "count": 3, "flags": [1, 2]}


def test_a_failed_run_leaves_an_existing_protocol_unchanged(cli):
    station(cli.work)
    run = cli("convert", "-i", "station.csv", "-o", "out.nc", "--processing-protocol", "protocol.json", "-q")
    assert run.returncode == 0, run.stderr
    before = (cli.work / "protocol.json").read_bytes()
    run = cli("convert", "-i", "station.csv", "-o", "again.nc", "--processing-protocol", "protocol.json",
              "--writer-arg", "nosuch=1", "-q")
    assert run.returncode == 2, run.stderr
    assert (cli.work / "protocol.json").read_bytes() == before
    assert not [path.name for path in cli.work.iterdir() if path.name.endswith(".tmp")]


def test_a_protocol_that_cannot_be_moved_into_place_leaves_the_old_one(tmp_path, monkeypatch):
    from senselib.cli.commands import data

    path = tmp_path / "protocol.json"
    path.write_text('{"old": true}\n', encoding="utf-8")

    def full(source, target):
        raise OSError("No space left on device")

    monkeypatch.setattr(data.os, "replace", full)
    with pytest.raises(OSError, match="No space left"):
        data._write_in_place(path, '{"new": true}\n')
    assert path.read_text(encoding="utf-8") == '{"old": true}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["protocol.json"]


def test_values_for_the_protocol_are_converted_explicitly():
    import datetime

    from senselib.cli.commands.data import _json_value

    converted = _json_value({np.int64(1): np.float32(0.25), "nan": float("nan"), "set": {3, 1},
                             "when": np.datetime64("2026-01-01T10:00"), "day": datetime.date(2026, 1, 2),
                             "array": np.array([[1.5, np.inf]]), "flag": np.bool_(True), "raw": b"\xff",
                             "path": Path("a") / "b"})
    assert converted == {"1": 0.25, "nan": "NaN", "set": [1, 3], "when": "2026-01-01T10:00",
                         "day": "2026-01-02", "array": [[1.5, "Infinity"]], "flag": True, "raw": "ff",
                         "path": str(Path("a") / "b")}
    json.dumps(converted, allow_nan=False)


def test_show_refuses_a_protocol_that_would_overwrite_the_input(cli):
    source = station(cli.work)
    before = source.read_bytes()
    run = cli("show", "-i", "station.csv", "--processing-protocol", "station.csv")
    assert run.returncode == 2, run.stderr
    assert "The processing protocol station.csv and the input station.csv " + SAME_FILE in run.stderr
    assert run.stdout == ""
    assert source.read_bytes() == before


def test_handler_selections_are_checked(cli):
    station(cli.work)
    run = cli("convert", "-i", "station.csv", "-o", "out.nc", "--pipeline-skip-handlers", "validation:units")
    assert run.returncode == 2, run.stderr
    assert "The stage 'validation' has no handler 'units'. The closest match is 'unit'." in run.stderr
    assert not (cli.work / "out.nc").exists()
    run = cli("convert", "-i", "station.csv", "-o", "out.nc", "-q", "--pipeline-skip-handlers",
              "unit_handling:normalize", "--processing-protocol")
    assert run.returncode == 0, run.stderr
    protocol = json.loads((cli.work / "out.nc.processing.protocol.json").read_text())
    assert "unit_handling" not in protocol["stages_applied"]


def test_plugin_file_and_plugin_options(cli):
    (cli.work / "my_reader.py").write_text(textwrap.dedent('''
        import pandas as pd
        from senselib import reader

        @reader("my-logger", extensions=[".log"], names={"temperature": ["T1"]}, units={"T1": "degree_C"})
        def read_my_logger(path, sep=";"):
            return pd.read_csv(path, sep=sep, parse_dates=["Zeit"], index_col="Zeit")
    '''), encoding="utf-8")
    (cli.work / "logger.log").write_text("Zeit|T1\n2026-11-10 10:00|4.5\n", encoding="utf-8")
    run = cli("convert", "-i", "logger.log", "-o", "logger.nc", "--plugin", "my_reader.py",
              "--reader-arg", "sep=|", "-q")
    assert run.returncode == 0, run.stderr
    with xr.open_dataset(cli.work / "logger.nc") as ds:
        assert float(ds["temperature"].values[0]) == 4.5
    listing = json.loads(cli("list", "readers", "--output", "json", "--plugin", "my_reader.py").stdout)
    assert {row["key"]: row["origin"] for row in listing}["my-logger"] == "file"


# --- common files, one command, no options -----------------------------------

COMMON = {
    "comma.csv": ("time,Temperature,Humidity\n2026-11-10 10:00,4.5,80\n2026-11-10 10:10,4.7,81\n", "utf-8"),
    "excel-de.csv": ("Datum;Temperatur [°C];Feuchte [%]\n10.11.2026 10:00;4,5;80\n10.11.2026 10:10;4,7;81\n",
                     "cp1252"),
    "bom.csv": ("﻿timestamp,pressure [hPa]\n2026-11-10T10:00Z,1013.2\n2026-11-10T10:10Z,1013.0\n", "utf-8"),
    "tabs.tsv": ("time\tlatitude\tlongitude\tTemperature\n2026-11-10 10:00\t53.55\t9.99\t4.5\n", "utf-8"),
    "no-time.csv": ("depth,value\n1,10\n2,20\n", "utf-8"),
}


@pytest.mark.parametrize("name", sorted(COMMON) + ["packed.csv.gz"])
def test_common_files_convert_with_no_options(cli, name):
    if name.endswith(".gz"):
        with gzip.open(cli.work / name, "wt", encoding="utf-8") as handle:
            handle.write(COMMON["comma.csv"][0])
    else:
        text, encoding = COMMON[name]
        (cli.work / name).write_bytes(text.encode(encoding))
    run = cli("convert", "-i", name, "-o", "out.nc")
    assert run.returncode == 0, run.stderr
    with xr.open_dataset(cli.work / "out.nc") as ds:
        said = [str(ds.attrs)] + [f"{n} {ds[n].attrs}" for n in ds.variables]
        assert not [m.group(0) for text in said for m in OCEAN.finditer(text)], said
        if name in ("comma.csv", "packed.csv.gz"):
            # Plain names from the core table; a name it does not know is kept as in the file.
            assert {"temperature", "Humidity"} <= set(ds.data_vars)


# --- common mistakes ---------------------------------------------------------

MISTAKES = [
    ("a typo in a format key", ["convert", "-i", "station.csv", "-o", "o.nc", "-f", "cvs"], 2,
     "Did you mean 'csv'?"),
    ("an unknown file type", ["convert", "-i", "data.xyz", "-o", "o.nc"], 1,
     "SenseLib has no reader for '.xyz' files. Known formats: csv, netcdf. If the file is in one of them, name "
     "it with --input-format KEY. For another format, write a reader plugin and pass it with --plugin "
     "my_reader.py."),
    ("a typo in a reader option", ["convert", "-i", "station.csv", "-o", "o.nc", "--reader-arg", "delimter=;"], 2,
     "Did you mean 'delimiter'?"),
    ("a reader option without a value", ["convert", "-i", "station.csv", "-o", "o.nc", "--reader-arg", "delimiter"],
     2, "Use NAME=VALUE"),
    ("a regular expression as delimiter", ["convert", "-i", "station.csv", "-o", "o.nc", "--reader-arg",
                                           "delimiter=\\s+"], 2,
     "Delimiters are taken as written. For columns separated by spaces, set --reader-arg \"delimiter= \"."),
    ("a wrong mapping", ["convert", "-i", "station.csv", "-o", "o.nc", "-m", "temperature"], 2,
     "Use NAME=SOURCE, for example -m temperature=T1."),
    ("two pipeline choices", ["convert", "-i", "station.csv", "-o", "o.nc", "--pipeline-profile", "full",
                              "--pipeline-apply-stages", "mapping"], 2,
     "--pipeline-profile and --pipeline-apply-stages each choose the pipeline's stages. Give only one of them."),
    ("raw with a pipeline", ["convert", "-i", "station.csv", "-o", "o.nc", "--raw-only", "--pipeline-profile",
                             "full"], 2, "--raw-only reads the file with no pipeline"),
    ("a typo in a stage", ["convert", "-i", "station.csv", "-o", "o.nc", "--pipeline-apply-stages", "maping"], 2,
     "There is no stage 'maping'. The closest match is 'mapping'."),
    ("an unknown output extension", ["convert", "-i", "station.csv", "-o", "o.txt"], 2,
     "Choose an output file with one of these extensions, or name the format with --output-format KEY."),
    ("a missing plugin file", ["convert", "-i", "station.csv", "-o", "o.nc", "--plugin", "nope.py"], 1,
     "Check the path given with --plugin."),
    ("a typo in a plotter", ["plot", "time-serie", "-i", "station.csv", "-o", "p.png"], 2,
     "Did you mean 'time-series'?"),
    ("a variable that is not there", ["plot", "time-series", "-i", "station.csv", "-o", "p.png", "-y", "temprature"],
     2, "There is no variable 'temprature' in the dataset. The closest match is 'temperature'."),
    ("invalid metadata", ["convert", "-i", "station.csv", "-o", "o.nc", "--metadata", "{title"], 2,
     "--metadata is not valid JSON"),
    ("a wrong pin", ["convert", "-i", "station.csv", "-o", "o.nc", "--pin", "csv"], 2,
     "--pin csv is not in the form KIND:KEY=DISTRIBUTION"),
]


@pytest.mark.parametrize("what, args, code, message", MISTAKES, ids=[m[0] for m in MISTAKES])
def test_mistakes_say_what_to_do(cli, what, args, code, message):
    station(cli.work)
    (cli.work / "data.xyz").write_text("?")
    run = cli(*args)
    assert run.returncode == code, run.stderr
    assert message in run.stderr
    assert run.stdout == ""
    assert "Traceback" not in run.stderr


@pytest.mark.parametrize("given, option, example", [
    (["-p", "temperature"], "-p", "temperature"),
    (["--parameter", "RH"], "--parameter", "RH"),
    (["--parameter=temperature"], "--parameter", "temperature"),
    (["-ptemperature"], "-p", "temperature"),
    (["-p"], "-p", "temperature"),
], ids=["-p NAME", "--parameter NAME", "--parameter=NAME", "-pNAME", "-p alone"])
def test_plot_with_p_or_parameter_says_in_one_line_to_use_y(cli, given, option, example):
    station(cli.work)
    run = cli("plot", "time-series", "-i", "station.csv", *given)
    assert run.returncode == 2
    assert run.stdout == ""
    assert run.stderr == (f"error: senselib plot has no option {option}. Name the variables to plot with -y, "
                          f"for example: -y {example}\n")


def test_plot_help_is_shown_also_with_p(cli):
    run = cli("plot", "time-series", "-h", "-p", "temperature")
    assert run.returncode == 0
    assert "-y NAME" in run.stdout
