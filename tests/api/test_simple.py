# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""One decorator per kind, and the messages for common mistakes."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

import senselib
from senselib.errors import OptionError, PluginError
from senselib.registry.plugins import BUILTINS, Session

ONE_FILE = '''
"""A one-file plugin: a reader, writer, plotter and step, each as a function and as a class."""
import pandas as pd
from senselib import Plotter, Reader, ReadResult, Writer, WriteResult, plotter, reader, step, writer
from senselib.pipeline import Stage


@reader("my-logger", extensions=[".log"], names={"temperature": ["T1"]}, units={"T1": "deg C"})
def read_my_logger(path, sep=";"):
    return pd.read_csv(path, sep=sep, parse_dates=["Zeit"], index_col="Zeit")


@reader
class LinesReader(Reader):
    key = "lines"
    extensions = (".lines",)

    def read(self, source, options=None):
        values = [float(line) for line in source.path.read_text().split()]
        return ReadResult(dataset=pd.DataFrame({"value": values}).to_xarray())


@writer("lines-out", extensions=[".out"])
def write_lines(dataset, path):
    path.write_text("\\n".join(str(v) for v in dataset[list(dataset.data_vars)[0]].values))


@writer
class CountWriter(Writer):
    key = "count"
    extension = ".count"

    def write(self, dataset, target, options=None):
        target.write_text(str(len(dataset.data_vars)))
        return WriteResult(target=target)


@plotter("summary")
def summary(dataset, title="Summary"):
    return {"title": title, "variables": sorted(dataset.data_vars)}


@plotter
class SizePlotter(Plotter):
    key = "size"

    def plot(self, dataset, spec=None, target=None, options=None):
        return dict(dataset.sizes)


@step("double")
def double(dataset, factor=2):
    return dataset * factor


@step
class Negate(Stage):
    def name(self):
        return "negate"

    def process(self, context):
        context.dataset = -context.dataset
        return context
'''


@pytest.fixture
def installed(site):
    site.install("my-logger", {"senselib.plugins": {"my_logger": "my_logger"}}, {"my_logger.py": ONE_FILE})
    return Session(builtins=BUILTINS)


def test_each_kind_is_listed_with_its_kind(installed):
    listing = senselib.list_all(session=installed)
    found = {kind: {row["key"]: row for row in rows if row["origin"] != "builtin"} for kind, rows in listing.items()}
    assert set(found["readers"]) == {"my-logger", "lines"}
    assert set(found["writers"]) == {"lines-out", "count"}
    assert set(found["plotters"]) == {"summary", "size"}
    assert set(found["steps"]) == {"double", "negate"}
    assert all(row["status"] == "ok" and row["distribution"] == "my-logger"
               for rows in found.values() for row in rows.values())
    assert found["readers"]["my-logger"]["extensions"] == [".log"]
    assert found["readers"]["my-logger"]["options"] == [
        {"name": "sep", "type": "str", "help": "", "default": ";"}]
    assert found["readers"]["my-logger"]["class_name"] == "ReadMyLogger"


def test_each_kind_is_usable(installed, tmp_path):
    log = tmp_path / "station.log"
    log.write_text("Zeit;T1;Batt\n2026-11-10 10:00;4.5;12.1\n2026-11-10 10:10;4.7;12.0\n", encoding="utf-8")
    ds = senselib.read(log, session=installed)
    assert {"temperature", "Batt"} <= set(ds.data_vars)
    assert ds["temperature"].attrs["original_name"] == "T1"
    assert ds["time"].attrs["original_name"] == "Zeit"
    np.testing.assert_allclose(ds["temperature"].values, [4.5, 4.7])

    lines = tmp_path / "values.lines"
    lines.write_text("1\n2\n3\n")
    raw = senselib.read(lines, raw_only=True, session=installed)
    assert raw["value"].values.tolist() == [1.0, 2.0, 3.0]

    doubled = senselib.read(lines, pipeline_apply_stages=["double", "negate"],
                            step_config={"double": {"factor": 10}}, session=installed)
    assert doubled["value"].values.tolist() == [-10.0, -20.0, -30.0]

    senselib.write(raw, tmp_path / "x.out", session=installed)
    assert (tmp_path / "x.out").read_text() == "1.0\n2.0\n3.0"
    senselib.write(raw, tmp_path / "x.count", session=installed)
    assert (tmp_path / "x.count").read_text() == "1"

    assert senselib.plot("summary", raw, session=installed, title="T") == {"title": "T", "variables": ["value"]}
    assert senselib.plot("size", raw, session=installed) == {"index": 3}


def test_the_decorated_function_stays_a_function(tmp_path):
    @senselib.reader("plain", extensions=[".plain"])
    def read_plain(path):
        return pd.DataFrame({"x": [1.0]})

    assert read_plain(tmp_path).equals(pd.DataFrame({"x": [1.0]}))
    assert read_plain.__senselib_plugin__.key == "plain"


def test_a_reader_option_from_the_function_signature(tmp_path, session):
    @senselib.reader("semi", extensions=[".semi"])
    def read_semi(path, sep=";", skip: int = 0):
        return pd.read_csv(path, sep=sep, skiprows=skip)

    path = tmp_path / "a.semi"
    path.write_text("junk\na,b\n1,2\n")
    ds = senselib.read(path, raw_only=True, session=session, sep=",", skip="1")
    assert list(ds.data_vars) == ["a", "b"]
    with pytest.raises(OptionError, match="Did you mean 'sep'"):
        senselib.read(path, session=session, sepp=",")


def test_a_step_checks_its_configuration_like_options(tmp_path, session):
    @senselib.step("scale-by")
    def scale_by(dataset, factor=2):
        return dataset * factor

    path = tmp_path / "values.csv"
    path.write_text("x\n1\n2\n", encoding="utf-8")
    ds = senselib.read(path, pipeline_apply_stages=["scale-by"], step_config={"scale-by": {"factor": "3"}},
                       session=session)
    assert ds["x"].values.tolist() == [3.0, 6.0]
    with pytest.raises(OptionError, match="The option 'factr' is not known to the step 'scale-by'. "
                                          "The closest match is 'factor'"):
        senselib.read(path, pipeline_apply_stages=["scale-by"], step_config={"scale-by": {"factr": 3}},
                      session=session)


def test_a_step_with_open_keywords_takes_any_key(tmp_path, session):
    @senselib.step("add-to")
    def add_to(dataset, **amounts):
        return dataset + sum(amounts.values())

    path = tmp_path / "values.csv"
    path.write_text("x\n1\n2\n", encoding="utf-8")
    ds = senselib.read(path, pipeline_apply_stages=["add-to"], step_config={"add-to": {"a": 1, "b": 2}},
                       session=session)
    assert ds["x"].values.tolist() == [4.0, 5.0]


def test_a_plain_function_needs_no_registration(tmp_path, session):
    def read_any(path):
        return pd.DataFrame({"T": [1.0, 2.0]})

    path = tmp_path / "data.whatever"
    path.write_text("")
    ds = senselib.read(path, reader=read_any, raw_only=True, session=session)
    assert ds["T"].values.tolist() == [1.0, 2.0]
    assert list(ds.dims) == ["sample"]


# --- messages for common mistakes --------------------------------------------


def test_bare_decorator_on_a_function_asks_for_a_key():
    with pytest.raises(PluginError, match=r'@reader on read_it needs a key, for example @reader\("my-format", '
                                          r'extensions=\[".xyz"\]\)'):
        @senselib.reader
        def read_it(path):
            return None


def test_class_without_its_method():
    with pytest.raises(PluginError, match=r"Reader 'broken-class': the class Broken needs a method "
                                          r"read\(self, source, options=None\)"):
        @senselib.reader
        class Broken(senselib.Reader):
            key = "broken-class"


def test_class_without_a_key():
    with pytest.raises(PluginError, match=r'Writer class NoKey needs a key: add key = "my-format"'):
        @senselib.writer
        class NoKey(senselib.Writer):
            def write(self, dataset, target, options=None):
                return None


def test_function_with_the_wrong_inputs():
    with pytest.raises(PluginError, match=r"Writer 'broken-writer': write_it should take \(dataset, path\)\."):
        @senselib.writer("broken-writer", extensions=[".bw"])
        def write_it(dataset):
            return None


def test_function_with_a_required_extra_input():
    with pytest.raises(PluginError, match=r"read_it should take \(path\), and give further arguments a default"):
        @senselib.reader("needs-more")
        def read_it(path, header):
            return None


def test_decorator_with_arguments_on_a_class():
    with pytest.raises(PluginError, match="put @reader without arguments on a class"):
        @senselib.reader("x")
        class X(senselib.Reader):
            key = "x"

            def read(self, source, options=None):
                return None


def test_reader_returning_something_else(tmp_path, session):
    @senselib.reader("odd", extensions=[".odd"])
    def read_odd(path):
        return [1, 2, 3]

    path = tmp_path / "a.odd"
    path.write_text("")
    with pytest.raises(PluginError, match="Reader 'odd': read_odd returned list. Return a pandas DataFrame"):
        senselib.read(path, session=session)


# --- a table with two fields of the same name ----------------------------------


def two_days(**index) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-01", periods=2, tz="UTC", **index)


SAME_NAME = {
    "time index and column": (
        pd.DataFrame({"time": [20, 30], "x": [1.0, 2.0]}, index=two_days()),
        "the time index and the column 'time' would both become 'time'. Rename the column 'time' before "
        "returning the table."),
    "named time index and column": (
        pd.DataFrame({"time": [20, 30]}, index=two_days(name="when")),
        "the time index 'when' and the column 'time' would both become 'time'. Rename the column 'time'"),
    "row index and column": (
        pd.DataFrame({"sample": [5, 6], "x": [1.0, 2.0]}),
        "the unnamed row index and the column 'sample' would both become 'sample'. Rename the column 'sample'"),
    "named index and column": (
        pd.DataFrame({"depth": [7.0, 9.0]}, index=pd.Index([0.5, 1.0], name="depth")),
        "the index 'depth' and the column 'depth' would both become 'depth'. Rename the column 'depth'"),
    "unnamed index and column": (
        pd.DataFrame({"index": [1, 2]}, index=pd.Index([3, 7])),
        "the unnamed index and the column 'index' would both become 'index'. Rename the column 'index'"),
    "index level and column": (
        pd.DataFrame({"level_1": [1]}, index=pd.MultiIndex.from_tuples([(1, 2)])),
        "the unnamed index level 1 and the column 'level_1' would both become 'level_1'."),
    "columns 1 and '1'": (
        pd.DataFrame([[1.0, 2.0]], columns=[1, "1"]),
        "the column 1 and the column '1' would both become '1'. Give each column its own name before "
        "returning the table."),
    "the same column twice": (
        pd.DataFrame([[1.0, 2.0]], columns=["a", "a"]),
        "the column 'a' appears twice. Give each column its own name"),
    "the same index level twice": (
        pd.DataFrame({"x": [1.0]}, index=pd.MultiIndex.from_arrays([[1], [2]], names=["a", "a"])),
        "the index level 'a' appears twice. Give each index level its own name"),
}


@pytest.mark.parametrize("table, message", SAME_NAME.values(), ids=SAME_NAME.keys())
def test_a_table_with_two_fields_of_the_same_name_stops(tmp_path, session, table, message):
    before = table.copy()
    path = tmp_path / "a.csv"
    path.write_text("x\n1\n", encoding="utf-8")
    with pytest.raises(PluginError, match="^Reader '<lambda>': <lambda> returned a DataFrame in which "
                                          + re.escape(message)):
        senselib.read(path, reader=lambda path: table, session=session)
    pd.testing.assert_frame_equal(table, before)
    assert table.index.names == before.index.names


def test_a_step_returning_such_a_table_stops(tmp_path, session):
    @senselib.step("timed")
    def timed(dataset):
        return pd.DataFrame({"time": dataset["x"].values}, index=two_days())

    path = tmp_path / "a.csv"
    path.write_text("x\n1\n2\n", encoding="utf-8")
    with pytest.raises(PluginError, match=re.escape("Step 'timed': timed returned a DataFrame in which the time "
                                                    "index and the column 'time' would both become 'time'.")):
        senselib.read(path, pipeline_apply_stages=["timed"], session=session)


def test_times_in_the_index_stay_the_time_when_no_column_has_its_name(tmp_path, session):
    table = pd.DataFrame({"Time": [20, 30], 4: [1.0, 2.0]}, index=two_days(name="when"))
    path = tmp_path / "a.csv"
    path.write_text("x\n1\n", encoding="utf-8")
    ds = senselib.read(path, reader=lambda path: table, raw_only=True, session=session)
    assert ds["time"].values.astype("datetime64[s]").astype(str).tolist() == ["2026-01-01T00:00:00",
                                                                             "2026-01-02T00:00:00"]
    assert ds["time"].attrs["original_name"] == "when"
    assert ds["time"].attrs["time_zone"] == "UTC, from the zone stated in the file"
    assert ds["Time"].values.tolist() == [20, 30] and ds["4"].values.tolist() == [1.0, 2.0]


def test_names_with_a_typo_are_noted(tmp_path, session, caplog):
    @senselib.reader("typo", extensions=[".typo"], names={"temprature": ["T"]})
    def read_typo(path):
        return pd.DataFrame({"T": [1.0]})

    path = tmp_path / "a.typo"
    path.write_text("")
    with caplog.at_level("WARNING", logger="senselib"):
        senselib.read(path, session=session)
    assert ("SenseLib does not know the parameter 'temprature'; the closest match is 'temperature'."
            in caplog.text)


def test_units_for_a_missing_column_are_noted(tmp_path, session, caplog):
    @senselib.reader("units", extensions=[".units"], units={"T": "K", "X": "m"})
    def read_units(path):
        return pd.DataFrame({"T": [1.0]})

    path = tmp_path / "a.units"
    path.write_text("")
    with caplog.at_level("WARNING", logger="senselib"):
        ds = senselib.read(path, raw_only=True, session=session)
    assert ds["T"].attrs["units"] == "K"
    assert "units are given for 'X', which read_units did not return" in caplog.text


def test_a_notebook_cell_run_again_replaces_its_reader(tmp_path, session):
    for value in (1.0, 2.0):
        @senselib.reader("cell", extensions=[".cell"])
        def read_cell(path, _value=value):
            return pd.DataFrame({"x": [_value]})

    path = tmp_path / "a.cell"
    path.write_text("")
    assert senselib.read(path, raw_only=True, session=session)["x"].values.tolist() == [2.0]
