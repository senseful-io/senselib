# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in writers (netCDF, CSV and Excel) and a netCDF round trip.

For each writer: what it writes reads back, what it reports as lost, and a
failed write leaves nothing behind and a file already there as it was. Text
is written as it is, and Excel stores it as text, not as a formula.
"""

from __future__ import annotations

import importlib.util
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import senselib
from senselib.api.io import DataIOManager
from senselib.errors import DependencyError, FormatDetectionError, OptionError, WriterError
from senselib.registry.plugins import BUILTINS, Session
from senselib.writers.csv import CsvWriter
from senselib.writers.excel import ExcelWriter
from senselib.writers.netcdf import NetCdfWriter


def dataset() -> xr.Dataset:
    ds = xr.Dataset(
        {"temperature": ("time", [4.5, 4.7, np.nan]), "flag": ("time", np.array([0, 1, 0], dtype="int8"))},
        coords={"time": pd.date_range("2026-11-10", periods=3, freq="10min")},
        attrs={"title": "Test", "nested": {"a": 1}},
    )
    ds["temperature"].attrs = {"units": "degree_C", "long_name": "Temperature"}
    return ds


# --- netCDF ------------------------------------------------------------------


def test_netcdf_keeps_values_and_attributes(tmp_path):
    target = tmp_path / "out.nc"
    result = NetCdfWriter().write(dataset(), target)
    assert result.target == target and result.losses == []
    with xr.open_dataset(target) as back:
        np.testing.assert_array_equal(back["temperature"].values, dataset()["temperature"].values)
        assert back["temperature"].attrs["units"] == "degree_C"
        assert back["flag"].dtype == np.int8
        assert back.attrs["title"] == "Test"
        assert back.attrs["nested"] == '{"a": 1}'


def test_netcdf_replaces_slashes_in_names_unless_told_not_to(tmp_path):
    ds = xr.Dataset({"a/b": ("time", [1.0])}, coords={"time": [0]})
    NetCdfWriter().write(ds, tmp_path / "out.nc")
    with xr.open_dataset(tmp_path / "out.nc") as back:
        assert "a_b" in back
    with pytest.raises(WriterError):
        NetCdfWriter().write(ds, tmp_path / "strict.nc", {"sanitize_names": "no"})
    assert not (tmp_path / "strict.nc").exists()


def test_netcdf_failure_leaves_no_partial_file(tmp_path, monkeypatch):
    def fail(self, path, *args, **kwargs):
        open(path, "wb").write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", fail)
    with pytest.raises(WriterError, match="disk full"):
        NetCdfWriter().write(dataset(), tmp_path / "out.nc")
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "old.nc").write_bytes(b"old")
    with pytest.raises(WriterError, match="Could not write netCDF file '.*old.nc': disk full"):
        NetCdfWriter().write(dataset(), tmp_path / "old.nc")
    assert (tmp_path / "old.nc").read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["old.nc"]


@pytest.mark.skipif(os.name == "nt", reason="File modes are POSIX permissions.")
@pytest.mark.parametrize("umask", [0o022, 0o002, 0o077])
def test_netcdf_output_gets_the_mode_of_any_new_file(tmp_path, umask):
    previous = os.umask(umask)
    try:
        NetCdfWriter().write(dataset(), tmp_path / "out.nc")
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "out.nc").stat().st_mode) == 0o666 & ~umask


# --- CSV ---------------------------------------------------------------------


def test_csv_writes_names_and_values_and_reports_the_loss(tmp_path):
    target = tmp_path / "out.csv"
    result = CsvWriter().write(dataset(), target)
    assert any("Units" in loss for loss in result.losses)
    table = pd.read_csv(target)
    assert list(table.columns) == ["time", "temperature", "flag"]
    np.testing.assert_allclose(table["temperature"].values[:2], [4.5, 4.7])


def text_dataset() -> xr.Dataset:
    return xr.Dataset({"comment": ("row", ["=1+1", "ok"]), "=SUM(A1)": ("row", [0.25, 2.5])},
                      coords={"row": ["=2+2", "@cmd"]})


def test_csv_writes_text_as_it_is_in_names_values_and_coordinates(tmp_path):
    CsvWriter().write(text_dataset(), tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text(encoding="utf-8").splitlines() == [
        "row,comment,=SUM(A1)", "=2+2,=1+1,0.25", "@cmd,ok,2.5"]


def test_csv_failure_leaves_a_file_already_there_as_it_was(tmp_path, monkeypatch):
    target = tmp_path / "out.csv"
    target.write_text("old", encoding="utf-8")

    def fail(self, path, *args, **kwargs):
        open(path, "w").write("partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError, match="disk full"):
        CsvWriter().write(dataset(), target)
    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]


def test_csv_needs_no_time_coordinate(tmp_path):
    ds = xr.Dataset({"x": ("sample", [1.0, 2.0])}, coords={"sample": [0, 1]})
    CsvWriter().write(ds, tmp_path / "out.csv")
    assert pd.read_csv(tmp_path / "out.csv")["x"].tolist() == [1.0, 2.0]


def test_csv_coordinate_option_is_checked(tmp_path):
    with pytest.raises(OptionError, match="The coordinate 'depth' is not in the dataset. Its coordinates are: time"):
        CsvWriter().write(dataset(), tmp_path / "out.csv", {"coordinate": "depth"})


# --- Excel -------------------------------------------------------------------


def test_excel_without_the_extra_says_how_to_install(tmp_path, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "openpyxl" else real(name, *a))
    with pytest.raises(DependencyError, match=r'pip install "senselib\[excel\]"'):
        ExcelWriter().write(dataset(), tmp_path / "out.xlsx")
    assert not (tmp_path / "out.xlsx").exists()


@pytest.mark.skipif(importlib.util.find_spec("openpyxl") is None, reason="needs the excel extra (openpyxl)")
def test_excel_with_the_extra(tmp_path):
    result = ExcelWriter().write(dataset(), tmp_path / "out.xlsx")
    assert result.losses
    table = pd.read_excel(tmp_path / "out.xlsx")
    assert list(table.columns) == ["time", "temperature", "flag"]


@pytest.mark.skipif(importlib.util.find_spec("openpyxl") is None, reason="needs the excel extra (openpyxl)")
def test_excel_stores_text_as_text_in_names_values_and_coordinates(tmp_path):
    import openpyxl

    ExcelWriter().write(text_dataset(), tmp_path / "out.xlsx")
    book = openpyxl.load_workbook(tmp_path / "out.xlsx")
    cells = [[(cell.value, cell.data_type) for cell in row] for row in book.active.iter_rows()]
    book.close()
    assert cells == [[("row", "s"), ("comment", "s"), ("=SUM(A1)", "s")],
                     [("=2+2", "s"), ("=1+1", "s"), (0.25, "n")],
                     [("@cmd", "s"), ("ok", "s"), (2.5, "n")]]


ERROR_VALUES = ["#NULL!", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#N/A"]


@pytest.mark.skipif(importlib.util.find_spec("openpyxl") is None, reason="needs the excel extra (openpyxl)")
def test_excel_stores_text_that_reads_as_an_error_value_as_text(tmp_path):
    import openpyxl

    text = xr.Dataset({"#N/A": ("row", ERROR_VALUES), "value": ("row", [0.5] * 7)},
                      coords={"row": ERROR_VALUES[::-1]})
    ExcelWriter().write(text, tmp_path / "out.xlsx")
    book = openpyxl.load_workbook(tmp_path / "out.xlsx")
    cells = [[(cell.value, cell.data_type) for cell in row] for row in book.active.iter_rows()]
    book.close()
    assert cells == [[("row", "s"), ("#N/A", "s"), ("value", "s")]] + [
        [(coordinate, "s"), (value, "s"), (0.5, "n")] for coordinate, value in zip(ERROR_VALUES[::-1], ERROR_VALUES)]


@pytest.mark.skipif(importlib.util.find_spec("openpyxl") is None, reason="needs the excel extra (openpyxl)")
def test_excel_failure_leaves_a_file_already_there_as_it_was(tmp_path, session):
    target = tmp_path / "out.xlsx"
    target.write_bytes(b"old")
    control = xr.Dataset({"comment": ("row", ["a\x01b"])}, coords={"row": [0]})
    with pytest.raises(WriterError, match="cannot be used in worksheets"):
        senselib.write(control, target, session=session)
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.xlsx"]


def whole_file_writer(name: str):
    if name.endswith(".xlsx"):
        if importlib.util.find_spec("openpyxl") is None:
            pytest.skip("needs the excel extra (openpyxl)")
        return ExcelWriter()
    return NetCdfWriter() if name.endswith(".nc") else CsvWriter()


@pytest.mark.skipif(os.name == "nt", reason="File modes are POSIX permissions.")
@pytest.mark.parametrize("name", ["out.nc", "out.csv", "out.xlsx"])
def test_every_writer_keeps_the_mode_of_a_file_already_there(tmp_path, name):
    writer = whole_file_writer(name)
    kept, new = tmp_path / name, tmp_path / f"new-{name}"
    kept.write_bytes(b"old")
    kept.chmod(0o600)
    previous = os.umask(0o027)
    try:
        writer.write(dataset(), kept)
        writer.write(dataset(), new)
    finally:
        os.umask(previous)
    assert kept.read_bytes() != b"old"
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert stat.S_IMODE(new.stat().st_mode) == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([name, f"new-{name}"])


@pytest.mark.parametrize("name", ["out.nc", "out.csv", "out.xlsx"])
def test_every_writer_writes_the_file_a_link_points_to_and_keeps_the_link(tmp_path, name):
    writer = whole_file_writer(name)
    (tmp_path / "data").mkdir()
    (tmp_path / "links").mkdir()
    real = tmp_path / "data" / name
    real.write_bytes(b"old")
    link = tmp_path / "links" / name
    try:
        link.symlink_to(Path("..") / "data" / name)
    except (OSError, NotImplementedError):
        pytest.skip("This system does not let the tests make a link.")
    result = writer.write(dataset(), link)
    assert result.target == link
    assert link.is_symlink() and os.readlink(link) == str(Path("..") / "data" / name)
    assert real.read_bytes() != b"old" and link.read_bytes() == real.read_bytes()
    assert [p.name for p in (tmp_path / "data").iterdir()] == [name]
    assert [p.name for p in (tmp_path / "links").iterdir()] == [name]


def test_writer_is_chosen_by_extension_and_unknown_ones_are_explained(tmp_path, session):
    assert senselib.write(dataset(), tmp_path / "a.nc", session=session).target.exists()
    assert senselib.write(dataset(), tmp_path / "b.dat", format="csv", session=session).losses
    with pytest.raises(senselib.errors.FormatDetectionError,
                       match=r"No writer found for extension: \.xyz\. Supported extensions: \.csv, \.nc, \.xlsx\. "
                             r"Choose an output file"):
        senselib.write(dataset(), tmp_path / "c.xyz", session=session)


OTHER_WRITER = """
from pathlib import Path

from senselib import Writer, WriteResult


class OtherWriter(Writer):
    extension = "{extension}"

    def write(self, dataset, target, options=None):
        Path(target).write_text("{key}")
        return WriteResult(target=Path(target))
"""


def install_writer(site, key: str, extension: str) -> None:
    site.install(f"{key}-writer", {"senselib.writers": {key: f"{key}_writer:OtherWriter"}},
                 {f"{key}_writer.py": OTHER_WRITER.format(extension=extension, key=key)})


@pytest.mark.parametrize("plugin", ["aaa", "zzz"])
def test_a_builtin_writer_keeps_its_extension_and_a_note_names_it(tmp_path, site, plugin):
    install_writer(site, plugin, ".nc")
    s = Session(builtins=BUILTINS)
    assert DataIOManager(s).find_writer(tmp_path / "results.nc")[0] == "netcdf"
    result = senselib.write(dataset(), tmp_path / "out.nc", session=s)
    with xr.open_dataset(tmp_path / "out.nc") as back:
        assert "temperature" in back
    assert [d.message for d in result.diagnostics] == [
        f"Used 'netcdf' for out.nc. Installed plugins also write '.nc' files: {plugin}. "
        "To use one of them: --output-format KEY (format= in Python)."]
    chosen = senselib.write(dataset(), tmp_path / "other.nc", format=plugin, session=s)
    assert (tmp_path / "other.nc").read_text() == plugin
    assert chosen.diagnostics == []


def test_a_writer_alone_with_its_extension_gets_no_note(tmp_path, session):
    assert senselib.write(dataset(), tmp_path / "out.nc", session=session).diagnostics == []


def test_an_extension_that_several_plugins_write_asks_which(tmp_path, site):
    install_writer(site, "zzz", ".foo")
    install_writer(site, "aaa", ".foo")
    s = Session(builtins=BUILTINS)
    with pytest.raises(FormatDetectionError) as raised:
        senselib.write(dataset(), tmp_path / "out.foo", session=s)
    assert str(raised.value) == ("Several writers write '.foo' files: aaa, zzz. Choose one with --output-format KEY "
                                 "(format= in Python).")
    assert not (tmp_path / "out.foo").exists()
    senselib.write(dataset(), tmp_path / "out.foo", format="zzz", session=s)
    assert (tmp_path / "out.foo").read_text() == "zzz"


# --- netCDF round trip -------------------------------------------------------


def test_netcdf_round_trip(tmp_path, session):
    source = tmp_path / "station.csv"
    source.write_text("time,temperature [degree_C],RH [%]\n"
                      "2026-11-10T10:00,4.5,80\n2026-11-10T10:10,4.7,81\n", encoding="utf-8")
    first = senselib.read(source, session=session)
    senselib.write(first, tmp_path / "out.nc", session=session)
    second = senselib.read(tmp_path / "out.nc", raw_only=True, session=session)
    assert set(second.variables) == set(first.variables)
    for name in first.variables:
        np.testing.assert_array_equal(second[name].values, first[name].values)
        for key, value in first[name].attrs.items():
            assert str(second[name].attrs[key]) == str(value), (name, key)
    for key in first.attrs:
        assert key in second.attrs, key
