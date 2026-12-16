# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in CSV reader: what it finds on its own, record widths, exact numbers, encodings and time zones."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

import senselib
from senselib.contracts import SourceRef
from senselib.errors import OptionError, ReaderError
from senselib.readers.csv import CsvReader


def read(path, **options):
    result = CsvReader().read(SourceRef(path), options)
    return result.dataset, [d.message for d in result.diagnostics]


def note(notes, start):
    return next((n for n in notes if n.startswith(start)), None)


# --- what the reader finds, and its options ----------------------------------


def test_comma_file_with_no_options(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("time,temp [deg C],RH\n2026-11-10 10:00,4.5,80\n2026-11-10 10:10,4.7,81\n", encoding="utf-8")
    ds, notes = read(path)
    assert list(ds.data_vars) == ["temp", "RH"]
    assert ds["temp"].attrs["units"] == "deg C"
    assert "units" not in ds["RH"].attrs
    np.testing.assert_allclose(ds["temp"].values, [4.5, 4.7])
    assert str(ds["time"].values[1]).startswith("2026-11-10T10:10")
    assert note(notes, "Columns are separated by comma")
    assert note(notes, "Used column 'time' as time")


def test_semicolon_and_decimal_comma_are_found_and_reported(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("Datum;Wert;Text\n10.11.2026 10:00;1,5;a\n10.11.2026 10:10;2,25;b\n", encoding="utf-8")
    ds, notes = read(path)
    np.testing.assert_allclose(ds["Wert"].values, [1.5, 2.25])
    assert list(ds["Text"].values) == ["a", "b"]
    assert str(ds["time"].values[0]).startswith("2026-11-10T10:00")
    assert ds["time"].attrs["original_name"] == "Datum"
    assert note(notes, "Columns are separated by semicolon")
    assert note(notes, "Numbers use a decimal comma")


def test_explicit_options_are_used_and_not_reported(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("a|b|when\n1|2|2026-01-01\n3|4|2026-01-02\n", encoding="utf-8")
    ds, notes = read(path, delimiter="|", decimal=".", time_column="when", encoding="utf-8")
    assert list(ds.data_vars) == ["a", "b"]
    assert ds.sizes["time"] == 2
    assert not note(notes, "Columns are separated")
    assert note(notes, "Read as utf-8")


def test_gzip_file(tmp_path):
    path = tmp_path / "station.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("time,x\n2026-01-01T00:00,1\n2026-01-01T00:01,2\n")
    ds, _ = read(path)
    np.testing.assert_allclose(ds["x"].values, [1, 2])


def test_rows_are_numbered_with_a_note_when_there_is_no_time(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("depth,value\n1,10\n2,20\n3,30\n", encoding="utf-8")
    ds, notes = read(path)
    assert list(ds.dims) == ["sample"]
    assert list(ds["sample"].values) == [0, 1, 2]
    assert list(ds.data_vars) == ["depth", "value"]
    assert note(notes, "Found no time column, so the rows are numbered")


def test_unknown_time_column_says_which_exist(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(OptionError, match="There is no column 'c'.*Its columns are: a, b"):
        read(path, time_column="c")


def test_unknown_option_suggests_the_close_one(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(OptionError, match="Did you mean 'delimiter'"):
        read(path, delimter=";")


def test_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="is empty"):
        read(path)


def test_mixed_decimal_marks_stop_the_reading(tmp_path):
    path = tmp_path / "mixed.csv"
    path.write_text("a;b\n1,5;2.5\n2,5;3.5\n3,5;4\n", encoding="utf-8")
    with pytest.raises(ReaderError, match=r"Column 'b' of mixed.csv uses a decimal point.*--reader-arg decimal="):
        read(path)


def test_a_decimal_comma_in_a_comma_file_stops_the_reading(tmp_path):
    path = tmp_path / "quoted.csv"
    path.write_text('a,b\n"1,5",2\n"2,5",3\n', encoding="utf-8")
    with pytest.raises(ReaderError, match=r"Column 'a' of quoted.csv uses a decimal comma.*thousands=,"):
        read(path)


def test_a_given_decimal_mark_keeps_the_other_style_as_text(tmp_path):
    path = tmp_path / "mixed.csv"
    path.write_text("a;b\n1,5;2.5\n2,5;3.5\n3,5;4\n", encoding="utf-8")
    ds, notes = read(path, decimal=",")
    np.testing.assert_allclose(ds["a"].values, [1.5, 2.5, 3.5])
    assert list(ds["b"].values) == ["2.5", "3.5", "4"]
    assert note(notes, "Column 'b' does not use the decimal comma, so it is kept as text")


def test_thousands_separators_are_removed_only_when_given(tmp_path):
    path = tmp_path / "grouped.csv"
    path.write_text("a;b\n1.234,5;1\n12.345.678,25;2\n-1.000;3\n", encoding="utf-8")
    with pytest.raises(ReaderError, match=r"uses a decimal comma.*--reader-arg decimal=, --reader-arg thousands=\."):
        read(path)
    ds, _ = read(path, decimal=",", thousands=".")
    np.testing.assert_allclose(ds["a"].values, [1234.5, 12345678.25, -1000.0])


def test_grouped_thousands_are_kept_as_text_with_a_note(tmp_path):
    path = tmp_path / "grouped.csv"
    path.write_text("a,b\n\"1,234.5\",1.5\n\"2,000\",2.5\n", encoding="utf-8")
    ds, notes = read(path)
    assert list(ds["a"].values) == ["1,234.5", "2,000"]
    assert note(notes, "Column 'a' looks like numbers with thousands separators, so it is kept as text. "
                       "To read it as numbers: --reader-arg thousands=,")
    ds, _ = read(path, thousands=",")
    np.testing.assert_allclose(ds["a"].values, [1234.5, 2000.0])


def test_thousands_separators_must_group_three_digits(tmp_path):
    path = tmp_path / "grouped.csv"
    path.write_text("a;b\n2.5;1\n1.234;2\n", encoding="utf-8")
    ds, notes = read(path, decimal=",", thousands=".")
    assert list(ds["a"].values) == ["2.5", "1.234"]


@pytest.mark.parametrize("options, message", [
    ({"decimal": "x"}, "must be '.' or ','"),
    ({"decimal": ",", "thousands": ","}, "thousands separator must be one character"),
    ({"thousands": "ab"}, "thousands separator must be one character"),
])
def test_wrong_marks_say_what_is_allowed(tmp_path, options, message):
    path = tmp_path / "table.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(OptionError, match=message):
        read(path, **options)


def test_large_whole_numbers_that_lose_precision_get_a_warning(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text("count,exact\n9007199254740993,9007199254740992\n9007199254740995,1\n", encoding="utf-8")
    result = CsvReader().read(SourceRef(path), {})
    ds = result.dataset
    assert ds["count"].dtype == np.float64
    assert ds["count"].values[0] == 9007199254740992.0
    warnings = [d.message for d in result.diagnostics if d.level == "warning"]
    assert warnings == ["Column 'count' holds whole numbers too large to keep exactly: 9007199254740993 is read "
                        "as 9007199254740992. Numbers are read as 64-bit floating point, which holds whole "
                        "numbers exactly only up to 2^53 = 9007199254740992."]


def test_whole_numbers_that_fit_get_no_warning(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text("a;b\n-9.007.199.254.740.992;1,5\n123;2,5\n", encoding="utf-8")
    result = CsvReader().read(SourceRef(path), {"decimal": ",", "thousands": "."})
    assert result.dataset["a"].values[0] == -(2**53)
    assert not [d for d in result.diagnostics if d.level == "warning"]


@pytest.mark.parametrize("word", ["NaN", "nan", "NA", "N/A", "#N/A", "null", "None"])
def test_words_for_missing_values_are_read_as_missing(tmp_path, word):
    path = tmp_path / "gaps.csv"
    path.write_text(f"a,b,c\n1,{word},x\n2,3,{word}\n", encoding="utf-8")
    ds, notes = read(path)
    np.testing.assert_allclose(ds["b"].values, [np.nan, 3.0])
    assert list(ds["c"].values) == ["x", word]
    assert note(notes, f"Read '{word}' as a missing value in column 'b'.")


def test_a_column_called_sample_does_not_clash_with_the_numbered_rows(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text("sample,value\n7,10\n9,20\n", encoding="utf-8")
    ds, notes = read(path)
    assert list(ds.dims) == ["row"]
    np.testing.assert_allclose(ds["sample"].values, [7, 9])
    assert note(notes, "Found no time column, so the rows are numbered along 'row', "
                       "since a column is called 'sample'.")


def test_a_header_without_rows_is_refused_with_a_message(tmp_path):
    path = tmp_path / "header.csv"
    path.write_text("time,value\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="header.csv has column names but no rows of values"):
        read(path)


def test_times_with_different_offsets_are_converted_to_utc(tmp_path):
    path = tmp_path / "summer.csv"
    path.write_text("time,x\n2026-07-01T10:00+02:00,1\n2026-11-10T10:00+01:00,2\n2026-11-10T10:00Z,3\n",
                    encoding="utf-8")
    ds, _ = read(path)
    assert [str(t)[:16] for t in ds["time"].values] == ["2026-07-01T08:00", "2026-11-10T09:00", "2026-11-10T10:00"]
    assert ds["time"].attrs["time_zone"] == "UTC, from the zone stated in the file"


def test_a_time_column_with_different_offsets_is_found_by_its_values(tmp_path):
    path = tmp_path / "summer.csv"
    path.write_text("when,x\n2026-07-01T10:00+02:00,1\n2026-11-10T10:00+01:00,2\n", encoding="utf-8")
    ds, notes = read(path)
    assert [str(t)[:16] for t in ds["time"].values] == ["2026-07-01T08:00", "2026-11-10T09:00"]
    assert note(notes, "Used column 'when' as time")


def test_times_with_and_without_a_zone_are_refused(tmp_path):
    path = tmp_path / "half.csv"
    path.write_text("time,x\n2026-07-01T10:00+02:00,1\n2026-07-01T11:00,2\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="state their time zone and others do not"):
        read(path)


def test_plain_numbers_in_a_time_column_say_how_to_read_them_as_values(tmp_path):
    path = tmp_path / "epoch.csv"
    path.write_text("time,x\n1700000000,1\n1700000600,2\n", encoding="utf-8")
    with pytest.raises(ReaderError, match=r"Column 'time' of epoch.csv holds plain numbers.*time_column=none"):
        read(path)
    ds, notes = read(path, time_column="none")
    assert list(ds.dims) == ["sample"]
    np.testing.assert_allclose(ds["time"].values, [1700000000, 1700000600])
    assert not note(notes, "Found no time column")


def test_compact_dates_are_still_read_as_times(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text("date,x\n20261110,1\n20261111,2\n", encoding="utf-8")
    ds, _ = read(path)
    assert str(ds["time"].values[1]).startswith("2026-11-11")


# --- dates and times of day, the order of day and month, zones in the header ---


@pytest.mark.parametrize("text, dates, clock", [
    ("time,date,x\n11:15:12,2010-02-01,1\n11:16:14,2010-02-01,2\n", "date", "time"),
    ("Date,Time,x\n2010-02-01,11:15:12,1\n2010-02-01,11:16:14,2\n", "Date", "Time"),
    ("DATUM;UHRZEIT;x\n01.02.2010;11:15:12;1\n01.02.2010;11:16:14;2\n", "DATUM", "UHRZEIT"),
])
def test_a_column_of_dates_and_one_of_times_of_day_are_combined_with_a_note(tmp_path, text, dates, clock):
    path = tmp_path / "split.csv"
    path.write_text(text, encoding="utf-8")
    ds, notes = read(path)
    assert [str(t) for t in ds["time"].values.astype("datetime64[s]")] == ["2010-02-01T11:15:12",
                                                                         "2010-02-01T11:16:14"]
    assert list(ds.data_vars) == ["x"]
    assert ds["time"].attrs["original_name"] == f"{dates} + {clock}"
    assert note(notes, f"Combined the dates in column '{dates}' and the times of day in column '{clock}' into "
                       "one time. To number the rows instead: --reader-arg time_column=none")
    named, _ = read(path, time_column=clock)
    np.testing.assert_array_equal(named["time"].values, ds["time"].values)
    rows, _ = read(path, time_column="none")
    assert list(rows.dims) == ["sample"] and {dates, clock} <= set(rows.data_vars)


def test_a_row_with_a_date_but_no_time_of_day_is_refused(tmp_path):
    path = tmp_path / "split.csv"
    path.write_text("date,time,x\n2010-02-01,11:15,1\n2010-02-02,,2\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="row 2 below the header has a value in column 'date' but none in "
                                          "column 'time'"):
        read(path)


@pytest.mark.parametrize("text, options, example", [
    ("time,x\n11:15:12,1\n11:16:14,2\n", {}, "11:15:12"),
    ("time,x\n11:15 PM,1\n", {}, "11:15 PM"),
    ("time,x\n11:15:12Z,1\n", {}, "11:15:12Z"),
    ("time,x\n2010-02-01 11:15,1\n11:16,2\n", {}, "11:16"),
    ("time,x\n11:15 Feb 1,1\n", {}, "11:15 Feb 1"),
    ("clock,x\n11:15,1\n", {"time_column": "clock"}, "11:15"),
])
def test_times_of_day_without_a_date_stop_the_reading(tmp_path, text, options, example):
    path = tmp_path / "clock.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ReaderError) as raised:
        read(path, **options)
    assert str(raised.value).endswith(f"holds times of day without a date, such as {example}. SenseLib does not "
                                      "take the date from the day of reading. Add the dates in a column named "
                                      "'date', or number the rows with --reader-arg time_column=none.")


@pytest.mark.parametrize("text, where, example", [
    ("time,x\n01/02,1\n03/02,2\n", "column 'time'", "01/02"),
    ("time,x\n13/02,1\n14/02,2\n", "column 'time'", "13/02"),
    ("time,x\n01.02.,1\n03.02.,2\n", "column 'time'", "01.02."),
    ("time,x\n2010-02-01 11:15,1\n01-02 11:16,2\n", "column 'time'", "01-02 11:16"),
    ("time,x\n11:15 01/02,1\n", "column 'time'", "11:15 01/02"),
    ("date,time,x\n01/02,11:15,1\n03/02,11:16,2\n", "columns 'date' and 'time'", "01/02 11:15"),
    ("time,x\nFeb 1,1\nFeb 2,2\n", "column 'time'", "Feb 1"),
    ("time,x\nFeb 1 11:15,1\n", "column 'time'", "Feb 1 11:15"),
])
def test_dates_without_a_year_stop_the_reading(tmp_path, text, where, example):
    path = tmp_path / "days.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ReaderError) as raised:
        read(path)
    assert str(raised.value) == (f"The dates in {where} of days.csv, such as {example}, have no year, and SenseLib "
                                 "does not add one. Write the dates with their year, or number the rows with "
                                 "--reader-arg time_column=none.")


def test_a_column_of_times_of_day_is_not_taken_as_time_by_its_values(tmp_path):
    path = tmp_path / "clock.csv"
    path.write_text("clock,x\n11:15,1\n11:16,2\n", encoding="utf-8")
    ds, notes = read(path)
    assert list(ds.dims) == ["sample"]
    assert list(ds["clock"].values) == ["11:15", "11:16"]
    assert note(notes, "Found no time column")


def test_a_column_called_time_besides_the_time_column_is_refused(tmp_path):
    path = tmp_path / "both.csv"
    path.write_text("timestamp,time,x\n2010-02-01 10:00,2010-02-01 10:00,1\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="has a column 'time' besides the time column 'timestamp'. Only one of "
                                          "them can become the time"):
        read(path)


@pytest.mark.parametrize("rows, options, expected, words", [
    ("01/02/2026\n13/02/2026", {}, ["2026-02-01", "2026-02-13"],
     "Read the dates in column 'time' day first, since 13/02/2026 cannot be read month first."),
    ("13/02/2026\n01/02/2026", {}, ["2026-02-13", "2026-02-01"], "Read the dates in column 'time' day first"),
    ("01/02/2026\n02/13/2026", {}, ["2026-01-02", "2026-02-13"],
     "Read the dates in column 'time' month first, since 02/13/2026 cannot be read day first."),
    ("01/02/2026\n03/02/2026", {"date_order": "DMY"}, ["2026-02-01", "2026-02-03"], None),
    ("01/02/2026\n03/02/2026", {"date_order": "mdy"}, ["2026-01-02", "2026-03-02"], None),
    ("01.02.2026\n03.02.2026", {}, ["2026-02-01", "2026-02-03"], None),
    ("11:15 01/02/2026\n11:16 13/02/2026", {}, ["2026-02-01", "2026-02-13"],
     "Read the dates in column 'time' day first, since 13/02/2026 cannot be read month first."),
    ("11:15 01/02/2026\n11:16 02/13/2026", {}, ["2026-01-02", "2026-02-13"],
     "Read the dates in column 'time' month first, since 02/13/2026 cannot be read day first."),
])
def test_one_order_of_day_and_month_holds_for_the_whole_column(tmp_path, rows, options, expected, words):
    path = tmp_path / "dates.csv"
    path.write_text("time,x\n" + "".join(f"{row},{n}\n" for n, row in enumerate(rows.split("\n"))),
                    encoding="utf-8")
    ds, notes = read(path, **options)
    assert [str(t)[:10] for t in ds["time"].values] == expected
    if words:
        assert note(notes, words)
    else:
        assert not note(notes, "Read the dates")


@pytest.mark.parametrize("rows, options, words", [
    ("01/02/2026\n03/02/2026", {},
     "The dates in column 'time' of dates.csv, such as 01/02/2026, can be read day first or month first, and none "
     "of them decides. Set the order with --reader-arg date_order=DMY (day first) or --reader-arg date_order=MDY "
     "(month first)."),
    ("01/02/2026\n13/02/2026\n02/13/2026", {},
     "The dates in column 'time' of dates.csv mix two orders: 13/02/2026 can only be read day first, and "
     "02/13/2026 only month first. Correct the dates in the file."),
    ("01/02/2026\n13/02/2026", {"date_order": "MDY"},
     "13/02/2026 in column 'time' of dates.csv cannot be read month first, as --reader-arg date_order=MDY asks."),
    ("11:15 01/02/2026\n11:16 03/02/2026", {},
     "The dates in column 'time' of dates.csv, such as 01/02/2026, can be read day first or month first"),
    ("11:15 13/02/2026\n11:16 02/13/2026", {},
     "The dates in column 'time' of dates.csv mix two orders: 13/02/2026 can only be read day first, and "
     "02/13/2026 only month first."),
])
def test_dates_whose_order_is_open_or_mixed_stop_the_reading(tmp_path, rows, options, words):
    path = tmp_path / "dates.csv"
    path.write_text("time,x\n" + "".join(f"{row},{n}\n" for n, row in enumerate(rows.split("\n"))),
                    encoding="utf-8")
    with pytest.raises(ReaderError) as raised:
        read(path, **options)
    assert words in str(raised.value)


# A date taken from the day of reading would differ from these on any day but the one in the file.
@pytest.mark.parametrize("header, rows, expected", [
    ("time,date", ["11:15:12,2010-02-01", "11:16:14,2010-02-02"], ["2010-02-01T11:15:12", "2010-02-02T11:16:14"]),
    ("Date,Time", ["2010-02-01,11:15:12", "2010-02-02,11:16:14"], ["2010-02-01T11:15:12", "2010-02-02T11:16:14"]),
    ("time", ["11:15:12 2010-02-01", "11:16:14 2010-02-02"], ["2010-02-01T11:15:12", "2010-02-02T11:16:14"]),
    ("time", ["11:15 01/02/2010", "11:16 13/02/2010"], ["2010-02-01T11:15:00", "2010-02-13T11:16:00"]),
    ("time", ["11:15 Feb 1 2010", "11:16 Feb 2 2010"], ["2010-02-01T11:15:00", "2010-02-02T11:16:00"]),
])
def test_times_are_those_in_the_file_whatever_the_day_of_reading(tmp_path, header, rows, expected):
    path = tmp_path / "times.csv"
    path.write_text(f"{header},x\n" + "".join(f"{row},{n}\n" for n, row in enumerate(rows)), encoding="utf-8")
    ds, _ = read(path)
    assert ds["time"].values.astype("datetime64[s]").astype(str).tolist() == expected


def test_an_unknown_date_order_says_what_is_allowed(tmp_path):
    path = tmp_path / "dates.csv"
    path.write_text("time,x\n2026-01-01,1\n", encoding="utf-8")
    with pytest.raises(OptionError, match="date_order must be DMY \\(day first\\) or MDY \\(month first\\), "
                                          "not 'YMD'"):
        read(path, date_order="YMD")


# --- two-digit years -----------------------------------------------------------

IN_YEAR = '''
import json
import sys
import time

how, path, year, values = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
real = time.localtime


def localtime(*args):
    return time.struct_time((year,) + tuple(real(*args))[1:])


time.localtime = localtime
import dateutil.parser  # its default parser takes the year of reading when it is imported
import xarray as xr

import senselib
from senselib.cli.router import CLIRouter

found = {}
for value in values:
    options = {} if value == "not given" else {"two_digit_years": value}
    if how == "api":
        times = senselib.read(path, raw_only=True, **options)["time"].values
    else:
        out = f"{path}-{len(found)}.nc"
        args = ["convert", "-i", path, "-o", out, "-q"]
        for name, given in options.items():
            args += ["--reader-arg", f"{name}={given}"]
        assert CLIRouter().route_and_execute(args) == 0
        with xr.open_dataset(out) as written:
            times = written["time"].values
    found[value] = [str(t)[:16] for t in times]
print(json.dumps(found))
'''

RULES = ["not given", "2000s", "1900s", "split-at-69", "closest-to-now"]


@pytest.mark.parametrize("how", ["api", "cli"])
def test_only_closest_to_now_reads_two_digit_years_by_the_year_of_reading(tmp_path, how):
    script = tmp_path / "in_year.py"
    script.write_text(IN_YEAR, encoding="utf-8")
    path = tmp_path / "years.csv"
    path.write_text("time,x\n13/02/68 10:00,1\n13/02/69 10:00,2\n13-Feb-75 10:00,3\n13/02/76 10:00,4\n",
                    encoding="utf-8")
    read_in = {}
    for year in (2025, 2026):
        run = subprocess.run([sys.executable, str(script), how, str(path), str(year), *RULES], capture_output=True,
                             text=True, check=False)
        assert run.returncode == 0, run.stderr
        read_in[year] = {value: [time[:4] for time in times]
                         for value, times in json.loads(run.stdout.splitlines()[-1]).items()}
        assert all(time[4:] == "-02-13T10:00" for times in json.loads(run.stdout.splitlines()[-1]).values()
                   for time in times)
    for year in (2025, 2026):
        assert read_in[year]["not given"] == read_in[year]["2000s"] == ["2068", "2069", "2075", "2076"]
        assert read_in[year]["1900s"] == ["1968", "1969", "1975", "1976"]
        assert read_in[year]["split-at-69"] == ["2068", "1969", "1975", "1976"]
    assert read_in[2025]["closest-to-now"] == ["2068", "2069", "1975", "1976"]
    assert read_in[2026]["closest-to-now"] == ["2068", "2069", "2075", "1976"]


@pytest.fixture
def read_in_2026(monkeypatch):
    real = time.localtime
    monkeypatch.setattr(time, "localtime", lambda *args: time.struct_time((2026,) + tuple(real(*args))[1:]))


@pytest.mark.parametrize("form", ["13/02/{}", "13-Feb-{}"])
@pytest.mark.parametrize("value, years, how", [
    (None, ["2068", "2069", "2075", "2076"], "as 20xx, such as 68 in {} as 2068. Set another rule with "
                                             "--reader-arg two_digit_years=1900s, split-at-69 or closest-to-now."),
    ("2000s", ["2068", "2069", "2075", "2076"], "as 20xx, such as 68 in {} as 2068."),
    ("1900S", ["1968", "1969", "1975", "1976"], "as 19xx, such as 68 in {} as 1968."),
    ("split-at-69", ["2068", "1969", "1975", "1976"],
     "with 00 to 68 as 20xx and 69 to 99 as 19xx, such as 68 in {} as 2068."),
    (" closest-to-now ", ["2068", "2069", "2075", "1976"],
     "as the year closest to the year of reading, 2026, such as 68 in {} as 2068. Read in another year, the same "
     "file can give other times."),
])
def test_each_rule_for_two_digit_years_reads_them_with_one_note(tmp_path, read_in_2026, form, value, years, how):
    path = tmp_path / "years.csv"
    path.write_text("time,x\n" + "".join(f"{form.format(short)},{n}\n" for n, short in enumerate([68, 69, 75, 76])),
                    encoding="utf-8")
    ds, notes = read(path, **({} if value is None else {"two_digit_years": value}))
    assert [str(t)[:10] for t in ds["time"].values] == [f"{year}-02-13" for year in years]
    said = [n for n in notes if n.startswith("Read the two-digit years")]
    assert said == ["Read the two-digit years in column 'time' " + how.format(form.format(68))]


@pytest.mark.parametrize("text, expected, words", [
    ("time,x\n01/02/05 10:00,1\n13/02/05 11:00,2\n", ["2005-02-01", "2005-02-13"],
     "Read the two-digit years in column 'time' as 20xx, such as 05 in 01/02/05 10:00 as 2005."),
    ("date,time,x\n02/01/75,10:00,1\n02/13/75,11:00,2\n", ["2075-02-01", "2075-02-13"],
     "Read the two-digit years in columns 'date' and 'time' as 20xx, such as 75 in 02/01/75 10:00 as 2075."),
    ("time,x\n75-02-01,1\n75-02-13,2\n", ["2075-02-01", "2075-02-13"],
     "Read the two-digit years in column 'time' as 20xx, such as 75 in 75-02-01 as 2075."),
])
def test_two_digit_years_with_a_clock_in_two_columns_or_first_get_one_note(tmp_path, text, expected, words):
    path = tmp_path / "years.csv"
    path.write_text(text, encoding="utf-8")
    ds, notes = read(path)
    assert [str(t)[:10] for t in ds["time"].values] == expected
    said = [n for n in notes if n.startswith("Read the two-digit years")]
    assert len(said) == 1 and said[0].startswith(words)


@pytest.mark.parametrize("text", ["time,x\n01/02/2075,1\n13/02/2075,2\n", "time,x\n2075-02-01,1\n2075-02-13,2\n",
                                  "time,x\n2075-02-01T10:00:00.1234,1\n"])
def test_four_digit_years_get_no_note(tmp_path, text):
    path = tmp_path / "years.csv"
    path.write_text(text, encoding="utf-8")
    ds, notes = read(path)
    assert str(ds["time"].values[0])[:10] == "2075-02-01"
    assert not note(notes, "Read the two-digit years")


def test_an_unknown_rule_for_two_digit_years_lists_the_rules(tmp_path):
    path = tmp_path / "years.csv"
    path.write_text("time,x\n01/02/75,1\n", encoding="utf-8")
    with pytest.raises(OptionError, match="two_digit_years must be 2000s, 1900s, split-at-69 or closest-to-now, "
                                          "not '19xx'"):
        read(path, two_digit_years="19xx")


def test_the_help_on_two_digit_years_names_the_rules_of_pandas_and_the_one_that_depends_on_the_year():
    words = " ".join(next(o.help for o in CsvReader.options if o.name == "two_digit_years").split())
    assert "split-at-69 (00 to 68 as 20xx and 69 to 99 as 19xx, as Python's strptime and pandas with a given format" \
           in words
    assert "closest-to-now (the year closest to the year of reading, as pandas reads them without a format" in words
    assert "the only value with which the same file can give other times when read in another year" in words


@pytest.mark.parametrize("rows, options", [
    ("2026-02-01 10:00\n2026-02-03 10:00", {"date_order": "DMY"}),
    ("2026-02-01 10:00\n13/02/2026 10:00", {}),
    ("01/02/26 10:00\n13/02/26 10:00", {}),
])
def test_dates_that_start_with_the_year_are_not_read_day_first(tmp_path, rows, options):
    path = tmp_path / "dates.csv"
    path.write_text("time,x\n" + "".join(f"{row},{n}\n" for n, row in enumerate(rows.split("\n"))),
                    encoding="utf-8")
    ds, _ = read(path, **options)
    assert str(ds["time"].values[0])[:10] == "2026-02-01"


@pytest.mark.parametrize("options", [{}, {"date_order": "DMY"}, {"date_order": "MDY"}], ids=["found", "DMY", "MDY"])
@pytest.mark.parametrize("first, second, year", [("75-02-01", "75-02-13", "2075"), ("75/02/01", "75/02/13", "2075"),
                                                 ("2026-02-01", "2026-02-13", "2026")])
def test_dates_that_start_with_the_year_are_read_year_month_day_in_every_date_order(tmp_path, first, second, year,
                                                                                    options):
    path = tmp_path / "dates.csv"
    path.write_text(f"time,x\n{first},1\n{second},2\n", encoding="utf-8")
    ds, _ = read(path, **options)
    assert [str(t)[:10] for t in ds["time"].values] == [f"{year}-02-01", f"{year}-02-13"]


@pytest.mark.parametrize("header, expected, zone, words", [
    ("time [UTC]", "2026-01-01T10:00", "UTC, as the column name states",
     "Times are in UTC, as the name of column 'time' states."),
    ("time [Europe/Berlin]", "2026-01-01T09:00", "UTC, converted from Europe/Berlin, as the column name states",
     "Times converted from Europe/Berlin to UTC, as the name of column 'time' states."),
    ("time [UTC+02:00]", "2026-01-01T08:00", "UTC, converted from UTC+02:00, as the column name states",
     "Times converted from UTC+02:00 to UTC"),
])
def test_a_zone_in_the_name_of_the_time_column_is_the_time_zone(tmp_path, header, expected, zone, words):
    import senselib
    import xarray as xr

    path = tmp_path / "zone.csv"
    path.write_text(f"{header},x\n2026-01-01T10:00,1\n2026-01-01T10:10,2\n", encoding="utf-8")
    ds, notes = read(path)
    assert str(ds["time"].values[0]).startswith(expected)
    assert ds["time"].attrs["time_zone"] == zone and "units" not in ds["time"].attrs
    assert note(notes, words)
    senselib.write(senselib.read(path), tmp_path / "zone.nc")
    with xr.open_dataset(tmp_path / "zone.nc") as written:
        assert str(written["time"].values[0]).startswith(expected)


def test_text_in_the_name_of_the_time_column_that_is_no_zone_is_left_out_with_a_note(tmp_path):
    path = tmp_path / "zone.csv"
    path.write_text("time [dd.mm.yyyy],x\n01.02.2026,1\n", encoding="utf-8")
    ds, notes = read(path)
    assert "units" not in ds["time"].attrs
    assert ds["time"].attrs["time_zone"] == "not stated in the file"
    assert note(notes, "Left out '[dd.mm.yyyy]' in the name of column 'time': it is not a time zone")


def test_the_timezone_option_takes_precedence_over_a_zone_in_the_header_with_a_warning(tmp_path):
    path = tmp_path / "zone.csv"
    path.write_text("time [UTC],x\n2026-01-01T10:00,1\n", encoding="utf-8")
    result = CsvReader().read(SourceRef(path), {"timezone": "Europe/Berlin"})
    assert str(result.dataset["time"].values[0]).startswith("2026-01-01T09:00")
    assert [d.message for d in result.diagnostics if d.level == "warning"] == [
        "--reader-arg timezone=Europe/Berlin is used, not the zone 'UTC' in the name of column 'time'."]


# --- record widths and exact numbers -----------------------------------------


@pytest.mark.parametrize("text, words", [
    ("temp [deg C],rain [mm]\n12,2,\n13,3,\n",
     "Line 2 of input.csv ends with a delimiter and so has 3 fields, but the header has 2. Its values cannot be "
     "matched to the columns. Give the header a name for each field, or remove the extra delimiters. If the "
     "comma is not the delimiter, set it with --reader-arg delimiter=X."),
    ("temp [deg C],rain [mm]\n12,2,9\n13,3,9\n", "Line 2 of input.csv has 3 fields, but the header has 2."),
    ("a,b\n1,2\n3,4,5\n", "Line 3 of input.csv has 3 fields"),
    ("a,b\n1,2\n\n3,4,\n", "Line 4 of input.csv ends with a delimiter"),
    ('a,b\n"x\ny",1\n3,4,5\n', "Line 4 of input.csv has 3 fields"),
    ("a;b\n1;2;\n3;4;\n", "Line 2 of input.csv ends with a delimiter and so has 3 fields, but the header has 2."),
])
def test_a_line_with_more_fields_than_the_header_stops_with_its_line_number(tmp_path, text, words):
    path = tmp_path / "input.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ReaderError) as raised:
        read(path)
    assert words in str(raised.value)


def test_a_given_delimiter_is_not_questioned_in_the_message(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("a;b\n1;2;\n", encoding="utf-8")
    with pytest.raises(ReaderError) as raised:
        read(path, delimiter=";")
    assert str(raised.value).endswith("remove the extra delimiters.")


@pytest.mark.parametrize("text, options, position, names", [
    ("a,b,\n1,2,\n3,4,\n", {}, 3, ["a", "b"]),
    ("a,b,\n1,2\n3,4\n", {}, 3, ["a", "b"]),
    ("a,,c\n1,,3\n", {}, 2, ["a", "c"]),
    ('a,"",c\n1, ,3\n', {}, 2, ["a", "c"]),
    ("a;b;\n1;2;\n", {}, 3, ["a", "b"]),
    pytest.param("a::b::\n1::2::\n", {"delimiter": "::"}, 3, ["a", "b"], id="two-character delimiter"),
])
def test_a_column_without_a_name_and_without_values_is_left_out_with_a_note(tmp_path, text, options, position, names):
    path = tmp_path / "unnamed.csv"
    path.write_text(text, encoding="utf-8")
    ds, notes = read(path, **options)
    assert list(ds.data_vars) == names
    assert f"Left out column {position}, which has no name in the header and only empty cells." in notes


@pytest.mark.parametrize("delimiter", ["||", "..", "::", "; "])
def test_a_delimiter_of_more_than_one_character_is_taken_as_written(tmp_path, recwarn, delimiter):
    path = tmp_path / "input.csv"
    path.write_text(f"a{delimiter}b\n1.5{delimiter}2\n3{delimiter}4\n", encoding="utf-8")
    ds, _ = read(path, delimiter=delimiter)
    assert list(ds.data_vars) == ["a", "b"]
    np.testing.assert_array_equal(ds["a"].values, [1.5, 3])
    np.testing.assert_array_equal(ds["b"].values, [2, 4])
    assert [str(w.message) for w in recwarn] == []


def test_a_delimiter_is_not_read_as_a_regular_expression(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("a   b\n1.5  2\n3 4\n", encoding="utf-8")
    with pytest.raises(OptionError) as raised:
        read(path, delimiter=r"\s+")
    assert str(raised.value) == ("The delimiter '\\s+' does not occur in the header line of input.csv. Delimiters "
                                 "are taken as written. For columns separated by spaces, set --reader-arg "
                                 "\"delimiter= \".")


@pytest.mark.parametrize("text", ["a   b\n1.5  2\n3 4\n", "  a   b\n  1.5  2\n  3 4\n"])
def test_a_space_as_delimiter_reads_runs_of_spaces(tmp_path, text):
    path = tmp_path / "input.csv"
    path.write_text(text, encoding="utf-8")
    ds, _ = read(path, delimiter=" ")
    assert list(ds.data_vars) == ["a", "b"]
    np.testing.assert_array_equal(ds["a"].values, [1.5, 3])
    np.testing.assert_array_equal(ds["b"].values, [2, 4])


def test_a_table_that_pandas_wrote_with_its_row_numbers_is_read_without_them(tmp_path):
    path = tmp_path / "table.csv"
    pd.DataFrame({"a": [1.5, 2.5, 3.5], "b": [3, 4, 5]}).to_csv(path)
    ds, notes = read(path)
    assert list(ds.data_vars) == ["a", "b"]
    np.testing.assert_array_equal(ds["a"].values, [1.5, 2.5, 3.5])
    assert ("Left out column 1, which has no name in the header and holds the row numbers 0, 1, 2 and so on, as "
            "pandas writes its index.") in notes


@pytest.mark.parametrize("text, names, time", [
    ('"","temp"\n"1",1.5\n"2",2.5\n"3",3.5\n', ["temp"], None),
    ('"","time","temp"\n"1","2026-01-01 10:00:00",1.5\n"2","2026-01-01 11:00:00",2.5\n"3","2026-01-01 12:00:00",3.5\n',
     ["temp"], ["2026-01-01T10:00:00", "2026-01-01T11:00:00", "2026-01-01T12:00:00"]),
], ids=["without a time column", "with a time column"])
def test_a_table_that_r_wrote_with_its_row_names_is_read_without_them(tmp_path, text, names, time):
    path = tmp_path / "table.csv"
    path.write_text(text, encoding="utf-8")
    ds, notes = read(path)
    assert list(ds.data_vars) == names
    np.testing.assert_array_equal(ds["temp"].values, [1.5, 2.5, 3.5])
    if time is None:
        assert list(ds.dims) == ["sample"]
    else:
        assert [str(t)[:19] for t in ds["time"].values] == time
    assert ("Left out column 1, which has no name in the header and holds the row numbers 1, 2, 3 and so on, as "
            "R's write.csv writes its row names.") in notes


@pytest.mark.parametrize("zone, expected", [("UTC", ["2026-01-01T10:00:00", "2026-01-01T11:00:00"]),
                                            ("Europe/Berlin", ["2026-01-01T09:00:00", "2026-01-01T10:00:00"])])
def test_a_table_that_pandas_wrote_with_times_as_its_index_gets_them_as_its_time(tmp_path, zone, expected):
    path = tmp_path / "table.csv"
    index = pd.date_range("2026-01-01 10:00", periods=2, freq="h", tz=zone)
    pd.DataFrame({"temp": [1.5, 2.5]}, index=index).to_csv(path)
    ds, notes = read(path)
    assert list(ds.data_vars) == ["temp"]
    assert [str(t)[:19] for t in ds["time"].values] == expected
    assert ds["time"].attrs["time_zone"] == "UTC, from the zone stated in the file"
    assert "Column 1 has no name in the header, so it is read as 'column_1'." in notes
    assert "Used column 'column_1' as time. To choose another: --reader-arg time_column=NAME" in notes
    assert "original_name" not in ds["time"].attrs
    assert "original_name" not in senselib.read(path)["time"].attrs


@pytest.mark.parametrize("text, names, name, values", [
    ("a,b,\n1,2,7\n3,4,\n", ["a", "b", "column_3"], "column_3", [7, np.nan]),
    (",a,b\n2,1,2\n3,3,4\n", ["column_1", "a", "b"], "column_1", [2, 3]),
    (",a\n0,1\n2,3\n", ["column_1", "a"], "column_1", [0, 2]),
    ("a,,c\n1,0,3\n2,1,4\n", ["a", "column_2", "c"], "column_2", [0, 1]),
    ("a,,c\n1,,3\n4,x,6\n", ["a", "column_2", "c"], "column_2", ["", "x"]),
    ("column_2,,c\n1,5,3\n", ["column_2", "column_2_2", "c"], "column_2_2", [5]),
    ("column_2 [m],,c\n1,5,3\n", ["column_2", "column_2_2", "c"], "column_2_2", [5]),
])
def test_a_column_without_a_name_but_with_values_gets_one(tmp_path, text, names, name, values):
    path = tmp_path / "unnamed.csv"
    path.write_text(text, encoding="utf-8")
    ds, notes = read(path)
    assert list(ds.data_vars) == names
    if isinstance(values[0], str):
        assert list(ds[name].values) == values
    else:
        np.testing.assert_array_equal(ds[name].values, values)
    position = text.split("\n")[0].split(",").index("") + 1
    assert f"Column {position} has no name in the header, so it is read as '{name}'." in notes


@pytest.mark.parametrize("end", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_quoted_delimiters_line_breaks_in_quotes_and_short_lines_keep_working(tmp_path, end):
    # newline="" writes the line ends as given, on every platform. A line break
    # inside quotes is kept as the file writes it.
    path = tmp_path / "input.csv"
    text = 'note,x,y\n"a,b",1,2\n"line one\nline two",3\n"c",5,6\n'
    path.write_text(text.replace("\n", end), encoding="utf-8", newline="")
    ds, _ = read(path)
    assert list(ds["note"].values) == ["a,b", f"line one{end}line two", "c"]
    np.testing.assert_array_equal(ds["x"].values, [1, 3, 5])
    np.testing.assert_array_equal(ds["y"].values, [2, np.nan, 6])


DIGITS = ["0.00000000000000004", "0.00000000000000005", "5e-324", "2.2250738585072014e-308", "0.1",
          "-0.30000000000000004", "123456789.123456789", "1.7976931348623157e308", "9007199254740991"]


@pytest.mark.parametrize("delimiter, decimal", [(",", "."), (";", ",")])
def test_numbers_keep_the_value_of_their_digits_exactly(tmp_path, delimiter, decimal):
    path = tmp_path / "input.csv"
    rows = "".join(f"{digits.replace('.', decimal)}{delimiter}{n}\n" for n, digits in enumerate(DIGITS))
    path.write_text(f"signal{delimiter}n\n{rows}", encoding="utf-8")
    ds, _ = read(path)
    assert ds["signal"].values.tolist() == [float(digits) for digits in DIGITS]


def test_whole_and_decimal_numbers_give_the_same_values(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("whole,decimal,gap\n273,273.0,1\n274,274.0,\n", encoding="utf-8")
    ds, _ = read(path)
    for name in ("whole", "decimal", "gap"):
        assert ds[name].dtype == np.float64, name
    np.testing.assert_array_equal(ds["whole"].values, ds["decimal"].values)


def test_whole_and_decimal_numbers_are_converted_alike(tmp_path):
    pytest.importorskip("pint")
    import senselib

    converted = []
    for rows in ("273\n274\n", "273.0\n274.0\n"):
        path = tmp_path / "kelvin.csv"
        path.write_text("temp [K]\n" + rows, encoding="utf-8")
        temperature = senselib.read(path, pipeline_profile="full")["temperature"]
        converted.append((temperature.attrs["units"], temperature.values))
    (whole_units, whole), (decimal_units, decimal) = converted
    assert whole_units == decimal_units == "degree_C"
    np.testing.assert_allclose(whole, [-0.15, 0.85])
    np.testing.assert_array_equal(whole, decimal)


# --- encodings and time zones ------------------------------------------------

ROWS = "Zeit;Temperatur [°C];Größe\n10.11.2026 10:00;4,5;1\n10.11.2026 10:10;4,7;2\n"


@pytest.mark.parametrize("encoding, bom, named", [
    ("utf-8", b"", "Read as UTF-8."),
    ("utf-8", b"\xef\xbb\xbf", "Read as UTF-8 with a byte-order mark."),
    ("cp1252", b"", "Read as Windows-1252."),
])
def test_encodings_are_read_and_named(tmp_path, encoding, bom, named):
    path = tmp_path / "station.csv"
    path.write_bytes(bom + ROWS.encode(encoding))
    ds, notes = read(path)
    assert list(ds.data_vars) == ["Temperatur", "Größe"]
    assert ds["Temperatur"].attrs["units"] == "°C"
    assert note(notes, named)


def test_no_time_zone_is_noted_and_recorded(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("time,x\n2026-11-10 10:00,1\n", encoding="utf-8")
    ds, notes = read(path)
    assert ds["time"].attrs["time_zone"] == "not stated in the file"
    assert note(notes, "The file states no time zone")
    assert str(ds["time"].values[0]).startswith("2026-11-10T10:00")


def test_timezone_option_converts_to_utc(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("time,x\n2026-11-10 10:00,1\n2026-07-01 10:00,2\n", encoding="utf-8")
    ds, notes = read(path, timezone="Europe/Berlin")
    assert str(ds["time"].values[0]).startswith("2026-11-10T09:00")
    assert str(ds["time"].values[1]).startswith("2026-07-01T08:00")
    assert ds["time"].attrs["time_zone"] == "UTC, converted from Europe/Berlin"
    assert note(notes, "Times converted from Europe/Berlin to UTC")


def test_zone_stated_in_the_file_is_used(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("time,x\n2026-11-10T10:00+01:00,1\n", encoding="utf-8")
    ds, notes = read(path)
    assert str(ds["time"].values[0]).startswith("2026-11-10T09:00")
    assert ds["time"].attrs["time_zone"] == "UTC, from the zone stated in the file"
    assert not note(notes, "The file states no time zone")


def test_a_timezone_given_for_times_that_state_their_zone_is_ignored_with_a_warning(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("time,x\n2026-11-10T10:00+01:00,1\n", encoding="utf-8")
    result = CsvReader().read(SourceRef(path), {"timezone": "America/New_York"})
    assert str(result.dataset["time"].values[0]).startswith("2026-11-10T09:00")
    assert result.dataset["time"].attrs["time_zone"] == "UTC, from the zone stated in the file"
    warnings = [d.message for d in result.diagnostics if d.level == "warning"]
    assert warnings == ["Column 'time' states the zone of each time, so --reader-arg timezone=America/New_York was "
                        "ignored: the times are converted to UTC from the zones in the file. Leave the option out "
                        "for such files."]
    without = CsvReader().read(SourceRef(path), {})
    assert not [d for d in without.diagnostics if d.level == "warning"]


def test_unknown_time_zone(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("time,x\n2026-11-10 10:00,1\n", encoding="utf-8")
    with pytest.raises(OptionError, match="Unknown time zone 'Mars/Base'"):
        read(path, timezone="Mars/Base")
