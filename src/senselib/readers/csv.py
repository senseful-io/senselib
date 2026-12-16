# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in ``csv`` reader: tables of values, with no options needed.

It finds the encoding, the delimiter, the decimal mark and a time column by
itself, and says what it used, so each can be set when it guessed wrong. A
given delimiter is taken as written, also when it has more than one character,
and must occur in the header line. A column whose numbers use the other decimal
mark stops the reading rather than being misread; thousands separators are
removed only when ``thousands=`` names one. A line with more fields than the
header stops the reading with its line number, since its values cannot be
matched to the columns; a shorter line leaves the missing cells empty. A column
without a name in the header is left out, with a note, when its cells are all
empty, or when it is the first column and holds the row numbers 0, 1, 2 and so
on that pandas writes as its index, or 1, 2, 3 and so on that R's write.csv
writes as row names; any other gets the name column_N, N being its field
number, with a note. Numbers are read as 64-bit floating point, each converted
from its digits as Python's ``float()`` does, and a warning says when a whole
number is too large to keep exactly. Empty cells and the words in ``MISSING``
(in any case) are missing values in a column of numbers.
A file without a time column, or read with ``time_column=none``, has its rows
numbered. A column of dates and a column of times of day, in either order, are
combined into one time, with a note. Times of day without a date stop the
reading, since the date is never taken from the day of reading, and so do dates
without a year. Dates such as 01/02/2026 are read in one order for the whole
column: found from the dates, or set with ``date_order=``. Dates that start
with the year, such as 2026-02-01 or 75-02-01, are read year, month, day.
Two-digit years are read as 20xx, with a note; ``two_digit_years=`` chooses
another rule, and only ``closest-to-now`` makes the year depend on the year of
reading. Times that state their zone are converted to UTC; times without one
are read as given and marked so, and ``timezone=`` converts them to UTC. A zone
in the name of the time column, as in ``time [UTC]``, is the zone of its times
and not a unit. Columns keep the names they have in the file; a header such as
``temp [deg C]`` gives the name ``temp`` with the units ``deg C``.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from pathlib import Path
from typing import Any, Mapping

from ..contracts import Diagnostic, OptionSpec, ReadResult, Reader, SourceRef
from ..errors import OptionError, ReaderError

ENCODINGS = (("utf-8-sig", "UTF-8"), ("cp1252", "Windows-1252"))
DELIMITERS = ",;\t|"
DELIMITER_NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "vertical bar"}
MARK_NAMES = {".": "point", ",": "comma"}
MISSING = ("nan", "na", "n/a", "#n/a", "null", "none")
TIME_NAMES = ("time", "datetime", "date_time", "timestamp", "date time", "date", "datum", "zeit", "uhrzeit")
UNITS_IN_HEADER = re.compile(r"^\s*(?P<name>.*?)\s*[\[(]\s*(?P<units>[^\])]*?)\s*[\])]\s*$")
DAY_FIRST = re.compile(r"^\s*\d{1,2}\.\d{1,2}\.\d{2,4}")
# A time of day alone, as in 11:15, 11:15:12.5, 11:15 PM or 11:15:12Z.
CLOCK = r"\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:\s*[ap]\.?m\.?)?(?:\s*(?:z|utc|gmt|[+-]\d{2}(?::?\d{2})?))?"
# pandas completes a value that starts with a time of day with the date of the day it runs.
STARTS_WITH_CLOCK = r"^\d{1,2}:\d{2}"
# A date written with numbers, day and month in either order: 01/02/2026, 1.2.26, 01-02-2026,
# at the start of a value or after a time of day. A number above 31 is neither, so 75-02-01 is
# not one: it starts with its year.
NUMERIC_DATE = r"(?<![\d./:-])(([012]?\d|3[01])([./-])([012]?\d|3[01])\3(?:\d{4}|\d{2}))(?!\d)"
# A date that starts with its year: four digits, as in 2026-02-01, or a number above 31, as in 75-02-01.
# Read year, month, day, whatever the date order.
YEAR_FIRST = r"\s*(?:\d{4}|3[2-9]|[4-9]\d)[-/.]\d{1,2}[-/.]\d{1,2}(?!\d)"
# A numeric date whose year has two digits, as 01/02/75; groups: day and month, separator, year.
SHORT_YEAR = r"(?<![\d./:-])((?:[012]?\d|3[01])([./-])(?:[012]?\d|3[01])\2)(\d{2})(?![\d./-])"
# Day and month without a year: 01/02, 01-02 or 01.02., alone or next to a time of day.
YEARLESS_DATE = r"(?<![\d./:-])\d{1,2}(?:[/-]\d{1,2}|\.\d{1,2}\.)(?![\d./-])"
DATE_ORDERS = {"DMY": "day first", "MDY": "month first"}
ZONE_OFFSET = re.compile(r"(?:UTC|GMT)?\s*([+-])(\d{1,2})(?::?(\d{2}))?", re.IGNORECASE)
ZONE_STATED = re.compile(r"\d:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s*(?:Z|UTC|GMT|[+-]\d{2}(?::?\d{2})?)$", re.IGNORECASE)
PLAIN_NUMBER = r"[-+]?\d+(?:[.,]\d+)?"
SAMPLE_LINES = 50


class CsvReader(Reader):
    """Comma-, semicolon-, tab- or bar-separated text, also gzip-compressed."""

    key = "csv"
    name = "CSV table"
    extensions = (".csv", ".csv.gz", ".tsv")
    options = (
        OptionSpec("delimiter", str, "Column separator, for example ';', taken as written; ' ' reads columns "
                                     "separated by one or more spaces. Found by itself when not given."),
        OptionSpec("decimal", str, "Decimal mark, '.' or ','. Found by itself when not given."),
        OptionSpec("thousands", str, "Thousands separator, for example '.' in 1.234,5. "
                                     "None when not given."),
        OptionSpec("encoding", str, "Text encoding, for example 'utf-8' or 'cp1252'. Found by itself when not given."),
        OptionSpec("time_column", str, "The column that holds the time, or 'none' to number the rows instead. "
                                       "Found by itself when not given."),
        OptionSpec("timezone", str, "Time zone of times that state none, for example 'Europe/Berlin'; "
                                    "they are converted to UTC."),
        OptionSpec("date_order", str, "Order of day and month in dates such as 01/02/2026: DMY (day first) or "
                                      "MDY (month first). Found from the dates when not given. Dates that "
                                      "start with the year, such as 2026-02-01, are read year, month, day."),
        OptionSpec("two_digit_years", str, "How years written with two digits, as 75 in 01/02/75, are read: "
                                           "2000s (as 20xx, when not given), 1900s (as 19xx), split-at-69 (00 to "
                                           "68 as 20xx and 69 to 99 as 19xx, as Python's strptime and pandas with "
                                           "a given format read them) or closest-to-now (the year closest to the "
                                           "year of reading, as pandas reads them without a format; the only "
                                           "value with which the same file can give other times when read in "
                                           "another year)."),
    )

    def read(self, source: SourceRef, options: Mapping[str, Any] | None = None) -> ReadResult:
        import pandas as pd
        import xarray as xr

        options = self.check_options(options)
        path = Path(source.path)
        notes: list[str] = []
        warnings: list[str] = []

        raw = _read_bytes(path)
        text, encoding_note = _decode(raw, options.get("encoding"))
        notes.append(encoding_note)
        lines = text.splitlines()
        if not any(line.strip() for line in lines):
            raise ReaderError(f"{path.name} is empty. Check that it is the right file.")

        delimiter = options.get("delimiter") or _find_delimiter(lines[:SAMPLE_LINES])
        if options.get("delimiter"):
            _check_delimiter(lines, delimiter, path.name)
        else:
            notes.append(f"Columns are separated by {DELIMITER_NAMES.get(delimiter, repr(delimiter))}. "
                         "To choose another: --reader-arg delimiter=X")
        decimal_given = bool(options.get("decimal"))
        decimal = options.get("decimal") or _find_decimal(lines[:SAMPLE_LINES], delimiter)
        thousands = options.get("thousands") or None
        _check_marks(decimal, thousands)
        if not decimal_given and decimal == ",":
            notes.append("Numbers use a decimal comma. To choose a point: --reader-arg decimal=.")

        header = _check_widths(text, delimiter, path.name, bool(options.get("delimiter")))
        try:
            # index_col=False: a line with more fields than the header never turns the first column into an index.
            # pandas takes a delimiter of more than one character as a regular expression, which its Python engine
            # reads; escaped, the delimiter is taken as written. The engine is asked for by name, so that pandas
            # does not warn that it switches to it.
            long = len(delimiter) > 1
            table = pd.read_csv(io.StringIO(text), sep=re.escape(delimiter) if long else delimiter, decimal=decimal,
                                dtype=str, keep_default_na=False, skipinitialspace=True, index_col=False,
                                engine="python" if long else "c")
        except Exception as exc:
            raise ReaderError(f"{path.name} could not be read as a table: {exc}. "
                              "Set the delimiter with --reader-arg delimiter=X.") from exc
        if table.empty:
            raise ReaderError(f"{path.name} has column names but no rows of values. "
                              "Check that it is the right file and that it was written completely.")
        table, named_here = _without_unnamed_columns(table, header, notes)

        names, units = _split_headers(table.columns)
        table.columns = names
        order = _date_order_option(options.get("date_order"))
        years = _year_rule(options.get("two_digit_years"))
        time_name = options.get("time_column")
        rows_asked = time_name is not None and time_name.strip().lower() == "none"
        sources: list[str] = []
        if rows_asked:
            time_name = None
        elif time_name is not None and time_name not in table.columns:
            raise OptionError(f"There is no column '{time_name}' in {path.name}. "
                              f"Its columns are: {', '.join(table.columns)}. To number the rows instead: "
                              "--reader-arg time_column=none")
        elif time_name is not None:
            sources = _with_dates(table, time_name)
        else:
            sources = _find_time_columns(table)
        time_name = sources[0] if len(sources) == 1 else None
        if sources and "time" in table.columns and "time" not in sources:
            raise ReaderError(f"{path.name} has a column 'time' besides the time column '{sources[0]}'. Only one "
                              "of them can become the time. Choose it with --reader-arg time_column=NAME, or "
                              "number the rows with --reader-arg time_column=none.")
        row = _row_name(table.columns)
        missing_in: dict[str, set[str]] = {}

        data_vars: dict[str, Any] = {}
        for column in table.columns:
            if column in sources:
                continue
            values, marks = _to_numbers(table[column], decimal, thousands)
            if marks:
                message = _marks_message(column, path.name, marks, decimal, decimal_given)
                if marks[0] != decimal and not decimal_given:
                    raise ReaderError(message)
                notes.append(message)
            inexact = _first_inexact(table[column], values, thousands)
            if inexact:
                warnings.append(f"Column '{column}' holds whole numbers too large to keep exactly: {inexact[0]} "
                                f"is read as {inexact[1]}. Numbers are read as 64-bit floating point, which holds "
                                f"whole numbers exactly only up to 2^53 = {2**53}.")
            if values.dtype.kind == "f":
                for word in sorted(set(table[column].str.strip()[_missing_words(table[column])])):
                    missing_in.setdefault(word, set()).add(column)
            data_vars[column] = ("time" if sources else row, values)

        coords: dict[str, Any] = {}
        time_attrs: dict[str, str] = {}
        if sources:
            where = f"column '{time_name}'" if time_name else f"columns '{sources[0]}' and '{sources[1]}'"
            if time_name:
                time_values = table[time_name]
                notes.append(f"Used column '{time_name}' as time. To choose another: --reader-arg time_column=NAME")
            else:
                time_values = _combined(table, sources, path.name)
                notes.append(f"Combined the dates in column '{sources[0]}' and the times of day in column "
                             f"'{sources[1]}' into one time. To number the rows instead: "
                             "--reader-arg time_column=none")
            header_zone = _header_zone(sources, units, notes)
            day_first = _day_first(time_values, order, where, path.name, notes)
            time_values = _four_digit_years(time_values, years, options.get("two_digit_years") is not None,
                                            day_first, where, notes)
            times, zone_messages, time_attrs = _parse_times(time_values, options.get("timezone"), header_zone,
                                                            path.name, where, day_first)
            coords["time"] = times
            # A name the reader gave a column without one is not an original name; the note names it.
            from_file = not named_here.intersection(sources)
            if from_file and time_name and time_name != "time":
                time_attrs["original_name"] = time_name
            elif from_file and not time_name:
                time_attrs["original_name"] = f"{sources[0]} + {sources[1]}"
            for level, text in zone_messages:
                (warnings if level == "warning" else notes).append(text)
        else:
            coords[row] = range(len(table))
            along = "" if row == "sample" else f" along '{row}', since a column is called 'sample'"
            if not rows_asked:
                notes.append(f"Found no time column, so the rows are numbered{along}. "
                             "To choose one: --reader-arg time_column=NAME")
            elif along:
                notes.append(f"The rows are numbered{along}.")
        for word, columns in missing_in.items():
            notes.append(f"Read '{word}' as a missing value in {_columns(columns)}.")

        dataset = xr.Dataset(data_vars, coords=coords)
        for column, unit in units.items():
            if column in dataset and unit:
                dataset[column].attrs["units"] = unit
        if sources:
            dataset["time"].attrs.update(time_attrs)
        diagnostics = [Diagnostic("info", n, subject="reader:csv") for n in notes]
        diagnostics += [Diagnostic("warning", w, subject="reader:csv") for w in warnings]
        return ReadResult(dataset=dataset, diagnostics=diagnostics)


def _read_bytes(path: Path) -> bytes:
    try:
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                return handle.read()
        return path.read_bytes()
    except OSError as exc:
        raise ReaderError(f"{path} could not be opened: {exc.strerror or exc}.") from exc


def _decode(raw: bytes, encoding: str | None) -> tuple[str, str]:
    if encoding:
        try:
            return raw.decode(encoding), f"Read as {encoding}."
        except (UnicodeDecodeError, LookupError) as exc:
            raise OptionError(f"The file cannot be read as {encoding}: {exc}. "
                              "Leave the encoding out to let it be found.") from exc
    for codec, label in ENCODINGS:
        try:
            text = raw.decode(codec)
        except UnicodeDecodeError:
            continue
        if codec == "utf-8-sig" and raw.startswith(b"\xef\xbb\xbf"):
            label = "UTF-8 with a byte-order mark"
        return text, f"Read as {label}. To choose another encoding: --reader-arg encoding=NAME"
    raise ReaderError("The file is neither UTF-8 nor Windows-1252 text. Set --reader-arg encoding=NAME.")


def _find_delimiter(lines: list[str]) -> str:
    sample = "\n".join(line for line in lines if line.strip())
    try:
        return csv.Sniffer().sniff(sample, delimiters=DELIMITERS).delimiter
    except csv.Error:
        counts = {d: sum(line.count(d) for line in lines) for d in DELIMITERS}
        best = max(counts, key=counts.get)
        return best if counts[best] else ","


def _check_delimiter(lines: list[str], delimiter: str, file_name: str) -> None:
    """Stop when a given delimiter does not occur in the header line, the first line that is not blank."""
    if delimiter not in next(line for line in lines if line.strip()):
        name = DELIMITER_NAMES.get(delimiter, f"'{delimiter}'")
        raise OptionError(f"The delimiter {name} does not occur in the header line of {file_name}. Delimiters are "
                          "taken as written. For columns separated by spaces, set --reader-arg \"delimiter= \".")


def _check_widths(text: str, delimiter: str, file_name: str, delimiter_given: bool) -> list[str] | None:
    """Stop at the first line with more fields than the header, before pandas reads the table.

    The fields are split as pandas splits them: at the delimiter, outside
    double quotes, with spaces after a delimiter skipped. A quoted field may
    hold the delimiter and line breaks; the line number is that of the
    line where the record starts. Lines with fewer fields are left to pandas,
    which leaves their missing cells empty. Returns the fields of the header,
    or None when they cannot be split here.
    """
    if len(delimiter) != 1:
        return None
    records = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True)
    header = None
    width = None
    end = 0
    try:
        for record in records:
            start, end = end + 1, records.line_num
            if not record:
                continue
            if width is None:
                header, width = record, len(record)
            elif len(record) > width:
                trailing = all(not field.strip() for field in record[width:])
                what = "ends with a delimiter and so has" if trailing else "has"
                hint = "" if delimiter_given else (
                    f" If the {DELIMITER_NAMES.get(delimiter, repr(delimiter))} is not the delimiter, "
                    "set it with --reader-arg delimiter=X.")
                raise ReaderError(f"Line {start} of {file_name} {what} {len(record)} fields, but the header has "
                                  f"{width}. Its values cannot be matched to the columns. Give the header a name "
                                  f"for each field, or remove the extra delimiters.{hint}")
    except csv.Error:
        return None  # what Python's csv module cannot split, pandas reports when it reads the table
    return header


def _without_unnamed_columns(table, header: list[str] | None, notes: list[str]) -> tuple[Any, set[str]]:
    """The table with a name for each column that has none in the header, each with a note.

    pandas names such a column itself, as 'Unnamed: 2'. A column with only
    empty cells is left out, and so is a first column that holds the row
    numbers 0, 1, 2 and so on, as pandas writes its index by default, or 1, 2,
    3 and so on, as R's write.csv writes its row names. Any other gets the
    name column_N, N being its field number, or column_N_2 and so on when a
    column has that name, and is read like the others. Without the fields of
    the header, the names pandas makes up tell which columns have none.
    Returns the table and the names given here.
    """
    if header is not None and len(header) == len(table.columns):
        unnamed = [n for n, field in enumerate(header) if not field.strip()]
    else:
        unnamed = [n for n, column in enumerate(table.columns) if re.fullmatch(r"Unnamed: \d+", str(column))]
    if not unnamed:
        return table, set()
    names = [str(column) for column in table.columns]
    taken = {name.strip() for name in names} | set(_split_headers(names)[0])
    left_out = []
    for n in unnamed:
        cells = table.iloc[:, n].fillna("").str.strip()
        if (cells == "").all():
            notes.append(f"Left out column {n + 1}, which has no name in the header and only empty cells.")
            left_out.append(n)
        elif n == 0 and cells.tolist() == [str(row) for row in range(len(cells))]:
            notes.append("Left out column 1, which has no name in the header and holds the row numbers 0, 1, 2 "
                         "and so on, as pandas writes its index.")
            left_out.append(n)
        elif n == 0 and cells.tolist() == [str(row + 1) for row in range(len(cells))]:
            notes.append("Left out column 1, which has no name in the header and holds the row numbers 1, 2, 3 "
                         "and so on, as R's write.csv writes its row names.")
            left_out.append(n)
        else:
            name, count = f"column_{n + 1}", 1
            while name in taken:
                count += 1
                name = f"column_{n + 1}_{count}"
            taken.add(name)
            names[n] = name
            notes.append(f"Column {n + 1} has no name in the header, so it is read as '{name}'.")
    table = table.set_axis(names, axis=1)
    named_here = {names[n] for n in unnamed if n not in left_out}
    return table.iloc[:, [n for n in range(len(names)) if n not in left_out]], named_here


def _check_marks(decimal: str, thousands: str | None) -> None:
    if decimal not in MARK_NAMES:
        raise OptionError(f"The decimal mark must be '.' or ',', not '{decimal}'.")
    if thousands is not None and (len(thousands) != 1 or thousands.isdigit() or thousands == decimal):
        raise OptionError(f"The thousands separator must be one character other than a digit and the decimal "
                          f"mark '{decimal}', for example --reader-arg thousands=. with --reader-arg decimal=,")


def _find_decimal(lines: list[str], delimiter: str) -> str:
    if delimiter == ",":
        return "."
    comma = point = 0
    for line in lines[1:]:
        for field in line.split(delimiter):
            field = field.strip()
            if re.fullmatch(r"[-+]?\d+,\d+", field):
                comma += 1
            elif re.fullmatch(r"[-+]?\d+\.\d+", field):
                point += 1
    return "," if comma > point else "."


def _split_headers(columns) -> tuple[list[str], dict[str, str]]:
    names: list[str] = []
    units: dict[str, str] = {}
    for column in columns:
        text = str(column).strip()
        match = UNITS_IN_HEADER.match(text)
        name = match.group("name") if match and match.group("name") else text
        if name in names:
            name = text
        names.append(name)
        if match and match.group("name"):
            units[name] = match.group("units")
    return names, units


def _find_time_columns(table) -> list[str]:
    """The column that holds the time, or a column of dates and one of times of day; empty when there is none.

    A column is found by its name first, the first whose name is in
    ``TIME_NAMES``, else by its values among the first three columns. A
    column of times of day alone is not found by its values.
    """
    import pandas as pd

    named = [column for column in table.columns if column.strip().lower() in TIME_NAMES]
    if named:
        first = named[0]
        if _dates_only(table[first]):
            clock = next((column for column in named[1:] if _clock_only(table[column])), None)
            return [first, clock] if clock else [first]
        return _with_dates(table, first)
    for column in table.columns[:3]:
        values = table[column].head(20)
        if values.empty or values.str.fullmatch(r"\s*[-+]?\d+([.,]\d+)?\s*").all() or _clock_only(values):
            continue
        parsed = pd.to_datetime(values, errors="coerce", dayfirst=bool(DAY_FIRST.match(values.iloc[0])),
                                format="mixed", utc=bool(values.str.contains(ZONE_STATED).any()))
        if parsed.notna().mean() >= 0.8:
            return [column]
    return []


def _with_dates(table, column: str) -> list[str]:
    """``column``, after a column of dates whose name is in ``TIME_NAMES`` when ``column`` holds times of day only."""
    if not _clock_only(table[column]):
        return [column]
    dates = next((other for other in table.columns if other != column and other.strip().lower() in TIME_NAMES
                  and _dates_only(table[other])), None)
    return [dates, column] if dates else [column]


def _present(column):
    """The values that are there: stripped, without empty cells and the words in ``MISSING``."""
    values = column.str.strip()
    return values[(values != "") & ~_missing_words(values)]


def _clock_only(column) -> bool:
    """Whether every value there is a time of day without a date, such as 11:15:12."""
    values = _present(column)
    return not values.empty and bool(values.str.fullmatch(CLOCK, flags=re.IGNORECASE).all())


def _dates_only(column) -> bool:
    """Whether the values there hold no time of day: dates, if they are times at all."""
    values = _present(column)
    return not values.empty and not bool(values.str.contains(r"\d:\d{2}").any())


def _combined(table, sources: list[str], file_name: str):
    """The dates and the times of day of each row as one text, such as '2010-02-01 11:15:12'."""
    dates, clock = sources
    day, hour = table[dates].str.strip(), table[clock].str.strip()
    has_day = ((day != "") & ~_missing_words(day)).to_numpy()
    has_hour = ((hour != "") & ~_missing_words(hour)).to_numpy()
    odd = has_day != has_hour
    if odd.any():
        index = int(odd.argmax())
        given, empty = (dates, clock) if has_day[index] else (clock, dates)
        raise ReaderError(f"In {file_name}, row {index + 1} below the header has a value in column '{given}' but "
                          f"none in column '{empty}', so its time is incomplete. Fill in both, or leave both "
                          "empty.")
    return (day + " " + hour).where(has_day, "")


def _date_order_option(value: str | None) -> str | None:
    """``date_order=`` as DMY or MDY, or None when it is not given."""
    if value is None:
        return None
    order = value.strip().upper()
    if order not in DATE_ORDERS:
        raise OptionError(f"date_order must be DMY (day first) or MDY (month first), not '{value}'.")
    return order


def _year_rule(value: str | None):
    """``two_digit_years=`` as its value, the year it reads for a two-digit year, and the words for the note."""
    name = "2000s" if value is None else value.strip().lower()
    if name == "2000s":
        return name, lambda short: 2000 + short, "as 20xx"
    if name == "1900s":
        return name, lambda short: 1900 + short, "as 19xx"
    if name == "split-at-69":
        return (name, lambda short: 2000 + short if short < 69 else 1900 + short,
                "with 00 to 68 as 20xx and 69 to 99 as 19xx")
    if name == "closest-to-now":
        import time

        now = time.localtime().tm_year
        return name, lambda short: _closest(short, now), f"as the year closest to the year of reading, {now}"
    raise OptionError(f"two_digit_years must be 2000s, 1900s, split-at-69 or closest-to-now, not '{value}'.")


def _closest(short: int, now: int) -> int:
    """The year ending in ``short`` closest to ``now``, as dateutil finds it: in 2026, 75 is 2075 and 76 is 1976."""
    year = now // 100 * 100 + short
    if year >= now + 50:
        return year - 100
    if year < now - 50:
        return year + 100
    return year


def _four_digit_years(values, rule, given: bool, day_first: bool, where: str, notes: list[str]):
    """``values`` with each two-digit year read by ``rule``, from ``_year_rule``.

    pandas leaves such years to its parsers, which do not agree: dateutil
    puts them within 50 years of the year of reading, Python's strptime
    splits them at 69. In numeric dates such as 01/02/75 the year is written
    out with four digits; other values whose year has two digits, such as
    1-Feb-75, are read here by dateutil with the rule in place of its own,
    and handed on in ISO form.
    """
    name, year_of, how = rule
    text = values.fillna("").str.strip()
    written = text.str.replace(SHORT_YEAR, lambda found: f"{found.group(1)}{year_of(int(found.group(3)))}",
                               regex=True)
    numeric = written.ne(text)
    examples = [(value, int(re.search(SHORT_YEAR, value).group(3))) for value in text[numeric].iloc[:1]]
    others = _short_years_read_by_dateutil(written[~numeric], year_of, day_first)
    examples += [(value, short) for value, (_, short) in list(others.items())[:1]]
    if not examples:
        return values
    written = written.map(lambda value: others[value][0] if value in others else value)
    value, short = examples[0]
    note = f"Read the two-digit years in {where} {how}, such as {short:02d} in {value} as {year_of(short)}."
    if name == "closest-to-now":
        note += " Read in another year, the same file can give other times."
    if not given:
        note += " Set another rule with --reader-arg two_digit_years=1900s, split-at-69 or closest-to-now."
    notes.append(note)
    return values.where(written.eq(text), written)


def _short_years_read_by_dateutil(text, year_of, day_first: bool) -> dict[str, tuple[str, int]]:
    """For each value whose year has two digits, its time in ISO form with the year ``year_of`` gives, and the year.

    Values with a four-digit number, apart from fractions of a second, are
    not looked at. Values that start with the year, such as 75-02-01, are
    read year, month, day, whatever ``day_first`` says.
    """
    from datetime import datetime

    from dateutil import parser

    class OwnRule(parser.parserinfo):
        short: int | None = None

        def convertyear(self, year, century_specified=False):
            year = int(year)
            if year < 100 and not century_specified:
                self.short = year
                return year_of(year)
            return year

    without_fractions = text.str.replace(r"(:\d{2})[.,]\d+", r"\1", regex=True)
    candidates = (text != "") & text.str.contains(r"\d") & ~without_fractions.str.contains(r"\d{4}")
    found: dict[str, tuple[str, int]] = {}
    for value in text[candidates].unique():
        info = OwnRule()
        try:
            moment = parser.parser(info).parse(value, dayfirst=day_first and not re.match(YEAR_FIRST, value),
                                               default=datetime(1, 1, 1))
        except (ValueError, OverflowError):
            continue
        if info.short is not None:
            found[value] = (moment.isoformat(), info.short)
    return found


def _day_first(values, order: str | None, where: str, file_name: str, notes: list[str]) -> bool:
    """Whether dates such as 01/02/2026 are read day first, decided for the whole column.

    A day or month above 12 decides; ``order`` decides when given and is
    checked against the dates. When no date decides, dates with points are
    read day first, as they are written in the countries that use them, and
    other dates stop the reading with the option that sets the order.
    """
    parts = values.str.strip().str.extract(NUMERIC_DATE)
    found = parts[0].notna().to_numpy()
    if not found.any():
        return order == "DMY"
    dates = parts[0][found]
    first, second = parts[1][found].astype(int), parts[3][found].astype(int)
    day, month = (first > 12).to_numpy(), (second > 12).to_numpy()
    if day.any() and month.any():
        raise ReaderError(f"The dates in {where} of {file_name} mix two orders: {dates[day].iloc[0]} can only be "
                          f"read day first, and {dates[month].iloc[0]} only month first. Correct the dates in "
                          "the file.")
    if order is not None:
        wrong = month if order == "DMY" else day
        if wrong.any():
            raise ReaderError(f"{dates[wrong].iloc[0]} in {where} of {file_name} cannot be read "
                              f"{DATE_ORDERS[order]}, as --reader-arg date_order={order} asks. Leave the option "
                              "out to have the order found from the dates.")
        return order == "DMY"
    points = bool((parts[2][found] == ".").all())
    if day.any():
        if not points:
            notes.append(f"Read the dates in {where} day first, since {dates[day].iloc[0]} cannot be read "
                         "month first.")
        return True
    if month.any():
        notes.append(f"Read the dates in {where} month first, since {dates[month].iloc[0]} cannot be read "
                     "day first.")
        return False
    if points:
        return True
    raise ReaderError(f"The dates in {where} of {file_name}, such as {dates.iloc[0]}, can be read day first or "
                      "month first, and none of them decides. Set the order with --reader-arg date_order=DMY "
                      "(day first) or --reader-arg date_order=MDY (month first).")


def _header_zone(sources: list[str], units: dict[str, str], notes: list[str]):
    """The time zone that the names of the time columns give, as in 'time [UTC]', with its text and column, or None.

    The text in brackets of a time column never becomes its units: times get
    their units when they are written. Text that is no time zone is noted
    and left out.
    """
    zone = None
    for column in sources:
        text = units.pop(column, None)
        if not text:
            continue
        found = _zone(text)
        if found is None:
            notes.append(f"Left out '[{text}]' in the name of column '{column}': it is not a time zone, and times "
                         "get their units when they are written. To set the time zone: "
                         "--reader-arg timezone=Europe/Berlin")
        elif zone is None:
            zone = (found, text, column)
    return zone


def _zone(text: str):
    """The time zone a text names, as pandas takes it: 'UTC', a fixed offset such as UTC+01:00, or a name such as
    'Europe/Berlin'; None for anything else."""
    import zoneinfo
    from datetime import timedelta, timezone

    word = text.strip()
    if word.upper() in ("UTC", "GMT", "UT", "Z"):
        return "UTC"
    offset = ZONE_OFFSET.fullmatch(word)
    if offset:
        sign, hours, minutes = offset.groups()
        delta = timedelta(hours=int(hours), minutes=int(minutes or 0))
        return timezone(-delta if sign == "-" else delta) if delta <= timedelta(hours=14) else None
    try:
        zoneinfo.ZoneInfo(word)
    except (ValueError, KeyError, OSError):
        return None
    return word


def _with_two_defaults(value: str, day_first: bool):
    """``value`` read twice, each time with another date for the parts it leaves out; None if unreadable."""
    from datetime import datetime

    from dateutil import parser

    try:
        return (parser.parse(value, dayfirst=day_first, default=datetime(2001, 2, 3)),
                parser.parse(value, dayfirst=day_first, default=datetime(2004, 5, 6)))
    except (ValueError, OverflowError):
        return None


def _today_needed(value: str, day_first: bool) -> bool:
    """Whether reading ``value`` takes the date, or part of it, from the day of reading."""
    both = _with_two_defaults(value, day_first)
    return both is not None and both[0].date() != both[1].date()


def _year_missing(value: str, day_first: bool) -> bool:
    """Whether ``value`` is a date without a year."""
    both = _with_two_defaults(value, day_first)
    return both is not None and both[0].year != both[1].year


def _refuse_dates_without_a_year(example: str, where: str, file_name: str) -> None:
    """Stop the reading: pandas gives a date without a year the year 1, or cannot read it."""
    raise ReaderError(f"The dates in {where} of {file_name}, such as {example}, have no year, and SenseLib does "
                      "not add one. Write the dates with their year, or number the rows with "
                      "--reader-arg time_column=none.")


def _to_numbers(column, decimal: str, thousands: str | None):
    """The column as numbers, or as text when not every value is one.

    For text, also returns the marks ``(decimal, thousands)`` with which every
    value would be a number, if there are such: a sign that the file mixes
    decimal marks, or groups thousands.
    """
    text = column.str.strip()
    usable = ~_missing_words(text) & (text != "")
    numbers = _numbers(text, decimal, thousands)
    if usable.any() and numbers[usable].notna().all():
        return numbers.to_numpy(dtype=float), None
    other = "," if decimal == "." else "."
    candidates = [(other, None)] if thousands else [(other, None), (decimal, other), (other, decimal)]
    for marks in candidates:
        either = numbers.notna() | _numbers(text, *marks).notna()
        if usable.any() and either[usable].all():
            return column.to_numpy(dtype=str), marks
    return column.to_numpy(dtype=str), None


def _missing_words(column):
    """Where a cell holds one of the words for a missing value."""
    return column.str.strip().str.lower().isin(MISSING)


def _columns(columns: set[str]) -> str:
    names = ", ".join(f"'{c}'" for c in sorted(columns))
    return f"column {names}" if len(columns) == 1 else f"columns {names}"


def _row_name(columns) -> str:
    """The name for numbered rows: 'sample', unless a column has it."""
    for name in ("sample", "row"):
        if name not in columns:
            return name
    number = 2
    while f"sample_{number}" in columns:
        number += 1
    return f"sample_{number}"


def _first_inexact(column, values, thousands: str | None) -> tuple[str, int] | None:
    """The first whole number that floating point does not hold exactly, and what it became."""
    if values.dtype.kind != "f":
        return None
    text = column.str.strip()
    if thousands:
        text = text.str.replace(thousands, "", regex=False)
    whole = text.str.fullmatch(r"[-+]?\d{16,}").to_numpy()
    for field, value in zip(text[whole], values[whole]):
        if int(field) != int(value):
            return field.lstrip("+"), int(value)
    return None


def _marks_message(column: str, file_name: str, marks: tuple, decimal: str, decimal_given: bool) -> str:
    """Why a column that looks like numbers was not read as numbers, and what to do."""
    mark, thousands = marks
    if mark == decimal:
        return (f"Column '{column}' looks like numbers with thousands separators, so it is kept as text. "
                f"To read it as numbers: --reader-arg thousands={thousands}")
    if decimal_given:
        return f"Column '{column}' does not use the decimal {MARK_NAMES[decimal]}, so it is kept as text."
    choice = f"--reader-arg decimal={mark}" + (f" --reader-arg thousands={thousands}" if thousands else "")
    message = (f"Column '{column}' of {file_name} uses a decimal {MARK_NAMES[mark]}, but the file's decimal mark "
               f"was taken to be a {MARK_NAMES[decimal]}. Choose the mark with {choice} or "
               f"--reader-arg decimal={decimal}; a column that uses the other mark is then kept as text.")
    if not thousands:
        message += f" If the {MARK_NAMES[mark]}s separate thousands, use --reader-arg thousands={mark} instead."
    return message


def _numbers(text, decimal: str, thousands: str | None):
    """Each value as a number written with these marks, or NaN where it is not one.

    pandas decides which values are numbers. Each of them is then converted by
    Python's ``float()``, which gives the nearest 64-bit floating-point number
    to the digits; some versions of pandas round small decimals such as
    0.00000000000000004 to zero.
    """
    import numpy as np
    import pandas as pd

    valid = text != ""
    if thousands:
        grouped = text.str.contains(thousands, regex=False)
        pattern = rf"[-+]?\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+(?:{re.escape(decimal)}\d*)?(?:[eE][-+]?\d+)?"
        valid &= ~grouped | text.str.fullmatch(pattern)
        text = text.str.replace(thousands, "", regex=False)
    for mark in MARK_NAMES:
        if mark not in (decimal, thousands):
            valid &= ~text.str.contains(mark, regex=False)
    if decimal != ".":
        text = text.str.replace(decimal, ".", regex=False)
    numbers = pd.to_numeric(text.where(valid, "nan"), errors="coerce")
    found = numbers.notna().to_numpy()
    exact = np.full(len(text), np.nan)
    exact[found] = [_float(field, number) for field, number in zip(text[found], numbers[found])]
    return pd.Series(exact, index=text.index)


def _float(field: str, number: float) -> float:
    """The digits as Python's ``float()`` reads them; pandas' number when Python does not take the text."""
    try:
        return float(field)
    except ValueError:
        return float(number)


def _parse_times(column, timezone: str | None, header_zone, file_name: str, where: str, day_first: bool):
    """The times as UTC or as given, messages ``(level, text)``, and attributes for the coordinate.

    ``header_zone`` is the zone a column's name gives, with its text and the
    column, or None; ``--reader-arg timezone=`` takes precedence over it.
    Values whose date would come from the day of reading, and dates without a
    year, stop the reading.
    """
    import pandas as pd

    values = column.str.strip()
    present = (values != "") & ~_missing_words(values)
    yearless = values[present & values.str.contains(YEARLESS_DATE)]
    if not yearless.empty:
        _refuse_dates_without_a_year(yearless.iloc[0], where, file_name)
    _refuse_times_of_day_alone(values[present], where, file_name, day_first)
    stated = values.str.contains(ZONE_STATED)
    if stated.any() and not stated[present].all():
        raise ReaderError(f"Some times in {where} of {file_name} state their time zone and others do not, "
                          "so they cannot be put on one time axis. Give every time a zone, or none.")
    try:
        times = pd.to_datetime(values, dayfirst=day_first, format="mixed", utc=bool(stated.any()))
        year_first = values.str.match(YEAR_FIRST).fillna(False).astype(bool)
        if day_first and year_first.any():
            # pandas 3 reads 2026-02-01 as 2 January when asked for day first.
            times = times.where(~year_first, pd.to_datetime(values.where(year_first), format="mixed",
                                                            utc=bool(stated.any())))
    except (ValueError, TypeError, OverflowError) as exc:
        if isinstance(exc, pd.errors.OutOfBoundsDatetime):
            example = next((value for value in values[present].unique() if _year_missing(value, day_first)), None)
            if example is not None:
                _refuse_dates_without_a_year(example, where, file_name)
        if present.any() and values[present].str.fullmatch(PLAIN_NUMBER).all():
            raise ReaderError(f"{_capital(where)} of {file_name} holds plain numbers, and SenseLib does not "
                              "read numbers as times. To read the column as plain values, with the rows "
                              "numbered: --reader-arg time_column=none") from exc
        raise ReaderError(f"The time column of {file_name} could not be read: {exc}. "
                          "Choose another with --reader-arg time_column=NAME, or number the rows with "
                          "--reader-arg time_column=none.") from exc
    year_one = values[(times.dt.year == 1).to_numpy()]
    if not year_one.empty and _year_missing(year_one.iloc[0], day_first):
        _refuse_dates_without_a_year(year_one.iloc[0], where, file_name)
    if getattr(times.dt, "tz", None) is not None:
        utc = times.dt.tz_convert("UTC").dt.tz_localize(None)
        messages = []
        if timezone:
            messages.append(("warning", f"{_capital(where)} states the zone of each time, so --reader-arg "
                                        f"timezone={timezone} was ignored: the times are converted to UTC from the "
                                        "zones in the file. Leave the option out for such files."))
        return utc.to_numpy(), messages, {"time_zone": "UTC, from the zone stated in the file"}
    if timezone:
        messages = []
        if header_zone is not None:
            messages.append(("warning", f"--reader-arg timezone={timezone} is used, not the zone "
                                        f"'{header_zone[1]}' in the name of column '{header_zone[2]}'."))
        try:
            utc = times.dt.tz_localize(timezone).dt.tz_convert("UTC").dt.tz_localize(None)
        except Exception as exc:
            raise OptionError(f"Unknown time zone '{timezone}': {exc}. Use a name such as 'Europe/Berlin'.") from exc
        messages.append(("info", f"Times converted from {timezone} to UTC."))
        return utc.to_numpy(), messages, {"time_zone": f"UTC, converted from {timezone}"}
    if header_zone is not None:
        zone, text, named = header_zone
        utc = times.dt.tz_localize(zone).dt.tz_convert("UTC").dt.tz_localize(None)
        if zone == "UTC":
            return (utc.to_numpy(), [("info", f"Times are in UTC, as the name of column '{named}' states.")],
                    {"time_zone": "UTC, as the column name states"})
        return (utc.to_numpy(),
                [("info", f"Times converted from {text} to UTC, as the name of column '{named}' states.")],
                {"time_zone": f"UTC, converted from {text}, as the column name states"})
    note = ("The file states no time zone, so times are read as given. To convert from a local zone: "
            "--reader-arg timezone=Europe/Berlin")
    return times.to_numpy(), [("info", note)], {"time_zone": "not stated in the file"}


def _refuse_times_of_day_alone(values, where: str, file_name: str, day_first: bool) -> None:
    """Stop when a value is a time of day without a date, which pandas would date to the day of reading."""
    leading = values[values.str.contains(STARTS_WITH_CLOCK)]
    if leading.empty:
        return
    alone = leading[leading.str.fullmatch(CLOCK, flags=re.IGNORECASE)]
    example = alone.iloc[0] if not alone.empty else next(
        (value for value in leading.unique() if _today_needed(value, day_first)), None)
    if example is not None:
        raise ReaderError(f"{_capital(where)} of {file_name} holds times of day without a date, such as {example}. "
                          "SenseLib does not take the date from the day of reading. Add the dates in a column "
                          "named 'date', or number the rows with --reader-arg time_column=none.")


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]
