# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Format detection from file names, and what it says when it cannot decide."""

from __future__ import annotations

import logging

import pytest

from senselib.registry.detection import FormatDetector, FormatInfo, plugin_extensions
from senselib.errors import FormatDetectionError
from senselib.registry.plugins import Session, set_default_session

READERS = [
    FormatInfo("netcdf", (".nc",), builtin=True),
    FormatInfo("csv", (".csv",), builtin=True),
    FormatInfo("tide-csv", (".csv",)),
    FormatInfo("log-a", (".log",)),
    FormatInfo("log-b", (".log",)),
]
WRITERS = [FormatInfo("netcdf", (".nc",), True), FormatInfo("csv", (".csv",), True)]


@pytest.fixture
def detector() -> FormatDetector:
    return FormatDetector(readers=lambda: READERS, writers=lambda: WRITERS)


def test_one_reader_for_the_extension(detector, tmp_path):
    path = tmp_path / "x.NC"
    path.write_text("")
    assert detector.detect_format(str(path)) == "netcdf"


def test_a_builtin_keeps_its_extension_when_a_plugin_claims_it_too(detector, tmp_path, caplog):
    path = tmp_path / "x.csv"
    path.write_text("")
    with caplog.at_level(logging.INFO, logger="senselib.registry.detection"):
        assert detector.detect_format(str(path)) == "csv"
    assert "Installed plugins also read '.csv' files: tide-csv. To use one of them, give its format key." in caplog.text


def test_an_ambiguous_extension_asks_for_a_format(detector, tmp_path):
    path = tmp_path / "x.log"
    path.write_text("")
    with pytest.raises(FormatDetectionError, match="Extension '.log' is ambiguous. Use file_format with one of: log-a, log-b"):
        detector.detect_format(str(path))


@pytest.mark.parametrize(("name", "hint", "message"), [
    ("x.xyz", None, "Extension '.xyz' not recognized and content detection failed."),
    ("missing.nc", None, "Input file does not exist:"),
    ("x.nc", "nonsense", "Unknown format hint: nonsense"),
])
def test_detection_errors_say_what_is_wrong(detector, tmp_path, name, hint, message):
    if name != "missing.nc":
        (tmp_path / name).write_text("")
    with pytest.raises(FormatDetectionError, match=message):
        detector.detect_format(str(tmp_path / name), hint)


def test_a_hint_is_checked_against_known_readers(detector):
    assert detector.detect_format("does-not-matter", "tide-csv") == "tide-csv"


def test_output_format_from_the_extension(detector):
    assert detector.validate_output_format("out.csv") == "csv"
    with pytest.raises(FormatDetectionError, match="No writer found for extension: .xyz. Supported extensions: .csv, .nc"):
        detector.validate_output_format("out.xyz")


@pytest.mark.parametrize("order", [1, -1], ids=["a to z", "z to a"])
def test_a_builtin_writer_keeps_its_extension_when_plugins_claim_it_too(order):
    writers = [FormatInfo("aaa", (".nc",)), FormatInfo("netcdf", (".nc",), True), FormatInfo("zzz", (".nc",))][::order]
    detector = FormatDetector(readers=lambda: READERS, writers=lambda: writers)
    assert detector.validate_output_format("out.nc") == "netcdf"
    assert detector.validate_output_format("out.nc", "aaa") == "aaa"
    assert [info.key for info in detector.writers_for("out.NC")] == ["aaa", "netcdf", "zzz"][::order]


@pytest.mark.parametrize("order", [1, -1], ids=["a to z", "z to a"])
def test_an_extension_that_several_plugins_write_asks_for_a_format(order):
    writers = [FormatInfo("foo-a", (".foo",)), FormatInfo("foo-b", (".foo",))][::order]
    detector = FormatDetector(readers=lambda: READERS, writers=lambda: writers)
    with pytest.raises(FormatDetectionError) as raised:
        detector.validate_output_format("out.foo")
    assert str(raised.value) == "Several writers write '.foo' files: foo-a, foo-b. Choose one of them by its key."
    assert raised.value.candidates == ["foo-a", "foo-b"]
    assert detector.validate_output_format("out.foo", "foo-b") == "foo-b"


def test_extensions_from_native_and_legacy_classes():
    class Native:
        extensions = ("CSV", "csv.gz")

    class Legacy:
        @staticmethod
        def file_extension():
            return ".dat"

    assert plugin_extensions(Native) == (".csv", ".csv.gz")
    assert plugin_extensions(Legacy) == (".dat",)


def test_the_default_table_comes_from_the_session_registry(tmp_path):
    class Reader:
        extensions = (".wx",)

    session = Session(installed=False, in_process=False, builtins={})
    session.register("reader", "weather", Reader)
    previous = set_default_session(session)
    try:
        path = tmp_path / "a.wx"
        path.write_text("")
        assert FormatDetector().detect_format(str(path)) == "weather"
    finally:
        set_default_session(previous)
