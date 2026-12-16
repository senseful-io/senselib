# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

import xarray as xr

import pytest

from senselib.pipeline.base import StageContext
from senselib.pipeline.defaults import configure, use
from senselib.pipeline.finalization.global_attributes import GlobalAttributes
from senselib.pipeline.finalization.processor_metadata import ProcessorMetadata
from senselib.pipeline.finalization.raw_metadata import RawMetadata
from senselib.pipeline.finalization.sorting import Sorting


def test_global_attributes_adds_basic_fields():
    ds = xr.Dataset({"temperature": (["time"], [1.0, 2.0])})
    context = StageContext(ds, {"source_file": "test.cnv"})
    handler = GlobalAttributes()

    result = handler.process(context)

    assert "history" in result.dataset.attrs
    assert "date_created" in result.dataset.attrs
    assert "date_modified" in result.dataset.attrs
    assert "processor" not in result.dataset.attrs
    assert "source" not in result.dataset.attrs


def test_global_attributes_preserves_history():
    ds = xr.Dataset({"temperature": (["time"], [1.0, 2.0])})
    ds.attrs["history"] = "old"
    context = StageContext(ds, {})
    handler = GlobalAttributes()

    result = handler.process(context)
    assert result.dataset.attrs["history"].endswith("old")


def test_global_attributes_disable_history():
    ds = xr.Dataset({"temperature": (["time"], [1.0, 2.0])})
    context = StageContext(ds, {})
    handler = GlobalAttributes(add_history=False)

    result = handler.process(context)
    assert "history" not in result.dataset.attrs
    assert "processor" not in result.dataset.attrs


@pytest.fixture
def application_prefix():
    """An application whose readers mark source attributes with the prefix cnv_."""
    previous = configure(raw_prefixes=("cnv_",))
    yield
    use(previous)


def test_raw_metadata_moves_prefixes_and_sets_fields(tmp_path, application_prefix):
    file_path = tmp_path / "test.cnv"
    file_path.write_text("* test\n*END*\n", encoding="utf-8")

    ds = xr.Dataset({"temperature": (["time"], [1.0])})
    ds.attrs["cnv_sbe_model"] = "SBE 9"
    ds["temperature"].attrs["cnv_original_name"] = "t090C"
    ds.attrs["platform"] = "TestPlatform"

    context = StageContext(
        ds,
        {
            "source_file": str(file_path),
            "format_key": "sbe-cnv",
            "raw_header": "* test\n*END*",
            "raw_metadata_blocks": {
                "attributes": {"instrument": "SBE"},
            },
            "raw_metadata_variables": {
                "temperature": {
                    "column_number": "1",
                    "original_name": "t090C",
                },
            },
        },
    )
    handler = RawMetadata()
    result = handler.process(context)

    assert "cnv_sbe_model" not in result.dataset.attrs
    assert result.dataset.attrs["platform"] == "TestPlatform"
    assert result.dataset.attrs["raw_filename"] == "test.cnv"
    assert "raw_sha256" in result.dataset.attrs
    assert "raw_metadata" in result.dataset.attrs
    assert "raw_metadata_schema" in result.dataset.attrs
    assert result.dataset["temperature"].attrs["cnv_original_name"] == "t090C"

    raw_meta = result.dataset.attrs["raw_metadata"]
    payload = __import__("json").loads(raw_meta)
    assert payload["blocks"]["header"] == "* test\n*END*"
    assert payload["blocks"]["attributes"] == {"instrument": "SBE"}
    assert payload["variables"]["temperature"]["original_name"] == "t090C"
    assert payload["blocks"]["other"]["global_attributes"]["cnv_sbe_model"] == "SBE 9"


def test_processor_metadata_sets_defaults():
    ds = xr.Dataset({"temperature": (["time"], [1.0])})
    context = StageContext(
        ds,
        {
            "reader_module": "myapp.readers.logger",
            "format_name": "Logger Reader",
            "format_key": "logger",
            "reader_class": "LoggerReader",
        },
    )
    handler = ProcessorMetadata()
    result = handler.process(context)

    assert result.dataset.attrs["processor_name"] == "SenseLib"
    assert result.dataset.attrs["processor_level"] == "L1"
    assert result.dataset.attrs["processing_level"] == "L1"
    assert result.dataset.attrs["processor_module"] == "myapp.readers.logger"
    assert result.dataset.attrs["processor_module_key"] == "logger"
    assert "processor_execution_time_utc" in result.dataset.attrs


def test_sorting_handler_orders_and_preserves_attrs():
    ds = xr.Dataset(
        {
            "b": (["time"], [1.0, 2.0]),
            "a": (["time"], [3.0, 4.0]),
        },
        coords={"time": [0, 1], "z": ("time", [10.0, 11.0])},
        attrs={"title": "test"},
    )
    context = StageContext(ds, {})
    sorter = Sorting()

    result = sorter.process(context)

    assert list(result.dataset.data_vars) == ["a", "b"]
    assert result.dataset.attrs["title"] == "test"
