# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The core's pipeline has no domain, and an application brings its own.

A weather record through SenseLib's default pipeline gets no ocean term, and
two sensors of one parameter are numbered.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from senselib.pipeline import StageContext, default_pipeline
from senselib.pipeline.defaults import configure, defaults, use
from senselib.resources import load_json

OCEAN = re.compile(r"sea_water|ocean|cnv|sbe|seabird|whp|ctd|salt water|cruise", re.IGNORECASE)


def weather_record() -> xr.Dataset:
    time = pd.date_range("2026-11-10", periods=6, freq="10min")
    return xr.Dataset(
        {
            "Temperature": ("time", np.linspace(4.0, 5.0, 6)),
            "TEMP": ("time", np.linspace(3.5, 4.5, 6)),
            "PRES": ("time", np.linspace(1013.0, 1012.0, 6)),
            "RH": ("time", np.linspace(80.0, 82.0, 6)),
            "Latitude": ("time", np.full(6, 53.55)),
            "Longitude": ("time", np.full(6, 9.99)),
        },
        coords={"time": time},
    )


def everything_said(ds: xr.Dataset) -> list[str]:
    texts = [json.dumps({k: str(v) for k, v in ds.attrs.items()})]
    for name, var in ds.variables.items():
        texts.append(name)
        texts.append(json.dumps({k: str(v) for k, v in var.attrs.items()}))
    return texts


@pytest.fixture
def processed() -> xr.Dataset:
    metadata = {"format_key": "weather-csv", "format_name": "Weather station CSV", "source_file": "station.csv"}
    return default_pipeline().execute(weather_record(), metadata)


def test_the_default_pipeline_assumes_no_unit(processed):
    for name, variable in processed.variables.items():
        assert "units" not in variable.attrs, name


def test_coordinates_get_no_unit_from_the_core_tables():
    ds = xr.Dataset({"x": (("latitude", "longitude"), [[1.0]])}, coords={"latitude": [53.5], "longitude": [10.0]})
    out = default_pipeline().execute(ds, {"source_file": "grid.nc"})
    assert out["latitude"].attrs["standard_name"] == "latitude"
    assert "units" not in out["latitude"].attrs and "units" not in out["longitude"].attrs


def test_the_core_tables_name_no_unit_to_fill_in():
    parameters = load_json("pipeline/metadata_enrichment/parameters_metadata.json")
    coordinates = load_json("pipeline/metadata_enrichment/cf_coordinate_defaults.json")
    assert [name for name, entry in parameters.items() if "units" in entry] == []
    assert [name for name, entry in coordinates.items() if "units" in entry] == []
    # Kept on purpose: for a coordinate missing from this table, the CF handler has built-in units.
    assert {"latitude", "longitude"} <= set(coordinates)


def test_units_from_the_source_are_kept():
    ds = weather_record()
    ds["Temperature"].attrs["units"] = "K"
    out = default_pipeline().execute(ds, {"source_file": "station.csv"})
    assert out["temperature_1"].attrs["units"] == "K"


def test_x_y_and_z_are_not_taken_for_a_position():
    ds = xr.Dataset(
        {"x": ("sample", [1.0, 2.0]), "y": ("sample", [2.0, 3.0]),
         "z": ("sample", [3.0, 4.0], {"standard_name": "depth", "units": "m"})},
        coords={"sample": [0, 1]},
    )
    out = default_pipeline().execute(ds, {"source_file": "lab.csv"})
    assert out.attrs["title"] == "Level-1 dataset from RAW file lab.csv"
    rules = load_json("pipeline/metadata_enrichment/acdd_auto.json")
    assert (rules["lat_names"], rules["lon_names"], rules["depth_alt_names"]) == (["latitude", "lat"],
                                                                                 ["longitude", "lon"], [])


def test_latitude_and_longitude_still_give_the_position(processed):
    assert processed.attrs["title"].endswith("at 53.5500N, 9.9900E")


def test_a_weather_record_gets_no_ocean_term(processed):
    found = [m.group(0) for text in everything_said(processed) for m in OCEAN.finditer(text)]
    assert found == []


def test_two_sensors_of_one_parameter_are_numbered(processed):
    assert {"temperature_1", "temperature_2", "pressure", "RH", "latitude", "longitude"} <= set(processed.variables)
    assert processed["temperature_1"].attrs["original_name"] == "Temperature"
    assert processed["temperature_2"].attrs["original_name"] == "TEMP"


def test_senselib_names_itself_and_records_no_host_name(processed):
    assert processed.attrs["processor_name"] == "SenseLib"
    assert "Processed by SenseLib v" in processed.attrs["history"]
    assert processed.attrs["raw_metadata_schema"] == "senselib/raw-opaque-1.0"
    assert "processor_machine" not in processed.attrs


def test_the_core_converts_nothing_by_default():
    for name in ("minimal", "default"):
        preset = load_json(f"{name}.json", "senselib.resources.presets")
        for stage in preset["stages"]:
            assert stage["name"] != "derivation"
            assert "convert" not in stage.get("config", {}).get("handlers", [])


class Ratio:
    """A derivation an application adds: in this test, temperature over pressure."""

    def output_parameter(self):
        return "ratio"

    def required_inputs(self):
        return ["temperature", "pressure"]

    def can_derive(self, dataset):
        return all(name in dataset for name in self.required_inputs())

    def derive(self, dataset):
        return dataset["temperature"] / dataset["pressure"]


class Doubler:
    """A unit handler an application adds."""

    def normalize(self, ds):
        ds = ds.copy()
        ds["temperature"] = ds["temperature"] * 2
        return ds, ["temperature doubled"]


@pytest.fixture
def application():
    previous = configure(
        processor_name="DemoApp",
        processor_version=lambda: "9.9",
        raw_metadata_schema="demo/raw-1",
        record_hostname=True,
        extra_handlers={
            "derivation": {"ratio": Ratio},
            "unit_handling": {"double": f"{__name__}:Doubler"},
        },
    )
    yield
    use(previous)


def test_an_application_brings_its_identity_and_handlers(application):
    ds = xr.Dataset({"temperature": ("time", [10.0, 20.0]), "pressure": ("time", [2.0, 4.0])},
                    coords={"time": pd.date_range("2026-01-01", periods=2, freq="h")})
    from senselib.pipeline import PipelineConfig, create_pipeline

    config = PipelineConfig()
    config.add_stage("unit_handling")
    config.add_stage("derivation")
    config.add_stage("finalization", config={"handlers": ["raw_metadata", "processor_metadata", "global_attributes"]})
    context_metadata: dict = {}
    out = create_pipeline(config=config).execute(ds, context_metadata)

    np.testing.assert_allclose(out["temperature"].values, [20.0, 40.0])
    np.testing.assert_allclose(out["ratio"].values, [10.0, 10.0])
    assert out.attrs["processor_name"] == "DemoApp"
    assert out.attrs["processor_version"] == "9.9"
    assert "Processed by DemoApp v9.9" in out.attrs["history"]
    assert out.attrs["raw_metadata_schema"] == "demo/raw-1"
    assert "processor_machine" in out.attrs
    assert defaults().processor_name == "DemoApp"
