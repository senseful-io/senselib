# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The ACDD convention's vertical extent: which variables count, from the acdd_auto table."""

from __future__ import annotations

import itertools
import json

import pandas as pd
import pytest
import xarray as xr

from senselib.conventions.acdd import ACDDConvention
from senselib.pipeline import configure, defaults
from senselib.pipeline.defaults import use

_PACKAGES = itertools.count()


def station(**variables) -> xr.Dataset:
    time = pd.date_range("2026-06-01", periods=2, freq="10min")
    return xr.Dataset({name: ("time", values, attrs) for name, (values, attrs) in variables.items()},
                      coords={"time": time})


def vertical(dataset: xr.Dataset) -> dict:
    enriched = ACDDConvention().enrich(dataset, None)
    return {key: value for key, value in enriched.attrs.items() if key.startswith("geospatial_vertical")}


@pytest.fixture
def application_tables(tmp_path, monkeypatch):
    """Put an application's knowledge package in effect, with the acdd_auto table given."""
    previous = defaults()
    monkeypatch.syspath_prepend(str(tmp_path))

    def make(acdd_auto: dict) -> None:
        # Tables are cached by package, so each call gets a package of its own.
        package = f"app_tables_{next(_PACKAGES)}"
        folder = tmp_path / package / "pipeline" / "metadata_enrichment"
        folder.mkdir(parents=True)
        (tmp_path / package / "__init__.py").write_text("")
        (folder / "acdd_auto.json").write_text(json.dumps(acdd_auto))
        configure(knowledge_package=package)

    yield make
    use(previous)


def test_pressure_in_hpa_gets_no_vertical_extent_from_senselibs_tables():
    assert vertical(station(pressure=([1013.2, 1012.8], {"units": "hPa"}))) == {}


def test_depth_gives_the_vertical_extent_downwards():
    assert vertical(station(depth=([1.0, 5.0], {"units": "m"}))) == {
        "geospatial_vertical_min": 1.0, "geospatial_vertical_max": 5.0, "geospatial_vertical_positive": "down"}


def test_a_table_without_the_list_keeps_depth_and_pressure(application_tables):
    application_tables({"lat_names": ["latitude"], "depth_names": ["depth"]})
    assert vertical(station(pressure=([10.0, 20.0], {"units": "dbar"}))) == {
        "geospatial_vertical_min": 10.0, "geospatial_vertical_max": 20.0, "geospatial_vertical_positive": "down"}


def test_a_table_names_its_own_variables_and_only_depth_and_pressure_are_taken_as_downwards(application_tables):
    application_tables({"vertical_extent_names": ["altitude"]})
    assert vertical(station(altitude=([100.0, 120.0], {"units": "m"}), pressure=([10.0, 20.0], {}))) == {
        "geospatial_vertical_min": 100.0, "geospatial_vertical_max": 120.0}
    assert vertical(station(altitude=([100.0, 120.0], {"units": "m", "positive": "up"})))[
        "geospatial_vertical_positive"] == "up"


def test_a_list_that_is_not_a_list_is_refused(application_tables):
    application_tables({"vertical_extent_names": "depth"})
    with pytest.raises(RuntimeError, match="'vertical_extent_names' must be a list"):
        vertical(station(depth=([1.0, 5.0], {})))
