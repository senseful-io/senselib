# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

import importlib.util
import re
import warnings

import numpy as np
import pytest
import xarray as xr

from senselib.pipeline.units.normalizer import UnitNormalizer
import senselib.pipeline.units.converter as converter_mod


def test_a_unit_with_a_preferred_spelling_is_rewritten_and_recorded():
    ds = xr.Dataset({
        "conductivity": ("time", [32.0, 34.0], {"units": "mS/cm"}),
        "temperature": ("time", [10.0, 11.0], {"units": "degC"}),
    })
    result, issues, relabelled = UnitNormalizer().normalize(ds)
    assert result is ds
    assert [ds[name].attrs["units"] for name in ("conductivity", "temperature")] == ["mS cm-1", "degC"]
    assert relabelled == ["conductivity: mS/cm -> mS cm-1", "temperature: degC -> degC"]
    assert issues == []


def test_unit_normalizer_strict_missing_units():
    ds = xr.Dataset({"temperature": (["time"], [10.0, 11.0])})
    normalizer = UnitNormalizer(strict=True, auto_convert=False)
    with pytest.raises(ValueError):
        normalizer.normalize(ds)


def test_unit_normalizer_missing_units_non_strict():
    ds = xr.Dataset({"temperature": (["time"], [10.0, 11.0])})
    normalizer = UnitNormalizer(strict=False, auto_convert=False)
    _, issues, relabelled = normalizer.normalize(ds)
    assert issues
    assert relabelled == []


def test_a_unit_that_is_rewritten_or_as_expected_is_not_reported():
    ds = xr.Dataset({
        "temperature": ("time", [10.0, 11.0], {"units": "degC"}),
        "conductivity": ("time", [3.2, 3.4], {"units": "S m-1"}),
    })
    normalizer = UnitNormalizer(expected_units={"temperature": "K", "conductivity": "S m-1"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, issues, relabelled = normalizer.normalize(ds)
    assert (issues, relabelled) == ([], ["temperature: degC -> degC"])


def test_a_unit_other_than_the_expected_one_is_reported_with_a_warning():
    ds = xr.Dataset({"conductivity_2": ("time", [3.2, 3.4], {"units": "mS cm-1"})})
    message = "Variable 'conductivity_2' has unit 'mS cm-1' but expected 'S m-1'"
    with pytest.warns(UserWarning) as caught:
        result, issues, relabelled = UnitNormalizer(expected_units={"conductivity": "S m-1"}).normalize(ds)
    assert [str(warning.message) for warning in caught] == [message]
    assert (issues, relabelled) == ([message], [])
    assert result["conductivity_2"].attrs["units"] == "mS cm-1"


def test_strict_mode_stops_at_a_unit_other_than_the_expected_one():
    ds = xr.Dataset({"conductivity": ("time", [3.2, 3.4], {"units": "mS cm-1"})})
    normalizer = UnitNormalizer(strict=True, expected_units={"conductivity": "S m-1"})
    message = "Variable 'conductivity' has unit 'mS cm-1' but expected 'S m-1'"
    with pytest.raises(ValueError, match=re.escape(message)):
        normalizer.normalize(ds)


def test_unit_converter_no_units_no_conversion():
    ds = xr.Dataset({"temperature": (["time"], [10.0, 11.0])})
    converter = converter_mod.UnitConverter(expected_units={"temperature": "K"})
    result, conversions = converter.convert(ds)
    assert result is ds
    assert conversions == []


def test_unit_converter_with_pint_if_available():
    if importlib.util.find_spec("pint") is None:
        pytest.skip("pint not available")

    ds = xr.Dataset({"temperature": (["time"], np.array([0.0, 10.0]))})
    ds["temperature"].attrs["units"] = "degC"
    converter = converter_mod.UnitConverter(
        expected_units={"temperature": "K"},
        conversion_mode="duplicate_keep_original",
        original_suffix="_orig",
    )
    result, conversions = converter.convert(ds)

    assert "temperature_orig" in result
    assert result["temperature"].attrs["units"] == "K"
    assert result["temperature"].attrs.get("units_original") == "degC"
    assert conversions
