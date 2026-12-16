# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The time-series plot, checked through the lines, labels and title it works out before drawing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import senselib
from senselib.contracts import AxisRef, PlotSpec
from senselib.errors import DependencyError, OptionError
from senselib.plotters.time_series import TimeSeriesPlotter

needs_matplotlib = pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None,
                                      reason="needs the plot extra (matplotlib)")


def weather() -> xr.Dataset:
    time = pd.date_range("2026-11-10", periods=4, freq="h")
    ds = xr.Dataset(
        {
            "air_temp": ("time", [4.0, 5.0, 6.0, 5.5]),
            "humidity": ("time", [80.0, 82.0, 85.0, 90.0]),
            "station": ((), "roof"),
        },
        coords={"time": time},
    )
    ds["air_temp"].attrs = {"long_name": "Air temperature", "units": "degree_C"}
    ds["humidity"].attrs = {"units": "%"}
    return ds


def cast() -> xr.Dataset:
    """Ocean data with a time coordinate marked only by its attributes."""
    ds = xr.Dataset(
        {"temperature": ("t", [10.0, 9.5]), "salinity": ("t", [35.0, 35.1])},
        coords={"t": ("t", [0.0, 60.0], {"standard_name": "time", "units": "seconds since 2026-01-01"})},
    )
    ds["temperature"].attrs["units"] = "degree_C"
    ds["salinity"].attrs["units"] = "1e-3"
    return ds


def test_one_variable_named_in_the_spec():
    data = TimeSeriesPlotter().series(weather(), PlotSpec.of(y="air_temp"))
    (line,) = data.lines
    assert line.name == "air_temp" and line.axis == "left"
    np.testing.assert_array_equal(line.y, [4.0, 5.0, 6.0, 5.5])
    np.testing.assert_array_equal(line.x, weather()["time"].values)
    assert line.label == "Air temperature [degree_C]"
    assert data.title == "Air temperature over time (on 2026-11-10)"
    assert data.ylabel_left == "Air temperature [degree_C]"
    assert data.ylabel_right is None


def test_without_a_spec_every_variable_over_time_is_drawn():
    data = TimeSeriesPlotter().series(weather())
    assert [line.name for line in data.lines] == ["air_temp", "humidity"]
    assert data.title == "Multi-parameter time series (on 2026-11-10)"
    assert data.ylabel_left == "Values (mixed units)"


def test_dual_axis_by_units_and_by_spec():
    data = TimeSeriesPlotter().series(weather(), options={"dual_axis": "yes"})
    assert [(line.name, line.axis) for line in data.lines] == [("air_temp", "left"), ("humidity", "right")]
    assert data.ylabel_right == "humidity [%]"
    spec = PlotSpec(y=(AxisRef(name="humidity"),), y_right=(AxisRef(name="air_temp"),))
    data = TimeSeriesPlotter().series(weather(), spec)
    assert [(line.name, line.axis) for line in data.lines] == [("humidity", "left"), ("air_temp", "right")]


def test_normalized():
    data = TimeSeriesPlotter().series(weather(), options={"normalize": True})
    np.testing.assert_allclose(data.lines[0].y, [0.0, 0.5, 1.0, 0.75])
    assert data.lines[1].label == "humidity (normalized)"
    assert data.ylabel_left == "Normalized values"


def test_normalizing_integers_does_not_overflow():
    ds = weather()
    ds["count"] = ("time", np.array([-128, 0, 127, 127], dtype=np.int8))
    data = TimeSeriesPlotter().series(ds, PlotSpec.of(y="count"), {"normalize": True})
    np.testing.assert_allclose(data.lines[0].y, [0.0, 128 / 255, 1.0, 1.0])
    assert ds["count"].dtype == np.int8


def test_a_constant_series_is_drawn_at_zero_and_labelled_constant():
    ds = weather()
    ds["level"] = ("time", np.array([42, 42, 42, 42], dtype=np.int64), {"units": "cm"})
    ds["gap"] = ("time", [np.nan, 3.0, 3.0, np.nan])
    data = TimeSeriesPlotter().series(ds, PlotSpec.of(y=["level", "gap"]), {"normalize": True})
    np.testing.assert_array_equal(data.lines[0].y, [0.0, 0.0, 0.0, 0.0])
    assert data.lines[0].label == "level (constant: 42 cm)"
    np.testing.assert_array_equal(data.lines[1].y, [np.nan, 0.0, 0.0, np.nan])
    assert data.lines[1].label == "gap (constant: 3)"


def test_missing_values_stay_missing_when_normalized():
    ds = weather()
    ds["gap"] = ("time", [np.nan, 1.0, 3.0, 2.0])
    data = TimeSeriesPlotter().series(ds, PlotSpec.of(y="gap"), {"normalize": True})
    np.testing.assert_array_equal(data.lines[0].y, [np.nan, 0.0, 1.0, 0.5])


def test_a_long_name_that_is_not_text_is_used_as_text():
    ds = weather()
    ds["air_temp"].attrs["long_name"] = 7
    ds["time"].attrs["long_name"] = np.float64(2.5)
    data = TimeSeriesPlotter().series(ds, PlotSpec.of(y="air_temp"))
    assert data.lines[0].label == "7 [degree_C]"
    assert (data.title, data.xlabel, data.ylabel_left) == ("7 over time (on 2026-11-10)", "2.5", "7 [degree_C]")
    normalized = TimeSeriesPlotter().series(ds, PlotSpec.of(y="air_temp"), {"normalize": True})
    assert normalized.lines[0].label == "7 (normalized)"


@needs_matplotlib
def test_a_long_name_that_is_not_text_is_drawn(tmp_path):
    ds = weather()
    ds["air_temp"].attrs["long_name"] = 7
    figure = senselib.plot("time-series", ds, tmp_path / "series.png", y="air_temp")
    assert [line.get_label() for line in figure.axes[0].lines] == ["7 [degree_C]"]


def test_units_that_are_not_text_are_used_as_text():
    ds = weather()
    ds["level"] = ("time", np.array([42, 42, 42, 42]), {"units": 5})
    ds["tilt"] = ("time", [1.0, 2.0, 3.0, 4.0], {"units": np.array([1, 2])})
    plotter = TimeSeriesPlotter()
    constant = plotter.series(ds, PlotSpec.of(y="level"), {"normalize": True})
    assert constant.lines[0].label == "level (constant: 42 5)"
    assert plotter.series(ds, PlotSpec.of(y=["level", "air_temp"])).ylabel_left == "Values (mixed units)"
    assert plotter.series(ds, PlotSpec.of(y=["level", "tilt"])).ylabel_left == "Values (mixed units)"
    split = plotter.series(ds, PlotSpec.of(y=["air_temp", "tilt"]), {"dual_axis": True})
    assert [(line.name, line.axis) for line in split.lines] == [("air_temp", "left"), ("tilt", "right")]
    assert split.ylabel_right == "tilt [[1 2]]"


@needs_matplotlib
def test_a_constant_series_with_units_that_are_not_text_is_drawn(tmp_path):
    ds = weather()
    ds["level"] = ("time", np.array([42, 42, 42, 42]), {"units": 5})
    figure = senselib.plot("time-series", ds, tmp_path / "series.png", y="level", normalize=True)
    assert [line.get_label() for line in figure.axes[0].lines] == ["level (constant: 42 5)"]


def test_ocean_data_with_the_time_axis_from_metadata():
    data = TimeSeriesPlotter().series(cast(), PlotSpec.of(y=["temperature", "salinity"]))
    assert [line.name for line in data.lines] == ["temperature", "salinity"]
    np.testing.assert_array_equal(data.lines[0].x, [0.0, 60.0])
    assert data.title == "Multi-parameter time series"


def test_colours_and_title_options():
    data = TimeSeriesPlotter().series(weather(), options={"colors": "red, blue", "line_styles": "-,--",
                                                          "title": "Roof"})
    assert [(line.color, line.style) for line in data.lines] == [("red", "-"), ("blue", "--")]
    assert data.title == "Roof"


@pytest.mark.parametrize("spec, options, message", [
    (PlotSpec.of(y="air_tmp"), None, "There is no variable 'air_tmp' in the dataset. The closest match is 'air_temp'."),
    (PlotSpec.of(y="cf:air_temperature"), None,
     "The built-in plots cannot find variables by quantity 'air_temperature'."),
    (PlotSpec.of(y="air_temp"), {"colors": "red,blue,green,black"}, None),
    (PlotSpec.of(), {"colors": "red"}, "There are 2 lines; give as many colors and line styles, or none."),
    (PlotSpec.of(), {"normalise": True}, "Did you mean 'normalize'?"),
])
def test_mistakes_say_what_to_do(spec, options, message):
    if message is None:
        TimeSeriesPlotter().series(weather(), spec, options)
        return
    with pytest.raises(OptionError, match=message.replace("(", r"\(").replace(")", r"\)")):
        TimeSeriesPlotter().series(weather(), spec, options)


def test_no_time_axis():
    ds = xr.Dataset({"x": ("sample", [1.0, 2.0])}, coords={"sample": [0, 1]})
    with pytest.raises(OptionError, match="Found no time axis.*Name one with x=NAME"):
        TimeSeriesPlotter().series(ds)
    data = TimeSeriesPlotter().series(ds, PlotSpec.of(x="sample", y="x"))
    np.testing.assert_array_equal(data.lines[0].x, [0, 1])


@pytest.mark.parametrize("units, label", [
    (["degC", "degC"], "Value [degC]"),
    (["degC", "%"], "Values (mixed units)"),
    (["degC", None], "Values (some without a unit)"),
    (["degC", ""], "Values (some without a unit)"),
    ([None, None], "Values (no unit stated)"),
])
def test_a_shared_axis_shows_a_unit_only_when_every_variable_states_it(units, label):
    ds = weather()
    for name, unit in zip(("air_temp", "humidity"), units):
        ds[name].attrs = {} if unit is None else {"units": unit}
    assert TimeSeriesPlotter().series(ds, PlotSpec.of(y=["air_temp", "humidity"])).ylabel_left == label


def test_wind_direction_without_a_unit_does_not_share_the_unit_of_wind_speed():
    example = Path(__file__).resolve().parents[2] / "examples" / "data" / "weather-station.csv"
    ds = senselib.read(example)
    assert "units" not in ds["wind_dir"].attrs and ds["wind_speed"].attrs["units"] == "m s-1"
    data = TimeSeriesPlotter().series(ds, PlotSpec.of(y=["wind_speed", "wind_dir"]))
    assert data.ylabel_left == "Values (some without a unit)"
    assert [line.label for line in data.lines] == ["wind_speed [m s-1]", "wind_dir"]
    if importlib.util.find_spec("matplotlib") is not None:
        axes = senselib.plot("time-series", ds, y=["wind_speed", "wind_dir"]).axes[0]
        assert axes.get_ylabel() == "Values (some without a unit)"
        assert [line.get_label() for line in axes.lines] == ["wind_speed [m s-1]", "wind_dir"]
        np.testing.assert_array_equal(axes.lines[1].get_ydata(), ds["wind_dir"].values)


def along_sample() -> xr.Dataset:
    """Air temperature over samples, with the times in t(sample), marked as time."""
    times = pd.date_range("2026-11-10", periods=3, freq="h").to_numpy()
    return xr.Dataset({"air_temp": ("sample", [4.0, 5.0, 6.0], {"units": "degC"}),
                       "depth": (("sample", "bin"), np.zeros((3, 2)))},
                      coords={"t": ("sample", times, {"standard_name": "time"})})


def test_a_time_coordinate_along_another_dimension_is_the_time_axis():
    ds = along_sample()
    data = TimeSeriesPlotter().series(ds)
    assert [line.name for line in data.lines] == ["air_temp"]
    np.testing.assert_array_equal(data.lines[0].x, ds["t"].values)
    np.testing.assert_array_equal(data.lines[0].y, [4.0, 5.0, 6.0])
    assert data.title == "air_temp over time (on 2026-11-10)"
    with pytest.raises(OptionError, match=r"'depth' has the dimensions \(sample, bin\); a time series needs one "
                                          r"value per 't', along 'sample'"):
        TimeSeriesPlotter().series(ds, PlotSpec.of(y="depth"))
    if importlib.util.find_spec("matplotlib") is not None:
        line = senselib.plot("time-series", ds, y="air_temp").axes[0].lines[0]
        np.testing.assert_array_equal(line.get_ydata(), [4.0, 5.0, 6.0])
        assert len(line.get_xdata()) == 3


def test_a_time_axis_needs_one_dimension():
    ds = along_sample().assign_coords(grid=(("sample", "bin"), np.zeros((3, 2)), {"standard_name": "time"}))
    assert TimeSeriesPlotter().series(ds, PlotSpec.of(y="air_temp")).lines[0].name == "air_temp"
    with pytest.raises(OptionError, match=r"'grid' has the dimensions \(sample, bin\); a time axis needs exactly "
                                          r"one. Choose another with x=NAME."):
        TimeSeriesPlotter().series(ds, PlotSpec.of(x="grid", y="air_temp"))


def test_two_dimensional_variable_is_refused():
    ds = weather().assign(profile=(("time", "bin"), np.zeros((4, 2))))
    with pytest.raises(OptionError, match=r"'profile' has the dimensions \(time, bin\)"):
        TimeSeriesPlotter().series(ds, PlotSpec.of(y="profile"))


def test_without_the_extra_drawing_says_how_to_install(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "matplotlib" else real(name, *a))
    with pytest.raises(DependencyError, match=r'pip install "senselib\[plot\]"'):
        TimeSeriesPlotter().plot(weather())
    assert [row["key"] for row in senselib.list_plotters()] == ["time-series"]


@needs_matplotlib
def test_the_figure_shows_the_series(tmp_path):
    target = tmp_path / "series.png"
    figure = senselib.plot("time-series", weather(), target, y=["air_temp", "humidity"], dual_axis=True)
    assert target.stat().st_size > 0
    left, right = figure.axes
    assert left.get_title() == "Multi-parameter time series (on 2026-11-10)"
    assert [line.get_label() for line in left.lines] == ["Air temperature [degree_C]"]
    assert [line.get_label() for line in right.lines] == ["humidity [%]"]
    np.testing.assert_array_equal(right.lines[0].get_ydata(), [80.0, 82.0, 85.0, 90.0])
    assert right.get_ylabel() == "humidity [%]"


@needs_matplotlib
def test_plotting_changes_no_global_state():
    import matplotlib
    import matplotlib.pyplot as plt

    before = dict(matplotlib.rcParams)
    figures = plt.get_fignums()
    senselib.plot("time-series", weather())
    assert dict(matplotlib.rcParams) == before
    assert plt.get_fignums() == figures
