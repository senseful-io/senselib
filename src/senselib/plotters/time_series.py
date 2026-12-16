# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in time-series plotter: one or more variables against time.

The variables are named in the ``PlotSpec``; without names, every numeric
variable over time is drawn. The time axis comes from metadata: the
one-dimensional coordinate marked ``axis: T`` or ``standard_name: time``, or
else the dataset's only coordinate that holds times. It may lie along another
dimension, as ``t(sample)`` does; each variable must lie along the same one.
A y-axis shared by several variables shows a unit only when every one of them
states that unit. Variables with other units can go on a second y-axis. All
can be scaled to 0..1 to compare their course; a variable that does not
change is then drawn at 0, and its label says that it is constant, and at
what value.

``series()`` works out the lines, labels and title without drawing. ``plot()``
draws them, and needs the ``plot`` extra (matplotlib).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import OptionSpec, Plotter, PlotSpec
from ..errors import DependencyError, OptionError
from .common.axes import resolve, time_axis

# The colors lines get in turn, unless colors are given.
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']


@dataclass(frozen=True)
class Line:
    """One variable as it is drawn.

    Attributes
    ----------
    name : str
        The variable.
    label : str
        Its label in the legend.
    x, y : numpy.ndarray
        The times, and the values as drawn.
    axis : str
        ``"left"`` or ``"right"``.
    color, style : str
        The matplotlib color and line style.
    """

    name: str
    label: str
    x: np.ndarray
    y: np.ndarray
    axis: str
    color: str
    style: str


@dataclass(frozen=True)
class Series:
    """Everything a time-series plot shows, before it is drawn.

    Attributes
    ----------
    lines : tuple of Line
        The lines, left axis first.
    title, xlabel, ylabel_left : str
        The title and the axis labels.
    ylabel_right : str or None
        The label of the right axis; None when there is none.
    """

    lines: tuple[Line, ...]
    title: str
    xlabel: str
    ylabel_left: str
    ylabel_right: str | None


class TimeSeriesPlotter(Plotter):
    """Draws one or more variables against time.

    One variable, or several on one y-axis or on two; each can be scaled to
    0..1, with colors and line styles of one's choice.
    """

    key = "time-series"
    name = "Time series"
    options = (
        OptionSpec("dual_axis", bool, "Put variables with other units on a second y-axis.", False),
        OptionSpec("normalize", bool, "Scale each variable to 0..1, to compare their course.", False),
        OptionSpec("colors", str, "Line colors, comma-separated, for example 'red,blue'."),
        OptionSpec("line_styles", str, "Line styles, comma-separated, for example '-,--'."),
        OptionSpec("title", str, "The title. By default it names the variable and the dates."),
    )

    def series(self, dataset: Any, spec: PlotSpec | None = None,
               options: Mapping[str, Any] | None = None) -> Series:
        """Work out what the plot shows, without drawing it.

        Parameters
        ----------
        dataset : xarray.Dataset
            The data.
        spec : PlotSpec, optional
            The time axis and the variables on each y-axis.
        options : mapping, optional
            The options in ``TimeSeriesPlotter.options``.

        Returns
        -------
        Series
            The lines, the title and the axis labels.

        Raises
        ------
        OptionError
            If a variable is not in the dataset or has more than one value per
            time, if no variable changes over time, if there are fewer colors
            or line styles than lines, or if an option is unknown.
        """
        options = self.check_options(options)
        spec = spec or PlotSpec()
        time_name = time_axis(dataset, spec.x)
        if dataset[time_name].ndim != 1:
            raise OptionError(f"'{time_name}' has the dimensions ({', '.join(map(str, dataset[time_name].dims))}); "
                              "a time axis needs exactly one. Choose another with x=NAME.")
        left, right = _variables(dataset, spec, time_name)
        if options["dual_axis"] and not right:
            left, right = _by_units(dataset, left)
        names = left + right
        colors, styles = _looks(options, len(names))

        normalize = options["normalize"]
        times = dataset[time_name].values
        lines = tuple(_line(dataset, name, times, "left" if i < len(left) else "right", colors[i], styles[i],
                            normalize) for i, name in enumerate(names))
        return Series(
            lines=lines,
            title=options.get("title") or spec.title or _title(dataset, time_name, names),
            xlabel=_label(dataset, time_name, False) if "long_name" in dataset[time_name].attrs else "Time",
            ylabel_left=_axis_label(dataset, left, normalize),
            ylabel_right=_axis_label(dataset, right, normalize) if right else None,
        )

    def plot(self, dataset: Any, spec: PlotSpec | None = None, target: Path | None = None,
             options: Mapping[str, Any] | None = None) -> Any:
        """Draw the time series.

        Mistakes in the spec or the options are reported first, whether
        matplotlib is installed or not.

        Parameters
        ----------
        dataset : xarray.Dataset
            The data.
        spec : PlotSpec, optional
            The time axis and the variables on each y-axis.
        target : Path, optional
            Where to save the figure; the format follows the extension.
        options : mapping, optional
            The options in ``TimeSeriesPlotter.options``.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.

        Raises
        ------
        OptionError
            As ``series()`` does.
        DependencyError
            If matplotlib is not installed.
        """
        data = self.series(dataset, spec, options)
        if importlib.util.find_spec("matplotlib") is None:
            raise DependencyError('Plotting needs matplotlib. Install it with: pip install "senselib[plot]"')

        # A figure of its own, not one of pyplot's: no global state, no change of style.
        from matplotlib.figure import Figure

        figure = Figure(figsize=(12, 6))
        left_axes = figure.add_subplot()
        right_axes = left_axes.twinx() if data.ylabel_right is not None else None
        drawn = []
        for line in data.lines:
            axes = left_axes if line.axis == "left" else right_axes
            drawn.extend(axes.plot(line.x, line.y, color=line.color, linestyle=line.style,
                                   linewidth=1.5, label=line.label))
        left_axes.set_title(data.title)
        left_axes.set_xlabel(data.xlabel)
        left_axes.set_ylabel(data.ylabel_left)
        if right_axes is not None:
            right_axes.set_ylabel(data.ylabel_right)
        # One legend for the lines of both axes.
        if len(drawn) > 1:
            left_axes.legend(drawn, [line.get_label() for line in drawn], loc='best', framealpha=0.9)
        figure.autofmt_xdate()
        figure.tight_layout()
        if target is not None:
            figure.savefig(target)
        return figure


def _variables(dataset: Any, spec: PlotSpec, time_name: str) -> tuple[list[str], list[str]]:
    """The variables for the left and the right y-axis, each checked to have one value per time.

    Without any named, the left axis gets every numeric variable over time.
    """
    left = [name for ref in spec.y for name in resolve(dataset, ref)]
    right = [name for ref in spec.y_right for name in resolve(dataset, ref)]
    if not left and not right:
        left = _variables_over(dataset, time_name)
        if not left:
            raise OptionError(f"No variable in the dataset changes over '{time_name}'. "
                              "Name the variables to draw with y=NAME.")
    along = dataset[time_name].dims
    for name in left + right:
        if dataset[name].dims != along:
            beside = "" if along == (time_name,) else f", along '{along[0]}'"
            raise OptionError(f"'{name}' has the dimensions ({', '.join(map(str, dataset[name].dims))}); "
                              f"a time series needs one value per '{time_name}'{beside}. Select one first, "
                              "or choose another variable.")
    return left, right


def _variables_over(dataset: Any, time_name: str) -> list[str]:
    """Numeric variables with one value per time, along the time axis's dimension, in the dataset's order."""
    along = dataset[time_name].dims
    return [str(name) for name, var in dataset.data_vars.items()
            if var.dims == along and np.issubdtype(var.dtype, np.number)]


def _by_units(dataset: Any, names: list[str]) -> tuple[list[str], list[str]]:
    """The variables of the first unit on the left, of the second on the right, of any other on the left.

    Units are compared as text, so a number given as units groups with the same number written as text.
    """
    by_unit: dict[str | None, list[str]] = {}
    for name in names:
        by_unit.setdefault(_as_text(dataset[name].attrs.get('units', 'unknown')), []).append(name)
    groups = list(by_unit.values())
    left = groups[0] if groups else []
    right = groups[1] if len(groups) > 1 else []
    for group in groups[2:]:
        left.extend(group)
    return left, right


def _looks(options: Mapping[str, Any], count: int) -> tuple[list[str], list[str]]:
    """A color and a line style for each of ``count`` lines: as given, or the defaults."""
    colors = _split(options.get("colors")) or [COLORS[i % len(COLORS)] for i in range(count)]
    styles = _split(options.get("line_styles")) or ['-'] * count
    if len(colors) < count or len(styles) < count:
        raise OptionError(f"There are {count} lines; give as many colors and line styles, or none.")
    return colors, styles


def _line(dataset: Any, name: str, times: np.ndarray, axis: str, color: str, style: str, normalize: bool) -> Line:
    """One variable as a line; when normalized, scaled to 0..1, or at 0 with its value in the label if constant."""
    values = np.asarray(dataset[name].values)
    label = _label(dataset, name, normalize)
    if normalize:
        values, constant = _normalized(values)
        if constant is not None:
            label = _label(dataset, name, False, constant=constant)
    return Line(name, label, times, values, axis, color, style)


def _normalized(values: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Values scaled to 0..1, in floating point; missing values stay missing.

    A series that does not change becomes 0, and its value is returned too.
    """
    values = values.astype(float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values, None
    low, high = finite.min(), finite.max()
    if high == low:
        return np.where(np.isfinite(values), 0.0, values), float(low)
    return (values - low) / (high - low), None


def _label(dataset: Any, name: str, normalize: bool, constant: float | None = None) -> str:
    """A variable's label: its long name as text, with its unit, "(normalized)", or its constant value."""
    attrs = dataset[name].attrs
    label = str(attrs.get('long_name', name))
    if constant is not None:
        units = _as_text(attrs.get('units'))
        return f"{label} (constant: {constant:g}{' ' + units if units else ''})"
    if normalize:
        label += " (normalized)"
    elif 'units' in attrs:
        label += f" [{attrs['units']}]"
    return label


def _axis_label(dataset: Any, names: list[str], normalize: bool) -> str:
    """A y-axis label: the one variable's label, or for several the unit they all state.

    A unit is shown only when every variable on the axis states it. Otherwise
    the label says whether the units differ or are missing for some or all,
    and each line's label in the legend keeps its own unit.
    """
    if normalize:
        return 'Normalized values'
    if len(names) == 1:
        return _label(dataset, names[0], False)
    units = [_as_text(dataset[name].attrs.get('units')) or "" for name in names]
    stated = set(units) - {""}
    if not stated:
        return "Values (no unit stated)"
    if "" in units:
        return "Values (some without a unit)"
    if len(stated) == 1:
        return f"Value [{units[0]}]"
    return "Values (mixed units)"


def _as_text(value: Any) -> str | None:
    """An attribute's value as text, such as a number given as units; None stays None."""
    return None if value is None else str(value)


def _title(dataset: Any, time_name: str, names: list[str]) -> str:
    """The default title: what is drawn, and the day or the days it covers."""
    times = dataset[time_name].values
    if np.issubdtype(times.dtype, np.datetime64) and times.size:
        first = np.min(times).astype('datetime64[D]')
        last = np.max(times).astype('datetime64[D]')
        days = f" (on {first})" if first == last else f" ({first} to {last})"
    else:
        days = ""
    if len(names) == 1:
        return f"{dataset[names[0]].attrs.get('long_name', names[0])} over time{days}"
    return f"Multi-parameter time series{days}"


def _split(text: str | None) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()] if text else []


__all__ = ["TimeSeriesPlotter", "Series", "Line"]
