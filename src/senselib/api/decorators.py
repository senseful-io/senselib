# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""One decorator per kind of plugin: ``@reader``, ``@writer``, ``@plotter`` and ``@step``.

With arguments, a decorator goes on a function and wraps it into the class of
its kind, so there is one interface. Bare, it goes on a class that implements
the contract in ``senselib.contracts`` and takes its key from the class.
Either way, the decorator only records the plugin; a session finds it through
an installed package's entry point in ``senselib.plugins``, a file given with
``--plugin``, or code run in the same process.

The decorated function or class is returned unchanged, so it can still be
called directly. The wrapping class is attached as ``__senselib_plugin__``.
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ..contracts import Diagnostic, OptionSpec, Plotter, Reader, ReadResult, Writer, WriteResult
from ..errors import PluginError
from ..registry.plugins import declare

KINDS = {"reader": Reader, "writer": Writer, "plotter": Plotter}
METHODS = {
    "reader": "read(self, source, options=None)",
    "writer": "write(self, dataset, target, options=None)",
    "plotter": "plot(self, dataset, spec=None, target=None, options=None)",
    "step": "process(self, context)",
}
INPUTS = {"reader": "(path)", "writer": "(dataset, path)", "plotter": "(dataset)", "step": "(dataset)"}
ATTRIBUTE = "__senselib_plugin__"


def reader(key: Any = None, /, *, extensions: Iterable[str] = (), names: Mapping[str, Any] | None = None,
           units: Mapping[str, str] | None = None, name: str | None = None) -> Any:
    """Mark a function that reads a file, or a ``Reader`` class.

    The function takes the file's path, and any further keyword arguments
    with defaults become options (``--reader-arg NAME=VALUE``). It returns a
    pandas DataFrame or an xarray Dataset with the file's own names.
    ``names`` maps parameters to the file's names, as in
    ``{"temperature": ["T1"]}``, and ``units`` gives units the file does not
    state, as in ``{"T1": "deg C"}``.
    """
    if isinstance(key, type):
        return _register_class("reader", key)
    _check_key("reader", key)

    def decorate(func: Callable) -> Callable:
        _check_function("reader", key, func, 1)
        return _register_function("reader", key, func, function_reader(
            func, key, extensions=extensions, names=names, units=units, name=name))

    return decorate


def writer(key: Any = None, /, *, extensions: Iterable[str] = (), name: str | None = None) -> Any:
    """Mark a function that writes a dataset to a file, or a ``Writer`` class.

    The function takes ``(dataset, path)``; further keyword arguments with
    defaults become options. The first extension is the one the writer is
    chosen by.
    """
    if isinstance(key, type):
        return _register_class("writer", key)
    _check_key("writer", key)

    def decorate(func: Callable) -> Callable:
        _check_function("writer", key, func, 2)
        return _register_function("writer", key, func, function_writer(func, key, extensions=extensions, name=name))

    return decorate


def plotter(key: Any = None, /, *, name: str | None = None) -> Any:
    """Mark a function that draws a dataset and returns the figure, or a ``Plotter`` class."""
    if isinstance(key, type):
        return _register_class("plotter", key)
    _check_key("plotter", key)

    def decorate(func: Callable) -> Callable:
        _check_function("plotter", key, func, 1)
        return _register_function("plotter", key, func, function_plotter(func, key, name=name))

    return decorate


def step(key: Any = None, /) -> Any:
    """Mark a function that takes a dataset and returns one, or a pipeline ``Stage`` class.

    A step runs only when a pipeline names it, for example with
    ``--pipeline-apply-stages``; its options come from the stage's
    configuration.
    """
    if isinstance(key, type):
        return _register_class("step", key)
    _check_key("step", key)

    def decorate(func: Callable) -> Callable:
        _check_function("step", key, func, 1)
        return _register_function("step", key, func, function_step(func, key))

    return decorate


# --- wrapping functions --------------------------------------------------------


def function_reader(func: Callable, key: str, *, extensions: Iterable[str] = (),
                    names: Mapping[str, Any] | None = None, units: Mapping[str, str] | None = None,
                    name: str | None = None) -> type[Reader]:
    """A ``Reader`` class that calls ``func(path, **options)``."""
    specs, open_options = _option_specs(func, 1)
    mappings = _check_names(key, names)
    given_units = dict(units or {})
    label = _label("reader", key)

    def read(self, source, options=None):
        options = _options(type(self), options, open_options)
        dataset = as_dataset(func(source.path, **options), f"{label}: {func.__name__}")
        diagnostics = [Diagnostic("warning", text, subject=f"reader:{key}") for text in _name_notes(mappings)]
        if given_units:
            dataset = dataset.copy()
            for variable, unit in given_units.items():
                if variable in dataset.variables:
                    dataset[variable].attrs.setdefault("units", unit)
                else:
                    diagnostics.append(Diagnostic(
                        "warning", f"units are given for '{variable}', which {func.__name__} did not return.",
                        subject=f"reader:{key}"))
        return ReadResult(dataset=dataset, mappings=mappings, diagnostics=diagnostics)

    return _make_class(Reader, func, key, name, specs, {
        "extensions": tuple(extensions), "read": read})


def function_writer(func: Callable, key: str, *, extensions: Iterable[str] = (),
                    name: str | None = None) -> type[Writer]:
    """A ``Writer`` class that calls ``func(dataset, path, **options)``."""
    from pathlib import Path

    specs, open_options = _option_specs(func, 2)
    extensions = tuple(extensions)

    def write(self, dataset, target, options=None):
        options = _options(type(self), options, open_options)
        result = func(dataset, Path(target), **options)
        return result if isinstance(result, WriteResult) else WriteResult(target=Path(target))

    return _make_class(Writer, func, key, name, specs, {
        "extension": extensions[0] if extensions else None, "extensions": extensions, "write": write})


def function_plotter(func: Callable, key: str, *, name: str | None = None) -> type[Plotter]:
    """A ``Plotter`` class that calls ``func(dataset, **options)`` and saves the figure if asked."""
    specs, open_options = _option_specs(func, 1)

    def plot(self, dataset, spec=None, target=None, options=None):
        options = _options(type(self), options, open_options)
        figure = func(dataset, **options)
        if target is not None:
            save = getattr(figure, "savefig", None) or getattr(getattr(figure, "figure", None), "savefig", None)
            if save is None:
                raise PluginError(f"{_label('plotter', key)}: {func.__name__} returned no figure that can be "
                                  "saved. Return a matplotlib figure.")
            save(target)
        return figure

    return _make_class(Plotter, func, key, name, specs, {"plot": plot})


def function_step(func: Callable, key: str) -> type:
    """A pipeline ``Stage`` class that calls ``func(dataset, **config)``.

    Its configuration is checked like a plugin's options: a key the function
    does not take raises OptionError, unless it takes ``**kwargs``.
    """
    from ..pipeline.base import Stage, StageContext

    specs, open_options = _option_specs(func, 1)
    known = {spec.name for spec in specs}
    owner = f"the step '{key}'"

    class FunctionStep(Stage):
        def __init__(self, **kwargs: Any) -> None:
            self._config: dict = {}

        def name(self) -> str:
            return key

        def configure(self, config: dict) -> None:
            self._config = _check_config({k: v for k, v in config.items() if k in known or not open_options},
                                         specs, owner)
            if open_options:
                self._config.update({k: v for k, v in config.items() if k not in known})

        def process(self, context):
            dataset = as_dataset(func(context.dataset, **self._config), f"{_label('step', key)}: {func.__name__}")
            return StageContext(dataset=dataset, metadata=context.metadata)

    FunctionStep.__name__ = FunctionStep.__qualname__ = _class_name(func)
    FunctionStep.__module__ = func.__module__
    FunctionStep.__doc__ = func.__doc__
    FunctionStep.options = tuple(specs)
    return FunctionStep


def as_dataset(value: Any, label: str) -> Any:
    """A Dataset from what a plugin function returned: a Dataset, DataArray or DataFrame.

    A table's time index becomes the dimension ``time``, in UTC when the
    index states a zone; an unnamed row index becomes ``sample``, and column
    labels become strings. When two fields of the table would get the same
    name, such as the time index and a column ``time``, PluginError names both
    before anything is renamed.
    """
    import pandas as pd
    import xarray as xr

    if isinstance(value, xr.Dataset):
        return value
    if isinstance(value, xr.DataArray):
        return value.to_dataset(name=str(value.name or "value"))
    if isinstance(value, pd.Series):
        value = value.to_frame(name=str(value.name or "value"))
    if isinstance(value, pd.DataFrame):
        index_names, column_names = _table_names(value, label)
        table = value.copy()
        table.columns = column_names
        time_attrs: dict[str, str] = {}
        if isinstance(table.index, pd.DatetimeIndex):
            original = table.index.name
            if table.index.tz is not None:
                table.index = table.index.tz_convert("UTC").tz_localize(None)
                time_attrs["time_zone"] = "UTC, from the zone stated in the file"
            if original and original != "time":
                time_attrs["original_name"] = str(original)
        table.index.names = index_names
        dataset = xr.Dataset.from_dataframe(table)
        if "time" in dataset.coords:
            dataset["time"].attrs.update(time_attrs)
        return dataset
    raise PluginError(f"{label} returned {type(value).__name__}. Return a pandas DataFrame or an xarray Dataset.")


# --- helpers -------------------------------------------------------------------


def _label(kind: str, key: Any) -> str:
    return f"{kind.capitalize()} '{key}'"


def _table_names(table: Any, label: str) -> tuple[list[str], list[str]]:
    """The names a table's index levels and columns get in the Dataset.

    Raises PluginError, naming both fields, when two of them would get the same name.
    """
    import pandas as pd

    index = table.index
    if isinstance(index, pd.MultiIndex):
        levels = [("index", f"the index level {name!r}" if name is not None else f"the unnamed index level {n}",
                   str(name) if name is not None else f"level_{n}") for n, name in enumerate(index.names)]
    elif isinstance(index, pd.DatetimeIndex):
        levels = [("index", "the time index" if index.name is None else f"the time index {index.name!r}", "time")]
    elif index.name is not None:
        levels = [("index", f"the index {index.name!r}", str(index.name))]
    elif isinstance(index, pd.RangeIndex):
        levels = [("index", "the unnamed row index", "sample")]
    else:
        levels = [("index", "the unnamed index", "index")]
    columns = [("column", f"the column {column!r}", str(column)) for column in table.columns]
    seen: dict[str, tuple[str, str]] = {}
    for kind, field, name in levels + columns:
        if name in seen:
            first_kind, first = seen[name]
            if first_kind != kind:
                advice = f"Rename {field} before returning the table."
            else:
                each = "column" if kind == "column" else "index level"
                advice = f"Give each {each} its own name before returning the table."
            both = f"{field} appears twice" if first == field else f"{first} and {field} would both become {name!r}"
            raise PluginError(f"{label} returned a DataFrame in which {both}. {advice}")
        seen[name] = (kind, field)
    return [name for _, _, name in levels], [name for _, _, name in columns]


def _check_key(kind: str, key: Any) -> None:
    if callable(key):
        extensions = ', extensions=[".xyz"]' if kind in ("reader", "writer") else ""
        raise PluginError(
            f"@{kind} on {getattr(key, '__name__', key)} needs a key, for example "
            f"@{kind}(\"my-format\"{extensions}).")
    if not isinstance(key, str) or not key.strip():
        raise PluginError(f"@{kind} needs a key as its first argument, a short name such as \"my-format\".")


def _check_function(kind: str, key: str, func: Callable, inputs: int) -> None:
    if isinstance(func, type):
        raise PluginError(f"{_label(kind, key)}: put @{kind} without arguments on a class; "
                          f"the class gives its key itself (key = \"{key}\").")
    if not callable(func):
        raise PluginError(f"{_label(kind, key)}: @{kind}(...) goes on a function.")
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return
    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    takes_rest = any(p.kind is p.VAR_POSITIONAL for p in parameters)
    required_after = [p for p in positional[inputs:] if p.default is p.empty]
    required_keywords = [p for p in parameters if p.kind is p.KEYWORD_ONLY and p.default is p.empty]
    if (len(positional) < inputs and not takes_rest) or required_after or required_keywords:
        raise PluginError(f"{_label(kind, key)}: {func.__name__} should take {INPUTS[kind]}"
                          + (", and give further arguments a default." if required_after or required_keywords
                             else "."))


def _option_specs(func: Callable, inputs: int) -> tuple[list[OptionSpec], bool]:
    """Options from the function's parameters after its inputs, and whether it takes ``**kwargs``."""
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return [], True
    specs = []
    open_options = False
    for parameter in parameters[inputs:]:
        if parameter.kind is parameter.VAR_KEYWORD:
            open_options = True
        elif parameter.kind is parameter.VAR_POSITIONAL:
            continue
        else:
            default = parameter.default
            kind = type(default) if default not in (None, parameter.empty) else str
            if parameter.annotation in (bool, int, float, str):
                kind = parameter.annotation
            specs.append(OptionSpec(parameter.name, kind, "", None if default is parameter.empty else default))
    return specs, open_options


def _check_config(config: Mapping[str, Any], specs: list[OptionSpec], owner: str) -> dict:
    """A step's configuration checked like a plugin's options, with the same messages.

    Steps are pipeline stages, not plugin classes, so they lack ``check_options``.
    """
    from ..errors import OptionError

    known = {spec.name: spec for spec in specs}
    checked = {spec.name: spec.default for spec in specs if spec.default is not None}
    for name, value in config.items():
        spec = known.get(name)
        if spec is None:
            message = f"The option '{name}' is not known to {owner}."
            close = difflib.get_close_matches(name, list(known), n=1)
            if close:
                message += f" The closest match is '{close[0]}'."
            message += f" Its options are: {', '.join(known)}." if known else " It takes no options."
            raise OptionError(message)
        try:
            checked[name] = spec.convert(value)
        except (TypeError, ValueError) as exc:
            raise OptionError(f"The option '{name}' needs a {spec.type.__name__}: {exc}.") from exc
    return checked


def _options(cls: type, options: Mapping[str, Any] | None, open_options: bool) -> dict:
    if not open_options:
        return cls.check_options(options)
    known = {spec.name for spec in cls.options}
    checked = cls.check_options({k: v for k, v in (options or {}).items() if k in known})
    checked.update({k: v for k, v in (options or {}).items() if k not in known})
    return checked


def _check_names(key: str, names: Mapping[str, Any] | None) -> dict[str, list[str]]:
    mappings: dict[str, list[str]] = {}
    for parameter, found in (names or {}).items():
        if isinstance(found, str):
            found = [found]
        if not isinstance(found, (list, tuple)) or not all(isinstance(item, str) for item in found):
            raise PluginError(f"{_label('reader', key)}: names should map each parameter to the file's names, "
                              f"for example names={{\"temperature\": [\"T1\"]}}; '{parameter}' does not.")
        mappings[str(parameter)] = list(found)
    return mappings


def _name_notes(mappings: Mapping[str, list]) -> list[str]:
    """A note for each parameter that is close to a known one but not the same, as a typo would be."""
    if not mappings:
        return []
    from ..pipeline.defaults import table

    known = set(table("pipeline/mapping/mappings_default.json"))
    known |= set(table("pipeline/metadata_enrichment/parameters_metadata.json"))
    notes = []
    for parameter in mappings:
        if parameter in known:
            continue
        close = difflib.get_close_matches(parameter, sorted(known), n=1, cutoff=0.85)
        if close:
            notes.append(f"SenseLib does not know the parameter '{parameter}'; the closest match "
                         f"is '{close[0]}'. It is kept as written.")
    return notes


def _class_name(func: Callable) -> str:
    return "".join(part.capitalize() for part in func.__name__.split("_")) or "Plugin"


def _make_class(base: type, func: Callable, key: str, name: str | None, specs: list[OptionSpec],
                members: dict) -> type:
    namespace = {
        "key": key,
        "name": name or key,
        "options": tuple(specs),
        "__module__": func.__module__,
        "__doc__": func.__doc__,
        "__qualname__": _class_name(func),
        "function": staticmethod(func),
        **members,
    }
    return type(_class_name(func), (base,), namespace)


def _register_function(kind: str, key: str, func: Callable, cls: type) -> Callable:
    try:
        setattr(func, ATTRIBUTE, cls)
    except (AttributeError, TypeError):
        pass
    declare(kind, key, cls, module=func.__module__)
    return func


def _register_class(kind: str, cls: type) -> type:
    key = getattr(cls, "key", "") if not callable(getattr(cls, "key", None)) else ""
    if not key and kind == "step":
        key = _step_key(cls)
    if not isinstance(key, str) or not key:
        raise PluginError(f"{kind.capitalize()} class {cls.__name__} needs a key: add key = \"my-format\" "
                          f"to the class, or write @{kind}(\"my-format\") on a function instead.")
    method = METHODS[kind].split("(")[0]
    implementation = getattr(cls, method, None)
    if implementation is None or getattr(implementation, "__isabstractmethod__", False):
        raise PluginError(f"{_label(kind, key)}: the class {cls.__name__} needs a method {METHODS[kind]}.")
    if kind == "step":
        from ..pipeline.base import Stage

        if not issubclass(cls, Stage):
            raise PluginError(f"{_label(kind, key)}: the class {cls.__name__} should subclass "
                              "senselib.pipeline.Stage, or put @step(\"key\") on a function instead.")
    elif not issubclass(cls, KINDS[kind]):
        raise PluginError(f"{_label(kind, key)}: the class {cls.__name__} should subclass "
                          f"senselib.{KINDS[kind].__name__}, or put @{kind}(\"key\") on a function instead.")
    declare(kind, key, cls, module=cls.__module__)
    return cls


def _step_key(cls: type) -> str:
    """A stage class names itself through ``name()``; try it on an instance."""
    try:
        return str(cls().name())
    except Exception:  # noqa: BLE001 - a stage that cannot be built here gets the message about its key
        return ""


__all__ = ["reader", "writer", "plotter", "step", "as_dataset",
           "function_reader", "function_writer", "function_plotter", "function_step"]
