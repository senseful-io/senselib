# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""SenseLib converts heterogeneous sensor data into standardized Level-1 datasets.

Importing ``senselib`` loads no plotting, units or netCDF library and no
plugin; each loads when a function needs it. The public names, and the
modules ``contracts`` and ``errors``, load on first use. ``dir(senselib)``
lists exactly these, and type checkers and editors see them through the
imports under ``TYPE_CHECKING``, which do not run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__, get_version

if TYPE_CHECKING:
    from . import contracts as contracts
    from . import errors as errors
    from .api.decorators import plotter as plotter
    from .api.decorators import reader as reader
    from .api.decorators import step as step
    from .api.decorators import writer as writer
    from .api.functions import list_all as list_all
    from .api.functions import list_plotters as list_plotters
    from .api.functions import list_readers as list_readers
    from .api.functions import list_steps as list_steps
    from .api.functions import list_writers as list_writers
    from .api.functions import load_plugin as load_plugin
    from .api.functions import plot as plot
    from .api.functions import read as read
    from .api.functions import write as write
    from .contracts import AxisRef as AxisRef
    from .contracts import Diagnostic as Diagnostic
    from .contracts import OptionSpec as OptionSpec
    from .contracts import Plotter as Plotter
    from .contracts import PlotSpec as PlotSpec
    from .contracts import Reader as Reader
    from .contracts import ReadResult as ReadResult
    from .contracts import SourceRef as SourceRef
    from .contracts import Writer as Writer
    from .contracts import WriteResult as WriteResult
    from .registry.plugins import Session as Session

_LAZY = {
    "read": "senselib.api.functions",
    "write": "senselib.api.functions",
    "plot": "senselib.api.functions",
    "load_plugin": "senselib.api.functions",
    "list_readers": "senselib.api.functions",
    "list_writers": "senselib.api.functions",
    "list_plotters": "senselib.api.functions",
    "list_steps": "senselib.api.functions",
    "list_all": "senselib.api.functions",
    "reader": "senselib.api.decorators",
    "writer": "senselib.api.decorators",
    "plotter": "senselib.api.decorators",
    "step": "senselib.api.decorators",
    "Reader": "senselib.contracts",
    "Writer": "senselib.contracts",
    "Plotter": "senselib.contracts",
    "ReadResult": "senselib.contracts",
    "WriteResult": "senselib.contracts",
    "SourceRef": "senselib.contracts",
    "OptionSpec": "senselib.contracts",
    "Diagnostic": "senselib.contracts",
    "PlotSpec": "senselib.contracts",
    "AxisRef": "senselib.contracts",
    "Session": "senselib.registry.plugins",
}

_MODULES = ("contracts", "errors")

__all__ = ["__version__", "get_version", *_LAZY]


def __getattr__(name: str) -> Any:
    if name in _LAZY or name in _MODULES:
        from importlib import import_module

        if name in _MODULES:
            return import_module(f"senselib.{name}")
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'senselib' has no attribute '{name}'")


def __dir__() -> list[str]:
    """The public names: those in ``__all__`` and the modules ``contracts`` and ``errors``."""
    return sorted([*__all__, *_MODULES])
