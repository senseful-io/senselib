# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Contracts for plugins: what a plugin implements, and the results it returns.

Most plugins are a function with a decorator (see ``senselib.api.decorators``), which
wraps it into one of these classes. Developers who need more implement a class
directly and mark it with the bare decorator.

Every contract class declares ``plugin_api``. It changes only when a contract
breaks, and the registry refuses plugins that declare a version it does not
support, with the status ``incompatible``.
"""

from __future__ import annotations

import difflib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Mapping

if TYPE_CHECKING:
    import xarray as xr

PLUGIN_API = "1"


@dataclass(frozen=True)
class Diagnostic:
    """Something worth telling the user, without stopping the work.

    ``message`` says what happened and, where it can, what to do about it.
    ``subject`` names what it is about, such as ``reader:my-logger``.
    """

    level: str
    message: str
    subject: str = ""
    code: str = ""

    def __str__(self) -> str:
        return f"{self.subject}: {self.message}" if self.subject else self.message


@dataclass(frozen=True)
class OptionSpec:
    """An option a plugin accepts: shown in listings and checked before use.

    Values from the command line arrive as text and are converted to ``type``.
    """

    name: str
    type: type = str
    help: str = ""
    default: Any = None

    def convert(self, value: Any) -> Any:
        if value is None or isinstance(value, self.type):
            return value
        if self.type is bool and isinstance(value, str):
            if value.strip().lower() in ("1", "true", "yes", "on"):
                return True
            if value.strip().lower() in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"'{value}' is not yes or no")
        return self.type(value)


@dataclass(frozen=True)
class SourceRef:
    """The file a reader reads."""

    path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True)
class ActivityRecord:
    """Something a plugin did. Records stay empty until provenance arrives (0.2)."""

    type: str
    handler: str = ""
    changes_values: bool = False
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ReadResult:
    """What a reader returns.

    ``mappings`` are the reader's own names, ``{parameter: [names in the file]}``,
    which the mapping stage applies before the default mappings. ``source_metadata``
    holds what the file says about itself (``raw_header``, ``raw_metadata_blocks``,
    ``raw_metadata_variables``). ``processed`` is true when the reader already ran
    a pipeline of its own, so that none runs again.
    """

    dataset: "xr.Dataset"
    mappings: Mapping[str, list] = field(default_factory=dict)
    source_metadata: Mapping[str, Any] = field(default_factory=dict)
    activities: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    processed: bool = False


@dataclass
class WriteResult:
    """What a writer returns: where it wrote, and what the format could not carry."""

    target: Path
    losses: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)


@dataclass(frozen=True)
class AxisRef:
    """One axis of a plot, by exactly one of: a variable's name, a quantity, a channel.

    ``AxisRef.parse("cf:air_temperature")`` gives a quantity,
    ``"channel:t090C"`` a channel, anything else a name. The built-in plots
    find variables by name and refuse a quantity or a channel.
    """

    name: str | None = None
    quantity: str | None = None
    channel_id: str | None = None

    def __post_init__(self) -> None:
        if sum(value is not None for value in (self.name, self.quantity, self.channel_id)) != 1:
            raise ValueError("An AxisRef names exactly one of: name, quantity, channel_id.")

    @classmethod
    def parse(cls, text: "str | AxisRef") -> "AxisRef":
        if isinstance(text, AxisRef):
            return text
        prefix, _, rest = str(text).partition(":")
        if rest and prefix == "channel":
            return cls(channel_id=rest)
        if rest and prefix in ("cf", "quantity"):
            return cls(quantity=rest)
        return cls(name=str(text))


@dataclass(frozen=True)
class PlotSpec:
    """What a plot draws: its axes, by reference, and the title.

    ``y_right`` puts variables on a second y-axis. ``positive`` says which way
    a vertical axis points, ``"up"`` or ``"down"``; plots do not infer it
    from a name.
    """

    x: AxisRef | None = None
    y: tuple = ()
    y_right: tuple = ()
    positive: str | None = None
    title: str | None = None

    @classmethod
    def of(cls, x: Any = None, y: Any = None, y_right: Any = None, **fields: Any) -> "PlotSpec":
        """A spec from names, as ``PlotSpec.of(y=["temperature", "humidity"])``."""

        def refs(value: Any) -> tuple:
            if value is None:
                return ()
            if isinstance(value, (str, AxisRef)):
                value = [value]
            return tuple(AxisRef.parse(item) for item in value)

        return cls(x=AxisRef.parse(x) if x is not None else None, y=refs(y), y_right=refs(y_right), **fields)


class _Plugin(ABC):
    plugin_api: ClassVar[str] = PLUGIN_API
    key: ClassVar[str] = ""
    name: ClassVar[str] = ""
    options: ClassVar[tuple] = ()

    @classmethod
    def check_options(cls, options: Mapping[str, Any] | None) -> dict:
        """The options converted to their types. Unknown ones raise OptionError."""
        from .errors import OptionError

        known = {spec.name: spec for spec in cls.options}
        checked = {spec.name: spec.default for spec in cls.options if spec.default is not None}
        for name, value in (options or {}).items():
            spec = known.get(name)
            if spec is None:
                kind = cls.__name__
                message = f"The option '{name}' is not known to {cls.key or kind}."
                close = difflib.get_close_matches(name, list(known), n=1)
                if close:
                    message += f" Did you mean '{close[0]}'?"
                message += (f" Its options are: {', '.join(known)}." if known else " It takes no options.")
                raise OptionError(message)
            try:
                checked[name] = spec.convert(value)
            except (TypeError, ValueError) as exc:
                raise OptionError(f"The option '{name}' needs a {spec.type.__name__}: {exc}.") from exc
        return checked


class Reader(_Plugin):
    """Decodes one file format into a dataset with the file's own names.

    A reader does not run a pipeline, assign standard names or derive values.
    """

    extensions: ClassVar[tuple] = ()

    @classmethod
    def sniff(cls, path: Path, head: bytes) -> float | None:
        """Confidence in 0..1 that this reader can read the file, or None. Must not parse the whole file."""
        return None

    @abstractmethod
    def read(self, source: SourceRef, options: Mapping[str, Any] | None = None) -> ReadResult:
        """Read ``source`` and return a ReadResult."""


class Writer(_Plugin):
    """Writes a dataset to one file format. Does not change values or names."""

    extension: ClassVar[str | None] = None

    @abstractmethod
    def write(self, dataset: "xr.Dataset", target: Path, options: Mapping[str, Any] | None = None) -> WriteResult:
        """Write ``dataset`` to ``target`` and return a WriteResult."""


class Plotter(_Plugin):
    """Draws a dataset. Returns the figure, or saves it when a target is given.

    Axes come only from the ``PlotSpec`` and the dataset's metadata. Drawing
    must change no global state, such as matplotlib's style.
    """

    @abstractmethod
    def plot(self, dataset: "xr.Dataset", spec: PlotSpec | None = None, target: Path | None = None,
             options: Mapping[str, Any] | None = None) -> Any:
        """Draw ``dataset``; ``spec`` names the axes."""


__all__ = [
    "PLUGIN_API",
    "Diagnostic",
    "OptionSpec",
    "SourceRef",
    "ActivityRecord",
    "ReadResult",
    "WriteResult",
    "AxisRef",
    "PlotSpec",
    "Reader",
    "Writer",
    "Plotter",
]
