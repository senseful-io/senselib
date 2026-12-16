# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""What a pipeline takes from the application that runs it.

SenseLib's own values are the defaults: its presets, its tables, its name in
processing metadata, and handler plugins from the default plugin session. An
application with its own, such as a domain package, sets them once with
``configure()``; every pipeline in the process then uses them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Dict, Mapping, Tuple

HandlerPlugins = Callable[[str, type], Dict[str, type]]


def session_handler_plugins(kind: str, base_class: type) -> Dict[str, type]:
    """Handler plugins of ``kind`` in the default session that implement ``base_class``."""
    from ..registry.plugins import default_session

    found: Dict[str, type] = {}
    for entry in default_session().registry(kind).entries():
        obj = entry.obj
        if entry.status == "ok" and isinstance(obj, type) and issubclass(obj, base_class):
            found[entry.key] = obj
    return found


def _senselib_version() -> str:
    from .._version import get_version

    return get_version()


@dataclass(frozen=True)
class PipelineDefaults:
    """Where presets, tables and handlers come from, and how the processor names itself.

    ``preset_package`` holds the pipeline presets as ``<name>.json``.
    ``knowledge_package`` holds the tables the handlers read, under ``pipeline/<stage>/``.
    ``handler_plugins(kind, base_class)`` returns installed handler plugins as ``{name: class}``.
    ``extra_handlers`` maps a stage name to the application's own handlers,
    ``{name: class or "module:Class"}`` in the order they run; a stage treats
    them like its built-in ones.
    ``processor_name``, ``processor_version`` and ``raw_metadata_schema`` go into the
    output's processing metadata; ``raw_prefixes`` are attribute prefixes that readers
    use for source metadata; ``record_hostname`` adds the machine's name.
    """

    preset_package: str = "senselib.resources.presets"
    knowledge_package: str = "senselib.resources"
    handler_plugins: HandlerPlugins = session_handler_plugins
    extra_handlers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    processor_name: str = "SenseLib"
    processor_version: Callable[[], str] = _senselib_version
    raw_metadata_schema: str = "senselib/raw-opaque-1.0"
    raw_prefixes: Tuple[str, ...] = ()
    record_hostname: bool = False


_current = PipelineDefaults()


def defaults() -> PipelineDefaults:
    """The defaults in effect in this process."""
    return _current


def configure(**changes) -> PipelineDefaults:
    """Change some defaults for this process. Returns the previous ones, for ``use``."""
    return use(replace(_current, **changes))


def use(new: PipelineDefaults) -> PipelineDefaults:
    """Put a complete set of defaults in effect. Returns the previous ones."""
    global _current
    previous, _current = _current, new
    return previous


def table(path: str) -> Any:
    """A table from the knowledge package in effect, by its path, such as
    ``pipeline/unit_handling/unit_aliases.json``. A table that the package does
    not have reads as empty. Each call returns its own copy."""
    return copy.deepcopy(_load_table(_current.knowledge_package, path))


@lru_cache(maxsize=64)
def _load_table(package: str, path: str) -> Any:
    from ..resources import load_json

    try:
        return load_json(path, package)
    except FileNotFoundError:
        return {}


def extra_handlers(stage: str) -> Dict[str, Any]:
    """The application's own handlers for ``stage``, in order.

    A handler can be given as a class or as ``"module:Class"``, which is
    imported only when a stage asks for it.
    """
    return {name: _resolve(handler) for name, handler in _current.extra_handlers.get(stage, {}).items()}


def _resolve(handler: Any) -> Any:
    if not isinstance(handler, str):
        return handler
    import importlib

    module_name, _, attribute = handler.partition(":")
    obj: Any = importlib.import_module(module_name)
    for part in filter(None, attribute.split(".")):
        obj = getattr(obj, part)
    return obj
