# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading and writing files with the plugins of a session.

Reading finds a reader, by the key given or by the file's name or first bytes,
runs it, and runs the pipeline on what it returned, with a writable copy of
each data array that is read-only. Writing finds a writer, by the key given or
by the file's extension, and runs it. A plugin's failure becomes one of
SenseLib's errors, with a message that says what to do. The API and the CLI
both read and write through this module.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..contracts import Diagnostic, Reader, ReadResult, SourceRef, Writer, WriteResult
from ..registry.detection import FormatDetector, plugin_extensions, registry_formats
from ..errors import DependencyError, FormatDetectionError, PluginError, ReaderError, SenseLibError, WriterError
from ..registry.plugins import Session, default_session

logger = logging.getLogger(__name__)

# How much of a file the readers' sniff() see, and how sure one must be to be chosen.
SNIFF_BYTES = 4096
SNIFF_THRESHOLD = 0.5
# What a reader may hand to the pipeline's stages through ReadResult.source_metadata.
SOURCE_KEYS = ("raw_header", "raw_metadata_blocks", "raw_metadata_variables",
               "reader_groups", "reader_transformations")
# Attribute prefixes the pipeline writes itself; metadata from the user does not set them.
RESERVED_PREFIXES = ("raw_", "processor_")
# How many variables without a unit the note names.
_NAMED_IN_NOTE = 10


@dataclass
class Reading:
    """A file that was read.

    Attributes
    ----------
    dataset : xarray.Dataset
        The data, after the pipeline when it ran.
    key : str
        The key of the reader that read the file.
    reader : Reader
        The reader object.
    result : ReadResult
        What the reader returned.
    metadata : dict
        The pipeline's record of the run; empty when it did not run.
    diagnostics : list of Diagnostic
        What the reader and the pipeline noted.
    """

    dataset: Any
    key: str
    reader: Any
    result: ReadResult
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[Diagnostic] = field(default_factory=list)


class DataIOManager:
    """Reads and writes files with the readers and writers of one plugin session.

    Parameters
    ----------
    session : Session, optional
        Where readers, writers and steps come from; by default the default session.

    Attributes
    ----------
    session : Session
        The plugin session in use.
    format_detector : FormatDetector
        Finds formats by file name, from the extensions the session's plugins declare.
    """

    def __init__(self, session: Session | None = None) -> None:
        self.session = session or default_session()
        self.format_detector = FormatDetector(
            registry_formats("reader", self.session), registry_formats("writer", self.session))

    # --- reading ---------------------------------------------------------------

    def read(self, path: Any, *, format_hint: str | None = None, reader: Any = None,
             options: Mapping[str, Any] | None = None, use_steps: bool = True,
             pipeline_config: Any = None, mapping: Mapping[str, str] | None = None,
             user_metadata: Mapping[str, Any] | None = None) -> Reading:
        """Read a file, and run the pipeline on it.

        Parameters
        ----------
        path : str or os.PathLike
            The file to read.
        format_hint : str, optional
            A reader's key, to use in place of detection.
        reader : str, Reader, type or callable, optional
            The reader: a key, a ``Reader`` class or instance, or a function that takes a path.
        options : mapping, optional
            Options for the reader.
        use_steps : bool, default True
            Run the pipeline. Without it, metadata from the user is still applied.
        pipeline_config : PipelineConfig, optional
            The pipeline to run in place of the default one. Its mapping stage gets the
            mappings, unless it has its own.
        mapping : mapping, optional
            New names, as ``{name in the file: new name}``.
        user_metadata : mapping, optional
            Metadata to set, as ``{"global": {...}, "variables": {...}}``.

        Returns
        -------
        Reading
            The dataset, the reader's result, the pipeline's record and the diagnostics.

        Raises
        ------
        ReaderError
            If the file does not exist, is a folder, or the reader failed.
        FormatDetectionError
            If no reader, or more than one, is found for the file.
        DependencyError
            If the reader needs a module that is not installed.
        """
        path = Path(path)
        if not path.exists():
            raise ReaderError(f"The file {path} does not exist. Check the path.")
        if path.is_dir():
            raise ReaderError(f"{path} is a folder. Give a file.")
        key, reader_obj = self.find_reader(path, format_hint, reader)
        result = self._run_reader(key, reader_obj, path, options)
        reading = Reading(result.dataset, key, reader_obj, result, diagnostics=list(result.diagnostics))
        if use_steps and not result.processed:
            self._run_pipeline(reading, path, pipeline_config, mapping, user_metadata)
        elif not use_steps and user_metadata:
            reading.dataset = _apply_user_metadata_raw(reading.dataset, user_metadata)
        return reading

    def find_reader(self, path: Path, format_hint: str | None = None, reader: Any = None) -> tuple[str, Any]:
        """Find the reader for a file.

        Parameters
        ----------
        path : Path
            The file.
        format_hint : str, optional
            A reader's key, to use in place of detection.
        reader : str, Reader, type or callable, optional
            A reader's key, or the reader itself.

        Returns
        -------
        tuple of (str, Reader)
            The reader's key, and the reader object.
        """
        if reader is not None and not isinstance(reader, str):
            return _plugin_object("reader", reader)
        key = reader if isinstance(reader, str) else self.detect_format(path, format_hint)
        return key, _instantiate("reader", key, self.session.readers.get(key))

    def detect_format(self, path: Path, format_hint: str | None = None) -> str:
        """Find the key of the reader for a file.

        A hint is checked and used. Otherwise the file's extension decides, then
        a compound extension such as ``.csv.gz``, then the readers' ``sniff()``
        of the file's first bytes.

        Parameters
        ----------
        path : Path
            The file.
        format_hint : str, optional
            A reader's key.

        Returns
        -------
        str
            The reader's key.

        Raises
        ------
        PluginNotFound
            If the hint is not a reader's key; the message names the closest one.
        FormatDetectionError
            If no reader is found, or several are equally sure.
        """
        if format_hint:
            # An unknown key gets the registry's message, with the closest key and the list.
            self.session.readers.resolve(format_hint)
            return format_hint
        try:
            return self.format_detector.detect_format(str(path), None)
        except FormatDetectionError as exc:
            if "ambiguous" in str(exc):
                raise FormatDetectionError(
                    f"{exc}. Name the format with --input-format KEY (format= in Python).") from exc
        key = self._by_compound_suffix(path) or self._by_content(path)
        if key:
            return key
        suffix = "".join(path.suffixes[-2:]) or path.name
        known = ", ".join(sorted(self.session.readers.keys()))
        raise FormatDetectionError(
            f"SenseLib has no reader for '{suffix}' files. Known formats: {known}. If the file is in one "
            "of them, name it with --input-format KEY (format= in Python). For another format, write a "
            "reader plugin and pass it with --plugin my_reader.py.")

    def _by_compound_suffix(self, path: Path) -> str | None:
        """The only usable reader that declares the file's last two extensions together, such as ``.csv.gz``."""
        if len(path.suffixes) < 2:
            return None
        compound = "".join(path.suffixes[-2:]).lower()
        matches = [entry.key for entry in self.session.readers.entries()
                   if entry.status == "ok" and compound in plugin_extensions(entry.obj)]
        return matches[0] if len(matches) == 1 else None

    def _by_content(self, path: Path) -> str | None:
        """The reader surest of the file's first bytes, if one is sure enough; a tie is an error."""
        try:
            with open(path, "rb") as handle:
                head = handle.read(SNIFF_BYTES)
        except OSError:
            return None
        scores = sorted(self._sniff_scores(path, head), key=lambda item: (-item[0], item[1]))
        if not scores:
            return None
        best, key = scores[0]
        if len(scores) > 1 and scores[1][0] == best:
            tied = ", ".join(other for score, other in scores if score == best)
            raise FormatDetectionError(
                f"{path.name} could be read by several readers: {tied}. "
                "Name one with --input-format KEY (format= in Python).")
        logger.info("Reading %s as '%s', from what the file starts with.", path.name, key)
        return key

    def _sniff_scores(self, path: Path, head: bytes) -> Iterator[tuple[float, str]]:
        """(score, key) for each usable reader whose ``sniff()`` is at least SNIFF_THRESHOLD sure."""
        for entry in self.session.readers.entries():
            sniff = getattr(entry.obj, "sniff", None) if entry.status == "ok" else None
            if not callable(sniff):
                continue
            try:
                score = sniff(path, head)
            except Exception as exc:  # noqa: BLE001 - a sniff that fails only means "not this reader"
                logger.debug("Reader '%s' failed to sniff %s: %s", entry.key, path, exc)
                continue
            if score is not None and score >= SNIFF_THRESHOLD:
                yield score, entry.key

    def _run_reader(self, key: str, reader_obj: Any, path: Path, options: Mapping[str, Any] | None) -> ReadResult:
        """The reader's result; a dataset or table it returns alone is wrapped into a ReadResult."""
        from .decorators import as_dataset

        with _plugin_failures(f"Reader '{key}'", ReaderError, f"read {path.name}"):
            result = reader_obj.read(SourceRef(path), dict(options or {}))
        if not isinstance(result, ReadResult):
            result = ReadResult(dataset=as_dataset(result, f"Reader '{key}'"))
        return result

    def _run_pipeline(self, reading: Reading, path: Path, pipeline_config: Any,
                      mapping: Mapping[str, str] | None, user_metadata: Mapping[str, Any] | None) -> None:
        """Run the pipeline on the reading, and add its record and its notes to it."""
        from ..pipeline import create_pipeline
        from ..pipeline.stages import StageRegistry

        metadata = _pipeline_record(reading, path, mapping, user_metadata)
        config = _with_mappings(pipeline_config, mapping, reading.result.mappings)
        pipeline = create_pipeline(config=config, registry=StageRegistry(session=self.session))
        metadata["stages_applied"] = pipeline.get_stage_order()
        reading.dataset = pipeline.execute(_writable(reading.dataset), metadata)
        reading.metadata = metadata

        note = _unit_note(reading.dataset)
        if note is not None:
            reading.diagnostics.append(note)
        if user_metadata and not metadata.get("user_metadata_applied"):
            reading.diagnostics.append(Diagnostic(
                "warning", "The metadata given was not applied. Keep the 'user_metadata' handler in the "
                "metadata_enrichment stage, or drop --pipeline-skip-handlers metadata_enrichment:user_metadata.",
                subject="pipeline"))

    # --- writing ---------------------------------------------------------------

    def write(self, dataset: Any, path: Any, *, format_hint: str | None = None, writer: Any = None,
              options: Mapping[str, Any] | None = None) -> WriteResult:
        """Write a dataset to a file.

        Parameters
        ----------
        dataset : xarray.Dataset
            The data to write.
        path : str or os.PathLike
            The file to write; missing folders are made.
        format_hint : str, optional
            A writer's key, to use in place of the extension.
        writer : str, Writer, type or callable, optional
            The writer: a key, a ``Writer`` class or instance, or a function that takes a dataset and a path.
        options : mapping, optional
            Options for the writer.

        Returns
        -------
        WriteResult
            The file written, and what the format could not keep.

        Raises
        ------
        FormatDetectionError
            If no writer is found for the extension.
        WriterError
            If the writer failed.
        DependencyError
            If the writer needs a module that is not installed.
        """
        path = Path(path)
        key, writer_obj = self.find_writer(path, format_hint, writer)
        _make_parent_folder(path)
        with _plugin_failures(f"Writer '{key}'", WriterError, f"write {path}"):
            result = writer_obj.write(dataset, path, dict(options or {}))
        result = result if isinstance(result, WriteResult) else WriteResult(target=path)
        if writer is None and not format_hint:
            others = sorted(info.key for info in self.format_detector.writers_for(str(path)) if info.key != key)
            if others:
                result.diagnostics.append(Diagnostic(
                    "info", f"Used '{key}' for {path.name}. Installed plugins also write "
                    f"'{path.suffix.lower()}' files: {', '.join(others)}. To use one of them: --output-format KEY "
                    "(format= in Python).", subject="writer"))
        return result

    def find_writer(self, path: Path, format_hint: str | None = None, writer: Any = None) -> tuple[str, Any]:
        """Find the writer for a file.

        Parameters
        ----------
        path : Path
            The file to write.
        format_hint : str, optional
            A writer's key, to use in place of the extension.
        writer : str, Writer, type or callable, optional
            A writer's key, or the writer itself.

        Returns
        -------
        tuple of (str, Writer)
            The writer's key, and the writer object.
        """
        if writer is not None and not isinstance(writer, str):
            return _plugin_object("writer", writer)
        if isinstance(writer, str):
            key = writer
        elif format_hint:
            key = format_hint
        else:
            try:
                key = self.format_detector.validate_output_format(str(path), None)
            except FormatDetectionError as exc:
                candidates = getattr(exc, "candidates", None)
                if candidates:
                    raise FormatDetectionError(
                        f"Several writers write '{path.suffix.lower()}' files: {', '.join(candidates)}. "
                        "Choose one with --output-format KEY (format= in Python).") from exc
                raise FormatDetectionError(
                    f"{exc}. Choose an output file with one of these extensions, or name the format with "
                    "--output-format KEY (format= in Python).") from exc
        return key, _instantiate("writer", key, self.session.writers.get(key))


@contextmanager
def _plugin_failures(plugin: str, error: type[SenseLibError], task: str) -> Iterator[None]:
    """Turn a plugin's failure into one of SenseLib's errors.

    SenseLib's own errors pass as they are. A missing module becomes a
    DependencyError that says what to install, and any other exception
    becomes ``error``, naming the plugin and the task.
    """
    try:
        yield
    except SenseLibError:
        raise
    except ModuleNotFoundError as exc:
        raise DependencyError(
            f"{plugin} needs the module '{exc.name}', which is not installed. "
            f"Install it, for example with: pip install {exc.name}") from exc
    except Exception as exc:
        raise error(f"{plugin} could not {task}: {type(exc).__name__}: {exc}") from exc


def _writable(dataset: Any) -> Any:
    """The dataset with a writable copy of each data variable whose array is read-only.

    Under pandas 3, arrays taken from a table can be read-only, and the
    pipeline's unit conversion writes into the arrays it converts. Only arrays
    already in memory are looked at: data that a reader left in its file stays
    there, and is writable once it is loaded. Writable arrays are not copied.
    """
    import numpy as np

    copies = {}
    for name, array in dataset.data_vars.items():
        variable = array.variable
        in_memory = getattr(variable, "_in_memory", False)  # reading .data would load data left in the file
        if in_memory and isinstance(variable.data, np.ndarray) and not variable.data.flags.writeable:
            copies[name] = variable.copy(deep=True)
    return dataset.assign(copies) if copies else dataset


def _pipeline_record(reading: Reading, path: Path, mapping: Mapping[str, str] | None,
                     user_metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """What the pipeline's stages are told about the file and the reader, and what the user gave."""
    reader_class = type(reading.reader)
    record: dict[str, Any] = {
        "source_file": str(path),
        "format_name": getattr(reading.reader, "name", "") or reading.key,
        "reader_class": reader_class.__name__,
        "reader_module": reader_class.__module__,
        "reader_mapping": dict(mapping) if mapping else None,
        "format_key": reading.key,
    }
    source = reading.result.source_metadata
    for name in SOURCE_KEYS:
        if source.get(name):
            record[name] = source[name]
    if user_metadata:
        record["user_metadata"] = user_metadata
    return record


def _with_mappings(pipeline_config: Any, mapping: Mapping[str, str] | None, reader_mappings: Mapping[str, Any]) -> Any:
    """The pipeline to run, with the user's and the reader's mappings in its mapping stage.

    The default pipeline gets both. A pipeline given by the caller gets each
    one its mapping stage does not set itself, and is changed in place.
    """
    from ..pipeline import PipelineConfig

    if pipeline_config is None:
        config = PipelineConfig.from_resource("default")
        config.upsert_stage("mapping", config={
            "custom_mappings": dict(mapping or {}),
            "reader_mappings": dict(reader_mappings),
            "preserve_original": True,
        })
        return config
    for stage in pipeline_config.pipeline:
        if stage.name == "mapping":
            if mapping:
                stage.config.setdefault("custom_mappings", dict(mapping))
            if reader_mappings:
                stage.config.setdefault("reader_mappings", dict(reader_mappings))
    return pipeline_config


def _unit_note(dataset: Any) -> Diagnostic | None:
    """A note naming the variables without a unit and showing how to give one; None when all have one."""
    unitless = _without_units(dataset)
    if not unitless:
        return None
    shown = ", ".join(f"'{name}'" for name in unitless[:_NAMED_IN_NOTE])
    if len(unitless) > _NAMED_IN_NOTE:
        shown += f" and {len(unitless) - _NAMED_IN_NOTE} more"
    example = json.dumps({"variables": {unitless[0]: {"units": "UNIT"}}})
    return Diagnostic("info", f"These variables state no unit, and none is assumed: {shown}. To give one: "
                      f"--metadata '{example}' (metadata= in Python).", subject="pipeline")


def _without_units(dataset: Any) -> list[str]:
    """Numeric variables, and floating-point coordinates, that state no unit.

    Integer coordinates are left out: they number rows or bins, and need none.
    Variables with ``flag_values`` or ``flag_meanings`` are left out too: CF
    flags have no unit.
    """
    found = []
    for name, variable in [*dataset.data_vars.items(), *dataset.coords.items()]:
        kind = variable.dtype.kind
        numeric = kind == "f" or (kind in "iuc" and name in dataset.data_vars)
        flags = "flag_values" in variable.attrs or "flag_meanings" in variable.attrs
        if numeric and not flags and not variable.attrs.get("units"):
            found.append(str(name))
    return found


def _make_parent_folder(path: Path) -> None:
    if str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)


def _instantiate(kind: str, key: str, obj: Any) -> Any:
    """An instance of a plugin class, or the object itself when it is one already; checked for its method."""
    method = {"reader": "read", "writer": "write"}[kind]
    if isinstance(obj, type):
        try:
            obj = obj()
        except TypeError as exc:
            raise PluginError(f"{kind.capitalize()} '{key}' cannot be used: {exc}. The class needs a method "
                              f"{method}() and must not require arguments.") from exc
    if not callable(getattr(obj, method, None)):
        raise PluginError(f"{kind.capitalize()} '{key}' cannot be used: {type(obj).__name__} has no method "
                          f"{method}().")
    return obj


def _plugin_object(kind: str, plugin: Any) -> tuple[str, Any]:
    """The key and object for a reader or writer given as itself: an instance, a class or a function."""
    from .decorators import ATTRIBUTE, function_reader, function_writer

    contract = {"reader": Reader, "writer": Writer}[kind]
    if isinstance(plugin, contract):
        return plugin.key or type(plugin).__name__, plugin
    if isinstance(plugin, type):
        return getattr(plugin, "key", "") or plugin.__name__, _instantiate(kind, plugin.__name__, plugin)
    if callable(plugin):
        wrap = function_reader if kind == "reader" else function_writer
        wrapped = getattr(plugin, ATTRIBUTE, None) or wrap(plugin, plugin.__name__)
        return wrapped.key, wrapped()
    raise PluginError(f"{kind}= takes a format key, a {contract.__name__} or a function, not {type(plugin).__name__}.")


def _apply_user_metadata_raw(dataset: Any, user_metadata: Mapping[str, Any]) -> Any:
    """Apply the user's metadata without a pipeline; attributes the pipeline reserves are left out."""
    from ..pipeline.utils import apply_user_metadata

    allowed = {
        "global": {key: value for key, value in user_metadata.get("global", {}).items()
                   if not key.startswith(RESERVED_PREFIXES)},
        "variables": {name: _without_reserved(attrs) for name, attrs in user_metadata.get("variables", {}).items()},
    }
    dataset, _ = apply_user_metadata(dataset, allowed, warn_missing=False)
    return dataset


def _without_reserved(attrs: Any) -> Any:
    if not isinstance(attrs, dict):
        return attrs
    return {key: value for key, value in attrs.items() if not key.startswith(RESERVED_PREFIXES)}


__all__ = ["DataIOManager", "Reading"]
