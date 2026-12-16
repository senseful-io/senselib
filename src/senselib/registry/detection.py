# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Format detection: which reader or writer handles a file.

Detection looks at the file name, through a table of formats and their
extensions, which by default comes from the plugin registry. When an extension
fits several readers, or several writers, and exactly one of them was
registered by the application, that one is used; otherwise the user chooses.
A note names a reader chosen so; the caller names a writer chosen so.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from ..errors import FormatDetectionError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FormatInfo:
    """A format key, the extensions it claims, and whether the application registered it."""

    key: str
    extensions: tuple[str, ...]
    builtin: bool = False


FormatTable = Callable[[], Iterable[FormatInfo]]


def _normalize_extensions(extensions: Any) -> tuple[str, ...]:
    """Normalize extension declarations to lowercase dotted suffixes."""
    if extensions is None:
        return ()

    if isinstance(extensions, str):
        raw_extensions = (extensions,)
    else:
        try:
            raw_extensions = tuple(extensions)
        except TypeError:
            return ()

    normalized = []
    for extension in raw_extensions:
        if extension is None:
            continue
        text = str(extension).strip().lower()
        if not text:
            continue
        if not text.startswith('.'):
            text = f'.{text}'
        if text not in normalized:
            normalized.append(text)

    return tuple(normalized)


def plugin_extensions(obj: Any) -> tuple[str, ...]:
    """The file extensions a reader or writer declares, normalized."""
    for name in ("extensions", "extension"):
        value = getattr(obj, name, None)
        if value is not None and not callable(value):
            return _normalize_extensions(value)
    for name in ("file_extensions", "file_extension"):
        method = getattr(obj, name, None)
        if callable(method):
            try:
                return _normalize_extensions(method())
            except (AttributeError, TypeError, NotImplementedError):
                return ()
    return ()


def registry_formats(kind: str, session: Any = None) -> FormatTable:
    """A format table from the registry of ``kind`` in ``session``, by default the default session."""

    def table() -> list[FormatInfo]:
        from .plugins import RANK_NATIVE, default_session

        registry = (session or default_session()).registry(kind)
        formats = []
        for entry in registry.entries():
            if entry.status != "ok":
                continue
            builtin = registry.resolve(entry.key).rank < RANK_NATIVE
            formats.append(FormatInfo(entry.key, plugin_extensions(entry.obj), builtin))
        return formats

    return table


class FormatDetector:
    """File format detection from file names."""

    def __init__(self, readers: Optional[FormatTable] = None, writers: Optional[FormatTable] = None):
        self._readers = readers or registry_formats("reader")
        self._writers = writers or registry_formats("writer")

    def detect_format(self, input_file: str, format_hint: Optional[str] = None) -> str:
        """
        Detect file format without importing readers.

        Parameters:
        -----------
        input_file : str
            Path to the input file
        format_hint : str, optional
            Explicit format hint to override detection

        Returns:
        --------
        str
            The detected format key

        Raises:
        -------
        FormatDetectionError
            If format cannot be determined
        """
        if format_hint:
            input_formats = [info.key for info in self._readers()]
            if format_hint in input_formats:
                return format_hint
            else:
                raise FormatDetectionError(f"Unknown format hint: {format_hint}")

        # Check if file exists
        if not os.path.exists(input_file):
            raise FormatDetectionError(f"Input file does not exist: {input_file}")

        # Get file extension
        file_path = Path(input_file)
        extension = file_path.suffix.lower()

        matching_readers = [info for info in self._readers() if extension in info.extensions]

        if len(matching_readers) == 1:
            return matching_readers[0].key

        if len(matching_readers) > 1:
            builtin = [info for info in matching_readers if info.builtin]
            if len(builtin) == 1:
                others = sorted(info.key for info in matching_readers if not info.builtin)
                logger.info(
                    "Reading %s as '%s'. Installed plugins also read '%s' files: %s. "
                    "To use one of them, give its format key.",
                    input_file, builtin[0].key, extension, ", ".join(others),
                )
                return builtin[0].key
            matching_keys = sorted(info.key for info in matching_readers)
            raise FormatDetectionError(
                f"Cannot determine format for file: {input_file}. "
                f"Extension '{extension}' is ambiguous. Use file_format with one of: "
                f"{', '.join(matching_keys)}"
            )

        # If no extension match, raise an error
        raise FormatDetectionError(
            f"Cannot determine format for file: {input_file}. "
            f"Extension '{extension}' not recognized and content detection failed."
        )

    def writers_for(self, output_file: str) -> list[FormatInfo]:
        """The writers whose first extension is the extension of ``output_file``."""
        extension = Path(output_file).suffix.lower()
        return [info for info in self._writers() if info.extensions and info.extensions[0] == extension]

    def validate_output_format(self, output_file: str, format_hint: Optional[str] = None) -> str:
        """
        Validate and determine output format.

        Parameters:
        -----------
        output_file : str
            Path to the output file
        format_hint : str, optional
            Explicit format hint

        Returns:
        --------
        str
            The validated output format key
        """
        writers = list(self._writers())
        if format_hint:
            # Validate format hint against available writers
            available_formats = [info.key for info in writers]
            if format_hint in available_formats:
                return format_hint
            else:
                raise FormatDetectionError(
                    f"Unknown output format: {format_hint}. "
                    f"Available formats: {', '.join(available_formats)}"
                )

        # Detect from file extension
        file_path = Path(output_file)
        extension = file_path.suffix.lower()

        matching = self.writers_for(output_file)
        if len(matching) == 1:
            return matching[0].key
        if len(matching) > 1:
            builtin = [info for info in matching if info.builtin]
            if len(builtin) == 1:
                return builtin[0].key
            keys = sorted(info.key for info in matching)
            error = FormatDetectionError(
                f"Several writers write '{extension}' files: {', '.join(keys)}. Choose one of them by its key.")
            error.candidates = keys
            raise error

        # List available extensions for better error message
        available_extensions = {info.extensions[0] for info in writers if info.extensions}
        raise FormatDetectionError(
            f"No writer found for extension: {extension}. "
            f"Supported extensions: {', '.join(sorted(available_extensions))}"
        )
