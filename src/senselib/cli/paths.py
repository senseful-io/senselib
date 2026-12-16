# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The files a command reads and writes, and the check that it writes over none it reads.

``convert``, ``show`` and ``plot`` read the input, a metadata file, a
pipeline file and plugin files. They write the output or the plot, the
processing protocol and the log, at the paths given or at their default
paths. Before any of them is opened, every path written is compared with
every path read and with every other path written. Two paths are the same
file when they resolve to one path, following symbolic links, or when both
exist and name one file, as hard links do. Any overlap stops the command
with a message.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from ..errors import OptionError

CHECKED = ("convert", "show", "plot")


@dataclass(frozen=True)
class File:
    """A file a command reads or writes: what it is, the option that sets it, and its path."""

    what: str
    option: str
    path: Path


def protocol_path(command: str, args: argparse.Namespace) -> Path | None:
    """The processing protocol's path: the one given, else next to the output (``convert``) or the input (``show``).

    None when no protocol is asked for.
    """
    given = getattr(args, "processing_protocol", None)
    if given is None:
        return None
    if isinstance(given, str):
        return Path(given)
    beside = args.output if command == "convert" else args.input
    return Path(f"{beside}.processing.protocol.json")


def log_path(args: argparse.Namespace) -> str | None:
    """The ``--verbose-log`` file: the path given, else the output's name with ``.log``, else ``senselib.log``."""
    target = getattr(args, "verbose_log", None)
    if not target:
        return None
    if isinstance(target, str):
        return target
    output = getattr(args, "output", None)
    return f"{output}.log" if output else "senselib.log"


def refuse_overlaps(command: str, args: argparse.Namespace) -> None:
    """Stop when a file the command writes is a file it reads, or another file it writes.

    Raises
    ------
    OptionError
        Naming both files and the option that chooses another path.
    """
    if command not in CHECKED:
        return
    written = _written(command, args)
    for index, target in enumerate(written):
        for source in _read(args):
            if _same_file(target.path, source.path):
                raise OptionError(f"The {target.what} {target.path} and the {source.what} {source.path} are the "
                                  "same file, and SenseLib does not write over a file it reads. Choose another "
                                  f"path for the {target.what} with {target.option}.")
        for other in written[:index]:
            if _same_file(target.path, other.path):
                raise OptionError(f"The {target.what} {target.path} and the {other.what} {other.path} are the "
                                  "same file, so one would overwrite the other. Choose another path for the "
                                  f"{target.what} with {target.option}.")


def _read(args: argparse.Namespace) -> list[File]:
    files = []
    if getattr(args, "input", None):
        files.append(File("input", "-i", Path(args.input)))
    if getattr(args, "metadata_file", None):
        files.append(File("metadata file", "--metadata-file", Path(args.metadata_file)))
    if getattr(args, "pipeline_file", None):
        files.append(File("pipeline file", "--pipeline-file", Path(args.pipeline_file)))
    files.extend(File("plugin file", "--plugin", Path(path)) for path in getattr(args, "plugin", None) or [])
    return files


def _written(command: str, args: argparse.Namespace) -> list[File]:
    files = []
    if getattr(args, "output", None):
        files.append(File("plot" if command == "plot" else "output", "-o", Path(args.output)))
    protocol = protocol_path(command, args)
    if protocol is not None:
        files.append(File("processing protocol", "--processing-protocol PATH", protocol))
    log = log_path(args)
    if log is not None:
        files.append(File("log", "--verbose-log PATH", Path(log)))
    return files


def _same_file(first: Path, second: Path) -> bool:
    """Whether two paths name one file: one path after links are followed, or one existing file."""
    if Path(os.path.realpath(first)) == Path(os.path.realpath(second)):
        return True
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False
