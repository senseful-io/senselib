# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""What every command has, and how a command speaks to the user.

A command prints what was asked for, such as a listing, on stdout, and every
message on stderr through ``tell``. When it cannot go on, it raises one of
SenseLib's errors; the router turns that into a message and an exit code.
"""

from __future__ import annotations

import argparse
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ...registry.plugins import Session

# Keywords of the Python API that library messages name, and the options they are on the command line.
_OPTIONS = {
    "pipeline_profile": "--pipeline-profile",
    "pipeline_file": "--pipeline-file",
    "pipeline_apply_stages": "--pipeline-apply-stages",
    "pipeline_skip_stages": "--pipeline-skip-stages",
    "pipeline_apply_handlers": "--pipeline-apply-handlers",
    "pipeline_skip_handlers": "--pipeline-skip-handlers",
    "metadata_file": "--metadata-file",
    "raw_only": "--raw-only",
}
# An aside such as " (format= in Python)", which only users of the Python API need.
_PYTHON_ASIDE = re.compile(r"\s*\([a-z_]+= in Python\)")


@dataclass
class CommandResult:
    """What a command reports back to the router.

    Attributes
    ----------
    success : bool
        Whether the command did what was asked.
    message : str
        Shown as an error when the command did not succeed.
    data : Any
        Anything the command hands back to a caller in Python.
    exit_code : int
        An exit code to use in place of the one ``success`` gives; 0 for none.
    """

    success: bool
    message: str = ""
    data: Any = None
    exit_code: int = 0


class BaseCommand(ABC):
    """A command of the command line, such as ``convert``.

    Parameters
    ----------
    session : Session
        Where the command finds readers, writers, plotters and steps.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    @abstractmethod
    def execute(self, args: argparse.Namespace) -> CommandResult:
        """Run the command.

        Parameters
        ----------
        args : argparse.Namespace
            The parsed command line.

        Returns
        -------
        CommandResult
            Whether the command succeeded.
        """


def tell(args: argparse.Namespace, level: str, text: object) -> None:
    """Print a message on stderr, in the words of the command line.

    ``--quiet`` leaves out notes; warnings and errors are always printed.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line; its ``quiet`` flag is read.
    level : str
        ``"info"``, printed as a note, ``"warning"`` or ``"error"``.
    text : object
        The message, printed as ``str(text)``.
    """
    if level not in ("warning", "error") and getattr(args, "quiet", False):
        return
    label = "note" if level == "info" else level
    print(f"{label}: {cli_words(str(text))}", file=sys.stderr)


def tell_all(args: argparse.Namespace, diagnostics: Iterable[Any]) -> None:
    """Print each diagnostic with ``tell``, at its own level, or as a note when it has none.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line.
    diagnostics : iterable
        The diagnostics, usually ``Diagnostic`` objects.
    """
    for diagnostic in diagnostics:
        tell(args, getattr(diagnostic, "level", "info"), str(diagnostic))


def cli_words(text: str) -> str:
    """Reword a library message for the command line.

    Python keywords become the options they are on the command line, and
    asides meant for Python, such as "(format= in Python)", are dropped.

    Parameters
    ----------
    text : str
        A message from the library.

    Returns
    -------
    str
        The message as the command line says it.
    """
    text = _PYTHON_ASIDE.sub("", text)
    for keyword, option in _OPTIONS.items():
        text = re.sub(rf"\b{keyword}\b", option, text)
    return text
