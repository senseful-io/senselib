# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The commands of the command line, and how the object for one is made.

A command's module is imported only when that command runs, so that
``senselib -h`` and ``senselib list`` start quickly.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from ...errors import OptionError
from .base import BaseCommand

if TYPE_CHECKING:
    from ...registry.plugins import Session

# Each command: the module and class that run it, and its line in ``senselib -h``.
COMMANDS: dict[str, tuple[str, str, str]] = {
    'convert': ('data', 'ConvertCommand', 'Convert a file to another format, with the pipeline in between.'),
    'show': ('data', 'ShowCommand', 'Show what a file holds, after the pipeline.'),
    'list': ('info', 'ListCommand', 'List readers, writers, plotters, steps and pipeline parts, with their status.'),
    'plot': ('plot', 'PlotCommand', 'Draw a plot of a file.'),
}


class CommandFactory:
    """Makes the object that runs a command."""

    def create_command(self, command_name: str, session: Session) -> BaseCommand:
        """Make the object that runs ``command_name``.

        Parameters
        ----------
        command_name : str
            A key of ``COMMANDS``.
        session : Session
            The plugin session the command uses.

        Returns
        -------
        BaseCommand
            The command, ready to ``execute``.

        Raises
        ------
        OptionError
            If there is no command of that name.
        """
        if command_name not in COMMANDS:
            raise OptionError(f"Unknown command: {command_name}. The commands are: {', '.join(COMMANDS)}.")
        module_name, class_name, _help = COMMANDS[command_name]
        command_class = getattr(import_module(f".{module_name}", __package__), class_name)
        return command_class(session)
