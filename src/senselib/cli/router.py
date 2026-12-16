# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The router of the command line: from the arguments to an exit code.

A run parses the command line and makes a plugin session of its own. Before
any file is opened, it checks that the command writes over no file it reads
(``paths``). It sets up SenseLib's logger and Python's warnings for the run,
runs the command, and afterwards puts all of them back. What was asked for goes to stdout, every
message to stderr, and nothing is asked interactively. The exit code is 0 on
success, 1 when the command failed and said why, and 2 when the command line
itself was wrong.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import OptionError, PluginNotFound, SenseLibError
from .commands import COMMANDS, CommandFactory
from .commands.base import cli_words
from .parser import ArgumentParser
from .paths import log_path, refuse_overlaps

if TYPE_CHECKING:
    from ..registry.plugins import Session

logger = logging.getLogger(__name__)

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2
# Log lines with --verbose, --verbose-level and in the --verbose-log file.
_DETAILED = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class _LevelFormatter(logging.Formatter):
    """A log record as 'warning: message', in the form of the command line's own messages."""

    def format(self, record: logging.LogRecord) -> str:
        return f"{record.levelname.lower()}: {record.getMessage()}"


class CLIRouter:
    """Runs one command line and returns its exit code.

    Plugin files given with ``--plugin`` and choices made with ``--pin`` hold
    for that run only.
    """

    def __init__(self) -> None:
        self.argument_parser = ArgumentParser()
        self.command_factory = CommandFactory()

    def route_and_execute(self, args: list[str]) -> int:
        """Run a command line.

        Errors of the command become a message on stderr and an exit code.

        Parameters
        ----------
        args : list of str
            The arguments without the program's name, as in ``sys.argv[1:]``.

        Returns
        -------
        int
            0 on success, 1 when the command failed, 2 when the command line was wrong.
        """
        try:
            return self._route(list(args))
        except SystemExit as exc:
            # argparse exits with 0 after -h or --version, and with 2 after it printed a mistake.
            return exc.code if isinstance(exc.code, int) else EXIT_USAGE
        except KeyboardInterrupt:
            print("\nOperation canceled by user.", file=sys.stderr)
            return EXIT_FAILED

    def _route(self, args: list[str]) -> int:
        command_name = self.argument_parser.parse_command_quickly(args)
        if command_name not in COMMANDS:
            return self._no_command(args)
        if command_name == "plot":
            message = _plot_parameter_message(args[1:])
            if message is not None:
                print(f"error: {message}", file=sys.stderr)
                return EXIT_USAGE

        from ..registry.plugins import BUILTINS, Session, set_default_session

        self._run_session = Session(builtins=BUILTINS)
        plotter = self._plotter_for_help(args) if command_name == "plot" else None
        parsed_args = self.argument_parser.create_command_parser(command_name, plotter=plotter).parse_args(args[1:])
        try:
            refuse_overlaps(command_name, parsed_args)
        except OptionError as exc:
            return _report(exc, EXIT_USAGE)

        previous_session = set_default_session(self._run_session)
        try:
            with _logging_for_run(parsed_args), _warnings_for_run(parsed_args):
                return self._execute(command_name, parsed_args)
        except OptionError as exc:  # the --verbose-log file; the command's own errors are reported by _execute
            return _report(exc, EXIT_USAGE)
        finally:
            set_default_session(previous_session)

    def _no_command(self, args: list[str]) -> int:
        """No command, or an unknown one: say so, or let the main parser show help, the version or the mistake."""
        parser = self.argument_parser.create_full_parser()
        if not args:
            parser.print_usage(sys.stderr)
            print(f"{parser.prog}: error: name a command: {', '.join(COMMANDS)}. "
                  f"'{parser.prog} -h' shows what each does.", file=sys.stderr)
            return EXIT_USAGE
        parser.parse_args(args)  # exits, after -h, --version or a mistake
        return EXIT_USAGE

    def _execute(self, command_name: str, parsed_args: argparse.Namespace) -> int:
        try:
            session = self._with_plugins(parsed_args)
            command = self.command_factory.create_command(command_name, session)
            result = command.execute(parsed_args)
        except (OptionError, PluginNotFound) as exc:
            return _report(exc, EXIT_USAGE)
        except SenseLibError as exc:
            return _report(exc, EXIT_FAILED)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a message and exit code 1
            logger.debug("Unexpected error", exc_info=True)
            print(f"error: {type(exc).__name__}: {exc}. If this looks like a bug in SenseLib, "
                  "report it with the output of --verbose-level debug.", file=sys.stderr)
            return EXIT_FAILED
        if not result.success and result.message:
            print(f"error: {cli_words(result.message)}", file=sys.stderr)
        return result.exit_code or (EXIT_OK if result.success else EXIT_FAILED)

    def _with_plugins(self, parsed_args: argparse.Namespace) -> Session:
        """The run's session, with the plugin files and the pins the command line gives."""
        session = self._run_session
        for path in getattr(parsed_args, "plugin", None) or []:
            session.load_plugin_file(path)
        for pin in getattr(parsed_args, "pin", None) or []:
            kind, key, distribution = _parse_pin(pin)
            session.registry(kind).pin(key, distribution)
        return session

    def _plotter_for_help(self, args: list[str]) -> Any:
        """The plotter ``plot`` names, so that its own options can be offered; None if it is not known.

        The plugin files given with ``--plugin`` are run first, since the plotter may come from one.
        """
        rest = args[1:]
        if not rest or rest[0].startswith("-"):
            return None
        session = self._run_session
        try:
            for index, arg in enumerate(rest[:-1]):
                if arg == "--plugin":
                    session.load_plugin_file(rest[index + 1])
            return session.plotters.get(rest[0])
        except SenseLibError:
            return None


def _report(error: SenseLibError, exit_code: int) -> int:
    print(f"error: {cli_words(str(error))}", file=sys.stderr)
    return exit_code


def _plot_parameter_message(args: list[str]) -> str | None:
    """The message for -p or --parameter given to ``senselib plot``, or None when neither is given.

    ``senselib plot`` takes the variables to plot with -y. The value given
    after -p or --parameter, if any, becomes the example. With -h or --help,
    argparse shows the help as usual, and nothing after ``--`` counts.
    """
    options = args[:args.index("--")] if "--" in args else args
    if "-h" in options or "--help" in options:
        return None
    for index, token in enumerate(options):
        if token in ("-p", "--parameter"):
            name = token
            following = options[index + 1] if index + 1 < len(options) else ""
            value = "" if following.startswith("-") else following
        elif token.startswith("--parameter="):
            name, value = "--parameter", token.partition("=")[2]
        elif token.startswith("-p") and not token.startswith("--"):
            name, value = "-p", token[2:].removeprefix("=")
        else:
            continue
        return (f"senselib plot has no option {name}. Name the variables to plot with -y, "
                f"for example: -y {value or 'temperature'}")
    return None


def _parse_pin(pin: str) -> tuple[str, str, str]:
    """``KIND:KEY=DISTRIBUTION`` as its three parts."""
    kind, _, rest = pin.partition(":")
    key, _, distribution = rest.partition("=")
    if not (kind and key and distribution):
        raise OptionError(f"--pin {pin} is not in the form KIND:KEY=DISTRIBUTION, "
                          "for example reader:my-format=my-plugin.")
    return kind, key, distribution


@contextmanager
def _warnings_for_run(parsed_args: argparse.Namespace) -> Iterator[None]:
    """Python's warnings as 'warning: ...' lines, none with ``--quiet``; deprecation warnings are left out."""

    def show(message: Warning | str, category: type[Warning], filename: str, lineno: int,
             file: Any = None, line: str | None = None) -> None:
        if not getattr(parsed_args, "quiet", False):
            print(f"warning: {message}", file=sys.stderr)

    with warnings.catch_warnings():
        warnings.simplefilter("default")
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        warnings.showwarning = show
        yield


@contextmanager
def _logging_for_run(parsed_args: argparse.Namespace) -> Iterator[None]:
    """SenseLib's logger as the command line asks, and afterwards as it was before."""
    package_logger = logging.getLogger("senselib")
    handlers, level, propagate = list(package_logger.handlers), package_logger.level, package_logger.propagate
    try:
        _configure_logging(package_logger, parsed_args)
        yield
    finally:
        for handler in list(package_logger.handlers):
            if handler not in handlers:
                package_logger.removeHandler(handler)
                handler.close()
        for handler in handlers:
            if handler not in package_logger.handlers:
                package_logger.addHandler(handler)
        package_logger.setLevel(level)
        package_logger.propagate = propagate


def _configure_logging(package_logger: logging.Logger, parsed_args: argparse.Namespace) -> None:
    """Warnings and errors on stderr by default, more with ``--verbose`` or ``--verbose-level``.

    With ``--verbose-log``, the same also goes to a file; one that cannot be opened raises ``OptionError``.
    """
    for handler in list(package_logger.handlers):
        package_logger.removeHandler(handler)
    package_logger.propagate = False
    level = _log_level(parsed_args)
    package_logger.setLevel(level)

    on_stderr = logging.StreamHandler(sys.stderr)
    on_stderr.setLevel(level)
    detailed = getattr(parsed_args, "verbose", False) or getattr(parsed_args, "verbose_level", None)
    on_stderr.setFormatter(logging.Formatter(_DETAILED) if detailed else _LevelFormatter())
    package_logger.addHandler(on_stderr)

    log_file = log_path(parsed_args)
    if log_file is not None:
        package_logger.addHandler(_file_handler(log_file, level))


def _file_handler(log_file: str, level: int) -> logging.FileHandler:
    """A handler that writes the log to the ``--verbose-log`` file, whose folder is made if needed.

    Parameters
    ----------
    log_file : str
        The file's path.
    level : int
        The lowest level written.

    Returns
    -------
    logging.FileHandler
        The handler, with the file open for appending.

    Raises
    ------
    OptionError
        When the folder cannot be made or the file cannot be opened, for example because the path
        is a folder or is not writable.
    """
    try:
        Path(log_file).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        in_file = logging.FileHandler(log_file)
    except OSError as exc:
        raise OptionError(f"The log file {log_file} cannot be opened: {_reason(log_file, exc)}. "
                          "Give --verbose-log a file in a writable folder.") from exc
    in_file.setLevel(level)
    in_file.setFormatter(logging.Formatter(_DETAILED))
    return in_file


def _reason(log_file: str, error: OSError) -> str:
    """Why the log file cannot be opened: in plain words for the common causes, else as the system says."""
    if os.path.isdir(log_file):
        return "it is a folder"
    if isinstance(error, (FileExistsError, NotADirectoryError)):
        return "part of its path is a file, not a folder"
    return error.strerror or str(error)


def _log_level(parsed_args: argparse.Namespace) -> int:
    """The level ``--verbose-level`` names; else info with ``--verbose`` or ``--verbose-log``; else warning."""
    level_name = getattr(parsed_args, "verbose_level", None)
    if level_name:
        return getattr(logging, level_name.upper(), logging.INFO)
    if getattr(parsed_args, "verbose", False) or getattr(parsed_args, "verbose_log", None):
        return logging.INFO
    return logging.WARNING

