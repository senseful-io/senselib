# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The errors SenseLib raises.

Every error derives from ``SenseLibError``, so ``except SenseLibError`` catches
all of them. Each message says what went wrong and what to do about it. On
the command line, ``OptionError`` and ``PluginNotFound`` end in exit code 2,
since the command line itself was wrong; every other error ends in exit code 1.
"""


class SenseLibError(Exception):
    """The base of every error SenseLib raises."""


class FormatDetectionError(SenseLibError):
    """No reader or writer fits a file, or several fit it equally well.

    Naming the format resolves it: ``format=`` in Python, ``--input-format``
    or ``--output-format`` on the command line.
    """


class DependencyError(SenseLibError):
    """A package that is needed is not installed, or cannot be imported. The message says what to install."""


class ValidationError(SenseLibError):
    """Input that fails a check of an application built on SenseLib.

    SenseLib's own checks raise ``OptionError``, and the pipeline's validators
    report their findings without raising.
    """


class ReaderError(SenseLibError):
    """A file cannot be read: it is missing, it is a folder, or its reader failed on it."""


class WriterError(SenseLibError):
    """A dataset cannot be written: its writer failed, or its names do not fit the format."""


class OptionError(SenseLibError):
    """An option, keyword or name is unknown, has a value that cannot be used, or clashes with another."""


class PluginError(SenseLibError):
    """A plugin cannot be loaded or used, such as a plugin file that fails while it runs."""


class PluginNotFound(PluginError):
    """No plugin offers the key asked for. The message suggests close keys and lists the known ones."""


class PluginConflict(PluginError):
    """Several plugins offer the same key and nothing decides between them.

    A pin chooses one: ``--pin`` on the command line, ``pins=`` of a ``Session`` in Python.
    """
