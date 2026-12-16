# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""SenseLib's command line: ``convert``, ``show``, ``list`` and ``plot``.

``CLIRouter`` runs one command line and returns its exit code. The parser is
in ``senselib.cli.parser``, and the commands in ``senselib.cli.commands``.
"""

from .router import CLIRouter

__all__ = ["CLIRouter"]
