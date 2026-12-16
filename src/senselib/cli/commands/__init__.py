# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The commands of the command line.

``COMMANDS`` names each one, ``CommandFactory`` makes the object that runs
it, and every command derives from ``BaseCommand``.
"""

from .base import BaseCommand, CommandResult
from .factory import COMMANDS, CommandFactory

__all__ = ["BaseCommand", "CommandResult", "CommandFactory", "COMMANDS"]
