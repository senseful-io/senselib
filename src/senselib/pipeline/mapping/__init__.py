# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Mapping: from the names in a file to SenseLib's names."""

from .dict_strategy import DictMappingStrategy
from .regex_strategy import RegexMappingStrategy
from .user_strategy import UserMappingStrategy
from .strategy_runner import MappingStrategyRunner
from .runner import MappingRunner
from .stage import MappingStage

__all__ = [
    "DictMappingStrategy",
    "RegexMappingStrategy",
    "UserMappingStrategy",
    "MappingStrategyRunner",
    "MappingRunner",
    "MappingStage",
]
