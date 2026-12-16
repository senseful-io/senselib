# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Finalization: the last touches before a dataset is returned or written."""

from .global_attributes import GlobalAttributes
from .processor_metadata import ProcessorMetadata
from .raw_metadata import RawMetadata
from .sorting import Sorting
from .stage import FinalizationStage

__all__ = ["GlobalAttributes", "ProcessorMetadata", "RawMetadata", "Sorting", "FinalizationStage"]
