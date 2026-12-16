# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The unit-handling stage: one spelling per unit, and conversion where it is asked for.

``UnitNormalizer`` rewrites known spellings of a unit into the preferred one,
and reports units that are expected but missing. ``UnitConverter`` converts
values to the expected units with pint. ``UnitHandlingStage`` runs them in the
pipeline, together with an application's own unit handlers.
"""

from .normalizer import UnitNormalizer
from .converter import UnitConverter
from .stage import UnitHandlingStage

__all__ = ["UnitNormalizer", "UnitConverter", "UnitHandlingStage"]
