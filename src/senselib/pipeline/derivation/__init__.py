# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The derivation stage: values computed from others, added next to them.

SenseLib brings the mechanism and no derivation of its own. An application
adds its derivations through the pipeline defaults (``extra_handlers`` for
``derivation``), and derivation plugins come from its handler source.
``DerivationRunner`` runs each derivation once its inputs are there, and
``DerivationStage`` runs the runner in the pipeline.
"""

from .runner import DerivationRunner
from .stage import DerivationStage

__all__ = ["DerivationRunner", "DerivationStage"]
