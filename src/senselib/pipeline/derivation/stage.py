# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Derivation stage.

Derives parameters when inputs are available. The derivations are the
application's own (``extra_handlers`` for ``derivation`` in the pipeline
defaults) and plugins from its handler source; SenseLib has none built in.
"""

from __future__ import annotations

from typing import Dict, Any, Optional, List

from ..base import Stage, StageContext
from ..defaults import defaults, extra_handlers
from .runner import DerivationRunner
from ..interfaces import IDerivation


class DerivationStage(Stage):
    """Stage 2: Parameter derivation."""

    def __init__(self, derivations: Optional[List[IDerivation]] = None):
        self._derivation = DerivationRunner(derivations=derivations)

    def name(self) -> str:
        return "derivation"

    def configure(self, config: Dict[str, Any]) -> None:
        unit_guard = bool(config.get('unit_guard', True))
        input_units = config.get('input_units')

        handlers = config.get('handlers')
        if not isinstance(handlers, list) or not handlers:
            self._derivation = DerivationRunner(
                derivations=self._derivation.derivations,
                unit_guard=unit_guard,
                input_units=input_units,
            )
            return

        mapping = dict(extra_handlers(self.name()))
        if any(name not in mapping for name in handlers):
            plugin_mapping = defaults().handler_plugins("derivation", IDerivation)
            for name, cls in plugin_mapping.items():
                if name not in mapping:
                    mapping[name] = cls

        derivations: List[IDerivation] = []
        for name in handlers:
            cls = mapping.get(name)
            if cls is not None:
                try:
                    derivations.append(cls())
                except Exception:
                    continue

        if derivations:
            self._derivation = DerivationRunner(
                derivations=derivations,
                unit_guard=unit_guard,
                input_units=input_units,
            )

    def process(self, context: StageContext) -> StageContext:
        return self._derivation.process(context)
