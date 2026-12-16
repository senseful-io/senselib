# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Unit handling stage.

Validates, normalizes, and optionally converts units. An application can add
its own unit handlers through the pipeline defaults (``extra_handlers`` for
``unit_handling``): each has ``normalize(ds) -> (ds, records)``, runs after
the normalization and before the conversion, and is on unless the handler
list leaves it out.
"""

from __future__ import annotations

from typing import Dict, Any

from ..base import Stage, StageContext
from ..defaults import extra_handlers
from .normalizer import UnitNormalizer
from .converter import UnitConverter


class UnitHandlingStage(Stage):
    """Stage 4: Unit handling and normalization."""

    def __init__(self):
        self._normalizer = UnitNormalizer()
        self._converter = UnitConverter()
        self._extra = {name: cls() for name, cls in extra_handlers(self.name()).items()}

    def name(self) -> str:
        return "unit_handling"

    def configure(self, config: Dict[str, Any]) -> None:
        handlers = config.get('handlers')
        if isinstance(handlers, list) and handlers:
            self._enable_normalize = 'normalize' in handlers
            self._enable_convert = 'convert' in handlers
            self._enabled_extra = {name for name in self._extra if name in handlers}
        else:
            self._enable_normalize = True
            self._enable_convert = False
            self._enabled_extra = set(self._extra)

        # Pass config through to normalizer / converter
        normalizer_cfg = dict(config)
        normalizer_cfg.pop('handlers', None)
        self._normalizer = UnitNormalizer(
            strict=normalizer_cfg.get('strict', False),
            auto_convert=normalizer_cfg.get('auto_convert', True),
            custom_conversions=normalizer_cfg.get('custom_conversions'),
            expected_units=normalizer_cfg.get('expected_units'),
        )
        self._converter = UnitConverter(
            use_pint=bool(normalizer_cfg.get('use_pint', True)),
            expected_units=normalizer_cfg.get('expected_units'),
            conversion_mode=normalizer_cfg.get('conversion_mode', 'duplicate_keep_original'),
            original_suffix=normalizer_cfg.get('original_suffix', '_original'),
        )

    def process(self, context: StageContext) -> StageContext:
        """Run the normalization, the application's unit handlers and the conversion, as configured.

        Parameters
        ----------
        context : StageContext
            The dataset and the metadata of the run.

        Returns
        -------
        StageContext
            The same context, with the dataset's units handled. Problems found by the
            normalization go to ``unit_validation_issues``; every unit rewritten or
            converted is added to ``unit_conversions``.
        """
        ds = context.dataset
        from ..utils import record_handler_applied

        if getattr(self, '_enable_normalize', True):
            ds, issues, relabelled = self._normalizer.normalize(ds)
            if issues:
                context.metadata['unit_validation_issues'] = issues
            _add_unit_records(context.metadata, relabelled)
            record_handler_applied(context.metadata, self.name(), "normalize")

        enabled_extra = getattr(self, '_enabled_extra', set(self._extra))
        for name, handler in self._extra.items():
            if name not in enabled_extra:
                continue
            ds, records = handler.normalize(ds)
            _add_unit_records(context.metadata, records)
            record_handler_applied(context.metadata, self.name(), name)

        if getattr(self, '_enable_convert', False):
            ds, conversions = self._converter.convert(ds)
            _add_unit_records(context.metadata, conversions)
            record_handler_applied(context.metadata, self.name(), "convert")

        context.dataset = ds
        return context


def _add_unit_records(metadata: dict[str, Any], records: list[str]) -> None:
    """Add a unit handler's records to ``unit_conversions``; the list is made only when there are some."""
    if records:
        metadata.setdefault('unit_conversions', []).extend(records)
