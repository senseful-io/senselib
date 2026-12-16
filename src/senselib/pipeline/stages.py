# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Stage registry for discovering and managing stages.

Built-in stages are SenseLib's own. Plugin stages come from the plugin
session: packages in ``senselib.plugins`` with ``@step``, one entry point per
stage in ``senselib.stages``, or a stage registered in the running process.
"""

from __future__ import annotations
import importlib
from typing import Dict, List, Type, Optional
import logging

from .base import Stage

logger = logging.getLogger(__name__)

# Built-in stages, imported only when used.
BUILTIN_STAGES: Dict[str, str] = {
    "mapping": "senselib.pipeline.mapping.stage:MappingStage",
    "unit_handling": "senselib.pipeline.units.stage:UnitHandlingStage",
    "transformation": "senselib.pipeline.transformation.stage:TransformationStage",
    "derivation": "senselib.pipeline.derivation.stage:DerivationStage",
    "metadata_extraction": "senselib.pipeline.metadata_extraction.stage:MetadataExtractionStage",
    "metadata_enrichment": "senselib.pipeline.metadata_enrichment.stage:MetadataEnrichmentStage",
    "validation": "senselib.pipeline.validation.stage:ValidationStage",
    "finalization": "senselib.pipeline.finalization.stage:FinalizationStage",
}


class StageRegistry:
    """
    Registry for discovering and managing available stages.

    Stages are SenseLib's built-in ones, plus plugin stages from the plugin
    session. A plugin stage cannot replace a built-in one.
    """

    _instance: Optional['StageRegistry'] = None

    DEFAULT_STAGE_NAMES = list(BUILTIN_STAGES)

    def __init__(self, session=None):
        self._session = session
        self._stages: Dict[str, Type[Stage]] = {}
        self._builtin_stages: Dict[str, Type[Stage]] = {}
        self._discover_stages()

    @classmethod
    def get_instance(cls) -> 'StageRegistry':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    @classmethod
    def default_stage_names(cls) -> List[str]:
        """Return the default stage names (without forcing discovery)."""
        return list(cls.DEFAULT_STAGE_NAMES)

    def _discover_stages(self) -> None:
        self._discover_builtin_stages()
        from ..registry.plugins import default_session

        session = self._session or default_session()
        for entry in session.registry("step").entries():
            if entry.status != "ok":
                logger.warning("Stage plugin '%s' cannot be used: %s %s", entry.key, entry.status, entry.problem)
                continue
            if entry.key in self._builtin_stages:
                logger.warning("Stage plugin '%s' has the name of a built-in stage and is not used.", entry.key)
                continue
            if not (isinstance(entry.obj, type) and issubclass(entry.obj, Stage)):
                logger.warning("Stage plugin '%s' is not a Stage subclass and is not used.", entry.key)
                continue
            self._stages[entry.key] = entry.obj
            logger.debug("Discovered stage '%s' from %s", entry.key, entry.source)

    def _discover_builtin_stages(self) -> None:
        for name, target in BUILTIN_STAGES.items():
            module_name, _, class_name = target.partition(":")
            stage_class = getattr(importlib.import_module(module_name), class_name)
            self._builtin_stages[name] = stage_class
            self._stages[name] = stage_class
            logger.debug(f"Registered built-in stage '{name}'")

    def register(self, name: str, stage_class: Type[Stage]) -> None:
        if name in self._stages:
            raise ValueError(f"Stage '{name}' is already registered")
        if not issubclass(stage_class, Stage):
            raise ValueError("stage_class must be a Stage subclass")
        self._stages[name] = stage_class
        logger.debug(f"Manually registered stage '{name}'")

    def get_stage(self, name: str, **kwargs) -> Stage:
        if name not in self._stages:
            raise ValueError(
                f"Unknown stage '{name}'. Available stages: {', '.join(self.list_stages())}"
            )
        stage_class = self._stages[name]
        return stage_class(**kwargs)

    def get_stage_class(self, name: str) -> Type[Stage]:
        """Return the stage class without instantiating it."""
        if name not in self._stages:
            raise ValueError(
                f"Unknown stage '{name}'. Available stages: {', '.join(self.list_stages())}"
            )
        return self._stages[name]

    def list_stages(self) -> List[str]:
        return sorted(self._stages.keys())

    def list_builtin_stages(self) -> List[str]:
        return sorted(self._builtin_stages.keys())

    def list_plugin_stages(self) -> List[str]:
        return sorted(set(self._stages.keys()) - set(self._builtin_stages.keys()))

    def has_stage(self, name: str) -> bool:
        return name in self._stages

    def describe(self) -> str:
        lines = [f"Built-in stages ({len(self._builtin_stages)}):"]
        for name in self.list_builtin_stages():
            stage = self.get_stage(name)
            lines.append(f"  - {name} ({stage.__class__.__name__})")

        plugin_stages = self.list_plugin_stages()
        if plugin_stages:
            lines.append(f"Plugin stages ({len(plugin_stages)}):")
            for name in plugin_stages:
                stage = self.get_stage(name)
                lines.append(f"  - {name} ({stage.__class__.__name__})")

        return "\n".join(lines)


__all__ = ["StageRegistry", "BUILTIN_STAGES"]
