# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Factory functions for creating pipelines.

This module provides convenience functions for creating common pipeline configurations.
The presets come from the package named in the pipeline defaults, and the stages
from a stage registry, by default SenseLib's.
"""

from __future__ import annotations
from typing import List, Optional, Dict

from .runner import Pipeline
from .stages import StageRegistry
from .config import PipelineConfig
from .defaults import defaults


def default_pipeline(registry: Optional[StageRegistry] = None) -> Pipeline:
    """
    Create the default pipeline: the stages of the 'default' preset, in its order.
    """
    config = PipelineConfig.from_resource("default")
    return create_pipeline(config=config, registry=registry)


def minimal_pipeline(registry: Optional[StageRegistry] = None) -> Pipeline:
    """
    Create a minimal pipeline: the stages of the 'minimal' preset, in its order.
    """
    config = PipelineConfig.from_resource("minimal")
    return create_pipeline(config=config, registry=registry)


def create_pipeline(
    stage_names: Optional[List[str]] = None,
    config: Optional[PipelineConfig] = None,
    registry: Optional[StageRegistry] = None,
) -> Pipeline:
    """
    Create a pipeline from stage names or configuration.
    """
    registry = registry or StageRegistry.get_instance()

    if config is not None:
        stages = []
        for stage_config in config.get_enabled_stages():
            stage = registry.get_stage(stage_config.name)

            if stage_config.config:
                stage.configure(stage_config.config)

            stages.append(stage)

        return Pipeline(stages)

    if stage_names is not None:
        stages = []
        for name in stage_names:
            stages.append(registry.get_stage(name))
        return Pipeline(stages)

    return default_pipeline(registry)


def list_available_pipelines(package: Optional[str] = None) -> Dict[str, str]:
    from importlib import resources

    package = package or defaults().preset_package
    profiles = resources.files(package)
    result: Dict[str, str] = {}

    for entry in profiles.iterdir():
        if not entry.name.endswith('.json'):
            continue
        name = entry.name[:-5]
        config = PipelineConfig.from_resource(name, package)
        stages = [stage.name for stage in config.get_enabled_stages()]
        description = " -> ".join(stages) if stages else "No stages configured"
        result[name] = description

    return dict(sorted(result.items()))


__all__ = [
    'default_pipeline',
    'minimal_pipeline',
    'create_pipeline',
    'list_available_pipelines',
]
