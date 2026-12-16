# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage-based processing pipelines.

A pipeline runs stages in the order its configuration lists them. Each stage
reads and returns a ``StageContext``, which holds the dataset and what the
stages record about it.
"""

from .base import Stage, StageContext
from .runner import Pipeline
from .config import PipelineConfig, StageConfig
from .stages import StageRegistry
from .interfaces import ITransformation, TransformationRecord
from .factory import create_pipeline, default_pipeline, list_available_pipelines, minimal_pipeline
from .defaults import PipelineDefaults, configure, defaults

__all__ = [
    "Stage",
    "StageContext",
    "Pipeline",
    "PipelineConfig",
    "StageConfig",
    "StageRegistry",
    "ITransformation",
    "TransformationRecord",
    "create_pipeline",
    "default_pipeline",
    "minimal_pipeline",
    "list_available_pipelines",
    "PipelineDefaults",
    "configure",
    "defaults",
]
