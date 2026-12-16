# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The metadata-extraction stage: what the file says about itself, gathered for the stages after it.

``AttributeMetadataExtractor`` reads the attributes of each variable, and
``GlobalAttributeMetadataExtractor`` those of the dataset.
``MetadataExtractionRunner`` runs several extractors and merges what they find,
and ``MetadataExtractionStage`` runs it in the pipeline.
"""

from .attribute_extractor import AttributeMetadataExtractor
from .global_attribute_extractor import GlobalAttributeMetadataExtractor
from .extraction_runner import MetadataExtractionRunner
from .stage import MetadataExtractionStage

__all__ = [
    "AttributeMetadataExtractor",
    "GlobalAttributeMetadataExtractor",
    "MetadataExtractionRunner",
    "MetadataExtractionStage",
]
