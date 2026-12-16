# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The metadata-enrichment stage: attributes added by the conventions, and by the user.

``MetadataEnrichmentStage`` runs its handlers in the order its configuration
lists them. The default pipeline lists all four: the CF conventions, the ACDD
discovery attributes, the ACDD attributes worked out from the data, and the
user's own metadata. A configuration that lists none runs CF alone. The
conventions themselves are in ``senselib.conventions``; ``CFConvention`` and
``ACDDConvention`` are offered here as well.
"""

from ...conventions.cf import CFConvention
from ...conventions.acdd import ACDDConvention
from .stage import MetadataEnrichmentStage

__all__ = ["CFConvention", "ACDDConvention", "MetadataEnrichmentStage"]
