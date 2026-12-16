# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Metadata conventions: CF, ACDD and the user's own metadata."""

from .cf import CFConvention
from .acdd import ACDDConvention
from .acdd_auto import AcddAutoMetadata
from .user_metadata import UserMetadataHandler

__all__ = ["CFConvention", "ACDDConvention", "AcddAutoMetadata", "UserMetadataHandler"]
