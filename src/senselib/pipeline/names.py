# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Plain names that the pipeline's handlers look for: time and position.

These are the names the default mapping gives. They carry no domain meaning:
the medium a value was measured in is not part of a name.
"""

TIME = "time"
LATITUDE = "latitude"
LONGITUDE = "longitude"
DEPTH = "depth"
PRESSURE = "pressure"

__all__ = ["TIME", "LATITUDE", "LONGITUDE", "DEPTH", "PRESSURE"]
