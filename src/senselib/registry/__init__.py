# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""SenseLib's plugin registry.

``plugins`` holds the plugin session, the built-in plugins and the discovery
of installed plugins, and ``detection`` finds the format of a file. The
registry uses only ``senselib.contracts`` and ``senselib.errors``. Importing
this package loads neither module.
"""
