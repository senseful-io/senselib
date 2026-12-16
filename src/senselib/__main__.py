# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Where ``senselib`` and ``python -m senselib`` start.

Only the router is imported here; each command imports what it needs when it runs.
"""

import sys

from .cli.router import CLIRouter


def main() -> None:
    """Run the command line in ``sys.argv`` and exit with its code.

    The code is 0 on success, 1 when the command failed and said why on
    stderr, and 2 when the command line itself was wrong.
    """
    sys.exit(CLIRouter().route_and_execute(sys.argv[1:]))


if __name__ == "__main__":
    main()
