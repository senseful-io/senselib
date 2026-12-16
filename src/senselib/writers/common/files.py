# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Writing a file whole or not at all."""

from __future__ import annotations

import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_beside(target: Path, suffix: str | None = None) -> Iterator[Path]:
    """A new empty file in the folder of ``target``, which replaces ``target`` when the block ends without an error.

    When ``target`` is a link, the file it points to is replaced and the link
    stays. A file already there gives the new file its mode before it is
    replaced; a file that is new follows the umask. When the block raises, the
    new file is removed, and a file already there stays as it was. The new
    file's name ends in ``.tmp`` and ``suffix``, by default the target's.
    """
    target = Path(os.path.realpath(target))
    suffix = target.suffix if suffix is None else suffix
    while True:
        staged = target.parent / f".{target.name}.{secrets.token_hex(4)}.tmp{suffix}"
        try:
            os.close(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        except FileExistsError:
            continue
        break
    try:
        yield staged
        try:
            mode = stat.S_IMODE(os.stat(target).st_mode)
        except FileNotFoundError:
            pass
        else:
            os.chmod(staged, mode)
        os.replace(staged, target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
