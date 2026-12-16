# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in netCDF reader: a netCDF file, classic or netCDF-4, as an xarray Dataset.

Only the root group is read. A netCDF-4 file with groups stops the reading
with the names of its groups, since their contents would be left out.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..contracts import Reader, ReadResult, SourceRef
from ..errors import ReaderError


class NetCdfReader(Reader):
    """Reads the root group of a netCDF file into memory.

    The whole file is loaded and closed again, so that it can be overwritten
    or removed once it has been read. A file with groups is refused.
    """

    key = "netcdf"
    name = "netCDF"
    extensions = (".nc", ".nc4", ".netcdf")

    @classmethod
    def sniff(cls, path: Path, head: bytes) -> float | None:
        """Recognize a netCDF file by its first bytes, whatever its name.

        Parameters
        ----------
        path : Path
            The file.
        head : bytes
            The file's first bytes.

        Returns
        -------
        float or None
            0.9 for the signature of netCDF classic or of HDF5, which netCDF-4 is
            stored in; None for anything else.
        """
        return 0.9 if head.startswith((b"CDF", b"\x89HDF")) else None

    def read(self, source: SourceRef, options: Mapping[str, Any] | None = None) -> ReadResult:
        """Read the file.

        Parameters
        ----------
        source : SourceRef
            The file to read.
        options : mapping, optional
            None; this reader has no options.

        Returns
        -------
        ReadResult
            The file's dataset, with its own names and attributes.

        Raises
        ------
        ReaderError
            If xarray cannot open the file, or the file has groups.
        """
        import xarray as xr

        self.check_options(options)
        groups = _groups(source.path)
        if groups:
            first = groups[0].lstrip("/")
            named = f"the group {groups[0]}" if len(groups) == 1 else f"the groups {', '.join(groups)}"
            raise ReaderError(f"{source.path.name} has {named}. SenseLib reads only the root "
                              "group of a netCDF file, and the data in the groups would be left out. To read a "
                              "group, save it as a file of its own, for example with xarray: "
                              f"xr.open_dataset(FILE, group=\"{first}\").to_netcdf(\"{first.replace('/', '-')}.nc\")")
        try:
            with xr.open_dataset(source.path) as opened:
                dataset = opened.load()
        except Exception as exc:
            raise ReaderError(f"{source.path.name} could not be read as netCDF: {exc}") from exc
        return ReadResult(dataset=dataset)


def _groups(path: Path) -> list[str]:
    """The full names of the file's groups below the root, such as ``/instrument`` and ``/instrument/raw``.

    Empty when the file has none, is netCDF classic, or cannot be opened by
    netCDF4; xarray then reports a file it cannot read either.
    """
    import netCDF4

    try:
        with netCDF4.Dataset(path, "r") as root:
            found: list[str] = []
            _walk(root, found)
            return found
    except OSError:
        return []


def _walk(group, found: list[str]) -> None:
    """Each group below ``group``, followed by the groups below it, in the order of the file."""
    for child in group.groups.values():
        found.append(child.path)
        _walk(child, found)
