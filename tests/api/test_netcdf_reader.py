# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in netCDF reader reads the root group, and refuses a file with groups by their names.

The names in the message are checked against the groups that netCDF4 lists
for the same file.
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest
import xarray as xr

import senselib
from senselib.contracts import SourceRef
from senselib.errors import ReaderError
from senselib.readers.netcdf import NetCdfReader


def inventory(path) -> list[str]:
    """Every group below the root as netCDF4 lists it, each followed by the groups below it."""
    def walk(group):
        for child in group.groups.values():
            yield child.path
            yield from walk(child)

    with netCDF4.Dataset(path) as root:
        return list(walk(root))


def root_only(path):
    xr.Dataset({"samples": ("i", [11.0, 12.0])}).to_netcdf(path, engine="netcdf4")


def group_only(path):
    xr.Dataset({"samples": ("i", [11.0, 12.0])}).to_netcdf(path, group="instrument", engine="netcdf4")


def mixed(path):
    xr.Dataset({"air": ("i", [1.0, 2.0])}).to_netcdf(path, engine="netcdf4")
    xr.Dataset({"samples": ("i", [11.0, 12.0])}).to_netcdf(path, group="instrument", mode="a", engine="netcdf4")


def nested(path):
    with netCDF4.Dataset(path, "w") as root:
        root.createDimension("i", 2)
        root.createVariable("air", "f8", ("i",))[:] = [1.0, 2.0]
        inner = root.createGroup("ship").createGroup("mast")
        inner.createDimension("j", 1)
        inner.createVariable("wind", "f8", ("j",))[:] = [7.0]
        root.createGroup("notes").title = "only an attribute"


def test_a_file_without_groups_is_read_whole(tmp_path):
    path = tmp_path / "root.nc"
    root_only(path)
    assert inventory(path) == []
    dataset = NetCdfReader().read(SourceRef(path)).dataset
    np.testing.assert_array_equal(dataset["samples"].values, [11.0, 12.0])


def test_a_classic_file_is_read(tmp_path):
    path = tmp_path / "classic.nc"
    xr.Dataset({"samples": ("i", [11.0, 12.0])}).to_netcdf(path, format="NETCDF3_CLASSIC")
    assert NetCdfReader().read(SourceRef(path)).dataset["samples"].size == 2


@pytest.mark.parametrize("make, groups", [
    (group_only, ["/instrument"]),
    (mixed, ["/instrument"]),
    (nested, ["/ship", "/ship/mast", "/notes"]),
])
def test_a_file_with_groups_stops_with_their_names(tmp_path, make, groups):
    path = tmp_path / "groups.nc"
    make(path)
    assert inventory(path) == groups
    with pytest.raises(ReaderError) as raised:
        NetCdfReader().read(SourceRef(path))
    named = f"the group {groups[0]}" if len(groups) == 1 else f"the groups {', '.join(groups)}"
    assert str(raised.value).startswith(f"groups.nc has {named}. SenseLib reads only the root group of a netCDF "
                                        "file, and the data in the groups would be left out. To read a group, save "
                                        "it as a file of its own, for example with xarray: ")
    with pytest.raises(ReaderError, match="reads only the root group"):
        senselib.read(path)


def test_the_example_in_the_message_reads_the_group(tmp_path):
    path = tmp_path / "groups.nc"
    group_only(path)
    with xr.open_dataset(path, group="instrument") as group:
        group.to_netcdf(tmp_path / "instrument.nc")
    np.testing.assert_array_equal(senselib.read(tmp_path / "instrument.nc")["samples"].values, [11.0, 12.0])
