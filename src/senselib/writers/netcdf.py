# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Module for writing sensor data to netCDF files.
"""
import logging
from pathlib import Path

from typing import Any, Mapping

import numpy as np

from ..contracts import OptionSpec, Writer, WriteResult
from ..errors import WriterError
from .common.files import file_beside

logger = logging.getLogger(__name__)

_DATETIME_ENCODING_ATTRS = ("units", "calendar")


def _netcdf_name_with_slashes_replaced(name):
    """Return a netCDF-safe name by replacing slash separators."""
    if isinstance(name, str) and "/" in name:
        return name.replace("/", "_")
    return name


def _build_netcdf_name_map(ds) -> dict:
    """Build a rename map for names containing slashes."""
    names = []
    seen = set()
    for source_names in (ds.dims, ds.coords, ds.data_vars):
        for name in source_names:
            if name not in seen:
                names.append(name)
                seen.add(name)
    final_names = {}
    name_map = {}
    for name in names:
        safe_name = _netcdf_name_with_slashes_replaced(name)
        previous_name = final_names.get(safe_name)
        if previous_name is not None and previous_name != name:
            raise WriterError(
                "NetCDF name sanitization would create duplicate name "
                f"'{safe_name}' from '{previous_name}' and '{name}'. "
                "Please provide explicit variable mappings instead."
            )

        final_names[safe_name] = name
        if safe_name != name:
            name_map[name] = safe_name

    return name_map


def _validate_netcdf_names(ds):
    """Raise a clear error when dataset names cannot be written to netCDF."""
    invalid_names = []

    for kind, names in [
        ("dimension", ds.dims),
        ("coordinate", ds.coords),
        ("variable", ds.data_vars),
    ]:
        for name in names:
            if "/" in str(name):
                invalid_names.append((kind, name))

    if not invalid_names:
        return

    details = ", ".join(f"{kind} '{name}'" for kind, name in invalid_names)
    raise WriterError(
        "NetCDF output cannot be created because these names contain '/': "
        f"{details}. NetCDF/HDF5 uses '/' as a group separator. Rename or map "
        "these variables before writing, for example map 'cond0S/m' to "
        "'conductivity'. NetCDF name sanitization is enabled by default; if you "
        "disabled it, pass sanitize_names=True in the API or omit "
        "--no-sanitize-netcdf-names in the CLI to replace '/' with '_' "
        "automatically."
    )


def _dataset_with_netcdf_safe_names(ds):
    """Return a dataset with slash-containing names replaced by underscores."""
    name_map = _build_netcdf_name_map(ds)
    if not name_map:
        return ds

    renamed = ds.rename(name_map)
    for original_name, safe_name in name_map.items():
        if safe_name in renamed.data_vars or safe_name in renamed.coords:
            renamed[safe_name].attrs.setdefault("original_name", str(original_name))
    logger.info(
        "Sanitized %d NetCDF name(s) by replacing '/' with '_': %s",
        len(name_map),
        ", ".join(
            f"{original_name!r} -> {safe_name!r}"
            for original_name, safe_name in sorted(
                name_map.items(),
                key=lambda item: str(item[0]),
            )
        ),
    )
    return renamed


def _dataset_with_netcdf_safe_attrs(ds):
    """Return a shallow dataset copy with netCDF-compatible attributes."""

    def clean_attr_value(value):
        """Convert attribute values to netCDF-compatible types."""
        if isinstance(value, dict):
            import json

            return json.dumps(value)
        if value is None:
            return ""
        if isinstance(value, (list, tuple)) and len(value) > 0:
            try:
                str(value)
                return value
            except (TypeError, ValueError):
                import json

                return json.dumps(list(value))
        return value

    def clean_variable_metadata(var):
        """Return attrs and encoding safe for netCDF writing."""
        attrs = {
            attr_name: clean_attr_value(attr_value)
            for attr_name, attr_value in var.attrs.items()
        }
        encoding = dict(var.encoding)

        if np.issubdtype(var.dtype, np.datetime64):
            for attr_name in _DATETIME_ENCODING_ATTRS:
                if attr_name not in attrs:
                    continue
                encoding[attr_name] = attrs.pop(attr_name)
        return attrs, encoding

    safe = ds.copy(deep=False)
    safe.attrs = {
        attr_name: clean_attr_value(attr_value)
        for attr_name, attr_value in ds.attrs.items()
    }

    for var_name, var in ds.data_vars.items():
        attrs, encoding = clean_variable_metadata(var)
        safe[var_name].attrs = attrs
        safe[var_name].encoding = encoding

    for coord_name, coord in ds.coords.items():
        attrs, encoding = clean_variable_metadata(coord)
        safe[coord_name].attrs = attrs
        safe[coord_name].encoding = encoding

    return safe


class NetCdfWriter(Writer):
    """Writes a dataset to a netCDF file, atomically: on failure no partial file remains.

    The file is written beside the target and replaces it when it is complete.
    A file written over keeps its mode, and a link stays a link to the new file.
    """

    key = "netcdf"
    name = "netCDF"
    extension = ".nc"
    options = (
        OptionSpec("sanitize_names", bool, "Replace slashes in names with underscores (default yes).", True),
    )

    def write(self, dataset, target: Path, options: Mapping[str, Any] | None = None) -> WriteResult:
        """Write ``dataset`` to the netCDF file ``target``."""
        options = self.check_options(options)
        ds = dataset
        if options.get("sanitize_names", True):
            ds = _dataset_with_netcdf_safe_names(ds)
        else:
            _validate_netcdf_names(ds)
        safe_ds = _dataset_with_netcdf_safe_attrs(ds)

        output_path = Path(target)
        output_dir = (
            output_path.parent if output_path.parent != Path("") else Path(".")
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            with file_beside(output_path, suffix=output_path.suffix or ".nc") as temp_path:
                logger.info("Writing temporary netCDF file to '%s'", temp_path)
                safe_ds.to_netcdf(temp_path)
            logger.info("Wrote netCDF file to '%s'", output_path)
        except Exception as exc:
            if isinstance(exc, WriterError):
                raise
            raise WriterError(
                f"Could not write netCDF file '{target}': {exc}"
            ) from exc
        return WriteResult(target=output_path)
