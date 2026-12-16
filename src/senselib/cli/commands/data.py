# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Data processing commands (convert, show).

The processing protocol is valid JSON in every case: NumPy scalars and arrays
become plain numbers and lists, and numbers that are not finite become the
texts "NaN", "Infinity" and "-Infinity". It is put together before the output
is written, and written to a temporary file that is then moved into place, so
a failure leaves an existing protocol unchanged.
"""

import argparse
import json
import logging
import math
import os
import secrets
from datetime import date, datetime, timezone
from pathlib import Path

from ...errors import FormatDetectionError, OptionError
from ..paths import protocol_path
from .base import BaseCommand, CommandResult, tell, tell_all

logger = logging.getLogger(__name__)


def _parse_name_values(items, option: str) -> dict:
    """NAME=VALUE pairs from the command line; values stay text and each plugin converts them."""
    values = {}
    for item in items or []:
        if "=" not in item:
            raise OptionError(f"Invalid {option} value: {item}. Use NAME=VALUE, for example {option} delimiter=';'.")
        name, value = item.split("=", 1)
        name = name.strip().replace("-", "_")
        if not name or not name.isidentifier():
            raise OptionError(f"Invalid {option} name: {name!r}. Use a name such as delimiter.")
        values[name] = value
    return values


def _parse_mapping(items) -> dict:
    """``-m NAME=SOURCE`` as the mapping ``{SOURCE: NAME}``."""
    mapping = {}
    for item in items or []:
        if "=" not in item:
            raise OptionError(f"Invalid mapping format: {item}. Use NAME=SOURCE, for example -m temperature=T1.")
        name, source = item.split("=", 1)
        mapping[source.strip()] = name.strip()
    return mapping


def _parse_user_metadata(args):
    """Inline metadata JSON from --metadata, or None."""
    metadata_inline = getattr(args, 'metadata', None)
    if not metadata_inline:
        return None
    try:
        return json.loads(metadata_inline)
    except ValueError as exc:
        raise OptionError(f"--metadata is not valid JSON: {exc}. Give an object with the sections "
                          "\"global\" and \"variables\".") from exc


def _read(args: argparse.Namespace, session):
    """Read the input as the command line asks, and report what the reader and pipeline noted."""
    from ...api.functions import _read as read

    reading = read(
        args.input,
        args.input_format,
        options=_parse_name_values(getattr(args, "reader_args", None), "--reader-arg"),
        raw_only=args.raw_only,
        pipeline_profile=args.pipeline_profile,
        pipeline_file=args.pipeline_file,
        pipeline_apply_stages=args.pipeline_apply_stages,
        pipeline_skip_stages=args.pipeline_skip_stages,
        pipeline_apply_handlers=args.pipeline_apply_handlers,
        pipeline_skip_handlers=args.pipeline_skip_handlers,
        mapping=_parse_mapping(getattr(args, "mapping", None)) or None,
        metadata=_parse_user_metadata(args),
        metadata_file=getattr(args, "metadata_file", None),
        session=session,
    )
    tell_all(args, reading.diagnostics)
    return reading


def _build_writer_kwargs(args):
    """Build writer kwargs from CLI arguments."""
    writer_kwargs = _parse_name_values(getattr(args, "writer_args", None), "--writer-arg")
    if getattr(args, "sanitize_netcdf_names", None) is not None:
        writer_kwargs["sanitize_names"] = args.sanitize_netcdf_names
    return writer_kwargs


def _format_unit_conversions(conversions):
    """Normalize unit conversions into a per-variable mapping."""
    if not conversions:
        return None
    if isinstance(conversions, dict):
        return conversions
    if isinstance(conversions, list):
        by_var: dict[str, list[str]] = {}
        for item in conversions:
            if isinstance(item, str):
                if ": " in item:
                    var, conv = item.split(": ", 1)
                elif ":" in item:
                    var, conv = item.split(":", 1)
                    conv = conv.strip()
                else:
                    var, conv = "unknown", item
                by_var.setdefault(var, []).append(conv)
            else:
                by_var.setdefault("unknown", []).append(str(item))
        return by_var
    return conversions


def _protocol_text(
    metadata: dict | None,
    dataset,
    args: argparse.Namespace,
    command: str,
) -> str:
    """The processing protocol as JSON text, ready to be written."""
    protocol = {
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "command": command,
        "input_file": getattr(args, "input", None),
        "output_file": getattr(args, "output", None),
        "output_format": getattr(args, "output_format", None),
        "pipeline_profile": getattr(args, "pipeline_profile", None),
        "pipeline_file": getattr(args, "pipeline_file", None),
        "pipeline_apply_stages": getattr(args, "pipeline_apply_stages", None),
        "pipeline_skip_stages": getattr(args, "pipeline_skip_stages", None),
        "pipeline_apply_handlers": getattr(args, "pipeline_apply_handlers", None),
        "pipeline_skip_handlers": getattr(args, "pipeline_skip_handlers", None),
        "raw_only": getattr(args, "raw_only", False),
        "reader_args": getattr(args, "reader_args", None),
    }

    if metadata:
        protocol["stages_applied"] = metadata.get("stages_applied")
        protocol["handlers_applied"] = metadata.get("handlers_applied")
        protocol["variable_mappings"] = metadata.get("variable_mappings")
        protocol["derived_parameters"] = metadata.get("derived_parameters")
        protocol["transformations"] = metadata.get("transformations")
        unit_conversions = _format_unit_conversions(metadata.get("unit_conversions"))
        if unit_conversions is not None:
            protocol["unit_conversions"] = unit_conversions
        protocol["unit_validation_issues"] = metadata.get("unit_validation_issues")
        protocol["warnings"] = metadata.get("warnings")

        registry = metadata.get("_metadata_registry")
        if registry is not None and hasattr(registry, "to_dict"):
            protocol["metadata_registry"] = registry.to_dict()
            if hasattr(registry, "sources"):
                protocol["metadata_sources"] = registry.sources()

    try:
        protocol["data_variables"] = list(dataset.data_vars)
        protocol["coordinates"] = list(dataset.coords)
        protocol["dimensions"] = dict(dataset.sizes)
    except Exception:
        logger.debug("Failed to attach dataset structure to processing protocol", exc_info=True)

    return json.dumps(_json_value(protocol), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _json_value(value):
    """``value`` as JSON can hold it, converted explicitly.

    Mappings get text keys, sequences and sets become lists (sets sorted),
    NumPy scalars and arrays become Python numbers and lists, numbers that are
    not finite become "NaN", "Infinity" or "-Infinity", times become ISO 8601
    text, and anything else becomes its text.
    """
    import numpy as np

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.generic) and not isinstance(value, (np.datetime64, np.timedelta64)):
        return _json_value(value.item())
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_json_value(item) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.datetime64):
        return str(np.datetime_as_string(value))
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    return str(value)


def _write_in_place(path: Path, text: str) -> None:
    """Write ``text`` to a new file next to ``path`` and move it to ``path``.

    ``path`` is then the old file or the whole new one, never a part. A link
    at ``path`` is replaced by the file, not written through.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    created = False
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            created = True
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        if created:
            temporary.unlink(missing_ok=True)
        raise


def _format_example_value(value) -> str:
    """Format one scalar preview value without verbose dtype wrappers."""
    try:
        import numpy as np
    except Exception:
        np = None

    if np is not None:
        if isinstance(value, np.datetime64):
            return np.datetime_as_string(value)
        if isinstance(value, np.timedelta64):
            return str(value)
        if isinstance(value, np.generic):
            value = value.item()

    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _example_selector(array, max_values: int) -> tuple[dict, str, int]:
    """Return a small indexer and sampled dimension for an array preview."""
    if not array.dims:
        return {}, "", 1

    sample_dim = "time" if "time" in array.dims else array.dims[-1]
    sample_count = min(int(array.sizes[sample_dim]), max_values)
    indexer = {}
    for dim in array.dims:
        if dim == sample_dim:
            indexer[dim] = slice(0, sample_count)
        else:
            indexer[dim] = 0
    return indexer, sample_dim, sample_count


def _format_example_selector(array, indexer: dict, sample_dim: str) -> str:
    """Describe the small indexer used for an example preview."""
    if not array.dims:
        return ""

    parts = []
    for dim in array.dims:
        selector = indexer[dim]
        if dim == sample_dim:
            parts.append(f"{dim}=0:{selector.stop}")
            continue

        label = "0"
        if dim in array.coords and array.coords[dim].size:
            try:
                label = _format_example_value(array.coords[dim].isel({dim: 0}).values)
            except Exception:
                label = "0"
        parts.append(f"{dim}={label}")
    return ", ".join(parts)


def _format_array_example(name: str, array, max_values: int = 5) -> str:
    """Format a bounded example line for one xarray coordinate or variable."""
    indexer, sample_dim, _sample_count = _example_selector(array, max_values)
    subset = array.isel(indexer) if indexer else array

    try:
        values = subset.values
    except Exception as exc:
        return f"  {name}: <failed to read preview: {exc}>"

    try:
        import numpy as np
        flat = np.asarray(values).reshape(-1)
    except Exception:
        flat = [values]

    preview = ", ".join(
        _format_example_value(value)
        for value in list(flat)[:max_values]
    )
    selector_text = _format_example_selector(array, indexer, sample_dim)
    selector_text = f" [{selector_text}]" if selector_text else ""
    return (
        f"  {name}{selector_text}: dims={array.dims}, "
        f"shape={tuple(array.shape)}, values=[{preview}]"
    )


def _print_dataset_example(dataset, max_values: int = 5) -> None:
    """Print bounded examples without materializing the whole Dataset."""
    print(f"Example values (up to {max_values} values per variable):")

    if dataset.coords:
        print("\nCoordinates:")
        for name, array in dataset.coords.items():
            print(_format_array_example(name, array, max_values=max_values))

    if dataset.data_vars:
        print("\nData variables:")
        for name, array in dataset.data_vars.items():
            print(_format_array_example(name, array, max_values=max_values))


class ConvertCommand(BaseCommand):
    """Read a file, run the pipeline, and write the result."""

    def execute(self, args: argparse.Namespace) -> CommandResult:
        """Execute convert command."""
        from ...api.io import DataIOManager

        # The router has checked that no file written is a file read (cli.paths).
        protocol = protocol_path("convert", args)

        io = DataIOManager(self.session)
        try:
            # Checked before the input is read: an output no writer takes is wrong usage.
            io.find_writer(Path(args.output), args.output_format)
        except FormatDetectionError as exc:
            raise OptionError(str(exc)) from exc

        reading = _read(args, self.session)
        data = reading.dataset
        text = _protocol_text(reading.metadata, data, args, "convert") if protocol is not None else None
        result = io.write(data, args.output, format_hint=args.output_format, options=_build_writer_kwargs(args))
        for loss in result.losses:
            tell(args, "info", loss)
        tell_all(args, result.diagnostics)

        if protocol is not None:
            _write_in_place(protocol, text)

        tell(args, "info", f"Wrote {result.target} from {args.input} (read as '{reading.key}').")
        return CommandResult(success=True)


class ShowCommand(BaseCommand):
    """Show a file's contents on stdout, after the pipeline."""

    def execute(self, args: argparse.Namespace) -> CommandResult:
        """Execute show command."""
        protocol = protocol_path("show", args)

        reading = _read(args, self.session)
        data = reading.dataset
        text = _protocol_text(reading.metadata, data, args, "show") if protocol is not None else None

        if args.schema == 'summary':
            print(data)
        elif args.schema == 'info':
            data.info()
        elif args.schema == 'example':
            _print_dataset_example(data)

        if protocol is not None:
            _write_in_place(protocol, text)
        return CommandResult(success=True)
