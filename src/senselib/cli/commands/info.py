# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``list`` command: what is installed, with the status of each plugin.

The rows are gathered first, then filtered and sorted, then printed as a
table, CSV or JSON. A plugin that cannot be used is listed with its problem
and does not stop the listing, so ``--output json`` stays valid.
"""

from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
from typing import Any

from .base import BaseCommand, CommandResult

# Each plural on the command line, and the kind of plugin it lists.
KINDS = {'readers': 'reader', 'writers': 'writer', 'plotters': 'plotter', 'steps': 'step'}
# The flag that passes an option to each kind of plugin.
_OPTION_FLAGS = {"reader": "--reader-arg", "writer": "--writer-arg", "plotter": "--plotter-arg"}
_FIELDS_SEARCHED = ("name", "key", "extension")

_Row = dict[str, Any]


class ListCommand(BaseCommand):
    """Lists readers, writers, plotters and steps, or the pipeline's stages or profiles."""

    def execute(self, args: argparse.Namespace) -> CommandResult:
        """Print the listing the command line asks for on stdout.

        Parameters
        ----------
        args : argparse.Namespace
            The parsed command line.

        Returns
        -------
        CommandResult
            Success; a listing does not fail because of a plugin.
        """
        rows = _filtered_and_sorted(self._rows(args.resource_type), args)
        if args.output == "json":
            print(json.dumps(rows, indent=2, default=str))
        elif args.output == "csv":
            _print_csv(rows, args)
        else:
            _print_table(rows, args)
        return CommandResult(success=True)

    def _rows(self, resource_type: str) -> list[_Row]:
        if resource_type == "pipeline-stages":
            return _stage_rows()
        if resource_type == "pipeline-profiles":
            return _profile_rows()
        return self._plugin_rows(resource_type)

    def _plugin_rows(self, resource_type: str) -> list[_Row]:
        """Readers, writers, plotters and steps with their status; for ``all``, also packages that failed to load."""
        from ...api import functions as api

        rows = []
        for plural, kind in KINDS.items():
            if resource_type not in ("all", plural):
                continue
            for entry in api._listing(kind, self.session):
                rows.append({
                    "name": entry["name"],
                    "key": entry["key"],
                    "type": kind,
                    "extension": ", ".join(entry["extensions"]),
                    "extensions": entry["extensions"],
                    "status": entry["status"],
                    "origin": entry["origin"],
                    "source": entry["distribution"] or entry["source"],
                    "class": entry["class_name"],
                    "is_plugin": entry["is_plugin"],
                    "problem": entry["problem"],
                    "options": entry["options"],
                })
        if resource_type == "all":
            for problem in self.session.problems():
                rows.append({
                    "name": problem.name, "key": problem.name, "type": "package", "extension": "",
                    "extensions": [], "status": problem.status.value, "origin": "native",
                    "source": problem.distribution or problem.name, "class": "", "is_plugin": True,
                    "problem": problem.problem, "options": [],
                })
        return rows


def _stage_rows() -> list[_Row]:
    """The pipeline's stages, built in and from plugins."""
    from ...pipeline.stages import StageRegistry

    registry = StageRegistry()
    builtin = set(registry.list_builtin_stages())
    rows = []
    for name in registry.list_stages():
        stage_class = registry.get_stage_class(name)
        rows.append({
            "name": name, "key": name, "type": "stage", "extension": "",
            "status": "ok", "origin": "builtin" if name in builtin else "plugin",
            "class": f"{stage_class.__module__}.{stage_class.__qualname__}",
            "is_plugin": name not in builtin, "problem": "", "options": [],
        })
    return rows


def _profile_rows() -> list[_Row]:
    """The built-in pipeline profiles, each with the stages it runs."""
    from ...api.functions import PROFILES
    from ...pipeline import PipelineConfig

    rows = []
    for name in PROFILES:
        stages = [stage.name for stage in PipelineConfig.from_resource(name).pipeline if stage.enabled]
        rows.append({
            "name": name, "key": name, "type": "profile", "extension": "", "status": "ok",
            "origin": "builtin", "class": ", ".join(stages), "is_plugin": False, "problem": "",
            "options": [], "stages": stages,
        })
    return rows


def _filtered_and_sorted(rows: list[_Row], args: argparse.Namespace) -> list[_Row]:
    """The rows whose name, key or extension holds ``--filter``, in the order ``--sort`` and ``--reverse`` ask."""
    text = (args.filter or "").lower()
    if text:
        rows = [row for row in rows if any(text in str(row.get(field, "")).lower() for field in _FIELDS_SEARCHED)]
    return sorted(rows, key=lambda row: (str(row.get(args.sort, "")).lower(), row.get("key", "")),
                  reverse=args.reverse)


def _columns(rows: list[_Row], args: argparse.Namespace) -> list[tuple[str, str]]:
    """The columns to show, as (title, field): fewer for one kind of row, the class with ``--list-details``."""
    columns = [("Name", "name"), ("Key", "key")]
    if args.resource_type == "all":
        columns.append(("Type", "type"))
    if any(row.get("extension") for row in rows):
        columns.append(("Extension", "extension"))
    if args.resource_type == "pipeline-profiles":
        columns.append(("Stages", "class"))
    else:
        columns += [("Status", "status"), ("Source", "source")]
        if getattr(args, "list_details", False):
            columns.append(("Class", "class"))
    return columns


def _print_csv(rows: list[_Row], args: argparse.Namespace) -> None:
    """The rows as CSV, with the columns of the table; with ``--list-details``, also origin and problem."""
    fields = [field for _title, field in _columns(rows, args)]
    if getattr(args, "list_details", False):
        fields += ["origin", "problem"]
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    if not args.no_header:
        writer.writeheader()
    writer.writerows(rows)
    print(text.getvalue().rstrip())


def _print_table(rows: list[_Row], args: argparse.Namespace) -> None:
    """The rows as a table; then, as asked, each plugin's options, the problems, and the count."""
    if not rows:
        print("No resources found matching the criteria.")
        return
    header = not args.no_header
    for line in _table(_columns(rows, args), rows, header):
        print(line)
    if getattr(args, "list_details", False):
        for line in _option_lines(rows):
            print(line)
    problems = [row for row in rows if row.get("problem") and row.get("status") != "shadowed"]
    if problems and header:
        print()
        for row in problems:
            print(f"{row['key']} ({row['type']}, {row['source']}): {row['status']}: {row['problem']}")
    if header:
        plugins = sum(1 for row in rows if row.get("is_plugin", False))
        print(f"\nTotal: {len(rows)}" + (f" ({plugins} from plugins)" if plugins else ""))
        if args.filter:
            print(f"Filtered by: '{args.filter}'")


def _table(columns: list[tuple[str, str]], rows: list[_Row], header: bool) -> list[str]:
    """The lines of a table framed by borders; the titles at the top when ``header``, and the closing border."""
    cells = [[str(row.get(field) or "") for _title, field in columns] for row in rows]
    widths = [max([len(title)] + [len(line[i]) for line in cells]) for i, (title, _field) in enumerate(columns)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(values: list[str]) -> str:
        return "|" + "".join(f" {value:<{width}} |" for value, width in zip(values, widths))

    lines = [border, line([title for title, _field in columns]), border] if header else []
    lines += [line(values) for values in cells]
    if header:
        lines.append(border)
    return lines


def _option_lines(rows: list[_Row]) -> list[str]:
    """One line per option of each plugin: how to pass it, its default and its help."""
    lines = []
    for row in rows:
        for option in row.get("options") or []:
            default = "" if option["default"] is None else f" (default {option['default']})"
            flag = _OPTION_FLAGS.get(row["type"], "")
            lines.append(f"{row['key']}: {flag} {option['name']}=…{default}  {option['help']}".rstrip())
    return lines
