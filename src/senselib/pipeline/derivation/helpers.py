# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Derivation utilities.

Helpers for selecting numbered input variables and validating units. The
tables come from the knowledge package in the pipeline defaults.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple
import re

import xarray as xr

from ..defaults import defaults, table
from ..units.tables import get_unit_aliases, get_unit_normalizations


def get_input_units() -> Dict[str, List[str]]:
    """Accepted input units per parameter, for the derivation runner's unit guard."""
    return _input_units(defaults().knowledge_package)


@lru_cache(maxsize=8)
def _input_units(package: str) -> Dict[str, List[str]]:
    data = table("pipeline/derivation/input_units.json")
    if not isinstance(data, dict):
        return {}
    return {
        str(k): [str(v).lower() for v in values]
        for k, values in data.items()
        if isinstance(values, list)
    }


def list_variants(dataset: xr.Dataset, base: str) -> List[str]:
    """Return available variable variants like base, base_1, base_2 (sorted)."""
    names: List[str] = []
    if base in dataset.data_vars:
        names.append(base)
    pattern = re.compile(rf"^{re.escape(base)}_(\d+)$")
    numbered: List[Tuple[int, str]] = []
    for name in dataset.data_vars:
        match = pattern.match(name)
        if match:
            numbered.append((int(match.group(1)), name))
    for _, name in sorted(numbered, key=lambda item: item[0]):
        names.append(name)
    return names


@lru_cache(maxsize=8)
def _unit_tables(package: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    return get_unit_aliases(), get_unit_normalizations()


def canonical_unit(unit: str) -> str:
    aliases, normalizations = _unit_tables(defaults().knowledge_package)
    raw = str(unit).strip()
    aliased = aliases.get(raw, raw)
    normalized = normalizations.get(aliased, aliased)
    return str(normalized).strip().lower()


__all__ = ["get_input_units", "list_variants", "canonical_unit"]
