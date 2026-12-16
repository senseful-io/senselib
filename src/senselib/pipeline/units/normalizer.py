# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Unit normalizer.

Normalizes known unit variants to preferred CF-like strings, and reports units
that are missing or differ from the expected ones.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import xarray as xr

from .tables import _base_name, get_expected_units, get_unit_normalizations

logger = logging.getLogger(__name__)


class UnitNormalizer:
    """Bring units to their preferred spelling, and check them against the expected units.

    Parameters
    ----------
    strict : bool, default False
        Raise ``ValueError`` at the first problem, instead of a warning.
    auto_convert : bool, default True
        Rewrite each unit that has a preferred spelling to that spelling.
    custom_conversions : dict of str to str, optional
        More spellings, each with its preferred one, on top of the package's table.
    expected_units : dict of str to str, optional
        The unit expected for each variable name. The package's table when not given or empty.
    """

    def __init__(self, strict: bool = False, auto_convert: bool = True,
                 custom_conversions: dict[str, str] | None = None,
                 expected_units: dict[str, str] | None = None) -> None:
        self.strict = strict
        self.auto_convert = auto_convert
        self.expected_units = expected_units or get_expected_units()
        self.unit_normalizations = get_unit_normalizations()
        if custom_conversions:
            self.unit_normalizations.update(custom_conversions)

    def normalize(self, ds: xr.Dataset) -> tuple[xr.Dataset, list[str], list[str]]:
        """Rewrite units to their preferred spelling, and report the ones that are missing or unexpected.

        Each data variable is looked at once, in order, and gets one of three treatments. Without
        ``units``, it is reported if a unit is expected for its name. With a unit that has a
        preferred spelling, and ``auto_convert`` on, the unit is rewritten. Any other unit is
        compared with the unit expected for the name, if there is one. Names are looked up
        without a number suffix, so ``temperature_2`` finds the entry for ``temperature``.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset. Units are rewritten in place.

        Returns
        -------
        ds : xarray.Dataset
            The same dataset.
        issues : list of str
            One message for each unit that is missing or differs from the expected one.
        relabelled : list of str
            One entry ``"name: old -> new"`` for each unit rewritten.

        Raises
        ------
        ValueError
            In strict mode, at the first issue, with its message.
        """
        issues: list[str] = []
        relabelled: list[str] = []
        for name in ds.data_vars:
            attrs = ds[name].attrs
            if 'units' not in attrs:
                self._check_missing(name, issues)
            elif self.auto_convert and attrs['units'] in self.unit_normalizations:
                relabelled.append(self._relabel(name, attrs))
            else:
                self._check_expected(name, attrs['units'], issues)
        return ds, issues, relabelled

    def _check_missing(self, name: str, issues: list[str]) -> None:
        """Report a variable without units when a unit is expected for it."""
        expected = self.expected_units.get(_base_name(name))
        if expected:
            self._report(issues, f"Variable '{name}' missing units attribute (expected: {expected})")

    def _relabel(self, name: str, attrs: dict[str, Any]) -> str:
        """Write the preferred spelling of a variable's unit, and return the entry that records it."""
        unit = attrs['units']
        preferred = self.unit_normalizations[unit]
        attrs['units'] = preferred
        logger.debug("Relabelled units for '%s': %s -> %s", name, unit, preferred)
        return f"{name}: {unit} -> {preferred}"

    def _check_expected(self, name: str, unit: object, issues: list[str]) -> None:
        """Report a unit that differs from the unit expected for the variable's name."""
        key = _base_name(name)
        if key not in self.expected_units:
            return
        expected = self.expected_units[key]
        if unit != expected:
            self._report(issues, f"Variable '{name}' has unit '{unit}' but expected '{expected}'")

    def _report(self, issues: list[str], msg: str) -> None:
        """Add an issue, and raise it in strict mode; otherwise warn and go on."""
        issues.append(msg)
        if self.strict:
            raise ValueError(msg)
        # Python's default display of a warning prints this source line under it, so its text is output: keep it.
        warnings.warn(msg)
        logger.debug(msg)
