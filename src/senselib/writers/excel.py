# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in Excel writer: a dataset as one sheet. Needs the ``excel`` extra (openpyxl).

Text in the values, the names of the variables and the coordinates is stored
as text, also when it starts with = or reads as an error value such as #N/A,
which openpyxl would otherwise store as a formula or an error. The file is
written beside the target and replaces it only when it is complete, so a
failure leaves a file already there as it was. A file already there keeps its
mode, and a link stays a link to the new file.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..contracts import OptionSpec, Writer, WriteResult
from ..errors import DependencyError, OptionError
from .common.files import file_beside

logger = logging.getLogger(__name__)

# What an Excel file cannot keep, reported with every write.
LOSS = "Units, attributes and other metadata are not kept in Excel; only names and values are."


class ExcelWriter(Writer):
    """Writes the dataset as one sheet, with one row per combination of its dimensions."""

    key = "excel"
    name = "Excel"
    extension = ".xlsx"
    options = (
        OptionSpec("coordinate", str, "A coordinate to select the data by."),
    )

    def write(self, dataset: Any, target: Path, options: Mapping[str, Any] | None = None) -> WriteResult:
        """Write the dataset to an Excel file.

        Parameters
        ----------
        dataset : xarray.Dataset
            The data to write.
        target : Path
            The file to write.
        options : mapping, optional
            ``coordinate``: a coordinate of the dataset to select the data by.

        Returns
        -------
        WriteResult
            The file written, and what Excel does not keep.

        Raises
        ------
        DependencyError
            If openpyxl is not installed.
        OptionError
            If the coordinate is not in the dataset.
        """
        if importlib.util.find_spec("openpyxl") is None:
            raise DependencyError('Writing Excel files needs openpyxl. Install it with: pip install "senselib[excel]"')
        options = self.check_options(options)
        coordinate = options.get("coordinate")
        if coordinate is not None:
            if coordinate not in dataset.coords:
                raise OptionError(f"The coordinate '{coordinate}' is not in the dataset. "
                                  f"Its coordinates are: {', '.join(map(str, dataset.coords))}.")
            # Selecting every value of the coordinate leaves the data as they are when the
            # values are unique, and fails when a value repeats.
            dataset = dataset.sel({coordinate: dataset[coordinate].values})
        import pandas as pd

        frame = dataset.to_dataframe()
        with file_beside(target) as staged:
            with pd.ExcelWriter(staged, engine="openpyxl") as book:
                frame.to_excel(book)
                for sheet in book.sheets.values():
                    _text_as_text(sheet)
        logger.info("Wrote Excel file to '%s'", target)
        return WriteResult(target=Path(target), losses=[LOSS])


def _text_as_text(sheet: Any) -> None:
    """Store every cell that openpyxl took for a formula or an error value as the text it is.

    openpyxl stores a string that starts with = as a formula, and the strings
    #NULL!, #DIV/0!, #VALUE!, #REF!, #NAME?, #NUM! and #N/A as error values.
    pandas writes neither of its own, so every such cell holds text from the
    dataset.
    """
    for row in sheet.iter_rows():
        for cell in row:
            if cell.data_type in ("f", "e"):
                cell.data_type = "s"
