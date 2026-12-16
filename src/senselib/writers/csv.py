# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The built-in CSV writer: a dataset as one table, one column per variable.

Text is written as it is. A spreadsheet program that opens the file can take
text that starts with =, +, - or @ for a formula; the Excel writer stores text
as text. The file is written beside the target and replaces it only when it
is complete, so a failure leaves a file already there as it was. A file
already there keeps its mode, and a link stays a link to the new file.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..contracts import OptionSpec, Writer, WriteResult
from ..errors import OptionError
from .common.files import file_beside

logger = logging.getLogger(__name__)

# What a CSV file cannot keep, reported with every write.
LOSS = "Units, attributes and other metadata are not kept in CSV; only names and values are."


class CsvWriter(Writer):
    """Writes the whole dataset as a table, with one row per combination of its dimensions."""

    key = "csv"
    name = "CSV"
    extension = ".csv"
    options = (
        OptionSpec("coordinate", str, "A coordinate or dimension that must be in the dataset."),
    )

    def write(self, dataset: Any, target: Path, options: Mapping[str, Any] | None = None) -> WriteResult:
        """Write the dataset to a CSV file.

        Parameters
        ----------
        dataset : xarray.Dataset
            The data to write.
        target : Path
            The file to write.
        options : mapping, optional
            ``coordinate``: a coordinate or dimension the dataset must have.
            It is only checked; the whole dataset is written either way.

        Returns
        -------
        WriteResult
            The file written, and what CSV does not keep.

        Raises
        ------
        OptionError
            If the coordinate is not in the dataset.
        """
        options = self.check_options(options)
        coordinate = options.get("coordinate")
        if coordinate is not None and coordinate not in dataset.coords and coordinate not in dataset.dims:
            raise OptionError(f"The coordinate '{coordinate}' is not in the dataset. "
                              f"Its coordinates are: {', '.join(map(str, dataset.coords))}.")
        # The index holds the dimensions' coordinates, so they become the first columns.
        frame = dataset.to_dataframe()
        with file_beside(target) as staged:
            frame.to_csv(staged, index=True)
        logger.info("Wrote CSV file to '%s'", target)
        return WriteResult(target=Path(target), losses=[LOSS])
