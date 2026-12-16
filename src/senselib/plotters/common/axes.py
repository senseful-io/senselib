# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Finding a plot's axes in a dataset, from an ``AxisRef`` or from metadata.

An ``AxisRef`` must name its variable; one that gives a quantity or a channel
is refused with a message.
"""

from __future__ import annotations

import difflib
from typing import List, Optional

import numpy as np

from ...contracts import AxisRef
from ...errors import OptionError


def resolve(dataset, ref: AxisRef) -> List[str]:
    """The variables ``ref`` names in ``dataset``."""
    if ref.name is None:
        given = f"quantity '{ref.quantity}'" if ref.quantity else f"channel '{ref.channel_id}'"
        raise OptionError(f"The built-in plots cannot find variables by {given}. "
                          "Name the variable instead, for example y=temperature.")
    if ref.name in dataset.variables:
        return [ref.name]
    known = [str(name) for name in dataset.variables]
    close = difflib.get_close_matches(ref.name, known, n=1)
    hint = f" The closest match is '{close[0]}'." if close else ""
    raise OptionError(f"There is no variable '{ref.name}' in the dataset.{hint} "
                      f"Its variables are: {', '.join(sorted(known))}.")


def time_axis(dataset, ref: Optional[AxisRef] = None) -> str:
    """The time coordinate: named by ``ref``, or the one-dimensional coordinate marked as time or holding times."""
    if ref is not None:
        names = resolve(dataset, ref)
        return names[0]
    marked = [str(name) for name, coord in dataset.coords.items()
              if coord.ndim == 1 and (coord.attrs.get("axis") == "T" or coord.attrs.get("standard_name") == "time")]
    if not marked:
        marked = [str(name) for name, coord in dataset.coords.items()
                  if coord.ndim == 1 and np.issubdtype(coord.dtype, np.datetime64)]
    if len(marked) == 1:
        return marked[0]
    if not marked:
        raise OptionError("Found no time axis: no coordinate is marked axis 'T' or standard_name 'time', "
                          "and none holds times. Name one with x=NAME.")
    raise OptionError(f"Found several time axes: {', '.join(marked)}. Choose one with x=NAME.")
