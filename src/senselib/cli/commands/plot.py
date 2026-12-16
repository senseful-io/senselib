# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``plot`` command: read a file, run the pipeline, and draw it with a plotter.

``-x``, ``-y`` and ``--y-right`` name the axes. Each option the plotter
declares is offered as a flag (``--dual-axis`` for ``dual_axis``) and through
``--plotter-arg NAME=VALUE``. With ``-o`` the plot is written to that file;
without it, the plot is shown in a window, which needs a display.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from ...errors import SenseLibError
from .base import BaseCommand, CommandResult, tell
from .data import _parse_name_values, _read

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# The parser keeps a plotter's own flags under this prefix: --dual-axis as plotter_option_dual_axis.
OPTION_PREFIX = 'plotter_option_'
# Matplotlib backends that can only draw into files.
NON_INTERACTIVE = {'agg', 'cairo', 'pdf', 'pgf', 'ps', 'svg', 'template'}


class PlotCommand(BaseCommand):
    """Draws a file with a plotter, built in or from a plugin."""

    def execute(self, args: argparse.Namespace) -> CommandResult:
        """Find the plotter, read the file, and draw it to ``-o`` or in a window.

        The plotter and its options are checked before the file is read.

        Parameters
        ----------
        args : argparse.Namespace
            The parsed command line.

        Returns
        -------
        CommandResult
            Success; failures are raised as SenseLib's errors.
        """
        from ...contracts import PlotSpec

        plotter = self.session.plotters.get(args.plotter)
        if isinstance(plotter, type):
            plotter = plotter()
        options = _plotter_options(args)
        spec = PlotSpec.of(x=args.x, y=_names(args.y), y_right=_names(args.y_right))

        reading = _read(args, self.session)
        if not args.output:
            show(plotter.plot(reading.dataset, spec, None, options))
            return CommandResult(success=True)
        target = Path(args.output)
        if str(target.parent) not in ("", "."):
            target.parent.mkdir(parents=True, exist_ok=True)
        plotter.plot(reading.dataset, spec, target, options)
        tell(args, "info", f"Wrote {target} with the {args.plotter} plotter.")
        return CommandResult(success=True)


def _plotter_options(args: argparse.Namespace) -> dict[str, str]:
    """The options for the plotter: its own flags, then ``--plotter-arg``, which wins."""
    options = {name[len(OPTION_PREFIX):]: value for name, value in vars(args).items()
               if name.startswith(OPTION_PREFIX) and value is not None}
    options.update(_parse_name_values(args.plotter_args, "--plotter-arg"))
    return options


def _names(values: list[str] | None) -> list[str] | None:
    """Variable names given with spaces, commas or both, each once and in order; None when none were given."""
    if not values:
        return None
    names = (name.strip() for value in values for name in value.split(","))
    return list(dict.fromkeys(name for name in names if name))


def show(figure: Figure) -> None:
    """Show a figure in a window, and wait until the window is closed.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        The figure a plotter returned.

    Raises
    ------
    SenseLibError
        If matplotlib has no display to draw on.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    backend = matplotlib.get_backend().lower()
    if backend in NON_INTERACTIVE or backend.startswith("module://"):
        raise SenseLibError("There is no display to show the plot on. "
                            "Write it to a file instead, with -o plot.png.")
    try:
        # Recent matplotlib lets pyplot manage a figure it did not create.
        plt.figure(figure)
    except (ValueError, TypeError):
        # Older matplotlib cannot: draw the figure and show the picture in a figure of pyplot's own.
        figure.canvas.draw()
        picture = figure.canvas.buffer_rgba()
        width, height = figure.get_size_inches()
        window = plt.figure(figsize=(width, height))
        axes = window.add_axes((0, 0, 1, 1))
        axes.imshow(picture)
        axes.set_axis_off()
    plt.show()
