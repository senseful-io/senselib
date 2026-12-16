# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Contains code from SeaSenseLib (MIT).

"""
Command-line argument parsing.

Option names follow the ones users already know where they are generic. Building a parser
loads no plugin: format keys and stage names are checked when the command
runs, with a suggestion for a typo.
"""

import argparse
from typing import List, Optional

from .._version import PACKAGE_NAME, get_version
from ..api.functions import PROFILES
from .commands.factory import COMMANDS

PROG = PACKAGE_NAME

EXAMPLES = """examples:
  senselib convert -i station.csv -o station.nc
  senselib show -i station.nc
  senselib list readers
  senselib plot time-series -i station.nc -o series.png
  senselib convert -i data.xyz -o data.nc --plugin my_reader.py
"""


class ArgumentParser:
    """
    Builds the parser for one command at a time, without loading plugins.

    Methods:
    -------
    parse_command_quickly(args: List[str]) -> Optional[str]:
        The command name, or None when there is none.
    create_full_parser() -> argparse.ArgumentParser:
        The main parser, for the overview help.
    create_command_parser(command_name, plotter=None) -> argparse.ArgumentParser:
        The parser of one command; for ``plot``, with the options the plotter declares.
    """

    def parse_command_quickly(self, args: List[str]) -> Optional[str]:
        """
        Find the command name without parsing the whole command line.
        """
        for arg in args:
            if not arg.startswith('-'):
                return arg
            return None
        return None

    def create_full_parser(self) -> argparse.ArgumentParser:
        """Create the main parser, with one entry per command."""
        parser = argparse.ArgumentParser(
            prog=PROG,
            description=('SenseLib converts heterogeneous sensor data files into '
                         'standardized Level-1 datasets.'),
            epilog=EXAMPLES,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument('-v', '--version', action='version',
                    version=f'{PACKAGE_NAME} {get_version()}',
                    help='Show the SenseLib version and exit')
        subparsers = parser.add_subparsers(dest='command', metavar='COMMAND',
                    help="One of the commands below. 'senselib COMMAND -h' shows its options.")
        for name, (_, _, help_text) in COMMANDS.items():
            subparsers.add_parser(name, help=help_text, add_help=False)
        return parser

    def create_command_parser(self, command_name: str, plotter=None) -> argparse.ArgumentParser:
        """Create a parser for a specific command only."""
        if command_name == 'convert':
            return self._add_convert_parser()
        if command_name == 'show':
            return self._add_show_parser()
        if command_name == 'list':
            return self._add_list_parser()
        if command_name == 'plot':
            return self._add_plot_parser(plotter)
        raise ValueError(f"Unknown command: {command_name}")

    @staticmethod
    def _new(command: str, description: str) -> argparse.ArgumentParser:
        return argparse.ArgumentParser(prog=f'{PROG} {command}', description=description)

    def _add_input_args(self, parser):
        """Add the input file, its format and the reader's options."""
        parser.add_argument('-i', '--input', type=str, required=True,
                    help='Path of input file')
        parser.add_argument('-f', '--input-format', type=str, default=None, metavar='KEY',
                    help="Format of input file, when it is not found by itself. 'senselib list readers' shows them")
        parser.add_argument('--reader-arg', action='append', default=[],
                    metavar='NAME=VALUE', dest='reader_args',
                    help=(
                        'Pass an option to the reader. Can be repeated. '
                        "'senselib list readers --list-details' shows each reader's options"
                    ))
        parser.add_argument('-m', '--mapping', nargs='+', metavar='NAME=SOURCE',
                    help='Give the variable SOURCE in the file the name NAME, for example temperature=T1')
        parser.add_argument('--metadata-file', type=str,
                    help='Path to a metadata JSON file with sections "global" and "variables"')
        parser.add_argument('--metadata', type=str,
                    help='Inline metadata JSON (same structure as --metadata-file)')

    def _add_plugin_args(self, parser):
        """Add the options that bring in or choose plugins."""
        parser.add_argument('--plugin', action='append', default=[], metavar='FILE',
                    help='Use the plugins in a Python file, for this run. Can be repeated')
        parser.add_argument('--pin', action='append', default=[], metavar='KIND:KEY=DISTRIBUTION',
                    help=('When two installed plugins offer the same key, use the one from this '
                          'distribution, for example reader:my-format=my-plugin. Can be repeated'))

    def _add_writer_config_args(self, parser):
        """Add the output file, its format and the writer's options."""
        parser.add_argument('-o', '--output', type=str, required=True,
                    help='Path of output file. Its extension chooses the format')
        parser.add_argument('-F', '--output-format', type=str, metavar='KEY',
                    help="Choose the output format. 'senselib list writers' shows them")
        parser.add_argument('--writer-arg', action='append', default=[],
                    metavar='NAME=VALUE', dest='writer_args',
                    help='Pass an option to the writer. Can be repeated')
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            '--sanitize-netcdf-names',
            action='store_const', const=True, dest='sanitize_netcdf_names', default=None,
            help=(
                "Replace '/' with '_' in netCDF dimension, coordinate, and "
                "variable names before writing. This is the default."
            ),
        )
        group.add_argument(
            '--no-sanitize-netcdf-names',
            action='store_const', const=False, dest='sanitize_netcdf_names',
            help=(
                "Disable automatic netCDF name sanitization and fail if a "
                "dimension, coordinate, or variable name contains '/'."
            ),
        )

    def _add_logging_args(self, parser):
        """Add logging configuration arguments."""
        parser.add_argument('-q', '--quiet', action='store_true', default=False,
                    help='Leave out notes; warnings and errors are still shown')
        parser.add_argument('--verbose', action='store_true', default=False,
                    help='Enable verbose logging (info level)')
        parser.add_argument('--verbose-level', type=str,
                    choices=['debug', 'info', 'warning', 'error', 'critical'],
                    help='Set verbosity level explicitly')
        parser.add_argument('--verbose-log', nargs='?', const=True, default=None,
                    dest='verbose_log',
                    help='Write verbose output to a file (optionally specify path)')

    def _add_stage_control_args(self, parser):
        """Add processing stage control arguments for data processing pipeline."""
        parser.add_argument('--raw-only', action='store_true', default=False,
                    help='Skip all processing and return raw data from file')
        parser.add_argument('--pipeline-apply-stages', type=str, metavar='STAGE[,STAGE...]',
                    dest='pipeline_apply_stages',
                    help="Apply only specified pipeline stages (comma-separated). 'senselib list pipeline-stages' shows them")
        parser.add_argument('--pipeline-skip-stages', type=str, metavar='STAGE[,STAGE...]',
                    dest='pipeline_skip_stages',
                    help='Skip specified pipeline stages (comma-separated)')
        parser.add_argument('--pipeline-profile', dest='pipeline_profile', choices=PROFILES,
                    help=f'Use a built-in pipeline profile. Available: {", ".join(PROFILES)}')
        parser.add_argument('--pipeline-file', dest='pipeline_file',
                    help='Path to a pipeline configuration file (.json, .toml, or .yaml with the yaml extra)')
        parser.add_argument('--pipeline-apply-handlers', type=str,
                    dest='pipeline_apply_handlers',
                    help='Apply only specified handlers (comma-separated, format: stage:handler)')
        parser.add_argument('--pipeline-skip-handlers', type=str,
                    dest='pipeline_skip_handlers',
                    help='Skip specified handlers (comma-separated, format: stage:handler)')

    def _add_protocol_arg(self, parser, where: str):
        parser.add_argument('--processing-protocol', nargs='?', const=True, default=None,
                    help=f'Write a processing protocol (JSON) next to the {where} (optionally specify path)')

    def _add_convert_parser(self):
        """Add convert command parser."""
        parser = self._new('convert', 'Convert a file to a specific format. A common file needs no options.')
        self._add_input_args(parser)
        self._add_writer_config_args(parser)
        self._add_protocol_arg(parser, 'output')
        self._add_stage_control_args(parser)
        self._add_plugin_args(parser)
        self._add_logging_args(parser)
        return parser

    def _add_show_parser(self):
        """Add show command parser."""
        parser = self._new('show', 'Show contents of a file.')
        self._add_input_args(parser)
        parser.add_argument('-s', '--schema', type=str,
                    choices=['summary', 'info', 'example'], default='summary',
                    help='What to show.')
        self._add_protocol_arg(parser, 'input')
        self._add_stage_control_args(parser)
        self._add_plugin_args(parser)
        self._add_logging_args(parser)
        return parser

    def _add_list_parser(self):
        """Add list command parser."""
        parser = self._new('list', 'List available readers, writers, plotters, steps, or pipeline resources, '
                                   'with the status of each plugin.')
        parser.add_argument('resource_type', type=str, nargs='?', default='all',
                    choices=['all', 'readers', 'writers', 'plotters', 'steps',
                             'pipeline-stages', 'pipeline-profiles'],
                    help='Type of resources to list (default: all)')
        parser.add_argument('--output', '-o', type=str,
                    choices=['table', 'json', 'csv'], default='table',
                    help='Output format (default: table)')
        parser.add_argument('--filter', type=str,
                    help='Filter by name, key or extension (case-insensitive)')
        parser.add_argument('--sort', '-s', type=str,
                    choices=['name', 'key', 'extension', 'type', 'status'], default='key',
                    help='Sort by field (default: key)')
        parser.add_argument('--reverse', '-r', action='store_true',
                    help='Reverse sort order')
        parser.add_argument('--no-header', action='store_true',
                    help='Omit header row (useful for scripts)')
        parser.add_argument('--list-details', action='store_true',
                    help='Show additional information: class, origin, options and problems')
        self._add_plugin_args(parser)
        self._add_logging_args(parser)
        return parser

    def _add_plot_parser(self, plotter=None):
        """Add the plot command parser; with a plotter, its own options too."""
        key = getattr(plotter, 'key', None) or 'PLOTTER'
        parser = self._new('plot', f'Create a plot with the {key} plotter.' if plotter else
                           "Create plots using available plotters. 'senselib list plotters' shows them.")
        parser.add_argument('plotter', type=str, metavar='PLOTTER',
                    help="Plotter key, for example time-series")
        self._add_input_args(parser)
        parser.add_argument('-o', '--output', type=str,
                    help='Path of the image to write, for example series.png. '
                         'Without it, the plot is shown in a window')
        parser.add_argument('-x', type=str, dest='x', metavar='NAME',
                    help='The variable on the x-axis, when the plotter does not find it by itself')
        parser.add_argument('-y', type=str, nargs='+', dest='y', metavar='NAME',
                    help='The variables on the y-axis (space- or comma-separated)')
        parser.add_argument('--y-right', type=str, nargs='+', dest='y_right', metavar='NAME',
                    help='The variables on a second y-axis on the right')
        parser.add_argument('--plotter-arg', action='append', default=[],
                    metavar='NAME=VALUE', dest='plotter_args',
                    help='Pass an option to the plotter. Can be repeated')
        if plotter is not None:
            self._add_plotter_options(parser, plotter)
        self._add_stage_control_args(parser)
        self._add_plugin_args(parser)
        self._add_logging_args(parser)
        return parser

    @staticmethod
    def _add_plotter_options(parser, plotter):
        """Each option the plotter declares, as a flag: --dual-axis for dual_axis."""
        taken = {option for action in parser._actions for option in action.option_strings}
        group = parser.add_argument_group(f'options of {plotter.key}')
        for spec in getattr(plotter, 'options', ()) or ():
            flag = '--' + spec.name.replace('_', '-')
            if flag in taken:
                continue
            if spec.type is bool:
                group.add_argument(flag, dest=f'plotter_option_{spec.name}', action='store_const', const='yes',
                                   default=None, help=spec.help)
            else:
                group.add_argument(flag, dest=f'plotter_option_{spec.name}', type=str, default=None,
                                   metavar=spec.name.upper(), help=spec.help)
