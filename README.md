# SenseLib

[![PyPI version](https://img.shields.io/pypi/v/senselib)](https://pypi.org/project/senselib/)
[![Development status](https://img.shields.io/pypi/status/senselib)](https://pypi.org/project/senselib/)
[![Python versions](https://img.shields.io/pypi/pyversions/senselib)](https://pypi.org/project/senselib/)
[![License](https://img.shields.io/pypi/l/senselib)](https://github.com/senseful-io/senselib#license)
[![CI](https://github.com/senseful-io/senselib/actions/workflows/ci.yml/badge.svg)](https://github.com/senseful-io/senselib/actions/workflows/ci.yml)

SenseLib is a Python library for standardizing heterogeneous sensor data in the Earth system sciences. With a reader for each format, built in or added as a plugin, it converts raw data from different instruments and manufacturers into standardized Level-1 datasets. They are held in memory as [xarray](https://xarray.dev/) `Dataset` objects and written as netCDF files with [CF](https://cfconventions.org/) and [ACDD](https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3) metadata. Original sensor information and provenance are kept with the data, and the standardization involves no scientific interpretation, quality control or corrections.

SenseLib assumes no unit or position that the file, the reader or explicit input does not state. It maps a variable name from the source file to a canonical parameter name only through its default mappings or an explicit mapping, keeps the original name, and can record each mapping and unit conversion in a processing protocol.

## Status

SenseLib is in development, and `0.0.1` is an experimental alpha release. Later versions may change names, options and outputs.

The known limitations are listed in [docs/limitations.md](https://github.com/senseful-io/senselib/blob/main/docs/limitations.md).

## Installation

```
pip install senselib
```

In a [uv](https://docs.astral.sh/uv/) project (`uv init` creates one):

```
uv add senselib
```

In the project, the commands below run with `uv run`, for example `uv run senselib --help`.

Optional extras add dependencies for some features:

- `plot`: matplotlib, for `senselib plot`
- `units`: pint, for unit conversion
- `excel`: openpyxl, for the Excel writer
- `yaml`: PyYAML, for pipeline files in YAML

Install an extra with `pip install "senselib[plot]"` or `uv add "senselib[plot]"`. `uvx senselib` runs SenseLib without installing it, for example `uvx senselib convert -i data.csv -o data.nc`.

## Use

The commands below use the example file `examples/data/weather-station.csv`, with synthetic values from a weather station. With SenseLib installed from PyPI, download it with:

```
curl --create-dirs -o examples/data/weather-station.csv https://raw.githubusercontent.com/senseful-io/senselib/main/examples/data/weather-station.csv
```

Convert it to netCDF:

```
senselib convert -i examples/data/weather-station.csv -o weather-station.nc
```

`senselib convert` needs no options for a common file. It reports what it detected, such as the delimiter and the time column, and how to choose otherwise. In the example, `temp` becomes `temperature` and keeps `temp` in `original_name`, and `deg C` is written as `degC`. The file gives no unit for `wind_dir`, so none is set, and a note shows how to give one with `--metadata` or `--metadata-file`. `--processing-protocol` also writes a JSON file next to the output that records the command, its reader and pipeline options, and each mapping and unit conversion.

`senselib show -i weather-station.nc` shows the dataset. `senselib list` lists what is installed, with the status of each plugin. With the `plot` extra, this command draws temperature and humidity as a time series on two y-axes:

```
senselib plot time-series -i weather-station.nc -o weather-station.png -y temperature rel_humidity --dual-axis
```

Without `-o`, the plot opens in a window. Each command lists its options with `-h`.

From Python:

```python
import senselib

ds = senselib.read("examples/data/weather-station.csv")
senselib.write(ds, "weather-station.nc")
```

[examples/README.md](https://github.com/senseful-io/senselib/blob/main/examples/README.md) gives the commands for this file, a CTD cast from oceanography and the plugin below.

## Plugins

A reader plugin can be a function with a decorator:

```python
# my_logger.py
import pandas as pd
from senselib import reader


@reader("my-logger", extensions=[".log"], names={"temperature": ["T1"]}, units={"T1": "degree_C"})
def read_my_logger(path):
    return pd.read_csv(path, sep=";", decimal=",", parse_dates=["Zeit"], index_col="Zeit")
```

`senselib convert -i data.log -o data.nc --plugin my_logger.py` uses the reader for one run. To install it, put `my_logger.py` in a folder of its own, for example `my-logger`, together with this `pyproject.toml`:

```toml
[project]
name = "my-logger"
version = "0.1.0"
dependencies = ["senselib"]

[project.entry-points."senselib.plugins"]
my_logger = "my_logger"
```

Install the folder with `pip install ./my-logger`, or with `uv add ./my-logger` in a uv project. SenseLib then finds the reader without `--plugin`, and `senselib list readers` shows it beside the built-in readers:

```
senselib convert -i data.log -o data.nc
senselib list readers
```

The folder [examples/plugins/my-logger](https://github.com/senseful-io/senselib/tree/main/examples/plugins/my-logger) holds this plugin, with a short `data.log` to try it.

`@writer`, `@plotter` and `@step` work in the same way, and `--plugin` can be given more than once, for example for a reader in one file and a writer in another. Each decorator also works on a class that implements a contract from `senselib.contracts`, for plugins that need more than a function.

## Origin

SenseLib's generic core was extracted from [SeaSenseLib](https://github.com/ocean-uhh/seasenselib), a marine sensor processing library developed for oceanographic applications, and still includes code from it under the MIT License. SenseLib is an independent community project of the Senseful I/O open-source initiative, maintained by Yoveno GmbH.

## License

SenseLib is licensed under the [Apache License 2.0](https://github.com/senseful-io/senselib/blob/main/LICENSE). Code and resource files taken from SeaSenseLib remain under the [MIT License](https://github.com/senseful-io/senselib/blob/main/LICENSES/MIT.txt). [NOTICE](https://github.com/senseful-io/senselib/blob/main/NOTICE) names their copyright holders, and [REUSE.toml](https://github.com/senseful-io/senselib/blob/main/REUSE.toml) lists the files.

## Citing

If you use SenseLib, please cite it as described in [CITATION.cff](https://github.com/senseful-io/senselib/blob/main/CITATION.cff). Please also cite SeaSenseLib ([doi:10.5281/zenodo.20044197](https://doi.org/10.5281/zenodo.20044197)), from which its core comes.

## Issues and security

Report bugs and ideas as issues at [github.com/senseful-io/senselib](https://github.com/senseful-io/senselib/issues). Report security vulnerabilities privately, as described in [SECURITY.md](https://github.com/senseful-io/senselib/blob/main/SECURITY.md).
