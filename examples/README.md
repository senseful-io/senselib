# Examples

This folder holds two CSV files, one from meteorology and one from oceanography, and the reader plugin from the main README. Each CSV file comes with a metadata file that adds what the CSV file lacks: a title and a summary, the CF standard names, and the units and positions that SenseLib does not assume.

Run the commands from the root of the repository. The plot commands need the `plot` extra.

## Weather station

`data/weather-station.csv` holds synthetic ten-minute values for 12 May 2023 at a coastal weather station: air temperature, relative humidity, air pressure, wind speed, wind direction and precipitation. The values follow a daily cycle, with a sea breeze in the afternoon and a short rain shower at about 15:00 UTC. The values are made up for these examples and are not a measurement. The file has no position and no station name. The times are in UTC, and the file gives no unit for `wind_dir`.

`data/weather-station.metadata.json` gives a title and a summary that say the values are synthetic, the CF standard name of each variable, the unit `degree` for the wind direction, and the cell method `time: sum` for the precipitation, which is the amount in each ten minutes.

Convert the file without the metadata file:

```
senselib convert -i examples/data/weather-station.csv -o weather-station.nc
```

SenseLib maps `temp` to `temperature`, takes the units from the header, and notes that `wind_dir` states no unit. With the metadata file, the note no longer appears:

```
senselib convert -i examples/data/weather-station.csv -o weather-station.nc --metadata-file examples/data/weather-station.metadata.json
```

Show the dataset, and plot temperature and humidity on two y-axes:

```
senselib show -i weather-station.nc
senselib plot time-series -i weather-station.nc -o weather-station.png -y temperature rel_humidity --dual-axis
```

## CTD cast in the Jade Bay

`data/ctd-jade-bay.csv` holds a downcast measured with a Sea-Bird SBE 19plus CTD in the Jade Bay near Wilhelmshaven on 12 May 2023, from 0.26 to 12.03 dbar, one scan per second: time in UTC, pressure, temperature, conductivity, practical salinity and `flag`. `flag` is 1 for the 14 of 90 scans that Sea-Bird's processing software marked because the CTD sank slower than 0.1 m/s or lay at the bottom.

`data/ctd-jade-bay.metadata.json` gives a title and a summary, the position from the NMEA position in the record's header (53° 29.81' N, 8° 10.89' E, that is 53.4968° N and 8.1815° E), the CF standard name of each variable, the unit `1` for practical salinity, since CF does not accept `PSU`, and for `flag` a long name, `flag_values` and `flag_meanings`. As a CF flag, `flag` has no unit.

Convert the file without and with the metadata file:

```
senselib convert -i examples/data/ctd-jade-bay.csv -o ctd-jade-bay.nc
senselib convert -i examples/data/ctd-jade-bay.csv -o ctd-jade-bay.nc --metadata-file examples/data/ctd-jade-bay.metadata.json
```

Without the metadata file, SenseLib notes that `flag` states no unit, since the file does not say what `flag` is. With the metadata file, the note no longer appears. SenseLib sets `featureType` to `timeSeries`, which does not fit a cast.

Show the dataset, and plot temperature and salinity on two y-axes:

```
senselib show -i ctd-jade-bay.nc
senselib plot time-series -i ctd-jade-bay.nc -o ctd-jade-bay.png -y temperature salinity --dual-axis
```

## Reader plugin

`plugins/my-logger` holds the plugin from the main README. `my_logger.py` reads the files of a logger that writes semicolon-separated values with a decimal comma and a time column named `Zeit`. `pyproject.toml` makes the folder an installable package. `data.log` is a short file in that format.

Use the plugin for one run, and show the result:

```
senselib convert -i examples/plugins/my-logger/data.log -o data.nc --plugin examples/plugins/my-logger/my_logger.py
senselib show -i data.nc
```

Install the plugin with `pip install ./examples/plugins/my-logger`, or with `uv add ./examples/plugins/my-logger` in a uv project. SenseLib then finds the reader without `--plugin`.
