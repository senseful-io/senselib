# Known limitations

These limitations hold for the current version of SenseLib.

## General

- SenseLib holds the whole dataset in memory, so a file must fit into memory. It does not read chunked or remote data.
- Unit conversion and the strict checks of unit handling and validation are not reliable. The items under "Units" and "Validation and pipeline settings" give the details.

## Units

- Unit conversion (`--pipeline-profile full`) writes the converted values into the original data type, so integer data loses its fractions (33 °F becomes 0 °C instead of 0.56 °C). A single value (a scalar) is left unconverted, next to an `_original` copy.
- Converting packed netCDF input (with `scale_factor` or `add_offset`) keeps the old packing and `actual_range`, so the written file holds wrong values.
- Temperature differences marked `units_metadata = "temperature: difference"` are converted like absolute temperatures, so a difference of 10 K becomes -263.15 °C.
- A unit given as metadata is applied after the unit conversion and relabels the converted values without converting them back: 273 K converted to -0.15 °C and then given the unit K is written as -0.15 K.

## Mappings and names

- Mappings with chains or swaps, such as `a` to `b` together with `b` to `c`, give a result that depends on the order of the variables.
- Two sensors of one parameter are numbered in the order of their variables (`temperature_1`, `temperature_2`), and the numbers in the file are not used. `ancillary_variables` keeps the old names when a mapping changes a variable's name, and also when the netCDF writer replaces characters such as `/` in names.

## Metadata

- Reading a file that already holds `raw_metadata`, such as SenseLib's own output, drops source attributes that `raw_metadata` does not already hold.
- `featureType` is set to `timeSeries` for any data along time, also for a ship's track or a CTD cast.
- Geospatial bounds (`geospatial_lat_min` and the like, and the vertical ones) are written without their units, also when the coordinates are in radians.
- A range across the equator or the prime meridian gets the wrong hemisphere in the automatic title and summary. For example, latitudes from -5 to 5 read as "5.00–5.00N".
- Time coverage, duration and resolution are cut to whole seconds, so data sampled faster than once a second shows a duration of `PT0S`. The generated time coverage is wrong for dates before 1678.
- An application that gives its own coordinate defaults without `latitude` or `longitude` gets degrees assumed as their units. SenseLib's own coordinate defaults assume no units.

## Validation and pipeline settings

- Validation reports every decoded time coordinate as missing units, so strict validation fails on every time series. In strict validation, a validator that crashes or does not exist counts as passed. Strict unit handling accepts units of the wrong kind, such as meters for a temperature. Validation results are not shown by `senselib.read` or the CLI, nor written to the processing protocol.
- A stage whose handler list in a pipeline file is empty runs its defaults, and handler names it does not know are ignored there. The command's and `senselib.read`'s handler options are checked.
- Handler plugins and the pipeline's resource files are settings of the process. A `Session` passed to `senselib.read` does not reach handler selection, and when an application sets its own resource files, every SenseLib pipeline in that process uses them.

## Readers and writers

- The CSV reader expects the header in the first line. Files with lines above it, such as HOBOware exports with a title line or Campbell TOA5 files with four header lines, stop or are read wrongly.
- With a delimiter of more than one character, quotes are not respected: a quoted value that contains the delimiter is split.
- The Excel writer does not keep every digit of a number: 0.30000000000000004 is read back as 0.3, and the largest float as inf.
