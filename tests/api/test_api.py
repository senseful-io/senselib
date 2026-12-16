# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""senselib.read, write and load_plugin, and a reader defined in a script, end to end."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import senselib
from senselib.api.functions import _read as read_whole
from senselib.errors import (
    DependencyError,
    FormatDetectionError,
    OptionError,
    PluginError,
    PluginNotFound,
    ReaderError,
)

CSV = "time,temperature [degree_C],RH [%]\n2026-11-10T10:00,4.5,80\n2026-11-10T10:10,4.7,81\n"


@pytest.fixture
def station(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text(CSV, encoding="utf-8")
    return path


def test_read_runs_the_default_pipeline(station, session):
    ds = senselib.read(station, session=session)
    assert ds.attrs["processor_name"] == "SenseLib"
    assert ds["temperature"].attrs["units"] == "degC"
    assert "Conventions" in ds.attrs


def test_raw_only_returns_what_the_reader_gave(station, session):
    ds = senselib.read(station, raw_only=True, session=session)
    assert "processor_name" not in ds.attrs
    assert ds["RH"].attrs == {"units": "%"}
    assert senselib.read(station, use_steps=False, session=session).identical(ds)


def test_mapping_and_metadata(station, tmp_path, session):
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"global": {"title": "Roof station"}}), encoding="utf-8")
    ds = senselib.read(station, mapping={"RH": "relative_humidity"}, metadata_file=meta,
                       metadata={"variables": {"temperature": {"comment": "shaded"}}}, session=session)
    assert "relative_humidity" in ds and ds["relative_humidity"].attrs["original_name"] == "RH"
    assert ds.attrs["title"] == "Roof station"
    assert ds["temperature"].attrs["comment"] == "shaded"


def test_metadata_in_raw_mode_leaves_reserved_fields(station, session):
    ds = senselib.read(station, raw_only=True, session=session,
                       metadata={"global": {"title": "T", "processor_name": "X", "raw_header": "Y"}})
    assert ds.attrs == {"title": "T"}


@pytest.mark.parametrize("profile", ["minimal", "default", "full"])
def test_pipeline_profiles(station, session, profile):
    if profile == "full":
        pytest.importorskip("pint", reason="the full profile converts units, which needs the units extra")
    ds = senselib.read(station, pipeline_profile=profile, session=session)
    assert ds.attrs["processor_name"] == "SenseLib"


@pytest.mark.parametrize("kwargs", [
    {"pipeline_profile": "full"},
    {"pipeline_apply_handlers": ["unit_handling:normalize", "unit_handling:convert"]},
])
def test_conversion_without_pint_stops_before_reading(tmp_path, session, monkeypatch, kwargs):
    monkeypatch.setitem(sys.modules, "pint", None)
    missing = tmp_path / "not-read.csv"
    with pytest.raises(DependencyError, match=r'Unit conversion needs pint, which is not installed\. '
                                              r'Install it with: pip install "senselib\[units\]"'):
        senselib.read(missing, session=session, **kwargs)


def test_a_broken_pint_is_not_taken_for_a_missing_one(station, session, monkeypatch, tmp_path):
    (tmp_path / "pint.py").write_text("raise RuntimeError('half installed')\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "pint", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(DependencyError, match="installed but cannot be imported: RuntimeError: half installed"):
        senselib.read(station, pipeline_profile="full", session=session)


def test_no_conversion_needs_no_pint(station, session, monkeypatch):
    monkeypatch.setitem(sys.modules, "pint", None)
    senselib.read(station, session=session)
    senselib.read(station, pipeline_profile="full", pipeline_skip_handlers=["unit_handling:convert"],
                  session=session)


def test_pipeline_selection_options(station, session):
    ds = senselib.read(station, pipeline_apply_stages=["mapping"], session=session)
    assert "processor_name" not in ds.attrs and "Conventions" not in ds.attrs
    ds = senselib.read(station, pipeline_skip_stages="finalization", session=session)
    assert "processor_name" not in ds.attrs and "Conventions" in ds.attrs
    ds = senselib.read(station, pipeline_skip_handlers=["metadata_enrichment:acdd"], session=session)
    assert "ACDD" not in ds.attrs["Conventions"]


@pytest.mark.parametrize("kwargs, message", [
    ({"pipeline_profile": "minimal", "pipeline_apply_stages": ["mapping"]},
     "pipeline_profile and pipeline_apply_stages each choose the pipeline's stages. Give only one of them."),
    ({"raw_only": True, "pipeline_profile": "full"},
     "raw_only reads the file with no pipeline, so pipeline_profile cannot be used with it"),
    ({"pipeline_profile": "maximal"}, "There is no pipeline profile 'maximal'. Choose minimal, default or full"),
    ({"pipeline_apply_stages": ["maping"]}, "There is no stage 'maping'. The closest match is 'mapping'."),
    ({"pipeline_file": "missing.json"}, "The pipeline file missing.json does not exist"),
    ({"metadata_file": "missing.json"}, "The metadata file missing.json does not exist"),
    ({"metadata": {"title": "x"}}, "The metadata cannot be used: User metadata must contain only"),
])
def test_wrong_pipeline_options_say_what_to_do(station, session, kwargs, message):
    with pytest.raises(OptionError, match=message.replace("(", r"\(").replace(")", r"\)")):
        senselib.read(station, session=session, **kwargs)


def test_skipping_every_handler_of_a_stage_leaves_the_stage_out(station, session):
    reading = read_whole(station, pipeline_skip_handlers=["unit_handling:normalize"], session=session)
    assert reading.dataset["temperature"].attrs["units"] == "degree_C"
    assert "unit_handling" not in reading.metadata["stages_applied"]
    assert not [h for h in reading.metadata.get("handlers_applied", []) if h.startswith("unit_handling:")]


def test_skipping_one_handler_starts_from_what_the_stage_runs(station, session):
    # A stage added by name lists no handlers: the skip starts from those it runs by default.
    reading = read_whole(station, pipeline_apply_stages=["finalization"],
                         pipeline_skip_handlers=["finalization:sorting"], session=session)
    assert reading.metadata["handlers_applied"] == [
        "finalization:raw_metadata", "finalization:processor_metadata", "finalization:global_attributes"]
    # The enrichment stage runs only cf by default; skipping acdd must not switch anything on.
    reading = read_whole(station, pipeline_apply_stages=["metadata_enrichment"],
                         pipeline_skip_handlers=["metadata_enrichment:acdd"], session=session)
    assert reading.metadata["handlers_applied"] == ["metadata_enrichment:cf"]
    assert "ACDD" not in reading.dataset.attrs.get("Conventions", "")


def test_the_catalog_defaults_are_what_each_stage_runs_when_none_are_listed():
    import xarray as xr

    from senselib.api.functions import _STAGE_HANDLERS
    from senselib.pipeline import PipelineConfig, create_pipeline
    from senselib.pipeline.transformation.stage import TransformationStage

    data = xr.Dataset({"Temp": ("time", [1.0, 2.0], {"units": "degC"})},
                      coords={"time": np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]")})
    for stage, (_known, by_default) in _STAGE_HANDLERS.items():
        if stage == "transformation":
            # It records a handler only when the handler changed something, so its list is read instead.
            transformation = TransformationStage()
            transformation.configure({})
            ran = [t.name() for t in transformation._runner.transformations]
        else:
            # Mapping gets a custom and a reader mapping, so that each of its sources has something to map.
            config = {"custom_mappings": {"Temp": "temperature"}, "reader_mappings": {"temperature": ["Temp"]}} \
                if stage == "mapping" else {}
            pipeline = PipelineConfig()
            pipeline.add_stage(stage, config=config)
            metadata = {"source_file": "station.csv"}
            create_pipeline(config=pipeline).execute(data.copy(deep=True), metadata)
            ran = [h.split(":", 1)[1] for h in metadata.get("handlers_applied", []) if h.startswith(stage + ":")]
        assert ran == list(by_default), stage


@pytest.mark.parametrize("kwargs, message", [
    ({"pipeline_skip_handlers": ["validation:units"]},
     "The stage 'validation' has no handler 'units'. The closest match is 'unit'. Its handlers are: cf, unit."),
    ({"pipeline_apply_handlers": ["validation:not_a_validator"]},
     "The stage 'validation' has no handler 'not_a_validator'."),
    ({"pipeline_skip_handlers": ["metadata_enrichmnt:acdd"]},
     "There is no stage 'metadata_enrichmnt'. The closest match is 'metadata_enrichment'."),
    ({"pipeline_profile": "minimal", "pipeline_skip_handlers": ["unit_handling:normalize"]},
     "The pipeline has no stage 'unit_handling', so its handlers cannot be chosen. Its stages are: mapping, "
     "finalization."),
    ({"pipeline_skip_handlers": ["acdd"]},
     "Invalid handler selector: 'acdd'. Use stage:handler, for example metadata_enrichment:acdd."),
])
def test_wrong_handler_selections_say_what_to_do(station, session, kwargs, message):
    with pytest.raises(OptionError, match=message.replace("(", r"\(").replace(")", r"\)").replace("?", r"\?")):
        senselib.read(station, session=session, **kwargs)


def test_the_handler_catalog_covers_every_stage_and_preset():
    from senselib.api.functions import _STAGE_HANDLERS, _listed_handlers
    from senselib.pipeline import PipelineConfig
    from senselib.pipeline.stages import BUILTIN_STAGES

    assert set(_STAGE_HANDLERS) == set(BUILTIN_STAGES)
    for known, by_default in _STAGE_HANDLERS.values():
        assert set(by_default) <= set(known)
    for profile in ("minimal", "default", "full"):
        for stage in PipelineConfig.from_resource(profile).pipeline:
            assert set(_listed_handlers(stage) or []) <= set(_STAGE_HANDLERS[stage.name][0]), (profile, stage.name)


class Tagger:
    """A unit handler an application adds; it changes nothing."""

    def normalize(self, ds):
        return ds, []


def test_an_applications_own_handlers_can_be_chosen(station, session):
    from senselib.pipeline.defaults import configure, use

    previous = configure(extra_handlers={"unit_handling": {"tag": Tagger}})
    try:
        reading = read_whole(station, pipeline_skip_handlers=["unit_handling:tag"], session=session)
        assert reading.metadata["handlers_applied"].count("unit_handling:normalize") == 1
        assert "unit_handling:tag" not in reading.metadata["handlers_applied"]
        with pytest.raises(OptionError, match="The closest match is 'tag'"):
            senselib.read(station, pipeline_skip_handlers=["unit_handling:tags"], session=session)
    finally:
        use(previous)


def test_pipeline_file(station, tmp_path, session):
    pipeline = tmp_path / "pipeline.json"
    pipeline.write_text(json.dumps({"stages": [{"name": "mapping"}]}), encoding="utf-8")
    ds = senselib.read(station, pipeline_file=pipeline, mapping={"RH": "humidity"}, session=session)
    assert "humidity" in ds and "Conventions" not in ds.attrs


def test_a_pipeline_file_in_yaml_gives_what_the_same_in_json_gives(station, tmp_path, session):
    pytest.importorskip("yaml")
    pipeline = tmp_path / "pipeline.yaml"
    pipeline.write_text("stages:\n  - name: mapping\n", encoding="utf-8")
    ds = senselib.read(station, pipeline_file=pipeline, mapping={"RH": "humidity"}, session=session)
    assert "humidity" in ds and "Conventions" not in ds.attrs


@pytest.mark.parametrize("suffix", [".yaml", ".yml"])
def test_a_pipeline_file_in_yaml_without_pyyaml_says_what_to_install(station, tmp_path, session, monkeypatch, suffix):
    pipeline = tmp_path / f"pipeline{suffix}"
    pipeline.write_text("stages:\n  - name: mapping\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(DependencyError) as raised:
        senselib.read(station, pipeline_file=pipeline, session=session)
    assert str(raised.value) == 'Pipeline files in YAML need PyYAML. Install it with: pip install "senselib[yaml]"'


def test_variables_without_a_unit_get_a_note_that_says_how_to_give_one(tmp_path, session):
    path = tmp_path / "plain.csv"
    path.write_text("temperature,depth,label\n293.15,100,a\n293.25,101,b\n", encoding="utf-8")
    reading = read_whole(path, session=session)
    assert "units" not in reading.dataset["temperature"].attrs and "units" not in reading.dataset["depth"].attrs
    notes = [d.message for d in reading.diagnostics if d.subject == "pipeline"]
    assert notes == ["These variables state no unit, and none is assumed: 'depth', 'temperature'. To give one: "
                     "--metadata '{\"variables\": {\"depth\": {\"units\": \"UNIT\"}}}' (metadata= in Python)."]
    given = read_whole(path, metadata={"variables": {"depth": {"units": "cm"}}}, session=session)
    assert given.dataset["depth"].attrs["units"] == "cm"
    assert [d.message for d in given.diagnostics if d.subject == "pipeline"][0].startswith(
        "These variables state no unit, and none is assumed: 'temperature'.")


def test_a_cf_flag_needs_no_unit_and_gets_no_note(tmp_path, session):
    path = tmp_path / "flags.csv"
    path.write_text("level,flag,mask\n1.5,0,1\n2.5,1,0\n", encoding="utf-8")
    notes = [d.message for d in read_whole(path, session=session).diagnostics if d.subject == "pipeline"]
    assert notes[0].startswith("These variables state no unit, and none is assumed: 'flag', 'level', 'mask'.")
    flags = {"variables": {"flag": {"flag_values": [0, 1], "flag_meanings": "good bad"},
                           "mask": {"flag_meanings": "on off"}}}
    notes = [d.message for d in read_whole(path, metadata=flags, session=session).diagnostics
             if d.subject == "pipeline"]
    assert notes[0].startswith("These variables state no unit, and none is assumed: 'level'. To give one:")


def test_missing_file_and_folder(tmp_path, session):
    with pytest.raises(ReaderError, match="does not exist. Check the path."):
        senselib.read(tmp_path / "nope.csv", session=session)
    with pytest.raises(ReaderError, match="is a folder. Give a file."):
        senselib.read(tmp_path, session=session)


def test_unknown_format_key_suggests_one(station, session):
    with pytest.raises(PluginNotFound, match="I do not know the reader 'cvs'. Did you mean 'csv'?"):
        senselib.read(station, format="cvs", session=session)


def test_unknown_extension_says_how_to_add_a_format(tmp_path, session):
    path = tmp_path / "data.xyz"
    path.write_text("?")
    with pytest.raises(FormatDetectionError, match=r"SenseLib has no reader for '\.xyz' files\. Known formats: csv, "
                                                   r"netcdf\..*--plugin my_reader\.py"):
        senselib.read(path, session=session)


def test_format_by_compound_extension_and_by_content(tmp_path, session):
    import gzip

    packed = tmp_path / "station.csv.gz"
    with gzip.open(packed, "wt", encoding="utf-8") as handle:
        handle.write(CSV)
    assert senselib.read(packed, raw_only=True, session=session)["RH"].values.tolist() == [80.0, 81.0]

    senselib.write(senselib.read(packed, session=session), tmp_path / "out.nc", session=session)
    renamed = tmp_path / "out.data"
    (tmp_path / "out.nc").rename(renamed)
    assert "temperature" in senselib.read(renamed, raw_only=True, session=session)


def test_options_given_both_ways(tmp_path, session):
    path = tmp_path / "a.csv"
    path.write_text("x|y\n1,5|2\n", encoding="utf-8")
    ds = senselib.read(path, raw_only=True, options={"delimiter": "|"}, decimal=",", session=session)
    assert ds["x"].values.tolist() == [1.5]


def test_load_plugin_registers_the_file(tmp_path, session):
    plugin = tmp_path / "my_reader.py"
    plugin.write_text(textwrap.dedent('''
        import pandas as pd
        import senselib

        @senselib.reader("dots", extensions=[".dots"])
        def read_dots(path):
            return pd.DataFrame({"n": [len(path.read_text())]})
    '''), encoding="utf-8")
    declarations = senselib.load_plugin(plugin, session=session)
    assert [(d.kind, d.key) for d in declarations] == [("reader", "dots")]
    path = tmp_path / "a.dots"
    path.write_text("....")
    assert senselib.read(path, raw_only=True, session=session)["n"].values.tolist() == [4]
    row = next(r for r in senselib.list_readers(session=session) if r["key"] == "dots")
    assert (row["origin"], row["source"]) == ("file", str(plugin.resolve()))


def test_load_plugin_messages(tmp_path, session):
    with pytest.raises(PluginError, match="does not exist. Check the path given with --plugin"):
        senselib.load_plugin(tmp_path / "missing.py", session=session)
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n")
    with pytest.raises(PluginError, match="declares no plugin"):
        senselib.load_plugin(empty, session=session)


def test_failing_reader_is_wrapped_with_its_key(tmp_path, session):
    @senselib.reader("fails", extensions=[".fails"])
    def read_fails(path):
        raise KeyError("column 'T'")

    path = tmp_path / "a.fails"
    path.write_text("")
    with pytest.raises(ReaderError, match=r"Reader 'fails' could not read a\.fails: KeyError: \"column 'T'\""):
        senselib.read(path, session=session)


def test_missing_dependency_of_a_reader(tmp_path, session):
    @senselib.reader("needs", extensions=[".needs"])
    def read_needs(path):
        import not_installed_module  # noqa: F401

    path = tmp_path / "a.needs"
    path.write_text("")
    with pytest.raises(senselib.errors.DependencyError,
                       match="needs the module 'not_installed_module'.*pip install not_installed_module"):
        senselib.read(path, session=session)


# --- data the pipeline can change ----------------------------------------------


def test_a_plugins_table_in_kelvin_is_converted(tmp_path, session):
    pytest.importorskip("pint")
    import pandas as pd

    def read_kelvin(path):
        data = pd.DataFrame({"temperature": [273.0, 274.0]}).to_xarray()
        data["temperature"].attrs["units"] = "K"
        return data

    path = tmp_path / "a.k"
    path.write_text("")
    ds = senselib.read(path, reader=read_kelvin, pipeline_profile="full", session=session)
    assert ds["temperature"].attrs["units"] == "degree_C"
    np.testing.assert_allclose(ds["temperature"].values, [-0.15, 0.85])
    assert ds["temperature_original"].attrs["units"] == "K"
    np.testing.assert_array_equal(ds["temperature_original"].values, [273.0, 274.0])


def test_only_read_only_arrays_are_copied_and_data_left_in_the_file_stays_there(tmp_path):
    import xarray as xr

    from senselib.api.io import _writable

    fixed = np.array([1.0, 2.0])
    fixed.flags.writeable = False
    free = np.array([3.0, 4.0])
    xr.Dataset({"stored": ("i", [5.0, 6.0])}).to_netcdf(tmp_path / "stored.nc")
    with xr.open_dataset(tmp_path / "stored.nc") as stored:
        data = xr.Dataset({"fixed": ("i", fixed, {"units": "K"}), "free": ("i", free)}).assign(stored)
        result = _writable(data)
        assert result["fixed"].values.flags.writeable and result["fixed"].attrs == {"units": "K"}
        np.testing.assert_array_equal(result["fixed"].values, fixed)
        assert result["free"].values is free
        assert not result["stored"].variable._in_memory
    assert not fixed.flags.writeable


# --- a reader defined in a script, end to end -------------------------------

SCRIPT = '''
import sys
from pathlib import Path
import numpy as np
import senselib
from senselib import Reader, ReadResult

folder = Path(sys.argv[1])


@senselib.reader
class WeatherReader(Reader):
    """A test-only native reader for a made-up weather format."""

    key = "weather-test"
    extensions = (".wx",)

    def read(self, source, options=None):
        import pandas as pd

        rows = [line.split() for line in source.path.read_text().splitlines()[1:]]
        table = pd.DataFrame(rows, columns=["when", "TT", "FF"]).astype({"TT": float, "FF": float})
        table.index = pd.to_datetime(table.pop("when"))
        from senselib.api.decorators import as_dataset
        dataset = as_dataset(table, "weather-test")
        dataset["TT"].attrs["units"] = "degree_C"
        dataset["FF"].attrs["units"] = "m s-1"
        return ReadResult(dataset=dataset,
                          mappings={"temperature": ["TT"], "wind_speed": ["FF"]})


(folder / "station.wx").write_text("when TT FF\\n2026-11-10T10:00 4.5 3.1\\n2026-11-10T10:10 4.7 2.9\\n")
ds = senselib.read(folder / "station.wx")
senselib.write(ds, folder / "station.nc")
back = senselib.read(folder / "station.nc", raw_only=True)
print(sorted(back.data_vars), back["temperature"].values.tolist(), back.attrs["processor_name"])
'''


def test_a_reader_defined_in_a_script_reads_writes_and_reads_back(tmp_path):
    script = tmp_path / "reader_script.py"
    script.write_text(SCRIPT, encoding="utf-8")
    run = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "['temperature', 'wind_speed'] [4.5, 4.7] SenseLib"
    assert run.stderr == ""
    np.testing.assert_equal((tmp_path / "station.nc").exists(), True)
