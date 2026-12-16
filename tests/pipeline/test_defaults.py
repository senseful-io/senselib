# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""What a pipeline takes from the application: presets, tables, handler and stage plugins."""

from __future__ import annotations

import json

import pytest
import xarray as xr

from senselib.pipeline import PipelineConfig, Stage, StageContext, StageRegistry, configure, defaults
from senselib.pipeline.defaults import use
from senselib.pipeline.factory import list_available_pipelines
from senselib.pipeline.interfaces import IMetadataExtractor
from senselib.pipeline.metadata_extraction import MetadataExtractionStage
from senselib.registry.plugins import Session
from senselib.resources import load_json


@pytest.fixture
def presets(tmp_path, monkeypatch):
    """A package 'app_presets' with two presets, as an application would ship it."""
    package = tmp_path / "app_presets"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "short.json").write_text(json.dumps({"stages": [{"name": "metadata_extraction"}]}))
    (package / "none.json").write_text(json.dumps({"stages": []}))
    monkeypatch.syspath_prepend(str(tmp_path))
    return "app_presets"


@pytest.fixture
def restore_defaults():
    previous = defaults()
    yield
    use(previous)


def test_presets_come_from_the_configured_package(presets, restore_defaults):
    configure(preset_package=presets)
    config = PipelineConfig.from_resource("short")
    assert [stage.name for stage in config.pipeline] == ["metadata_extraction"]
    assert list_available_pipelines() == {"none": "No stages configured", "short": "metadata_extraction"}


def test_an_explicit_package_wins_over_the_defaults(presets):
    assert PipelineConfig.from_resource("short", presets).pipeline[0].name == "metadata_extraction"
    with pytest.raises(FileNotFoundError, match="Profile not found: missing"):
        PipelineConfig.from_resource("missing", presets)


def test_tables_load_from_a_given_package(presets):
    assert load_json("short.json", presets) == {"stages": [{"name": "metadata_extraction"}]}


def test_handler_plugins_come_from_the_configured_source(restore_defaults):
    class Extra(IMetadataExtractor):
        def name(self):
            return "extra"

        def extract(self, dataset, registry):
            pass

    asked = []

    def source(kind, base_class):
        asked.append((kind, base_class))
        return {"extra": Extra}

    configure(handler_plugins=source)
    stage = MetadataExtractionStage()
    stage.configure({"handlers": ["attributes", "extra"]})
    assert asked == [("metadata_extractor", IMetadataExtractor)]


def test_handler_plugins_by_default_come_from_the_session(restore_defaults):
    from senselib.registry.plugins import set_default_session

    class Extra(IMetadataExtractor):
        def extract(self, dataset, registry):
            pass

    session = Session(installed=False, in_process=False)
    session.register("metadata_extractor", "extra", Extra)
    previous = set_default_session(session)
    try:
        assert defaults().handler_plugins("metadata_extractor", IMetadataExtractor) == {"extra": Extra}
    finally:
        set_default_session(previous)


class Smooth(Stage):
    def name(self) -> str:
        return "smooth"

    def process(self, context: StageContext) -> StageContext:
        return context


def test_plugin_stages_come_from_the_session_and_cannot_replace_a_builtin():
    class Impostor(Smooth):
        def name(self) -> str:
            return "metadata_extraction"

    session = Session(installed=False, in_process=False)
    session.register("step", "smooth", Smooth)
    session.register("step", "metadata_extraction", Impostor)
    registry = StageRegistry(session)
    assert registry.list_plugin_stages() == ["smooth"]
    assert registry.get_stage_class("metadata_extraction") is MetadataExtractionStage
    pipeline_stage = registry.get_stage("smooth")
    assert pipeline_stage.process(StageContext(dataset=xr.Dataset())).dataset is not None
