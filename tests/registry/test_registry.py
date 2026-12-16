# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Plugin discovery and resolution.

Each test installs small distributions with real metadata (see conftest.py)
and builds its own session, so nothing depends on what else is installed.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys

import pytest

import senselib
from senselib.errors import PluginConflict, PluginError, PluginNotFound
from senselib.registry.plugins import (
    _DECLARED,
    BUILTINS,
    RANK_LEGACY,
    EntryPointSource,
    PackageSource,
    Session,
    Status,
    declare,
)

READER_A = "class ReaderA:\n    plugin_api = '1'\n    extensions = ('.wx',)\n"


def session(**kwargs) -> Session:
    return Session(in_process=False, **kwargs)


def test_a_per_kind_entry_point_is_found_and_imported_only_when_used(site):
    site.install("demo-weather", {"senselib.readers": {"weather": "demo_weather:ReaderA"}},
                 {"demo_weather.py": READER_A + "import sys\nsys.modules[__name__].imported = True\n"})
    readers = session().readers
    assert readers.keys() == ["weather"]
    assert "demo_weather" not in sys.modules
    assert readers.get("weather").__name__ == "ReaderA"
    assert "demo_weather" in sys.modules


def test_one_entry_point_per_package_offers_several_kinds(site):
    site.install("demo-pkg", {"senselib.plugins": {"demo_pkg": "demo_pkg"}}, {
        "demo_pkg/__init__.py": """
            from senselib.registry.plugins import declare
            from . import more
            def read_it(path): ...
            def write_it(dataset, path): ...
            declare("reader", "demo-format", read_it)
            declare("writer", "demo-format", write_it)
        """,
        "demo_pkg/more.py": """
            from senselib.registry.plugins import declare
            def smooth(dataset): ...
            declare("step", "smooth", smooth)
        """,
    })
    s = session()
    assert s.readers.keys() == ["demo-format"]
    assert s.writers.keys() == ["demo-format"]
    assert s.steps.keys() == ["smooth"]
    entry = s.steps.entries()[0]
    assert (entry.status, entry.origin, entry.distribution) == ("ok", "native", "demo-pkg")


def test_a_legacy_group_is_read_through_an_adapter(site):
    site.install("old-plugin", {"legacy.readers": {"JsonReader": "old_plugin:JsonReader"}}, {
        "old_plugin.py": "class JsonReader:\n    @staticmethod\n    def format_key():\n        return 'example-json'\n",
    })
    wrapped = []
    source = EntryPointSource("legacy.readers", origin="legacy", rank=RANK_LEGACY,
                              adapter=lambda cls: wrapped.append(cls) or cls, key_from=lambda cls: cls.format_key())
    readers = Session({"reader": [source]}, in_process=False).readers
    assert readers.keys() == ["example-json"]
    assert readers.get("example-json").__name__ == "JsonReader"
    assert len(wrapped) == 1


def _native_and_legacy(site, resolve_cross_rank: bool):
    site.install("native-dist", {"senselib.readers": {"shared": "native_mod:ReaderA"}}, {"native_mod.py": READER_A})
    site.install("legacy-dist", {"legacy.readers": {"shared": "legacy_mod:ReaderA"}}, {"legacy_mod.py": READER_A})
    return Session({"reader": [
        EntryPointSource("senselib.readers"),
        EntryPointSource("legacy.readers", origin="legacy", rank=RANK_LEGACY, resolve_cross_rank=resolve_cross_rank),
    ]}, in_process=False)


def test_native_outranks_legacy_across_distributions_with_a_warning(site):
    s = _native_and_legacy(site, resolve_cross_rank=True)
    assert s.readers.resolve("shared").distribution == "native-dist"
    statuses = {e.distribution: e.status for e in s.readers.entries()}
    assert statuses == {"native-dist": "ok", "legacy-dist": "shadowed"}
    assert any("legacy-dist" in str(d) and "pin" in str(d) for d in s.diagnostics())


def test_the_same_object_in_two_groups_counts_once(site):
    site.install("dual-same", {
        "senselib.readers": {"dual": "dual_same:ReaderA"},
        "legacy.readers": {"dual": "dual_same:ReaderA"},
    }, {"dual_same.py": READER_A})
    s = Session({"reader": [EntryPointSource("senselib.readers"),
                            EntryPointSource("legacy.readers", origin="legacy", rank=RANK_LEGACY)]}, in_process=False)
    winner = s.readers.resolve("dual")
    assert winner.source == "senselib.readers"
    assert winner.also_offered_in == ["legacy.readers"]
    assert len(s.readers.entries()) == 1


def test_native_and_a_legacy_shim_in_one_distribution_resolve_to_native(site):
    site.install("dual-shim", {
        "senselib.readers": {"shim": "dual_shim:ReaderA"},
        "legacy.readers": {"shim": "dual_shim:LegacyReader"},
    }, {"dual_shim.py": READER_A + "class LegacyReader(ReaderA):\n    pass\n"})
    s = Session({"reader": [EntryPointSource("senselib.readers"),
                            EntryPointSource("legacy.readers", origin="legacy", rank=RANK_LEGACY)]}, in_process=False)
    assert s.readers.get("shim").__name__ == "ReaderA"
    assert s.diagnostics() == []


def _two_distributions_one_key(site):
    site.install("dist-a", {"senselib.readers": {"same": "mod_a:ReaderA", "only-a": "mod_a:ReaderA"}},
                 {"mod_a.py": READER_A})
    site.install("dist-b", {"senselib.readers": {"same": "mod_b:ReaderA"}}, {"mod_b.py": READER_A})


def test_a_conflict_is_raised_on_use_and_names_both_and_the_pin(site):
    _two_distributions_one_key(site)
    readers = session().readers
    with pytest.raises(PluginConflict) as raised:
        readers.get("same")
    message = str(raised.value)
    assert "'dist-a'" in message and "'dist-b'" in message
    assert "pins={'reader:same': 'dist-a'}" in message and "--pin reader:same=dist-a" in message
    assert readers.get("only-a").__name__ == "ReaderA"
    assert {e.status for e in readers.entries() if e.key == "same"} == {"conflict"}


def test_a_pin_resolves_the_conflict(site):
    _two_distributions_one_key(site)
    readers = session(pins={"reader:same": "dist-b"}).readers
    assert readers.resolve("same").distribution == "dist-b"


@pytest.mark.parametrize(
    ("source", "status", "words"),
    [
        ("raise RuntimeError('boom')\n", Status.BROKEN, "RuntimeError: boom"),
        ("import not_installed_anywhere\n", Status.MISSING_DEPENDENCY, "not_installed_anywhere"),
        ("class ReaderA:\n    plugin_api = '99'\n", Status.INCOMPATIBLE, "plugin_api '99'"),
    ],
)
def test_broken_incompatible_and_missing_dependency_get_a_status(site, source, status, words):
    site.install("bad-dist", {"senselib.readers": {"bad": "bad_mod:ReaderA"}}, {"bad_mod.py": source})
    site.install("good-dist", {"senselib.readers": {"good": "good_mod:ReaderA"}}, {"good_mod.py": READER_A})
    readers = session().readers
    entries = {e.key: e for e in readers.entries()}
    assert entries["bad"].status == status.value
    assert words in entries["bad"].problem
    assert entries["good"].status == "ok"
    with pytest.raises(PluginError, match="cannot be used"):
        readers.get("bad")


def test_a_broken_package_is_listed_and_others_still_work(site):
    site.install("broken-pkg", {"senselib.plugins": {"broken_pkg": "broken_pkg"}},
                 {"broken_pkg.py": "raise ImportError('half installed')\n"})
    site.install("good-pkg", {"senselib.plugins": {"good_pkg": "good_pkg"}}, {
        "good_pkg.py": "from senselib.registry.plugins import declare\ndeclare('reader', 'good', object())\n"})
    s = session()
    assert s.readers.keys() == ["good"]
    [problem] = s.problems()
    assert (problem.name, problem.status) == ("broken_pkg", Status.BROKEN)
    assert "half installed" in problem.problem


CSV_THEN_FAIL = """
from senselib import reader

@reader("csv", extensions=[".csv"])
def partial(path):
    raise RuntimeError("unavailable")

raise RuntimeError("setup failed")
"""


@pytest.mark.parametrize("files", [
    {"failed_csv/__init__.py": CSV_THEN_FAIL},
    {"failed_csv/__init__.py": "from . import readers\nraise RuntimeError('setup failed')\n",
     "failed_csv/readers.py": CSV_THEN_FAIL.replace('raise RuntimeError("setup failed")', "")},
], ids=["after a registration", "after importing a submodule"])
def test_a_package_that_fails_to_import_offers_nothing_in_any_session(site, files):
    site.install("failed-csv", {"senselib.plugins": {"failed_csv": "failed_csv"}}, files)
    for fresh in (Session(builtins=BUILTINS), Session(builtins=BUILTINS)):
        assert fresh.readers.resolve("csv").origin == "builtin"
        assert fresh.readers.get("csv").__module__ == "senselib.readers.csv"
        [problem] = fresh.problems()
        assert (problem.name, problem.status) == ("failed_csv", Status.BROKEN)
        assert "setup failed" in problem.problem
    assert not [d for d in _DECLARED if d.module.startswith("failed_csv")]
    assert Session(builtins=BUILTINS, installed=False).readers.resolve("csv").origin == "builtin"


def test_a_per_kind_entry_point_that_fails_to_import_offers_nothing_either(site):
    site.install("failed-weather", {"senselib.readers": {"weather": "failed_weather:Reader"}},
                 {"failed_weather.py": CSV_THEN_FAIL})
    first = Session(builtins=BUILTINS)
    assert first.readers.entries(sort=True)[-1].status == "broken"
    with pytest.raises(PluginError, match="cannot be used"):
        first.readers.get("weather")
    for fresh in (first, Session(builtins=BUILTINS)):
        assert fresh.readers.resolve("csv").origin == "builtin"
    assert not [d for d in _DECLARED if d.module == "failed_weather"]


OTHER_CSV = """
from senselib import reader

@reader("csv", extensions=[".csv"])
def other_csv(path):
    raise RuntimeError("the other csv reader was used")
"""


@pytest.mark.parametrize("entry_points, files", [
    ({"senselib.readers": {"weather": "weather_and_csv:ReaderA"}},
     {"weather_and_csv.py": READER_A + OTHER_CSV}),
    ({"senselib.plugins": {"weather_package": "weather_package"}},
     {"weather_package/__init__.py": "import csv_helper\n", "csv_helper.py": OTHER_CSV}),
], ids=["per-kind entry point", "package"])
def test_what_a_plugin_declares_while_it_loads_belongs_to_it_and_never_to_the_application(
        site, tmp_path, caplog, entry_points, files):
    site.install("weather-and-csv", entry_points, files)
    data = tmp_path / "a.csv"
    data.write_text("a,b\n1.5,2\n3,4\n", encoding="utf-8")
    caplog.set_level(logging.DEBUG)
    first = Session(builtins=BUILTINS)
    messages = []
    for each in (first, first, Session(builtins=BUILTINS), Session(builtins=BUILTINS, installed=False)):
        for options in ({}, {"format": "csv"}):
            result = senselib.read(data, session=each, **options)
            assert result["a"].values.tolist() == [1.5, 3.0]
        messages += [d.message for d in each.diagnostics()]
    for each in (first, Session(builtins=BUILTINS)):
        assert each.readers.resolve("csv").origin == "builtin"
        listed = [(e.origin, e.status, e.distribution) for e in each.readers.entries() if e.key == "csv"]
        assert listed == [("builtin", "ok", None), ("native", "shadowed", "weather-and-csv")]
    assert [e.origin for e in Session(builtins=BUILTINS, installed=False).readers.entries() if e.key == "csv"] == [
        "builtin"]
    messages += caplog.messages
    assert messages and not [m for m in messages if re.search(r"\b([\w-]+), \1\b", m)]


def test_discovery_and_listing_write_nothing_to_stdout(site, capsys):
    site.install("noisy-bad", {"senselib.readers": {"bad": "noisy_bad:Nope"}}, {"noisy_bad.py": "x = 1\n"})
    site.install("broken-pkg2", {"senselib.plugins": {"broken_pkg2": "broken_pkg2"}},
                 {"broken_pkg2.py": "raise ImportError('nope')\n"})
    s = session()
    s.readers.entries()
    s.problems()
    s.diagnostics()
    assert capsys.readouterr().out == ""


def test_the_result_does_not_depend_on_the_order_of_sources_or_entry_points(site):
    site.install("native-dist", {"senselib.readers": {"shared": "native_mod:ReaderA"}}, {"native_mod.py": READER_A})
    site.install("legacy-dist", {"legacy.readers": {"shared": "legacy_mod:ReaderA"}}, {"legacy_mod.py": READER_A})
    native = EntryPointSource("senselib.readers")
    legacy = EntryPointSource("legacy.readers", origin="legacy", rank=RANK_LEGACY, resolve_cross_rank=True)
    forward = Session({"reader": [native, legacy]}, in_process=False).readers.resolve("shared")

    def reversed_entry_points(group):
        import importlib.metadata
        return list(reversed(list(importlib.metadata.entry_points(group=group))))

    backward = Session({"reader": [
        EntryPointSource("legacy.readers", origin="legacy", rank=RANK_LEGACY, resolve_cross_rank=True,
                         entry_points=reversed_entry_points),
        EntryPointSource("senselib.readers", entry_points=reversed_entry_points),
    ]}, in_process=False).readers.resolve("shared")
    assert forward.distribution == backward.distribution == "native-dist"


def test_explicit_registration_wins_and_is_recorded(site):
    site.install("dist-a", {"senselib.readers": {"same": "mod_a:ReaderA"}}, {"mod_a.py": READER_A})
    s = session(builtins={"reader": {"same": "mod_a:ReaderA"}})
    mine = object()
    s.register("reader", "same", mine)
    assert s.readers.get("same") is mine
    assert {e.origin: e.status for e in s.readers.entries()} == {"explicit": "ok", "builtin": "shadowed",
                                                                 "native": "shadowed"}


def test_a_builtin_wins_over_an_installed_plugin_without_a_conflict(site):
    site.install("dist-a", {"senselib.readers": {"csv": "mod_a:ReaderA"}}, {"mod_a.py": READER_A})
    s = session(builtins={"reader": {"csv": "mod_a:ReaderA"}})
    assert s.readers.resolve("csv").origin == "builtin"


def test_an_unknown_key_suggests_close_names():
    s = Session(installed=False, in_process=False)
    s.register("plotter", "histogram", object())
    with pytest.raises(PluginNotFound, match="I do not know the plotter 'histogramm'. Did you mean 'histogram'?"):
        s.plotters.get("histogramm")


def test_a_plugin_file_is_run_only_when_named_and_wins(tmp_path):
    plugin = tmp_path / "my_logger.py"
    plugin.write_text("from senselib.registry.plugins import declare\ndef read(path): ...\ndeclare('reader', 'my-logger', read)\n",
                      encoding="utf-8")
    s = Session(installed=False, in_process=False)
    assert "my-logger" not in s.readers
    s.load_plugin_file(plugin)
    entry = s.readers.entries()[0]
    assert (entry.key, entry.origin, entry.source) == ("my-logger", "file", str(plugin.resolve()))


def test_a_plugin_file_without_a_declaration_says_what_to_do(tmp_path):
    plugin = tmp_path / "empty.py"
    plugin.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(PluginError, match="declares no plugin. Mark a function with a decorator"):
        Session(installed=False, in_process=False).load_plugin_file(plugin)


def test_a_plugin_file_belongs_to_the_session_that_loaded_it(tmp_path):
    plugin = tmp_path / "scoped.py"
    plugin.write_text("from senselib.registry.plugins import declare\ndef read(path): ...\ndeclare('reader', 'scoped', read)\n",
                      encoding="utf-8")
    first = Session(installed=False)
    first.load_plugin_file(plugin)
    assert "scoped" in first.readers
    assert "scoped" not in Session(installed=False).readers
    third = Session(installed=False)
    third.load_plugin_file(plugin)
    assert third.readers.entries()[0].origin == "file"


def test_a_plugin_file_that_fails_leaves_no_declaration(tmp_path):
    plugin = tmp_path / "half.py"
    plugin.write_text("from senselib.registry.plugins import declare\ndeclare('reader', 'half', object())\nraise RuntimeError('oops')\n",
                      encoding="utf-8")
    with pytest.raises(PluginError, match="failed while loading: RuntimeError: oops"):
        Session(installed=False).load_plugin_file(plugin)
    assert not [d for d in _DECLARED if d.key == "half"]
    assert "half" not in Session(installed=False).readers


def test_a_decorator_used_in_place_is_found_by_the_session():
    def read_here(path): ...

    declare("reader", "in-place", read_here)
    s = Session(installed=False)
    assert s.readers.get("in-place") is read_here
    assert s.readers.entries()[0].origin == "in-process"


def test_package_source_imports_packages_only_at_the_first_lookup(site):
    site.install("lazy-pkg", {"senselib.plugins": {"lazy_pkg": "lazy_pkg"}},
                 {"lazy_pkg.py": "from senselib.registry.plugins import declare\ndeclare('reader', 'lazy', object())\n"})
    source = PackageSource()
    assert "lazy_pkg" not in sys.modules
    assert [c.key for c in source.candidates("reader")] == ["lazy"]
    assert "lazy_pkg" in sys.modules


def test_import_senselib_discovers_and_imports_no_plugin(site):
    site.install("eager-pkg", {"senselib.plugins": {"eager_pkg": "eager_pkg"}},
                 {"eager_pkg.py": "import sys\nprint('imported', file=sys.stderr)\n"})
    result = subprocess.run(
        [sys.executable, "-c", "import senselib, sys; print('eager_pkg' in sys.modules)"],
        capture_output=True, text=True, check=True,
        env={"PYTHONPATH": str(site.root), "PATH": ""},
    )
    assert result.stdout.strip() == "False"
    assert "imported" not in result.stderr
