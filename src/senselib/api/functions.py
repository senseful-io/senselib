# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""SenseLib in Python: read, write and plot files, and see what is installed.

``read`` turns a file into an xarray Dataset, through the pipeline that gives
the variables names, units and metadata; ``write`` stores a dataset in a
format; ``plot`` draws it. ``list_readers`` and its kin show the plugins and
their status, and ``load_plugin`` runs a plugin file, as ``--plugin`` does.
The keywords are those of the command line, with underscores.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..contracts import WriteResult
from ..errors import DependencyError, OptionError

if TYPE_CHECKING:
    import xarray as xr

    from .io import Reading
    from ..pipeline import PipelineConfig
    from ..registry.plugins import Declaration, Session

PathInput = str | os.PathLike

logger = logging.getLogger(__name__)

PROFILES = ("minimal", "default", "full")


def read(path: PathInput, format: str | None = None, *,
         reader: Any = None,
         options: Mapping[str, Any] | None = None,
         raw_only: bool = False,
         use_steps: bool = True,
         pipeline_profile: str | None = None,
         pipeline_file: PathInput | None = None,
         pipeline_apply_stages: list[str] | None = None,
         pipeline_skip_stages: list[str] | None = None,
         pipeline_apply_handlers: list[str] | None = None,
         pipeline_skip_handlers: list[str] | None = None,
         mapping: dict[str, str] | None = None,
         metadata: dict[str, Any] | None = None,
         metadata_file: PathInput | None = None,
         step_config: dict[str, Any] | None = None,
         session: Session | None = None,
         **reader_options: Any) -> xr.Dataset:
    """Read a sensor file into an xarray Dataset.

    The reader is chosen by the file's extension, or by what the file starts
    with. The default pipeline then gives the variables simple names, and
    adds units and metadata where the file states them.

    Parameters
    ----------
    path : str or os.PathLike
        The file to read.
    format : str, optional
        A reader's key, to use in place of detection. ``list_readers()`` shows the keys.
    reader : str, Reader or function, optional
        The reader itself: a key, a ``Reader`` class or instance, or a plain
        function that takes a path and returns a DataFrame or a Dataset.
    options : dict, optional
        Options for the reader, such as ``{"delimiter": ";"}``. Further
        keyword arguments are added to them.
    raw_only : bool, default False
        Return the data as the reader gave it, without the pipeline.
    use_steps : bool, default True
        The older name of the same switch: ``use_steps=False`` is ``raw_only=True``.
    pipeline_profile : str, optional
        A built-in pipeline: 'minimal', 'default' or 'full'.
    pipeline_file : str or os.PathLike, optional
        A pipeline configuration file (.json, .toml, or .yaml with the ``yaml`` extra).
    pipeline_apply_stages, pipeline_skip_stages : list of str, optional
        The only stages to run, or the stages of the default pipeline to leave out.
        Only one of these two, ``pipeline_profile`` and ``pipeline_file`` can be given.
    pipeline_apply_handlers, pipeline_skip_handlers : list of str, optional
        Handlers to run or to leave out, as ``['stage:handler', ...]``.
    mapping : dict, optional
        New names, as ``{name in the file: new name}``.
    metadata : dict, optional
        Metadata to set, as ``{"global": {...}, "variables": {...}}``.
    metadata_file : str or os.PathLike, optional
        A JSON file with metadata in the same form; ``metadata`` is applied over it.
    step_config : dict, optional
        Configuration per stage, as ``{"metadata_enrichment": {...}}``.
    session : Session, optional
        Where readers and steps come from; by default the installed plugins.
    **reader_options
        Further options for the reader.

    Returns
    -------
    xarray.Dataset
        The data, with what the pipeline added.

    Raises
    ------
    ReaderError
        If the file does not exist or the reader failed.
    FormatDetectionError
        If no reader is found for the file.
    OptionError
        If an option is unknown, or options that exclude each other are given together.

    Examples
    --------
    ```python
    import senselib
    ds = senselib.read("station.csv")
    ds = senselib.read("station.dat", format="csv", delimiter=";")
    ds = senselib.read("data.xyz", reader=my_function)
    ds = senselib.read("station.csv", raw_only=True)
    ```
    """
    reading = _read(
        path, format, reader=reader, options={**(options or {}), **reader_options},
        raw_only=raw_only or not use_steps, pipeline_profile=pipeline_profile, pipeline_file=pipeline_file,
        pipeline_apply_stages=pipeline_apply_stages, pipeline_skip_stages=pipeline_skip_stages,
        pipeline_apply_handlers=pipeline_apply_handlers, pipeline_skip_handlers=pipeline_skip_handlers,
        mapping=mapping, metadata=metadata, metadata_file=metadata_file, step_config=step_config,
        session=session,
    )
    _log(reading.diagnostics)
    return reading.dataset


def _read(path: PathInput, format: str | None = None, *, reader: Any = None,
          options: Mapping[str, Any] | None = None, raw_only: bool = False,
          pipeline_profile: str | None = None, pipeline_file: PathInput | None = None,
          pipeline_apply_stages: Any = None, pipeline_skip_stages: Any = None,
          pipeline_apply_handlers: Any = None, pipeline_skip_handlers: Any = None,
          mapping: dict[str, str] | None = None, metadata: dict[str, Any] | None = None,
          metadata_file: PathInput | None = None, step_config: dict[str, Any] | None = None,
          session: Session | None = None) -> Reading:
    """``read``, returning the whole ``Reading``: the dataset, the diagnostics and the pipeline's record.

    The CLI uses it, to show the diagnostics as notes and to write the protocol.
    """
    from .io import DataIOManager

    return DataIOManager(session).read(
        path,
        format_hint=format,
        reader=reader,
        options=options,
        use_steps=not raw_only,
        pipeline_config=_pipeline_config(
            use_steps=not raw_only,
            pipeline_profile=pipeline_profile,
            pipeline_file=pipeline_file,
            pipeline_apply_stages=pipeline_apply_stages,
            pipeline_skip_stages=pipeline_skip_stages,
            pipeline_apply_handlers=pipeline_apply_handlers,
            pipeline_skip_handlers=pipeline_skip_handlers,
            step_config=step_config,
            session=session,
        ),
        mapping=mapping,
        user_metadata=_user_metadata(metadata, metadata_file),
    )


def write(dataset: xr.Dataset, path: PathInput, format: str | None = None, *,
          writer: Any = None, options: Mapping[str, Any] | None = None,
          session: Session | None = None, **writer_options: Any) -> WriteResult:
    """Write a dataset to a file.

    The format comes from ``format``, from ``writer``, or from the file's extension.

    Parameters
    ----------
    dataset : xarray.Dataset
        The data to write.
    path : str or os.PathLike
        The file to write. Missing folders are made.
    format : str, optional
        A writer's key, to use in place of the extension. ``list_writers()`` shows the keys.
    writer : str, Writer or function, optional
        The writer itself: a key, a ``Writer`` class or instance, or a plain
        function that takes a dataset and a path.
    options : dict, optional
        Options for the writer. Further keyword arguments are added to them.
    session : Session, optional
        Where writers come from; by default the installed plugins.
    **writer_options
        Further options for the writer.

    Returns
    -------
    WriteResult
        The file written; its ``losses`` say what the format could not keep,
        such as units in CSV.

    Raises
    ------
    FormatDetectionError
        If no writer is found for the extension.
    WriterError
        If the writer failed.

    Examples
    --------
    ```python
    senselib.write(ds, "station.nc")
    result = senselib.write(ds, "station.csv")
    result.losses
    ```
    """
    from .io import DataIOManager

    result = DataIOManager(session).write(
        dataset, path, format_hint=format, writer=writer, options={**(options or {}), **writer_options})
    _log(result.diagnostics)
    for loss in result.losses:
        logger.info("%s", loss)
    return result


def plot(plotter_key: str, dataset: xr.Dataset, output_file: PathInput | None = None, *,
         x: Any = None, y: Any = None, y_right: Any = None, spec: Any = None, session: Session | None = None,
         **options: Any) -> Any:
    """Draw a dataset with a plotter, and return the figure.

    Parameters
    ----------
    plotter_key : str
        The plotter's key. ``list_plotters()`` shows the plotters and their options.
    dataset : xarray.Dataset
        The data to draw.
    output_file : str or os.PathLike, optional
        Where to save the figure; without it, the figure is only returned.
    x, y, y_right : str or list of str, optional
        The variables on the x-axis, the y-axis and a second y-axis on the right.
    spec : PlotSpec, optional
        The axes as a whole ``PlotSpec``, in place of ``x``, ``y`` and ``y_right``.
    session : Session, optional
        Where plotters come from; by default the installed plugins.
    **options
        The plotter's options, such as ``dual_axis=True``.

    Returns
    -------
    object
        The figure the plotter drew, for the built-in plotter a matplotlib Figure.

    Raises
    ------
    OptionError
        If both ``spec`` and ``x``, ``y`` or ``y_right`` are given, or an option is unknown.
    PluginNotFound
        If there is no plotter with that key.

    Examples
    --------
    ```python
    senselib.plot("time-series", ds, "series.png", y=["temperature", "humidity"], dual_axis=True)
    ```
    """
    from ..contracts import PlotSpec
    from ..registry.plugins import default_session

    if spec is None:
        spec = PlotSpec.of(x=x, y=y, y_right=y_right)
    elif any(value is not None for value in (x, y, y_right)):
        raise OptionError("Give the axes either as spec= or as x=, y= and y_right=, not both.")
    plotter = (session or default_session()).plotters.get(plotter_key)
    if isinstance(plotter, type):
        plotter = plotter()
    target = Path(output_file) if output_file is not None else None
    return plotter.plot(dataset, spec, target, options)


def load_plugin(path: PathInput, session: Session | None = None) -> list[Declaration]:
    """Run a plugin file and register what its decorators declare, as ``--plugin`` does.

    Parameters
    ----------
    path : str or os.PathLike
        The Python file.
    session : Session, optional
        The session to register the plugins in; by default the default session.

    Returns
    -------
    list of Declaration
        One declaration per plugin in the file.

    Raises
    ------
    PluginError
        If the file does not exist or fails while it runs.
    """
    from ..registry.plugins import default_session

    return (session or default_session()).load_plugin_file(path)


def list_readers(session: Session | None = None) -> list[dict[str, Any]]:
    """List the readers: built in, installed, from plugin files, and declared in this process.

    A plugin that cannot be used is listed with its status and its problem,
    and does not stop the listing.

    Parameters
    ----------
    session : Session, optional
        The session to list; by default the default session.

    Returns
    -------
    list of dict
        One entry per reader, with 'key', 'name', 'class_name', 'extension',
        'extensions', 'is_plugin', 'status', 'origin', 'source',
        'distribution', 'problem' and 'options'.
    """
    return _listing("reader", session)


def list_writers(session: Session | None = None) -> list[dict[str, Any]]:
    """List the writers, in the form of ``list_readers``.

    Parameters
    ----------
    session : Session, optional
        The session to list; by default the default session.

    Returns
    -------
    list of dict
        One entry per writer.
    """
    return _listing("writer", session)


def list_plotters(session: Session | None = None) -> list[dict[str, Any]]:
    """List the plotters, in the form of ``list_readers``.

    Parameters
    ----------
    session : Session, optional
        The session to list; by default the default session.

    Returns
    -------
    list of dict
        One entry per plotter.
    """
    return _listing("plotter", session)


def list_steps(session: Session | None = None) -> list[dict[str, Any]]:
    """List the pipeline steps that plugins offer, in the form of ``list_readers``.

    Parameters
    ----------
    session : Session, optional
        The session to list; by default the default session.

    Returns
    -------
    list of dict
        One entry per step.
    """
    return _listing("step", session)


def list_all(session: Session | None = None) -> dict[str, list[dict[str, Any]]]:
    """List readers, writers, plotters and steps together.

    Parameters
    ----------
    session : Session, optional
        The session to list; by default the default session.

    Returns
    -------
    dict
        The four listings, under 'readers', 'writers', 'plotters' and 'steps'.
    """
    return {
        "readers": list_readers(session),
        "writers": list_writers(session),
        "plotters": list_plotters(session),
        "steps": list_steps(session),
    }


def _listing(kind: str, session: Session | None) -> list[dict[str, Any]]:
    """One row per plugin of ``kind`` in the session, usable or not."""
    from ..registry.detection import plugin_extensions
    from ..registry.plugins import default_session

    rows = []
    for entry in (session or default_session()).registry(kind).entries():
        obj = entry.obj
        extensions = list(plugin_extensions(obj)) if obj is not None else []
        rows.append({
            "key": entry.key,
            "name": _display_name(obj) or entry.name or entry.key,
            "class_name": getattr(obj, "__name__", type(obj).__name__) if obj is not None else "",
            "extension": extensions[0] if extensions else None,
            "extensions": extensions,
            "is_plugin": entry.origin != "builtin",
            "status": entry.status,
            "origin": entry.origin,
            "source": entry.source,
            "distribution": entry.distribution,
            "problem": entry.problem,
            "options": _option_rows(obj),
        })
    return rows


def _display_name(obj: Any) -> str:
    """The plugin's own ``name``, when it has one that is text."""
    name = getattr(obj, "name", "")
    return name if isinstance(name, str) else ""


def _option_rows(obj: Any) -> list[dict[str, Any]]:
    """The options a plugin declares, as name, type, help and default."""
    return [{"name": spec.name, "type": spec.type.__name__, "help": spec.help, "default": spec.default}
            for spec in getattr(obj, "options", ()) or () if hasattr(spec, "name")]


# --- the pipeline the keywords ask for -----------------------------------------

def _pipeline_config(*, use_steps: bool, pipeline_profile: str | None, pipeline_file: PathInput | None,
                     pipeline_apply_stages: Any, pipeline_skip_stages: Any, pipeline_apply_handlers: Any,
                     pipeline_skip_handlers: Any, step_config: dict[str, Any] | None,
                     session: Session | None) -> PipelineConfig | None:
    """The pipeline configuration the keywords ask for, or None for the default pipeline."""
    asked = [name for name, value in (
        ("pipeline_profile", pipeline_profile), ("pipeline_file", pipeline_file),
        ("pipeline_apply_stages", pipeline_apply_stages), ("pipeline_skip_stages", pipeline_skip_stages),
        ("pipeline_apply_handlers", pipeline_apply_handlers), ("pipeline_skip_handlers", pipeline_skip_handlers),
        ("step_config", step_config)) if value]
    if not use_steps:
        if asked:
            raise OptionError(f"raw_only reads the file with no pipeline, so {', '.join(asked)} cannot be used "
                              "with it. Leave out one or the other.")
        return None
    choosing = [name for name in asked if name in (
        "pipeline_profile", "pipeline_file", "pipeline_apply_stages", "pipeline_skip_stages")]
    if len(choosing) > 1:
        raise OptionError(f"{' and '.join(choosing)} each choose the pipeline's stages. Give only one of them.")

    from ..pipeline import PipelineConfig

    config = _stages_config(pipeline_profile, pipeline_file, pipeline_apply_stages, pipeline_skip_stages,
                            step_config, session)
    if pipeline_apply_handlers or pipeline_skip_handlers:
        if config is None:
            config = PipelineConfig.from_resource("default")
        config = _select_handlers(config, pipeline_apply_handlers, pipeline_skip_handlers, session)
    _check_units_extra(config if config is not None else PipelineConfig.from_resource("default"))
    return config


def _stages_config(pipeline_profile: str | None, pipeline_file: PathInput | None, pipeline_apply_stages: Any,
                   pipeline_skip_stages: Any, step_config: dict[str, Any] | None,
                   session: Session | None) -> PipelineConfig | None:
    """The stages from a file, a profile, a list to run or a list to leave out; None for the default."""
    from ..pipeline import PipelineConfig

    if pipeline_file is not None:
        path = Path(pipeline_file)
        if not path.is_file():
            raise OptionError(f"The pipeline file {path} does not exist. Check the path.")
        if path.suffix in (".yaml", ".yml"):
            _import_yaml()
        config = PipelineConfig.from_file(path)
    elif pipeline_profile is not None:
        if pipeline_profile not in PROFILES:
            raise OptionError(f"There is no pipeline profile '{pipeline_profile}'. "
                              f"Choose {', '.join(PROFILES[:-1])} or {PROFILES[-1]}, or give a file with "
                              "pipeline_file.")
        config = PipelineConfig.from_resource(pipeline_profile)
    elif pipeline_apply_stages is not None:
        # Only these stages, each with its own part of step_config.
        config = PipelineConfig()
        for name in _stage_names(pipeline_apply_stages, session):
            config.add_stage(name, config=dict((step_config or {}).get(name, {})))
        return config
    elif pipeline_skip_stages is not None:
        # The default pipeline without these stages, in its order.
        skipped = _stage_names(pipeline_skip_stages, session)
        config = PipelineConfig.from_resource("default")
        config.pipeline = [stage for stage in config.pipeline if stage.name not in skipped]
    elif step_config:
        config = PipelineConfig.from_resource("default")
    else:
        return None
    _apply_step_config(config, step_config)
    return config


def _check_units_extra(config: PipelineConfig) -> None:
    """Stop before reading when the pipeline is to convert units and pint cannot be imported.

    The converter would otherwise leave the values as they are, while the
    record would still list the conversion.
    """
    if any(_converts_units(stage) for stage in config.pipeline):
        _import_pint()


def _converts_units(stage: Any) -> bool:
    """Whether an enabled unit stage lists the converter and lets it use pint."""
    if not (stage.enabled and stage.name == "unit_handling"):
        return False
    handlers = stage.config.get("handlers")
    return isinstance(handlers, list) and "convert" in handlers and bool(stage.config.get("use_pint", True))


def _import_yaml() -> None:
    """Stop with what to install when a pipeline file in YAML is given and PyYAML cannot be imported."""
    try:
        import yaml  # noqa: F401
    except ImportError as exc:
        raise DependencyError(
            'Pipeline files in YAML need PyYAML. Install it with: pip install "senselib[yaml]"') from exc


def _import_pint() -> None:
    reinstall = "Reinstall it with: pip install --force-reinstall \"senselib[units]\""
    try:
        import pint  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "pint":
            raise DependencyError(f"Unit conversion needs pint, which is installed but cannot be imported: {exc}. "
                                  f"{reinstall}") from exc
        raise DependencyError("Unit conversion needs pint, which is not installed. Install it with: "
                              "pip install \"senselib[units]\". Or leave the conversion out, for example with "
                              "the pipeline profile 'default'.") from exc
    except Exception as exc:
        raise DependencyError(f"Unit conversion needs pint, which is installed but cannot be imported: "
                              f"{type(exc).__name__}: {exc}. {reinstall}") from exc


# The handlers of each built-in stage: the names it knows, and those it runs
# when its configuration lists none. An application's own handlers and the
# handler plugins, both from the pipeline defaults, are known as well.
_STAGE_HANDLERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "mapping": (("user_mapping", "user_config_mapping", "format_specific", "reader_mapping", "default_mapping",
                 "regex_mapping"), ("user_mapping", "format_specific", "default_mapping", "regex_mapping")),
    "unit_handling": (("normalize", "convert"), ("normalize",)),
    "transformation": (("reader",), ("reader",)),
    "derivation": ((), ()),
    "metadata_extraction": (("attributes", "global_attributes"), ("attributes", "global_attributes")),
    "metadata_enrichment": (("cf", "acdd", "acdd_auto", "user_metadata"), ("cf",)),
    "validation": (("cf", "unit"), ("cf", "unit")),
    "finalization": (("raw_metadata", "processor_metadata", "global_attributes", "sorting"),
                     ("raw_metadata", "processor_metadata", "global_attributes", "sorting")),
}
# Stages that also run the application's own handlers when their list names none.
_EXTRA_BY_DEFAULT = ("unit_handling", "derivation")
# Where a stage finds handler plugins: their kind, and the interface they implement.
_HANDLER_PLUGINS = {
    "mapping": ("mapping_strategy", "IMappingStrategy"),
    "transformation": ("transformation", "ITransformation"),
    "derivation": ("derivation", "IDerivation"),
    "metadata_extraction": ("metadata_extractor", "IMetadataExtractor"),
    "metadata_enrichment": ("convention", "IConvention"),
    "validation": ("validator", "IValidator"),
}


def _select_handlers(config: PipelineConfig, apply_handlers: Any, skip_handlers: Any,
                     session: Session | None) -> PipelineConfig:
    """The configuration with the handlers chosen, after every name is checked.

    An unknown stage or handler raises OptionError with a suggestion. A stage
    whose handlers are all skipped is left out, since an empty list would
    make it run its defaults.
    """
    from ..pipeline.defaults import extra_handlers
    from ..pipeline.utils import apply_handler_filters, parse_handler_selectors

    try:
        apply_map = parse_handler_selectors(apply_handlers) if apply_handlers else {}
        skip_map = parse_handler_selectors(skip_handlers) if skip_handlers else {}
    except ValueError as exc:
        raise OptionError(f"{exc}, for example metadata_enrichment:acdd.") from exc

    present = [stage.name for stage in config.pipeline]
    for selection in (apply_map, skip_map):
        for stage, names in selection.items():
            _check_selected_stage(stage, present, session)
            if stage in _STAGE_HANDLERS:
                _check_handler_names(stage, names, extra_handlers(stage))

    starting = {stage: dict.fromkeys(defaults + (tuple(extra_handlers(stage)) if stage in _EXTRA_BY_DEFAULT else ()))
                for stage, (_known, defaults) in _STAGE_HANDLERS.items()}
    config = apply_handler_filters(config, apply_map, skip_map, builtin_handlers=starting)
    config.pipeline = [stage for stage in config.pipeline
                       if not (stage.name in skip_map and _listed_handlers(stage) == [])]
    return config


def _check_selected_stage(stage: str, present: list[str], session: Session | None) -> None:
    """A stage whose handlers are chosen must be in the pipeline; an unknown one gets a suggestion first."""
    if stage in present:
        return
    if stage not in _STAGE_HANDLERS:
        _stage_names([stage], session)
    raise OptionError(f"The pipeline has no stage '{stage}', so its handlers cannot be chosen. "
                      f"Its stages are: {', '.join(present)}.")


def _check_handler_names(stage: str, names: list[str], extra: Mapping[str, Any]) -> None:
    """Every name must be a handler of the stage: built in, the application's own, or a plugin."""
    import difflib

    built_in = _STAGE_HANDLERS[stage][0]
    known = list(built_in) + [name for name in extra if name not in built_in]
    if stage in _HANDLER_PLUGINS and any(name not in known for name in names):
        from ..pipeline import interfaces
        from ..pipeline.defaults import defaults

        kind, interface = _HANDLER_PLUGINS[stage]
        known += [name for name in defaults().handler_plugins(kind, getattr(interfaces, interface))
                  if name not in known]
    for name in names:
        if name not in known:
            close = difflib.get_close_matches(name, known, n=1)
            hint = f" The closest match is '{close[0]}'." if close else ""
            listing = f" Its handlers are: {', '.join(known)}." if known else " It has no handlers to choose."
            raise OptionError(f"The stage '{stage}' has no handler '{name}'.{hint}{listing}")


def _listed_handlers(stage: Any) -> Any:
    """The handlers a stage's configuration lists; the validation stage calls them validators."""
    return stage.config.get("validators" if stage.name == "validation" else "handlers")


def _apply_step_config(config: PipelineConfig, step_config: dict[str, Any] | None) -> None:
    for name, stage_config in (step_config or {}).items():
        config.upsert_stage(name, config=stage_config)


def _stage_names(names: str | Iterable[str], session: Session | None) -> list[str]:
    """Stage names, given as a list or as text with commas, each checked; a typo gets a suggestion."""
    import difflib

    from ..pipeline.stages import StageRegistry

    if isinstance(names, str):
        names = [part.strip() for part in names.split(",") if part.strip()]
    known = StageRegistry(session=session).list_stages()
    for name in names:
        if name not in known:
            close = difflib.get_close_matches(name, known, n=1)
            hint = f" The closest match is '{close[0]}'." if close else ""
            raise OptionError(f"There is no stage '{name}'.{hint} The stages are: {', '.join(known)}.")
    return list(names)


# --- the user's metadata, and the diagnostics ------------------------------------

def _user_metadata(metadata: dict[str, Any] | None, metadata_file: PathInput | None) -> dict[str, Any] | None:
    """The metadata from the file, with ``metadata`` applied over it; None when neither is given."""
    from ..pipeline.utils import merge_user_metadata

    user_metadata = _metadata_from_file(metadata_file) if metadata_file is not None else None
    if metadata is not None:
        try:
            user_metadata = merge_user_metadata(user_metadata, metadata)
        except ValueError as exc:
            raise OptionError(f"The metadata cannot be used: {exc}.") from exc
    return user_metadata


def _metadata_from_file(metadata_file: PathInput) -> dict[str, Any]:
    """The metadata in a JSON file, in the form the pipeline takes."""
    from ..pipeline.utils import normalize_user_metadata

    try:
        with open(metadata_file, "r", encoding="utf-8") as handle:
            return normalize_user_metadata(json.load(handle))
    except FileNotFoundError as exc:
        raise OptionError(f"The metadata file {metadata_file} does not exist. Check the path.") from exc
    except (ValueError, OSError) as exc:
        raise OptionError(f"The metadata file {metadata_file} cannot be used: {exc}. It should hold JSON "
                          "with the sections 'global' and 'variables'.") from exc


def _log(diagnostics: Iterable[Any]) -> None:
    """Log each diagnostic: warnings and errors as warnings, the rest as information."""
    for diagnostic in diagnostics:
        level = logging.WARNING if getattr(diagnostic, "level", "info") in ("warning", "error") else logging.INFO
        logger.log(level, "%s", diagnostic)


__all__ = [
    "read",
    "write",
    "plot",
    "load_plugin",
    "list_readers",
    "list_writers",
    "list_plotters",
    "list_steps",
    "list_all",
]
