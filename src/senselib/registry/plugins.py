# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Finding plugins: the registry, where its candidates come from, and the session.

Installed plugins are found through entry points. A package needs one line in
the group ``senselib.plugins`` naming a module, and the decorators in that
module say what it offers. Developers can instead name one object per entry
point in a group per kind, such as ``senselib.readers``; nothing in those is
imported until its key is needed. Nothing at all is discovered when
``senselib`` is imported.

A key is resolved in this order:

1. Something registered explicitly in this process wins: a built-in,
   ``Session.register``, a file passed with ``--plugin``, a decorator used in
   a script. Among those, the lowest rank, then the latest registration.
   What a module declares while an installed plugin loads, through a
   per-kind entry point as through a package, belongs to that plugin and
   does not count as registered in this process.
2. A pin, ``pins={"reader:x": "distribution"}``, chooses among installed ones.
3. The same object offered several times counts once.
4. Among different objects, the lowest rank wins if every other candidate
   comes from the same distribution, or from a source that accepts being
   outranked (``resolve_cross_rank``); the latter gives a warning.
5. Otherwise, using the key raises ``PluginConflict``, which names the
   candidates and how to pin one. Other keys stay usable.

Plugins that are broken, incompatible or miss a dependency get a status and
a message. They do not stop discovery, and nothing is written to stdout. The
result does not depend on the order in which things were installed.
"""

from __future__ import annotations

import difflib
import enum
import hashlib
import importlib
import importlib.metadata
import importlib.util
import logging
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..contracts import PLUGIN_API, Diagnostic
from ..errors import PluginConflict, PluginError, PluginNotFound

logger = logging.getLogger(__name__)

SUPPORTED_PLUGIN_APIS = frozenset({PLUGIN_API})
PACKAGE_GROUP = "senselib.plugins"

# One entry point per object, in a group per kind, for developers who need
# nothing imported until it is used.
KIND_GROUPS: dict[str, str] = {
    "reader": "senselib.readers",
    "writer": "senselib.writers",
    "plotter": "senselib.plotters",
    "step": "senselib.stages",
    "derivation": "senselib.derivations",
    "transformation": "senselib.transformations",
    "validator": "senselib.validators",
    "convention": "senselib.conventions",
    "metadata_extractor": "senselib.metadata_extractors",
}

RANK_EXPLICIT = 0
RANK_BUILTIN = 5
RANK_NATIVE = 10
RANK_LEGACY = 20


class Status(str, enum.Enum):
    OK = "ok"
    SHADOWED = "shadowed"
    CONFLICT = "conflict"
    BROKEN = "broken"
    INCOMPATIBLE = "incompatible"
    MISSING_DEPENDENCY = "missing-dependency"


_NOT_LOADED = object()


# --- declarations: what decorators record ------------------------------------


@dataclass(frozen=True)
class Declaration:
    """A plugin offered by a module: its kind, key and object."""

    kind: str
    key: str
    obj: Any
    module: str


_DECLARED: list[Declaration] = []
# Modules made from files given with --plugin: their declarations belong to the
# sessions that loaded them, not to every session in the process.
FILE_MODULE_PREFIX = "senselib_plugin_"


def declare(kind: str, key: str, obj: Any, module: str | None = None) -> Any:
    """Record that ``obj`` offers ``key`` as a plugin of ``kind``, and return it.

    The decorators call this. ``module`` is the module the plugin was written
    in; it defaults to the object's own, or to the caller's for objects that
    belong to no module of their own, such as instances.
    """
    if module is None:
        module = getattr(obj, "__module__", None)
        if module in (None, "builtins"):
            module = sys._getframe(1).f_globals.get("__name__", "__main__")
    _DECLARED.append(Declaration(kind, key, obj, module))
    return obj


def declared_in(module: str) -> list[Declaration]:
    """Declarations made by a module or its submodules."""
    return [d for d in _DECLARED if _within(d.module, module)]


def _forget(module: str) -> None:
    """Remove what a module and its submodules declared, as when their import failed."""
    _DECLARED[:] = [d for d in _DECLARED if not _within(d.module, module)]


def _declarations_since(before: list[Declaration]) -> list[Declaration]:
    """The declarations made after ``before`` was taken."""
    kept = {id(d) for d in before}
    return [d for d in _DECLARED if id(d) not in kept]


def _drop_declarations_since(before: list[Declaration]) -> None:
    """Remove every declaration made after ``before`` was taken, as when an import failed.

    What a module declared before it failed belongs to code that did not
    load, whichever module the declaration came from.
    """
    made = {id(d) for d in _declarations_since(before)}
    _DECLARED[:] = [d for d in _DECLARED if id(d) not in made]


@dataclass(frozen=True)
class _Claim:
    """An installed plugin that made a declaration while it loaded."""

    declaration: Declaration
    group: str
    target: str
    distribution: str | None


# Declarations made while an installed plugin loaded, by the id of the
# declaration, which the claim keeps alive. They belong to that plugin in
# every session of the process, whichever module made them.
_CLAIMS: dict[int, _Claim] = {}


def _claim(declarations: list[Declaration], group: str, target: str, distribution: str | None) -> None:
    for declaration in declarations:
        _CLAIMS.setdefault(id(declaration), _Claim(declaration, group, target, distribution))


def _claim_of(declaration: Declaration) -> _Claim | None:
    claim = _CLAIMS.get(id(declaration))
    return claim if claim is not None and claim.declaration is declaration else None


def _claimed_by(declaration: Declaration, group: str, target: str) -> bool:
    claim = _claim_of(declaration)
    return claim is not None and claim.group == group and claim.target == target


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


# --- candidates --------------------------------------------------------------


@dataclass(eq=False)
class Candidate:
    """One object that offers a key, and what is known about it."""

    kind: str
    key: str
    origin: str
    rank: int
    source: str
    target: str = ""
    distribution: str | None = None
    loader: Callable[[], Any] | None = None
    resolve_cross_rank: bool = False
    sequence: int = 0
    name: str = ""
    status: Status = Status.OK
    problem: str = ""
    also_offered_in: list[str] = field(default_factory=list)
    _obj: Any = field(default=_NOT_LOADED, repr=False)

    @property
    def loaded(self) -> bool:
        return self._obj is not _NOT_LOADED

    @property
    def obj(self) -> Any:
        return None if self._obj is _NOT_LOADED else self._obj

    @property
    def usable(self) -> bool:
        return self.status in (Status.OK, Status.SHADOWED, Status.CONFLICT)

    @property
    def label(self) -> str:
        where = self.distribution or self.source
        return f"'{where}' ({self.target})" if self.target else f"'{where}'"

    def load(self) -> Any:
        """Import the object once; a failure is recorded as a status and not raised."""
        if self.loaded or not self.usable:
            return self.obj
        try:
            obj = self.loader() if self.loader else None
        except ModuleNotFoundError as exc:
            own_module = self.target.split(":", 1)[0]
            if exc.name and not own_module.startswith(exc.name):
                self._fail(Status.MISSING_DEPENDENCY, f"needs the module '{exc.name}', which is not installed")
            else:
                self._fail(Status.BROKEN, f"cannot be imported: {exc}")
            return None
        except Exception as exc:  # noqa: BLE001 - any failure of a plugin is reported, not raised
            self._fail(Status.BROKEN, f"cannot be loaded: {type(exc).__name__}: {exc}")
            return None
        api = getattr(obj, "plugin_api", None)
        if api is not None and str(api) not in SUPPORTED_PLUGIN_APIS:
            self._fail(
                Status.INCOMPATIBLE,
                f"is written for plugin_api {api!r}; this senselib supports "
                f"{', '.join(sorted(SUPPORTED_PLUGIN_APIS))}. Update the plugin or senselib",
            )
            return None
        self._obj = obj
        return obj

    def _fail(self, status: Status, problem: str) -> None:
        self.status, self.problem = status, problem
        logger.debug("%s %s %s %s", self.kind, self.key, self.label, problem)


# --- sources -----------------------------------------------------------------


class Source(Protocol):
    """Where candidates come from. Must not write to stdout."""

    def candidates(self, kind: str) -> list[Candidate]: ...


def _entry_points(group: str) -> Sequence[importlib.metadata.EntryPoint]:
    return importlib.metadata.entry_points(group=group)


def _distribution(entry_point: importlib.metadata.EntryPoint) -> str | None:
    dist = getattr(entry_point, "dist", None)
    return dist.metadata["Name"] if dist is not None else None


class EntryPointSource:
    """Candidates from one entry-point group.

    With ``key_from="name"``, the entry point's name is the key and nothing is
    imported until the key is used. With a callable, every object is imported
    while scanning and the callable gives its key, as old plugin groups whose
    names are not keys need. ``adapter`` wraps each loaded object.
    """

    def __init__(
        self,
        group: str,
        origin: str = "native",
        rank: int = RANK_NATIVE,
        adapter: Callable[[Any], Any] | None = None,
        key_from: str | Callable[[Any], str] = "name",
        resolve_cross_rank: bool = False,
        entry_points: Callable[[str], Iterable[importlib.metadata.EntryPoint]] = _entry_points,
    ) -> None:
        self.group = group
        self.origin = origin
        self.rank = rank
        self.adapter = adapter
        self.key_from = key_from
        self.resolve_cross_rank = resolve_cross_rank
        self._entry_points = entry_points

    def candidates(self, kind: str) -> list[Candidate]:
        found = []
        for entry_point in self._entry_points(self.group):
            candidate = Candidate(
                kind=kind,
                key=entry_point.name,
                origin=self.origin,
                rank=self.rank,
                source=self.group,
                target=entry_point.value,
                distribution=_distribution(entry_point),
                loader=self._loader(entry_point),
                resolve_cross_rank=self.resolve_cross_rank,
                name=entry_point.name,
            )
            if callable(self.key_from):
                obj = candidate.load()
                if obj is not None:
                    try:
                        candidate.key = str(self.key_from(obj))
                    except Exception as exc:  # noqa: BLE001
                        candidate._fail(Status.BROKEN, f"does not say its key: {type(exc).__name__}: {exc}")
            found.append(candidate)
        return found

    def _loader(self, entry_point: importlib.metadata.EntryPoint) -> Callable[[], Any]:
        def load() -> Any:
            before = list(_DECLARED)
            try:
                obj = entry_point.load()
            except Exception:
                _drop_declarations_since(before)
                raise
            _claim(_declarations_since(before), self.group, entry_point.value, _distribution(entry_point))
            return self.adapter(obj) if self.adapter else obj

        return load


@dataclass
class PackageProblem:
    """A plugin package in ``senselib.plugins`` that could not be imported."""

    name: str
    target: str
    distribution: str | None
    status: Status
    problem: str


class PackageSource:
    """Candidates from packages that offer plugins through decorators.

    Each entry point in ``senselib.plugins`` names a module. It is imported at
    the first lookup, and the decorators that ran in it say what it offers.
    """

    def __init__(
        self,
        group: str = PACKAGE_GROUP,
        origin: str = "native",
        rank: int = RANK_NATIVE,
        entry_points: Callable[[str], Iterable[importlib.metadata.EntryPoint]] = _entry_points,
    ) -> None:
        self.group = group
        self.origin = origin
        self.rank = rank
        self._entry_points = entry_points
        self._declarations: list[tuple[Declaration, str | None]] | None = None
        self.problems: list[PackageProblem] = []
        self.modules: list[str] = []

    def _scan(self) -> list[tuple[Declaration, str | None]]:
        if self._declarations is not None:
            return self._declarations
        self._declarations = []
        for entry_point in sorted(self._entry_points(self.group), key=lambda e: (e.name, e.value)):
            module_name = entry_point.value.split(":", 1)[0].strip()
            distribution = _distribution(entry_point)
            # A package that fails to import offers nothing, also not what it declared before the failure.
            before = list(_DECLARED)
            try:
                importlib.import_module(module_name)
            except ModuleNotFoundError as exc:
                _drop_declarations_since(before)
                missing = exc.name and not module_name.startswith(exc.name)
                status = Status.MISSING_DEPENDENCY if missing else Status.BROKEN
                problem = (f"needs the module '{exc.name}', which is not installed" if missing
                           else f"cannot be imported: {exc}")
                self.problems.append(PackageProblem(entry_point.name, module_name, distribution, status, problem))
                continue
            except Exception as exc:  # noqa: BLE001
                _drop_declarations_since(before)
                self.problems.append(PackageProblem(
                    entry_point.name, module_name, distribution, Status.BROKEN,
                    f"cannot be imported: {type(exc).__name__}: {exc}",
                ))
                continue
            _claim(_declarations_since(before), self.group, module_name, distribution)
            self.modules.append(module_name)
            self._declarations.extend(
                (d, distribution) for d in _DECLARED
                if _within(d.module, module_name) or _claimed_by(d, self.group, module_name))
        return self._declarations

    def candidates(self, kind: str) -> list[Candidate]:
        return [
            _declared_candidate(declaration, self.origin, self.rank, self.group, distribution)
            for declaration, distribution in self._scan()
            if declaration.kind == kind
        ]


def _declared_candidate(declaration: Declaration, origin: str, rank: int, source: str,
                        distribution: str | None = None, sequence: int = 0) -> Candidate:
    name = getattr(declaration.obj, "__qualname__", None) or type(declaration.obj).__name__
    candidate = Candidate(
        kind=declaration.kind, key=declaration.key, origin=origin, rank=rank, source=source,
        target=f"{declaration.module}:{name}", distribution=distribution,
        loader=lambda: declaration.obj, sequence=sequence,
    )
    candidate.load()
    return candidate


class BuiltinSource:
    """Plugins that ship with an application, named as ``module:attribute``.

    They count as registered explicitly by the application, so they win, and
    they are imported only when used.
    """

    def __init__(self, targets: Mapping[str, str], rank: int = RANK_BUILTIN, origin: str = "builtin") -> None:
        self.targets = dict(targets)
        self.rank = rank
        self.origin = origin

    def candidates(self, kind: str) -> list[Candidate]:
        return [
            Candidate(kind=kind, key=key, origin=self.origin, rank=self.rank, source="built-in",
                      target=target, loader=_import_target(target))
            for key, target in self.targets.items()
        ]


def _import_target(target: str) -> Callable[[], Any]:
    def load() -> Any:
        module_name, _, attribute = target.partition(":")
        obj: Any = importlib.import_module(module_name)
        for part in filter(None, attribute.split(".")):
            obj = getattr(obj, part)
        return obj

    return load


# --- registry ----------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """One plugin as a listing shows it."""

    kind: str
    key: str
    status: str
    origin: str
    source: str
    target: str
    distribution: str | None
    problem: str
    also_offered_in: tuple[str, ...] = ()
    obj: Any = None
    name: str = ""


def _order(candidate: Candidate) -> tuple:
    return (candidate.rank, candidate.distribution or "", candidate.target, candidate.key)


class PluginRegistry:
    """The plugins of one kind, with deterministic resolution of each key."""

    def __init__(self, kind: str, sources: Sequence[Source] = (), pins: Mapping[str, str] | None = None) -> None:
        self.kind = kind
        self._sources = list(sources)
        self._pins = dict(pins or {})
        self._scanned: list[Candidate] | None = None
        self._explicit: list[Candidate] = []
        self._sequence = 0
        self.diagnostics: list[Diagnostic] = []

    # Registration -------------------------------------------------------------

    def register(self, key: str, obj: Any, *, origin: str = "explicit", source: str = "register()",
                 module: str | None = None) -> None:
        """Register ``obj`` for ``key`` explicitly. It wins over installed plugins."""
        self._sequence += 1
        declaration = Declaration(self.kind, key, obj, module or getattr(obj, "__module__", "") or "")
        candidate = _declared_candidate(declaration, origin, RANK_EXPLICIT, source, sequence=self._sequence)
        self._explicit.append(candidate)

    def pin(self, key: str, choice: str) -> None:
        """Choose, among installed candidates for ``key``, the one from distribution ``choice``."""
        self._pins[key] = choice

    # Lookup -------------------------------------------------------------------

    def _candidates(self) -> list[Candidate]:
        # Sources marked live, such as decorators run in this process, are asked
        # every time; the others once.
        if self._scanned is None:
            self._scanned = self._search([s for s in self._sources if not getattr(s, "live", False)])
        live = self._search([s for s in self._sources if getattr(s, "live", False)])
        if not live:
            return self._explicit + self._scanned
        return self._explicit + sorted(self._scanned + live, key=_order)

    def _search(self, sources: list[Source]) -> list[Candidate]:
        found: list[Candidate] = []
        for source in sources:
            try:
                found.extend(source.candidates(self.kind))
            except Exception as exc:  # noqa: BLE001 - a failing source must not stop discovery
                self.diagnostics.append(Diagnostic(
                    "warning", f"could not be searched for plugins: {type(exc).__name__}: {exc}",
                    subject=getattr(source, "group", type(source).__name__),
                ))
        found.sort(key=_order)
        return found

    def keys(self) -> list[str]:
        """Every key some candidate offers, sorted."""
        return sorted({c.key for c in self._candidates()})

    def __contains__(self, key: object) -> bool:
        return any(c.key == key for c in self._candidates())

    def get(self, key: str) -> Any:
        """The object for ``key``. Raises PluginNotFound, PluginConflict or PluginError."""
        return self.resolve(key).obj

    def resolve(self, key: str) -> Candidate:
        """The winning candidate for ``key``, after the rules in this module's docstring."""
        candidates = [c for c in self._candidates() if c.key == key]
        if not candidates:
            raise PluginNotFound(self._not_found_message(key))
        for candidate in candidates:
            if candidate.usable:
                candidate.status, candidate.problem = Status.OK, ""
                candidate.also_offered_in.clear()

        explicit = [c for c in candidates if c.rank < RANK_NATIVE]
        if explicit:
            chosen = min(explicit, key=lambda c: (c.rank, -c.sequence))
            chosen.load()
            if not chosen.usable:
                raise PluginError(f"The {self.kind} '{key}' {chosen.problem}.")
            self._settle(chosen, [c for c in candidates if c is not chosen], "was registered explicitly")
            return chosen

        for candidate in candidates:
            candidate.load()
        usable = [c for c in candidates if c.usable]
        if not usable:
            problems = "; ".join(f"{c.label} {c.problem}" for c in candidates)
            raise PluginError(f"The {self.kind} '{key}' cannot be used: {problems}.")

        unique = self._unique(usable)
        pin = self._pins.get(key)
        if pin is not None:
            pinned = [c for c in unique if pin in (c.distribution, c.target)]
            if not pinned:
                raise PluginError(
                    f"The pin for {self.kind} '{key}' names '{pin}', which offers no such {self.kind}. "
                    f"Candidates: {', '.join(c.label for c in unique)}."
                )
            self._settle(pinned[0], [c for c in unique if c is not pinned[0]], f"is pinned to '{pin}'")
            return pinned[0]
        if len(unique) == 1:
            unique[0].status = Status.OK
            return unique[0]

        lowest = min(c.rank for c in unique)
        best = [c for c in unique if c.rank == lowest]
        others = [c for c in unique if c.rank != lowest]
        if len(best) == 1 and all(
            o.distribution == best[0].distribution or o.resolve_cross_rank for o in others
        ):
            self._settle(best[0], others, "comes first", warn=any(
                o.distribution != best[0].distribution for o in others))
            return best[0]

        for candidate in unique:
            candidate.status = Status.CONFLICT
        raise PluginConflict(self._conflict_message(key, unique))

    def _unique(self, candidates: list[Candidate]) -> list[Candidate]:
        """Rule 3: the same object offered several times counts once, at its lowest rank."""
        kept: dict[int, Candidate] = {}
        for candidate in sorted(candidates, key=lambda c: c.rank):
            first = kept.setdefault(id(candidate.obj), candidate)
            if first is not candidate:
                first.also_offered_in.append(candidate.source)
                candidate.status = Status.SHADOWED
                candidate.problem = f"is the same object as {first.label}"
        return list(kept.values())

    def _settle(self, chosen: Candidate, others: list[Candidate], reason: str, warn: bool = False) -> None:
        chosen.status = Status.OK
        for other in others:
            if other.usable and other.obj is not chosen.obj:
                other.status = Status.SHADOWED
                other.problem = f"is not used: {chosen.label} {reason}"
                if warn:
                    message = (f"{other.label} is not used, because {chosen.label} {reason}. "
                               f"To use it, pin it: pins={{'{self.kind}:{other.key}': '{other.distribution}'}}")
                    diagnostic = Diagnostic("warning", message, subject=f"{self.kind}:{other.key}")
                    if diagnostic not in self.diagnostics:
                        self.diagnostics.append(diagnostic)
            elif other.usable:
                other.status = Status.SHADOWED

    def _not_found_message(self, key: str) -> str:
        keys = self.keys()
        message = f"I do not know the {self.kind} '{key}'."
        close = difflib.get_close_matches(key, keys, n=3)
        if close:
            message += f" Did you mean {' or '.join(repr(c) for c in close)}?"
        if keys:
            message += f" Known {self.kind}s: {', '.join(keys)}."
        else:
            message += f" No {self.kind}s are installed."
        return message

    def _conflict_message(self, key: str, candidates: list[Candidate]) -> str:
        labels = ", ".join(c.label for c in candidates)
        example = next((c.distribution for c in candidates if c.distribution), None)
        hint = (f" Choose one with a pin, for example Session(pins={{'{self.kind}:{key}': '{example}'}}), "
                f"or on the command line --pin {self.kind}:{key}={example}." if example
                else " Register the one you want explicitly.")
        return f"Several plugins offer the {self.kind} '{key}': {labels}.{hint}"

    # Listing ------------------------------------------------------------------

    def entries(self, sort: bool = True) -> list[Entry]:
        """Every candidate with its status, for listings. Does not raise.

        With ``sort=False``, entries keep the order in which sources found them.
        """
        # Resolving a key can load a plugin that declares more. Every key is
        # resolved again until no candidate is new, so each status counts all.
        seen: list[Candidate] = []
        candidates = self._candidates()
        while any(all(c is not s for s in seen) for c in candidates):
            seen = candidates
            for key in dict.fromkeys(c.key for c in candidates):
                try:
                    self.resolve(key)
                except PluginError:
                    pass
            candidates = self._candidates()
        if sort:
            candidates = sorted(candidates, key=lambda c: (c.key, c.rank, c.distribution or "", c.target))
        return [
            Entry(self.kind, c.key, c.status.value, c.origin, c.source, c.target, c.distribution,
                  c.problem, tuple(c.also_offered_in), c.obj, c.name)
            for c in candidates
            if not (c.status is Status.SHADOWED and c.problem.startswith("is the same object"))
        ]


# --- session -----------------------------------------------------------------


class Session:
    """The registries of one application: readers, writers, plotters, steps and handlers.

    Created on first use, not at import. Tests create their own sessions.
    ``sources`` maps a kind to its sources and replaces the default
    composition for that kind. ``builtins`` maps a kind to ``{key: "module:attr"}``.
    ``pins`` maps ``"kind:key"`` to a distribution name.
    """

    def __init__(
        self,
        sources: Mapping[str, Sequence[Source]] | None = None,
        *,
        builtins: Mapping[str, Mapping[str, str]] | None = None,
        pins: Mapping[str, str] | None = None,
        installed: bool = True,
        in_process: bool = True,
        entry_points: Callable[[str], Iterable[importlib.metadata.EntryPoint]] = _entry_points,
    ) -> None:
        self._custom = dict(sources or {})
        self._builtins = {kind: dict(targets) for kind, targets in (builtins or {}).items()}
        self._pins: dict[str, dict[str, str]] = {}
        for name, choice in (pins or {}).items():
            kind, _, key = name.partition(":")
            self._pins.setdefault(kind, {})[key] = choice
        self._installed = installed
        self._in_process = in_process
        self._entry_points = entry_points
        self._packages = PackageSource(entry_points=entry_points) if installed else None
        self._files: list[str] = []
        self._registries: dict[str, PluginRegistry] = {}

    def registry(self, kind: str) -> PluginRegistry:
        if kind not in self._registries:
            if kind in self._custom:
                sources: list[Source] = list(self._custom[kind])
            else:
                sources = []
                if self._installed:
                    if kind in KIND_GROUPS:
                        sources.append(EntryPointSource(KIND_GROUPS[kind], entry_points=self._entry_points))
                    sources.append(self._packages)
                    sources.append(_ClaimedSource(KIND_GROUPS.values()))
                if self._in_process:
                    sources.append(_InProcessSource(self))
            if kind in self._builtins:
                sources.insert(0, BuiltinSource(self._builtins[kind]))
            self._registries[kind] = PluginRegistry(kind, sources, self._pins.get(kind))
        return self._registries[kind]

    @property
    def readers(self) -> PluginRegistry:
        return self.registry("reader")

    @property
    def writers(self) -> PluginRegistry:
        return self.registry("writer")

    @property
    def plotters(self) -> PluginRegistry:
        return self.registry("plotter")

    @property
    def steps(self) -> PluginRegistry:
        return self.registry("step")

    def register(self, kind: str, key: str, obj: Any) -> None:
        """Register ``obj`` explicitly as the ``kind`` plugin for ``key``."""
        self.registry(kind).register(key, obj)

    def load_plugin_file(self, path: str | Path) -> list[Declaration]:
        """Run a Python file named by the user, and register what its decorators declare.

        This is what ``--plugin my_reader.py`` does. Only a file named here is run.
        """
        path = Path(path).resolve()
        if not path.is_file():
            raise PluginError(f"The plugin file {path} does not exist. Check the path given with --plugin.")
        module_name = f"{FILE_MODULE_PREFIX}{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
        if module_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise PluginError(f"The plugin file {path} is not a Python file. Give a file ending in .py.")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                del sys.modules[module_name]
                _forget(module_name)
                raise PluginError(f"The plugin file {path} failed while loading: {type(exc).__name__}: {exc}") from exc
        declarations = declared_in(module_name)
        if module_name in self._files:
            return declarations
        if not declarations:
            raise PluginError(
                f"The plugin file {path} declares no plugin. Mark a function with a decorator such as "
                "@senselib.reader(\"my-format\", extensions=[\".xyz\"])."
            )
        for declaration in declarations:
            self.registry(declaration.kind).register(
                declaration.key, declaration.obj, origin="file", source=str(path), module=declaration.module)
        self._files.append(module_name)
        return declarations

    def problems(self) -> list[PackageProblem]:
        """Plugin packages that could not be imported at all."""
        if self._packages is None:
            return []
        self._packages._scan()
        return list(self._packages.problems)

    def diagnostics(self) -> list[Diagnostic]:
        found = [Diagnostic("warning", f"{p.status.value}: {p.problem}", subject=f"package:{p.name}")
                 for p in self.problems()]
        for registry in self._registries.values():
            found.extend(registry.diagnostics)
        return found

    def _owned_modules(self) -> list[str]:
        owned = list(self._files)
        if self._packages is not None:
            self._packages._scan()
            owned.extend(self._packages.modules)
        return owned


class _ClaimedSource:
    """What installed plugins in groups per kind declared while they loaded.

    Such a declaration belongs to the plugin whose loading made it, and comes
    as a candidate from its distribution, as a package's declarations do.
    """

    live = True

    def __init__(self, groups: Iterable[str]) -> None:
        self.groups = frozenset(groups)
        self._made: dict[int, tuple[Declaration, Candidate]] = {}

    def candidates(self, kind: str) -> list[Candidate]:
        found = []
        for declaration in _DECLARED:
            claim = _claim_of(declaration)
            if declaration.kind != kind or claim is None or claim.group not in self.groups:
                continue
            made = self._made.get(id(declaration))
            if made is None or made[0] is not declaration:
                made = (declaration, _declared_candidate(
                    declaration, "native", RANK_NATIVE, claim.group, claim.distribution))
                self._made[id(declaration)] = made
            found.append(made[1])
        return found


class _InProcessSource:
    """Plugins declared by decorators in code the user ran in this process.

    Code from installed plugins or files given with ``--plugin`` comes through
    their own sources and is left out here, also what an installed plugin
    declared while it loaded. A file's declarations belong only to the
    sessions that loaded it.
    """

    live = True

    def __init__(self, session: Session) -> None:
        self._session = session
        self._made: dict[int, tuple[Declaration, Candidate]] = {}

    def candidates(self, kind: str) -> list[Candidate]:
        owned = self._session._owned_modules()
        latest: dict[tuple, Declaration] = {}
        for d in _DECLARED:
            if d.kind == kind and not any(_within(d.module, m) for m in owned) \
                    and not d.module.startswith(("senselib.", FILE_MODULE_PREFIX)) and _claim_of(d) is None:
                # Code run again, as a notebook cell is, replaces what it declared before.
                latest[(d.key, d.module, getattr(d.obj, "__qualname__", id(d.obj)))] = d
        return [self._candidate(d) for d in latest.values()]

    def _candidate(self, declaration: Declaration) -> Candidate:
        # One candidate per declaration, so its status survives repeated lookups.
        made = self._made.get(id(declaration))
        if made is None or made[0] is not declaration:
            made = (declaration, _declared_candidate(
                declaration, "in-process", RANK_EXPLICIT, "decorator in this process"))
            self._made[id(declaration)] = made
        return made[1]


# SenseLib's own plugins, imported only when used.
BUILTINS: dict[str, dict[str, str]] = {
    "reader": {
        "netcdf": "senselib.readers.netcdf:NetCdfReader",
        "csv": "senselib.readers.csv:CsvReader",
    },
    "writer": {
        "netcdf": "senselib.writers.netcdf:NetCdfWriter",
        "csv": "senselib.writers.csv:CsvWriter",
        "excel": "senselib.writers.excel:ExcelWriter",
    },
    "plotter": {
        "time-series": "senselib.plotters.time_series:TimeSeriesPlotter",
    },
}

_default_session: Session | None = None


def default_session() -> Session:
    """The session that ``senselib``'s functions and CLI use, created on first use."""
    global _default_session
    if _default_session is None:
        _default_session = Session(builtins=BUILTINS)
    return _default_session


def set_default_session(session: Session | None) -> Session | None:
    """Replace the default session, for example in tests. Returns the previous one."""
    global _default_session
    previous, _default_session = _default_session, session
    return previous
