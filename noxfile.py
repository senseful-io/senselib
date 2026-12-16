# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""Every check CI runs, runnable locally with one command: ``nox``.

``nox -l`` lists the sessions, ``nox -s tests-3.12`` runs one. Missing Python
versions are downloaded by uv.
"""

from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path

import nox

nox.options.default_venv_backend = "uv"
nox.options.error_on_missing_interpreters = True
os.environ.setdefault("UV_PYTHON_DOWNLOADS", "automatic")

PYTHONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]
NEWEST = PYTHONS[-1]
ROOT = Path(__file__).resolve().parent


def _install(session: nox.Session, *args: str) -> None:
    """Install the package from a clean build: setuptools does not remove stale files from build/."""
    shutil.rmtree(ROOT / "build", ignore_errors=True)
    shutil.rmtree(ROOT / "src" / "senselib.egg-info", ignore_errors=True)
    session.install(*args)


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Run the test suite, with the extras installed; the lowest-versions session runs it without them."""
    _install(session, ".[plot,units,excel,yaml]", "--group", "test")
    session.run("pytest", *session.posargs)


@nox.session(python=PYTHONS[0])
def lowest(session: nox.Session) -> None:
    """Run the tests with the lowest declared dependency versions."""
    _install(session, "--resolution", "lowest-direct", ".", "--group", "test")
    session.run("pytest", *session.posargs)


@nox.session(python=NEWEST)
def lint(session: nox.Session) -> None:
    """Check the layers, the absence of domain terms and imports, and cheap import.

    CITATION.cff is validated against the Citation File Format schema.
    """
    _install(session, ".", "--group", "test", "--group", "lint")
    session.run("lint-imports")
    session.run("cffconvert", "--validate", "-i", "CITATION.cff")
    session.run("python", "tools/check_core_terms.py")
    session.run("python", "tools/check_cheap_import.py")
    session.run("pytest", "tests/guards")


@nox.session(python=NEWEST)
def licenses(session: nox.Session) -> None:
    """Check license and copyright information with REUSE."""
    session.install("reuse")
    session.run("reuse", "lint")


@nox.session(python=NEWEST)
def standalone(session: nox.Session) -> None:
    """SenseLib alone with a one-file plugin installed, then a broken one."""
    tmp = Path(session.create_tmp())
    out, work = tmp / "dist", tmp / "work"
    for folder in (out, work, ROOT / "build"):
        shutil.rmtree(folder, ignore_errors=True)
    session.run("uv", "build", "--wheel", "--out-dir", str(out), external=True)
    (built,) = out.glob("senselib-*.whl")
    _install(session, f"{built}[plot]")
    session.run("python", "-I", "tools/check_standalone.py", "before", str(work))
    _install(session, str(work / "my-logger"))
    session.run("python", "-I", "tools/check_standalone.py", "after", str(work))
    _install(session, str(work / "broken-plugin"))
    session.run("python", "-I", "tools/check_standalone.py", "broken", str(work))


@nox.session(python=NEWEST)
def wheel(session: nox.Session) -> None:
    """Build the sdist and from it the wheel; check both as a user gets them.

    The wheel is checked in an environment with nothing else, then the tests
    run from the unpacked sdist against the installed wheel. Both are built in
    the session's own temporary folder. ``nox -s wheel -- DIR`` then copies
    the two checked files to DIR, which the release publishes; nothing else in
    DIR is changed.
    """
    tmp = Path(session.create_tmp()).resolve()
    keep = Path(session.posargs[0]).resolve() if session.posargs else None
    out, unpacked = tmp / "dist", tmp / "sdist"
    for folder in (out, unpacked, ROOT / "build"):
        shutil.rmtree(folder, ignore_errors=True)
    # Without --sdist or --wheel, uv builds the sdist and then the wheel from it.
    session.run("uv", "build", "--out-dir", str(out), external=True)
    (sdist,) = out.glob("senselib-*.tar.gz")
    (built,) = out.glob("senselib-*.whl")
    with tarfile.open(sdist) as archive:
        archive.extractall(unpacked, filter="data")
    (tree,) = unpacked.iterdir()
    _install(session, str(built))
    session.chdir(tree)
    session.run("python", "-I", "tools/check_wheel.py")
    session.install(f"{built}[plot,units,excel,yaml]", "--group", "test")
    session.run("pytest")
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        for checked in (sdist, built):
            shutil.copy2(checked, keep / checked.name)
            session.log(f"Kept {keep / checked.name}")
