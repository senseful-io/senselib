# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The source distribution holds what its tests need, the examples, and what the README links to.

The sdist is built with uv from a copy of the tree, without local folders such
as environments and caches, so the checkout is left as it was. ``nox -s wheel``
then runs the whole test suite from the unpacked sdist.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOCAL_FOLDERS = {".git", ".venv", ".venvs", ".nox", ".pytest_cache", ".import_linter_cache", "build",
                 "dist", "__pycache__"}
RECORDS = ["pyproject.toml", "noxfile.py", "MANIFEST.in", "REUSE.toml", "CITATION.cff", "SECURITY.md",
           "README.md", "LICENSE", "NOTICE", "AUTHORS", "LICENSES/Apache-2.0.txt", "LICENSES/MIT.txt"]
# PyPI shows the README without the repository, so it links to the repository's files with this prefix.
REPOSITORY_FILES = "https://github.com/senseful-io/senselib/blob/main/"


@pytest.fixture(scope="module")
def sdist(tmp_path_factory) -> set[str]:
    """The paths in a freshly built sdist, relative to its top folder."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("Building the source distribution needs uv. Install it with 'pip install uv'.")
    source = tmp_path_factory.mktemp("source") / "senselib"
    shutil.copytree(ROOT, source, ignore=lambda folder, names: [
        name for name in names if name in LOCAL_FOLDERS or name.endswith(".egg-info")])
    out = tmp_path_factory.mktemp("dist")
    subprocess.run([uv, "build", "--sdist", "--out-dir", str(out), str(source)], check=True, capture_output=True,
                   text=True, timeout=600)
    (archive,) = out.glob("senselib-*.tar.gz")
    with tarfile.open(archive) as handle:
        return {member.name.split("/", 1)[1] for member in handle.getmembers()
                if member.isfile() and "/" in member.name}


def _files_under(folder: str) -> set[str]:
    return {path.relative_to(ROOT).as_posix() for path in (ROOT / folder).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts}


def test_the_sdist_holds_the_tests_the_tools_the_examples_and_the_records(sdist):
    missing = (_files_under("tests") | _files_under("tools") | _files_under("examples") | set(RECORDS)) - sdist
    assert missing == set()


def _readme_links() -> list[str]:
    return re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))


def test_the_readme_links_to_the_repositorys_files_with_absolute_links():
    relative = [link for link in _readme_links() if not re.match(r"[a-z]+:", link)]
    assert relative == [], f"PyPI shows the README without the repository: link with {REPOSITORY_FILES}<path>"


def test_the_sdist_holds_every_file_the_readme_links_to(sdist):
    files = {link[len(REPOSITORY_FILES):].split("#")[0] for link in _readme_links()
             if link.startswith(REPOSITORY_FILES)}
    assert files, "the README links to no file of the repository; this test needs updating"
    assert files - sdist == set()


def test_the_sdist_holds_nothing_local(sdist):
    local = [name for name in sdist
             if name.split("/")[0] in LOCAL_FOLDERS | {".claude", "CLAUDE.md"}
             or "__pycache__" in name.split("/") or name.endswith((".pyc", ".pyo"))]
    assert local == []
