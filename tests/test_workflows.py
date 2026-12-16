# SPDX-FileCopyrightText: 2026 The SenseLib Authors
# SPDX-License-Identifier: Apache-2.0

"""The GitHub workflows do what their comments say.

The workflow files are read as text, job by job: no YAML library is needed.
They are not part of the source distribution, so the tests that read them
skip there.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

needs_workflows = pytest.mark.skipif(not WORKFLOWS.is_dir(),
                                     reason="The workflows are not in the source distribution.")


def jobs(name: str) -> dict[str, str]:
    """The jobs of a workflow file, each as the text below its key."""
    lines = (WORKFLOWS / name).read_text(encoding="utf-8").splitlines()
    found: dict[str, list[str]] = {}
    job = None
    for line in lines[lines.index("jobs:") + 1:]:
        key = re.fullmatch(r"  ([A-Za-z0-9_-]+):", line)
        if key:
            job = key.group(1)
            found[job] = []
        elif job is not None:
            found[job].append(line)
    return {job: "\n".join(text) for job, text in found.items()}


def step_script(job_text: str, step_name: str) -> str:
    """The shell script of the step with this name, without its indentation."""
    lines = job_text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"- name: {step_name}")
    run = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "run: |")
    indent = len(lines[run]) - len(lines[run].lstrip())
    script = []
    for line in lines[run + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        script.append(line)
    depth = min(len(line) - len(line.lstrip()) for line in script if line.strip())
    return "\n".join(line[depth:] for line in script) + "\n"


# --- releases -----------------------------------------------------------------


@needs_workflows
def test_a_release_runs_ci_first_and_publishes_what_the_wheel_session_built():
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert re.search(r"^on:\n(?:  .*\n)*  workflow_call:", ci, re.MULTILINE), "ci.yml cannot be called"

    release = jobs("release.yml")
    assert list(release) == ["ci", "build", "publish-testpypi", "publish-pypi"]
    assert "uses: ./.github/workflows/ci.yml" in release["ci"]
    assert "needs: ci" in release["build"]
    assert "run: uvx nox -s wheel -- dist" in release["build"]
    assert "dist/senselib-*.whl" in release["build"] and "dist/senselib-*.tar.gz" in release["build"]
    assert "needs: build" in release["publish-testpypi"]
    assert "needs: publish-testpypi" in release["publish-pypi"]
    for job in ("publish-testpypi", "publish-pypi"):
        assert "actions/download-artifact" in release[job]
        assert not re.search(r"uv build|nox|setup-uv|checkout", release[job]), f"{job} must not build again"


@needs_workflows
def test_the_same_files_go_to_testpypi_and_then_to_pypi_through_their_environments():
    release = jobs("release.yml")
    testpypi, pypi = release["publish-testpypi"], release["publish-pypi"]
    assert re.search(r"^      name: testpypi$", testpypi, re.MULTILINE)
    assert "repository-url: https://test.pypi.org/legacy/" in testpypi
    assert "skip-existing: true" in testpypi
    assert re.search(r"^      name: pypi$", pypi, re.MULTILINE)
    assert "repository-url" not in pypi and "skip-existing" not in pypi
    for job in (testpypi, pypi):
        assert "id-token: write" in job


@needs_workflows
def test_a_pre_release_goes_to_testpypi_only():
    release = jobs("release.yml")
    assert "if: ${{ !github.event.release.prerelease }}" in release["publish-pypi"]
    assert all("if:" not in release[job] for job in ("ci", "build", "publish-testpypi"))


@needs_workflows
@pytest.mark.parametrize("name", ["ci.yml", "release.yml"])
def test_every_action_is_pinned_to_a_commit_with_its_tag_in_a_comment(name):
    uses = re.findall(r"^\s*(?:- )?uses: (\S+)(.*)$", (WORKFLOWS / name).read_text(encoding="utf-8"), re.MULTILINE)
    actions = [(ref, rest) for ref, rest in uses if not ref.startswith("./")]
    assert actions
    for ref, rest in actions:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), ref
        assert re.fullmatch(r" # v\d+(?:\.\d+)*", rest), (ref, rest)


@needs_workflows
def test_dependabot_proposes_updates_of_the_actions_in_the_workflows():
    config = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert re.search(r"^version: 2$", config, re.MULTILINE)
    updates = re.split(r"^  - ", config.split("\nupdates:\n", 1)[1], flags=re.MULTILINE)[1:]
    [actions] = [u for u in updates if u.startswith("package-ecosystem: github-actions\n")]
    assert re.search(r"^    directory: /$", actions, re.MULTILINE)
    assert re.search(r"^    schedule:\n      interval: weekly$", actions, re.MULTILINE)
    assert re.search(r"^    cooldown:\n      default-days: 7$", actions, re.MULTILINE)


@needs_workflows
@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="The tag check is a bash script, as on the release runner.")
@pytest.mark.parametrize("tag_form, accepted", [("{v}", True), ("v{v}", True), ("v{v}.1", False), ("{v}rc1", False)])
def test_the_release_refuses_a_tag_that_does_not_name_the_version(tmp_path, tag_form, accepted):
    script = step_script(jobs("release.yml")["build"], "Check that the tag names the version in pyproject.toml")
    with (ROOT / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    # The script calls python3; make it this interpreter, which has tomllib.
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python3").symlink_to(sys.executable)
    tag = tag_form.format(v=version)
    run = subprocess.run(["bash", "-e", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60,
                         env={**os.environ, "TAG": tag, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"})
    assert (run.returncode == 0) is accepted, run.stdout + run.stderr
    if not accepted:
        assert f"::error::The tag {tag} does not name version {version}" in run.stdout
