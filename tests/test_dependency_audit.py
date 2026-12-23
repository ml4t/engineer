"""Regression tests for collecting and retaining both security audit profiles."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import dependency_audit


def test_baseline_export_reads_only_trusted_commit_metadata(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.chdir(repo)
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "config", "user.name", "Test"], check=True)
    for filename in ("pyproject.toml", "uv.lock", "build_backend.py"):
        (repo / filename).write_text(f"base {filename}")
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(["git", "commit", "-qm", "base"], check=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (repo / "uv.lock").write_text("candidate lock")
    subprocess.run(["git", "commit", "-qam", "candidate"], check=True)

    destination = tmp_path / "baseline"
    dependency_audit.prepare_baseline(base, destination)
    assert (destination / "uv.lock").read_text() == "base uv.lock"
    assert (destination / "pyproject.toml").read_text() == "base pyproject.toml"
    assert not (destination / "build_backend.py").exists()
    assert (repo / "uv.lock").read_text() == "candidate lock"
    with pytest.raises(ValueError, match="trusted baseline"):
        dependency_audit.prepare_baseline("0" * 40, tmp_path / "invalid")


@pytest.mark.parametrize(
    (
        "core_status",
        "contributor_status",
        "build_status",
        "release_version",
        "decision",
        "expected",
    ),
    [
        (0, 1, 0, "", 0, 0),
        (1, 1, 0, "", 0, 1),
        (0, 1, 1, "", 0, 1),
        (0, 1, 0, "", 1, 1),
        (0, 1, 0, "", 2, 1),
        (0, 1, 0, "0.2.3", 0, 1),
        (None, 1, 0, "", 0, 1),
    ],
)
def test_all_profiles_run_and_core_is_strict(
    tmp_path: Path,
    monkeypatch,
    core_status,
    contributor_status,
    build_status,
    release_version,
    decision,
    expected,
) -> None:
    scanned = []
    evaluations = []
    monkeypatch.setattr(dependency_audit, "prepare_baseline", lambda _revision, _directory: None)

    def scan(_project, scope, _destination, *, baseline):
        scanned.append((scope, baseline))
        status = (
            1
            if baseline
            else {"core": core_status, "contributor": contributor_status, "build": build_status}[
                scope
            ]
        )
        if status is None:
            raise ValueError("scanner failed")
        return status

    def evaluate(command, *, check):
        assert not check
        evaluations.append(command[command.index("--scope") + 1])
        return subprocess.CompletedProcess(command, decision)

    monkeypatch.setattr(dependency_audit, "scan", scan)
    monkeypatch.setattr(dependency_audit.subprocess, "run", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dependency_audit.py",
            "--baseline-sha",
            "a" * 40,
            "--release-version",
            release_version,
            "--evaluator",
            "shared.py",
            "--output",
            str(tmp_path),
        ],
    )

    assert dependency_audit.main() == expected
    if release_version:
        assert scanned == [("core", False), ("contributor", False), ("build", False)]
        assert evaluations == []
    else:
        assert scanned == [
            ("core", False),
            ("core", True),
            ("contributor", False),
            ("contributor", True),
            ("build", False),
            ("build", True),
        ]
        assert evaluations == (["engineer/core"] if core_status is not None else []) + [
            "engineer/contributor",
            "engineer/build",
        ]


@pytest.mark.parametrize(
    ("status", "dependencies", "valid"),
    [
        (0, [{"name": "docutils", "version": "0.23.2", "vulns": []}], True),
        (
            1,
            [
                {
                    "name": "lightgbm",
                    "version": "4.7.0",
                    "vulns": [{"id": "CVE-2026-92786", "fix_versions": []}],
                }
            ],
            True,
        ),
        (1, [{"name": "docutils", "version": "0.23.2", "vulns": []}], False),
        (0, [{"name": "lightgbm", "skip_reason": "dependency unavailable"}], False),
        (2, [{"name": "docutils", "version": "0.23.2", "vulns": []}], False),
        (0, [], False),
    ],
)
def test_scanner_errors_are_distinct_from_findings(
    tmp_path: Path, monkeypatch, status, dependencies, valid
) -> None:
    report = json.dumps({"dependencies": dependencies, "fixes": []})

    def run(command, **_kwargs):
        if command[0] == "uv":
            return subprocess.CompletedProcess(command, 0)
        return subprocess.CompletedProcess(command, status, stdout=report)

    monkeypatch.setattr(dependency_audit.subprocess, "run", run)
    destination = tmp_path / "core.json"
    if valid:
        assert dependency_audit.scan(tmp_path, "core", destination, baseline=False) == status
    else:
        with pytest.raises(ValueError):
            dependency_audit.scan(tmp_path, "core", destination, baseline=False)
    assert destination.read_text() == report
