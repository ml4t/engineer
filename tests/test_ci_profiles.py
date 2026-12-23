"""Exercise change-specific qualification against real Git commits and the shared gate."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.ci.ci_profiles import PLATFORMS, PYTHONS, baseline_sha, matrix

ROOT = Path(__file__).parents[1]


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def _commit() -> str:
    _git("add", ".")
    _git("commit", "-qm", "test change")
    return _git("rev-parse", "HEAD")


def _lock(docutils: str, numpy: str) -> str:
    return f'''version = 1

[[package]]
name = "docutils"
version = "{docutils}"
source = {{ registry = "https://pypi.org/simple" }}
wheels = [{{ url = "https://files.pythonhosted.org/docutils-{docutils}-py3-none-any.whl" }}]

[[package]]
name = "numpy"
version = "{numpy}"
source = {{ registry = "https://pypi.org/simple" }}
wheels = [{{ url = "https://files.pythonhosted.org/numpy-{numpy}-cp312-cp312-win_amd64.whl" }}]
'''


@pytest.fixture
def history(tmp_path: Path, monkeypatch) -> str:
    monkeypatch.chdir(tmp_path)
    _git("init", "-q")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    _git("config", "commit.gpgsign", "false")
    Path("uv.lock").write_text(_lock("0.23", "2.5.0"))
    for path in ("src/ml4t/engineer/features/momentum.py", "src/ml4t/engineer/store/io.py"):
        file = Path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("value = 1\n")
    Path("README.md").write_text("# Engineer\n")
    return _commit()


def _cells(base: str, *, release: bool = False) -> set[tuple[str, str, bool]]:
    return {
        (cell["os"], cell["python-version"], cell["native-stress"])
        for cell in matrix(base, release=release)["include"]
    }


def test_universal_docutils_update_stays_on_linux(history: str) -> None:
    Path("uv.lock").write_text(_lock("0.23.2", "2.5.0"))
    _commit()
    assert _cells(history) == {("ubuntu-latest", "3.12", False), ("ubuntu-latest", "3.15", False)}


def test_native_distribution_change_adds_both_platforms(history: str) -> None:
    Path("uv.lock").write_text(_lock("0.23", "2.5.1"))
    _commit()
    assert _cells(history) == {
        ("ubuntu-latest", "3.12", True),
        ("ubuntu-latest", "3.15", True),
        ("macos-latest", "3.15", True),
        ("windows-latest", "3.15", True),
    }


def test_rename_away_from_native_feature_still_triggers_stress(history: str) -> None:
    _git("mv", "src/ml4t/engineer/features/momentum.py", "retired_feature.py")
    _commit()
    assert _cells(history) == {("ubuntu-latest", "3.12", True), ("ubuntu-latest", "3.15", True)}


def test_store_rename_retains_platform_tests(history: str) -> None:
    _git("mv", "src/ml4t/engineer/store/io.py", "retired_store.py")
    _commit()
    assert _cells(history) == {
        ("ubuntu-latest", "3.12", False),
        ("ubuntu-latest", "3.15", False),
        ("macos-latest", "3.15", False),
        ("windows-latest", "3.15", False),
    }


def test_null_push_baseline_routes_conservatively() -> None:
    assert baseline_sha("push", {"before": None}) == ""
    assert _cells(baseline_sha("push", {"before": None})) == _cells("")


def test_numba_wrapper_change_qualifies_all_platforms(history: str) -> None:
    Path("src/ml4t/engineer/_numba.py").write_text("value = 1\n")
    _commit()
    assert _cells(history) == {
        ("ubuntu-latest", "3.12", True),
        ("ubuntu-latest", "3.15", True),
        ("macos-latest", "3.15", True),
        ("windows-latest", "3.15", True),
    }


def test_missing_baseline_is_conservative_and_release_is_full() -> None:
    assert _cells("") == {
        ("ubuntu-latest", "3.12", True),
        ("ubuntu-latest", "3.15", True),
        ("macos-latest", "3.15", True),
        ("windows-latest", "3.15", True),
    }
    assert _cells("", release=True) == {
        (platform, python, False) for platform in PLATFORMS for python in PYTHONS
    }


@pytest.fixture
def shared_policy(tmp_path: Path) -> Path:
    shared = Path(os.environ.get("ML4T_CI_POLICY_FILE", ROOT / ".ecosystem/scripts/ci_policy.py"))
    if not shared.is_file():
        pytest.skip(
            "Pinned ecosystem evaluator is qualified in the dedicated policy integration run"
        )
    destination = tmp_path / ".ecosystem/scripts/ci_policy.py"
    destination.parent.mkdir(parents=True)
    shutil.copyfile(shared, destination)
    return destination


@pytest.fixture
def decision(shared_policy: Path, tmp_path: Path) -> tuple[str, list[str], Path]:
    assert shared_policy.is_file()
    workflow = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["decision"]
    step = next(step for step in job["steps"] if step.get("name") == "Require every applicable job")
    return step["run"], job["needs"], tmp_path


@pytest.mark.parametrize("docs_only", [True, False])
def test_actual_classifier_for_readme_edit_and_rename_into_code(
    history: str, shared_policy: Path, tmp_path: Path, docs_only: bool
) -> None:
    if docs_only:
        Path("README.md").write_text("# Engineer\nClarified installation.\n")
    else:
        _git("mv", "README.md", "unexpected.py")
    assert shared_policy.is_file()
    _git("add", "-u")
    _git("commit", "-qm", "test classification")
    head = _git("rev-parse", "HEAD")
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"pull_request": {"base": {"sha": history}, "head": {"sha": head}}})
    )
    output = tmp_path / "output.txt"
    workflow = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    command = next(
        step["run"]
        for step in workflow["jobs"]["classify"]["steps"]
        if step.get("id") == "classify"
    )
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", command],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_SHA": head,
            "GITHUB_OUTPUT": str(output),
            "RELEASE_VERSION": "",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"docs_only={str(docs_only).lower()}" in output.read_text().splitlines()


@pytest.mark.parametrize("docs_only", ["true", "false"])
@pytest.mark.parametrize("failure", [None, "failed", "cancelled", "missing", "unexpected-skip"])
def test_actual_decision_command_requires_complete_job_partition(
    decision, docs_only, failure
) -> None:
    command, jobs, cwd = decision
    needs = {
        job: {
            "result": "success"
            if docs_only == "false" or job in ("classify", "documentation")
            else "skipped"
        }
        for job in jobs
    }
    target = "documentation" if docs_only == "true" else "test"
    if failure == "missing":
        del needs[target]
    elif failure == "unexpected-skip":
        needs[target]["result"] = "skipped"
    elif failure:
        needs[target]["result"] = "failure" if failure == "failed" else "cancelled"
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", command],
        cwd=cwd,
        env={**os.environ, "DOCS_ONLY": docs_only, "NEEDS_JSON": json.dumps(needs)},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == (failure is None), result.stdout + result.stderr


def test_actual_decision_rejects_unexpected_success_and_missing_classification(decision) -> None:
    command, jobs, cwd = decision
    for docs_only in ("true", ""):
        needs = {job: {"result": "success"} for job in jobs}
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", command],
            cwd=cwd,
            env={**os.environ, "DOCS_ONLY": docs_only, "NEEDS_JSON": json.dumps(needs)},
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
