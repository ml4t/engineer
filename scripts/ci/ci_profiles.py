"""Select installed-wheel platforms and native stress for Engineer CI."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

PYTHONS = ("3.12", "3.13", "3.14", "3.15")
PLATFORMS = ("ubuntu-latest", "macos-latest", "windows-latest")
NATIVE_PREFIXES = (
    "src/ml4t/engineer/features/",
    "src/ml4t/engineer/core/",
    "src/ml4t/engineer/bars/",
    "src/ml4t/engineer/labeling/",
    "tests/features/",
    "tests/core/",
    "tests/bars/",
    "tests/labeling/",
)
NATIVE_FILES = {
    "src/ml4t/engineer/api.py",
    "src/ml4t/engineer/_numba.py",
    "tests/test_all_features_integration.py",
    "tests/test_numba_compat.py",
    "scripts/ci/native_stress.py",
}
PLATFORM_PREFIXES = (
    "src/ml4t/engineer/store/",
    "src/ml4t/engineer/artifacts/",
    "tests/store/",
)


def baseline_sha(event_name: str, event: dict) -> str:
    sha = None
    if event_name == "pull_request":
        sha = ((event.get("pull_request") or {}).get("base") or {}).get("sha")
    elif event_name == "push":
        sha = event.get("before")
    return sha if isinstance(sha, str) else ""


def native_packages(text: str) -> dict:
    packages = {}
    for package in tomllib.loads(text)["package"]:
        if "registry" not in package.get("source", {}):
            continue
        wheels = package.get("wheels", [])
        if not wheels or any(not wheel["url"].endswith("-none-any.whl") for wheel in wheels):
            packages.setdefault(package["name"], []).append(package)
    return packages


def risks(base: str) -> tuple[bool, bool]:
    """Return native-stress and additional-platform risks from the trusted diff."""
    if not re.fullmatch(r"[0-9a-f]{40}", base) or base == "0" * 40:
        return True, True
    try:
        subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], check=True)
        # Treat renames as delete plus add, so both old and new paths are inspected.
        changed = (
            subprocess.check_output(
                ["git", "diff", "--name-only", "-z", "--no-renames", base, "HEAD"]
            )
            .decode("utf-8")
            .split("\0")
        )
        native = any(path in NATIVE_FILES or path.startswith(NATIVE_PREFIXES) for path in changed)
        platform = any(path.startswith(PLATFORM_PREFIXES) for path in changed)
        platform |= "src/ml4t/engineer/_numba.py" in changed
        platform |= "scripts/ci/candidate.py" in changed
        dependency_risk = "pyproject.toml" in changed
        if "uv.lock" in changed:
            old_lock = subprocess.check_output(["git", "show", f"{base}:uv.lock"], text=True)
            new_lock = subprocess.check_output(["git", "show", "HEAD:uv.lock"], text=True)
            dependency_risk |= native_packages(old_lock) != native_packages(new_lock)
        return native or dependency_risk, platform or dependency_risk
    except (OSError, UnicodeError, ValueError, KeyError, subprocess.SubprocessError):
        return True, True


def matrix(base: str, *, release: bool) -> dict:
    if release:
        cells = [(os_name, version, False) for os_name in PLATFORMS for version in PYTHONS]
    else:
        native, platform = risks(base)
        cells = [(PLATFORMS[0], version, native) for version in (PYTHONS[0], PYTHONS[-1])]
        if platform:
            cells.extend((os_name, PYTHONS[-1], native) for os_name in PLATFORMS[1:])
    return {
        "include": [
            {"os": os_name, "python-version": version, "native-stress": stress}
            for os_name, version, stress in cells
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-version", default="")
    args = parser.parse_args()
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    base = baseline_sha(os.environ["GITHUB_EVENT_NAME"], event)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(
            "matrix=" + json.dumps(matrix(base, release=bool(args.release_version))) + "\n"
        )


if __name__ == "__main__":
    main()
