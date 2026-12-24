"""Collect unfiltered dependency scans and invoke the shared ecosystem policy."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

PROFILES = {
    "core": ("--no-dev",),
    "contributor": ("--all-extras", "--all-groups"),
}


def prepare_baseline(revision: str, directory: Path) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or revision == "0" * 40:
        raise ValueError("Expected a full, nonzero trusted baseline commit SHA")
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], check=True)
    directory.mkdir()
    for filename in ("pyproject.toml", "uv.lock"):
        content = subprocess.check_output(["git", "show", f"{revision}:{filename}"])
        (directory / filename).write_bytes(content)


def scan(project: Path, scope: str, destination: Path, *, baseline: bool) -> int:
    requirements = destination.with_suffix(".txt")
    if scope == "build":
        metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
        build_input = destination.with_suffix(".in")
        build_input.write_text(
            "\n".join(metadata["build-system"]["requires"]) + "\n", encoding="utf-8"
        )
        command = [
            "uv",
            "pip",
            "compile",
            "--python",
            sys.executable,
            "--only-binary",
            ":all:",
            "--generate-hashes",
            "--output-file",
            str(requirements),
            str(build_input),
        ]
    else:
        command = [
            "uv",
            "export",
            "--project",
            str(project),
            "--python",
            sys.executable,
            "--frozen" if baseline else "--locked",
            *PROFILES[scope],
            "--no-emit-project",
            "--no-hashes",
            "--output-file",
            str(requirements),
        ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip_audit",
            "--strict",
            "--no-deps",
            "--disable-pip",
            "--format",
            "json",
            "--requirement",
            str(requirements),
            "--progress-spinner",
            "off",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    destination.write_text(result.stdout, encoding="utf-8")
    if result.returncode not in (0, 1):
        raise ValueError(f"Scanner failed (exit {result.returncode}) for {destination.name}")
    report = json.loads(result.stdout)
    if not isinstance(report, dict) or report.get("fixes") != []:
        raise ValueError(f"Malformed audit report in {destination.name}")
    dependencies = report["dependencies"]
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError(f"Missing audited dependencies in {destination.name}")
    findings = 0
    for package in dependencies:
        if (
            not isinstance(package, dict)
            or "skip_reason" in package
            or not isinstance(package.get("vulns"), list)
            or not isinstance(package.get("name"), str)
            or not isinstance(package.get("version"), str)
        ):
            raise ValueError(f"Incomplete package scan in {destination.name}: {package!r}")
        for finding in package["vulns"]:
            findings += 1
            print(
                f"{destination.stem}: {package['name']} {package['version']} "
                f"{finding['id']} fixes={finding['fix_versions']}",
                flush=True,
            )
    if bool(findings) != (result.returncode == 1):
        raise ValueError(f"Scanner status disagrees with report for {destination.name}")
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-sha", default="")
    parser.add_argument("--release-version", default="")
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline_project = args.output / "baseline-source"
    use_baseline = bool(args.baseline_sha and not args.release_version)
    baseline_ready = False
    failed = False
    if use_baseline:
        try:
            prepare_baseline(args.baseline_sha, baseline_project)
            baseline_ready = True
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"Cannot prepare trusted baseline: {exc}", file=sys.stderr, flush=True)
            failed = True
    else:
        print("Strict audit: release qualification or no event baseline supplied", flush=True)

    for scope in (*PROFILES, "build"):
        candidate = args.output / f"{scope}-candidate.json"
        baseline = args.output / f"{scope}-baseline.json"
        candidate_status = None
        baseline_status = None
        try:
            candidate_status = scan(Path.cwd(), scope, candidate, baseline=False)
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            print(f"Candidate {scope} scan failed: {exc}", file=sys.stderr, flush=True)
            failed = True
        if baseline_ready:
            try:
                baseline_status = scan(baseline_project, scope, baseline, baseline=True)
            except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
                print(f"Baseline {scope} scan failed: {exc}", file=sys.stderr, flush=True)
                failed = True
        if candidate_status is None:
            continue
        if scope in ("core", "build"):
            failed |= candidate_status != 0
        if not use_baseline:
            failed |= candidate_status != 0
        elif baseline_status is not None:
            decision = subprocess.run(
                [
                    sys.executable,
                    str(args.evaluator),
                    "--scope",
                    f"engineer/{scope}",
                    "--candidate",
                    str(candidate),
                    "--baseline",
                    str(baseline),
                ],
                check=False,
            )
            failed |= decision.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
