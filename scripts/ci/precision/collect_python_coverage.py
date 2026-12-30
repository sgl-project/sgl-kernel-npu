#!/usr/bin/env python3
"""Collect per-test-file Python coverage for the sgl-kernel-npu operator module.

Each test file runs in its own ``coverage run`` process and writes its data into
``<output-dir>/<repo-relative test path>/covdata/coverage.*`` so that the
precision-test action builds exactly one map entry per test file.

Only ``tests/python/operators`` and ``tests/python/framework`` are collected;
the deepep module is out of scope for precision testing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# scripts/ci/precision/collect_python_coverage.py -> repository root
ROOT = Path(__file__).resolve().parents[3]
TEST_ROOTS = ("tests/python/operators", "tests/python/framework")
# Measure the installed package only. Framework UT deliberately loads checkout
# sources (python/sgl_kernel_npu/sgl_kernel_npu) into an isolated namespace, and
# precision-test truncates covered paths after the first "sgl_kernel_npu/", so
# checkout paths would keep a residual prefix and never resolve against covstub.
# coverage collects nothing when --include is repeated, so keep one comma-joined flag.
SOURCE_INCLUDE = ",".join(
    (
        "*/site-packages/sgl_kernel_npu/*",
        "*/dist-packages/sgl_kernel_npu/*",
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", default="coverage-out", help="directory for the coverage output"
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="skip collection and only merge the existing per-file coverage data",
    )
    return parser.parse_args()


def quarantine_entries() -> set[str]:
    """Kept in sync with the KERNEL_TEST_SKIP semantics of scripts/run_kernel_tests.sh."""
    entries = set()
    for line in os.environ.get("KERNEL_TEST_SKIP", "").splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            entries.add(entry)
    return entries


def discover_tests() -> list[Path]:
    tests: list[Path] = []
    for root in TEST_ROOTS:
        tests.extend((ROOT / root).rglob("test_*.py"))
    return sorted(tests)


def run_test_file(test_file: Path, output_dir: Path) -> int:
    covdata_dir = output_dir / test_file.relative_to(ROOT) / "covdata"
    covdata_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["COVERAGE_FILE"] = str(covdata_dir / "coverage")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH", "")])
    )
    command = [
        sys.executable,
        "-m",
        "coverage",
        "run",
        "--branch",
        "--parallel-mode",
        f"--include={SOURCE_INCLUDE}",
        "-m",
        "pytest",
        str(test_file),
        "-q",
        "--tb=short",
        "--enable-perf=false",
    ]
    print(f"::group::{test_file.relative_to(ROOT)}", flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env)
    print("::endgroup::", flush=True)
    return result.returncode


def collect(output_dir: Path) -> dict:
    entries = quarantine_entries()
    prefix = (
        f"{os.environ.get('CANN_VERSION', '')}|{os.environ.get('NPU_HARDWARE', '')}|"
    )

    skipped: list[str] = []
    returncodes: dict[str, int] = {}

    def flush() -> dict:
        run_log = {
            "skipped_test_files": sorted(skipped),
            "returncodes": returncodes,
        }
        (output_dir / "run_log.json").write_text(
            json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return run_log

    for test_file in discover_tests():
        relative = test_file.relative_to(ROOT).as_posix()
        if prefix + relative in entries:
            skipped.append(relative)
            continue
        returncodes[relative] = run_test_file(test_file, output_dir)
        # Flush after every file so an interrupted collection still records how far it got.
        flush()

    return flush()


def merge(output_dir: Path) -> int:
    data_files = sorted(output_dir.glob("tests/**/covdata/coverage*"))
    if not data_files:
        print("::error::no coverage data files were found")
        return 1

    run_log_path = output_dir / "run_log.json"
    run_log = (
        json.loads(run_log_path.read_text(encoding="utf-8"))
        if run_log_path.exists()
        else {"skipped_test_files": [], "returncodes": {}}
    )
    cases_with_data = {path.parent.parent for path in data_files}
    report = {
        "discovered_test_files": len(run_log["returncodes"])
        + len(run_log["skipped_test_files"]),
        "skipped_test_files": run_log["skipped_test_files"],
        "test_files_with_coverage": len(cases_with_data),
        "failed_test_files": sorted(
            relative for relative, code in run_log["returncodes"].items() if code != 0
        ),
        "data_files": len(data_files),
    }
    (output_dir / "collection_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))

    env = os.environ.copy()
    env["COVERAGE_FILE"] = str(output_dir / ".coverage")
    combine = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "combine",
            "--keep",
            *[str(path) for path in data_files],
        ],
        cwd=ROOT,
        env=env,
    )
    if combine.returncode:
        return combine.returncode
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "xml",
            "-o",
            str(output_dir / "coverage.xml"),
        ],
        cwd=ROOT,
        env=env,
    ).returncode


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.merge_only:
        collect(output_dir)
    return merge(output_dir)


if __name__ == "__main__":
    sys.exit(main())
