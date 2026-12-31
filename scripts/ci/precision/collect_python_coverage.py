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
import shutil
import subprocess
import sys
import time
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


# scripts/run_kernel_tests.sh skips this case on 950 outside KERNEL_TEST_SKIP (Philox
# mismatches); mirror it here so both A5 legs collect exactly what the gate runs.
GATE_EXTRA_SKIPS = {
    ("950", "tests/python/operators/sample/test_markov_sample_step_triton.py"),
}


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
    parser.add_argument(
        "--per-file-timeout",
        type=int,
        default=1800,
        help="seconds allowed for one test file before it is recorded as failed (0 disables)",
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


def run_test_file(test_file: Path, output_dir: Path, timeout: int) -> tuple[int, bool]:
    covdata_dir = output_dir / test_file.relative_to(ROOT) / "covdata"
    covdata_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["COVERAGE_FILE"] = str(covdata_dir / "coverage")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH", "")])
    )
    # Keep standalone runs aligned with the gate: scripts/run_kernel_tests.sh exports
    # ACL_OP_SELECT_IMPL_MODE and the daily/PR workflows set TORCH_EXTENSIONS_DIR.
    env.setdefault("ACL_OP_SELECT_IMPL_MODE", "high_precision")
    env.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")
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
    try:
        result = subprocess.run(
            command, cwd=ROOT, env=env, timeout=timeout if timeout > 0 else None
        )
    except subprocess.TimeoutExpired:
        print(
            f"::warning::{test_file.relative_to(ROOT)} exceeded the per-file timeout "
            f"of {timeout}s and is recorded as failed",
            flush=True,
        )
        print("::endgroup::", flush=True)
        return 124, True
    print("::endgroup::", flush=True)
    return result.returncode, False


def collect(output_dir: Path, per_file_timeout: int) -> dict:
    entries = quarantine_entries()
    hardware = os.environ.get("NPU_HARDWARE", "")
    prefix = f"{os.environ.get('CANN_VERSION', '')}|{hardware}|"

    skipped: list[str] = []
    returncodes: dict[str, int] = {}
    timed_out: list[str] = []
    durations: dict[str, float] = {}

    def flush() -> dict:
        run_log = {
            "skipped_test_files": sorted(skipped),
            "returncodes": returncodes,
            "timed_out_test_files": sorted(timed_out),
            "durations": durations,
        }
        (output_dir / "run_log.json").write_text(
            json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return run_log

    for test_file in discover_tests():
        relative = test_file.relative_to(ROOT).as_posix()
        if prefix + relative in entries or (hardware, relative) in GATE_EXTRA_SKIPS:
            skipped.append(relative)
            continue
        started = time.monotonic()
        returncode, is_timeout = run_test_file(test_file, output_dir, per_file_timeout)
        returncodes[relative] = returncode
        durations[relative] = round(time.monotonic() - started, 3)
        if is_timeout:
            timed_out.append(relative)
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
        "timed_out_test_files": run_log.get("timed_out_test_files", []),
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


def reset_output(output_dir: Path) -> None:
    """Drop data from earlier runs so a rerun cannot inherit stale per-file coverage."""
    tests_dir = output_dir / "tests"
    if tests_dir.is_dir():
        shutil.rmtree(tests_dir)
    for name in ("run_log.json", "collection_report.json", "coverage.xml"):
        stale = output_dir / name
        if stale.exists():
            stale.unlink()
    for stale in output_dir.glob(".coverage*"):
        stale.unlink()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.merge_only:
        # combine --keep leaves the parallel data files in place, so a rerun would otherwise
        # merge coverage of cases that were deleted or newly quarantined.
        reset_output(output_dir)
        collect(output_dir, args.per_file_timeout)
    return merge(output_dir)


if __name__ == "__main__":
    sys.exit(main())
