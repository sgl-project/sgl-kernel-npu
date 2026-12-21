import shlex
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# npu-smi reports Ascend 950 from the device-level query, while A2/A3 need a chip id.
FAKE_NPU_SMI = {
    "950": 'echo "  Chip Name  : Ascend950PR"',
    "a3": 'if [[ "$*" == *"-c 0"* ]]; then echo "  Chip Name  : Ascend910"; fi',
    "a2": 'if [[ "$*" == *"-c 0"* ]]; then echo "  Chip Name  : 910B4"; fi',
    "unknown": 'echo "  Chip Name  : Ascend310P3"',
}


def _bash_major_version() -> int:
    if sys.platform == "win32":
        return 0
    try:
        done = subprocess.run(
            ["bash", "-c", "printf %s ${BASH_VERSINFO[0]:-0}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return 0
    version = done.stdout.strip()
    return int(version) if version.isdigit() else 0


# On Windows `bash` resolves to WSL, which receives the repo path untranslated
# and whose mktemp/stdout handling breaks under an inherited Windows environment.
# build.sh also uses Bash 4+ parameter expansion (${var,,}), so skip older Bash
# such as stock macOS Bash 3.2.
needs_posix_shell = pytest.mark.skipif(
    sys.platform == "win32" or _bash_major_version() < 4,
    reason="needs a POSIX Bash 4+ shell sharing the repo path",
)


def resolve_soc(target, chip=None, requested_soc=""):
    """Run build.sh's target and SoC resolution with npu-smi faked to report ``chip``."""
    stub = ""
    if chip is not None:
        stub = f"""
        printf '%s\\n' '#!/usr/bin/env bash' {shlex.quote(FAKE_NPU_SMI[chip])} \\
            > "$fake_bin/npu-smi"
        chmod +x "$fake_bin/npu-smi"
        """

    script = f"""
        set -e
        fake_bin="$(mktemp -d)"
        {stub}
        export PATH="$fake_bin:/usr/bin:/bin"
        set +e
        source ./build.sh
        BUILD_TARGET={shlex.quote(target)}
        REQUESTED_SOC_VERSION={shlex.quote(requested_soc)}
        configure_build_target
        configure_soc_version
    """
    return subprocess.run(
        ["bash", "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.mark.parametrize(
    ("chip", "expected_soc", "expected_variant"),
    [
        ("950", "Ascend950", "deepep"),
        ("a3", "Ascend910_9382", "deepep"),
        ("a2", "Ascend910B1", "deepep2"),
    ],
)
@needs_posix_shell
def test_deepep_detects_local_soc(chip, expected_soc, expected_variant):
    done = resolve_soc("deepep", chip=chip)

    assert done.returncode == 0, done.stderr
    assert f"DeepEP SOC_VERSION: {expected_soc}" in done.stdout
    assert f"DeepEP variant: {expected_variant}" in done.stdout
    assert "CMake SOC_VERSION: Ascend910_9382" in done.stdout


@pytest.mark.parametrize(
    ("requested_soc", "expected_soc", "expected_variant"),
    [
        ("910B", "Ascend910B1", "deepep2"),
        ("910", "Ascend910_9382", "deepep"),
        ("950", "Ascend950", "deepep"),
        ("Ascend950PR_9599", "Ascend950", "deepep"),
    ],
)
@needs_posix_shell
def test_explicit_soc_version_skips_detection(
    requested_soc, expected_soc, expected_variant
):
    """An explicit argument must win over whatever the local NPU reports."""
    done = resolve_soc("deepep", chip="950", requested_soc=requested_soc)

    assert done.returncode == 0, done.stderr
    assert f"DeepEP SOC_VERSION: {expected_soc}" in done.stdout
    assert f"DeepEP variant: {expected_variant}" in done.stdout


@needs_posix_shell
def test_deepep_refuses_unrecognized_chip():
    """deepep picks its ops variant from the SoC, so it must not guess."""
    done = resolve_soc("deepep", chip="unknown")

    assert done.returncode != 0
    assert "Cannot determine the device type" in done.stdout + done.stderr


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["kernels", "910"], "A2/A3: python3 setup.py --arch-version 2201"),
        (
            ["kernels", "Ascend950PR_9599"],
            "Ascend 950: python3 setup.py --arch-version 3510",
        ),
        (["attentions"], "python3 setup.py --arch-version 2201"),
    ],
)
@needs_posix_shell
def test_removed_targets_print_migration_command(args, expected):
    done = subprocess.run(
        ["bash", "build.sh", "-a", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    assert done.returncode != 0
    assert expected in done.stderr
