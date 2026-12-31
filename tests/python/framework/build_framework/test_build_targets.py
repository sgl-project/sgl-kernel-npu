import shlex
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]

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
NEEDS_POSIX_SHELL = sys.platform == "win32" or _bash_major_version() < 4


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


@unittest.skipIf(
    NEEDS_POSIX_SHELL,
    "needs a POSIX Bash 4+ shell sharing the repo path",
)
class BuildTargetsTest(unittest.TestCase):
    def test_deepep_detects_local_soc(self):
        cases = [
            ("950", "Ascend950", "deepep"),
            ("a3", "Ascend910_9382", "deepep"),
            ("a2", "Ascend910B1", "deepep2"),
        ]
        for chip, expected_soc, expected_variant in cases:
            with self.subTest(chip=chip):
                done = resolve_soc("deepep", chip=chip)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(f"DeepEP SOC_VERSION: {expected_soc}", done.stdout)
                self.assertIn(f"DeepEP variant: {expected_variant}", done.stdout)
                self.assertIn("CMake SOC_VERSION: Ascend910_9382", done.stdout)

    def test_explicit_soc_version_skips_detection(self):
        """An explicit argument must win over whatever the local NPU reports."""
        cases = [
            ("910B", "Ascend910B1", "deepep2"),
            ("910", "Ascend910_9382", "deepep"),
            ("950", "Ascend950", "deepep"),
            ("Ascend950PR_9599", "Ascend950", "deepep"),
        ]
        for requested_soc, expected_soc, expected_variant in cases:
            with self.subTest(requested_soc=requested_soc):
                done = resolve_soc("deepep", chip="950", requested_soc=requested_soc)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(f"DeepEP SOC_VERSION: {expected_soc}", done.stdout)
                self.assertIn(f"DeepEP variant: {expected_variant}", done.stdout)

    def test_deepep_refuses_unrecognized_chip(self):
        """deepep picks its ops variant from the SoC, so it must not guess."""
        done = resolve_soc("deepep", chip="unknown")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Cannot determine the device type", done.stdout + done.stderr)

    def test_removed_targets_print_migration_command(self):
        cases = [
            (["kernels", "910"], "A2/A3: python3 setup.py --arch-version 2201"),
            (
                ["kernels", "Ascend950PR_9599"],
                "Ascend 950: python3 setup.py --arch-version 3510",
            ),
            (["attentions"], "python3 setup.py --arch-version 2201"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                done = subprocess.run(
                    ["bash", "build.sh", "-a", *args],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(expected, done.stderr)


if __name__ == "__main__":
    unittest.main()
