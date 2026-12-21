"""Exercise the Release command and the promotion gate without a runner."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3] / ".github"
ENABLED = "vars.KERNEL_THIRD_PARTY_CACHE_DISABLED != 'true'"
LOCK = "sha256:" + "1" * 64


def jobs(name):
    return yaml.safe_load((ROOT / "workflows" / name).read_text())["jobs"]


class Safeguards(unittest.TestCase):
    def test_disable_bypasses_even_previous_matrix_outputs(self):
        workflow = jobs("build_and_release.yml")
        self.assertIn(ENABLED, workflow["release-cache"]["if"])
        job = workflow["build-and-release"]
        for expression in (
            job["container"]["image"],
            job["env"]["PINNED_IMAGE"],
            job["env"]["APPROVED_LOCK"],
        ):
            self.assertIn(ENABLED + " && fromJSON(", expression)
        self.assertRegex(job["container"]["image"], r"\|\|\s+format\(")
        for key in ("PINNED_IMAGE", "APPROVED_LOCK"):
            self.assertIn("|| ''", job["env"][key])
        self.assertIn(ENABLED, jobs("third-party-refresh.yml")["plan"]["if"])

    def test_release_argv(self):
        job = jobs("build_and_release.yml")["build-and-release"]
        self.assertEqual(
            job["env"]["BUILD_JOBS"],
            "${{ vars.KERNEL_RELEASE_SERIAL == 'true' && '16' || '32' }}",
        )
        command = next(s["run"] for s in job["steps"] if "setup.py" in s.get("run", ""))
        for arch in ("2201", "3510"):
            for count in ("16", "32"):
                with self.subTest(arch=arch, count=count):
                    result = subprocess.run(
                        [
                            "bash",
                            "-e",
                            "-c",
                            'bash() { printf "%s\\n" "$@"; }\n' + command,
                        ],
                        capture_output=True,
                        text=True,
                        env=dict(BUILD_JOBS=count, ARCH_VERSION=arch),
                        check=True,
                    )
                    expected = (
                        ".github/scripts/release_kernel.sh python3 setup.py "
                        f"--arch-version {arch} --ops all --artifact wheel --jobs {count}"
                    )
                    if count == "32":
                        expected += " --third-party-workers 2 --overlap-native"
                    self.assertEqual(result.stdout.splitlines()[2:], expected.split())

    def test_only_verified_digest_reaches_promotion(self):
        workflow = jobs("third-party-refresh-target.yml")
        for key in ("configure", "promote"):
            self.assertIn(ENABLED, workflow[key]["if"])
        verify = workflow["verify"]
        self.assertEqual(verify["cache-mode"], "read")
        self.assertEqual(verify["steps"][0]["with"]["submodules"], "recursive")
        restore, smoke = verify["steps"][-2:]
        self.assertTrue(restore["run"].endswith(" verify-restored"))
        self.assertTrue(smoke["run"].endswith(" verify-wheel"))
        self.assertEqual(smoke["id"], "smoke")
        self.assertEqual(
            smoke["env"]["APPROVED_LOCK"], "${{ needs.build.outputs.lock }}"
        )
        self.assertEqual(
            verify["outputs"]["verified"], "${{ steps.smoke.outputs.verified }}"
        )
        for check in (
            "needs.verify.result == 'success'",
            "needs.build.outputs.lock != ''",
            "needs.verify.outputs.verified == needs.build.outputs.lock",
            "needs.build.outputs.lock != needs.configure.outputs.lock",
        ):
            self.assertIn(check, workflow["promote"]["if"])
        for key in ("build", "verify"):
            self.assertNotIn("PROMOTION_TOKEN", str(workflow[key]))

    def test_assembly_misses_install_or_load_failure_block_approval(self):
        # Simulate external commands. The gate and the hit reader are real.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / ".github/scripts"
            scripts.mkdir(parents=True)
            (root / "scripts").mkdir()
            (root / "scripts/third_party_ci_cache.py").write_text(
                """import json
print(json.dumps({"units": [{"name": "one", "status": "key"}]}))
"""
            )
            (root / "setup.py").write_text(
                """import os, sys
from pathlib import Path
case = os.environ["CASE"]
assert sys.argv[1:] == "--arch-version 3510 --ops all --artifact wheel --jobs 32".split()
assert case != "build"
print("Third-party cache " + ("miss" if case == "miss" else "hit") + ": one")
if case != "empty":
    Path("output/sgl_kernel_npu-one.whl").touch()
if case == "ambiguous":
    Path("output/sgl_kernel_npu-two.whl").touch()
"""
            )
            (root / "pip.py").write_text(
                """import os, sys
from pathlib import Path
assert "--no-deps" in sys.argv and "--no-index" in sys.argv
assert os.environ["CASE"] != "install"
Path(sys.argv[sys.argv.index("--target")+1]).mkdir()
"""
            )
            (scripts / "third_party_wheel_smoke.py").write_text(
                """import os, sys
from pathlib import Path
assert sys.flags.isolated
assert Path(sys.argv[sys.argv.index("--site")+1]).is_dir()
assert sys.argv[sys.argv.index("--dependency-lock-id")+1] == os.environ["APPROVED_LOCK"]
assert os.environ["CASE"] != "load"
"""
            )
            output = root / "out"
            (root / "output").mkdir()
            for case in (
                "empty",
                "build",
                "install",
                "load",
                "miss",
                "ok",
                "ambiguous",
            ):
                with self.subTest(case=case):
                    output.write_text("")
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(ROOT / "scripts/third_party_cache_workflow.py"),
                            "verify-wheel",
                        ],
                        cwd=root,
                        env=dict(
                            GITHUB_WORKSPACE=tmp,
                            GITHUB_OUTPUT=str(output),
                            APPROVED_LOCK=LOCK,
                            ARCH_VERSION="3510",
                            CANN_VERSION="9.2.0",
                            CACHE_PROFILE="pr",
                            BUILD_ENV_ID=LOCK,
                            BUILD_JOBS="32",
                            CASE=case,
                        ),
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        result.returncode == 0, case == "ok", result.stderr
                    )
                    self.assertEqual(
                        output.read_text(), f"verified={LOCK}\n" if case == "ok" else ""
                    )
                    if case == "miss":
                        self.assertIn("Expected full third-party hits", result.stderr)


if __name__ == "__main__":
    unittest.main()
