"""Guard the PR wheel handoff and manual cache checks without a runner or CANN."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


def workflow(name):
    # Keep "on" and "true" as strings, as written in the workflow.
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = workflow("third-party-cache.yml")
        cls.build = cls.pilot["jobs"]["build"]
        caller = workflow("pr-build-kernel-wheel.yml")["jobs"]
        cls.call = caller["cache-pilot"]
        cls.standard = caller["build-kernel-wheel"]
        cls.steps = {step["id"]: step for step in cls.build["steps"] if "id" in step}

    def test_only_pr_pilot_is_optional(self):
        self.assertEqual(self.call["cache-mode"], "read")
        self.assertIn("github.event_name == 'pull_request'", self.call["if"])
        self.assertIn("KERNEL_THIRD_PARTY_CI_PR_TARGETS", self.call["if"])
        for job in (self.call, self.build):
            self.assertIn("vars.KERNEL_THIRD_PARTY_CACHE_DISABLED != 'true'", job["if"])
        for job in (self.pilot["jobs"]["configure"], self.build):
            self.assertEqual(
                job["continue-on-error"], "${{ github.event_name == 'pull_request' }}"
            )
        self.assertNotIn("continue-on-error", self.standard)
        for step in self.standard["steps"] + self.build["steps"]:
            self.assertNotIn("continue-on-error", step)
        self.assertEqual(self.standard["needs"], "cache-pilot")
        self.assertEqual(
            self.standard["if"],
            "!cancelled() && needs.cache-pilot.result != 'cancelled' && "
            "(needs.cache-pilot.result != 'success' || "
            "needs.cache-pilot.outputs.wheel_artifact != format('kernel-wheel-{0}-{1}-{2}', "
            "inputs.cann_version, inputs.npu_hardware, github.sha))",
        )

    def test_both_builds_deliver_the_same_wheel_to_device_tests(self):
        group = workflow("pr-test-kernel-group.yml")["jobs"]["run-kernel-group"]
        download = next(
            s
            for s in group["steps"]
            if "actions/download-artifact@" in s.get("uses", "")
        )
        expected = download["with"]["name"]
        for job in (self.standard, self.build):
            upload = next(
                s for s in job["steps"] if s.get("with", {}).get("name") == expected
            )
            self.assertTrue(upload["uses"].startswith("actions/upload-artifact@"))
            self.assertEqual(upload["with"]["overwrite"], "true")
            self.assertEqual(upload["with"]["if-no-files-found"], "error")
        result = self.steps["result"]
        self.assertEqual(result["env"]["ARTIFACT_NAME"], expected)
        self.assertEqual(
            result["env"]["ARTIFACT_ID"], "${{ steps.upload.outputs.artifact-id }}"
        )
        self.assertEqual(
            self.build["outputs"]["wheel_artifact"], "${{ steps.result.outputs.name }}"
        )
        outputs = self.pilot["on"]["workflow_call"]["outputs"]
        self.assertEqual(
            outputs["wheel_artifact"]["value"],
            "${{ jobs.build.outputs.wheel_artifact }}",
        )

    def test_upload_id_required_before_signalling_success(self):
        for value in ("", "0", "bad", "123"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as folder:
                output = Path(folder) / "output"
                output.touch()
                proc = subprocess.run(
                    ["bash", "-e", "-c", self.steps["result"]["run"]],
                    cwd=folder,
                    capture_output=True,
                    env=dict(
                        ARTIFACT_ID=value,
                        ARTIFACT_NAME="wheel",
                        GITHUB_OUTPUT=str(output),
                    ),
                )
                self.assertEqual(proc.returncode == 0, value == "123")
                self.assertEqual(
                    output.read_text(), "name=wheel\n" if value == "123" else ""
                )

    def test_manual_release_build_flags_and_hit_check(self):
        self.assertIn(
            "vars.KERNEL_RELEASE_SERIAL != 'true' && '32' || '16'",
            self.build["env"]["BUILD_JOBS"],
        )
        step = next(
            s for s in self.build["steps"] if s.get("name") == "Build the wheel"
        )
        # Print the actual command and simulate a failed check-hits in consume mode.
        stub = 'bash() { echo "$@"; }\npython3() { echo "$@"; return 42; }\n'
        for operation in ("seed", "consume"):
            for jobs in ("16", "32"):
                with self.subTest(
                    operation=operation, jobs=jobs
                ), tempfile.TemporaryDirectory() as folder:
                    proc = subprocess.run(
                        ["bash", "-e", "-c", stub + step["run"]],
                        cwd=folder,
                        capture_output=True,
                        text=True,
                        env=dict(
                            BUILD_JOBS=jobs,
                            CACHE_PROFILE="release",
                            ARCH_VERSION="3510",
                            TRUSTED_SEED=str(operation == "seed").lower(),
                            REQUESTED_OPERATION=operation,
                            RUNNER_TEMP=folder,
                        ),
                    )
                    self.assertIn(f"--jobs {jobs}", proc.stdout)
                    parallel = jobs == "32" and operation == "consume"
                    self.assertEqual("--third-party-workers 2" in proc.stdout, parallel)
                    self.assertEqual("--overlap-native" in proc.stdout, parallel)
                    self.assertEqual(
                        "check-hits" in proc.stdout, operation == "consume"
                    )
                    self.assertEqual(
                        proc.returncode, 42 if operation == "consume" else 0
                    )


if __name__ == "__main__":
    unittest.main()
