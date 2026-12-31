"""Exercise PR profile-config change detection for third_party/profiles."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / ".github" / "scripts" / "third_party_profile_changes.py"

ALL_PROFILES = [
    "sgl_ops_transformer",
    "sgl_ops_transformer_dsv4",
    "sgl_ops_transformer_experimental",
]


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout


def ops_transformer_profile():
    return {
        "name": "sgl_ops_transformer",
        "_comment": "Mainline operators.",
        "ops": {
            "arch22": ["lightning_indexer_v2"],
            "arch35": ["flash_mla"],
        },
        "ops_pr": {
            "arch22": ["lightning_indexer_v2"],
            "arch35": ["flash_mla"],
        },
        "repository": "https://example.invalid/ops-transformer.git",
        "commit": "a" * 40,
        "commands": [["bash", "build.sh", "--ops={ops}"]],
        "additional_builds": [
            {
                "name": "sgl_ops_transformer_experimental",
                "commit": "b" * 40,
                "ops": {
                    "arch22": ["compressor_v2"],
                    "arch35": ["compressor_v2"],
                },
            }
        ],
    }


def dsv4_profile():
    return {
        "name": "sgl_ops_transformer_dsv4",
        "ops": {
            "arch22": ["quant_lightning_indexer_v2"],
            "arch35": ["quant_lightning_indexer_v2"],
        },
        "commit": "c" * 40,
    }


class ProfileChangesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.sdk = self.root / "sdk"
        self.sdk.mkdir()
        self.set_cann_version("9.2.0")
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "ci@example.com")
        git(self.repo, "config", "user.name", "CI")
        git(self.repo, "config", "commit.gpgsign", "false")

    def set_cann_version(self, value):
        (self.sdk / "version.cfg").write_text(
            "version={}\n".format(value), encoding="utf-8"
        )

    def commit(self, message="change"):
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", message)
        return git(self.repo, "rev-parse", "HEAD").strip()

    def write_profile(self, version, filename, data):
        path = self.repo / "third_party" / "profiles" / ("cann-" + version) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return path

    def write_base_profiles(self):
        self.write_profile("9.2.0", "ops_transformer.json", ops_transformer_profile())
        self.write_profile("9.2.0", "ops_transformer_dsv4.json", dsv4_profile())

    def run_detector(self, base, *extra, env=None):
        environment = os.environ.copy()
        environment.pop("GITHUB_OUTPUT", None)
        environment["ASCEND_HOME_PATH"] = str(self.sdk)
        if env:
            environment.update(env)
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--base", base, *extra],
            cwd=self.repo,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def test_outputs_unchanged_names_when_top_level_changes(self):
        self.write_base_profiles()
        base = self.commit("base")
        profile = ops_transformer_profile()
        profile["ops"]["arch35"].append("mhc_post")
        self.write_profile("9.2.0", "ops_transformer.json", profile)
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["sgl_ops_transformer_dsv4", "sgl_ops_transformer_experimental"],
        )
        self.assertIn("modified sgl_ops_transformer", result.stderr)

    def test_outputs_unchanged_names_when_additional_builds_changes(self):
        self.write_base_profiles()
        base = self.commit("base")
        profile = ops_transformer_profile()
        profile["additional_builds"][0]["commit"] = "d" * 40
        profile["additional_builds"][0]["ops"]["arch22"].append("mhc_pre_sinkhorn_v2")
        self.write_profile("9.2.0", "ops_transformer.json", profile)
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["sgl_ops_transformer", "sgl_ops_transformer_dsv4"],
        )
        self.assertIn("modified sgl_ops_transformer_experimental", result.stderr)

    def test_outputs_empty_when_all_configs_change(self):
        self.write_base_profiles()
        base = self.commit("base")
        profile = ops_transformer_profile()
        profile["commit"] = "e" * 40
        profile["additional_builds"][0]["ops"]["arch35"].append("mhc_pre_sinkhorn_v2")
        dsv4 = dsv4_profile()
        dsv4["ops"]["arch22"].append("mhc_post")
        self.write_profile("9.2.0", "ops_transformer.json", profile)
        self.write_profile("9.2.0", "ops_transformer_dsv4.json", dsv4)
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_ignores_comment_and_formatting_changes(self):
        self.write_base_profiles()
        base = self.commit("base")
        profile = ops_transformer_profile()
        profile["_comment"] = "Updated documentation only."
        profile["additional_builds"][0]["_comment"] = "Also docs only."
        reordered = dict(reversed(list(profile.items())))
        path = self.write_profile("9.2.0", "ops_transformer.json", reordered)
        path.write_text(
            json.dumps(reordered, indent=4, sort_keys=False) + "\n", encoding="utf-8"
        )
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ALL_PROFILES)

    def test_ignores_python_deps_manifest_change(self):
        self.write_base_profiles()
        self.write_profile(
            "9.2.0",
            "python_deps.json",
            {
                "schema_version": 1,
                "dependencies": {"cannbot-dsl": {"spec": "==0.8.0"}},
            },
        )
        base = self.commit("base")
        self.write_profile(
            "9.2.0",
            "python_deps.json",
            {
                "schema_version": 1,
                "dependencies": {"cannbot-dsl": {"spec": "==0.8.5"}},
            },
        )
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ALL_PROFILES)

    def test_excludes_added_and_removed_entries(self):
        self.write_base_profiles()
        base = self.commit("base")
        profile = ops_transformer_profile()
        profile["additional_builds"] = [
            {
                "name": "sgl_ops_transformer_new",
                "commit": "f" * 40,
                "ops": {"arch22": ["compressor_v2"], "arch35": ["compressor_v2"]},
            }
        ]
        self.write_profile("9.2.0", "ops_transformer.json", profile)
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["sgl_ops_transformer", "sgl_ops_transformer_dsv4"],
        )

    def test_locks_detected_cann_version(self):
        self.set_cann_version("9.3.0-beta.2")
        self.write_profile("9.2.0", "ops_transformer.json", ops_transformer_profile())
        self.write_profile("9.3.0", "ops_transformer.json", ops_transformer_profile())
        self.write_profile("9.3.0", "ops_transformer_dsv4.json", dsv4_profile())
        base = self.commit("base")

        profile = ops_transformer_profile()
        profile["ops"]["arch22"].append("mhc_post")
        self.write_profile("9.2.0", "ops_transformer.json", profile)
        dsv4 = dsv4_profile()
        dsv4["commit"] = "d" * 40
        self.write_profile("9.3.0", "ops_transformer_dsv4.json", dsv4)
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["sgl_ops_transformer", "sgl_ops_transformer_experimental"],
        )

    def test_supports_json_and_github_output(self):
        self.write_base_profiles()
        base = self.commit("base")
        profile = ops_transformer_profile()
        profile["additional_builds"][0]["commit"] = "d" * 40
        self.write_profile("9.2.0", "ops_transformer.json", profile)
        self.commit()
        github_output = self.root / "github_output.txt"

        result = self.run_detector(
            base,
            "--json",
            "--github-output",
            env={"GITHUB_OUTPUT": str(github_output)},
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout),
            ["sgl_ops_transformer", "sgl_ops_transformer_dsv4"],
        )
        self.assertEqual(
            github_output.read_text(encoding="utf-8").splitlines(),
            [
                "changed=true",
                "profiles=sgl_ops_transformer sgl_ops_transformer_dsv4",
            ],
        )

    def test_outputs_all_profiles_when_nothing_changed(self):
        self.write_base_profiles()
        base = self.commit("base")
        github_output = self.root / "github_output.txt"

        result = self.run_detector(
            base,
            "--json",
            "--github-output",
            env={"GITHUB_OUTPUT": str(github_output)},
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), ALL_PROFILES)
        self.assertEqual(
            github_output.read_text(encoding="utf-8").splitlines(),
            ["changed=false", "profiles=" + " ".join(ALL_PROFILES)],
        )

    def test_fails_when_cann_version_is_unavailable(self):
        self.write_base_profiles()
        base = self.commit("base")
        environment = os.environ.copy()
        environment.pop("ASCEND_HOME_PATH", None)
        environment.pop("GITHUB_OUTPUT", None)

        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--base", base],
            cwd=self.repo,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("ASCEND_HOME_PATH", result.stderr)

    def test_fails_on_missing_profile_directory(self):
        self.write_base_profiles()
        base = self.commit("base")
        self.set_cann_version("9.1.0")

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 1)
        self.assertIn("no profile directory", result.stderr)

    def test_fails_on_invalid_json(self):
        self.write_base_profiles()
        base = self.commit("base")
        path = self.write_profile("9.2.0", "ops_transformer.json", {})
        path.write_text("{not json", encoding="utf-8")
        self.commit()

        result = self.run_detector(base)

        self.assertEqual(result.returncode, 1)
        self.assertIn("invalid JSON", result.stderr)

    def test_fails_on_unknown_revision(self):
        self.write_base_profiles()
        self.commit("base")

        result = self.run_detector("does-not-exist")

        self.assertEqual(result.returncode, 1)
        self.assertIn("Unknown revision", result.stderr)


if __name__ == "__main__":
    unittest.main()
